#!/usr/bin/env python
"""
Two candidate speedups for the DLP part of an LPWM training step, measured module by module on one GPU (written
2026-11-19, before running). Measurement only: nothing in the repository changes; both variants are prototypes that
exist only inside this script.

attr -- shared feature map for the attribute encoder (encoder_module.particle_enc.particle_attribute_enc)
  current  ParticleAttributeEncoder.forward: stn_crop of a fixed-size glimpse (patch_size px) around each of the M
           candidates -> self.cnn on every glimpse -> heads
  shared   self.cnn once on the whole frame -> feature map -> one grid_sample with the sampling grids of all M
           candidates stacked (same centres, same window, same align_corners=False and border padding as stn_crop;
           output side = the glimpse's feature-map side) -> the same heads. Gradients reach the candidate positions
           through the grid, as they do through stn_crop. Done by swapping module.cnn and modules.modules.stn_crop
           for the shared runs only, so the heads and everything after the CNN run the module's own code.
  checks   (1) geometry, before any timing: the stacked-grid crop of the IMAGE (stride 1, output patch_size) must
           equal the reference stn_crop's glimpses, max |diff| <= 1e-5, without and with z_scale; (2) all outputs
           have the same shapes in both paths; (3) diagnostic only, not a quality result: with the same weights, how
           far the shared outputs (offset, scale and obj_on means) are from the current ones.
pad  -- decoder replicate padding (decoder_module.particle_dec and .bg_dec hard-code pad_mode 'replicate',
        modules/modules.py:5674 and 5688)
  current  nn.Conv2d(padding_mode='replicate'): F.pad(replicate) + conv; backward = ATen replication_pad2d_backward
  slicing  the same convs (same weights) with padding=0, after copying the edge rows/columns with slicing + torch.cat
  checks   forward outputs equal (max |diff| <= 1e-5); input gradients equal up to rounding; no replication_pad
           kernel in the slicing variant (torch.profiler, CUDA only).
           Gradient rule changed 2026-11-19 after job 4135561, where the first rule failed on the GPU: max |diff| /
           max |grad| <= 1e-5 gave 3.95e-5 for particle_dec, with forward max |diff| 0 (on the CPU it was 1.2e-6).
           Now, on CUDA, the difference is compared with the rounding noise of the current module itself on this
           device: the current module run twice (its replication_pad backward accumulates with atomics) and with TF32
           vs FP32 convolutions; pass if rel <= 10 x noise + 1e-7. The first rule (1e-5) is still reported. On the CPU
           the fixed 1e-5 rule is kept. A failed check no longer stops the timing; the verdict is recorded.
Results are written after each part, and a failing part no longer loses the others (job 4135561 lost the attr
timing because the pad check raised before the only write; changed 2026-11-19).

Inputs are the real ones: one training forward of the full model (no grad) on a real batch, with forward pre-hooks
that record each module's arguments; the first call of each module is benchmarked (calls per step are reported).
Inputs require grad as in training: for the attribute encoder only the candidate positions (the frames are data; a
gradient w.r.t. them would add work that training does not do, and a different amount in the two paths), for the
decoders every floating input (they come from the encoder and the dynamics). Timing: forward + backward of the
module with a scalar loss over all floating outputs that require grad; eager and torch.compile 'default'
(utils/compile_utils.compile_for_training, as in training); --warmup then --steps steps, median; peak memory over the
timed steps, above the memory before them. Order current -> variant -> current again: the two current runs show the
drift between runs. Settings as config C: STN backend from the config, cuDNN benchmark on, deterministic on, TF32
matmul off. (Gradient rule for the frames, the drift run: added 2026-11-19 in a review before any GPU run.)

Predictions (written before running; rough, not pass/fail):
  attr  CNN FLOPs shared/current = 1/coverage, coverage = M x glimpse_ratio^2 = 64 x 0.25^2 = 4 for Bridge.
        Module fwd+bwd time shared/current 0.15-0.5 (point 0.25); peak memory 0.25-0.6 of current.
  pad   particle_dec compiled fwd+bwd 1.05-1.4x faster with slicing; bg_dec a smaller effect.

  python -I attr_shared_pad_bench.py --config CFG --repo-root REPO [--ckpt CKPT] --out OUT.json [--parts attr pad]
  --device cpu --tiny: code-path dry run only (random frames, small model, eager, reference STN; no timing claims)
"""
import argparse
import copy
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time

ATTR = "encoder_module.particle_enc.particle_attribute_enc"
PADS = ("decoder_module.particle_dec", "decoder_module.bg_dec")
TINY = {"pint_dim": 64, "pint_dyn_layers": 2, "pint_ctx_layers": 2, "pint_dyn_heads": 4, "pint_ctx_heads": 4,
        "timestep_horizon": 4, "batch_size": 1, "fused_composite": False, "stn_backend": "reference",
        "recon_loss_type": "mse"}


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def tensors(v):
    import torch
    if torch.is_tensor(v):
        return [v]
    if isinstance(v, (list, tuple)):
        return [t for u in v for t in tensors(u)]
    if isinstance(v, dict):
        return [t for u in v.values() for t in tensors(u)]
    return []


def leaf(v, dev):
    """Fresh copy of captured inputs; floating tensors become leaves that require grad (as in training)."""
    import torch
    if torch.is_tensor(v):
        t = v.detach().clone().to(dev)
        return t.requires_grad_(True) if t.is_floating_point() else t
    if isinstance(v, tuple):
        return tuple(leaf(u, dev) for u in v)
    if isinstance(v, list):
        return [leaf(u, dev) for u in v]
    if isinstance(v, dict):
        return {k: leaf(u, dev) for k, u in v.items()}
    return v


def scalar(out):
    ts = [t for t in tensors(out) if t.is_floating_point() and t.requires_grad]
    return sum(t.float().square().mean() for t in ts)


def setup(a):
    import torch
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = dev.type == "cuda"
    torch.backends.cudnn.deterministic = True
    return dev


def build_model(a, cfg, dev):
    import torch
    import lpwm_stn
    from build_model import build
    lpwm_stn.set_backend(cfg.get("stn_backend") or "reference")
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "cfg.json")
        with open(p, "w") as f:
            json.dump(cfg, f)
        torch.manual_seed(cfg.get("seed", 0))
        model, _, _ = build(p, str(dev))
    if a.ckpt:
        model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True)
        print(f"loaded {a.ckpt} (strict)", flush=True)
    return model.train()


def real_batch(a, cfg, dev):
    """One training batch: frames plus the conditioning inputs train_lpwm_accelerate.py passes."""
    import torch
    T = cfg["timestep_horizon"]
    if a.tiny:
        g = torch.Generator().manual_seed(0)
        b, S = cfg["batch_size"], cfg["image_size"]
        batch = [torch.rand(b, T + 1, cfg["ch"], S, S, generator=g), torch.zeros(b, T + 1, cfg.get("action_dim", 3)),
                 ["tiny"] * b, torch.randn(b, cfg.get("language_max_len", 32), cfg.get("language_embed_dim", 1024),
                                           generator=g), torch.ones(b, T + 1, dtype=torch.int)]
    else:
        from datasets.get_dataset import get_video_dataset
        ds = get_video_dataset(cfg["ds"], cfg["root"], seq_len=T + 1, mode="train", image_size=cfg["image_size"])
        loader = torch.utils.data.DataLoader(ds, shuffle=True, batch_size=cfg["batch_size"], num_workers=0,
                                             drop_last=True, generator=torch.Generator().manual_seed(cfg.get("seed", 0)))
        batch = next(iter(loader))
    kw = {}
    if cfg.get("action_condition", False):
        kw["actions"] = batch[1].to(dev)
    if cfg.get("language_condition", False):
        kw["lang_embed"] = batch[3].to(dev)
    if cfg.get("use_ep_done_mask", False):
        kw["done_mask"] = batch[-1].to(dev)
    if cfg.get("image_goal_condition", False):
        kw["x_goal"] = batch[3].to(dev)
    return batch[0].to(dev), kw


def capture(model, cfg, x, kw, dev, names):
    """Arguments of every call of the named modules during one training forward (no grad)."""
    import torch
    from utils.loss_functions import LossLPIPS, calc_reconstruction_loss
    mods = dict(model.named_modules())
    calls = {n: [] for n in names}

    def pre(n):
        def f(mod, args, kwargs):
            calls[n].append((tuple(u.detach().clone() if torch.is_tensor(u) else u for u in args),
                             {k: (u.detach().clone() if torch.is_tensor(u) else u) for k, u in kwargs.items()}))
        return f

    hooks = [mods[n].register_forward_pre_hook(pre(n), with_kwargs=True) for n in names]
    recon = LossLPIPS(normalized_rgb=cfg["normalize_rgb"]).to(dev) if cfg["recon_loss_type"] == "vgg" \
        else calc_reconstruction_loss
    with torch.no_grad():
        model(x, warmup=False, with_loss=True, return_alpha_masks=False, beta_kl=cfg["beta_kl"],
              beta_dyn=cfg["beta_dyn"], beta_rec=cfg["beta_rec"], kl_balance=cfg["kl_balance"], dynamic_discount=None,
              recon_loss_type=cfg["recon_loss_type"], recon_loss_func=recon, beta_dyn_rec=cfg["beta_dyn_rec"],
              beta_obj=cfg.get("beta_obj", 0.0), **{"done_mask": None, "x_goal": None, **kw})
    for h in hooks:
        h.remove()
    return calls


def bench(fn, module, args, kwargs, dev, warmup, steps):
    """Median forward and forward+backward time of fn(*args, **kwargs), and peak memory above the start."""
    import torch
    cuda = dev.type == "cuda"
    ins = [t for t in tensors((args, kwargs)) if t.requires_grad]

    def zero():
        module.zero_grad(set_to_none=True)
        for t in ins:
            t.grad = None

    for _ in range(warmup):
        scalar(fn(*args, **kwargs)).backward()
        zero()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    fw, tot = [], []
    for _ in range(steps):
        if cuda:
            e = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            e[0].record()
            loss = scalar(fn(*args, **kwargs))
            e[1].record()
            loss.backward()
            e[2].record()
            torch.cuda.synchronize()
            fw.append(e[0].elapsed_time(e[1]))
            tot.append(e[0].elapsed_time(e[2]))
        else:
            t0 = time.perf_counter()
            loss = scalar(fn(*args, **kwargs))
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()
            fw.append(1e3 * (t1 - t0))
            tot.append(1e3 * (t2 - t0))
        del loss
        zero()
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20 if cuda else None
    return {"fwd_ms": statistics.median(fw), "fwd_bwd_ms": statistics.median(tot), "peak_mb_above_start": peak,
            "steps": steps}


def kernel_ms(fn, args, kwargs, pattern):
    """GPU time per forward+backward of kernels whose name contains pattern (CUDA only)."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        scalar(fn(*args, **kwargs)).backward()
        torch.cuda.synchronize()
    ms = 0.0
    for e in prof.events():
        dev = getattr(e, "device_type", None)
        if dev is not None and "CUDA" in str(dev) and pattern in e.name.lower():
            ms += (getattr(e, "device_time", None) or getattr(e, "cuda_time", 0.0) or 0.0) / 1e3
    return ms


def variants(fn_by_name, module, args, kwargs, a, dev):
    """Eager and (on CUDA, not --tiny) compiled timing of each variant; compile caches are reset between them."""
    import torch
    from utils.compile_utils import compile_for_training
    res = {}
    for name, (enter, leave) in fn_by_name.items():
        enter()
        try:
            res[name] = {"eager": bench(module, module, args, kwargs, dev, a.warmup, a.steps)}
            if dev.type == "cuda" and not a.tiny:
                torch._dynamo.reset()
                comp = compile_for_training(module, "default")
                res[name]["compiled"] = bench(comp, module, args, kwargs, dev, max(a.warmup, 5), a.steps)
                torch._dynamo.reset()
        finally:
            leave()
    return res


# ------------------------------------------------------------------ attr: shared feature map (prototype)

def stacked_crop(feat, kp, patch_size, img_size, out_side, z_scale=None, padding_mode="border"):
    """The windows of stn_crop(x, kp, patch_size, z_scale) sampled from feat with one grid_sample, no copies.

    feat [B, C, Hf, Wf] covers the same image as x (normalized coordinates, align_corners=False);
    kp [B, n, 2] (y, x) in [-1, 1]; returns [B * n, C, out_side, out_side] in stn_crop's (b, n) order.
    """
    import torch
    import torch.nn.functional as F
    B, n = kp.shape[:2]
    s = torch.full_like(kp, patch_size / img_size) if z_scale is None else torch.sigmoid(z_scale)
    # the same theta and F.affine_grid call as lpwm_stn.reference.spatial_transform, so the sampling coordinates are
    # computed exactly as stn_crop computes them (changed 2026-11-19 in the CPU dry run, before any GPU run: building
    # the grid by hand gave rounding-level coordinate differences, max |diff| 1.08e-5 against the 1e-5 check)
    zero = torch.zeros_like(s[..., 0])
    theta = torch.stack([torch.stack([s[..., 1], zero, kp[..., 1]], dim=-1),
                         torch.stack([zero, s[..., 0], kp[..., 0]], dim=-1)], dim=-2)   # [B, n, 2, 3]
    grid = F.affine_grid(theta.reshape(B * n, 2, 3), [B * n, 1, out_side, out_side], align_corners=False)
    out = F.grid_sample(feat, grid.reshape(B, n * out_side, out_side, 2), mode="bilinear", padding_mode=padding_mode,
                        align_corners=False)   # [B, C, n * P, P]
    C = feat.shape[1]
    return out.view(B, C, n, out_side, out_side).permute(0, 2, 1, 3, 4).reshape(B * n, C, out_side, out_side)


def make_shared_cnn(cnn, out_side):
    import torch

    class SharedCNN(torch.nn.Module):
        """Benchmark prototype: the glimpse CNN on the whole frame, then the stacked-grid crop."""

        def __init__(self):
            super().__init__()
            self.cnn = cnn

        def forward(self, packed):
            x, kp, patch_size, z_scale, padding_mode = packed
            f = self.cnn(x)
            f = f[1] if isinstance(f, tuple) else f
            return stacked_crop(f, kp, patch_size, x.shape[-1], out_side, z_scale, padding_mode)

    return SharedCNN()


def packing_crop(x, kp, patch_size, z_scale=None, padding_mode="border"):
    # stands in for stn_crop during the shared runs: hands the frame and positions to SharedCNN
    return (x, kp, patch_size, z_scale, padding_mode)


def part_attr(model, calls, a, dev):
    import torch
    import modules.modules as mm
    from lpwm_stn import reference as ref
    enc = dict(model.named_modules())[ATTR]
    (args0, kwargs0) = calls[ATTR][0]
    x0, kp0 = args0[0], args0[1]
    res = {"calls_per_step": len(calls[ATTR]), "x": list(x0.shape), "kp": list(kp0.shape),
           "patch_size": enc.patch_size, "image_size": x0.shape[-1]}
    with torch.no_grad():
        f = enc.cnn(torch.zeros(1, x0.shape[1], enc.crop_size, enc.crop_size, device=dev))
        side = (f[1] if isinstance(f, tuple) else f).shape[-1]
        stride = enc.crop_size // side
        res.update(glimpse_feature_side=side, cnn_stride=stride,
                   coverage=kp0.shape[1] * (enc.patch_size / x0.shape[-1]) ** 2)
        if x0.shape[-1] % stride:
            raise ValueError(f"image size {x0.shape[-1]} not divisible by the CNN stride {stride}")
        # (1) geometry: stacked-grid crop of the image itself = stn_crop's glimpses
        xs, ks = x0[:2], kp0[:2]
        zs = 0.5 * torch.randn(ks.shape, generator=torch.Generator().manual_seed(1)).to(dev)
        geo = {}
        for tag, z in (("fixed", None), ("z_scale", zs)):
            r = ref.stn_crop(xs, ks, enc.patch_size, z_scale=z, padding_mode="border")
            s = stacked_crop(xs, ks, enc.patch_size, xs.shape[-1], enc.patch_size, z, "border")
            geo[tag] = float((r - s).abs().max())
        res["geometry_max_abs_diff"] = geo
        print(f"attr geometry check (stacked-grid crop vs stn_crop): {geo}", flush=True)
        if max(geo.values()) > 1e-5:
            raise RuntimeError(f"geometry check failed: {geo}")

    shared_cnn = make_shared_cnn(enc.cnn, side)
    orig = {"cnn": enc.cnn, "crop": mm.stn_crop}

    def to_shared():
        enc.cnn = shared_cnn
        mm.stn_crop = packing_crop

    def to_current():
        enc.cnn = orig["cnn"]
        mm.stn_crop = orig["crop"]

    # (2) shapes and (3) diagnostic, deterministic, no grad
    det_kw = {**kwargs0, "deterministic": True}
    with torch.no_grad():
        cur = enc(*args0, **det_kw)
        to_shared()
        try:
            sh = enc(*args0, **det_kw)
        finally:
            to_current()
    shapes_equal = all((cur[k] is None) == (sh[k] is None) and (cur[k] is None or cur[k].shape == sh[k].shape)
                       for k in cur)
    diag = {}
    for k in ("mu", "mu_scale", "mu_obj_on"):
        if cur.get(k) is None:
            continue
        c, s = cur[k].float().flatten(), sh[k].float().flatten()
        r = float(torch.corrcoef(torch.stack([c, s]))[0, 1]) if c.std() > 0 and s.std() > 0 else float("nan")
        diag[k] = {"mean_abs_diff": float((c - s).abs().mean()), "current_std": float(c.std()), "pearson_r": r}
    res.update(shapes_equal=shapes_equal, diagnostic_same_weights=diag)
    print(f"attr outputs: shapes equal {shapes_equal}; diagnostic (same weights, not a quality result): {diag}",
          flush=True)
    if not shapes_equal:
        raise RuntimeError("output shapes differ between the current and shared paths")

    # the frames are data (no grad, as in training); the candidate positions require grad, as z_base does
    args = (args0[0].detach().clone().to(dev),) + tuple(leaf(u, dev) for u in args0[1:])
    kwargs = leaf(kwargs0, dev)
    res["timing"] = variants({"current": (to_current, to_current), "shared": (to_shared, to_current),
                              "current_again": (to_current, to_current)}, enc, args, kwargs, a, dev)
    return res


# ------------------------------------------------------------------ pad: replicate padding by slicing (prototype)

def replicate_pad_slice(x, ph, pw):
    import torch
    if ph:
        x = torch.cat([x[..., :1, :].expand(*x.shape[:-2], ph, x.shape[-1]), x,
                       x[..., -1:, :].expand(*x.shape[:-2], ph, x.shape[-1])], dim=-2)
    if pw:
        x = torch.cat([x[..., :1].expand(*x.shape[:-1], pw), x, x[..., -1:].expand(*x.shape[:-1], pw)], dim=-1)
    return x


def slicing_copy(module):
    import torch
    import torch.nn.functional as F

    class SlicePadConv(torch.nn.Module):
        """Benchmark prototype: replicate padding by slicing + cat, then the same conv with padding=0."""

        def __init__(self, conv):
            super().__init__()
            self.conv = conv
            self.ph, self.pw = conv.padding

        def forward(self, x):
            c = self.conv
            return F.conv2d(replicate_pad_slice(x, self.ph, self.pw), c.weight, c.bias, c.stride, 0, c.dilation,
                            c.groups)

    m = copy.deepcopy(module)
    targets = [(parent, name, child) for parent in m.modules() for name, child in parent.named_children()
               if isinstance(child, torch.nn.Conv2d) and child.padding_mode == "replicate"]
    for parent, name, child in targets:
        if isinstance(child.padding, str):
            raise ValueError(f"conv {name}: string padding {child.padding!r} not handled")
        setattr(parent, name, SlicePadConv(child))
    return m, len(targets)


def part_pad(model, calls, a, dev):
    import torch
    mods = dict(model.named_modules())
    out = {}
    for n in PADS:
        if not calls[n]:
            out[n] = {"calls_per_step": 0}
            continue
        mod = mods[n]
        sl, n_conv = slicing_copy(mod)
        args0, kwargs0 = calls[n][0]
        r = {"calls_per_step": len(calls[n]), "replicate_convs": n_conv,
             "input_shapes": [list(t.shape) for t in tensors((args0, kwargs0))]}
        # equivalence: same inputs, separate leaves (gradient rule: see the docstring, changed after job 4135561)
        def run(m, conv_tf32=True):
            prev = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = conv_tf32
            try:
                ia, ika = leaf(args0, dev), leaf(kwargs0, dev)
                o = m(*ia, **ika)
                scalar(o).backward()
                g = [t.grad for t in tensors((ia, ika)) if t.requires_grad]
                m.zero_grad(set_to_none=True)
                return [t.detach() for t in tensors(o) if t.is_floating_point()], g
            finally:
                torch.backends.cudnn.allow_tf32 = prev

        def rel(ga, gb):
            return max(float((p - q).abs().max() / p.abs().max().clamp_min(1e-30))
                       for p, q in zip(ga, gb) if p is not None and q is not None)

        oa, ga = run(mod)
        ob, gb = run(sl)
        fwd = max(float((p - q).abs().max()) for p, q in zip(oa, ob))
        r_sl = rel(ga, gb)
        if dev.type == "cuda":
            noise = {"current_run_twice": rel(ga, run(mod)[1]), "current_tf32_vs_fp32_conv": rel(ga, run(mod, False)[1])}
            thr = 10 * max(noise.values()) + 1e-7
            rule = "rel <= 10 x max(noise) + 1e-7"
        else:
            noise, thr, rule = None, 1e-5, "fixed 1e-5 (CPU)"
        equivalent = fwd <= 1e-5 and r_sl <= thr
        r.update(forward_max_abs_diff=fwd, input_grad_max_rel_diff=r_sl, noise_rel=noise, threshold=thr, rule=rule,
                 first_rule_1e5_pass=r_sl <= 1e-5, equivalent=equivalent)
        print(f"pad {n}: {n_conv} replicate convs; forward max |diff| {fwd:.2e}, input grad rel diff {r_sl:.2e}; "
              f"noise {noise}; threshold {thr:.2e} ({rule}); equivalent {equivalent}; first rule (1e-5) "
              f"{'pass' if r_sl <= 1e-5 else 'fail'}", flush=True)
        args, kwargs = leaf(args0, dev), leaf(kwargs0, dev)
        t_cur = variants({"current": (lambda: None, lambda: None)}, mod, args, kwargs, a, dev)
        t_sl = variants({"slicing": (lambda: None, lambda: None)}, sl, args, kwargs, a, dev)
        t_cur2 = variants({"current_again": (lambda: None, lambda: None)}, mod, args, kwargs, a, dev)
        r["timing"] = {**t_cur, **t_sl, **t_cur2}
        if dev.type == "cuda":
            r["replication_pad_kernel_ms_eager"] = {"current": kernel_ms(mod, args, kwargs, "replication_pad"),
                                                    "slicing": kernel_ms(sl, args, kwargs, "replication_pad")}
            mod.zero_grad(set_to_none=True)
            sl.zero_grad(set_to_none=True)
        out[n] = r
    return out


# ------------------------------------------------------------------ main

def report(res):
    def ratio(t, v, mode):
        try:
            return t[v][mode]["fwd_bwd_ms"] / t["current"][mode]["fwd_bwd_ms"]
        except (KeyError, TypeError, ZeroDivisionError):
            return None

    if "timing" in res.get("attr", {}):
        t = res["attr"]["timing"]
        for mode in ("eager", "compiled"):
            if mode in t["current"]:
                c, s, c2 = t["current"][mode], t["shared"][mode], t["current_again"][mode]
                mem = (f", peak {s['peak_mb_above_start']:.0f} / {c['peak_mb_above_start']:.0f} MB"
                       if c["peak_mb_above_start"] else "")
                print(f"attr {mode:8s}: fwd+bwd current {c['fwd_bwd_ms']:.2f} ms (again {c2['fwd_bwd_ms']:.2f}), "
                      f"shared {s['fwd_bwd_ms']:.2f} ms, shared/current {ratio(t, 'shared', mode):.3f}{mem}")
    for n, r in res.get("pad", {}).items():
        if not isinstance(r, dict):
            continue
        t = r.get("timing")
        if not t:
            continue
        for mode in ("eager", "compiled"):
            if mode in t["current"]:
                print(f"pad {n.split('.')[-1]:12s} {mode:8s}: fwd+bwd current {t['current'][mode]['fwd_bwd_ms']:.2f} ms "
                      f"(again {t['current_again'][mode]['fwd_bwd_ms']:.2f}), slicing "
                      f"{t['slicing'][mode]['fwd_bwd_ms']:.2f} ms, slicing/current {ratio(t, 'slicing', mode):.3f}")
        if "replication_pad_kernel_ms_eager" in r:
            print(f"pad {n.split('.')[-1]:12s} replication_pad kernels (eager, one fwd+bwd): "
                  f"{r['replication_pad_kernel_ms_eager']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--repo-root", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--parts", nargs="+", default=["attr", "pad"], choices=["attr", "pad"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tiny", action="store_true")
    a = p.parse_args()
    repo = os.path.abspath(a.repo_root)
    sys.path.insert(0, os.path.join(repo, "benchmarks", "stn"))
    sys.path.insert(0, repo)
    import torch
    dev = setup(a)
    with open(a.config) as f:
        cfg = json.load(f)
    if a.tiny:
        cfg.update(TINY)
    files = {"script": os.path.abspath(__file__), "config": os.path.abspath(a.config)}
    for rel in ("models.py", "modules/modules.py", "modules/vision_modules.py", "lpwm_stn/__init__.py",
                "lpwm_stn/reference.py", "lpwm_stn/triton_backend.py", "benchmarks/stn/build_model.py",
                "utils/compile_utils.py"):
        files[rel] = os.path.join(repo, rel)
    if a.ckpt:
        files["ckpt"] = a.ckpt
    res = {"argv": sys.argv, "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "torch": torch.__version__,
           "tiny": a.tiny, "sha256": {k: sha(v) for k, v in files.items()},
           "settings": {"tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "cudnn_deterministic": torch.backends.cudnn.deterministic}}
    model = build_model(a, cfg, dev)
    import lpwm_stn
    res["stn_backend"] = lpwm_stn.get_backend_name()
    x, kw = real_batch(a, cfg, dev)
    names = ([ATTR] if "attr" in a.parts else []) + (list(PADS) if "pad" in a.parts else [])
    calls = capture(model, cfg, x, kw, dev, names)
    print(f"captured calls per step: { {n: len(v) for n, v in calls.items()} }", flush=True)
    del x, kw
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    def save():
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".tmp", a.out)

    failed = []
    for part, fn in (("attr", part_attr), ("pad", part_pad)):
        if part not in a.parts:
            continue
        try:
            res[part] = fn(model, calls, a, dev)
        except Exception as e:   # record and go on: the other part's results are kept (changed after job 4135561)
            import traceback
            traceback.print_exc()
            res[part] = {"error": repr(e)}
            failed.append(part)
        save()
    report(res)
    print(f"wrote {a.out}" + (f"; failed parts: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
