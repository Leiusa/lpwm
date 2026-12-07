#!/usr/bin/env python
"""
KV cache with language conditioning (language_condition_type 'self', as configs/bridge.json): the language tokens
are appended to every frame's particles in the context transformer. Never run together with kv_cache before.

Asserted here (CPU, small random weights, balls.json + language keys):
  1. language is live: a different lang_embed changes the rollout (otherwise the checks below say nothing);
  2. vanilla (abs_adaln): kv_cache=True == no cache over the whole rollout, also past the block size;
  3. ropefreq (rel_bias + temporal_rope 'freq'): kv_cache=True == no cache; 'slide' == kv_cache=True bitwise while
     the sequence fits the block; with one layer 'slide' == recompute past the block size too (with more layers
     'slide' is the known approximation; its size is printed);
  4. same for use_all_ctx=True (Bridge eval: ctx_for_eval, context from the posterior of the real frames).

    python tests/temporal_pos/test_kv_language.py
"""

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from test_temporal_pos import build, frames, perturb  # noqa: E402

TOL = 1e-5
N_L, D_L = 4, 16
COND = 2
LANG = {"language_condition": True, "language_embed_dim": D_L, "language_max_len": N_L}
ROPEFREQ = {"temporal_pos": "rel_bias", "temporal_rope": "freq"}
LATENTS = ("z_pos", "z_scale", "z_obj_on", "z_depth", "z_features", "z_bg_features", "z_context")


def lang(seed):
    return torch.randn(2, N_L, D_L, generator=torch.Generator().manual_seed(seed))


def rollout(m, x, steps, kv, l, all_ctx=False):
    with torch.no_grad():
        _, z = m.sample_from_x(x, num_steps=steps, deterministic=True, cond_steps=COND, return_z=True, decode=False,
                               kv_cache=kv, lang_embed=l, use_all_ctx=all_ctx)
    return z


def diff(a, b, steps, preds):
    # largest difference over predictions preds (0-based); indexed from the end because latents differ in length
    return max((a[k][:, j - steps] - b[k][:, j - steps]).abs().max().item() for k in LATENTS for j in preds)


def check(name, extra, all_ctx=False):
    m, cfg = build(extra={**LANG, **extra})
    perturb(m)
    horizon = cfg["timestep_horizon"]
    steps = 2 * horizon  # well past the block size
    every = range(steps)
    x = frames(cfg, COND + steps)
    l = lang(0)
    ref = rollout(m, x, steps, False, l, all_ctx)
    live = diff(ref, rollout(m, x, steps, False, lang(1), all_ctx), steps, every)
    assert live > 1e-4, (name, "language has no effect", live)
    kv = rollout(m, x, steps, True, l, all_ctx)
    d_kv = diff(ref, kv, steps, every)
    assert d_kv < TOL, (name, d_kv)
    out = f"    {name}{' use_all_ctx' if all_ctx else ''}: language effect {live:.1e}; kv=True vs none {d_kv:.1e}"
    if extra.get("temporal_pos") == "rel_bias":
        sl = rollout(m, x, steps, "slide", l, all_ctx)
        fit = range(horizon - COND + 1)  # predictions made while the sequence fits the block
        grow = diff(kv, sl, steps, fit)
        assert grow == 0.0, (name, "growing phase not bitwise", grow)
        past = diff(ref, sl, steps, range(fit.stop, steps))
        if extra.get("pint_dyn_layers") == 1:
            assert past < TOL, (name, past)
        out += f"; slide in window {grow:.0e}, slide vs recompute past the block {past:.1e}"
    print(out, flush=True)


CASES = [
    ("vanilla", {"temporal_pos": "abs_adaln"}),
    ("ropefreq 2 layers", ROPEFREQ),
    ("ropefreq 1 layer", {**ROPEFREQ, "pint_dyn_layers": 1, "pint_ctx_layers": 1}),
]


def test_kv_language():
    for name, extra in CASES:
        check(name, extra)


def test_kv_language_all_ctx():
    for name, extra in CASES:
        check(name, extra, all_ctx=True)


if __name__ == "__main__":
    test_kv_language()
    test_kv_language_all_ctx()
    print("ok")
