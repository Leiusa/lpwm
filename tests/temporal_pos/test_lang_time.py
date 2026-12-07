#!/usr/bin/env python
"""
Tests of the opt-in `lang_time_cap` (DLPContext): a learned time embedding, indexed by min(t, cap), added to the
AdaLN condition of the language tokens of the context transformer, for ropefreq-type models whose language tokens
are otherwise identical at every frame.

Asserted here (CPU, small random weights, balls.json + language keys as test_kv_language.py):
  1. strict checks: abs_adaln, no language, a bool or negative cap -> ValueError;
  2. off by default: no new parameter; with the cap on, every other weight is initialised exactly as without it
     (the embedding uses its own generator);
  3. the embedding is live and trained: changing it changes the rollout; it gets a gradient in a training forward;
  4. kv cache with the cap on: kv_cache=True == no cache over the whole rollout (also past the block, where
     DLPDynamics.sample passes the window's absolute start index); 'slide' == kv_cache=True bitwise while the
     sequence fits the block; with one layer 'slide' == recompute past the block too.

    python tests/temporal_pos/test_lang_time.py
"""

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from test_temporal_pos import build, frames, perturb  # noqa: E402
from test_kv_language import LANG, ROPEFREQ, COND, TOL, lang, rollout, diff  # noqa: E402

CAP = 3  # small, so the rollouts below run well past it


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def test_strict_checks():
    assert raises(lambda: build(extra={**LANG, "temporal_pos": "abs_adaln", "lang_time_cap": CAP}))
    assert raises(lambda: build(extra={**ROPEFREQ, "lang_time_cap": CAP}))  # no language
    assert raises(lambda: build(extra={**LANG, **ROPEFREQ, "lang_time_cap": True}))
    assert raises(lambda: build(extra={**LANG, **ROPEFREQ, "lang_time_cap": -1}))


def test_default_off_and_same_init():
    off, _ = build(extra={**LANG, **ROPEFREQ})
    assert not any("lang_time" in k for k in off.state_dict()), "parameter created while off"
    assert off.ctx_module.lang_time_cap is None
    on, _ = build(extra={**LANG, **ROPEFREQ, "lang_time_cap": CAP})
    s_off, s_on = off.state_dict(), on.state_dict()
    extra_keys = sorted(set(s_on) - set(s_off))
    # the context module is shared (ctx_module = encoder_module.ctx_enc = dyn_module.context_decoder): one parameter
    assert extra_keys and all(k.endswith(".lang_time_embed") for k in extra_keys), extra_keys
    assert len({s_on[k].data_ptr() for k in extra_keys}) == 1, "expected one shared parameter"
    assert sum(1 for n, _ in on.named_parameters() if n.endswith("lang_time_embed")) == 1
    for k, v in s_off.items():
        assert torch.equal(v, s_on[k]), ("init changed", k)


def test_live_and_trained():
    m, cfg = build(extra={**LANG, **ROPEFREQ, "lang_time_cap": CAP})
    perturb(m)
    steps = 2 * cfg["timestep_horizon"]
    x = frames(cfg, COND + steps)
    l = lang(0)
    ref = rollout(m, x, steps, False, l)
    with torch.no_grad():
        m.ctx_module.lang_time_embed.add_(0.5 * torch.randn_like(m.ctx_module.lang_time_embed))
    live = diff(ref, rollout(m, x, steps, False, l), steps, range(steps))
    assert live > 1e-4, ("lang_time_embed has no effect", live)
    # training forward: the embedding receives a gradient
    m.train()
    xt = frames(cfg, cfg["timestep_horizon"] + 1)
    out = m(xt, lang_embed=l)
    loss = sum(v.float().pow(2).mean() for k, v in out.items()
               if torch.is_tensor(v) and v.requires_grad and v.is_floating_point())
    loss.backward()
    g = m.ctx_module.lang_time_embed.grad
    assert g is not None and g.abs().max() > 0, "no gradient on lang_time_embed"
    print(f"    embedding effect on the rollout {live:.1e}; grad max {g.abs().max():.1e}")


def check_cache(name, extra):
    m, cfg = build(extra={**LANG, **extra, "lang_time_cap": CAP})
    perturb(m)
    with torch.no_grad():  # make the time embedding clearly non-trivial
        m.ctx_module.lang_time_embed.add_(0.5 * torch.randn_like(m.ctx_module.lang_time_embed))
    horizon = cfg["timestep_horizon"]
    steps = 2 * horizon
    every = range(steps)
    x = frames(cfg, COND + steps)
    l = lang(0)
    ref = rollout(m, x, steps, False, l)
    kv = rollout(m, x, steps, True, l)
    d_kv = diff(ref, kv, steps, every)
    assert d_kv < TOL, (name, "kv=True vs none", d_kv)
    sl = rollout(m, x, steps, "slide", l)
    fit = range(horizon - COND + 1)
    grow = diff(kv, sl, steps, fit)
    assert grow == 0.0, (name, "growing phase not bitwise", grow)
    past = diff(ref, sl, steps, range(fit.stop, steps))
    if extra.get("pint_dyn_layers") == 1:
        assert past < TOL, (name, "slide vs recompute past the block", past)
    print(f"    {name}: kv=True vs none {d_kv:.1e}; slide in window {grow:.0e}; "
          f"slide vs recompute past the block {past:.1e}", flush=True)


def test_kv_cache():
    check_cache("ropefreq 2 layers", ROPEFREQ)
    check_cache("ropefreq 1 layer", {**ROPEFREQ, "pint_dyn_layers": 1, "pint_ctx_layers": 1})


if __name__ == "__main__":
    test_strict_checks()
    test_default_off_and_same_init()
    test_live_and_trained()
    test_kv_cache()
    print("ok")
