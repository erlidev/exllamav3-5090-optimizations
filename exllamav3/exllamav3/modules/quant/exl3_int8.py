"""INT8 prefill path for EXL3 linears on GeForce Blackwell (compute capability 12.x): switch + mixed-precision policy.

Prefill GEMMs with >= 1024 rows run as W8A8 INT8 in EXL3's (input-side) Hadamard-rotated basis: activations
x * suh -> H128 -> INT8 per (token, 128-K block); weights W_hat . H128 . diag(svh) -> INT8 per (output channel,
128-K block), reconstructed per chunk from the trellis; INT32 MMA, block scales applied in the GEMM. Not
bit-identical to the FP16 path (mean KL ~3e-3 vs FP16 on 2048-token windows, see the fork's
docs/research/06-int8-prefill.md). Decode / small-M shapes never use it.

Environment:
  EXL3_PREFILL_INT8         unset or 1 = on (only on compute capability 12.x; other GPUs keep the FP16 path),
                            0 = off
  EXL3_PREFILL_INT8_FP16    comma-separated regular expressions (re.search on the module key, e.g.
                            "model.layers.3.mlp.down_proj"); matching linears stay on the FP16 path.
                            Unset = DEFAULT_FP16 below; "none" = everything INT8
  EXL3_PREFILL_INT8_POLICY  path to a JSON policy file {"fp16": [regex, ...]} (e.g. a sensitivity ranking produced by
                            the fork's bench/int8_study.py); its patterns are added to the FP16 list
  EXL3_PREFILL_INT8_WCACHE_GB
                            VRAM budget (GiB, per device) for keeping INT8-reconstructed weights resident across prefill
                            chunks and requests (default 0 = off). Linears claim the budget in first-use order; a cached
                            linear skips its per-chunk reconstruct (bit-identical: the INT8 weights are a deterministic
                            function of the trellis). Costs that much VRAM for as long as the model is loaded.
"""
from __future__ import annotations

import json
import os
import re

import torch

# Default mixed-precision rule: layer types kept on the FP16 path (by module-key regex, model-agnostic)
DEFAULT_FP16: list[str] = []

_enabled_override: bool | None = None
_cc: dict[int, int] = {}


def _env_on() -> bool:
    e = os.environ.get("EXL3_PREFILL_INT8")
    return e is None or e.strip().lower() not in ("0", "off", "false", "no")


def _parse_policy() -> list[re.Pattern]:
    e = os.environ.get("EXL3_PREFILL_INT8_FP16")
    if e is None:
        pats = list(DEFAULT_FP16)
    elif e.strip().lower() in ("", "none"):
        pats = []
    else:
        pats = [p.strip() for p in e.split(",") if p.strip()]
    f = os.environ.get("EXL3_PREFILL_INT8_POLICY")
    if f:
        with open(f) as fh:
            pats += list(json.load(fh).get("fp16", []))
    return [re.compile(p) for p in pats]


_fp16_patterns = _parse_policy()


def set_enabled(on: bool | None):
    """Runtime override for A/B measurements in one process (None = back to the environment setting). Linears cache
    their decision, so call before the first prefill or use reset() on the model's linears."""
    global _enabled_override
    _enabled_override = on


def set_fp16_patterns(patterns: list[str] | None):
    """Runtime override of the FP16 keep-list (None = back to the environment / default)"""
    global _fp16_patterns
    _fp16_patterns = _parse_policy() if patterns is None else [re.compile(p) for p in patterns]


def enabled(device: torch.device) -> bool:
    on = _env_on() if _enabled_override is None else _enabled_override
    if not on or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _cc:
        _cc[idx] = torch.cuda.get_device_capability(idx)[0]
    return _cc[idx] == 12


def int8_for_key(key: str | None) -> bool:
    k = key or ""
    return not any(p.search(k) for p in _fp16_patterns)


def _parse_wcache() -> int:
    try:
        return int(float(os.environ.get("EXL3_PREFILL_INT8_WCACHE_GB", "0")) * 1024**3)
    except ValueError:
        return 0


_wcache_budget = _parse_wcache()
_wcache_used: dict[int, int] = {}


def set_wcache_budget(gib: float | None):
    """Runtime override of the INT8 weight cache budget (None = back to the environment). Already cached weights stay
    until their linears unload."""
    global _wcache_budget
    _wcache_budget = _parse_wcache() if gib is None else int(gib * 1024**3)


def wcache_reserve(device: torch.device, nbytes: int) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    used = _wcache_used.get(idx, 0)
    if used + nbytes > _wcache_budget:
        return False
    _wcache_used[idx] = used + nbytes
    return True


def wcache_release(device: torch.device, nbytes: int):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    _wcache_used[idx] = max(0, _wcache_used.get(idx, 0) - nbytes)


def describe() -> dict:
    """Effective setting (recorded by the benchmark harness)"""
    return {
        "env_on": _env_on(),
        "override": _enabled_override,
        "fp16_patterns": [p.pattern for p in _fp16_patterns],
        "wcache_budget_gb": round(_wcache_budget / 1024**3, 3),
        "wcache_used_gb": {k: round(v / 1024**3, 3) for k, v in _wcache_used.items()},
    }
