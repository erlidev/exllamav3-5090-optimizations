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


def describe() -> dict:
    """Effective setting (recorded by the benchmark harness)"""
    return {
        "env_on": _env_on(),
        "override": _enabled_override,
        "fp16_patterns": [p.pattern for p in _fp16_patterns],
        "fusions": {n: fusion_on(n) for n in FUSIONS},
    }


# Layer-major multi-chunk prefill (model/prefill_group.py): while one module runs over a group of consecutive
# chunks, each INT8 linear keeps its reconstructed (wq, sw) and reuses it for the group's later chunks instead of
# rebuilding it from the trellis per chunk. The weights are a deterministic function of the trellis, so the GEMMs are
# bit-identical. Bounded by a byte budget (linears past it rebuild per chunk as before); released when the scope ends.

class WeightGroup:
    __slots__ = ("entries", "nbytes", "budget")

    def __init__(self, budget: int):
        self.entries = {}
        self.nbytes = 0
        self.budget = budget

    # tag: basis the weights were rebuilt for (0 = the linear's own; id(ref) = premultiplied for a sibling's activation
    # basis under shared activation quantization, see exl3.int8_group_forward)
    def get(self, linear, tag = 0):
        return self.entries.get((id(linear), tag))

    def put(self, linear, wq: torch.Tensor, sw: torch.Tensor, tag = 0):
        n = wq.numel() * wq.element_size() + sw.numel() * sw.element_size()
        if self.nbytes + n <= self.budget:
            self.entries[(id(linear), tag)] = (wq, sw)
            self.nbytes += n


weight_group: WeightGroup | None = None


class weight_group_scope:
    """`with weight_group_scope(budget_bytes):` reuse reconstructed INT8 weights inside the block (budget 0 = off)"""

    def __init__(self, budget: int):
        self.budget = budget

    def __enter__(self):
        global weight_group
        self.prev = weight_group
        weight_group = WeightGroup(self.budget) if self.budget > 0 else None
        return weight_group

    def __exit__(self, *exc):
        global weight_group
        weight_group = self.prev
        return False


# Elementwise fusions on the INT8 prefill path (fork note 23-int8-prefill-fusions). Each fusion only applies where
# the INT8 path itself runs (compute capability 12.x, rows >= INT8_MIN_ROWS, per the policy), is bit-identical to the
# unfused ops it replaces, and has its own switch:
#   EXL3_PF_FUSE=0             all fusions off
#   EXL3_FUSE_<NAME>=0         one fusion off (names in FUSIONS)
FUSIONS = (
    "SWIGLU_Q8",    # MLP: the gate/up SwiGLU GEMM epilogue emits down_proj's INT8 operand (no fp16 product, no quant)
)

_fusion_override: dict[str, bool] = {}


def _env_flag(name: str) -> bool:
    e = os.environ.get(name)
    return e is None or e.strip().lower() not in ("0", "off", "false", "no")


_fusion_env = {n: _env_flag("EXL3_PF_FUSE") and _env_flag("EXL3_FUSE_" + n) for n in FUSIONS}


def fusion_on(name: str) -> bool:
    """True if elementwise fusion `name` is enabled (environment, or a set_fusion() override)"""
    o = _fusion_override.get(name)
    return _fusion_env[name] if o is None else o


def set_fusion(name: str | None, on: bool | None):
    """Runtime override for one-process A/B (name None = all fusions; on None = back to the environment)"""
    for n in (FUSIONS if name is None else (name,)):
        assert n in FUSIONS, n
        if on is None:
            _fusion_override.pop(n, None)
        else:
            _fusion_override[n] = on

