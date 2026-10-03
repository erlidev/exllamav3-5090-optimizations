"""Benchmark harness package. Importing it (any `python -m bench...`) applies the bench's production defaults before
exllamav3 is imported:

INT8 prefill policy. Production (user decision 2026-10-03) is all-INT8 with no layer policy and chunk 2048 (the
exllamav3 code default; model-agnostic, no per-model calibration). Selected with EXL3OPT_INT8_POLICY:
  unset / "all" all-INT8, no keep-list (default)
  "l9"          optional example: policies/swift-1.5-qwen3.8-27b-exl3-4.50bpw_int8_l9.json (06 §4, this model only)
  "fp16"        EXL3_PREFILL_INT8=0 (FP16 prefill path)
  <path>        any policy file
A caller that sets EXL3_PREFILL_INT8_POLICY or EXL3_PREFILL_INT8_FP16 itself (even empty) is left alone. The model's
layer indices live only in the policy file, never in exllamav3 code."""
from __future__ import annotations

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICIES = {"l9": os.path.join(_ROOT, "policies", "swift-1.5-qwen3.8-27b-exl3-4.50bpw_int8_l9.json")}


def _apply_int8_policy():
    sel = os.environ.get("EXL3OPT_INT8_POLICY", "all").strip()
    if "EXL3_PREFILL_INT8_POLICY" in os.environ or "EXL3_PREFILL_INT8_FP16" in os.environ:
        os.environ.setdefault("EXL3OPT_INT8_POLICY_EFFECTIVE", "caller")
        return
    if sel in ("all", "none", ""):
        sel = "none"
    elif sel == "fp16":
        os.environ.setdefault("EXL3_PREFILL_INT8", "0")
    else:
        os.environ["EXL3_PREFILL_INT8_POLICY"] = POLICIES.get(sel, sel)
    os.environ["EXL3OPT_INT8_POLICY_EFFECTIVE"] = sel


_apply_int8_policy()
