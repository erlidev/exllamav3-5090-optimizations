"""Benchmark harness package. Importing it (any `python -m bench...`) applies the bench's production defaults before
exllamav3 is imported:

INT8 prefill policy (production config, user decision 2026-10-03: l9 partial-INT8, chunk 2048). Selected with
EXL3OPT_INT8_POLICY:
  unset / "l9"  EXL3_PREFILL_INT8_POLICY = policies/swift-1.5-qwen3.8-27b-exl3-4.50bpw_int8_l9.json (default)
  "all"         all-INT8 (no keep-list; kernel-level work)
  "fp16"        EXL3_PREFILL_INT8=0 (FP16 prefill path)
  <path>        any policy file
A caller that sets EXL3_PREFILL_INT8_POLICY or EXL3_PREFILL_INT8_FP16 itself (even empty) is left alone. The model's
layer indices live only in the policy file, never in exllamav3 code."""
from __future__ import annotations

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICIES = {"l9": os.path.join(_ROOT, "policies", "swift-1.5-qwen3.8-27b-exl3-4.50bpw_int8_l9.json")}


def _apply_int8_policy():
    sel = os.environ.get("EXL3OPT_INT8_POLICY", "l9").strip()
    if "EXL3_PREFILL_INT8_POLICY" in os.environ or "EXL3_PREFILL_INT8_FP16" in os.environ:
        os.environ.setdefault("EXL3OPT_INT8_POLICY_EFFECTIVE", "caller")
        return
    if sel == "all":
        pass
    elif sel == "fp16":
        os.environ.setdefault("EXL3_PREFILL_INT8", "0")
    else:
        os.environ["EXL3_PREFILL_INT8_POLICY"] = POLICIES.get(sel, sel)
    os.environ["EXL3OPT_INT8_POLICY_EFFECTIVE"] = sel


_apply_int8_policy()
