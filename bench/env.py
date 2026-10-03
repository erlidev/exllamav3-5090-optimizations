"""Environment snapshot recorded with every result: git state, GPU state, versions, env vars."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ENV_VARS = (
    "TORCH_CUDA_ARCH_LIST", "MAX_JOBS", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "PYTORCH_CUDA_ALLOC_CONF",
    "CUDA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING", "CUDA_MODULE_LOADING", "NVIDIA_TF32_OVERRIDE",
    "PYTHONPATH", "EXL3OPT_HOST", "EXLLAMAV3_TUNE_CACHE", "EXL3_INT8_GEMV", "EXL3_INT8_GEMV_MAX_K",
)


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output = True, text = True, timeout = 20).stdout.strip()
    except Exception:
        return None


def git_info() -> dict:
    """Git state. Locally from git; in the container from .gitinfo.json written by scripts/sync.sh."""
    if (ROOT / ".git").exists():
        sha = _run(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
        dirty = _run(["git", "-C", str(ROOT), "status", "--porcelain"]) or ""
        dirty_files = [l for l in dirty.splitlines() if not l[3:].startswith("results/")]
        diff = (_run(["git", "-C", str(ROOT), "diff", "HEAD"]) or "").encode()
        return {"commit": sha, "dirty_files": len(dirty_files),
                "diff_hash": hashlib.sha256(diff).hexdigest()[:16], "source": "git"}
    p = ROOT / ".gitinfo.json"
    if p.exists():
        d = json.loads(p.read_text())
        d["source"] = "sync.sh"
        return d
    return {"commit": None, "source": "unknown"}


def source_hash() -> str:
    """Content hash of the exllamav3 python + extension sources actually present (independent of git)."""
    h = hashlib.sha256()
    base = ROOT / "exllamav3" / "exllamav3"
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h", ".c") and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(base)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


GPU_QUERY = ("name,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.draw,"
             "power.limit,power.default_limit,temperature.gpu,fan.speed,memory.used,memory.total,"
             "utilization.gpu,persistence_mode,clocks_throttle_reasons.active")


def gpu_state() -> dict:
    out = _run(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"])
    if not out:
        return {}
    vals = [v.strip() for v in out.splitlines()[0].split(",")]
    d = dict(zip(GPU_QUERY.split(","), vals))
    procs = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    d["compute_apps"] = [p for p in (procs or "").splitlines() if p.strip()]
    return d


def other_gpu_processes(state: dict) -> list[str]:
    """Compute apps on the GPU that are not this process (pid namespaces differ, so match by memory only)."""
    return state.get("compute_apps", [])


def versions() -> dict:
    import torch
    d = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "nvcc": (_run(["nvcc", "--version"]) or "").splitlines()[-1:] or None,
    }
    for mod in ("triton", "fla", "flash_attn", "tokenizers", "numpy"):
        try:
            m = __import__(mod)
            d[mod] = getattr(m, "__version__", "?")
        except Exception:
            d[mod] = None
    try:
        from exllamav3.version import __version__ as v
        d["exllamav3"] = v
    except Exception:
        d["exllamav3"] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        d["device"] = {"name": p.name, "cc": f"{p.major}.{p.minor}", "sms": p.multi_processor_count,
                       "mem_gb": round(p.total_memory / 1024**3, 2)}
    return d


def prefill_int8() -> dict | None:
    """Effective INT8 prefill setting (exllamav3/modules/quant/exl3_int8.py): on/off on this device + FP16 keep-list"""
    try:
        import torch
        from exllamav3.modules.quant import exl3_int8
        d = exl3_int8.describe()
        d["active_on_device0"] = bool(torch.cuda.is_available() and exl3_int8.enabled(torch.device("cuda", 0)))
        d["policy"] = os.environ.get("EXL3OPT_INT8_POLICY_EFFECTIVE")
        d["policy_file"] = os.environ.get("EXL3_PREFILL_INT8_POLICY")
        return d
    except Exception as e:  # older trees
        return {"error": str(e)}


def snapshot() -> dict:
    return {
        "git": git_info(),
        "exllamav3_source_hash": source_hash(),
        "hostname": platform.node(),
        # all EXL3* / EXL3OPT* toggles plus the fixed list above
        "env": {k: v for k, v in sorted(os.environ.items())
                if k in ENV_VARS or k.startswith("EXL3_") or k.startswith("EXL3OPT_")},
        "prefill_int8": prefill_int8(),
        "versions": versions(),
    }
