"""SM clock telemetry inside a prefill (18-prefill-attention-v2).

NVML / nvidia-smi refresh clocks and power only every ~500 ms on this driver, far coarser than one kernel (attention
is ~1-40 ms per layer and chunk). This tool measures the SM clock in-stream instead: a 1-thread probe kernel spins
for a fixed number of SM cycles (clock64) and records %globaltimer around it, so cycles / ns = the SM clock while it
ran. Probes are launched before and after every prefill attention call and before every Linear forward, so the
interval between consecutive probes is the GPU time of that segment (attention kernel, one projection's GEMM path,
...) and each probe gives the clock at that point. NVML power/energy (500 ms granularity) is sampled alongside.

`python -m bench.clock_probe --length 32768 [--cycles 8192] [--tag T]` (env toggles as usual, e.g.
EXL3_QATTN_PREFILL=0 / EXL3_QATTN_PF_V2=0) -> one JSON line `CLOCKPROBE {...}` with per-segment-kind summaries:
count, total ms, mean SM MHz at the segment start, and the same split by "first segment after attention" vs others.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import threading
import time

import torch

_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void probe_kernel(unsigned long long* out, int idx, long long cycles)
{
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    long long c0 = clock64(), c;
    do { c = clock64(); } while (c - c0 < cycles);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    out[idx * 3 + 0] = t0;
    out[idx * 3 + 1] = t1;
    out[idx * 3 + 2] = (unsigned long long) (c - c0);
}
void probe(torch::Tensor out, int64_t idx, int64_t cycles)
{
    probe_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*) out.data_ptr(), (int) idx, cycles);
}
"""
_ext = None


def _load():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        _ext = load_inline("exl3opt_clock_probe", cpp_sources = "void probe(torch::Tensor out, int64_t idx, int64_t cycles);",
                           cuda_sources = _SRC, functions = ["probe"], verbose = False)
    return _ext


class Probes:
    def __init__(self, n_max: int = 400000, cycles: int = 8192):
        self.buf = torch.zeros(n_max * 3, dtype = torch.int64, device = "cuda")
        self.tags = []
        self.cycles = cycles
        self.n_max = n_max
        self.ext = _load()

    def mark(self, tag: str):
        if len(self.tags) < self.n_max:
            self.ext.probe(self.buf, len(self.tags), self.cycles)
            self.tags.append(tag)

    def read(self) -> list[tuple]:
        torch.cuda.synchronize()
        b = self.buf[: len(self.tags) * 3].view(-1, 3).cpu().tolist()
        return [(t, r[0], r[1], r[2] / max(1, r[1] - r[0]) * 1000.0) for t, r in zip(self.tags, b)]


class NvmlSampler:
    """Power (instant field, mW) / SM clock / temperature every `dt` s via NVML (driver refresh ~500 ms)."""

    def __init__(self, dt: float = 0.05):
        self.nv = ctypes.CDLL("libnvidia-ml.so.1")
        self.nv.nvmlInit_v2()
        self.h = ctypes.c_void_p()
        self.nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.h))
        self.dt = dt
        self.samples = []
        self.stop = False

    class _FV(ctypes.Structure):
        _fields_ = [("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                    ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_uint), ("nvmlReturn", ctypes.c_uint),
                    ("value", ctypes.c_ulonglong)]

    def one(self):
        c = ctypes.c_uint()
        self.nv.nvmlDeviceGetClockInfo(self.h, 1, ctypes.byref(c))
        f = self._FV()
        f.fieldId = 186   # NVML_FI_DEV_POWER_INSTANT
        self.nv.nvmlDeviceGetFieldValues(self.h, 1, ctypes.byref(f))
        t = ctypes.c_uint()
        self.nv.nvmlDeviceGetTemperature(self.h, 0, ctypes.byref(t))
        r = ctypes.c_ulonglong()
        self.nv.nvmlDeviceGetCurrentClocksEventReasons(self.h, ctypes.byref(r))
        return time.perf_counter(), c.value, f.value / 1000.0, t.value, r.value

    def run(self):
        while not self.stop:
            self.samples.append(self.one())
            time.sleep(self.dt)

    def __enter__(self):
        self.th = threading.Thread(target = self.run, daemon = True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.th.join()


def install(pr: Probes):
    """Probe around prefill attention (qattn or Triton) and before each Linear forward."""
    from exllamav3.modules.attention_fn import qattn, triton_paged
    from exllamav3.modules import linear

    def wrap(fn, tag):
        def w(*a, **k):
            pr.mark("attn")
            r = fn(*a, **k)
            pr.mark("attn_end")
            return r
        return w

    qattn.qattn_prefill = wrap(qattn.qattn_prefill, "qattn")
    triton_paged.paged_attn_triton_prefill = wrap(triton_paged.paged_attn_triton_prefill, "triton")
    fwd = linear.Linear.forward

    def lf(self, x, params, *a, **k):
        if x.dim() >= 2 and x.numel() // x.shape[-1] > 16:
            pr.mark("lin:" + self.key.split(".")[-1])
        return fwd(self, x, params, *a, **k)
    linear.Linear.forward = lf


def summarize(marks: list[tuple]) -> dict:
    """Segment i = marks[i] .. marks[i+1] (GPU time incl. the probe), keyed by the starting tag; 'after_attn' = the
    segment that starts at an attn_end probe, i.e. what runs right after the attention kernel."""
    seg = {}
    for i in range(len(marks) - 1):
        tag, t0, _, mhz = marks[i]
        dt = (marks[i + 1][1] - t0) / 1e6
        if dt > 1000:   # host gap between passes
            continue
        seg.setdefault(tag, []).append((dt, mhz))
    out = {}
    for tag, v in seg.items():
        out[tag] = {"n": len(v), "ms": round(sum(d for d, _ in v), 2), "mhz": round(statistics.mean(m for _, m in v), 1),
                    "mhz_p10": round(sorted(m for _, m in v)[len(v) // 10], 1)}
    # clock inside attention vs at its end, and the projection right after attention (o_proj) vs the same
    # projection type elsewhere
    att = [m for m in marks if m[0] == "attn"]
    out["_attn_start_mhz"] = round(statistics.mean(m[3] for m in att), 1) if att else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type = int, default = 32768)
    ap.add_argument("--cycles", type = int, default = 8192)
    ap.add_argument("--tag", default = "")
    ap.add_argument("--dump", default = None, help = "write all probe rows (tag, t0, t1, MHz) as JSON")
    args = ap.parse_args()
    from .model import load
    from . import measure
    L = load(cache_size = max(40960, args.length + 2048), mtp = False)
    # warmup (shapes, JIT) without probes
    measure.measure_prefill(L, [args.length], 1, separate = True)
    pr = Probes(cycles = args.cycles)
    install(pr)
    pr.mark("start")
    with NvmlSampler() as nv:
        t0 = time.perf_counter()
        r = measure.prefill_pass(L, args.length, [args.length], span = measure._rup(args.length))
        wall = time.perf_counter() - t0
    pr.mark("end")
    marks = pr.read()
    s = summarize(marks)
    busy = [x for x in nv.samples if x[2] > 100]
    res = {"tag": args.tag, "length": args.length, "env": {k: v for k, v in os.environ.items() if k.startswith("EXL3")},
           "tok_s_probed": round(r[args.length], 1), "wall_s": round(wall, 3), "probes": len(marks),
           "probe_cycles": args.cycles, "segments": s,
           "nvml": {"power_w_mean": round(statistics.mean(x[2] for x in busy), 1) if busy else None,
                    "sm_mhz_mean": round(statistics.mean(x[1] for x in busy), 1) if busy else None,
                    "temp_max": max((x[3] for x in busy), default = None),
                    "reasons": sorted({hex(x[4]) for x in busy})}}
    print("CLOCKPROBE " + json.dumps(res))
    if args.dump:
        with open(args.dump, "w") as f:
            json.dump({"marks": marks, "nvml": nv.samples}, f)


if __name__ == "__main__":
    main()
