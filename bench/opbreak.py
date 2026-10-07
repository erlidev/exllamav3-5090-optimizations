"""Per-op prefill breakdown and energy (19-prefill-gap-ninfer).

Two modes:

`python -m bench.opbreak capture --past P --chunks N [--group G]` (run under
`nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi`): prefills positions 0..P unprofiled (production grouping),
then captures chunks P..P+N*2048 run layer-major in groups of G (NVTX "grp:<i>" per group, so the analyzer can skip the
first group after the profiler-start idle gap, whose clock is boosted) with NVTX ranges around every TransformerBlock /
Attention / GatedDeltaNet / GatedMLP / Linear / norm forward (range text = "<kind>:<module key>"), so
`bench/nsys_ops.py` can attribute every kernel to (layer, op). NVTX pushes are host-side only; prefill stays
GPU-bound.

`python -m bench.opbreak energy --lengths 2048,8192,32768,131072 [--reps 2]`: each length as its own prefill from
position 0 (as `prefill_ab --separate`) with NVML sampled every 50 ms: total-energy counter delta (mJ) over the pass,
mean power / SM clock while busy, clock-event reasons -> J/token. One `ENERGY {...}` JSON line.

`python -m bench.opbreak nvmllog --out FILE [--dt 0.05]`: NVML logger (t, energy mJ, power W, SM MHz, temp, reasons)
until SIGTERM/SIGINT; used next to another process (ninfer) on the same GPU.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import statistics
import threading
import time


class Nvml:
    def __init__(self):
        self.nv = ctypes.CDLL("libnvidia-ml.so.1")
        self.nv.nvmlInit_v2()
        self.h = ctypes.c_void_p()
        self.nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.h))

    class _FV(ctypes.Structure):
        _fields_ = [("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                    ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_uint), ("nvmlReturn", ctypes.c_uint),
                    ("value", ctypes.c_ulonglong)]

    def energy_mj(self) -> int:
        e = ctypes.c_ulonglong()
        self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h, ctypes.byref(e))
        return e.value

    def sample(self):
        c = ctypes.c_uint()
        self.nv.nvmlDeviceGetClockInfo(self.h, 1, ctypes.byref(c))
        f = self._FV()
        f.fieldId = 186   # NVML_FI_DEV_POWER_INSTANT (mW)
        self.nv.nvmlDeviceGetFieldValues(self.h, 1, ctypes.byref(f))
        t = ctypes.c_uint()
        self.nv.nvmlDeviceGetTemperature(self.h, 0, ctypes.byref(t))
        r = ctypes.c_ulonglong()
        self.nv.nvmlDeviceGetCurrentClocksEventReasons(self.h, ctypes.byref(r))
        return time.time(), self.energy_mj(), f.value / 1000.0, c.value, t.value, r.value


class Sampler:
    def __init__(self, nv: Nvml, dt: float = 0.05):
        self.nv, self.dt, self.rows, self.stop = nv, dt, [], False

    def run(self):
        while not self.stop:
            self.rows.append(self.nv.sample())
            time.sleep(self.dt)

    def __enter__(self):
        self.th = threading.Thread(target = self.run, daemon = True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.th.join()


def install_nvtx():
    import torch
    from exllamav3.modules import transformer, attn, gated_delta_net, mlp, linear, rmsnorm, gated_rmsnorm
    push, pop = torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop

    def wrap(cls, kind, name = "forward"):
        orig = getattr(cls, name, None)
        if orig is None:
            return

        def f(self, *a, **k):
            push(f"{kind}:{getattr(self, 'key', '?')}")
            try:
                return orig(self, *a, **k)
            finally:
                pop()
        setattr(cls, name, f)

    wrap(transformer.TransformerBlock, "blk")
    wrap(attn.Attention, "attn")
    wrap(gated_delta_net.GatedDeltaNet, "gdn")
    wrap(mlp.GatedMLP, "mlp")
    wrap(linear.Linear, "lin")
    wrap(rmsnorm.RMSNorm, "norm")
    wrap(gated_rmsnorm.GatedRMSNorm, "gnorm")
    # INT8 prefill fusions (23): entry points that bypass the forward()s above
    from exllamav3.modules.quant import exl3
    wrap(mlp.GatedMLP, "mlp", "forward_resid")
    wrap(rmsnorm.RMSNorm, "norm", "forward_q8")
    wrap(gated_rmsnorm.GatedRMSNorm, "gnorm", "forward_q8")
    wrap(exl3.LinearEXL3, "lin", "forward_int8_q")


def capture(args):
    import torch
    from .model import load
    from . import measure
    total = args.past + args.chunks * measure.CHUNK_SIZE
    L = load(cache_size = max(40960, total + 2048), mtp = False)
    group = args.group or measure.prefill_group_size(L)
    measure.measure_prefill(L, [8192], 1, separate = True)   # warmup (shapes, JIT; >= G chunks)
    model, cache = L.model, L.cache
    ids = measure.workload_ids(L.tokenizer, total)[:, :total]
    span = measure._rup(total)

    def make_params(start):
        return {"attn_mode": "flash_attn", "cache": cache, "past_len": start, "batch_shape": (1, span),
                "recurrent_states": state}

    with torch.inference_mode():
        state = [cache.get_test_state(0)]
        if args.past:
            measure.prefill_chunks(model, ids, make_params, 0, args.past, measure.CHUNK_SIZE,
                                   measure.prefill_group_size(L))
        torch.cuda.synchronize()
        install_nvtx()
        grp = {"n": 0}
        for name in ("prefill", "prefill_group"):
            f0 = getattr(model, name)

            def fg(*a, _f0 = f0, **k):
                torch.cuda.nvtx.range_push(f"grp:{grp['n']}")
                grp["n"] += 1
                try:
                    return _f0(*a, **k)
                finally:
                    torch.cuda.nvtx.range_pop()
            setattr(model, name, fg)
        torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"capture:past={args.past},chunks={args.chunks},group={group}")
        t0 = time.perf_counter()
        measure.prefill_chunks(model, ids, make_params, args.past, total, measure.CHUNK_SIZE, group)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()
        state[0].free()
    print("OPBREAK " + json.dumps({"past": args.past, "chunks": args.chunks, "group": group, "wall_s": dt,
                                   "tok_s": args.chunks * measure.CHUNK_SIZE / dt}))


def energy(args):
    import torch
    from .model import load
    from . import measure
    lengths = [int(x) for x in args.lengths.split(",")]
    L = load(cache_size = max(40960, max(lengths) + 2048), mtp = False)
    measure.measure_prefill(L, [8192], 1, separate = True)
    nv = Nvml()
    out = {}
    for n in lengths:
        reps = []
        for _ in range(args.reps):
            time.sleep(args.cool)
            # short prefills: repeat back-to-back so the 50 ms / counter granularity is small vs the window
            k = max(1, int(3.0 * 6000 / n)) if n <= 8192 else 1
            torch.cuda.synchronize()
            with Sampler(nv) as s:
                e0, t0 = nv.energy_mj(), time.perf_counter()
                for _ in range(k):
                    measure.prefill_pass(L, n, [n], span = measure._rup(max(lengths)))
                torch.cuda.synchronize()
                e1, t1 = nv.energy_mj(), time.perf_counter()
            busy = [r for r in s.rows if r[2] > 150]
            j = (e1 - e0) / 1000.0
            reps.append({"k": k, "s": t1 - t0, "tok_s": k * n / (t1 - t0), "J": j, "J_per_tok": j / (k * n),
                         "W_counter": j / (t1 - t0),
                         "W_mean": statistics.mean(r[2] for r in busy) if busy else None,
                         "mhz_mean": statistics.mean(r[3] for r in busy) if busy else None,
                         "temp_max": max((r[4] for r in busy), default = None),
                         "reasons": sorted({hex(r[5]) for r in busy})})
        out[n] = reps
    print("ENERGY " + json.dumps({"env": {k: v for k, v in os.environ.items() if k.startswith("EXL3")},
                                  "group": measure.prefill_group_size(L), "result": out}))


def nvmllog(args):
    nv = Nvml()
    stop = {"v": False}

    def h(*_):
        stop["v"] = True
    signal.signal(signal.SIGTERM, h)
    signal.signal(signal.SIGINT, h)
    with open(args.out, "w") as f:
        while not stop["v"]:
            f.write(json.dumps(nv.sample()) + "\n")
            f.flush()
            time.sleep(args.dt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest = "cmd", required = True)
    c = sub.add_parser("capture")
    c.add_argument("--past", type = int, default = 0)
    c.add_argument("--chunks", type = int, default = 1)
    c.add_argument("--group", type = int, default = 0)
    e = sub.add_parser("energy")
    e.add_argument("--lengths", default = "2048,8192,32768,131072")
    e.add_argument("--reps", type = int, default = 2)
    e.add_argument("--cool", type = float, default = 5.0)
    g = sub.add_parser("nvmllog")
    g.add_argument("--out", required = True)
    g.add_argument("--dt", type = float, default = 0.05)
    a = ap.parse_args()
    {"capture": capture, "energy": energy, "nvmllog": nvmllog}[a.cmd](a)


if __name__ == "__main__":
    main()
