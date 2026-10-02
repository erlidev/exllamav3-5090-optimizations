"""`python -m bench kernels [--m 1,2,4,5,8,16,64,2048] [--iters N]`

Model-free microbench of the EXL3 linear layers at this model's real shapes, using the real quantized tensors
loaded from the model files (one GDN layer, one full-attention layer, their MLPs, and the LM head). Each layer is
loaded alone, called through the normal Linear.forward (so the same kernel selection as in the model), and timed
with CUDA events. Primary number: trimmed-mean per-call kernel time (CUPTI records) with L2 flushed (by a 256 MB read) before each call (what a decode step sees);
also the L2-hot back-to-back time. Reports us/call, effective weight bandwidth (cold) and TFLOP/s."""
from __future__ import annotations

import statistics
import time

import torch

from . import env, report
from .model import DEFAULT_MODEL

# (label, module key suffix). Layer 0 is a Gated DeltaNet layer, layer 3 a full-attention layer.
TARGETS = [
    ("gdn.in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv"),
    ("gdn.in_proj_z", "model.language_model.layers.0.linear_attn.in_proj_z"),
    ("gdn.out_proj", "model.language_model.layers.0.linear_attn.out_proj"),
    ("attn.q_proj", "model.language_model.layers.3.self_attn.q_proj"),
    ("attn.k_proj", "model.language_model.layers.3.self_attn.k_proj"),
    ("attn.v_proj", "model.language_model.layers.3.self_attn.v_proj"),
    ("attn.o_proj", "model.language_model.layers.3.self_attn.o_proj"),
    ("mlp.gate_proj", "model.language_model.layers.0.mlp.gate_proj"),
    ("mlp.up_proj", "model.language_model.layers.0.mlp.up_proj"),
    ("mlp.down_proj", "model.language_model.layers.0.mlp.down_proj"),
    ("lm_head", "lm_head"),
    # 5-bit variants of the big layers (layer 0 is K3/K4; most of the decode GEMV time is K4/K5 MLP + qkv)
    ("gdn29.in_proj_qkv.k5", "model.language_model.layers.29.linear_attn.in_proj_qkv"),
    ("mlp36.gate_proj.k5", "model.language_model.layers.36.mlp.gate_proj"),
    ("mlp29.down_proj.k5", "model.language_model.layers.29.mlp.down_proj"),
]


def _find_linears(model) -> dict:
    from exllamav3.modules import Linear
    out = {}

    def walk(m):
        for s in m.modules:
            if isinstance(s, Linear):
                out[s.key] = s
            walk(s)
    for m in model.modules:
        if isinstance(m, Linear):
            out[m.key] = m
        walk(m)
    return out


def _weight_bytes(inner) -> int:
    n = 0
    for name in ("trellis", "weight", "suh", "svh", "bias"):
        t = getattr(inner, name, None)
        if isinstance(t, torch.Tensor) and t.device.type == "cuda":
            n += t.numel() * t.element_size()
    return n


_flush_buf = None
_flush_out = None


def _flush_l2():
    """Evict the L2 by READING 256 MB, so the next call reads its weights from DRAM (the 5090's L2 is 96 MB; in
    the real model a layer's weights are never L2-resident on the next decode step). A read leaves the L2 full of
    clean lines, as in a decode step (weights are read-only). An earlier version zeroed the buffer instead, which
    left ~96 MB of dirty lines that every timed call first had to write back: that inflated M=1 times by 10-70%
    (out_proj K5: 30.5 vs 18.7 us) and made the cold numbers disagree with the in-model kernel times."""
    global _flush_buf, _flush_out
    if _flush_buf is None:
        _flush_buf = torch.ones(64 * 1024**2, dtype = torch.float, device = "cuda:0")
        _flush_out = torch.empty((), dtype = torch.float, device = "cuda:0")
    torch.sum(_flush_buf, dim = 0, out = _flush_out)


@torch.inference_mode()
def bench_linear(lin, m: int, iters: int) -> dict:
    x = torch.randn((1, m, lin.in_features), dtype = torch.half, device = "cuda:0") * 0.5
    for _ in range(5):
        lin.forward(x, {})
    torch.cuda.synchronize()

    # Cold: L2 flushed before every call. Timed from the CUPTI kernel records (torch.profiler): CUDA event pairs on
    # this GPU/driver have ~2 us granularity and add the launch gap, too coarse for 15-40 us kernels. Per call =
    # sum of the device durations of the kernels between two flushes (excludes inter-kernel gaps).
    from torch.profiler import profile, ProfilerActivity
    dev_type = torch.autograd.DeviceType.CUDA
    _flush_l2()  # allocate the flush buffer outside the profiled region (its first kernel must be the flush)
    with profile(activities = [ProfilerActivity.CUDA]) as prof:
        _flush_l2()
        torch.cuda.synchronize()
        for _ in range(iters):
            _flush_l2()
            lin.forward(x, {})
        torch.cuda.synchronize()
    kev = sorted((e for e in prof.events() if e.device_type == dev_type and "Memset" not in e.name),
                 key = lambda e: e.time_range.start)
    flush_name = kev[0].name
    cold, cur = [], None
    for e in kev[1:]:
        if e.name == flush_name:
            if cur is not None:
                cold.append(cur)
            cur = 0.0
        elif cur is not None:
            cur += e.time_range.end - e.time_range.start
    if cur is not None:
        cold.append(cur)
    cold.sort()

    # Hot: back-to-back calls (weights may stay L2-resident; this is the upper bound, not the decode reality)
    hot, cpu = [], []
    for _ in range(3):
        e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        t0 = time.perf_counter()
        e0.record()
        for _ in range(iters):
            lin.forward(x, {})
        e1.record()
        cpu.append((time.perf_counter() - t0) / iters * 1e6)
        torch.cuda.synchronize()
        hot.append(e0.elapsed_time(e1) / iters * 1000)
    # Primary: 10%-trimmed mean of the per-call kernel time
    trim = len(cold) // 10
    us = statistics.mean(cold[trim:len(cold) - trim])
    wb = _weight_bytes(lin.inner)
    return {
        "us": us,
        "us_median": statistics.median(cold),
        "us_p10": cold[len(cold) // 10],
        "us_p90": cold[(len(cold) * 9) // 10],
        "us_hot": statistics.median(hot),
        "cpu_launch_us": statistics.median(cpu),
        "gbps": wb / (us * 1e-6) / 1e9,
        "tflops": 2 * m * lin.in_features * lin.out_features / (us * 1e-6) / 1e12,
    }


def main(args) -> int:
    from exllamav3 import Config, Model
    ms = [int(v) for v in args.m.split(",")]
    t0 = time.perf_counter()
    config = Config.from_directory(DEFAULT_MODEL)
    model = Model.from_config(config)
    lins = _find_linears(model)
    dev = torch.device("cuda:0")
    entries = []
    rows = []
    for label, key in TARGETS:
        lin = lins[key]
        lin.load(dev)
        inner = lin.inner
        K = getattr(inner, "K", None)
        wb = _weight_bytes(inner)
        for m in ms:
            iters = args.iters if m <= 64 else max(10, args.iters // 5)
            r = bench_linear(lin, m, iters)
            e = {"layer": label, "key": key, "in": lin.in_features, "out": lin.out_features, "K": K,
                 "quant": lin.quant_type, "weight_mb": round(wb / 1e6, 2), "m": m, **{k: round(v, 3) for k, v in r.items()}}
            entries.append(e)
            rows.append([label, f"{lin.in_features}x{lin.out_features}", K, m, f"{r['us']:.1f}", f"{r['gbps']:.0f}",
                         f"{r['tflops']:.2f}", f"{r['us_hot']:.1f}", f"{r['cpu_launch_us']:.1f}"])
        lin.unload()
        torch.cuda.empty_cache()

    print(report._tab(rows, ["layer", "in x out", "K", "M", "us (cold)", "GB/s", "TFLOP/s", "us (L2-hot)", "cpu us"]))
    res = {"kind": "kernels", "timestamp": report.timestamp(), "tag": args.tag, "ms": ms, "iters": args.iters,
           "env": env.snapshot(), "gpu": env.gpu_state(), "entries": entries,
           "total_s": round(time.perf_counter() - t0, 1)}
    path = report.write_result(res, subdir = "kernels", tag = args.tag or "kernels")
    print(f"wrote {path.relative_to(report.ROOT)} ({res['total_s']} s)")
    if args.compare:
        print(compare_kernels(report.load_result(args.compare), res))
    return 0


def compare_kernels(a: dict, b: dict) -> str:
    """Per (layer, M) latency delta. Kernel microbench noise is not calibrated; treat < 2% as neutral."""
    idx = {(e["layer"], e["m"]): e for e in a["entries"]}
    rows = []
    for e in b["entries"]:
        o = idx.get((e["layer"], e["m"]))
        if not o:
            continue
        d = (e["us"] - o["us"]) / o["us"]
        v = "~" if abs(d) <= 0.02 else ("+ faster" if d < 0 else "- slower")
        rows.append([e["layer"], e["m"], f"{o['us']:.1f}", f"{e['us']:.1f}", f"{d * 100:+.1f}%", v])
    return report._tab(rows, ["layer", "M", "base us", "new us", "delta", ""])
