"""INT8 prefill GEMM (igemm_tma.cu): correctness vs an FP32 reference + throughput at the model's projection shapes.

`python -m bench.igemm_test [--m 2048,1500,4096,256] [--cfgs 0,1,2] [--sustain 3.0] [--no-time]`
Correctness: random INT8 operands and scales; igemm output vs the dequantized FP32 GEMM (TF32 off), all epilogues,
SwiGLU vs two plain INT8 GEMMs + silu_mul (bit-identical expected). Timing: back-to-back CUDA events, each kernel run
for `--sustain` seconds (the 475 W power cap sets the clock of sustained GEMMs), vs cuBLASLt INT8 (torch._int_mm, no
scales) and the FP16 TMA GEMM (hgemm_tma)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import torch

from exllamav3.ext import exllamav3_ext as ext

torch.backends.cuda.matmul.allow_tf32 = False

SHAPES = [  # (name, N, K)
    ("mlp.gate/up", 17408, 5120),
    ("mlp.down", 5120, 17408),
    ("gdn.qkv", 10240, 5120),
    ("gdn.z", 6144, 5120),
    ("gdn.out/attn.o", 5120, 6144),
    ("attn.q", 12288, 5120),
    ("attn.k/v", 1024, 5120),
]


def operands(M, N, K, dev = "cuda", seed = 0):
    g = torch.Generator(device = dev).manual_seed(seed)
    xq = torch.randint(-127, 128, (M, K), device = dev, dtype = torch.int8, generator = g)
    wq = torch.randint(-127, 128, (N, K), device = dev, dtype = torch.int8, generator = g)
    sa = torch.rand((K // 128, M), device = dev, generator = g) * 1e-3 + 1e-4
    sw = torch.rand((K // 128, N), device = dev, generator = g) * 1e-3 + 1e-4
    return xq, sa, wq, sw


def fo_row(m):
    r = m & 127
    return (m & ~127) + ((r >> 6) * 8 + (r & 7)) * 8 + ((r >> 4) & 3) * 2 + ((r >> 3) & 1)


def fo_col(n):
    c = n & 127
    return (n & ~127) + ((c >> 5) * 4 + ((c >> 1) & 3)) * 8 + ((c >> 3) & 3) * 2 + (c & 1)


def to_layout(sa, sw):
    """Natural [K/128, M] / [K/128, N] scales -> the kernel's block-scale layout (igemm_layout.cuh): fragment order
    with 128-row padding unless EXL3_IGEMM_FO=0"""
    if os.environ.get("EXL3_IGEMM_FO", "1") == "0":
        return sa, sw
    kb, M = sa.shape
    N = sw.shape[1]
    sap = torch.zeros((kb, (M + 127) // 128 * 128), device = sa.device)
    sap[:, fo_row(torch.arange(M, device = sa.device))] = sa
    swp = torch.empty_like(sw)
    swp[:, fo_col(torch.arange(N, device = sw.device))] = sw
    return sap, swp


def reference(xq, sa, wq, sw):
    M, K = xq.shape
    N = wq.shape[0]
    a = (xq.float().view(M, K // 128, 128) * sa.t().unsqueeze(-1)).view(M, K)
    b = (wq.float().view(N, K // 128, 128) * sw.t().unsqueeze(-1)).view(N, K)
    return a @ b.t()


def timeit(fn, seconds):
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    e0.record(); fn(); e1.record(); torch.cuda.synchronize()
    one = max(e0.elapsed_time(e1), 1e-3)
    iters = max(5, int(seconds * 1000 / one))
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters * 1e3  # us


def smi():
    try:
        q = "clocks.sm,power.draw,temperature.gpu"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output = True, text = True, timeout = 5).stdout.strip()
        return out
    except Exception:
        return ""


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default = "2048,1500,4096,256")
    ap.add_argument("--cfgs", default = "0,1,2")
    ap.add_argument("--sustain", type = float, default = 2.0)
    ap.add_argument("--no-time", action = "store_true")
    ap.add_argument("--shapes", default = "")
    args = ap.parse_args()
    cfgs = [int(c) for c in args.cfgs.split(",")]
    Ms = [int(m) for m in args.m.split(",")]
    shapes = [s for s in SHAPES if not args.shapes or s[0] in args.shapes.split(",")]
    ok_all = True

    # Correctness
    for name, N, K in shapes:
        for M in Ms:
            xq, sa, wq, sw = operands(M, N, K)
            ref = reference(xq, sa, wq, sw)
            sa, sw = to_layout(sa, sw)
            scale = ref.abs().max().item()
            for cfg in cfgs:
                c32 = torch.empty(M, N, device = "cuda")
                if not ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, c32, 1, 0.0, cfg):
                    print(f"{name:16s} M={M:5d} cfg{cfg}: not covered"); continue
                err = (c32 - ref).abs().max().item() / scale
                c16 = torch.empty(M, N, device = "cuda", dtype = torch.half)
                ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, c16, 0, 0.0, cfg)
                same16 = torch.equal(c16, c32.half())
                cadd = torch.ones(M, N, device = "cuda")
                ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, cadd, 2, 0.0, cfg)
                sameadd = torch.equal(cadd, c32 + 1.0)
                good = err < 1e-5 and same16 and sameadd
                ok_all &= good
                print(f"{name:16s} M={M:5d} cfg{cfg}: max rel err {err:.2e}  f16==half(f32) {same16}  "
                      f"add exact {sameadd}  {'OK' if good else 'FAIL'}")
        if name == "mlp.gate/up":
            for M in Ms:
                xq, sa, wq, sw = operands(M, N, K, seed = 1)
                xq2, sa2, wq2, sw2 = operands(M, N, K, seed = 2)
                sa, sw = to_layout(sa, sw)
                sa2, sw2 = to_layout(sa2, sw2)
                for lim in (0.0, 8.0):
                    g16 = torch.empty(M, N, device = "cuda", dtype = torch.half)
                    u16 = torch.empty_like(g16)
                    ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, g16, 0, 0.0, 0)
                    ext.igemm_tma(xq2, sa2, wq2, sw2, None, None, None, None, u16, 0, 0.0, 0)
                    zr = torch.empty_like(g16)
                    ext.silu_mul(g16, u16, zr, lim)
                    for cfg in (3, 4):
                        z = torch.empty_like(g16)
                        cov = ext.igemm_tma(xq, sa, wq, sw, xq2, sa2, wq2, sw2, z, 3, lim, cfg)
                        same = cov and torch.equal(z, zr)
                        ok_all &= same
                        print(f"swiglu M={M:5d} lim={lim} cfg{cfg}: covered {cov} bit-identical {same}")
    print("CORRECTNESS", "PASS" if ok_all else "FAIL")
    if args.no_time:
        return

    # Throughput (M = first of --m)
    M = Ms[0]
    rows = []
    for name, N, K in shapes:
        xq, sa, wq, sw = operands(M, N, K)
        sa, sw = to_layout(sa, sw)
        c16 = torch.empty(M, N, device = "cuda", dtype = torch.half)
        flop = 2 * M * N * K
        r = {"shape": name, "M": M, "N": N, "K": K}
        for cfg in cfgs:
            us = timeit(lambda: ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, c16, 0, 0.0, cfg), args.sustain)
            r[f"igemm_cfg{cfg}"] = round(flop / us / 1e6, 1); r[f"igemm_cfg{cfg}_smi"] = smi()
        if name == "mlp.gate/up":
            xq2, sa2, wq2, sw2 = operands(M, N, K, seed = 2)
            sa2, sw2 = to_layout(sa2, sw2)
            for cfg in (3, 4):
                us = timeit(lambda: ext.igemm_tma(xq, sa, wq, sw, xq2, sa2, wq2, sw2, c16, 3, 0.0, cfg), args.sustain)
                r[f"swiglu_cfg{cfg}"] = round(2 * flop / us / 1e6, 1); r[f"swiglu_cfg{cfg}_smi"] = smi()
        wt = wq.t()   # [K, N] column-major view for _int_mm (B must be column-major for cuBLASLt INT8)
        us = timeit(lambda: torch._int_mm(xq, wt), args.sustain)
        r["cublas_int8"] = round(flop / us / 1e6, 1); r["cublas_int8_smi"] = smi()
        a16 = (torch.randn(M, K, device = "cuda") * 0.5).half()
        b16 = (torch.randn(K, N, device = "cuda") * 0.02).half()
        us = timeit(lambda: ext.hgemm_recon(a16, b16, c16), args.sustain)
        r["fp16_tma"] = round(flop / us / 1e6, 1); r["fp16_tma_smi"] = smi()
        # auxiliary kernels: activation quant and INT8 reconstruct are timed in-model (bench.int8_layer_test)
        rows.append(r)
        print(json.dumps(r), flush = True)
    print("IGEMM " + json.dumps(rows))


if __name__ == "__main__":
    main()
