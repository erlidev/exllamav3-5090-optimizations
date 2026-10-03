"""Prefill GEMM microbenchmark: hgemm_f16acc (cp.async) vs hgemm_tma configurations at this model's projection shapes.

`python -m bench.hgemm_bench [--m 512,1024,2048] [--cfgs 0,1,2,3,4] [--iters 20]`
Checks bit-exactness of every hgemm_tma config against hgemm_f16acc and reports TFLOPS (CUDA events, back to back;
the weight operands are 10-180 MB, so the B stream is mostly L2-cold like in the model)."""
from __future__ import annotations

import argparse

import torch

SHAPES = [  # (name, N, K)
    ("mlp.gate/up", 17408, 5120),
    ("mlp.down", 5120, 17408),
    ("gdn.qkv", 10240, 5120),
    ("gdn.z", 6144, 5120),
    ("gdn.out/attn.o", 5120, 6144),
    ("attn.q", 12288, 5120),
    ("attn.k/v", 1024, 5120),
]


def timeit(fn, iters):
    for _ in range(3):
        fn()
    e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters * 1e3  # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default = "512,1024,2048,1500")
    ap.add_argument("--cfgs", default = "4,5,6")
    ap.add_argument("--iters", type = int, default = 20)
    ap.add_argument("--fp32-out", action = "store_true")
    args = ap.parse_args()
    from exllamav3.ext import exllamav3_ext as ext
    torch.manual_seed(0)
    cfgs = [int(c) for c in args.cfgs.split(",")]
    odt = torch.float if args.fp32_out else torch.half
    print(f"{'shape':16s} {'M':>5s} {'f16acc us':>10s} {'TF':>5s} " + " ".join(f"{'cfg' + str(c) + ' us':>10s} {'TF':>5s} {'eq':>3s}" for c in cfgs))
    tot = {c: 0.0 for c in ["ref"] + cfgs}
    for name, N, K in SHAPES:
        b = (torch.randn(K, N, device = "cuda") * 0.02).half()
        for M in [int(m) for m in args.m.split(",")]:
            a = torch.randn(M, K, device = "cuda").half()
            c_ref = torch.empty(M, N, device = "cuda", dtype = odt)
            ext.hgemm_f16acc(a, b, c_ref)
            t_ref = timeit(lambda: ext.hgemm_f16acc(a, b, c_ref), args.iters)
            flop = 2.0 * M * N * K
            row = f"{name:16s} {M:5d} {t_ref:10.1f} {flop / t_ref / 1e6:5.0f} "
            tot["ref"] += t_ref
            for c in cfgs:
                out = torch.full((M, N), float("nan"), device = "cuda", dtype = odt)
                if not ext.hgemm_tma(a, b, out, c):
                    row += f"{'n/a':>10s} {'':>5s} {'':>3s} "
                    continue
                eq = torch.equal(out, c_ref)
                t = timeit(lambda: ext.hgemm_tma(a, b, out, c), args.iters)
                tot[c] += t
                row += f"{t:10.1f} {flop / t / 1e6:5.0f} {'yes' if eq else 'NO':>3s} "
            print(row, flush = True)
    print("total us:", {k: round(v) for k, v in tot.items()})


if __name__ == "__main__":
    main()
