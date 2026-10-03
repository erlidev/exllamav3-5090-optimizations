"""Fused GEMM epilogues (hgemm_tma_epi) vs the unfused ops at the model's prefill shapes: bit-exactness + timing.
`python -m bench.epilogue_test [--m 2048,1500,4096]`"""
from __future__ import annotations

import argparse

import torch

from exllamav3.ext import exllamav3_ext as ext


def _time(fn, iters = 20):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default = "2048,1500,4096,256")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    ok_all = True
    for M in [int(x) for x in args.m.split(",")]:
        # gate/up: K 5120 -> N 17408 (MLP), act_limit 0 and 8
        K, N = 5120, 17408
        a = (torch.randn(M, K, device = dev) * 0.5).half()
        wg = (torch.randn(K, N, device = dev) * 0.02).half()
        wu = (torch.randn(K, N, device = dev) * 0.02).half()
        for lim in (0.0, 8.0):
            g = torch.empty(M, N, device = dev, dtype = torch.half)
            u = torch.empty_like(g)
            z_ref = torch.empty_like(g)

            def unfused():
                ext.hgemm_recon(a, wg, g)
                ext.hgemm_recon(a, wu, u)
                ext.silu_mul(g, u, z_ref, lim)

            unfused()
            z = torch.empty_like(g)
            covered = ext.hgemm_tma_epi(a, wg, wu, z, 3, lim)
            same = covered and torch.equal(z, z_ref)
            ok_all &= same or not covered
            t_u = _time(unfused)
            t_f = _time(lambda: ext.hgemm_tma_epi(a, wg, wu, z, 3, lim)) if covered else float("nan")
            print(f"swiglu M={M:5d} lim={lim}: covered={covered} bit-exact={same}  unfused {t_u:8.1f} us  fused {t_f:8.1f} us")
        del wg, wu, g, u, z, z_ref
        # residual: down K 17408 -> 5120, o-proj K 6144 -> 5120
        for K, N in ((17408, 5120), (6144, 5120)):
            a = (torch.randn(M, K, device = dev) * 0.5).half()
            w = (torch.randn(K, N, device = dev) * 0.02).half()
            x0 = torch.randn(M, N, device = dev)
            y = torch.empty(M, N, device = dev)
            x_ref = x0.clone()
            ext.hgemm_recon(a, w, y)
            x_ref += y
            x = x0.clone()
            covered = ext.hgemm_tma_epi(a, w, None, x, 2, 0.0)
            same = covered and torch.equal(x, x_ref)
            ok_all &= same or not covered

            def unfused():
                ext.hgemm_recon(a, w, y)
                x.add_(y)

            t_u = _time(unfused)
            t_f = _time(lambda: ext.hgemm_tma_epi(a, w, None, x, 2, 0.0)) if covered else float("nan")
            print(f"resid  M={M:5d} K={K:5d}: covered={covered} bit-exact={same}  unfused {t_u:8.1f} us  fused {t_f:8.1f} us")
    print("ALL BIT-EXACT" if ok_all else "MISMATCH")


if __name__ == "__main__":
    main()
