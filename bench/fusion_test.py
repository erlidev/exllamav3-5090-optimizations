"""Elementwise fusions on the INT8 prefill path (23-int8-prefill-fusions): kernel-level bit-identity of every fused
producer against the unfused ops it replaces, plus per-call time (CUDA events, back-to-back).

`python -m bench.fusion_test [--m 2048,1500,256] [--tests swiglu_q8,...] [--no-time]`
Exact equality is required everywhere (INT8 operands, block scales, fp16 / fp32 outputs).
Tests:
  swiglu_q8   single-A SwiGLU GEMM emitting down's INT8 operand vs igemm_grp epi 3 + int8_quant_act
  norm_q8     RMSNorm (+ residual-in) emitting INT8 operands in 1-3 bases vs rms_norm(_res_in) + int8_quant_act
  gnorm_q8    GDN gated RMSNorm emitting out_proj's INT8 operand vs gated_rms_norm + int8_quant_act
  resid_epi   INT8 GEMM with the fp32 residual add in the epilogue vs fp32 output + add
"""
from __future__ import annotations

import argparse

import torch

from exllamav3.ext import exllamav3_ext as ext
from bench.igemm_test import operands, to_layout, timeit


def act_buffers(M, K, dev = "cuda"):
    xq = torch.empty((M, K), dtype = torch.int8, device = dev)
    sa = torch.zeros((K // 128, (M + 127) // 128 * 128), dtype = torch.float, device = dev)
    return xq, sa


def rand_suh(K, dev = "cuda", seed = 1):
    g = torch.Generator(device = dev).manual_seed(seed)
    s = torch.where(torch.rand(K, device = dev, generator = g) < 0.5, -1.0, 1.0)
    return (s * (0.5 + torch.rand(K, device = dev, generator = g))).half()


def same(a, b):
    return a.shape == b.shape and torch.equal(a, b)


def test_swiglu_q8(Ms, time_it, N = 17408, K = 5120):
    ok = True
    dev = "cuda"
    for M in Ms:
        xq, sa_n, wg, swg_n = operands(M, N, K, seed = 0)
        _, _, wu, swu_n = operands(M, N, K, seed = 1)
        sa, swg = to_layout(sa_n, swg_n)
        _, swu = to_layout(sa_n, swu_n)
        suh = rand_suh(N)
        for lim in (0.0, 8.0):
            z = torch.empty((M, N), dtype = torch.half, device = dev)
            assert ext.igemm_grp([xq], [sa], [wg], [swg], [wu], [swu], [z], [3], lim, -1)
            rq, rsa = act_buffers(M, N)
            ext.int8_quant_act(z, suh, rq, rsa)
            fq, fsa = act_buffers(M, N)
            covered = ext.igemm_grp_swiglu_q(xq, sa, wg, swg, wu, swu, fq, fsa, suh, lim, -1)
            good = covered and same(rq, fq) and same(rsa, fsa)
            ok &= good
            print(f"swiglu_q8 M={M:5d} lim={lim}: {'OK' if good else 'FAIL'} (covered {covered})")
        if time_it and M == Ms[0]:
            def unfused():
                ext.igemm_grp([xq], [sa], [wg], [swg], [wu], [swu], [z], [3], 0.0, -1)
                ext.int8_quant_act(z, suh, rq, rsa)
            t0 = timeit(unfused, 1.0)
            t1 = timeit(lambda: ext.igemm_grp_swiglu_q(xq, sa, wg, swg, wu, swu, fq, fsa, suh, 0.0, -1), 1.0)
            t2 = timeit(lambda: ext.int8_quant_act(z, suh, rq, rsa), 1.0)
            t3 = timeit(lambda: ext.igemm_grp([xq], [sa], [wg], [swg], [wu], [swu], [z], [3], 0.0, -1), 1.0)
            t1b = timeit(lambda: ext.igemm_grp_swiglu_q(xq, sa, wg, swg, wu, swu, fq, fsa, suh, 0.0, -1), 1.0)
            print(f"  time M={M}: GEMM + quant {t0:.1f} us (GEMM alone {t3:.1f}, quant alone {t2:.1f}), "
                  f"fused {t1:.1f} / {t1b:.1f} us ({(t0 - t1) / t0 * 100:+.1f}% saved)")
    return ok


def test_norm_q8(Ms, time_it):
    """rms_norm_q8 (plain / residual-in, 1-3 bases, fp32 / fp16 input, bf16 / fp16 weight) vs rms_norm(_res_in) +
    int8_quant_act per basis"""
    ok = True
    dev = "cuda"
    eps = 1e-6
    for M in Ms:
        for dim in (5120, 4096, 2048, 8192, 1152):
            for xdt, wdt, res in ((torch.float, torch.bfloat16, False), (torch.float, torch.bfloat16, True),
                                  (torch.half, torch.half, False), (torch.half, torch.bfloat16, True)):
                if dim != 5120 and (xdt, res) != (torch.float, True):
                    continue
                g = torch.Generator(device = dev).manual_seed(M + dim)
                x = (torch.randn((M, dim), device = dev, generator = g) * 3).to(xdt)
                r0 = torch.randn((M, dim), device = dev, generator = g) * 5
                w = (1 + torch.randn(dim, device = dev, generator = g) * 0.2).to(wdt)
                suhs = [rand_suh(dim, seed = i + 3) for i in range(3 if dim == 5120 else 1)]
                # reference
                ry = torch.empty((M, dim), dtype = torch.half, device = dev)
                rr = r0.clone()
                if res:
                    ext.rms_norm_res_in(x, w, ry, rr, eps, 0.0, 1.0)
                else:
                    ext.rms_norm(x, w, ry, eps, 0.0, 1.0, False, False)
                refs = []
                for sh in suhs:
                    q, sa = act_buffers(M, dim)
                    ext.int8_quant_act(ry, sh, q, sa)
                    refs.append((q, sa))
                # fused
                fy = torch.empty_like(ry)
                fr = r0.clone()
                outs = [act_buffers(M, dim) for _ in suhs]
                ext.rms_norm_q8(x, w, fy, fr if res else None, eps, 0.0, 1.0, suhs, [o[0] for o in outs],
                                [o[1] for o in outs])
                good = same(ry, fy) and (not res or same(rr, fr)) and \
                    all(same(a[0], b[0]) and same(a[1], b[1]) for a, b in zip(refs, outs))
                # without the fp16 output
                outs2 = [act_buffers(M, dim) for _ in suhs]
                fr2 = r0.clone()
                ext.rms_norm_q8(x, w, None, fr2 if res else None, eps, 0.0, 1.0, suhs, [o[0] for o in outs2],
                                [o[1] for o in outs2])
                good &= all(same(a[0], b[0]) and same(a[1], b[1]) for a, b in zip(refs, outs2))
                ok &= good
                print(f"norm_q8 M={M:5d} dim={dim} x={str(xdt)[6:]} w={str(wdt)[6:]} res={res} bases={len(suhs)}: "
                      f"{'OK' if good else 'FAIL'}")
                if time_it and M == Ms[0] and dim == 5120 and xdt == torch.float:
                    sh1 = suhs[:1]
                    o1 = outs[:1]
                    def unfused():
                        rr.copy_(r0) if res else None
                        if res:
                            ext.rms_norm_res_in(x, w, ry, rr, eps, 0.0, 1.0)
                        else:
                            ext.rms_norm(x, w, ry, eps, 0.0, 1.0, False, False)
                        ext.int8_quant_act(ry, sh1[0], refs[0][0], refs[0][1])
                    def fused():
                        rr.copy_(r0) if res else None
                        ext.rms_norm_q8(x, w, fy, rr if res else None, eps, 0.0, 1.0, sh1, [o1[0][0]], [o1[0][1]])
                    def copy_only():
                        rr.copy_(r0) if res else None
                    tc = timeit(copy_only, 0.5) if res else 0.0
                    t0 = timeit(unfused, 0.5) - tc
                    t1 = timeit(fused, 0.5) - tc
                    print(f"  time M={M} res={res}: norm + quant {t0:.1f} us, fused {t1:.1f} us")
    return ok


def test_gnorm_q8(Ms, time_it):
    """gated_rms_norm_q8 (GDN output norm, heads x 128, silu gate after the norm) vs gated_rms_norm + int8_quant_act"""
    ok = True
    dev = "cuda"
    eps = 1e-6
    H = 48
    for M in Ms:
        for gdt, wdt in ((torch.float, torch.bfloat16), (torch.bfloat16, torch.float)):
            g = torch.Generator(device = dev).manual_seed(M)
            x = torch.randn((1, M, H, 128), device = dev, generator = g).bfloat16()
            z = (torch.randn((1, M, H, 128), device = dev, generator = g) * 2).to(gdt)
            w = (1 + torch.randn(128, device = dev, generator = g) * 0.2).to(wdt)
            suh = rand_suh(H * 128, seed = 7)
            ry = torch.empty(x.shape, dtype = torch.half, device = dev)
            ext.gated_rms_norm(x, w, ry, z, eps, 0.0, 1, False, 0)
            rq, rsa = act_buffers(M, H * 128)
            ext.int8_quant_act(ry.view(M, H * 128), suh, rq, rsa)
            fq, fsa = act_buffers(M, H * 128)
            ext.gated_rms_norm_q8(x, w, None, z, eps, 0.0, False, 0, [suh], [fq], [fsa])
            fy = torch.empty_like(ry)
            fq2, fsa2 = act_buffers(M, H * 128)
            ext.gated_rms_norm_q8(x, w, fy, z, eps, 0.0, False, 0, [suh], [fq2], [fsa2])
            good = same(rq, fq) and same(rsa, fsa) and same(rq, fq2) and same(rsa, fsa2) and same(ry, fy)
            ok &= good
            print(f"gnorm_q8 M={M:5d} gate={str(gdt)[6:]} w={str(wdt)[6:]}: {'OK' if good else 'FAIL'}")
            if time_it and M == Ms[0] and gdt == torch.float:
                def unfused():
                    ext.gated_rms_norm(x, w, ry, z, eps, 0.0, 1, False, 0)
                    ext.int8_quant_act(ry.view(M, H * 128), suh, rq, rsa)
                t0 = timeit(unfused, 0.5)
                t1 = timeit(lambda: ext.gated_rms_norm_q8(x, w, None, z, eps, 0.0, False, 0, [suh], [fq], [fsa]), 0.5)
                print(f"  time M={M}: gated norm + quant {t0:.1f} us, fused {t1:.1f} us")
    return ok


def test_resid_epi(Ms, time_it, N = 5120, K = 17408):
    """INT8 GEMM with the residual add in the epilogue (igemm_tma epi 2, with the C-tile L2 prefetch) vs epi 1 + add"""
    ok = True
    dev = "cuda"
    for M in Ms:
        xq, sa_n, wq, sw_n = operands(M, N, K, seed = 3)
        sa, sw = to_layout(sa_n, sw_n)
        r0 = torch.randn((M, N), device = dev) * 10
        y = torch.empty((M, N), device = dev)
        assert ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, y, 1, 0.0, -1)
        ref = r0 + y
        c = r0.clone()
        covered = ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, c, 2, 0.0, -1)
        good = covered and same(ref, c)
        ok &= good
        print(f"resid_epi M={M:5d}: {'OK' if good else 'FAIL'}")
        if time_it and M == Ms[0]:
            flush = torch.empty(256 << 20, dtype = torch.uint8, device = dev)
            def unfused():
                flush.zero_()
                ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, y, 1, 0.0, -1)
                c.add_(y)
            def fused():
                flush.zero_()
                ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, c, 2, 0.0, -1)
            tf = timeit(lambda: flush.zero_(), 0.5)
            t0 = timeit(unfused, 1.0) - tf
            t1 = timeit(fused, 1.0) - tf
            t2 = timeit(lambda: (flush.zero_(), ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, y, 1, 0.0, -1)), 1.0) - tf
            print(f"  time M={M} (cold L2): GEMM {t2:.1f} + add = {t0:.1f} us, fused {t1:.1f} us")
    return ok


TESTS = {
    "swiglu_q8": test_swiglu_q8,
    "norm_q8": test_norm_q8,
    "gnorm_q8": test_gnorm_q8,
    "resid_epi": test_resid_epi,
}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default = "2048,1500,256")
    ap.add_argument("--tests", default = ",".join(TESTS))
    ap.add_argument("--no-time", action = "store_true")
    args = ap.parse_args()
    Ms = [int(m) for m in args.m.split(",")]
    ok = True
    for name in args.tests.split(","):
        ok &= TESTS[name](Ms, not args.no_time)
    print("ALL OK" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
