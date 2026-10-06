"""Grouped INT8 GEMM v2 (igemm_grp, 20-int8-gemm-efficiency): bit-identity vs the v1 kernel + sustained TOPS per tile
configuration at the model's projection shapes.

`python -m bench.igemm_grp_test [--m 2048] [--cfgs 0,1,2,3,4,5] [--sustain 2] [--no-time] [--shapes ...]`
Correctness (exact equality expected everywhere):
  - every configuration, every shape, fp16 / fp32 / fp32-add epilogues vs igemm_tma (v1, cfg 0);
  - sibling groups (q/k/v, GDN qkv/z, gate/up) as one launch, per-segment A operands, vs separate v1 calls;
  - single-A SwiGLU segment vs two v1 fp16 GEMMs + silu_mul;
  - int8_quant_act_multi vs separate int8_quant_act calls.
Timing: back-to-back for `--sustain` seconds per kernel (power-capped clock), TOPS + nvidia-smi clock/power; groups
as one launch vs the separate v1 launches."""
from __future__ import annotations

import argparse
import json

import torch

from exllamav3.ext import exllamav3_ext as ext
from bench.igemm_test import operands, to_layout, timeit, smi

SHAPES = [  # (name, N, K)
    ("mlp.gate/up", 17408, 5120),
    ("mlp.down", 5120, 17408),
    ("gdn.qkv", 10240, 5120),
    ("gdn.z", 6144, 5120),
    ("gdn.out/attn.o", 5120, 6144),
    ("attn.q", 12288, 5120),
    ("attn.k/v", 1024, 5120),
]
GROUPS = [  # (name, [N...], K)
    ("attn.qkv", [12288, 1024, 1024], 5120),
    ("gdn.qkvz", [10240, 6144], 5120),
    ("mlp.gate+up", [17408, 17408], 5120),
]


def grp(xs, sas, ws, sws, outs, epis, cfg, w2 = None, s2 = None, lim = 0.0):
    w2 = w2 or ws
    s2 = s2 or sws
    return ext.igemm_grp(xs, sas, ws, sws, w2, s2, outs, epis, lim, cfg)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default = "2048,1500,256")
    ap.add_argument("--cfgs", default = "0,1,2,3,4,5")
    ap.add_argument("--sustain", type = float, default = 2.0)
    ap.add_argument("--no-time", action = "store_true")
    ap.add_argument("--no-check", action = "store_true")
    ap.add_argument("--shapes", default = "")
    ap.add_argument("--groups", default = "")
    args = ap.parse_args()
    cfgs = [int(c) for c in args.cfgs.split(",")]
    Ms = [int(m) for m in args.m.split(",")]
    shapes = [s for s in SHAPES if not args.shapes or s[0] in args.shapes.split(",")]
    groups = [g for g in GROUPS if not args.groups or g[0] in args.groups.split(",")]
    ok = True

    if not args.no_check:
        for name, N, K in shapes:
            for M in Ms:
                xq, sa, wq, sw = operands(M, N, K)
                sa, sw = to_layout(sa, sw)
                r32 = torch.empty(M, N, device = "cuda")
                assert ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, r32, 1, 0.0, 0)
                r16 = r32.half()
                for cfg in cfgs:
                    c32 = torch.empty(M, N, device = "cuda")
                    if not grp([xq], [sa], [wq], [sw], [c32], [1], cfg):
                        print(f"{name:16s} M={M:5d} cfg{cfg}: not covered"); continue
                    c16 = torch.empty(M, N, device = "cuda", dtype = torch.half)
                    grp([xq], [sa], [wq], [sw], [c16], [0], cfg)
                    cadd = torch.ones(M, N, device = "cuda")
                    grp([xq], [sa], [wq], [sw], [cadd], [2], cfg)
                    radd = torch.ones(M, N, device = "cuda")
                    ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, radd, 2, 0.0, 0)
                    good = torch.equal(c32, r32) and torch.equal(c16, r16) and torch.equal(cadd, radd)
                    ok &= good
                    print(f"{name:16s} M={M:5d} cfg{cfg}: f32/f16/add == v1: {'OK' if good else 'FAIL'}"
                          + ("" if good else f" maxdiff {(c32 - r32).abs().max().item():.3e}"))
        for gname, Ns, K in groups:
            for M in Ms:
                ops = [operands(M, N, K, seed = 10 + i) for i, N in enumerate(Ns)]
                ops = [(x, *to_layout(a, b)[:1], w, to_layout(a, b)[1]) for (x, a, w, b) in ops]
                refs = []
                for (x, a, w, b), N in zip(ops, Ns):
                    r = torch.empty(M, N, device = "cuda", dtype = torch.half)
                    ext.igemm_tma(x, a, w, b, None, None, None, None, r, 0, 0.0, 0)
                    refs.append(r)
                for cfg in cfgs:
                    outs = [torch.empty(M, N, device = "cuda", dtype = torch.half) for N in Ns]
                    cov = grp([o[0] for o in ops], [o[1] for o in ops], [o[2] for o in ops], [o[3] for o in ops],
                              outs, [0] * len(Ns), cfg)
                    if not cov:
                        print(f"group {gname} M={M} cfg{cfg}: not covered"); continue
                    good = all(torch.equal(o, r) for o, r in zip(outs, refs))
                    ok &= good
                    print(f"group {gname:12s} M={M:5d} cfg{cfg}: segments == v1: {'OK' if good else 'FAIL'}")
                if gname == "mlp.gate+up":
                    # single-A SwiGLU: gate and up share the activation operand
                    (x, a, wg, sg), (_, _, wu, su) = ops
                    for lim in (0.0, 8.0):
                        g16 = torch.empty(M, Ns[0], device = "cuda", dtype = torch.half)
                        u16 = torch.empty_like(g16)
                        ext.igemm_tma(x, a, wg, sg, None, None, None, None, g16, 0, 0.0, 0)
                        ext.igemm_tma(x, a, wu, su, None, None, None, None, u16, 0, 0.0, 0)
                        zr = torch.empty_like(g16)
                        ext.silu_mul(g16, u16, zr, lim)
                        for cfg in cfgs:
                            z = torch.empty_like(g16)
                            cov = grp([x], [a], [wg], [sg], [z], [3], cfg, [wu], [su], lim)
                            if not cov:
                                continue
                            good = torch.equal(z, zr)
                            ok &= good
                            print(f"swiglu single-A M={M:5d} lim={lim} cfg{cfg}: == gemm+silu_mul {'OK' if good else 'FAIL'}")
        # multi-basis activation quantization
        for M in Ms:
            K = 5120
            x = (torch.randn(M, K, device = "cuda") * 2).half()
            suhs = [(torch.randn(K, device = "cuda") * 0.01).half() for _ in range(3)]
            refs, outs = [], []
            for s in suhs:
                xq = torch.empty(M, K, dtype = torch.int8, device = "cuda")
                sa = torch.zeros(K // 128, (M + 127) // 128 * 128, device = "cuda")
                ext.int8_quant_act(x, s, xq, sa)
                refs.append((xq, sa))
                outs.append((torch.empty_like(xq), torch.zeros_like(sa)))
            ext.int8_quant_act_multi(x, suhs, [o[0] for o in outs], [o[1] for o in outs])
            good = all(torch.equal(o[0], r[0]) and torch.equal(o[1], r[1]) for o, r in zip(outs, refs))
            ok &= good
            print(f"quant_act_multi M={M}: == separate {'OK' if good else 'FAIL'}")
        print("CORRECTNESS", "PASS" if ok else "FAIL", flush = True)
    if args.no_time:
        return

    M = Ms[0]
    rows = []
    for name, N, K in shapes:
        xq, sa, wq, sw = operands(M, N, K)
        sa, sw = to_layout(sa, sw)
        c16 = torch.empty(M, N, device = "cuda", dtype = torch.half)
        flop = 2 * M * N * K
        r = {"shape": name, "M": M, "N": N, "K": K}
        us = timeit(lambda: ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, c16, 0, 0.0, 0), args.sustain)
        r["v1"] = round(flop / us / 1e6, 1); r["v1_smi"] = smi()
        for cfg in cfgs:
            if not grp([xq], [sa], [wq], [sw], [c16], [0], cfg):
                continue
            us = timeit(lambda: grp([xq], [sa], [wq], [sw], [c16], [0], cfg), args.sustain)
            r[f"g{cfg}"] = round(flop / us / 1e6, 1); r[f"g{cfg}_smi"] = smi()
        us = timeit(lambda: grp([xq], [sa], [wq], [sw], [c16], [0], -1), args.sustain)
        r["auto"] = round(flop / us / 1e6, 1)
        rows.append(r)
        print(json.dumps(r), flush = True)
    for gname, Ns, K in groups:
        ops = [operands(M, N, K, seed = 10 + i) for i, N in enumerate(Ns)]
        ops = [(x, *to_layout(a, b)[:1], w, to_layout(a, b)[1]) for (x, a, w, b) in ops]
        outs = [torch.empty(M, N, device = "cuda", dtype = torch.half) for N in Ns]
        flop = sum(2 * M * N * K for N in Ns)
        r = {"group": gname, "M": M, "Ns": Ns, "K": K}

        def sep():
            for (x, a, w, b), o in zip(ops, outs):
                ext.igemm_tma(x, a, w, b, None, None, None, None, o, 0, 0.0, 0)
        us = timeit(sep, args.sustain)
        r["v1_separate"] = round(flop / us / 1e6, 1); r["v1_separate_smi"] = smi()
        for cfg in cfgs + [-1]:
            f = lambda: grp([o[0] for o in ops], [o[1] for o in ops], [o[2] for o in ops], [o[3] for o in ops],
                            outs, [0] * len(Ns), cfg)
            if not f():
                continue
            us = timeit(f, args.sustain)
            r[f"g{cfg}" if cfg >= 0 else "auto"] = round(flop / us / 1e6, 1)
        if gname == "mlp.gate+up":
            (x, a, wg, sg), (_, _, wu, su) = ops
            z = outs[0]
            u = torch.empty_like(z)

            def unfused():
                ext.igemm_tma(x, a, wg, sg, None, None, None, None, z, 0, 0.0, 0)
                ext.igemm_tma(x, a, wu, su, None, None, None, None, u, 0, 0.0, 0)
                ext.silu_mul(z, u, z, 0.0)
            us = timeit(unfused, args.sustain)
            r["v1_gu_silu_mul"] = round(flop / us / 1e6, 1)
            for cfg in cfgs + [-1]:
                f = lambda: grp([x], [a], [wg], [sg], [z], [3], cfg, [wu], [su], 0.0)
                if not f():
                    continue
                us = timeit(f, args.sustain)
                r[f"swiglu_g{cfg}" if cfg >= 0 else "swiglu_auto"] = round(flop / us / 1e6, 1)
            r["swiglu_smi"] = smi()
        rows.append(r)
        print(json.dumps(r), flush = True)
    print("IGEMM_GRP " + json.dumps(rows))


if __name__ == "__main__":
    main()
