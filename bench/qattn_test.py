"""Model-free correctness + speed test for the quantized-cache attention kernels (08-attention).

`python -m bench.qattn_test [--mode decode|prefill] [--ctx 4096,32768,131072] [--qlen 1,5] [--layers 16]`

Builds `--layers` independent 8-bit paged caches (random K/V with outlier channels, shuffled block table) so the
timed loop streams from DRAM like the 16 attention layers of a real step, then compares
- the current Triton path (decode: split + combine kernels reading the packed cache; prefill: staging dequant +
  fp16 kernel), and
- the new CUDA kernels (ext.qattn_decode / ext.qattn_prefill)
against an fp32 PyTorch reference over the dequantized cache. Reports max/mean abs error vs the reference (and new vs
Triton), per-layer kernel time and the achieved KV bandwidth (decode) or TFLOPS (prefill).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

PAGE = 256


def make_cache(L: int, kvh: int, hd: int, pages_total: int, gen: torch.Generator, dev):
    from exllamav3.ext import exllamav3_ext as ext
    qk = torch.zeros((pages_total, PAGE, kvh * hd // 4), dtype = torch.int32, device = dev)
    qv = torch.zeros_like(qk)
    sk = torch.zeros((pages_total, PAGE, kvh * hd // 32), dtype = torch.half, device = dev)
    sv = torch.zeros_like(sk)
    perm = torch.randperm(pages_total, generator = gen).to(torch.int32)
    bt = perm[: (L + PAGE - 1) // PAGE].view(1, -1).to(dev)
    # channel-dependent scales (a few outlier channels), like real K
    kscale = (torch.rand(kvh, hd, generator = gen) * 1.5 + 0.25)
    kscale[:, torch.randint(0, hd, (6,), generator = gen)] *= 6.0
    kscale = kscale.to(dev)
    step = 16384
    for a in range(0, L, step):
        n = min(step, L - a)
        k = (torch.randn((1, n, kvh, hd), generator = gen).to(dev) * kscale).half()
        v = torch.randn((1, n, kvh, hd), generator = gen).to(dev).half()
        sl = torch.tensor([a], dtype = torch.int32, device = dev)
        ext.quant_cache_paged(k, qk, sk, v, qv, sv, sl, bt, PAGE, n, 0.0, True)
    return qk, sk, qv, sv, bt


def _h32(dev):
    h = torch.ones(1, 1)
    while h.shape[0] < 32:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / 32 ** 0.5).to(dev)


def dequant(qk, sk, qv, sv, bt, L, kvh, hd):
    """Exact fp32 dequant of the 8-bit cache: (raw - 127.5) * s / 128 in the rotated domain, H32 back to the
    original basis in fp32."""
    P = bt.shape[1]
    idx = bt[0].long()
    h = _h32(qk.device)
    out = []
    for q, s in ((qk, sk), (qv, sv)):
        raw = q[idx].view(torch.uint8).reshape(P * PAGE, kvh, hd // 32, 32)[:L].float()
        sc = s[idx].reshape(P * PAGE, kvh, hd // 32, 1)[:L].float()
        x = (raw - 127.5) * sc / 128.0
        out.append((x @ h).reshape(L, kvh, hd))
    return out[0], out[1]


def ref_attn(q, k, v, sm_scale, causal = True):
    # q [1, S, H, D], k/v [L, KVH, D] (fp16) -> fp32 [1, S, H, D]
    S, H, D = q.shape[1:]
    L, KVH = k.shape[:2]
    G = H // KVH
    qf = q[0].float().permute(1, 0, 2)                          # H S D
    kf = k.float().permute(1, 0, 2).repeat_interleave(G, 0)     # H L D
    vf = v.float().permute(1, 0, 2).repeat_interleave(G, 0)
    out = torch.empty((H, S, D), dtype = torch.float, device = q.device)
    cs = 512
    for s0 in range(0, S, cs):
        s1 = min(S, s0 + cs)
        sc = torch.einsum("hsd,hld->hsl", qf[:, s0:s1], kf) * sm_scale
        if causal:
            pos = torch.arange(L - S + s0, L - S + s1, device = q.device)
            mask = torch.arange(L, device = q.device)[None, :] > pos[:, None]
            sc.masked_fill_(mask[None], float("-inf"))
        out[:, s0:s1] = torch.einsum("hsl,hld->hsd", torch.softmax(sc, -1), vf)
    return out.permute(1, 0, 2).unsqueeze(0)


def timeit(fn, iters, layers, graph = False):
    """us per call. graph=True captures one call per layer into a CUDA graph and replays it, so short kernels are
    timed without Python launch overhead."""
    for i in range(min(3, iters)):
        fn(i % layers)
    torch.cuda.synchronize()
    if graph:
        g = torch.cuda.CUDAGraph()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for i in range(layers):
                fn(i)
            torch.cuda.synchronize()
            with torch.cuda.graph(g, stream = st):
                for i in range(layers):
                    fn(i)
        torch.cuda.current_stream().wait_stream(st)
        reps = max(2, iters // layers)
        g.replay()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing = True)
        e = torch.cuda.Event(enable_timing = True)
        s.record()
        for _ in range(reps):
            g.replay()
        e.record()
        e.synchronize()
        return s.elapsed_time(e) * 1000 / (reps * layers)
    s = torch.cuda.Event(enable_timing = True)
    e = torch.cuda.Event(enable_timing = True)
    s.record()
    for i in range(iters):
        fn(i % layers)
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1000 / iters  # us per call


def pf_variants(row, ext, q, caches, sl, sm_scale, S, H, hd, L, iters, layers, v3 = False, ref = None):
    """v1 (mode 0) vs v2 (mode 4) prefill kernels called directly: bitwise identity of the outputs at 1..4 key
    splits (partials + merge), then per-layer time of each at the split count the module would pick.
    v3 (22): also the 128-row kernel (mode 8, must equal v1 bitwise), and its int8-q options (mode 9 = int8 per
    row, must equal v1's mode 1 bitwise; mode 25 = int8 per (row, group)) with their error vs the fp32 reference."""
    dev = q[0].device
    po = torch.empty(4 * S * H * hd, dtype = torch.float, device = dev)
    pml = torch.empty(4 * S * H * 2, dtype = torch.float, device = dev)
    o1 = torch.empty_like(q[0])
    o2 = torch.empty_like(q[0])

    def call(i, mode, splits, out):
        qk, sk, qv, sv, bt = caches[i]
        ext.qattn_prefill(q[i], qk, qv, sk, sv, bt, sl, out, sm_scale, splits, mode,
                          po if splits > 1 else None, pml if splits > 1 else None)

    pairs = [("v2", 0, 4)]
    if v3:
        pairs += [("v3", 0, 8), ("v3q8row", 1, 9)]
    for name, ma, mb in pairs:
        same = []
        for sp in (1, 2, 3, 4):
            call(0, ma, sp, o1)
            call(0, mb, sp, o2)
            torch.cuda.synchronize()
            same.append(bool(torch.equal(o1, o2)))
            if not same[-1]:
                row[f"{name}_maxdiff_s{sp}"] = (o1.float() - o2.float()).abs().max().item()
        row[f"{name}_bitexact"] = same
    splits = ext.qattn_prefill_splits(1, S, H, L, 0)
    while splits > 1 and splits * S * H * hd * 4 > 128 * 1024 * 1024:
        splits -= 1
    row["splits"] = splits
    if v3 and ref is not None:
        for name, mode in (("v3q8row", 9), ("v3q8g32", 25)):
            call(0, mode, splits, o2)
            torch.cuda.synchronize()
            row[f"{name}_err_mean"] = (o2.float() - ref).abs().mean().item()
            row[f"{name}_err_max"] = (o2.float() - ref).abs().max().item()
    outs = [torch.empty_like(q[0]) for _ in range(layers)]
    timed = [("v1", 0), ("v2", 4)] + ([("v3", 8), ("v3q8row", 9), ("v3q8g32", 25)] if v3 else [])
    for name, mode in timed:
        row[f"{name}_us"] = timeit(lambda i: call(i, mode, splits, outs[i]), iters, layers)
    for name, _ in timed[1:]:
        row[f"{name}_speedup"] = row["v1_us"] / row[f"{name}_us"]


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default = "decode")
    ap.add_argument("--ctx", default = "4096,32768,131072")
    ap.add_argument("--qlen", default = "1,5")
    ap.add_argument("--heads", default = "24,4")
    ap.add_argument("--hd", type = int, default = 256)
    ap.add_argument("--layers", type = int, default = 16)
    ap.add_argument("--iters", type = int, default = 64)
    ap.add_argument("--no-triton", action = "store_true")
    ap.add_argument("--json", default = None)
    ap.add_argument("--prof", action = "store_true", help = "per-kernel CUPTI times of the new path")
    ap.add_argument("--pf-variants", action = "store_true",
                    help = "prefill: v1 vs v2 kernel (ext mode 0 / 4) bit-identity at 1-4 splits, and both timed (18)")
    ap.add_argument("--v3", action = "store_true",
                    help = "with --pf-variants: also the v3 kernel and its int8-q options (ext modes 8 / 9 / 25, 22)")
    args = ap.parse_args()

    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.attention_fn.triton_paged import paged_attn_triton_decode, paged_attn_triton_prefill

    dev = torch.device("cuda:0")
    H, KVH = map(int, args.heads.split(","))
    hd = args.hd
    sm_scale = hd ** -0.5
    gen = torch.Generator().manual_seed(0)
    results = []

    for L in map(int, args.ctx.split(",")):
        pages_total = (L + PAGE - 1) // PAGE + 8
        caches = [make_cache(L, KVH, hd, pages_total, gen, dev) for _ in range(args.layers)]
        kv_bytes = L * KVH * hd * 2 * (1 + 2 / 32)   # K + V bytes + scales
        for S in map(int, args.qlen.split(",")):
            q = [(torch.randn((1, S, H, hd), generator = gen) * 2.0).half().to(dev) for _ in range(args.layers)]
            sl = torch.tensor([L - S], dtype = torch.int32, device = dev)   # new tokens already in the cache
            row = {"mode": args.mode, "ctx": L, "qlen": S, "heads": H, "kv_heads": KVH, "hd": hd}

            qk, sk, qv, sv, bt = caches[0]
            kd, vd = dequant(qk, sk, qv, sv, bt, L, KVH, hd)
            ref = ref_attn(q[0], kd, vd, sm_scale)

            if args.mode == "decode":
                cap, n_o, n_ml = ext.qattn_decode_geometry(1, S, H, KVH, hd, 0)
                po = torch.empty(n_o, dtype = torch.float, device = dev)
                pml = torch.empty(n_ml, dtype = torch.float, device = dev)
                outs = [torch.empty_like(q[0]) for _ in range(args.layers)]

                def run_new(i):
                    qk, sk, qv, sv, bt = caches[i]
                    ext.qattn_decode(q[i], qk, qv, sk, sv, bt, sl, po, pml, outs[i], sm_scale, True, cap)

                def run_tri(i):
                    qk, sk, qv, sv, bt = caches[i]
                    paged_attn_triton_decode(q[i], None, None, qk, qv, bt, sl, causal = True, softmax_scale = sm_scale,
                                             qc = (sk, sv, 8, 8), pre_appended_len = S, n_kv_heads_override = KVH,
                                             out = outs[i])
            else:
                outs = [torch.empty_like(q[0]) for _ in range(args.layers)]

                from exllamav3.modules.attention_fn import qattn as qattn_mod

                def run_new(i):
                    qk, sk, qv, sv, bt = caches[i]
                    qattn_mod.qattn_prefill(q[i], qk, sk, qv, sv, bt, sl, sm_scale, out = outs[i])

                def run_tri(i):
                    qk, sk, qv, sv, bt = caches[i]
                    paged_attn_triton_prefill(q[i], None, None, qk, qv, bt, sl, causal = True, softmax_scale = sm_scale,
                                              qc = (sk, sv, 8, 8), pre_appended_len = S, n_kv_heads_override = KVH,
                                              out = outs[i])

            run_new(0)
            torch.cuda.synchronize()
            o_new = outs[0].float().clone()
            if not args.no_triton:
                run_tri(0)
                torch.cuda.synchronize()
                o_tri = outs[0].float().clone()
                row["tri_err_max"] = (o_tri - ref).abs().max().item()
                row["tri_err_mean"] = (o_tri - ref).abs().mean().item()
                row["new_vs_tri_max"] = (o_new - o_tri).abs().max().item()
            row["new_err_max"] = (o_new - ref).abs().max().item()
            row["new_err_mean"] = (o_new - ref).abs().mean().item()
            row["ref_absmean"] = ref.abs().mean().item()

            iters = args.iters if L <= 32768 else max(16, args.iters // 4)
            gr = args.mode == "decode"
            row["new_us"] = timeit(run_new, iters, args.layers, gr)
            if not args.no_triton:
                row["tri_us"] = timeit(run_tri, iters, args.layers, gr)
            if args.mode == "decode":
                row["new_gbs"] = kv_bytes / row["new_us"] / 1e3
                if "tri_us" in row:
                    row["tri_gbs"] = kv_bytes / row["tri_us"] / 1e3
            else:
                flop = 4 * H * hd * S * (L - S + (S + 1) / 2)
                row["new_tflops"] = flop / row["new_us"] / 1e6
                if "tri_us" in row:
                    row["tri_tflops"] = flop / row["tri_us"] / 1e6
            if args.prof:
                from torch.profiler import profile, ProfilerActivity
                with profile(activities = [ProfilerActivity.CUDA]) as prof:
                    for i in range(args.layers * 4):
                        run_new(i % args.layers)
                    torch.cuda.synchronize()
                for ev in prof.key_averages():
                    if ev.device_type.name == "CUDA" and ev.count:
                        row["k:" + ev.key[:40]] = round(ev.device_time_total / ev.count, 2)
            if args.mode == "prefill" and args.pf_variants:
                pf_variants(row, ext, q, caches, sl, sm_scale, S, H, hd, L, iters, args.layers, v3 = args.v3, ref = ref)
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush = True)
            results.append(row)
        del caches
        torch.cuda.empty_cache()

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent = 1)


if __name__ == "__main__":
    main()
