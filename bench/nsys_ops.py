"""Per-layer / per-op attribution of an nsys prefill capture (sqlite export) via NVTX ranges (19-prefill-gap-ninfer).

    python bench/nsys_ops.py REPORT.sqlite --stack ours|ninfer [--chunks i,j,...] [--json OUT] [--dump-layer N]

Every kernel is attributed to the NVTX range stack that was open on the launching thread when its launch API call
started (correlationId -> CUPTI runtime/driver call). Ranges:
- ours (`bench/opbreak.py capture`): "blk:<key>", "attn:", "gdn:", "mlp:", "lin:<key>", "norm:", "gnorm:".
- ninfer (its own instrumentation): "prefill.chunk" (payload = tokens), "prefill.layer.gdn|full" (payload = layer),
  "prefill.gdn|attention" (mixer), "prefill.post_mixer" (FFN).
Within the innermost range, kernels are mapped to ops by name (and, for ninfer GEMMs, by launch order inside the
mixer: first GEMM = input projection, last = output projection). Chunks: ours = all captured chunks (group G is
handled by dividing by the chunk count); ninfer = selected prefill.chunk ranges (default all).
Stdlib only."""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
from collections import defaultdict


def load(path):
    con = sqlite3.connect(path)
    ranges = con.execute(
        """SELECT n.start, n.end, COALESCE(n.text, s.value), n.uint64Value, n.globalTid FROM NVTX_EVENTS n
           LEFT JOIN StringIds s ON s.id = n.textId WHERE n.eventType IN (59, 60) AND n.end IS NOT NULL""").fetchall()
    api = {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT correlationId, start, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME")}
    kernels = con.execute(
        """SELECT k.start, k.end, k.correlationId, COALESCE(s1.value, s2.value), s2.value, k.gridX, k.gridY, k.gridZ
           FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s1 ON s1.id = k.shortName
           LEFT JOIN StringIds s2 ON s2.id = k.demangledName ORDER BY k.start""").fetchall()
    return ranges, api, kernels


def stacks_for(ranges, api, kernels):
    """For each kernel: list of (text, payload, start) of the NVTX ranges enclosing its launch, outermost first."""
    by_tid = defaultdict(list)
    for s, e, t, p, tid in ranges:
        by_tid[tid].append((s, e, t, p))
    idx = {}
    for tid, rs in by_tid.items():
        rs.sort()
        idx[tid] = ([r[0] for r in rs], rs)
    out = []
    for k in kernels:
        a = api.get(k[2])
        if a is None:
            out.append([])
            continue
        t, tid = a
        if tid not in idx:
            out.append([])
            continue
        starts, rs = idx[tid]
        i = bisect.bisect_right(starts, t)
        st = [r for r in rs[:i] if r[1] > t]   # ranges starting before t and still open (nested -> sorted by start)
        out.append([(r[2], r[3], r[0]) for r in st])
    return out


# ------------------------------------------------------------------------------------------------ ours
def op_ours(stack, name):
    n = name.lower()
    layer, ltype, inner_lin, mod = None, None, None, None
    for text, _, _ in stack:
        kind, _, key = text.partition(":")
        m = re.search(r"layers\.(\d+)", key)
        if kind == "blk" and m:
            layer = int(m.group(1))
        elif kind in ("attn", "gdn"):
            ltype, mod = kind, kind
        elif kind == "mlp":
            mod = "mlp"
        elif kind == "lin":
            inner_lin = key.split(".")[-1]
        elif kind in ("norm", "gnorm") and inner_lin is None:
            mod = mod or "blk"
            inner_lin = None
            if kind == "gnorm":
                return layer, ltype, f"{mod}:gated_norm"
            if mod in ("attn",):
                return layer, ltype, "attn:qk_norm"
            return layer, ltype, "norm"
    if layer is None:
        return None, None, "outside_layers"

    def lin_part(lin):
        if "quant_act" in n or "had_r" in n or "quantize" in n:
            return f"{lin}:act_quant"
        if "reconstruct" in n:
            return f"{lin}:w_rebuild"
        if "igemm" in n or "gemm" in n or "gemv" in n or "mma" in n or "matmul" in n or "cutlass" in n or "xmma" in n:
            return f"{lin}:gemm"
        return f"{lin}:other({name[:40]})"

    if inner_lin is not None:
        lin = inner_lin
        if mod == "attn" and lin in ("q_proj", "k_proj", "v_proj", "g_proj"):
            lin = "qkv_proj"
        if mod == "gdn" and lin in ("in_proj_b", "in_proj_a", "in_proj_ba"):
            return layer, ltype, "gdn:in_proj_ba(fp16)"
        return layer, ltype, lin_part(lin)
    # grouped sibling GEMMs (20): the module launches quant / rebuild / igemm_grp itself, outside any Linear range
    if mod in ("attn", "gdn") and ("quant_act" in n or "reconstruct_int8" in n or "igemm" in n):
        return layer, ltype, lin_part("qkv_proj" if mod == "attn" else "in_proj_qkvz")
    if mod == "mlp":
        if ("silu" in n or "act_mul" in n or "swiglu" in n and "gemm" not in n) and "quant_act" not in n:
            return layer, ltype, "mlp:act_mul"
        if "quant_act" in n or "reconstruct" in n or "gemm" in n:
            return layer, ltype, lin_part("gate_up")
        return layer, ltype, f"mlp:other({name[:40]})"
    if mod == "attn":
        if "qattn_prefill" in n or "paged_attn" in n or "flash" in n:
            return layer, ltype, "attn:attention"
        if "merge" in n or "combine" in n:
            return layer, ltype, "attn:merge"
        if "rope" in n:
            return layer, ltype, "attn:rope"
        if "quant_cache" in n or "cache" in n:
            return layer, ltype, "attn:kv_write"
        return layer, ltype, "attn:misc_elementwise"
    if mod == "gdn":
        if "conv1d" in n or "conv" in n:
            return layer, ltype, "gdn:conv1d"
        if any(s in n for s in ("chunk", "delta", "solve_tril", "recompute_w_u", "cumsum", "l2norm", "merge_16x16",
                                "kkt", "fwd_kernel")):
            return layer, ltype, "gdn:scan(FLA)"
        return layer, ltype, "gdn:gating/misc"
    return layer, ltype, "residual/elementwise"


# ------------------------------------------------------------------------------------------------ ninfer
def op_ninfer(stack, name, gemm_pos):
    n = name.lower()
    layer, ltype, mod = None, None, None
    for text, payload, _ in stack:
        if text == "prefill.layer.gdn":
            layer, ltype = int(payload), "gdn"
        elif text == "prefill.layer.full":
            layer, ltype = int(payload), "attn"
        elif text in ("prefill.gdn", "prefill.attention"):
            mod = ltype
        elif text == "prefill.post_mixer":
            mod = "mlp"
    if layer is None:
        return None, None, "outside_layers"
    is_gemm = "tma_kernel" in n or "tma_mma_kernel" in n or "a16" in n and "mma" in n
    if mod == "mlp":
        if "rmsnorm" in n:
            return layer, ltype, "norm"
        if "nvfp4_a4_quantize" in n or "a8_quantize" in n:
            return layer, ltype, f"{'gate_up' if gemm_pos == 0 else 'down_proj'}:act_quant"
        if "split_k_reduce" in n:
            return layer, ltype, f"{'gate_up' if gemm_pos == 0 else 'down_proj'}:splitk_reduce"
        if is_gemm:
            return layer, ltype, f"{'gate_up' if gemm_pos == 0 else 'down_proj'}:gemm"
        return layer, ltype, f"mlp:other({name[:40]})"
    if mod in ("gdn", "attn"):
        inp = "in_proj_qkvz" if mod == "gdn" else "qkv_proj"
        outp = "out_proj" if mod == "gdn" else "o_proj"
        which = inp if gemm_pos == 0 else outp
        if "rmsnorm" in n and "gating" not in n:
            if mod == "attn" and "128" in name or "256>" in name and "(int)0, (int)128" in name:
                return layer, ltype, "attn:qk_norm"
            return layer, ltype, "norm" if gemm_pos == 0 and "5120" in name else f"{mod}:gated_norm" if mod == "gdn" else "attn:qk_norm"
        if "quantize" in n:
            return layer, ltype, f"{which}:act_quant"
        if "split_k_reduce" in n:
            return layer, ltype, f"{which}:splitk_reduce"
        if is_gemm:
            return layer, ltype, f"{which}:gemm"
        if mod == "gdn":
            if "gating_proj" in n:
                return layer, ltype, "gdn:in_proj_ba(bf16, fused norm)"
            if "conv1d" in n:
                return layer, ltype, "gdn:conv1d"
            if "recurrence" in n or "prepare_kernel" in n or "gated_delta" in n:
                return layer, ltype, "gdn:scan"
            if "rmsnorm" in n:
                return layer, ltype, "gdn:gated_norm"
            return layer, ltype, f"gdn:other({name[:40]})"
        if "kv_tiled_mma" in n or "attention" in n and "merge" not in n:
            return layer, ltype, "attn:attention"
        if "merge" in n:
            return layer, ltype, "attn:merge"
        if "rope" in n:
            return layer, ltype, "attn:rope"
        if "kv_cache_append" in n:
            return layer, ltype, "attn:kv_write"
        if "sigmoid" in n:
            return layer, ltype, "attn:misc_elementwise"
        return layer, ltype, f"attn:other({name[:40]})"
    return layer, ltype, f"layer:other({name[:40]})"


def busy_union(iv):
    iv = sorted(iv)
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--stack", choices = ("ours", "ninfer"), required = True)
    ap.add_argument("--chunks", default = None, help = "ninfer: prefill.chunk indices to keep (comma list)")
    ap.add_argument("--nchunks", type = int, default = 0, help = "ours: chunks in the capture (divide by)")
    ap.add_argument("--skip-groups", type = int, default = 0, help = "ours: drop the first N 'grp:' ranges (the "
                    "group right after the profiler-start idle gap runs at a boosted clock)")
    ap.add_argument("--json")
    ap.add_argument("--dump-layer", type = int, default = None)
    a = ap.parse_args()
    ranges, api, kernels = load(a.sqlite)
    st = stacks_for(ranges, api, kernels)

    keep_idx = list(range(len(kernels)))
    nchunks = a.nchunks or 1
    if a.stack == "ours" and a.skip_groups:
        grps = sorted([r for r in ranges if r[2].startswith("grp:")], key = lambda r: r[0])
        drop = {g[0] for g in grps[: a.skip_groups]}
        keep_idx = [i for i in keep_idx if not any(t.startswith("grp:") and s0 in drop for t, _, s0 in st[i])]
    if a.stack == "ninfer":
        chunks = sorted([r for r in ranges if r[2] == "prefill.chunk"], key = lambda r: r[0])
        sel = set(int(x) for x in a.chunks.split(",")) if a.chunks else set(range(len(chunks)))
        nchunks = len(sel)
        sel_starts = {chunks[i][0] for i in sel}
        keep_idx = [i for i in keep_idx if any(t == "prefill.chunk" and s0 in sel_starts for t, _, s0 in st[i])]
    # ninfer GEMM position inside each mixer / post-mixer range
    gpos = {}
    if a.stack == "ninfer":
        # quantize kernels precede their GEMM (position = GEMMs launched before them in the range); a split-K reduce
        # follows its GEMM (position = GEMMs before - 1)
        cnt = defaultdict(int)
        for i in keep_idx:
            n = kernels[i][3].lower()
            enc = [x for x in st[i] if x[0] in ("prefill.gdn", "prefill.attention", "prefill.post_mixer")]
            if not enc:
                continue
            key = enc[-1][2]
            if "tma_kernel" in n or "tma_mma_kernel" in n:
                gpos[i] = cnt[key]
                cnt[key] += 1
            elif "split_k_reduce" in n:
                gpos[i] = max(0, cnt[key] - 1)
            else:
                gpos[i] = cnt[key]
    agg = defaultdict(lambda: defaultdict(float))       # ltype -> op -> ns
    cntk = defaultdict(lambda: defaultdict(int))
    layers_of = defaultdict(set)
    per_layer = defaultdict(float)
    iv = []
    attr = []
    ltype_of = {}
    for i in keep_idx:
        s, e, _, short, full, *_ = kernels[i]
        if a.stack == "ours":
            layer, lt, op = op_ours(st[i], full or short)
        else:
            layer, lt, op = op_ninfer(st[i], full or short, min(gpos.get(i, 0), 1))
        if layer is not None and lt is not None:
            ltype_of[layer] = lt
        attr.append((i, layer, lt, op))
    for i, layer, lt, op in attr:
        s, e, _, short, full, *_ = kernels[i]
        iv.append((s, e))
        if lt is None and layer is not None:
            lt = ltype_of.get(layer)
        if a.dump_layer is not None and layer == a.dump_layer:
            print(f"{(e - s) / 1e3:9.1f} us  {op:34s} {[x[0][:40] for x in st[i]][-2:]} {short[:70]}")
        lt = lt or "-"
        agg[lt][op] += e - s
        cntk[lt][op] += 1
        if layer is not None:
            layers_of[lt].add(layer)
            per_layer[layer] += e - s
    span = (max(e for _, e in iv) - min(s for s, _ in iv)) if iv else 0
    kern = sum(e - s for s, e in iv)
    busy = busy_union(iv)
    res = {"stack": a.stack, "nchunks": nchunks, "kernels": len(iv), "kernel_ms": kern / 1e6, "span_ms": span / 1e6,
           "busy_ms": busy / 1e6, "idle_ms": (span - busy) / 1e6,
           "per_chunk_ms": {"span": span / 1e6 / nchunks, "kernel": kern / 1e6 / nchunks},
           "layers": {lt: sorted(v) for lt, v in layers_of.items()},
           "ops": {lt: {op: {"us_per_chunk": ns / 1e3 / nchunks, "launches": cntk[lt][op]}
                        for op, ns in sorted(d.items(), key = lambda kv: -kv[1])} for lt, d in agg.items()},
           "per_layer_us_per_chunk": {str(k): v / 1e3 / nchunks for k, v in sorted(per_layer.items())}}
    print(f"{a.stack}: {len(iv)} kernels, {nchunks} chunks, kernel {kern / 1e6:.2f} ms, span {span / 1e6:.2f} ms, "
          f"idle {(span - busy) / 1e6:.2f} ms ({(span - busy) / span * 100 if span else 0:.1f}%)")
    for lt, d in agg.items():
        nl = len(layers_of[lt]) or 1
        print(f"--- {lt} ({nl} layers) ms/chunk total, us/layer/chunk")
        for op, ns in sorted(d.items(), key = lambda kv: -kv[1]):
            print(f"  {op:40s} {ns / 1e6 / nchunks:8.3f} ms  {ns / 1e3 / nchunks / nl:8.1f} us/layer  n={cntk[lt][op]}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent = 1)


if __name__ == "__main__":
    main()
