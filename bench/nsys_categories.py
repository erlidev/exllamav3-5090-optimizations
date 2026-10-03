"""Kernel-category breakdown of an nsys capture (sqlite export), for prefill comparisons.

    python bench/nsys_categories.py REPORT.sqlite --tokens N [--json OUT.json] [--top 40]

Classifies every kernel in the capture by name into: gemm (weight GEMMs incl. fused epilogues), weight_dequant
(EXL3 reconstruct-to-FP16 kernels feeding the prefill HGEMM), act_quant
(activation quantization feeding low-precision GEMMs, split-K reductions), gdn (chunked/recurrent scan, its
prepare kernels, conv1d, gating/control), attention (attention + KV append/quant + rope/qk-norm), norm_elementwise
(RMSNorm, gated norm, residual adds, activations, copies), lm_head_sample, other. Patterns cover both exllamav3
(EXL3 GEMM, flash-attn, FLA/Triton GDN) and ninfer kernel names. Prints per-category ms, ms per 1k tokens, %, and
the top kernels. Needs only the stdlib (sqlite3)."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import defaultdict

# Order matters: the first matching pattern wins.
CATEGORIES: list[tuple[str, str]] = [
    ("lm_head_sample", r"argmax|sample|topk|top_k|softmax_sample|lm_head|logits"),
    ("weight_dequant", r"reconstruct"),
    ("act_quant", r"quant_act_kernel|quantize_kernel|a8_quantize|a4_quantize|split_?k.*reduc|reduce_partials|splitk_reduce"),
    ("attention", r"flash|fmha|attention|attn|kv_cache|kv_append|paged|rope|causal_merge|tiled_merge|context_query"
                  r"|mxfp8_kv|grouped_mma.*kv|hadamard"),
    ("gdn", r"gated_delta|delta_rule|gdn|chunk_.*(fwd|bwd)|recurrence|prepare_kernel|conv1d|solve_tril"
            r"|chunk_local_cumsum|chunk_scaled_dot|recompute_w_u|wy_|fused_recurrent|l2norm|merge_16x16"),
    ("gemm", r"gemm|mma|exl3_|hgemm|nvfp4|fp8_a8|fp8_a16|linear|matmul|cutlass|sm\d+_xmma|ampere_|sm80_|sm90_"
             r"|swiglu|linear_add"),
    ("norm_elementwise", r"norm|add|mul|silu|sigmoid|act|copy|cast|elementwise|vectorized|fill|embedding|cat"
                         r"|index|gather|scatter|transpose|unrolled|reduce"),
]
_RX = [(c, re.compile(p, re.I)) for c, p in CATEGORIES]


def classify(name: str) -> str:
    for c, rx in _RX:
        if rx.search(name):
            return c
    return "other"


def load(path: str):
    con = sqlite3.connect(path)
    q = """SELECT COALESCE(s2.value, s1.value) AS name, k.end - k.start AS dur, s1.value AS short,
                  k.gridX, k.gridY, k.gridZ, k.blockX
           FROM CUPTI_ACTIVITY_KIND_KERNEL k
           LEFT JOIN StringIds s1 ON s1.id = k.shortName
           LEFT JOIN StringIds s2 ON s2.id = k.demangledName"""
    rows = con.execute(q).fetchall()
    span = con.execute("SELECT MIN(start), MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    return rows, (span[1] - span[0]) if span[0] is not None else 0


def short(name: str, n: int = 100) -> str:
    name = re.sub(r"\s+", " ", name)
    return name if len(name) <= n else name[: n - 3] + "..."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--tokens", type = int, required = True, help = "prompt tokens processed in the capture")
    ap.add_argument("--json")
    ap.add_argument("--top", type = int, default = 40)
    a = ap.parse_args()
    rows, span_ns = load(a.sqlite)
    by_cat = defaultdict(float)
    by_kernel = defaultdict(lambda: [0.0, 0, ""])
    for name, dur, sname, *_ in rows:
        # Classify on the bare function name (template arguments can contain misleading words), falling back to
        # the full demangled name when the bare name matches nothing.
        c = classify(sname or name)
        if c == "other":
            c = classify(name)
        by_cat[c] += dur
        k = by_kernel[name]
        k[0] += dur
        k[1] += 1
        k[2] = c
    total = sum(by_cat.values())
    per_k = 1000.0 / a.tokens
    print(f"kernels {len(rows)}, kernel time {total / 1e6:.2f} ms, first-start..last-end span {span_ns / 1e6:.2f} ms, "
          f"busy {total / span_ns * 100 if span_ns else 0:.1f}%, tokens {a.tokens} -> "
          f"{a.tokens / (span_ns / 1e9) if span_ns else 0:.0f} tok/s over the span")
    print(f"{'category':18s} {'ms':>9s} {'ms/1k tok':>10s} {'%':>6s}")
    cats = {}
    for c in [c for c, _ in CATEGORIES] + ["other"]:
        v = by_cat.get(c, 0.0)
        cats[c] = {"ms": v / 1e6, "ms_per_1k_tok": v / 1e6 * per_k, "pct": v / total * 100 if total else 0}
        print(f"{c:18s} {v / 1e6:9.2f} {v / 1e6 * per_k:10.3f} {cats[c]['pct']:6.1f}")
    top = sorted(by_kernel.items(), key = lambda kv: -kv[1][0])[: a.top]
    print(f"\n{'ms':>8s} {'count':>6s} {'avg us':>8s} {'%':>5s}  cat / kernel")
    for name, (d, n, c) in top:
        print(f"{d / 1e6:8.2f} {n:6d} {d / n / 1e3:8.1f} {d / total * 100:5.1f}  {c:16s} {short(name)}")
    if a.json:
        out = {"sqlite": a.sqlite, "tokens": a.tokens, "kernel_ms": total / 1e6, "span_ms": span_ns / 1e6,
               "categories": cats,
               "kernels": [{"name": n, "ms": d / 1e6, "count": k, "category": c} for n, (d, k, c) in
                           sorted(by_kernel.items(), key = lambda kv: -kv[1][0])]}
        with open(a.json, "w") as f:
            json.dump(out, f, indent = 1)


if __name__ == "__main__":
    main()
