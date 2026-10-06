"""Long-context numerics of prefill attention variants (22-prefill-attention-v3), one process, model loaded once.

`python -m bench.attn_numerics [--contexts 16384,32768,131072] [--tail 2048] [--windows 4] [--variants exact,row,g32,triton,split1]`

For every context C and window w (token offset w * --stride into the workload stream) the production prefill path
(INT8 GEMMs, chunk 2048, layer-major groups) prefills C tokens and then runs the next `--tail` tokens as one more
prefill chunk; the tail's logits are compared against the `exact` variant (default qattn path: hi/lo q, bit-identical
v2/v3 kernels): mean / p99 / max KL, top-1 agreement, max |dlogit| and the tail's PPL on the true next tokens.
Variants (switched in-process through the qattn module globals / env read per call):
  exact   exact qattn prefill (EXL3_QATTN_PF_Q8=0: hi/lo q, bit-identical v2/v3 kernels; reference)
  row     EXL3_QATTN_PF_Q8=row: q as one int8 per row (v3 kernel)
  g32     EXL3_QATTN_PF_Q8=g32: q as one int8 per (row, 32-group)
  triton  EXL3_QATTN_PREFILL=0: Triton FA2 over an fp16 dequantized copy (noise yardstick: an equivalent kernel)
  split1  EXL3_QATTN_PF_SPLITS=1: one key split instead of the heuristic's (yardstick: fp32 merge order only)
  v1q8    EXL3_QATTN_PF_MODE=1: v1 kernel with int8-per-row q (must equal `row` bitwise; sanity check)
Prints one `ATTNNUM {...}` JSON line per (context, window) and a summary line; --json writes everything.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from .chunk_numerics import run
from .model import load, workload_ids


def _set_variant(name: str):
    from exllamav3.modules.attention_fn import qattn
    qattn._env_pf_q8 = "0"
    qattn._env_prefill = os.environ.get("EXL3_QATTN_PREFILL", "")
    qattn._pf_mode = 0
    os.environ.pop("EXL3_QATTN_PF_SPLITS", None)
    if name == "row":
        qattn._env_pf_q8 = "row"
    elif name == "g32":
        qattn._env_pf_q8 = "g32"
    elif name == "triton":
        qattn._env_prefill = "0"
    elif name == "split1":
        os.environ["EXL3_QATTN_PF_SPLITS"] = "1"
    elif name == "v1q8":
        qattn._pf_mode = 1
    else:
        assert name == "exact", name


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default = "16384,32768,131072")
    ap.add_argument("--tail", type = int, default = 2048)
    ap.add_argument("--windows", type = int, default = 4)
    ap.add_argument("--stride", type = int, default = 24576, help = "token offset between windows")
    ap.add_argument("--variants", default = "exact,row,g32,triton,split1")
    ap.add_argument("--chunk", type = int, default = 2048)
    ap.add_argument("--json", default = None)
    args = ap.parse_args()

    contexts = [int(c) for c in args.contexts.split(",")]
    variants = [v for v in args.variants.split(",") if v != "exact"]
    L = load(cache_size = max(contexts) + args.tail + 256, mtp = False)
    stream = workload_ids(L.tokenizer, max(contexts) + args.tail + 1 + (args.windows - 1) * args.stride)

    import bench.chunk_numerics as cn
    rows = []
    for C in contexts:
        for w in range(args.windows):
            off = w * args.stride
            ids = stream[:, off: off + C + args.tail + 1]
            cn.workload_ids = lambda tok, n, _ids = ids: _ids    # run() takes the first C + tail tokens
            tg = ids[0, C + 1: C + args.tail + 1]
            nll = lambda lp: -lp.gather(1, tg.view(-1, 1)).mean().item()
            _set_variant("exact")
            ref = run(L, C, args.chunk, args.tail)
            lr = torch.log_softmax(ref, -1)
            row = {"context": C, "window": w, "offset": off, "tail": args.tail, "ppl_exact": math.exp(nll(lr))}
            for v in variants:
                _set_variant(v)
                x = run(L, C, args.chunk, args.tail)
                lx = torch.log_softmax(x, -1)
                kl = (lr.exp() * (lr - lx)).sum(-1)
                row[v] = {
                    "bit_exact": bool(torch.equal(ref, x)),
                    "mean_kl": kl.mean().item(),
                    "p99_kl": kl.quantile(0.99).item(),
                    "max_kl": kl.max().item(),
                    "top1": (ref.argmax(-1) == x.argmax(-1)).float().mean().item(),
                    "max_abs_dlogit": (ref - x).abs().max().item(),
                    "ppl": math.exp(nll(lx)),
                }
                row[v]["dppl_pct"] = 100.0 * (row[v]["ppl"] / row["ppl_exact"] - 1.0)
                if v == "v1q8" and "row" in variants:
                    row[v]["note"] = "compare with row"
            _set_variant("exact")
            print("ATTNNUM " + json.dumps(row), flush = True)
            rows.append(row)

    summary = {}
    for C in contexts:
        rs = [r for r in rows if r["context"] == C]
        summary[C] = {v: {k: sum(r[v][k] for r in rs) / len(rs) for k in ("mean_kl", "p99_kl", "top1", "dppl_pct")}
                      | {"max_kl": max(r[v]["max_kl"] for r in rs)} for v in variants}
    print("ATTNNUM_SUMMARY " + json.dumps(summary), flush = True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": rows, "summary": summary, "args": vars(args)}, f, indent = 1)


if __name__ == "__main__":
    main()
