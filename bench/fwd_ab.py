"""Forward-level decode / verify measurement for quick A/B runs (env toggles are read per process, so alternate
processes ABAB to cancel thermal drift; see bench/fwd_ab.sh):
`python -m bench.fwd_ab [--seqlens 1,5] [--depths 0,32768] [--steps 64] [--reps 3] [--ndt 4] [--tag T]`
-> one `FWD {json}` line on stdout: forward passes per second per (seqlen, depth), measured like the quick suite's
decode_bs1 / fwd_s5_per_s (seqlen > 1 uses recurrent history + rewind, i.e. the speculative verify shape).

`python -m bench.fwd_ab --summary LOG` prints per variant the median over rounds and the paired per-round delta vs
the first variant (stdlib only, runs locally)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys


def summary(path: str):
    rounds, order = [], []
    for line in open(path):
        if not line.startswith("FWD "):
            continue
        d = json.loads(line[4:])
        tag = d["tag"] or "default"
        if tag not in order:
            order.append(tag)
        if tag == order[0]:
            rounds.append({})
        rounds[-1][tag] = {k: v["median"] for k, v in d["result"].items()}
    ref = order[0]
    keys = list(next(iter(rounds[0].values())).keys())
    print(f"{len(rounds)} rounds; reference = {ref}; forward passes / s (median), paired delta [min, max]")
    print(f"{'variant':40s} " + " ".join(f"{k:>26s}" for k in keys))
    for tag in order:
        cells = []
        for k in keys:
            vals = [r[tag][k] for r in rounds if tag in r]
            med = statistics.median(vals)
            if tag == ref:
                cells.append(f"{med:9.2f}{'':17s}")
            else:
                ds = [100 * (r[tag][k] / r[ref][k] - 1) for r in rounds if tag in r and ref in r]
                cells.append(f"{med:9.2f} {statistics.median(ds):+5.1f}% [{min(ds):+.1f},{max(ds):+.1f}]")
        print(f"{tag[:40]:40s} " + " ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqlens", default = "1,5")
    ap.add_argument("--depths", default = "0,32768")
    ap.add_argument("--steps", type = int, default = 64)
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--ndt", type = int, default = 4, help = "MTP draft length the model is loaded with (recurrent history)")
    ap.add_argument("--tag", default = "")
    ap.add_argument("--summary", default = "")
    args = ap.parse_args()
    if args.summary:
        summary(args.summary)
        return
    from . import env as envmod, measure, model as bmodel
    bmodel.NUM_DRAFT_TOKENS = args.ndt
    seqlens = [int(x) for x in args.seqlens.split(",")]
    depths = [int(x) for x in args.depths.split(",")]
    L = bmodel.load(cache_size = max(40960, max(depths) + 4096), mtp = True)
    res = {}
    for s in seqlens:
        r = measure.measure_decode(L, depths, args.steps, args.reps, seqlen = s, history = s > 1,
                                   name = f"s{s}", unit = "fwd/s")
        res.update(r)
    env = {k: v for k, v in os.environ.items() if k.startswith("EXL3")}
    print("FWD " + json.dumps({"tag": args.tag, "env": env, "gpu": envmod.gpu_state(), "result": res}, default = str))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
