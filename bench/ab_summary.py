"""Summarize an alternating prefill A/B log (bench/prefill_ab.sh output): per variant and length the median over
rounds, and the paired per-round delta vs the first variant (min/median/max), which cancels slow thermal drift.
`python bench/ab_summary.py results/scratch/x.jsonl` (stdlib only)"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict


def main(path: str):
    rounds = []          # list of {tag: {len: tok/s}} in file order; a round ends when the first tag reappears
    order = []
    for line in open(path):
        if not line.startswith("PREFILL "):
            continue
        d = json.loads(line[8:])
        tag = d["tag"] or "default"
        if tag not in order:
            order.append(tag)
        if tag == order[0]:
            rounds.append({})
        rounds[-1][tag] = {int(k.split("@")[1]): v["median"] for k, v in d["result"].items()}
    ref = order[0]
    lengths = sorted(next(iter(rounds[0].values())).keys())
    print(f"{len(rounds)} rounds; reference = {ref}")
    print(f"{'variant':45s} " + " ".join(f"{L:>22d}" for L in lengths))
    for tag in order:
        cells = []
        for L in lengths:
            vals = [r[tag][L] for r in rounds if tag in r]
            med = statistics.median(vals)
            if tag == ref:
                cells.append(f"{med:9.0f}{'':13s}")
            else:
                ds = [100 * (r[tag][L] / r[ref][L] - 1) for r in rounds if tag in r and ref in r]
                cells.append(f"{med:9.0f} {statistics.median(ds):+5.1f}% [{min(ds):+.1f},{max(ds):+.1f}]")
        print(f"{tag[:45]:45s} " + " ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1])
