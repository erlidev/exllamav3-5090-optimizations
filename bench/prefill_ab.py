"""Prefill-only measurement for quick A/B runs (env toggles are read per process):
`python -m bench.prefill_ab [--lengths 2048,8192,32768] [--reps 3] [--tag T] [--separate]` -> one JSON line on stdout.
--separate: each length as its own prefill from position 0 (default: one pass to the longest length, timed at each
length), which layer-major prefill groups (EXL3_PREFILL_GROUP) need to run full groups at every length."""
from __future__ import annotations

import argparse
import json
import os

from . import env as envmod, measure
from .model import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default = "2048,8192,32768")
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--tag", default = "")
    ap.add_argument("--cache", type = int, default = 0)
    ap.add_argument("--separate", action = "store_true")
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    L = load(cache_size = args.cache or max(40960, max(lengths) + 2048), mtp = False)
    import torch
    torch.cuda.reset_peak_memory_stats()
    r = measure.measure_prefill(L, lengths, args.reps, separate = args.separate)
    env = {k: v for k, v in os.environ.items() if k.startswith("EXL3")}
    mem = {"peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
           "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
           "chunk": measure.CHUNK_SIZE, "group": measure.prefill_group_size(L), "separate": args.separate}
    print("PREFILL " + json.dumps({"tag": args.tag, "env": env, "int8": envmod.prefill_int8(), "mem": mem, "result": r},
                                  default = str))


if __name__ == "__main__":
    main()
