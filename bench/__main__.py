"""python -m bench <command> ...   (see docs/BENCHMARK.md)"""
from __future__ import annotations

import argparse
import os
import sys

# Production TabbyAPI runs with cuda_malloc_async: true. Must be set before torch initializes CUDA.
# EXL3OPT_ALLOC=native opts out.
if os.environ.get("EXL3OPT_ALLOC", "async") == "async":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")

# exllamav3's cooperative-kernel autotuner picks GEMM kernels by timing and persists the choice (default
# ~/.cache/exllamav3, i.e. the container's ephemeral layer). Different picks change the numerics (decode KL
# ~3e-3 between two fresh tunings) and the speed, so a container redeploy silently changed both. Pin it: the
# tune cache lives on the persistent /cache volume, seeded from the committed results/reference copy.
def _pin_tune_cache():
    if os.environ.get("EXLLAMAV3_TUNE_CACHE") or not os.path.isdir("/cache"):
        return
    import shutil
    d = "/cache/exllamav3-autotune"
    os.makedirs(d, exist_ok = True)
    f = os.path.join(d, "coop_autotune_v1.bin")
    seed = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "reference", "coop_autotune_v1.bin")
    if not os.path.exists(f) and os.path.exists(seed):
        shutil.copyfile(seed, f)
    os.environ["EXLLAMAV3_TUNE_CACHE"] = d


_pin_tune_cache()


def main(argv = None) -> int:
    p = argparse.ArgumentParser(prog = "python -m bench")
    sub = p.add_subparsers(dest = "cmd", required = True)

    r = sub.add_parser("run", help = "benchmark suite")
    r.add_argument("--suite", choices = ["quick", "full"], default = "quick")
    r.add_argument("--tag", default = None)
    r.add_argument("--compare", default = None, help = "result JSON to diff against (e.g. results/baseline.json)")
    r.add_argument("--reps", type = int, default = None, help = "repetitions per metric (default 3)")

    c = sub.add_parser("correctness", help = "logits / generation check vs results/reference/")
    c.add_argument("--update-reference", action = "store_true", help = "(re)create the reference")
    c.add_argument("--strict", action = "store_true", help = "fail unless bit-exact logits and identical tokens")
    c.add_argument("--tag", default = None)
    c.add_argument("--ref-dir", default = None, help = "alternate reference directory (default results/reference)")

    f = sub.add_parser("profile", help = "torch.profiler over decode / MTP / prefill steps")
    f.add_argument("--mode", choices = ["decode", "mtp", "prefill"], default = "decode")
    f.add_argument("--steps", type = int, default = 20)
    f.add_argument("--context", type = int, default = 512, help = "context depth before the profiled steps")
    f.add_argument("--seqlen", type = int, default = 1, help = "decode mode: tokens per forward (5 = MTP verify shape)")
    f.add_argument("--top", type = int, default = 25)
    f.add_argument("--tag", default = None)
    f.add_argument("--trace", action = "store_true", help = "also export a chrome trace (results/profiles/*.trace.json.gz)")
    f.add_argument("--nsys", action = "store_true", help = "re-run this command under nsys (writes .nsys-rep)")

    k = sub.add_parser("kernels", help = "model-free EXL3 linear microbench at real layer shapes")
    k.add_argument("--shapes", default = "model", help = "'model' (default)")
    k.add_argument("--m", default = "1,2,4,5,8,16,64,2048", help = "comma-separated row counts")
    k.add_argument("--iters", type = int, default = 200)
    k.add_argument("--tag", default = None)
    k.add_argument("--compare", default = None)

    m = sub.add_parser("compare", help = "delta table between two result files")
    m.add_argument("a")
    m.add_argument("b")

    n = sub.add_parser("noise", help = "derive bench/noise.json from repeated baseline runs")
    n.add_argument("files", nargs = "+")
    n.add_argument("--factor", type = float, default = 1.0)

    from .spec import add_args as spec_args
    spec_args(sub)

    args = p.parse_args(argv)

    if args.cmd == "run":
        from .run import run
        return run(args)
    if args.cmd == "correctness":
        from .correctness import main as cmain
        return cmain(args)
    if args.cmd == "profile":
        from .profile import main as pmain
        return pmain(args)
    if args.cmd == "kernels":
        from .kernels import main as kmain
        return kmain(args)
    if args.cmd == "spec":
        from .spec import main as smain
        return smain(args)
    if args.cmd == "spec-table":
        from .spec import table
        print(table(args.files))
        return 0
    if args.cmd == "compare":
        from . import report
        a, b = report.load_result(args.a), report.load_result(args.b)
        if a.get("kind") == "kernels" or b.get("kind") == "kernels":
            from .kernels import compare_kernels
            print(compare_kernels(a, b))
            return 0
        text, summary = report.compare(a, b)
        print(text)
        return 0
    if args.cmd == "noise":
        import json
        from . import report
        results = [report.load_result(f) for f in args.files]
        bands = report.noise_from_runs(results, args.factor)
        out = {
            "_meta": {
                "derived_from": [os.path.basename(f) for f in args.files],
                "method": "max(range of run medians / mean, median within-run spread / 2) per metric, relative",
                "factor": args.factor,
            },
            "metrics": bands,
        }
        report.NOISE_FILE.write_text(json.dumps(out, indent = 1) + "\n")
        for k, v in bands.items():
            print(f"{k:40s} ±{v * 100:.2f}%")
        print(f"wrote {report.NOISE_FILE}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
