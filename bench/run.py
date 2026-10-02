"""`python -m bench run --suite quick|full`"""
from __future__ import annotations

import sys
import time

from . import env, measure, report
from .model import load

SUITES = {
    # quick: <= ~3 min including model load with a warm JIT cache
    "quick": {
        "cache_size": 40960,
        "slots": 1,
        "prefill": [2048, 8192, 32768],
        "decode_depths": [0, 4096, 32768],
        "decode_steps": 64,
        "s5_depths": [0, 4096, 32768],
        "s5_steps": 32,
        "batch": [],
        "gen_tokens": 256,
        "plain_gen": False,
    },
    # full: adds 64k/128k context, bs 4/8 decode and a non-speculative generator baseline
    "full": {
        "cache_size": 132096,
        "slots": 8,
        "prefill": [2048, 8192, 32768, 65536, 131072],
        "decode_depths": [0, 4096, 32768, 65536, 131072],
        "decode_steps": 64,
        "s5_depths": [0, 4096, 32768, 131072],
        "s5_steps": 32,
        "batch": [4, 8],
        "gen_tokens": 256,
        "plain_gen": True,
    },
}


def run(args) -> int:
    import torch
    S = dict(SUITES[args.suite])
    reps = args.reps or 3
    t_start = time.perf_counter()
    res = {
        "schema": 1,
        "kind": "run",
        "suite": args.suite,
        "tag": args.tag,
        "timestamp": report.timestamp(),
        "argv": sys.argv[1:],
        "reps": reps,
        "env": env.snapshot(),
        "gpu_before": env.gpu_state(),
    }
    if res["gpu_before"].get("compute_apps"):
        print(f" !! other GPU processes present: {res['gpu_before']['compute_apps']}")

    L = load(cache_size = S["cache_size"], max_batch_size = S["slots"])
    res["model"] = L.info
    print(f" -- loaded in {L.load_time_s:.1f} s, warmup {L.warmup_time_s:.1f} s")

    metrics, timings, details = {}, {"load_s": round(L.load_time_s, 2), "warmup_s": round(L.warmup_time_s, 2)}, {}

    def section(name, fn):
        t = time.perf_counter()
        out = fn()
        timings[name + "_s"] = round(time.perf_counter() - t, 2)
        print(f" -- {name}: {timings[name + '_s']:.1f} s")
        return out

    metrics.update(section("prefill", lambda: measure.measure_prefill(L, S["prefill"], reps)))
    metrics.update(section("decode", lambda: measure.measure_decode(
        L, S["decode_depths"], S["decode_steps"], reps, name = "decode_bs1_tok_s")))
    metrics.update(section("verify_s5", lambda: measure.measure_decode(
        L, S["s5_depths"], S["s5_steps"], reps, seqlen = 5, history = True, name = "fwd_s5_per_s", unit = "fwd/s")))
    for bsz in S["batch"]:
        metrics.update(section(f"decode_bs{bsz}", lambda: measure.measure_decode(
            L, [0, 4096], S["decode_steps"], reps, bsz = bsz, name = f"decode_bs{bsz}_tok_s")))

    def gen():
        m, d = measure.measure_generate(L, reps, S["gen_tokens"], mtp = True, prefix = "mtp")
        details["generate"] = d
        return m
    metrics.update(section("generate_mtp", gen))
    if S["plain_gen"]:
        def gen_plain():
            m, d = measure.measure_generate(L, reps, S["gen_tokens"], mtp = False, prefix = "plain")
            details["generate_plain"] = d
            return m
        metrics.update(section("generate_plain", gen_plain))

    res["metrics"] = metrics
    res["details"] = details
    res["gpu_after"] = env.gpu_state()
    res["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    timings["total_s"] = round(time.perf_counter() - t_start, 1)
    res["timings"] = timings

    path = report.write_result(res, tag = args.tag or args.suite)
    print()
    print(report.metrics_table(metrics))
    g = details.get("generate", {})
    print(f"\nMTP acceptance (all prompts): {g.get('acceptance_rate_all', float('nan')):.3f}   "
          f"hashes: " + ", ".join(f"{k}={v['token_hash']}" for k, v in g.items() if isinstance(v, dict)))
    gb, ga = res["gpu_before"], res["gpu_after"]
    print(f"GPU before: {gb.get('clocks.sm')} MHz SM, {gb.get('temperature.gpu')} C, {gb.get('power.limit')} W limit"
          f" | after: {ga.get('clocks.sm')} MHz, {ga.get('temperature.gpu')} C, throttle {ga.get('clocks_throttle_reasons.active')}")
    print(f"timings: {timings}")
    print(f"wrote {path.relative_to(report.ROOT)}")

    if args.compare:
        base = report.load_result(args.compare)
        text, _ = report.compare(base, res)
        print(f"\nvs {args.compare}:\n{text}")
    return 0
