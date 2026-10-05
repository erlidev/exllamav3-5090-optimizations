"""`python -m bench run --suite quick|full`"""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import env, measure, report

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
        "spec": None,
    },
    # full: adds 64k/128k context, bs 4/8 decode, a non-speculative generator baseline and the `bench spec`
    # production metrics: MTP4 / MTP5 / plain e2e (12 prompts x 512 tokens), MTP4 / MTP5 decode after a 32k context,
    # draft-side VRAM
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
        "spec": {"ndt": [4, 5], "plain": True, "tokens": 512, "contexts": [32768], "ctx_tokens": 384, "ctx_prompts": 4},
    },
}

# Draft-side VRAM is reported for the production TabbyAPI config (153,600-token cache, one recurrent slot), computed
# from the measured components (the draft KV cache scales with the cache size, the recurrent history with the slots)
PROD_CACHE_TOKENS = 153600


def _load(S: dict):
    """Quick: bench.model.load (production draft length 4). Suites with a spec section: bench.spec.load_spec (same
    model_init path, plus per-load VRAM accounting; recurrent history sized for the longest draft length)."""
    from .model import DEFAULT_MODEL, Loaded, load, model_info
    if not S["spec"]:
        return load(cache_size = S["cache_size"], max_batch_size = S["slots"]), None
    from . import spec as specmod
    hist = max(S["spec"]["ndt"])
    objs, acct = specmod.load_spec("mtp", S["cache_size"], hist, max_batch_size = S["slots"])
    info = model_info(objs.model, DEFAULT_MODEL, S["cache_size"], True, 4, S["slots"], acct["load_time_s"],
                      acct["warmup_time_s"], max_history = hist)
    L = Loaded(objs.model, objs.model.config, objs.cache, objs.tokenizer, objs.draft_model, objs.draft_cache, None,
               acct["load_time_s"], acct["warmup_time_s"], info)
    return L, acct


def _single(v: float, unit: str, higher_is_better: bool = True, spread: list[float] | None = None) -> dict:
    vals = spread or [v]
    return {"median": v, "min": min(vals), "max": max(vals), "reps": [round(x, 4) for x in vals], "unit": unit,
            "higher_is_better": higher_is_better}


def spec_section(L, acct: dict, sp: dict, reps: int, details: dict) -> dict:
    """bench spec measurements on the loaded model (same functions, same prompts; see docs/BENCHMARK.md)"""
    from . import spec as specmod
    from .model import prompt_ids
    S = argparse.Namespace(model = L.model, cache = L.cache, tokenizer = L.tokenizer, draft_model = L.draft_model,
                           draft_cache = L.draft_cache)
    prompts = json.loads(specmod.PROMPTS.read_text())["prompts"]
    ids = {p["name"]: prompt_ids(L.tokenizer, p) for p in prompts}
    metrics, det = {}, {"generate": {}, "context": {}, "vram": acct}
    for ndt in ([0] if sp["plain"] else []) + sp["ndt"]:
        m, d, line = specmod.measure_e2e(S, prompts, ids, ndt, False, sp["tokens"], reps)
        print(line, flush = True)
        metrics.update(m)
        # keep the summary and per-prompt token hashes (not the token lists)
        d["prompts"] = {n: {"prompt_tokens": v["prompt_tokens"], "token_hash": measure.token_hash(v["tokens"]),
                            "reproducible_across_reps": v["reproducible_across_reps"]}
                        for n, v in d["prompts"].items()}
        det["generate"]["plain" if not ndt else str(ndt)] = d
    for ndt in sp["ndt"]:
        for ctx in sp["contexts"]:
            d = specmod.measure_context(S, prompts, ctx, ndt, False, sp["ctx_tokens"], sp["ctx_prompts"],
                                        L.cache.max_num_tokens)
            det["context"][f"{ctx}[{ndt}]"] = d
            metrics[f"spec_ctx_decode_tok_s@{ctx}[{ndt}]"] = _single(d["decode_tok_s"], "tok/s",
                                                                      spread = d["decode_tok_s_per_prompt"])
            metrics[f"spec_ctx_tau@{ctx}[{ndt}]"] = _single(d["tau"], "tok/round")
    slots = L.cache.num_slots
    for ndt in sp["ndt"]:
        hist = (acct["recurrent_history_bytes"][str(ndt)] - acct["recurrent_history_bytes"]["0"]) / slots
        b = acct["draft_weights"] + acct["draft_cache_bytes_per_token"] * PROD_CACHE_TOKENS + hist
        metrics[f"vram_draft_side_gib[{ndt}]"] = _single(b / 1024**3, "GiB", higher_is_better = False)
    details["spec"] = det
    return metrics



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

    L, acct = _load(S)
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
    if S["spec"]:
        metrics.update(section("spec", lambda: spec_section(L, acct, S["spec"], reps, details)))
    details["fwd_graph_keys"] = measure.graph_keys(L)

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
