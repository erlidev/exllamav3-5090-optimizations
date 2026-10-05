"""Layer-major prefill through the Generator (17): greedy MTP generations after long prompts (output token hashes,
TTFT) and the decode latency of a running job while another job's long prompt prefills.
Run once per setting and compare the printed hashes, e.g.
`EXL3_PREFILL_GROUP=1 python -m bench.prefill_gen --tag g1` vs `EXL3_PREFILL_GROUP=4 python -m bench.prefill_gen --tag g4`
-> one `PREFILLGEN {json}` line on stdout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time


def _hash(tokens: list[int]) -> str:
    return hashlib.sha1(json.dumps(tokens).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default = "5000,16500,40000", help = "workload excerpt lengths (prompt tokens)")
    ap.add_argument("--new", type = int, default = 96)
    ap.add_argument("--interleave", type = int, default = 32768, help = "prompt length of the job prefilled while "
                    "another decodes (0 = skip)")
    ap.add_argument("--no-gen", action = "store_true")
    ap.add_argument("--tag", default = "")
    ap.add_argument("--cache", type = int, default = 73728)
    args = ap.parse_args()

    import torch
    from exllamav3 import Generator, Job, GreedySampler
    from .model import load, CHUNK_SIZE, NUM_DRAFT_TOKENS, workload_ids, load_prompts, prompt_ids
    from .spec import context_prompt
    L = load(cache_size = args.cache, mtp = True, max_batch_size = 2)
    prompts = load_prompts()
    out = {"tag": args.tag, "env": {k: v for k, v in os.environ.items() if k.startswith("EXL3")},
           "group": L.model.prefill_group_size(), "group_busy": L.model.prefill_group_size(True), "gen": {}}

    def new_gen():
        return Generator(model = L.model, cache = L.cache, tokenizer = L.tokenizer, max_chunk_size = CHUNK_SIZE,
                         draft_model = L.draft_model, draft_cache = L.draft_cache, num_draft_tokens = NUM_DRAFT_TOKENS)

    def run_job(gen, ids, new):
        job = Job(input_ids = ids, max_new_tokens = new, sampler = GreedySampler())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen.enqueue(job)
        tokens, final, steps = [], None, 0
        while gen.num_remaining_jobs():
            steps += 1
            for r in gen.iterate():
                if "token_ids" in r:
                    tokens += r["token_ids"].view(-1).tolist()
                if r.get("eos"):
                    final = r
        return {"prompt_tokens": final["prompt_tokens"], "ttft_s": round(final["time_enqueued"] + final["time_prefill"], 4),
                "wall_s": round(time.perf_counter() - t0, 3), "steps": steps, "hash": _hash(tokens), "tokens": tokens}

    with torch.inference_mode():
        if not args.no_gen:
            run_job(new_gen(), prompt_ids(L.tokenizer, prompts[0]), 16)  # warmup
            for ctx in [int(c) for c in args.contexts.split(",") if c]:
                ids = context_prompt(L.tokenizer, ctx, prompts, 0)
                gen = new_gen()
                torch.cuda.reset_peak_memory_stats()
                r = run_job(gen, ids, args.new)
                r["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
                # Prompt-cache reuse: the same prompt + a suffix on the same generator (cached prefix pages skipped)
                ids2 = torch.cat([ids, workload_ids(L.tokenizer, 3000)[:, 1000:3000]], dim = -1)
                r2 = run_job(gen, ids2, args.new)
                del gen
                r.pop("tokens"); r2.pop("tokens")
                out["gen"][str(ctx)] = {"fresh": r, "reuse": r2}
                print(f" -- ctx {ctx}: {r} / reuse {r2}", flush = True)

        if args.interleave:
            # Job A decodes; after 24 of its steps job B (a long prompt) arrives. A's step-to-step gaps while B
            # prefills show what a prefill step costs the running sequence
            gen = new_gen()
            a = Job(input_ids = prompt_ids(L.tokenizer, prompts[1]), max_new_tokens = 4000, sampler = GreedySampler(),
                    stop_conditions = [])
            b = Job(input_ids = context_prompt(L.tokenizer, args.interleave, prompts, 1), max_new_tokens = 32,
                    sampler = GreedySampler())
            gen.enqueue(a)
            t_last, gaps_before, gaps_during, a_tokens_during, b_first = None, [], [], 0, None
            step = 0
            t_b = None
            while True:
                res = gen.iterate()
                torch.cuda.synchronize()
                t = time.perf_counter()
                step += 1
                got_a = any(r.get("job") is a and "token_ids" in r for r in res)
                got_b = any(r.get("job") is b and "token_ids" in r for r in res)
                if got_a:
                    if t_last is not None:
                        (gaps_during if t_b is not None and b_first is None else gaps_before).append(t - t_last)
                        if t_b is not None and b_first is None:
                            a_tokens_during += sum(r["token_ids"].numel() for r in res if r.get("job") is a and "token_ids" in r)
                    t_last = t
                if step == 24:
                    gen.enqueue(b)
                    t_b = time.perf_counter()
                if got_b and b_first is None:
                    b_first = t - t_b
                if b_first is not None and step > 24 + 4:
                    break
            gen.cancel(a)
            gen.cancel(b)
            del gen
            ms = lambda v: round(v * 1000, 1)
            out["interleave"] = {
                "prompt_tokens_b": int(b.sequences[0].sequence_ids.torch().shape[-1]),
                "a_gap_ms_before_median": ms(statistics.median(gaps_before[4:])),
                "a_gap_ms_during_median": ms(statistics.median(gaps_during)) if gaps_during else None,
                "a_gap_ms_during_max": ms(max(gaps_during)) if gaps_during else None,
                "a_steps_during": len(gaps_during),
                "a_tokens_during": a_tokens_during,
                "b_ttft_s": round(b_first, 3),
            }
            print(f" -- interleave: {out['interleave']}", flush = True)
    print("PREFILLGEN " + json.dumps(out))


if __name__ == "__main__":
    main()
