"""Measurement primitives. Patterns follow upstream exllamav3/eval/perf.py (prefill / forward-level decode with
test recurrent states) and eval/spec_decode.py (end-to-end Generator with an MTP draft)."""
from __future__ import annotations

import hashlib
import os
import statistics
import time

import torch

from .model import CHUNK_SIZE, NUM_DRAFT_TOKENS, Loaded, load_prompts, prompt_ids, workload_ids

PAGE = 256


def _rup(n: int, m: int = PAGE) -> int:
    return -(-n // m) * m


def stat(values: list[float], unit: str, higher_is_better: bool = True) -> dict:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "reps": [round(v, 4) for v in values],
        "unit": unit,
        "higher_is_better": higher_is_better,
    }


def _sync():
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------------------------------------------
# Prefill

def prefill_group_size(L: Loaded) -> int:
    """Chunks per layer-major prefill group (EXL3_PREFILL_GROUP / model default; 1 = per-chunk prefill)"""
    f = getattr(L.model, "prefill_group_size", None)
    return f() if f is not None else 1


@torch.inference_mode()
def prefill_chunks(model, ids: torch.Tensor, make_params, start: int, end: int, chunk: int, group: int,
                   marks: list[int] = (), on_mark = None):
    """Chunked prefill of ids[:, start:end] in chunks of `chunk`, run layer-major in groups of `group` chunks
    (Model.prefill_group; bit-identical to per-chunk prefill). Groups never straddle a mark; on_mark(end) is called
    after the chunk ending at each mark. make_params(start) -> the chunk's params."""
    pos = start
    while pos < end:
        grp = []
        while pos < end and len(grp) < group:
            e = min(pos + chunk, end)
            grp.append((ids[:, pos:e], make_params(pos)))
            pos = e
            if e in marks:
                break
        if len(grp) == 1:
            model.prefill(*grp[0])
        else:
            model.prefill_group(grp)
        if pos in marks and on_mark is not None:
            on_mark(pos)


@torch.inference_mode()
def prefill_pass(L: Loaded, length: int, marks: list[int], ids_offset: int = 0, chunk: int = CHUNK_SIZE,
                 stop: int | None = None, group: int | None = None, span: int | None = None) -> dict:
    """One chunked prefill of `length` tokens from position 0 (cache + fresh recurrent state), timing the
    cumulative time at each mark. Since prefill is chunked, the first k chunks of a long pass are exactly the work
    of a shorter prefill, so one pass yields tok/s for every mark. With layer-major groups (group > 1) a group
    never straddles a mark, so marks inside a long pass see shorter groups than a separate prefill of that length
    would (measure_prefill(separate = True) measures each length on its own)."""
    model, cache = L.model, L.cache
    ids = workload_ids(L.tokenizer, ids_offset + length)[:, ids_offset: ids_offset + length]
    recurrent = model.caps.get("recurrent_states", False)
    state = [cache.get_test_state(0)] if recurrent else None
    group = group or prefill_group_size(L)
    out = {}

    def make_params(start):
        return {
            "attn_mode": "flash_attn",
            "cache": cache,
            "past_len": start,
            "batch_shape": (1, span or _rup(length)),
            "recurrent_states": state,
        }

    def on_mark(end):
        _sync()
        out[end] = end / (time.perf_counter() - t0)

    _sync()
    t0 = time.perf_counter()
    prefill_chunks(model, ids, make_params, 0, stop or length, chunk, group, marks, on_mark)
    if state:
        state[0].free()
    return out


def measure_prefill(L: Loaded, lengths: list[int], reps: int, warmup: bool = True, separate: bool = False) -> dict:
    length = max(lengths)
    group = prefill_group_size(L)
    if warmup:
        # Same batch_shape as the measured passes (first use of a shape has a ~1 s one-time cost)
        prefill_pass(L, length, [], stop = max(2, group) * CHUNK_SIZE)
    if separate:
        # Each length as its own prefill from position 0 (full layer-major groups at every length)
        res = {}
        for n in lengths:
            runs = [prefill_pass(L, n, [n], span = _rup(length))[n] for _ in range(reps)]
            res[f"prefill_tok_s@{n}"] = stat(runs, "tok/s")
        return res
    runs = [prefill_pass(L, length, lengths) for _ in range(reps)]
    return {f"prefill_tok_s@{n}": stat([r[n] for r in runs], "tok/s") for n in lengths}


# ---------------------------------------------------------------------------------------------------------------
# Forward-level decode (bs 1 or batched, S tokens per step)
#
# Default ("paged"): model.forward gets the parameters exactly as Generator.iterate_gen builds them (pinned block table
# padded to a multiple of 16 pages, pinned cache lengths, RoPE positions where the model uses position offsets,
# recurrent states with stable slots, pinned input ids, the MTP verifier's export request on verify steps). That is
# the production path, including the model-level forward graph (exllamav3/model/fwd_graph.py).
# EXL3OPT_DECODE_PATH=legacy restores the pre-2026-10-05 method (contiguous `batch_shape` paging as upstream
# eval/perf.py), which never takes the model-level graph; use it only to compare against older results.

DECODE_PATH = os.environ.get("EXL3OPT_DECODE_PATH", "paged")


def _pinned(shape, dtype):
    return torch.zeros(shape, dtype = dtype, pin_memory = True)


@torch.inference_mode()
def decode_pass(L: Loaded, depth: int, steps: int, seqlen: int = 1, bsz: int = 1, history: bool = False,
                ids_offset: int = 0, states: list | None = None, span_steps: int | None = None) -> float:
    """`steps` forward passes of `seqlen` tokens per sequence starting at context depth `depth` (KV positions
    < depth hold whatever an earlier prefill wrote; recurrent states are test states). Each step does argmax +
    host readback, i.e. one sync per step like a real sampling loop. Returns steps/s.
    `states`: recurrent test states to reuse (their slots are part of the forward-graph key, so the caller keeps
    them across warmup and reps); `span_steps`: steps the cache span is sized for (same block-table width for the
    warmup and the measured passes)."""
    model, cache = L.model, L.cache
    recurrent = model.caps.get("recurrent_states", False)
    own_states = states is None
    if own_states:
        states = [cache.get_test_state(depth) for _ in range(bsz)] if recurrent else None
    elif states:
        for s in states:
            s.position = depth
    span = _rup(depth + (span_steps or steps) * seqlen + 1)
    ids_all = workload_ids(L.tokenizer, ids_offset + depth + steps * seqlen + bsz)

    legacy = DECODE_PATH == "legacy"
    if not legacy:
        # Generator.iterate_gen layout: row b owns its own page range, width padded to 16 pages
        npages = span // PAGE
        width = -(-npages // 16) * 16
        block_table = _pinned((bsz, width), torch.int32)
        for b in range(bsz):
            block_table[b, :npages] = torch.arange(b * npages, (b + 1) * npages, dtype = torch.int32)
        assert bsz * npages * PAGE <= cache.max_num_tokens, "decode span does not fit the cache"
        cache_seqlens = _pinned((bsz,), torch.int32)
        positions = _pinned((bsz,), torch.int32) if "mrope" in model.caps else None
        ids_staging = _pinned((bsz, seqlen), torch.long)
        verifier = {}
        if history and L.draft_model is not None:
            verifier = dict(L.draft_model.draft_verifier_params)

    _sync()
    t0 = time.perf_counter()
    for i in range(steps):
        a = ids_offset + depth + i * seqlen
        ids = torch.cat([ids_all[:, a + b: a + b + seqlen] for b in range(bsz)], dim = 0)
        if legacy:
            params = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "past_len": depth + i * seqlen,
                "batch_shape": (bsz, span),
                "recurrent_states": states,
            }
            if history:
                params["recurrent_history"] = True
        else:
            ids = ids_staging.copy_(ids)
            cache_seqlens.fill_(depth + i * seqlen)
            if positions is not None:
                positions.fill_(depth + i * seqlen)
            params = {
                "attn_mode": "flash_attn",
                "block_table": block_table,
                "cache": cache,
                "cache_seqlens": cache_seqlens,
                "recurrent_states": states,
                "indexed_embeddings": [],
                "positions": positions,
                "recurrent_history": history,
                "pinned_staging": True,
                **verifier,
            }
        logits = model.forward(ids, params)
        if history and states:
            for s in states:
                s.rewind(0)  # what the generator does after a fully accepted verify window
        sample = torch.argmax(logits, dim = -1).cpu()  # host readback = sync, as in a sampling loop
        del logits, sample, params
    dt = time.perf_counter() - t0
    if own_states and states:
        for s in states:
            s.free()
    return steps / dt


def graph_keys(L: Loaded) -> list:
    """(bsz, seqlen) of the model-level forward graphs currently captured (empty: the per-layer path ran)"""
    fg = L.model.__dict__.get("fwd_graphs")
    return sorted({(k[0], k[1]) for k in fg.graphs}) if fg is not None else []


@torch.inference_mode()
def measure_decode(L: Loaded, depths: list[int], steps: int, reps: int, seqlen: int = 1, bsz: int = 1,
                   history: bool = False, name: str | None = None, unit: str = "tok/s") -> dict:
    res = {}
    recurrent = L.model.caps.get("recurrent_states", False)
    for depth in depths:
        states = [L.cache.get_test_state(depth) for _ in range(bsz)] if recurrent else None
        try:
            kw = {"states": states, "span_steps": steps}
            decode_pass(L, depth, max(4, steps // 4), seqlen, bsz, history, **kw)  # warmup (incl. graph capture)
            rates = [decode_pass(L, depth, steps, seqlen, bsz, history, **kw) for _ in range(reps)]
        finally:
            for s in states or []:
                s.free()
        if unit == "tok/s":
            rates = [r * bsz * seqlen for r in rates]
        res[f"{name}@{depth}"] = stat(rates, unit)
    return res


# ---------------------------------------------------------------------------------------------------------------
# End-to-end generator (greedy, MTP draft)

def token_hash(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


@torch.inference_mode()
def generate_once(L: Loaded, input_ids: torch.Tensor, max_new_tokens: int, mtp: bool = True) -> dict:
    """One greedy generation through a fresh Generator (fresh page table = no prompt-cache reuse between reps).
    No stop conditions, so exactly max_new_tokens are produced."""
    from exllamav3 import Generator, Job, GreedySampler

    kw = {}
    if mtp and L.draft_model is not None:
        kw = {"draft_model": L.draft_model, "draft_cache": L.draft_cache, "num_draft_tokens": NUM_DRAFT_TOKENS}
    gen = Generator(model = L.model, cache = L.cache, tokenizer = L.tokenizer, max_chunk_size = CHUNK_SIZE, **kw)
    job = Job(input_ids = input_ids, max_new_tokens = max_new_tokens, sampler = GreedySampler())
    _sync()
    t0 = time.perf_counter()
    gen.enqueue(job)
    tokens = []
    final = None
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if "token_ids" in r:
                tokens += r["token_ids"].view(-1).tolist()
            if r.get("eos"):
                final = r
                if "held" in r and "token_ids" in r["held"]:
                    tokens += r["held"]["token_ids"].view(-1).tolist()
    wall = time.perf_counter() - t0
    new = final["new_tokens"]
    out = {
        "new_tokens": new,
        "prompt_tokens": final["prompt_tokens"],
        "ttft_s": final["time_enqueued"] + final["time_prefill"],
        "decode_tok_s": new / final["time_generate"] if final["time_generate"] else None,
        "e2e_tok_s": new / wall,
        "wall_s": wall,
        "tokens": tokens,
    }
    if "accepted_draft_tokens" in final:
        acc, rej = final["accepted_draft_tokens"], final["rejected_draft_tokens"]
        out["accepted"] = acc
        out["rejected"] = rej
        out["acceptance_rate"] = acc / (acc + rej) if acc + rej else None
        out["accepted_per_round"] = acc / (new - acc) if new > acc else None
    del gen
    return out


def measure_generate(L: Loaded, reps: int, max_new_tokens: int = 256, mtp: bool = True,
                     prompt_names: list[str] | None = None, prefix: str = "mtp") -> tuple[dict, dict]:
    metrics, details = {}, {}
    prompts = [p for p in load_prompts() if prompt_names is None or p["name"] in prompt_names]
    # Warmup: one full-length generation (graphs / draft path / sampler; a short one is not enough)
    generate_once(L, prompt_ids(L.tokenizer, prompts[0]), max_new_tokens, mtp)
    all_dec, all_acc_n, all_acc_d = [], 0, 0
    per_rep_total = [0.0] * reps
    for p in prompts:
        ids = prompt_ids(L.tokenizer, p)
        runs = [generate_once(L, ids, max_new_tokens, mtp) for _ in range(reps)]
        hashes = sorted({token_hash(r["tokens"]) for r in runs})
        n = p["name"]
        metrics[f"{prefix}_decode_tok_s[{n}]"] = stat([r["decode_tok_s"] for r in runs], "tok/s")
        metrics[f"{prefix}_ttft_ms[{n}]"] = stat([r["ttft_s"] * 1000 for r in runs], "ms", higher_is_better = False)
        if runs[0].get("acceptance_rate") is not None:
            metrics[f"{prefix}_acceptance[{n}]"] = stat([r["acceptance_rate"] for r in runs], "frac")
            all_acc_n += sum(r["accepted"] for r in runs)
            all_acc_d += sum(r["accepted"] + r["rejected"] for r in runs)
        for i, r in enumerate(runs):
            per_rep_total[i] += r["wall_s"]
        details[n] = {
            "prompt_tokens": runs[0]["prompt_tokens"],
            "new_tokens": runs[0]["new_tokens"],
            "token_hash": hashes[0] if len(hashes) == 1 else hashes,
            "reproducible_across_reps": len(hashes) == 1,
            "accepted_per_round": runs[0].get("accepted_per_round"),
            "first_tokens": runs[0]["tokens"][:16],
        }
    total_new = max_new_tokens * len(prompts)
    metrics[f"{prefix}_e2e_tok_s[all]"] = stat([total_new / t for t in per_rep_total], "tok/s")
    if all_acc_d:
        details["acceptance_rate_all"] = all_acc_n / all_acc_d
    return metrics, details
