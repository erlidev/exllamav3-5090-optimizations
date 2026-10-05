"""Speculative decoding end to end: MTP vs DFlash2 drafts (or none), draft-length sweep, VRAM accounting, and a
losslessness check against non-speculative greedy output. See docs/BENCHMARK.md ("Speculative decoding: bench spec").

  python -m bench spec --draft none [--tag plain]                      # target only: reference tokens + VRAM baseline
  python -m bench spec --draft mtp --ndt 3,4,5,6 --ref results/spec/<plain>.json
  python -m bench spec --draft /drafts/Qwen3.8-27B-DFlash2-exl3-5.0bpw --ndt 4,5,7,dyn7 --ref ...
  python -m bench spec-table results/spec/*.json                       # summary tables (runs locally, no torch)

One process = one draft (target + draft loaded once through exllamav3.model_init, production cache: 8-bit K/V,
chunk 2048, 153,600 tokens by default, 1 recurrent slot). Every draft length runs through a fresh Generator per
generation (no prompt-cache reuse), GreedySampler, no stop conditions (exactly --tokens new tokens per prompt).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent / "data" / "spec_prompts.json"
GiB = 1024**3


# ---------------------------------------------------------------------------------------------------------------
# Loading with VRAM accounting

def _mem() -> dict:
    import torch
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "device_used": total - free,
    }


def _gb(b) -> float | None:
    return None if b is None else round(b / GiB, 3)


def load_spec(draft: str, cache_size: int, max_history: int, max_batch_size: int = 1):
    """Target + draft through model_init (same path as bench.model.load / TabbyAPI), recording the allocation of
    each Model.load (draft first, as model_init does). Returns (objects, accounting)."""
    import torch
    from exllamav3 import model_init
    from exllamav3.model.model import Model
    from .model import CACHE_QUANT, CHUNK_SIZE, DEFAULT_MODEL

    parser = argparse.ArgumentParser()
    model_init.add_args(parser, add_draft_model_args = True, default_chunk_size = CHUNK_SIZE)
    argv = ["-m", DEFAULT_MODEL, "-cs", str(cache_size), "-cq", CACHE_QUANT, "-chunk_size", str(CHUNK_SIZE),
            "-ambs", str(max_batch_size), "-nw"]
    if draft == "mtp":
        argv += ["--mtp"]
    elif draft != "none":
        argv += ["-dm", draft]
    if draft != "none" and max_history:
        argv += ["-ndt", str(max_history)]  # model_init sizes the recurrent history as max(default, ndt)
    args = parser.parse_args(argv)

    loads = []
    orig = Model.load

    def recording_load(self, *a, **k):
        before = _mem()
        orig(self, *a, **k)
        loads.append((self, before, _mem()))

    m0 = _mem()
    Model.load = recording_load
    try:
        t0 = time.perf_counter()
        model, config, cache, tokenizer, draft_model, draft_config, draft_cache = model_init.init(
            args, quiet = True, progress = False)
    finally:
        Model.load = orig
    t1 = time.perf_counter()
    m_loaded = _mem()
    model.warmup(cache = cache, max_chunk_size = CHUNK_SIZE)
    t2 = time.perf_counter()
    m_warm = _mem()

    def delta(m):
        for obj, b, a in loads:
            if obj is m:
                return a["allocated"] - b["allocated"]
        return None

    def tensors_bytes(c):
        return sum(t.numel() * t.element_size() for t in c.get_all_tensors() if t is not None) if c else 0

    rec_layers = list(cache.recurrent_layers.values()) if cache is not None else []

    def recurrent_bytes(h: int) -> int:
        """Bytes of the target's recurrent-state slots (GDN conv + recurrent state) for history depth h. Speculative
        decoding on a recurrent target needs h >= draft length: one state per verified position, or with
        recurrent-state replay (15) one state plus h + 1 rows of recorded update inputs."""
        n = 0
        for s in rec_layers:
            cs, rs = s.conv_state.shape, s.recurrent_state.shape  # (b, fdim, ks + H), (b, H + 1 | 1, nv, dk, dv)
            ks = cs[2] - s.max_history
            n += cs[0] * cs[1] * (ks + h) * s.conv_state.element_size()
            rb = getattr(s, "replay_buf", None)
            if getattr(s, "replay", False) and rb is not None:
                n += rs[0] * rs[2] * rs[3] * rs[4] * s.recurrent_state.element_size()
                n += rb.shape[0] * (h + 1) * rb.shape[2] if h else 0
            else:
                n += rs[0] * (h + 1) * rs[2] * rs[3] * rs[4] * s.recurrent_state.element_size()
        return n

    target_cache_b = tensors_bytes(cache)
    target_rec_b = sum(s.storage_size() for s in rec_layers)
    draft_cache_b = tensors_bytes(draft_cache)
    d_target = delta(model)
    d_draft = delta(draft_model) if draft_model is not None else 0
    acct = {
        "draft": draft,
        "cache_size": cache_size,
        "max_history": cache.max_history if cache is not None else None,
        "recurrent_replay": bool(getattr(cache, "recurrent_replay", False)) if cache is not None else None,
        "recurrent_history_bytes": {str(h): recurrent_bytes(h) for h in range(0, 9)},
        "load_delta_target": d_target,
        "load_delta_draft": d_draft,
        "target_cache_kv": target_cache_b,
        "target_recurrent_states": target_rec_b,
        "target_weights": d_target - target_cache_b - target_rec_b if d_target is not None else None,
        "draft_cache_kv": draft_cache_b,
        "draft_cache_bytes_per_token": draft_cache_b / cache_size if draft_cache_b else 0,
        "draft_weights": d_draft - draft_cache_b if draft_model is not None else 0,
        "mem_start": m0,
        "mem_loaded": m_loaded,
        "mem_after_warmup": m_warm,
        "load_time_s": round(t1 - t0, 2),
        "warmup_time_s": round(t2 - t1, 2),
    }
    if draft_model is not None:
        bpw_layer, bpw_head, vram_bits = draft_model.get_storage_info()
        acct["draft_bpw_layer"] = round(bpw_layer, 3)
    objs = argparse.Namespace(model = model, cache = cache, tokenizer = tokenizer, draft_model = draft_model,
                              draft_cache = draft_cache, recurrent_bytes = recurrent_bytes)
    return objs, acct


# ---------------------------------------------------------------------------------------------------------------
# Generation

def _ndt_spec(s: str) -> tuple[int, bool]:
    """'4' -> (4, False), 'dyn7' -> (7, True)"""
    return (int(s[3:]), True) if s.startswith("dyn") else (int(s), False)


_calibrators = {}


def generate(S, input_ids, max_new: int, ndt: int = 0, dynamic: bool = False, top2: bool = False,
             track_peak: bool = False) -> dict:
    import torch
    from exllamav3 import Generator, Job, GreedySampler
    from .model import CHUNK_SIZE

    kw = {}
    if S.draft_model is not None and ndt:
        kw = {"draft_model": S.draft_model, "draft_cache": S.draft_cache, "num_draft_tokens": ndt,
              "dynamic_draft_tokens": dynamic, "record_draft_stats": True}
    with torch.inference_mode():
        gen = Generator(model = S.model, cache = S.cache, tokenizer = S.tokenizer, max_chunk_size = CHUNK_SIZE, **kw)
        if getattr(gen, "draft_calibrator", None) is not None:
            # Dynamic draft: the confidence calibrator is per Generator (burn-in 64 labels). A server keeps one
            # Generator alive, so carry the calibrator across our fresh-per-generation Generators (per draft length)
            gen.draft_calibrator = _calibrators.setdefault(ndt, gen.draft_calibrator)
        job = Job(input_ids = input_ids, max_new_tokens = max_new, sampler = GreedySampler(),
                  return_top_tokens = 2 if top2 else 0)
        if track_peak:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen.enqueue(job)
        tokens, topk_t, topk_p, final = [], [], [], None
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                if "token_ids" in r:
                    tokens += r["token_ids"].view(-1).tolist()
                if "top_k_tokens" in r:
                    topk_t += r["top_k_tokens"].view(-1, 2).tolist()
                    topk_p += r["top_k_probs"].view(-1, 2).tolist()
                if r.get("eos"):
                    final = r
                    held = r.get("held", {})
                    if "token_ids" in held:
                        tokens += held["token_ids"].view(-1).tolist()
                    if "top_k_tokens" in held:
                        topk_t += held["top_k_tokens"].view(-1, 2).tolist()
                        topk_p += held["top_k_probs"].view(-1, 2).tolist()
        wall = time.perf_counter() - t0
        out = {
            "new_tokens": final["new_tokens"],
            "prompt_tokens": final["prompt_tokens"],
            "ttft_s": final["time_enqueued"] + final["time_prefill"],
            "decode_tok_s": final["new_tokens"] / final["time_generate"] if final["time_generate"] else None,
            "wall_s": wall,
            "tokens": tokens,
        }
        if track_peak:
            out["peak_allocated"] = torch.cuda.max_memory_allocated()
            out["peak_reserved"] = torch.cuda.max_memory_reserved()
            out["mem_after"] = _mem()
        if top2:
            out["top2_tokens"], out["top2_probs"] = topk_t, topk_p
        if kw:
            out["accepted"], out["rejected"] = final["accepted_draft_tokens"], final["rejected_draft_tokens"]
            out["rounds"] = [(w, a) for _, w, a in job.draft_stats]  # (window, accepted) per verify round
        del gen, job
    return out


def accept_stats(rounds: list, ndt: int) -> dict:
    """tau = mean tokens per verify round (accepted + 1), acceptance = accepted / drafted, P(accepted >= k)."""
    if not rounds:
        return {}
    n = len(rounds)
    drafted = sum(w for w, _ in rounds)
    acc = sum(a for _, a in rounds)
    return {
        "rounds": n,
        "tau": (acc + n) / n,
        "acceptance": acc / drafted if drafted else None,
        "mean_window": drafted / n,
        "p_accept_ge": [sum(1 for _, a in rounds if a >= k) / n for k in range(1, ndt + 1)],
    }


def _stat(values: list[float], unit: str, higher_is_better: bool = True) -> dict:
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "reps": [round(v, 4) for v in values], "unit": unit, "higher_is_better": higher_is_better}


def _first_div(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def compare_to_plain(tokens: list[int], ref: dict) -> dict:
    """Spec greedy tokens vs the non-speculative greedy reference. At the first divergence report the plain run's
    top-2 probabilities there: a lossless speculative decoder only diverges where the target's top-2 are (near-)tied
    and batch-shape numerics (verify forward of k+1 rows vs 1-row decode) flip the argmax."""
    ref_tokens = ref["tokens"]
    i = _first_div(tokens, ref_tokens)
    out = {"identical": tokens == ref_tokens, "first_divergence": i, "n": len(ref_tokens)}
    if i < min(len(tokens), len(ref_tokens)):
        t2, p2 = ref["top2_tokens"][i], ref["top2_probs"][i]
        out.update({
            "plain_top2": t2, "plain_top2_probs": [round(p, 5) for p in p2],
            "spec_token": tokens[i], "spec_took_plain_2nd": tokens[i] == t2[1],
            "top2_gap": round(p2[0] - p2[1], 5),
        })
    return out


# ---------------------------------------------------------------------------------------------------------------
# Context sweep prompt: workload excerpt of ~ctx tokens + instruction (chat formatted)

CTX_INSTR = [
    "Summarize the passage above in a few paragraphs.",
    "List the characters who appear in the passage above and describe each in one sentence.",
    "Quote the three most memorable sentences of the passage above verbatim and explain why each matters.",
    "Write a short continuation of the passage above in the same style.",
]


def context_prompt(tokenizer, ctx: int, prompts: list[dict], i: int = 0):
    """ctx 0: the i-th prompt of the set; else a workload excerpt of ctx tokens + the i-th long-context instruction"""
    from .model import prompt_ids, workload_ids
    if ctx <= 0:
        return prompt_ids(tokenizer, prompts[i % len(prompts)])
    text = tokenizer.decode(workload_ids(tokenizer, ctx)[0, :ctx])
    return tokenizer.hf_chat_template(
        messages = [{"role": "user", "content": text + "\n\n" + CTX_INSTR[i % len(CTX_INSTR)]}],
        add_generation_prompt = True, enable_thinking = False)


# ---------------------------------------------------------------------------------------------------------------

def measure_e2e(S, prompts: list[dict], ids: dict, ndt: int, dyn: bool, tokens: int, reps: int, ref: dict | None = None):
    """End-to-end greedy generations of every prompt (`tokens` new tokens each, `reps` reps) at draft length ndt
    (0 = plain). Returns (metrics, details {summary, prompts}, summary line)."""
    metrics = {}
    cname = "plain" if not ndt else f"{'dyn' if dyn else ''}{ndt}"
    t_cfg = time.perf_counter()
    generate(S, ids[prompts[0]["name"]], tokens, ndt, dyn)  # warmup (graphs, draft path, sampler)
    per_rep_wall = [0.0] * reps
    rounds_all, cfg_det = [], {}
    tau_per_prompt = []
    for p in prompts:
        n = p["name"]
        runs = [generate(S, ids[n], tokens, ndt, dyn, top2 = (ndt == 0 and i == 0))
                for i in range(reps)]
        for i, r in enumerate(runs):
            per_rep_wall[i] += r["wall_s"]
        hashes = sorted({tuple(r["tokens"]) for r in runs}, key = lambda t: t[:4])
        d = {"prompt_tokens": runs[0]["prompt_tokens"], "reproducible_across_reps": len(hashes) == 1,
             "decode_tok_s": [round(r["decode_tok_s"], 2) for r in runs],
             "tokens": runs[0]["tokens"]}
        if ndt == 0:
            d["top2_tokens"], d["top2_probs"] = runs[0]["top2_tokens"], [[round(x, 5) for x in pp] for pp in runs[0]["top2_probs"]]
        else:
            st = accept_stats(runs[0]["rounds"], ndt)
            d.update(st)
            rounds_all += runs[0]["rounds"]
            tau_per_prompt.append(st["tau"])
            if ref is not None and n in ref:
                d["vs_plain"] = compare_to_plain(runs[0]["tokens"], ref[n])
        cfg_det[n] = d
    total_new = tokens * len(prompts)
    metrics[f"spec_e2e_tok_s[{cname}]"] = _stat([total_new / t for t in per_rep_wall], "tok/s")
    summ = {"e2e_tok_s_reps": [round(total_new / t, 2) for t in per_rep_wall]}
    if ndt:
        summ.update(accept_stats(rounds_all, ndt))
        summ["tau_per_prompt"] = [round(t, 3) for t in tau_per_prompt]
        sd = statistics.stdev(tau_per_prompt) if len(tau_per_prompt) > 1 else 0.0
        summ["tau_prompt_mean"] = statistics.mean(tau_per_prompt)
        summ["tau_prompt_sem"] = sd / len(tau_per_prompt) ** 0.5
        metrics[f"spec_tau[{cname}]"] = _stat([summ["tau"]], "tok/round")
        metrics[f"spec_acceptance[{cname}]"] = _stat([summ["acceptance"]], "frac")
        if ref is not None:
            vs = [cfg_det[n]["vs_plain"] for n in cfg_det if "vs_plain" in cfg_det[n]]
            summ["lossless"] = {
                "identical": sum(v["identical"] for v in vs), "compared": len(vs),
                "divergences": [{"prompt": n, **{k: cfg_det[n]["vs_plain"][k] for k in
                                 ("first_divergence", "top2_gap", "spec_took_plain_2nd", "plain_top2_probs")}}
                                for n in cfg_det if "vs_plain" in cfg_det[n] and not cfg_det[n]["vs_plain"]["identical"]],
            }
    summ["reproducible_across_reps"] = all(d["reproducible_across_reps"] for d in cfg_det.values())
    line = f" -- {cname:6s} e2e {metrics[f'spec_e2e_tok_s[{cname}]']['median']:.1f} tok/s"
    if ndt:
        line += (f", tau {summ['tau']:.3f} (prompt mean {summ['tau_prompt_mean']:.3f} ± {summ['tau_prompt_sem']:.3f}"
                 f" sem), acceptance {summ['acceptance']:.3f}")
        if "lossless" in summ:
            line += f", identical to plain {summ['lossless']['identical']}/{summ['lossless']['compared']}"
    return metrics, {"summary": summ, "prompts": cfg_det}, line + f"  [{time.perf_counter() - t_cfg:.0f} s]"


def measure_context(S, prompts: list[dict], ctx: int, ndt: int, dyn: bool, ctx_tokens: int, ctx_prompts: int,
                    cache_size: int) -> dict:
    """Generations of `ctx_tokens` after a workload excerpt of `ctx` tokens + one of the context instructions
    (`ctx_prompts` of them, halved at >= 100k): pooled decode tok/s, tau, peak memory."""
    assert ctx + ctx_tokens + 512 <= cache_size, f"context {ctx} does not fit the cache"
    n_inst = ctx_prompts if ctx < 100000 else max(1, ctx_prompts // 2)
    runs = [generate(S, context_prompt(S.tokenizer, ctx, prompts, i), ctx_tokens, ndt, dyn,
                     track_peak = True) for i in range(n_inst)]
    gen_time = sum(r["new_tokens"] / r["decode_tok_s"] for r in runs)
    d = {"prompt_tokens": runs[0]["prompt_tokens"], "n_prompts": n_inst,
         "ttft_s": round(statistics.median(r["ttft_s"] for r in runs), 3),
         "decode_tok_s": round(sum(r["new_tokens"] for r in runs) / gen_time, 2),
         "decode_tok_s_per_prompt": [round(r["decode_tok_s"], 2) for r in runs],
         "peak_allocated": max(r["peak_allocated"] for r in runs),
         "peak_reserved": max(r["peak_reserved"] for r in runs),
         "mem_after": runs[-1]["mem_after"]}
    if ndt:
        d.update(accept_stats(sum((r["rounds"] for r in runs), []), ndt))
        d["tau_per_prompt"] = [round(accept_stats(r["rounds"], ndt)["tau"], 3) for r in runs]
    print(f" -- ctx {ctx:6d} ({d['prompt_tokens']} tok, {n_inst} prompts): decode {d['decode_tok_s']:.1f} tok/s"
          + (f", tau {d['tau']:.3f}" if ndt else "")
          + f", peak alloc {_gb(d['peak_allocated'])} GiB, peak reserved {_gb(d['peak_reserved'])} GiB, "
            f"device used after {_gb(d['mem_after']['device_used'])} GiB", flush = True)
    return d


def draft_side_bytes(acct: dict, ndt: int) -> int:
    """Draft-side VRAM of draft length ndt: draft weights + draft KV cache + the target's extra recurrent-state
    history for ndt (vs history 0), as in 11 / 15"""
    hist = acct["recurrent_history_bytes"][str(ndt)] - acct["recurrent_history_bytes"]["0"]
    return acct["draft_weights"] + acct["draft_cache_kv"] + hist


def main(args) -> int:
    import torch
    from . import env, report
    from .model import prompt_ids

    ndts = [] if args.draft == "none" else [_ndt_spec(s) for s in args.ndt.split(",")]
    max_hist = max([n for n, _ in ndts], default = 0)
    contexts = [int(c) for c in args.contexts.split(",")] if args.contexts else []
    prompts = json.loads(PROMPTS.read_text())["prompts"]
    if args.prompts:
        prompts = [p for p in prompts if p["name"] in args.prompts.split(",")]
    ref = None
    if args.ref:
        ref = report.load_result(args.ref)["details"]["generate"]

    res = {"schema": 1, "kind": "spec", "tag": args.tag, "timestamp": report.timestamp(), "argv": sys.argv[1:],
           "env": env.snapshot(), "gpu_before": env.gpu_state()}
    if res["gpu_before"].get("compute_apps"):
        print(f" !! other GPU processes present: {res['gpu_before']['compute_apps']}")
    S, acct = load_spec(args.draft, args.cache_size, max_hist)
    res["vram"] = acct
    print(f" -- loaded {args.draft} in {acct['load_time_s']} s: draft weights {_gb(acct['draft_weights'])} GiB, "
          f"draft KV {_gb(acct['draft_cache_kv'])} GiB, target weights {_gb(acct['target_weights'])} GiB, "
          f"target KV {_gb(acct['target_cache_kv'])} GiB, recurrent {_gb(acct['target_recurrent_states'])} GiB "
          f"(history {acct['max_history']}), allocated {_gb(acct['mem_after_warmup']['allocated'])} GiB")

    configs = [(0, False)] if args.draft == "none" else ndts
    metrics, details = {}, {"generate": {}, "context": {}}
    ids = {p["name"]: prompt_ids(S.tokenizer, p) for p in prompts}

    for ndt, dyn in (configs if not args.no_e2e else []):
        m, det, line = measure_e2e(S, prompts, ids, ndt, dyn, args.tokens, args.reps, ref)
        metrics.update(m)
        cname = "plain" if not ndt else f"{'dyn' if dyn else ''}{ndt}"
        details["generate"][cname] = det
        if ndt == 0:
            details["generate"].update(det["prompts"])  # flat per-prompt layout, used as --ref by later runs
        print(line, flush = True)

    res["vram"]["mem_after_sweep"] = _mem()

    # Context sweep: VRAM peaks and acceptance at depth (one draft length)
    if contexts:
        ndt, dyn = (_ndt_spec(args.ctx_ndt) if args.ctx_ndt else ndts[0]) if ndts else (0, False)
        res["context_ndt"] = ("dyn" if dyn else "") + str(ndt) if ndt else "plain"
        for ctx in contexts:
            d = measure_context(S, prompts, ctx, ndt, dyn, args.ctx_tokens, args.ctx_prompts, args.cache_size)
            details["context"][str(ctx)] = d

    res["metrics"] = metrics
    res["details"] = details
    res["gpu_after"] = env.gpu_state()
    path = report.write_result(res, subdir = "spec", tag = args.tag or Path(args.draft).name)
    print(f"wrote {path.relative_to(report.ROOT)}")
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Summary tables (local, stdlib + tabulate)

def table(files: list[str]) -> str:
    from .report import _tab, load_result
    rows, crows = [], []
    for f in files:
        r = load_result(f)
        if r.get("kind") != "spec":
            continue
        v = r["vram"]
        name = r.get("tag") or Path(v["draft"]).name
        for cname, g in r["details"]["generate"].items():
            if not isinstance(g, dict) or "summary" not in g:
                continue
            s = g["summary"]
            m = r["metrics"][f"spec_e2e_tok_s[{cname}]"]
            ndt = int(cname[3:]) if cname.startswith("dyn") else (int(cname) if cname != "plain" else 0)
            hist = v["recurrent_history_bytes"].get(str(ndt), 0) - v["recurrent_history_bytes"]["0"] if ndt else 0
            ll = s.get("lossless")
            rows.append([name, cname, f"{m['median']:.1f}", f"{m['min']:.1f}-{m['max']:.1f}",
                         f"{s['tau']:.3f}" if "tau" in s else "-",
                         f"±{s['tau_prompt_sem']:.3f}" if "tau_prompt_sem" in s else "-",
                         f"{min(s['tau_per_prompt']):.2f}-{max(s['tau_per_prompt']):.2f}" if s.get("tau_per_prompt") else "-",
                         f"{s['acceptance']:.3f}" if s.get("acceptance") is not None else "-",
                         f"{v['draft_weights'] / GiB:.3f}", f"{v['draft_cache_kv'] / GiB:.3f}", f"{hist / GiB:.3f}",
                         f"{v['mem_after_warmup']['allocated'] / GiB:.2f}",
                         f"{ll['identical']}/{ll['compared']}" if ll else "-"])
        for ctx, d in r["details"].get("context", {}).items():
            crows.append([name, r.get("context_ndt"), ctx, d["prompt_tokens"], f"{d['decode_tok_s']:.1f}",
                          f"{d['tau']:.2f}" if "tau" in d else "-",
                          f"{d['peak_allocated'] / GiB:.2f}", f"{d['peak_reserved'] / GiB:.2f}",
                          f"{d['mem_after']['allocated'] / GiB:.2f}", f"{d['mem_after']['device_used'] / GiB:.2f}"])
    out = _tab(rows, ["run", "ndt", "e2e tok/s", "min-max", "tau", "sem", "prompt range", "accept",
                      "draft W GiB", "draft KV GiB", "rec hist GiB", "alloc rest GiB", "==plain"])
    if crows:
        out += "\n\n" + _tab(crows, ["run", "ndt", "ctx", "prompt tok", "decode tok/s", "tau", "peak alloc",
                                    "peak resv", "alloc after", "device used"])
    return out


def add_args(sub):
    s = sub.add_parser("spec", help = "speculative decoding e2e: MTP / DFlash2 / none, VRAM accounting, losslessness")
    s.add_argument("--draft", required = True, help = "'none', 'mtp', or a draft model directory (DFlash2)")
    s.add_argument("--ndt", default = "4", help = "comma-separated draft lengths; 'dynN' = dynamic draft, ceiling N")
    s.add_argument("--cache-size", type = int, default = 153600, help = "tokens (production: 153600)")
    s.add_argument("--tokens", type = int, default = 256, help = "new tokens per prompt")
    s.add_argument("--reps", type = int, default = 2, help = "timing repetitions per prompt")
    s.add_argument("--prompts", default = None, help = "comma-separated prompt names (default: all in spec_prompts.json)")
    s.add_argument("--ref", default = None, help = "result JSON of a '--draft none' run: greedy reference tokens")
    s.add_argument("--contexts", default = "0,8192,32768,131072", help = "context sweep depths ('' to skip)")
    s.add_argument("--no-e2e", action = "store_true", help = "skip the prompt-set sweep (context sweep only)")
    s.add_argument("--ctx-ndt", default = None, help = "draft length for the context sweep (default: first --ndt)")
    s.add_argument("--ctx-tokens", type = int, default = 128, help = "new tokens per context-sweep generation")
    s.add_argument("--ctx-prompts", type = int, default = 1,
                   help = "instructions per context depth (halved at >= 100k); decode tok/s and tau are pooled")
    s.add_argument("--tag", default = None)
    t = sub.add_parser("spec-table", help = "summary tables of bench spec results")
    t.add_argument("files", nargs = "+")
