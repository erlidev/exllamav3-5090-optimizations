"""Paired MTP acceptance / quality study of prefill attention variants (22-prefill-attention-v3 sec. 7).

Prefill attention numerics change the prompt's KV cache and recurrent states, hence the greedy continuation and the
MTP acceptance. This tool measures that effect on many prompts, paired: every prompt runs every variant in the same
process (variants switched in-process, order rotated per prompt), so per-prompt differences cancel.

  python -m bench.accept_study gen --set short|long|needle --out results/accept/X.jsonl [--variants ...] [--tokens N]
      production spec config (bench.spec.load_spec: MTP draft 4, 153,600-token 8-bit cache), stock Generator, greedy,
      no stop conditions; per prompt and variant: tokens, verify rounds (tau), wall / TTFT / decode tok/s.
      Appends one JSON line per prompt; an interrupted run resumes (prompts already in --out are skipped).
  python -m bench.accept_study kl --gen results/accept/X.jsonl --out results/accept/X_kl.jsonl [--variants ...]
      teacher-forced quality over the generated continuation: the exact variant's greedy tokens are fed after the
      prompt (prompt prefill through the production chunked / layer-major path with the variant's attention, then
      MTP-verify-shaped 5-row windows with recurrent history, which never run the prefill kernel), and every
      variant's logits are compared to the exact path's: full-vocab KL(exact || variant) mean / p99 / max, top-1
      agreement, NLL of the continuation.
  python -m bench.accept_study summary FILES...   (local, stdlib only): paired tables

Variants (prefill attention only; decode / verify kernels are the same for all):
  exact     default (hi/lo q; v2 below 8k keys, bit-identical v3 above)
  exact2    exact again (determinism check: must reproduce exact bit for bit)
  row       EXL3_QATTN_PF_Q8=row (int8 q per row, v3 kernel at every length)
  g32       EXL3_QATTN_PF_Q8=g32
  triton    EXL3_QATTN_PREFILL=0: Triton FA2 prefill over a dequantized copy (yardstick: equivalent kernel)
  altsplit  exact path with a different key-split count (heuristic 1 -> 2, >= 2 -> 1): only the fp32 merge
            order changes (yardstick: smallest possible numerics change)
Prompt sets: bench/data/accept_prompts.json ('short' also gets the 12 bench spec prompts).
"""
from __future__ import annotations

import bench.__main__  # noqa: F401  (allocator + pinned GEMM autotune cache, before torch is imported)

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
ROOT = Path(__file__).resolve().parent.parent
SETS = DATA / "accept_prompts.json"
NDT = 4
VERIFY_LEN = NDT + 1


# ---------------------------------------------------------------------------------------------------------------
# Variants

_ext_orig = None


class _AltSplitExt:
    """Proxy of the extension module with a different prefill split count (1 -> 2, >= 2 -> 1)"""
    def __init__(self, ext):
        self._e = ext

    def __getattr__(self, k):
        return getattr(self._e, k)

    def qattn_prefill_splits(self, *a):
        n = self._e.qattn_prefill_splits(*a)
        return 2 if n == 1 else 1


def set_variant(name: str):
    global _ext_orig
    from exllamav3.modules.attention_fn import qattn
    if _ext_orig is None:
        _ext_orig = qattn.ext
    qattn.ext = _ext_orig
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
    elif name == "altsplit":
        qattn.ext = _AltSplitExt(_ext_orig)
    else:
        assert name in ("exact", "exact2"), name


# ---------------------------------------------------------------------------------------------------------------
# Prompts

_code_ids = None


def code_ids(tokenizer, needed: int):
    """Concatenated exllamav3 Python sources (sorted, with file headers), tokenized once, repeated if needed"""
    global _code_ids
    if _code_ids is None:
        base = ROOT / "exllamav3"
        parts = []
        for f in sorted((base / "exllamav3").rglob("*.py")):
            parts.append(f"# ===== File: {f.relative_to(base)} =====\n{f.read_text(encoding = 'utf-8', errors = 'replace')}\n")
        _code_ids = tokenizer.encode("".join(parts))
    ids = _code_ids
    if ids.shape[-1] < needed:
        ids = ids.repeat(1, -(-needed // ids.shape[-1]))
    return ids


def _excerpt(tokenizer, source: str, offset: int, n: int) -> str:
    from .model import workload_ids
    src = workload_ids(tokenizer, offset + n) if source == "workload" else code_ids(tokenizer, offset + n)
    return tokenizer.decode(src[0, offset: offset + n])


def _chat(tokenizer, text: str, thinking: bool = False):
    return tokenizer.hf_chat_template(messages = [{"role": "user", "content": text}], add_generation_prompt = True,
                                      enable_thinking = thinking)


def build_ids(tokenizer, p: dict):
    from .model import prompt_ids, workload_ids
    if "doc" in p:
        d = p["doc"]
        body = _excerpt(tokenizer, d["source"], d["offset"], d["tokens"])
        if d["source"] == "code":
            body = "```python\n" + body + "\n```"
        return _chat(tokenizer, body + "\n\n" + d["instruction"], p.get("enable_thinking", False))
    if "needle" in p:
        nd = p["needle"]
        n = nd["tokens"] - 160
        hay = workload_ids(tokenizer, nd["offset"] + n)[0, nd["offset"]: nd["offset"] + n]
        cuts = sorted([(nd["depth"], nd["sentence"]), (nd["distractor_depth"], nd["distractor"])])
        pieces, prev = [], 0
        for dp, sent in cuts:
            c = int(dp * n)
            pieces.append(tokenizer.decode(hay[prev:c]))
            pieces.append("\n" + sent + "\n")
            prev = c
        pieces.append(tokenizer.decode(hay[prev:]))
        return _chat(tokenizer, "".join(pieces) + "\n\n" + nd["question"])
    return prompt_ids(tokenizer, p)


def load_set(name: str) -> list[dict]:
    d = json.loads(SETS.read_text())
    ps = list(d[name])
    if name == "short":
        spec = json.loads((DATA / "spec_prompts.json").read_text())["prompts"]
        ps = [dict(p, kind = "spec", name = "s_" + p["name"]) for p in spec] + ps
    return ps


def _done(path: Path) -> set:
    if not path.exists():
        return set()
    return {json.loads(l)["name"] for l in path.read_text().splitlines() if l.strip()}


# ---------------------------------------------------------------------------------------------------------------
# gen

def cmd_gen(args) -> int:
    import torch
    from . import env
    from .spec import accept_stats, generate, load_spec

    prompts = load_set(args.set)
    if args.limit:
        prompts = prompts[: args.limit]
    variants = args.variants.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents = True, exist_ok = True)
    done = _done(out)
    gpu = env.gpu_state()
    if gpu.get("compute_apps"):
        print(f" !! other GPU processes present: {gpu['compute_apps']}", flush = True)
    S, acct = load_spec("mtp", args.cache_size, NDT)
    eos = {S.tokenizer.eos_token_id} | set(getattr(getattr(S.model, "config", None), "eos_token_id_list", None) or [])
    meta = {"set": args.set, "variants": variants, "tokens": args.tokens, "cache_size": args.cache_size,
            "env": env.snapshot(), "gpu_before": gpu}
    with open(str(out) + ".meta.json", "w") as f:
        json.dump(meta, f, indent = 1)

    # warmup every variant (Triton JIT, graphs, draft path)
    w = build_ids(S.tokenizer, load_set("short")[0])
    for v in variants:
        set_variant(v)
        generate(S, w, 64, NDT)
    set_variant("exact")

    t_all = time.perf_counter()
    for i, p in enumerate(prompts):
        if p["name"] in done:
            continue
        ids = build_ids(S.tokenizer, p)
        rot = variants[i % len(variants):] + variants[: i % len(variants)]
        row = {"name": p["name"], "kind": p.get("kind"), "prompt_tokens": ids.shape[-1], "order": rot, "v": {}}
        for v in rot:
            set_variant(v)
            r = generate(S, ids, args.tokens, NDT)
            st = accept_stats(r["rounds"], NDT)
            rec = {"tau": st["tau"], "rounds": st["rounds"], "acceptance": st["acceptance"],
                   "accepted": r["accepted"], "wall_s": r["wall_s"], "ttft_s": r["ttft_s"],
                   "decode_tok_s": r["decode_tok_s"], "new_tokens": r["new_tokens"], "tokens": r["tokens"]}
            if "needle" in p:
                toks = r["tokens"]
                cut = next((j for j, t in enumerate(toks) if t in eos), len(toks))
                txt = S.tokenizer.decode(torch.tensor(toks[:cut], dtype = torch.long))
                rec["answer_text"] = txt
                norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
                rec["needle_pass"] = norm(p["needle"]["answer"]) in norm(txt)
                rec["distractor_given"] = norm(p["needle"]["distractor"].split(" is ")[-1]) in norm(txt)
            row["v"][v] = rec
        set_variant("exact")
        ex = row["v"].get("exact")
        if ex:
            for v, rec in row["v"].items():
                n = min(len(rec["tokens"]), len(ex["tokens"]))
                rec["identical"] = rec["tokens"] == ex["tokens"]
                rec["first_div"] = next((j for j in range(n) if rec["tokens"][j] != ex["tokens"][j]), n)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        taus = " ".join(f"{v} {row['v'][v]['tau']:.3f}" for v in variants)
        extra = ""
        if "needle" in p:
            extra = " needle " + " ".join(f"{v}:{int(row['v'][v]['needle_pass'])}" for v in variants)
        print(f"[{i + 1}/{len(prompts)}] {p['name']} ({ids.shape[-1]} tok) tau {taus}{extra}  "
              f"[{time.perf_counter() - t_all:.0f} s]", flush = True)
    with open(str(out) + ".meta.json", "w") as f:
        json.dump(meta | {"gpu_after": env.gpu_state()}, f, indent = 1)
    return 0


# ---------------------------------------------------------------------------------------------------------------
# kl

def teacher_forced(L, full, P: int, N: int):
    """Logits [N, vocab] (fp32, GPU) predicting full[P : P + N] after a prefill of full[:P - 1] (production chunked
    / layer-major path) and MTP-verify-shaped windows over full[P - 1 : P + N - 1] (recurrent history + rewind,
    as bench correctness's verify segment)"""
    import torch
    from .measure import _rup, prefill_chunks, prefill_group_size
    from .model import CHUNK_SIZE
    model, cache = L.model, L.cache
    vocab = L.config.vocab_size
    state = [cache.get_new_state()]
    span = _rup(P + N + 8)
    mk = lambda a: {"attn_mode": "flash_attn", "cache": cache, "past_len": a, "batch_shape": (1, span),
                    "recurrent_states": state}
    prefill_chunks(model, full, mk, 0, P - 1, CHUNK_SIZE, prefill_group_size(L))
    rows, pos = [], P - 1
    while pos < P - 1 + N:
        b = min(pos + VERIFY_LEN, P - 1 + N)
        prm = mk(pos)
        prm["recurrent_history"] = True
        lg = model.forward(full[:, pos:b], prm)
        state[0].rewind(0)
        rows.append(lg[0, :, :vocab].float())
        pos = b
    state[0].free()
    return torch.cat(rows)


def cmd_kl(args) -> int:
    import torch
    from . import env
    from .model import load

    gen = [json.loads(l) for l in Path(args.gen).read_text().splitlines() if l.strip()]
    meta = json.loads(Path(args.gen + ".meta.json").read_text())
    by_name = {p["name"]: p for p in load_set(meta["set"])}
    variants = args.variants.split(",")
    out = Path(args.out)
    done = _done(out)
    maxlen = max(g["prompt_tokens"] for g in gen) + max(len(g["v"]["exact"]["tokens"]) for g in gen)
    cache_size = -(-(maxlen + 1024) // 4096) * 4096
    L = load(cache_size = cache_size, mtp = True)  # -ndt 4: recurrent history for the verify windows
    print(f" -- loaded, cache {cache_size} tokens", flush = True)
    t_all = time.perf_counter()
    with torch.inference_mode():
        for i, g in enumerate(gen):
            if g["name"] in done:
                continue
            ids = build_ids(L.tokenizer, by_name[g["name"]])
            assert ids.shape[-1] == g["prompt_tokens"], (g["name"], ids.shape, g["prompt_tokens"])
            cont = torch.tensor(g["v"]["exact"]["tokens"][: args.tokens], dtype = torch.long).view(1, -1)
            full = torch.cat([ids, cont], 1)
            P, N = ids.shape[-1], cont.shape[-1]
            tg = cont[0].cuda()
            set_variant("exact")
            ref = teacher_forced(L, full, P, N)
            lr = torch.log_softmax(ref, -1)
            del ref
            row = {"name": g["name"], "kind": g["kind"], "prompt_tokens": P, "n": N,
                   "nll_exact": -lr.gather(1, tg.view(-1, 1)).mean().item(),
                   "top1_gen_exact": (lr.argmax(-1) == tg).float().mean().item(), "v": {}}
            for v in variants:
                set_variant(v)
                x = teacher_forced(L, full, P, N)
                lx = torch.log_softmax(x, -1)
                del x
                kl = (lr.exp() * (lr - lx)).sum(-1)
                row["v"][v] = {
                    "bit_exact": bool(torch.equal(lr, lx)),
                    "mean_kl": kl.mean().item(), "p99_kl": kl.quantile(0.99).item(), "max_kl": kl.max().item(),
                    "top1": (lr.argmax(-1) == lx.argmax(-1)).float().mean().item(),
                    "nll": -lx.gather(1, tg.view(-1, 1)).mean().item(),
                }
                del lx, kl
            set_variant("exact")
            del lr
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[{i + 1}/{len(gen)}] {g['name']} ({P}+{N}) " + " ".join(
                f"{v} kl {row['v'][v]['mean_kl']:.2e} t1 {row['v'][v]['top1']:.3f}" for v in variants)
                  + f"  [{time.perf_counter() - t_all:.0f} s]", flush = True)
    return 0


# ---------------------------------------------------------------------------------------------------------------
# summary (stdlib only)

def _ms(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = sum(xs) / n
    sd = statistics.stdev(xs) if n > 1 else 0.0
    return m, sd / math.sqrt(n), sd


def summarize_gen(rows: list[dict], groups: dict) -> str:
    variants = list(rows[0]["v"].keys())
    base = "exact"
    lines = []
    for gname, sel in groups.items():
        rs = [r for r in rows if sel(r)]
        if not rs:
            continue
        lines.append(f"\n### {gname}: {len(rs)} prompts, prompt tokens {min(r['prompt_tokens'] for r in rs)}-"
                     f"{max(r['prompt_tokens'] for r in rs)}")
        lines.append("| variant | tau (prompt mean) | pooled tau | paired dtau vs exact (mean ± sem) | sd of dtau | "
                     "z | identical to exact | e2e tok/s | decode tok/s | TTFT s |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for v in variants:
            taus = [r["v"][v]["tau"] for r in rs]
            pooled = sum(r["v"][v]["new_tokens"] for r in rs) / sum(r["v"][v]["rounds"] for r in rs)
            d = [r["v"][v]["tau"] - r["v"][base]["tau"] for r in rs]
            m, se, sd = _ms(d)
            ident = sum(r["v"][v]["tokens"] == r["v"][base]["tokens"] for r in rs)
            e2e = sum(r["v"][v]["new_tokens"] for r in rs) / sum(r["v"][v]["wall_s"] for r in rs)
            dec = sum(r["v"][v]["new_tokens"] for r in rs) / sum(r["v"][v]["new_tokens"] / r["v"][v]["decode_tok_s"] for r in rs)
            ttft = sum(r["v"][v]["ttft_s"] for r in rs) / len(rs)
            z = m / se if se > 0 else float("nan")
            lines.append(f"| {v} | {statistics.mean(taus):.4f} | {pooled:.4f} | "
                         + ("—" if v == base else f"{m:+.4f} ± {se:.4f}") + f" | {sd:.3f} | "
                         + ("—" if v == base else f"{z:+.2f}") + f" | {ident}/{len(rs)} | {e2e:.1f} | {dec:.1f} | {ttft:.2f} |")
        # row vs each yardstick, paired
        for y in [v for v in variants if v not in (base, "row", "exact2")]:
            if "row" in variants:
                d = [r["v"]["row"]["tau"] - r["v"][y]["tau"] for r in rs]
                m, se, sd = _ms(d)
                lines.append(f"\nrow − {y}: {m:+.4f} ± {se:.4f} (z {m / se if se else float('nan'):+.2f})")
        if any("needle_pass" in r["v"][base] for r in rs):
            lines.append("\nneedle pass: " + ", ".join(
                f"{v} {sum(r['v'][v]['needle_pass'] for r in rs)}/{len(rs)}" for v in variants)
                + "; distractor given: " + ", ".join(
                f"{v} {sum(r['v'][v]['distractor_given'] for r in rs)}" for v in variants))
    return "\n".join(lines)


def summarize_kl(rows: list[dict], groups: dict) -> str:
    variants = list(rows[0]["v"].keys())
    lines = []
    for gname, sel in groups.items():
        rs = [r for r in rows if sel(r)]
        if not rs:
            continue
        npos = sum(r["n"] for r in rs)
        lines.append(f"\n### {gname}: {len(rs)} prompts, {npos} continuation positions")
        lines.append("| variant | mean KL (± sem over prompts) | median prompt KL | p99 KL (mean) | max KL | top-1 | "
                     "dNLL of exact continuation (± sem) | bit-exact prompts |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for v in variants:
            w = [r["v"][v]["mean_kl"] for r in rs]
            m = sum(r["v"][v]["mean_kl"] * r["n"] for r in rs) / npos
            _, se, _ = _ms(w)
            t1 = sum(r["v"][v]["top1"] * r["n"] for r in rs) / npos
            dn = [r["v"][v]["nll"] - r["nll_exact"] for r in rs]
            dm, dse, _ = _ms(dn)
            lines.append(f"| {v} | {m:.2e} ± {se:.1e} | {statistics.median(w):.2e} | "
                         f"{statistics.mean(r['v'][v]['p99_kl'] for r in rs):.2e} | {max(r['v'][v]['max_kl'] for r in rs):.3f} | "
                         f"{t1:.4f} | {dm:+.4f} ± {dse:.4f} | {sum(r['v'][v]['bit_exact'] for r in rs)}/{len(rs)} |")
        if "row" in variants:
            for y in [v for v in variants if v not in ("row", "exact2")]:
                d = [r["v"]["row"]["mean_kl"] - r["v"][y]["mean_kl"] for r in rs]
                m, se, _ = _ms(d)
                lines.append(f"\nKL row − {y} (paired per prompt): {m:+.2e} ± {se:.1e}")
    return "\n".join(lines)


def cmd_summary(args) -> int:
    for f in args.files:
        rows = [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
        if not rows:
            continue
        kinds = sorted({r["kind"] for r in rows})
        groups = {"all": lambda r: True}
        if len(kinds) > 1:
            groups |= {k: (lambda r, k = k: r["kind"] == k) for k in kinds}
        print(f"\n## {f}")
        is_kl = "nll_exact" in rows[0]
        print(summarize_kl(rows, groups) if is_kl else summarize_gen(rows, groups))
    return 0


def main(argv = None) -> int:
    ap = argparse.ArgumentParser(prog = "python -m bench.accept_study")
    sub = ap.add_subparsers(dest = "cmd", required = True)
    g = sub.add_parser("gen")
    g.add_argument("--set", required = True, choices = ["short", "long", "needle"])
    g.add_argument("--variants", default = "exact,row,triton,altsplit")
    g.add_argument("--tokens", type = int, default = 512)
    g.add_argument("--cache-size", type = int, default = 153600)
    g.add_argument("--limit", type = int, default = 0)
    g.add_argument("--out", required = True)
    k = sub.add_parser("kl")
    k.add_argument("--gen", required = True)
    k.add_argument("--variants", default = "row,triton,altsplit")
    k.add_argument("--tokens", type = int, default = 512)
    k.add_argument("--out", required = True)
    s = sub.add_parser("summary")
    s.add_argument("files", nargs = "+")
    a = ap.parse_args(argv)
    return {"gen": cmd_gen, "kl": cmd_kl, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
