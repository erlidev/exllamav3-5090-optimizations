"""`python -m bench correctness [--update-reference] [--strict]`

Fixed-token logits check against results/reference/ through the production cache path (8-bit K/V, recurrent
states), covering all three GEMM regimes we optimize:
  - prefill:  W windows x 512 tokens in one forward (M = 512)
  - decode:   32 single-token steps after each window (M = 1, GEMV path)
  - verify:   8 five-token steps (M = 5, the MTP verify shape, with recurrent history)
Inputs are teacher-forced from the bundled text, so every position has a target token (-> PPL).
Plus greedy generation (MTP draft 4 and plain) token match.

The reference stores, per position, the top-64 logits/ids, logsumexp and target log-prob (full 248k-vocab logits
would be GBs), plus a sha256 of the full logits of every segment for bit-exactness.
KL(ref || new) is computed over the reference top-64 plus one lumped tail bucket (a lower bound of the exact KL
that is tight when the top-64 hold almost all the mass)."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time

import torch
from pathlib import Path

from . import env, report
from .measure import PAGE, _rup, generate_once, token_hash
from .model import load, load_prompts, prompt_ids, workload_ids

REF_DIR = report.RESULTS / "reference"
TOPK = 64
WINDOW = 512
WINDOW_OFFSETS = [0, 40000, 80000, 120000]
DECODE_STEPS = 32
VERIFY_STEPS = 8
VERIFY_LEN = 5
GEN_TOKENS = 128

# Failure thresholds for non-bit-exact results
THRESH = {
    "top1_min": 0.97,          # top-1 agreement with reference (per segment kind)
    "mean_kl_max": 2e-3,       # mean KL(ref || new) in nats
    "ppl_rel_max": 0.005,      # |PPL_new / PPL_ref - 1|
}


@torch.inference_mode()
def collect_logits(L) -> dict[str, list[torch.Tensor]]:
    """Returns {kind: [logits [n, vocab] float32 on GPU, ...]} and the matching target ids."""
    model, cache = L.model, L.cache
    vocab = L.config.vocab_size
    total = WINDOW + DECODE_STEPS + VERIFY_STEPS * VERIFY_LEN
    ids_all = workload_ids(L.tokenizer, max(WINDOW_OFFSETS) + total + 1)
    segs = {"prefill": [], "decode": [], "verify": []}
    tgts = {"prefill": [], "decode": [], "verify": []}
    for off in WINDOW_OFFSETS:
        ids = ids_all[:, off: off + total + 1]
        state = [cache.get_new_state()]
        span = _rup(total + 1)

        def fwd(a, b, history = False):
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": a, "batch_shape": (1, span),
                      "recurrent_states": state}
            if history:
                params["recurrent_history"] = True
            lg = model.forward(ids[:, a:b], params)
            if history:
                state[0].rewind(0)  # normalize state after a fully accepted verify window, as the generator does
            return lg[0, :, :vocab].float()

        segs["prefill"].append(fwd(0, WINDOW))
        tgts["prefill"].append(ids[0, 1: WINDOW + 1])
        pos = WINDOW
        dl = []
        for _ in range(DECODE_STEPS):
            dl.append(fwd(pos, pos + 1))
            pos += 1
        segs["decode"].append(torch.cat(dl))
        tgts["decode"].append(ids[0, WINDOW + 1: pos + 1])
        vl = []
        p0 = pos
        for _ in range(VERIFY_STEPS):
            vl.append(fwd(pos, pos + VERIFY_LEN, history = True))
            pos += VERIFY_LEN
        segs["verify"].append(torch.cat(vl))
        tgts["verify"].append(ids[0, p0 + 1: pos + 1])
        state[0].free()
    return segs, tgts


def summarize(segs, tgts) -> dict:
    """Compact per-position reference data."""
    out = {}
    for kind in segs:
        lg = torch.cat(segs[kind])
        tg = torch.cat(tgts[kind]).to(lg.device)
        lse = torch.logsumexp(lg, dim = -1)
        topv, topi = torch.topk(lg, TOPK, dim = -1)
        tlp = lg.gather(1, tg.view(-1, 1)).view(-1) - lse
        out[kind] = {
            "top_vals": topv.cpu(), "top_ids": topi.int().cpu(), "lse": lse.cpu(), "target_logprob": tlp.cpu(),
            "sha256": [hashlib.sha256(s.cpu().numpy().tobytes()).hexdigest() for s in segs[kind]],
        }
    return out


def compare_to_ref(segs, tgts, ref) -> dict:
    res = {}
    for kind in segs:
        lg = torch.cat(segs[kind])
        r = ref[kind]
        dev = lg.device
        sha = [hashlib.sha256(s.cpu().numpy().tobytes()).hexdigest() for s in segs[kind]]
        lse = torch.logsumexp(lg, dim = -1)
        rids = r["top_ids"].to(dev).long()
        rvals = r["top_vals"].to(dev)
        rlse = r["lse"].to(dev)
        new_at = lg.gather(1, rids)
        lp_ref = rvals - rlse.unsqueeze(1)
        lp_new = new_at - lse.unsqueeze(1)
        p_ref = lp_ref.exp()
        p_new = lp_new.exp()
        kl = (p_ref * (lp_ref - lp_new)).sum(1)
        tail_ref = (1 - p_ref.sum(1)).clamp_min(1e-12)
        tail_new = (1 - p_new.sum(1)).clamp_min(1e-12)
        kl = kl + tail_ref * (tail_ref.log() - tail_new.log())
        top1 = (lg.argmax(-1) == rids[:, 0]).float().mean().item()
        tg = torch.cat(tgts[kind]).to(dev)
        tlp = lg.gather(1, tg.view(-1, 1)).view(-1) - lse
        ppl_new = math.exp(-tlp.mean().item())
        ppl_ref = math.exp(-r["target_logprob"].mean().item())
        res[kind] = {
            "positions": lg.shape[0],
            "bit_exact": sha == r["sha256"],
            "top1_agreement": top1,
            "mean_kl": kl.mean().item(),
            "max_kl": kl.max().item(),
            "max_abs_logit_diff_top64": (new_at - rvals).abs().max().item(),
            "ppl": ppl_new,
            "ppl_ref": ppl_ref,
            "ppl_rel_delta": ppl_new / ppl_ref - 1,
        }
    return res


def gen_tokens(L) -> dict:
    out = {}
    prompts = load_prompts()
    for p in prompts[:2]:
        r = generate_once(L, prompt_ids(L.tokenizer, p), GEN_TOKENS, mtp = True)
        out[f"mtp:{p['name']}"] = r["tokens"]
    r = generate_once(L, prompt_ids(L.tokenizer, prompts[0]), GEN_TOKENS, mtp = False)
    out[f"plain:{prompts[0]['name']}"] = r["tokens"]
    return out


def main(args) -> int:
    t0 = time.perf_counter()
    L = load(cache_size = 8192)
    segs, tgts = collect_logits(L)
    gens = gen_tokens(L)
    ref_dir = Path(args.ref_dir) if getattr(args, "ref_dir", None) else REF_DIR
    ref_dir.mkdir(parents = True, exist_ok = True)
    ref_pt, ref_json = ref_dir / "logits_ref.pt", ref_dir / "reference.json"

    if args.update_reference or not ref_pt.exists():
        torch.save(summarize(segs, tgts), ref_pt)
        meta = {
            "created": report.timestamp(),
            "env": env.snapshot(),
            "model": L.info,
            "config": {"topk": TOPK, "window": WINDOW, "offsets": WINDOW_OFFSETS, "decode_steps": DECODE_STEPS,
                       "verify_steps": VERIFY_STEPS, "verify_len": VERIFY_LEN, "gen_tokens": GEN_TOKENS},
            "generation": {k: {"hash": token_hash(v), "tokens": v} for k, v in gens.items()},
        }
        ref_json.write_text(json.dumps(meta, indent = 1, default = str) + "\n")
        print(f"reference written to {ref_dir} ({time.perf_counter() - t0:.0f} s)")
        return 0

    ref = torch.load(ref_pt)
    meta = json.loads(ref_json.read_text())
    res = compare_to_ref(segs, tgts, ref)
    gen_res = {}
    for k, toks in gens.items():
        rt = meta["generation"][k]["tokens"]
        match = next((i for i, (a, b) in enumerate(zip(toks, rt)) if a != b), min(len(toks), len(rt)))
        gen_res[k] = {"identical": toks == rt, "matching_prefix": match, "of": len(rt), "hash": token_hash(toks)}

    fails = []
    for kind, m in res.items():
        if args.strict and not m["bit_exact"]:
            fails.append(f"{kind}: not bit-exact")
        if m["top1_agreement"] < THRESH["top1_min"]:
            fails.append(f"{kind}: top1 {m['top1_agreement']:.4f} < {THRESH['top1_min']}")
        if m["mean_kl"] > THRESH["mean_kl_max"]:
            fails.append(f"{kind}: mean KL {m['mean_kl']:.2e} > {THRESH['mean_kl_max']}")
        if abs(m["ppl_rel_delta"]) > THRESH["ppl_rel_max"]:
            fails.append(f"{kind}: PPL delta {m['ppl_rel_delta'] * 100:+.3f}%")
    if args.strict:
        fails += [f"generation {k} differs at token {g['matching_prefix']}" for k, g in gen_res.items() if not g["identical"]]

    rows = [[k, m["positions"], "yes" if m["bit_exact"] else "no", f"{m['top1_agreement']:.4f}",
             f"{m['mean_kl']:.2e}", f"{m['max_kl']:.2e}", f"{m['max_abs_logit_diff_top64']:.4f}",
             f"{m['ppl']:.4f}", f"{m['ppl_rel_delta'] * 100:+.3f}%"] for k, m in res.items()]
    print(report._tab(rows, ["segment", "pos", "bit-exact", "top1", "mean KL", "max KL", "max|dlogit|", "PPL", "dPPL"]))
    for k, g in gen_res.items():
        print(f"  gen {k:16s} {'identical' if g['identical'] else 'DIFFERS at ' + str(g['matching_prefix'])}"
              f" ({g['of']} tokens)")
    status = "FAIL" if fails else "PASS"
    for f_ in fails:
        print(f" !! {f_}")
    print(f"correctness: {status}" + (" (strict)" if args.strict else ""))
    out = {"kind": "correctness", "timestamp": report.timestamp(), "tag": args.tag, "status": status,
           "fails": fails, "strict": args.strict, "segments": res, "generation": gen_res,
           "thresholds": THRESH, "env": env.snapshot(), "model": L.info}
    path = report.write_result(out, subdir = "correctness", tag = args.tag or "check")
    print(f"wrote {path.relative_to(report.ROOT)} ({time.perf_counter() - t0:.0f} s)")
    return 1 if fails else 0
