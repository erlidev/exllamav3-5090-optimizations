"""Prefill chunk-size numerics: prefill `--context` workload tokens in chunks of C, then one 256-token forward;
compare its logits (KL, top-1, max |dlogit|) between chunk sizes. Run with EXL3OPT_CHUNK >= the largest C (buffers).
`EXL3OPT_CHUNK=4096 python -m bench.chunk_numerics --chunks 2048,4096,1024 --context 16384`
Env A/B (bit-exactness of a prefill change on long chunks, which `bench correctness` (512-row prefill) does not reach):
`EXL3_X=0 python -m bench.chunk_numerics --chunks 2048 --save /tmp/a.pt; python -m bench.chunk_numerics --chunks 2048 --against /tmp/a.pt`
INT8 prefill vs the FP16 reference in one process (KL / top-1 / tail PPL, with pass thresholds):
`python -m bench.chunk_numerics --chunks 2048 --int8-ab [--context 8192,16384]`
Reference comparisons (--save/--against, chunk sizes) run in the current INT8 setting (EXL3_PREFILL_INT8)."""
from __future__ import annotations

import argparse
import json

import torch

from .measure import _rup, prefill_chunks, prefill_group_size
from .model import load, workload_ids


def _install_qsim(mode: str):
    """Numerics emulation only (19-prefill-gap-ninfer): fake-quantize the prefill attention q before the qattn kernel,
    in a 32-group Hadamard basis (orthonormal Sylvester H32, the basis of the 8-bit K cache groups), so the kernel's
    (near-exact) 16-bit fixed-point q equals the quantized value. EXL3OPT_QSIM =
      i8g32   int8 per (row, 32-group) absmax scale  (one IMMA for QK^T instead of hi/lo)
      i8row   int8 per row (head) absmax scale
      fp8row  E4M3 per row, absmax/448 (ninfer-style FP8 Q for an FP8 QK^T)
      fp8g32  E4M3 per (row, 32-group)"""
    from exllamav3.modules.attention_fn import qattn
    h = torch.ones(1, 1)
    while h.shape[0] < 32:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = h / 32 ** 0.5
    orig = qattn.qattn_prefill

    def fq(q):
        sh = q.shape
        x = q.float().reshape(-1, sh[-1] // 32, 32) @ h.to(q.device)
        if mode in ("i8row", "fp8row"):
            m = x.abs().amax(dim = (-1, -2), keepdim = True).clamp_min(1e-30)
        else:
            m = x.abs().amax(dim = -1, keepdim = True).clamp_min(1e-30)
        if mode.startswith("i8"):
            s = m / 127
            x = torch.round(x / s).clamp_(-127, 127) * s
        else:
            s = m / 448
            x = (x / s).to(torch.float8_e4m3fn).float() * s
        return (x @ h.to(q.device)).reshape(sh).to(q.dtype)

    def patched(q, *a, **k):
        return orig(fq(q), *a, **k)
    qattn.qattn_prefill = patched
    print(f"QSIM {mode}: prefill attention q fake-quantized")


import os as _os
if _os.environ.get("EXL3OPT_QSIM"):
    _install_qsim(_os.environ["EXL3OPT_QSIM"])


@torch.inference_mode()
def run(L, context: int, chunk: int, tail: int = 256) -> torch.Tensor:
    model, cache = L.model, L.cache
    ids = workload_ids(L.tokenizer, context + tail)
    state = [cache.get_test_state(0)]
    span = _rup(context + tail)
    # Layer-major groups per EXL3_PREFILL_GROUP (bit-identical to per-chunk prefill; --save/--against checks that)
    prefill_chunks(model, ids, lambda start: {"attn_mode": "flash_attn", "cache": cache, "past_len": start,
                                              "batch_shape": (1, span), "recurrent_states": state},
                   0, context, chunk, prefill_group_size(L))
    logits = model.forward(ids[:, context:context + tail], {"attn_mode": "flash_attn", "cache": cache,
                                                            "past_len": context, "batch_shape": (1, span),
                                                            "recurrent_states": state})
    state[0].free()
    return logits[0].float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default = "2048,4096")
    ap.add_argument("--context", default = "16384")
    ap.add_argument("--save", default = "", help = "save the first chunk size's logits (cross-process env A/B)")
    ap.add_argument("--against", default = "", help = "compare the first chunk size's logits to a saved file")
    ap.add_argument("--int8-ab", action = "store_true", help = "INT8 prefill vs FP16 reference (first chunk size)")
    ap.add_argument("--tail", type = int, default = 256, help = "--int8-ab: tokens compared after the context "
                    "(>= 1024 puts the tail's own projections on the INT8 path too)")
    ap.add_argument("--max-kl", type = float, default = 6e-3, help = "--int8-ab pass threshold: mean KL")
    ap.add_argument("--min-top1", type = float, default = 0.97, help = "--int8-ab pass threshold: top-1 agreement")
    args, rest = ap.parse_known_args()
    chunks = [int(c) for c in args.chunks.split(",")]
    if args.int8_ab:
        return int8_ab(args, chunks[0], args.tail)
    args.context = int(args.context.split(",")[0])
    L = load(cache_size = args.context + 4096, mtp = False)
    ref = run(L, args.context, chunks[0])
    rep = run(L, args.context, chunks[0])
    out = {"context": args.context, "group": prefill_group_size(L), "repeat_bit_exact": bool(torch.equal(ref, rep))}
    if args.save:
        torch.save(ref, args.save)
    others = [(f"chunk{c}_vs_{chunks[0]}", run(L, args.context, c)) for c in chunks[1:]]
    if args.against:
        others.append((f"saved_vs_this", torch.load(args.against)))
    lp_ref = torch.log_softmax(ref, -1)
    for name, x in others:
        lp = torch.log_softmax(x, -1)
        kl = (lp_ref.exp() * (lp_ref - lp)).sum(-1)
        out[name] = {
            "bit_exact": bool(torch.equal(ref, x)),
            "mean_kl": kl.mean().item(), "max_kl": kl.max().item(),
            "top1": (ref.argmax(-1) == x.argmax(-1)).float().mean().item(),
            "max_abs_dlogit": (ref - x).abs().max().item(),
        }
    print("CHUNKNUM " + json.dumps(out))


def int8_ab(args, chunk: int, tail: int = 256):
    """FP16 vs INT8 prefill of `context` tokens (chunks of `chunk`), compared on the logits of the next `tail` tokens"""
    import math
    from exllamav3.modules.quant import exl3_int8
    from .env import prefill_int8
    contexts = [int(c) for c in str(args.context).split(",")]
    L = load(cache_size = max(contexts) + 4096, mtp = False)
    out = {"chunk": chunk, "tail": tail, "int8": prefill_int8(), "thresholds": {"max_mean_kl": args.max_kl, "min_top1": args.min_top1}}
    ok = True
    for ctx in contexts:
        ids = workload_ids(L.tokenizer, ctx + tail + 1)
        tg = ids[0, ctx + 1: ctx + tail + 1]
        exl3_int8.set_enabled(False)
        ref = run(L, ctx, chunk, tail)
        exl3_int8.set_enabled(True)
        x = run(L, ctx, chunk, tail)
        x2 = run(L, ctx, chunk, tail)
        exl3_int8.set_enabled(None)
        lr, lx = torch.log_softmax(ref, -1), torch.log_softmax(x, -1)
        kl = (lr.exp() * (lr - lx)).sum(-1)
        nll = lambda lp: -lp.gather(1, tg.view(-1, 1)).mean().item()
        r = {"mean_kl": kl.mean().item(), "max_kl": kl.max().item(),
             "top1": (ref.argmax(-1) == x.argmax(-1)).float().mean().item(),
             "max_abs_dlogit": (ref - x).abs().max().item(),
             "ppl_fp16": math.exp(nll(lr)), "ppl_int8": math.exp(nll(lx)),
             "int8_repeat_bit_exact": bool(torch.equal(x, x2))}
        r["pass"] = r["mean_kl"] <= args.max_kl and r["top1"] >= args.min_top1
        ok &= r["pass"]
        out[f"ctx{ctx}"] = r
    out["pass"] = ok
    print("CHUNKNUM_INT8 " + json.dumps(out))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main() or 0)
