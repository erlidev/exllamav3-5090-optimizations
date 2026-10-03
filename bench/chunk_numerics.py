"""Prefill chunk-size numerics: prefill `--context` workload tokens in chunks of C, then one 256-token forward;
compare its logits (KL, top-1, max |dlogit|) between chunk sizes. Run with EXL3OPT_CHUNK >= the largest C (buffers).
`EXL3OPT_CHUNK=4096 python -m bench.chunk_numerics --chunks 2048,4096,1024 --context 16384`
Env A/B (bit-exactness of a prefill change on long chunks, which `bench correctness` (512-row prefill) does not reach):
`EXL3_X=0 python -m bench.chunk_numerics --chunks 2048 --save /tmp/a.pt; python -m bench.chunk_numerics --chunks 2048 --against /tmp/a.pt`"""
from __future__ import annotations

import argparse
import json

import torch

from .measure import _rup
from .model import load, workload_ids


@torch.inference_mode()
def run(L, context: int, chunk: int, tail: int = 256) -> torch.Tensor:
    model, cache = L.model, L.cache
    ids = workload_ids(L.tokenizer, context + tail)
    state = [cache.get_test_state(0)]
    span = _rup(context + tail)
    for start in range(0, context, chunk):
        end = min(start + chunk, context)
        model.prefill(ids[:, start:end], {"attn_mode": "flash_attn", "cache": cache, "past_len": start,
                                          "batch_shape": (1, span), "recurrent_states": state})
    logits = model.forward(ids[:, context:context + tail], {"attn_mode": "flash_attn", "cache": cache,
                                                            "past_len": context, "batch_shape": (1, span),
                                                            "recurrent_states": state})
    state[0].free()
    return logits[0].float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default = "2048,4096")
    ap.add_argument("--context", type = int, default = 16384)
    ap.add_argument("--save", default = "", help = "save the first chunk size's logits (cross-process env A/B)")
    ap.add_argument("--against", default = "", help = "compare the first chunk size's logits to a saved file")
    args = ap.parse_args()
    chunks = [int(c) for c in args.chunks.split(",")]
    L = load(cache_size = args.context + 4096, mtp = False)
    ref = run(L, args.context, chunks[0])
    rep = run(L, args.context, chunks[0])
    out = {"context": args.context, "repeat_bit_exact": bool(torch.equal(ref, rep))}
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


if __name__ == "__main__":
    main()
