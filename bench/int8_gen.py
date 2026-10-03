"""Greedy MTP generations after LONG prompts (the INT8 prefill path needs >= 1024-row chunks; the bench's chat prompts
are too short to reach it): FP16 vs INT8 prefill in one process, token match / first divergence / acceptance / TTFT.

`python -m bench.int8_gen [--contexts 4096,16384] [--new 256]`
Prompt = chat-formatted "<workload text excerpt>\n\n<instruction>" (bench/data/workload.txt, deterministic)."""
from __future__ import annotations

import argparse
import json

import torch

from . import env as envmod
from .measure import generate_once
from .model import load, workload_ids

INSTR = ["Summarize the passage above in a few paragraphs.",
         "List the characters who appear in the passage above and describe each in one sentence."]


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default = "4096,16384")
    ap.add_argument("--new", type = int, default = 256)
    args = ap.parse_args()
    from exllamav3.modules.quant import exl3_int8
    ctxs = [int(c) for c in args.contexts.split(",")]
    L = load(cache_size = max(ctxs) + 4096, mtp = True)
    out = {"int8": envmod.prefill_int8(), "runs": []}
    generate_once(L, L.tokenizer.hf_chat_template(messages = [{"role": "user", "content": "Hello"}],
                                                   add_generation_prompt = True), 64, True)   # warmup
    for ctx in ctxs:
        text = L.tokenizer.decode(workload_ids(L.tokenizer, ctx)[0, :ctx])
        for q in INSTR:
            ids = L.tokenizer.hf_chat_template(messages = [{"role": "user", "content": text + "\n\n" + q}],
                                               add_generation_prompt = True, enable_thinking = False)
            res = {}
            for mode, on in (("fp16", False), ("int8", True)):
                exl3_int8.set_enabled(on)
                res[mode] = generate_once(L, ids, args.new, True)
            exl3_int8.set_enabled(None)
            a, b = res["fp16"]["tokens"], res["int8"]["tokens"]
            n = min(len(a), len(b))
            first = next((i for i in range(n) if a[i] != b[i]), n)
            r = {"context": ctx, "prompt_tokens": res["fp16"]["prompt_tokens"], "instr": q[:40], "new": n,
                 "first_divergence": first, "same_position_matches": sum(a[i] == b[i] for i in range(n)),
                 "identical": a == b,
                 "acceptance_fp16": res["fp16"].get("acceptance_rate"), "acceptance_int8": res["int8"].get("acceptance_rate"),
                 "ttft_ms_fp16": res["fp16"]["ttft_s"] * 1000, "ttft_ms_int8": res["int8"]["ttft_s"] * 1000,
                 "decode_tok_s_fp16": res["fp16"]["decode_tok_s"], "decode_tok_s_int8": res["int8"]["decode_tok_s"],
                 "text_fp16": L.tokenizer.decode(torch.tensor(a[:first + 24]))[-200:],
                 "text_int8": L.tokenizer.decode(torch.tensor(b[:first + 24]))[-200:]}
            out["runs"].append(r)
            print(f"ctx {ctx:6d} ({r['prompt_tokens']} tok) '{q[:30]}': first divergence {first}/{n}, "
                  f"identical {r['identical']}, acceptance {r['acceptance_fp16']:.3f} / {r['acceptance_int8']:.3f}, "
                  f"TTFT {r['ttft_ms_fp16']:.0f} / {r['ttft_ms_int8']:.0f} ms", flush = True)
    print("INT8GEN " + json.dumps(out))


if __name__ == "__main__":
    main()
