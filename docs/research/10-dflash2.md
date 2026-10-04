# 10 — DFlash2: research (pre-implementation)

## Version and code
- DFlash2 is already in the vendored v1.5.3. It shipped in v1.5.1: PR 49293a8, merged as cff4633, with CUDA top-K/selector kernels in 8cbfd1e and 9ca5e33.
- v1.5.4 adds one fix, 5752795 (walk_block striding when bsz>1).
- Files: `architecture/dflash2.py`, `architecture/dflash.py`, `modules/arch_specific/dflash2.py`, `exllamav3_ext/dflash2.cu`, and `generator.py` (`iterate_draftmodel_dflash_gen`).
- API: `Generator(draft_model=, draft_cache=, num_draft_tokens=)`, or `model_init -dm <dir> [-ndt N] [-dds]`. Default draft length is 7 (block 8).

## How it works
- The draft is 5 Qwen3 layers (hidden 5120, 32 Q / 8 KV heads, head_dim 128).
- It reads target hidden states from layers [5, 19, 33, 47, 61] and projects them down through `fc` + `hidden_norm`.
- It adds 2-tap in-block convolutions and a top-16 selector.
- It borrows the target's embeddings and lm_head.
- The exported target hidden states are per-forward only and are not kept.
- **Memory problem:** the draft uses a paged KV cache that shares the target's block table. The generator asserts that both caches have equal `max_num_tokens`.
- But all 5 layers use sliding attention with a 2048 window, so draft K/V older than about 2048 positions is never read.

## Draft models
- `z-lab/Qwen3.8-27B-DFlash2`: 1.924B params, 3.85 GB bf16. That includes 128.5M of selector codebooks, kept unquantized.
- EXL3 quants: `igor255/...-EXL3-4.00bpw` (1.16 GB, v1.5.1) and `Mia-AiLab/...-5.0bpw` (1.47 GB, made with a fork).
- Our convert script can quantize it without calibration (`uncalibrated_quantize`).
- z-lab reports mean acceptance length on H200 of 4.10–5.46, against 3.74–5.02 for MTP7, and about 1.3× MTP's throughput at concurrency 1.
- Unknown: acceptance on the Swift-1.5 finetune.

## VRAM at the production 153,600-token 8-bit cache
- MTP: weights ~0.22 GB (estimate, not checked) plus ~0.3 GB KV.
- DFlash2 weights: bf16 3.85 GB, 8bpw ~2.05 GB, 6bpw ~1.6 GB, 4bpw 1.16 GB.
- DFlash2 draft KV:
  - stock: ~1.5 GB (10 KiB/token), allocated at full context size;
  - windowed ring: ~25 MiB per slot, fixed.
- A lean DFlash2 (4–5 bpw plus a ring) needs about 1.2–1.5 GB, against MTP's ~0.5 GB. It cannot match MTP, because its weights alone are about 4× larger.

## Draft quantization
- Other people's 4-bit, 8-bit and EXL3 5 bpw drafts all kept acceptance within noise of bf16. In each case the selector, convolutions and norms stayed bf16.

## Plan
1. Convert the draft at 4, 5, 6 and 8 bpw. Measure acceptance and e2e against bf16 and MTP4, with `-ndt` 4–7.
2. Add a windowed draft KV ring:
   - a separate page pool, mapping logical page → page mod R, with R ≈ 10–11 pages of 256;
   - relax the equal-size assert;
   - exclude the draft cache from the CPU tier and from defrag.
   - Open question: what to do about draft K/V for a reused prefix after a prefix-cache hit.
3. Bench: report draft VRAM at rest and at 8k/32k/128k, alongside acceptance and tok/s.
