# 21 — Apples to apples: turboderp's 4.00 bpw EXL3 vs ninfer NVFP4 (upstream / ours / ninfer, same session)

Measurement only; no exllamav3 code changed. Question (HANDOFF 7b): how fast is this fork against ninfer when both run
the **same base model** (official Qwen3.8-27B) at a similar size class, rather than our Swift-1.5 4.50 bpw production
model? Model: turboderp's official EXL3 quant, branch `SC_4.00bpw_H5_V6` (self-calibrated 4.00 bpw, 5-bit head, 6-bit
vision tower; the vision tower is never loaded). It **has an MTP head** (`mtp_bits: 4`, 39 `mtp.*` tensors, 0.31 GiB),
used as the MTP draft exactly like Swift's. Host path `/opt/models/exl3opt/Qwen3.8-27B-exl3-SC_4.00bpw_H5_V6`
(`/drafts/...` in `exl3opt-drafts`).

## Result

Median tok/s, RTX 5090 at 475 W, 2026-10-06 09:00–10:22 UTC, one batch (`bench/a2a_batch.sh`). Ours = main `401fe8c`
(all defaults: INT8 prefill, G = 4, qattn v2, grouped INT8 GEMMs, replay, forward graph). Upstream = pristine v1.5.4
(`results/scratch/up154`, own extension build). ninfer `d44ab584`, `qwen3_8_27b_nvfp4.ninfer`. The Swift column is
the current main on the production model from HANDOFF (prefill: r20 ABAB; the rest: `baseline_v154.json`; 17–20 changed
only prefill and the quick suite after 20 was neutral elsewhere).

| Metric | Upstream v1.5.4, 4.00 bpw | **Ours, 4.00 bpw** | Ours, Swift 4.50 bpw | ninfer NVFP4 | ninfer / ours 4.00 |
|---|---|---|---|---|---|
| Prefill 2k | 3,777 | **6,709** (+78%) | 6,661 | 12,529 | **1.87×** [1.80, 1.87] |
| Prefill 8k | 3,680 | **7,039** (+91%) | 6,997 | 11,379 | **1.62×** [1.57, 1.62] |
| Prefill 32k | 3,301 | **5,906** (+79%) | 5,877 | 9,528 | **1.61×** [1.56, 1.61] |
| Prefill 128k | 2,321 | **3,568** (+54%) | 3,553 | 5,805 | **1.63×** [1.59, 1.63] |
| Decode bs1, ctx 0 | 76.5 | **85.0** | 78.6 | 79.3 | 0.93× |
| Decode bs1, 32k | 71.4 | **80.1** | 74.3 | 75.1 | 0.94× |
| Decode bs1, 128k | 60.0 | **69.3** | 64.9 | 65.8 | 0.95× |
| Verify S=5 @32k (fwd/s) | 55.9 | **71.1** | 67.3 | — | |
| MTP4 e2e, 12 prompts × 512 (τ) | 166.1 (3.25) | **191.5** (3.27) | 184.1 (3.29) | 180.5 (3.27) | 0.94× |
| MTP3 e2e (ninfer's documented draft length) (τ) | 161.5 (2.96) | **185.7** (2.97) | — | 173.0 (3.02) | 0.93× |
| ninfer's recommended MTP3 + `--lm-head-draft` (τ) | — | — | — | 183.7 (2.96) | 0.96× vs our MTP4 |
| MTP5 e2e (τ) | 165.2 (3.42) | **188.8** (3.43) | 184.8 (3.52) | — | |
| MTP4 decode after a 32k prompt (τ) | 125.8 (2.76) | **159.0** (2.78) | 148.8 (2.72) | 152.5 (2.87) | 0.96× |
| MTP3 decode after a 32k prompt (τ) | 134.1 (2.66) | **159.5** (2.62) | — | 143.8 (2.61); `--lm-head-draft` 156.2 | 0.90× |
| Plain e2e, 12 × 512 | 75.3 | **83.5** | 77.2 | 78.9 | 0.94× |
| Resident weights, target + draft (GiB) | 12.42 + 0.31 | 12.42 + 0.31 | 13.73 + 0.31 | 19.40 (all, incl. FP8 embedding, LM head, MTP) | |
| Device peak, 153,600-token cache + MTP, 32k prompt (GiB, nvidia-smi) | 20.6 | **20.3** | — | 25.6 | |
| Draft-side VRAM MTP4 (GiB) | 1.19 | **0.632** | 0.632 | — | |

ninfer / ours ratios for prefill are the paired per-round medians [min, max] over 3 rounds. For everything else they
are ratios of medians: all decode-side spreads are < 0.2%, and ninfer's second block (`b2`, 50 min later) reproduced
block 1 within 0.01%.

**Reading.**
- **Prefill:** ninfer leads by 1.61–1.63× from 8k to 128k and by 1.87× at 2k. That is the same gap as on Swift 4.50
  (19: 1.63–1.89× per chunk). The 4.00 bpw model prefills only 0.8–1.2% faster than Swift 4.50: a same-session paired
  check, `prefill_40_vs_45.jsonl`, 2 rounds, gave 6,799 / 7,179 / 6,025 / 3,622 vs 6,743 / 7,092 / 5,950 / 3,590.
  Prefill is compute-bound on INT8 MMAs, so bpw barely matters (only the trellis read in the rebuild shrinks). The 19
  decomposition holds unchanged: ~52 ms per chunk is ninfer's FP4 MLP, the rest is 8-bit implementation (attention,
  glue, GEMM efficiency).
- **Decode, MTP and plain generation:** at equal model and context, **ours is 4–7% faster than ninfer at every decode-side
  metric** (11% for MTP3 at 32k). Plain decode is 85.0 vs 79.3 at ctx 0 (ninfer reads 19.4 GiB of weights per token against our ~12.4 GiB;
  ninfer reaches higher DRAM efficiency, ≈ 1.5 vs ≈ 1.1 TB/s, but moves 55% more bytes). MTP4 e2e is 191.5 vs 180.5 at
  identical acceptance (τ 3.268 vs 3.265; per-prompt τ also tracks closely). Ours stays ahead after a 32k prompt (159.0
  vs 152.5), even though ninfer accepts more there (τ 2.87 vs 2.78). ninfer's own best configuration (MTP3 + its
  vocabulary-subset proposal head) reaches 183.7 / 156.2, still below our plain-head MTP4 (191.5 / 159.0). Our best
  draft length on this model is MTP4 (MTP5 188.8, MTP3 185.7), as on Swift.
- **vs upstream on the same model:** prefill +78% / +91% / +79% / +54%, decode +11% / +12% / +15%, MTP4 e2e +15.3%,
  MTP4 @32k +26%, plain +10.9%. This matches the Swift re-baseline (+75…91% prefill, +9.5…13.5% decode, +15.3% MTP4).
- **VRAM:** at the production config (153,600 tokens, MTP) the 4.00 bpw EXL3 stack peaks at 20.3 GiB against ninfer's
  25.6 GiB. EXL3 keeps the embedding table in host memory; ninfer keeps a 1.3 GB FP8 copy on the GPU. Both KV caches are
  ~35 KB per token (ours 4.98 GiB, ninfer 5.39 GB payload at 153,600 tokens).

## Quality context (not measured here)

No bf16 Qwen3.8-27B is on the host, so there is no KL/PPL run. turboderp's model card (main branch,
`qbsg_kld_vram` / `qbsg_ppl_vram` charts; self-generated in-domain trace, 19,016 input + 45,930 output tokens, vs the HF
bf16 model) gives:

| Quant | weight size excl. embeddings (GiB) | mean KL vs bf16 | PPL (bf16 1.3333) |
|---|---|---|---|
| EXL3 SC 4.00 bpw H5 (this model) | ~12.2 | **0.0062** | 1.3424 |
| EXL3 plain 4.00 bpw | ~12.3 | 0.0082 | 1.3440 |
| NVFP4 (unsloth) | ~17.8 | **0.0092** | 1.3458 |
| FP8 (Qwen) | ~25.1 | 0.0022 | 1.3355 |

Caveats:
- The NVFP4 point is unsloth's checkpoint in turboderp's harness. ninfer's artifact uses unsloth's NVFP4 weights for
  the MLPs of layers 0–55 only, row-scaled FP8 elsewhere, and also quantizes **activations** to FP4/FP8 (W4A4 / W8A8).
  turboderp's chart does not capture that activation error; our emulation (19 §4) puts W4A4 MLPs alone at KL ≈ 0.37
  against an FP16-activation path.
- Our stack adds INT8 prefill activations: KL 3e-3 against our own FP16 prefill path (06/20). This applies to prompt
  ingestion only; decode and verify are weight-only.
- So at ~30% less weight memory, the EXL3 4.00 bpw model is at least as close to bf16 as NVFP4 by the card's numbers.

## Method and the differences that remain

- **Same inputs.** `bench.ninfer_corpus` writes ninfer `--corpus` files from the 4.00 bpw model's own tokenizer and
  chat template (`results/a2a/corpus/`). The workload ids are identical to the ids used in 03/19, and `spec_code` is
  identical to the old `prompt_code`.
  - Prefill: the first N workload tokens, as separate prefills from position 0 (ours `prefill_ab --separate`, 2 reps;
    ninfer `-p 2048,8192,32768,131072 -r 2 --warmup 1`).
  - e2e: the 12 `bench spec` prompts. ninfer `-pg P,511` gives exactly 512 output tokens including the prefill's
    first token, as our 512 new tokens do, with 3 reps + 1 warmup. ninfer e2e = 12 × 512 / Σ(prefill + decode)
    seconds per rep. Ours = 12 × 512 / Σ wall per rep (includes Generator construction and host loop, so it is slightly
    stricter on us).
  - 32k: the same 4 prompts (32k workload excerpt + one of 4 instructions, 32,791–32,798 tokens), 384 outputs each,
    pooled decode rate.
  - Decode: ninfer `tg128` / `pp32768+tg128` / `pp131072+tg128`. Ours: forward-level decode, 64 steps through the
    Generator's paged path at that KV depth.
- **Alternation.** Three prefill rounds rotated the order (ours/up/ninfer, up/ninfer/ours, ninfer/ours/up), one process
  each. Start temperatures were 34–67 °C. Ours ran round 1 cold (34 °C) and was +3.5–3.8% there, so the medians come from
  rounds 2–3 conditions. After that: ours full suite → ninfer block 1 → upstream full suite → ours / upstream
  `bench spec` MTP3 at the production cache → ninfer block 2 (drift check: identical within 0.01%). GPU idle before
  every step. Both stacks sat at the 475 W cap under load (`smi_*.csv`, 1 Hz).
- **KV cache (unavoidable difference).** Ours is the EXL3 8-bit cache (`8,8`: int8 per 32-element group,
  Hadamard-rotated). ninfer is `fp8-e4m3-row256` (E4M3, one scale per 256-element head row, Hadamard-rotated). Both are
  1 byte per element plus scales, ~35 KB per token, and they are each stack's production 8-bit format. ninfer's
  attention runs an FP8 QK MMA on it, ours two int8 IMMAs (19 §4).
- **Chunk.** 2048 for both (`--prefill-chunk 2048`; ninfer's default is 1024, which is 2–4% slower for it, 03).
- **Draft.** Both use the model's own MTP head with greedy verification: ours 4-bit EXL3, ninfer's artifact its own
  MTP weights. ninfer documents `--spec mtp --draft-tokens 3 --lm-head-draft` as its recommended setting. Both MTP3
  variants were measured. `--lm-head-draft` is a truncated-vocabulary proposal head, the item the user deferred for us
  (13 #2).
- **Cache size per row.**
  - ninfer runs all spec runs at `--max-ctx 153600` (= our production cache), and decode / prefill at 135,168.
  - Our MTP4/MTP5 and decode numbers come from the full suite (132,096-token cache, 8 recurrent slots, history 5).
  - Our MTP3 rows come from `bench spec` at the production cache (153,600 tokens, 1 slot); its device peak is the VRAM row.
- **Weights differ by design.** EXL3 4.00 bpw trellis (weight-only, 12.4 GiB) vs ninfer's mixed NVFP4 / FP8 (W4A4 /
  W8A8, 19.4 GiB). This is the "same model class" the user asked for, not the same numerics. See the quality section.
- Timing boundaries as in 03 (ninfer prefill includes the LM head and first sample, ≈ 1 ms).

## Files

- `results/a2a/`: `prefill_ab.jsonl` (ours / upstream PREFILL lines + pointers to ninfer `prefill_r*.json`),
  `ninfer/*.json|log` (raw `ninfer_bench` reports), `corpus/` (token ids + manifest), `summary.json`
  (`bench/a2a_summary.py`), `prefill_40_vs_45.jsonl`, logs, `events.log`, `smi_*.csv`.
- `results/20261006T091659Z_a2a4_ours_full.json`, `results/20261006T095000Z_a2a4_upstream_full.json` (full suites);
  `results/spec/20261006T100415Z_a2a4_ours_mtp3.json`, `results/spec/20261006T100638Z_a2a4_upstream_mtp3.json`.
- Harness: `EXL3OPT_MODEL` (existing; now documented), `bench/ninfer_corpus.py`, `bench/a2a_batch.sh` (host-side
  batch), `bench/a2a_summary.py`. The `ninfer-ref:local` image had disappeared again and was rebuilt from
  `/opt/models/ninfer/src/refimg/Dockerfile` (binary unchanged).
