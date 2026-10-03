# 05 — Prefill fusions, narrow projections and chunk size (accuracy-preserving)

Context: after the TMA FP16 GEMM (`04` §4, 5f45df9), 8k prefill is ~3.95–4.05k tok/s vs ninfer's ~11.2k (475 W cap).
The FP16 GEMM is at the power wall, so this round looked for work and memory traffic to remove, without touching
numerics: `04` §5 items 2/3/5 plus a chunk-size re-check. Item "reconstruct into the GEMM producer" was descoped
mid-task (the user approved the INT8 W8A8 prefill path; its agent does reconstruct-in-GEMM in INT8 form) — the
analysis that was done before descoping is in §5.

All A/B numbers are paired deltas from alternating processes (`bench/prefill_ab.sh`, `bench/ab_summary.py`;
logs in `results/prefill_ab/`). In-model bit-exactness of long-chunk prefill is checked with
`bench/chunk_numerics.py` (`--save`/`--against`, 8k and 16k contexts, 2048-token chunks), since the
correctness harness's prefill segment has only 512 rows and never reaches the fused (≥ 1024-row) path.

## 1. Results

| prefill tok/s (full suite) | 2k | 8k | 32k | 64k | 128k |
|---|---|---|---|---|---|
| TMA GEMM (`results/20261003T055912Z_tma-on-full.json`) | 4,239 | 3,952 | 3,490 | 3,034 | 2,394 |
| + SwiGLU epilogue + gated-norm rows (`results/20261003T064627Z_fusions-full.json`) | 4,312 | 4,043 | 3,557 | 3,082 | 2,420 |
| Δ (run-to-run noise ±2%) | +1.7% | +2.3% | +1.9% | +1.6% | +1.1% |

Paired ABAB (3 rounds, `results/prefill_ab/final_ab.jsonl`), same build, env toggles:

| change | 2k | 8k | 32k | verdict |
|---|---|---|---|---|
| both (vs `EXL3_PREFILL_EPI=0 EXL3_GNORM_ROWS=1`) | +1.7% [+1.4, +1.8] | +1.4% [+1.3, +1.5] | +1.4% [+1.2, +1.4] | |
| SwiGLU epilogue alone | +0.9% [+0.7, +0.9] | +1.0% [+0.4, +1.2] | +1.0% [+0.4, +1.1] | **kept** (71f5b72) |
| gated-norm rows on top of SwiGLU | +0.85% [+0.5, +0.95] | +0.4% [+0.3, +0.9] | +0.4% [+0.2, +0.8] | **kept** (949c18a), at the noise floor |
| gated-norm rows alone | +0.1% | 0.0% | 0.0% | (non-additive under the cap) |
| residual-add epilogue (4 rounds, `resid_ab.jsonl`) | +0.3% [0.0, +0.5] | +0.2% [−0.1, +0.3] | +0.2% [−0.3, +0.2] | neutral, **reverted** (31bd4cd / 63247f1) |
| … without its L2 prefetch | −0.1% | −0.2% | −0.2% | |

Correctness: `bench correctness --strict` PASS (bit-exact logits, identical generations); long-chunk prefill logits
bit-identical with the fusions on vs off at 8k and 16k; full suite decode bs1/bs4/bs8, S=5 verify, MTP and plain
decode within ±0.15%, greedy MTP outputs identical.

**nsys, 8k prefill (4 × 2048)** (`results/profiles/20261003T065055Z_prefill8k-fusions_categories.json`):

| category | 03 (f16acc) | 04 (TMA) | 05 (fusions) |
|---|---|---|---|
| weight GEMMs | 1,783.9 | 1,632.5 | 1,655.3 |
| weight dequant (reconstruct) | 184.0 | 186.8 | 190.2 |
| attention | 104.4 | 113.8 | 116.0 |
| GDN | 58.9 | 60.4 | 61.2 |
| norms / elementwise | 81.3 | 85.8 | **52.1** (act_mul −22, gated norm 19.9 → 7.9) |
| **total kernel time** | 2,215 | 2,082 | 2,077 |

The elementwise category lost 34 ms, but the GEMMs got 23 ms slower: memory-bound kernels used to give the card
power headroom that the following GEMMs ran on. Under the 475 W cap a memory-bound millisecond saved is worth
roughly a third of a millisecond of throughput; the paired A/B (+1.4%) is the real number.

## 2. SwiGLU in the GEMM epilogue (kept)

- `gemm_epilogue.cuh`: post-accumulate hooks on m16n8 C-fragment column pairs (`epi_store_pair<EPI>` for F16 / F32 /
  F32_ADD; `swiglu_stage_put/get` + `swiglu_pair` for SwiGLU). Any GEMM whose consumer warps hold m16n8 fragments
  as fp32 values (fp16 `m16n8k16`, int8 `m16n8k32` after scaling) can reuse them.
- `hgemm_tma.cu`: `gemm_kernel<Cfg, EPI>`; for `EPI_SWIGLU` the producer loads B box 0 from the gate weight and box 1
  from the up weight (two tensor maps, same columns), so the 128×128 CTA tile holds 64 gate + 64 up columns. Gate
  warps stage `half(acc)` through the idle stage ring (consumer-only named barrier), up warps compute
  `silu(g)·u` with exactly `act_mul_kernel_h`'s half2 ops (incl. `act_limit` clamps) and write `[M, N]` fp16.
  Bit-identical to two fp16 GEMMs + `silu_mul` (every model shape, M = 256/1500/2048/4096, act_limit 0 and 8:
  `python -m bench.epilogue_test`).
- Entry point `ext.hgemm_tma_epi(a, b, b2, c, epi, act_limit) -> bool` (false = not covered, caller runs the
  unfused ops). Model side: `LinearEXL3.epi_eligible(rows)` (fused original-basis reconstruct path, rows ≥ 1024,
  one whole-matrix slice), `Linear.epi_inner()` (no LoRA/scales/softcap/padding/capture/override),
  `LinearEXL3.forward_swiglu(up, x, act_limit)`, used by `GatedMLP._swiglu_fused` for `silu` MLPs.
- Saves the act_mul kernel (22 ms per 8k) and the fp16 g/u round trip (2 × 71 MB written + read per layer per chunk).
  Peak transient VRAM +178 MB (both reconstructed weights live at once).
- Toggles: `EXL3_PREFILL_EPI=0` (all fused prefill epilogues), `EXL3_HGEMM_TMA_SWIGLU=0`; sm_120 only (TMA kernel gate).

## 3. Residual add in the down / o-projection epilogue (neutral → reverted, hook kept)

`EPI_F32_ADD`: `C += acc` in fp32 = bit-identical to `x += y`. Wiring: the decoder block offers its residual as
`params["resid_epi"]` to the attention/GDN output projection (`Linear.forward_resid_epi`) and calls
`GatedMLP.forward_residual` for the MLP; plain `rms_norm` on the updated residual is bit-identical to
`rms_norm_res_in` (same kernel template and launch, the sum is the same fp32 value). It removes the float add
(12.5 ms per 8k) and halves `rms_norm_res_in`'s traffic. In-model: −0.3% without, +0.2% with a bulk L2 prefetch of the
residual tile issued by the producer 8 k-tiles before the end (the epilogue load is otherwise exposed: 1 CTA/SM).
Neutral, so the model wiring was committed and reverted (31bd4cd, 63247f1); the kernel hook stays
(`hgemm_tma_epi(..., epi=2)`, tested by `epilogue_test`). Worth re-testing once GEMMs are ~2× faster (INT8): then
the elementwise share of prefill doubles.

## 4. Gated RMSNorm (kept)

`gated_rms_norm_kernel<32>` (GDN output norm, dim 128) ran one 32-thread block per row: 98k blocks per chunk,
~1 TB/s. Packing 8 rows (one per warp) per 256-thread block keeps each row's arithmetic identical (same per-lane
columns, same shuffle reduction), bit-identical; 19.9 → 7.9 ms per 8k. Only for rows ≥ 4096 (decode shapes keep the
old launch); `EXL3_GNORM_ROWS=1` restores it. Not device-specific.

## 5. Not built

**Narrow k/v projections (N = 1024).** At M = 2048 they run on the TMA kernel with 128 CTAs (75% of 170 SMs), but
at 224 TFLOPS (96 µs, 128 calls = 12.3 ms per 8k) vs 246 for the full-wave gate/up GEMMs — the idle SMs give the
active ones clock headroom. Upper bound for split-K or a fused q/k/v GEMM: ~1.2 ms per 8k (0.06%). Skipped.

**Reconstruct into the GEMM producer (descoped).** Analysis done before descoping: `reconstruct_had_kernel` is
self-contained per 128×128 tile (decode + both 128-point Hadamards + sign vectors), so a producer can reproduce the
exact FP16 weight values and keep the bit-identical MMA order. But each weight tile would be rebuilt once per
128-token M tile, 16× per 2048 chunk (8× with 256-token tiles), and the fused-Hadamard tile costs ~12–15 ALU
instructions per weight (~50% of the MMA issue time per M tile at BM 128). Under the power cap that ALU energy
replaces the DRAM write/read it saves several times over; not viable in the original basis without cross-CTA
sharing (clusters/DSMEM). The rotated-basis variant (decode only, Hadamards on activations) is not bit-identical
(different FP16 rounding, est. KL ~1e-4). Hand-off to the INT8 work.

## 6. Chunk size

ABAB, prefill-only (`results/prefill_ab/chunk.jsonl` before the fusions, `chunk2_ab.jsonl` after):

| chunk | 8k | 32k | 128k | peak alloc (bench) |
|---|---|---|---|---|
| 1024 | −11.9% | −11.1% | −7.2% | −0.09 GB |
| 2048 (production) | 3,962 | 3,505 | 2,401 | 19.17 GB |
| 4096 | +4.0% [+3.5, +4.5] | +3.5% [+3.1, +4.0] | −0.7% [−1.1, −0.4] | +0.04 GB |
| 4096, after fusions (vs 4,001 / 3,536 / 2,411) | +4.6% [+4.2, +5.0] | +4.1% [+3.8, +4.4] | −0.6% [−0.8, −0.5] | +0.04 GB |

Chunk 4096 halves the per-chunk reconstruct (9% of prefill) and is worth +4–4.6% up to 32k (slightly more after the fusions), neutral at 128k
(attention dominates). VRAM cost in the bench is negligible (transient activations; the reconstruct buffer does not
depend on the chunk). Numerics: **not bit-identical** — 16k context, 256-token tail: mean KL 1.3e-4, max 2.3e-3,
top-1 100% (`chunk_numerics`). That is the size of the 8-bit-vs-FP16 KV yardstick (1.36e-4): the current chunk's
K/V are attended in FP16 before being quantized into the cache (`dequant_cache_paged` + `quant_cache_paged` per
chunk), so the chunk size changes which keys are seen unquantized. Not a quality regression, but a production config
change (TabbyAPI `chunk_size`) → user decision. 1024 (ninfer's default) is clearly worse for us (reconstruct ×2).

## 7. Remaining ideas (ranked, accuracy-preserving)

1. Chunk 4096 in production (+4–4.6% ≤ 32k, −0.6% at 128k; user decision, see §6).
2. Residual epilogue re-test after the INT8 GEMM lands (hook ready; currently neutral).
3. Prefill attention on the 8-bit cache (03 option 2): 116 ms per 8k, dominant at 128k.
4. GDN-side copies: bf16 transpose/convert copies (5.9 ms) + DtoD state copies (~2.7 ms) per 8k, ~0.4%.
5. Fusing `rms_norm` (input norm, 6.8 ms) into the previous layer's epilogue: < 0.3%.
