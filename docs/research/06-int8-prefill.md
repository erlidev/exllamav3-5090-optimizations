# 06 — INT8 W8A8 prefill on sm_120: format, kernels, partial quantization

Context: `04` §1 found INT8 in EXL3's rotated basis with per-128-K block scales on both operands
(`r i8b128·i8b128`) to be the best single-pass 8-bit format (KL 3.1e-3 vs the FP16 path). Under the 475 W cap,
cuBLASLt INT8 ran at 2.1× our FP16 GEMM. The user accepted that accuracy cost. They asked for a single-pass INT8
prefill path, **default on for sm_120** (`EXL3_PREFILL_INT8=0` disables), with decode and small M unchanged, plus an
experiment with partial activation quantization (sensitive parts kept at FP16) as a **configurable policy**.

**Result.**

| prefill tok/s (ABAB, paired) | 2k | 8k | 32k | 128k |
|---|---|---|---|---|
| FP16 (`EXL3_PREFILL_INT8=0`) | 4,136 | 4,005 | 3,557 | 2,418 |
| all-INT8 (default) | 6,410 (+55.0%) | 6,101 (+52.3%) | 5,128 (+44.2%) | 3,074 (+27.2%) |
| policy `l9` (6 most sensitive layers FP16, 9.4% of FLOPs) | 6,102 (+47.4%) | 5,815 (+45.1%) | 4,917 (+38.2%) | 2,995 (+23.9%) |
| policy `l19` (12 layers FP16, 18.8% of FLOPs) | 5,796 (+40.1%) | 5,541 (+38.3%) | 4,720 (+32.7%) | — |

Accuracy: 4 × 2048-token windows vs the FP16 path; real kernels measured, emulator predicted.

| policy | mean KL measured / predicted | top-1 | ΔPPL |
|---|---|---|---|
| all-INT8 | 3.01e-3 / 3.03e-3 | 0.984 | +0.12% |
| `l5` | 2.71e-3 / 2.62e-3 | 0.986 | +0.28% |
| `l9` | 2.27e-3 / 2.18e-3 | 0.987 | +0.24% |
| `l19` | 1.61e-3 / 1.60e-3 | 0.989 | +0.16% |
| `l30` | 1.35e-3 / 1.34e-3 | 0.989 | +0.14% |

The INT8 GEMM runs at 460–477 TOPS at the model shapes under the cap. For comparison, cuBLASLt INT8 without block
scales runs at 497–539 and the FP16 TMA kernel at 236–245. Decode, verify, MTP and short prompts are untouched:
`correctness --strict` stays bit-exact against the FP16 reference.

## 1. Format (emulator, `bench/int8_study.py`)

The emulation is the same as `04` (quantize → dequantize → FP32 GEMM, TF32 off) with a per-linear policy, run on the
same 4 × 2048 windows with the 8-bit KV cache. Results are in `results/numerics/20261003T105931Z_int8_study.{json,log}`.

**Half-rotated weight basis (`h`).** In `04`'s `r` basis the GEMM output is still rotated and needs a 128-point
Hadamard across N plus `svh` in the epilogue. A Hadamard across N spans 128 output columns, i.e. several warps, and it
breaks the gate/up-paired SwiGLU tile. The `h` basis keeps the activations exactly as in `r` (`x·suh → H128` along K)
but quantizes `W_h = W_hat·H128·diag(svh)`, so the N side is un-rotated. The GEMM output is then already in the
original basis, `svh` folds into the per-channel weight scales, and the epilogue is only the block scales plus the
existing hooks. Accuracy is the same as `r` (W_h columns are Gaussian mixtures like W_hat's):

| all-INT8 format (act · weight) | mean KL | p99 KL | max KL | top-1 | ΔPPL |
|---|---|---|---|---|---|
| r i8b128 · i8b128 (`04`'s best) | 3.11e-3 | 0.036 | 0.18 | 0.9851 | −0.05% |
| **h i8b128 · i8b128 (built)** | **3.03e-3** | 0.033 | 0.21 | 0.9865 | +0.22% |
| h i8b64 · i8b128 | 2.98e-3 | 0.033 | 0.70 | 0.9866 | +0.15% |
| h i8b128 · i8b64 | 2.80e-3 | 0.032 | 0.12 | 0.9858 | +0.29% |
| h i8b64 · i8b64 | 2.61e-3 | 0.030 | 0.13 | 0.9849 | +0.20% |
| h i8b32 · i8b128 | 2.65e-3 | 0.030 | 0.13 | 0.9865 | +0.25% |
| h i8b128 · i8c (per-channel weights) | 4.63e-3 | 0.051 | 0.33 | 0.9784 | +0.02% |
| h f16 · i8b128 (weight-only) | 1.79e-3 | 0.020 | 0.09 | 0.9891 | +0.15% |
| h i8b128 · f16 (activation-only) | 1.51e-3 | 0.018 | 0.09 | 0.9891 | −0.00% |

Finer blocks help only modestly: 64-K blocks on both sides give −14% KL, at 2× the promotion work in the GEMM
mainloop, where promotion is already 12% of GEMM time (§2). Not built.

**LLM.int8()-style outlier channels** (top-k input channels by |x| per chunk kept in FP16, with exact x and W rows;
rest INT8 i8b128):

| | k = 0 | 32 | 128 | 512 |
|---|---|---|---|---|
| original basis | 9.30e-3 | 5.26e-3 | 4.59e-3 | 3.61e-3 |
| half-rotated basis | 3.03e-3 | 2.91e-3 | 2.80e-3 | 2.53e-3 |
| original basis, per-token / per-channel scales (classic LLM.int8) | | | 3.50e-2 | |

In the original basis the outliers matter a lot (−61% at k = 512). After the rotation they are mostly gone:
k = 128 (2.5% of K in FP16) saves 8%, and k = 512 (10%) saves 17%. That is less than keeping 10% of the FLOPs in FP16
by layer (−25%, §4), and it would need a gather plus an extra FP16 GEMM per projection. Not built.

## 2. Kernels

**`igemm_tma.cu`**: `C = Σ_kb sa[kb,m] · sw[kb,n] · Σ_{k∈kb} xq[m,k]·wq[n,k]`, with
`mma.sync.m16n8k32.s32.s8.s8.s32` (full rate on GeForce, no `sm_120a` needed).
- TMA loads use a 128B swizzle into a 3-stage full/empty mbarrier ring. The CTA tile is 128 × 128 × 128 (one stage =
  one scale block), 8 warps with 64 × 32 warp tiles, token-fast raster.
- An int8 m16n8k32 A/B fragment has the same 8 × 16-byte matrix layout as the fp16 m16n8k16 one. So the fragments
  load with plain `ldmatrix.x4`, B stored as [N, K] (K contiguous).
- **Exact block sums, cheap promotion.** Each 128-K block accumulates in int32 (|Σ| ≤ 128·127² < 2²²). The block's
  first MMA starts from the bit pattern of 1.5·2²³ instead of 0, so `as_float(acc) = 2²³·1.5 + Σ` exactly. Promotion
  is then `t = fma(as_float(acc), sa, −1.5·2²³·sa)` and `C += t·sw`: two FFMAs per element per block, no I2F. The
  rounding of `1.5·2²³·sa` perturbs Σ by at most 0.5 units, far below the INT8 rounding.
- **No producer warp.** A dedicated TMA warp makes 9 warps, i.e. 3 warps on one SM sub-partition, which caps registers
  at 168 per thread. The int32 block partials plus fp32 totals of a 64 × 32 warp tile (128 registers) then spill
  (96–208 B of stack). With 8 warps the cap is 255 (228–248 used, no spills). Thread 0 refills each stage one
  iteration late, after its own MMAs, when every warp has normally released it already.
- Epilogues are the shared `gemm_epilogue.cuh` hooks: fp16 / fp32 store, fp32 residual add (bit-identical to the
  F32 epilogue plus a torch add), and SwiGLU. Gate and up have different `suh`, so a fused SwiGLU tile needs two
  activation operands (`DUAL_A`). That variant is bit-identical to two INT8 GEMMs + `silu_mul`, but slower (332–348
  TOPS, 50% more L2→SMEM bytes per MAC, 2–4 stages) than two plain GEMMs (460). The model therefore runs gate and up
  as two GEMMs + `silu_mul`; `EXL3_IGEMM_SWIGLU=1` enables the fused one.
- Correctness (`bench.igemm_test`): every model shape, M = 256/1500/2048/4096, max relative error vs the FP32
  dequantized reference ≤ 8e-6. The fp16 output equals half(fp32 output), the residual add is exact, and SwiGLU is
  bit-identical.

Sustained TOPS, M = 2048, under the 475 W cap (`bench.igemm_test --sustain 2`):

| shape (N × K) | INT8 igemm | cuBLASLt INT8 (`_int_mm`, no scales) | FP16 TMA (current FP16 path) |
|---|---|---|---|
| gate/up 17408 × 5120 | **460** (1.82 GHz) | 509 (1.67 GHz) | 245 |
| down 5120 × 17408 | **477** | 534–539 | 236–239 |
| GDN qkv 10240 × 5120 | **458** | 497–503 | 241–245 |

What limits it:
- With the scale loads and the promotion removed (wrong results, timing only), the same mainloop reaches 499 / 515
  TOPS, which is cuBLAS level. The block scales cost ~12% with 3-op promotion and ~8% with 2-op.
- Promoting each fragment just before its first MMA of the next block, instead of in a burst at the block end, was
  slower (415). The FP work landed on the MMA issue path.
- BK = 64 with 6 stages: 360. Dual-A BK = 128 with 2 stages: 316. 32 × 64 warp tiles: same as 64 × 32.

**`int8_quant_act`**: one warp per (token, 128-K block) computes `x·suh` in fp32, a 128-point Hadamard (in-register
plus 5 shuffle stages, natural Sylvester order as `had_r_128`), absmax, then INT8 and an fp32 scale. Cost: 25 µs per
2048 × 5120 (1.3 TB/s), 40 ms per 8k prefill (3%).

**`reconstruct_int8h`**: trellis → `W_h` → INT8 per (column, 128-K block), written as [N, K]. It shares the tile
load/dequant with `reconstruct_had_tile`; that code was factored into `rh_load_dequant`, and the FP16 path is still
bit-identical (`chunk_numerics --against` a build from before the change). The N-side transform uses exactly the fp16
row phase of `reconstruct_had_tile`, applied in place. A column absmax goes through shared atomics, then the tile is
quantized in place and stored transposed as 128-byte columns. A first version with two fp32 transform passes cost
272 ms per 8k (more than the FP16 reconstruct's 190 ms). The fp16 single-pass version costs 178 ms. Rounding `W_h` to
fp16 first is ~40× below the INT8 error; kernel vs emulation SQNR is identical to 0.1 dB.

**nsys, 8k prefill** (`results/profiles/20261003T112237Z_prefill8k-int8b_categories.json`, before the 2-FFMA promotion):

| category | FP16 (05) ms | INT8 ms |
|---|---|---|
| weight GEMMs | 1,655 | 887 (450 TOPS effective) |
| weight reconstruct | 190 | 178 |
| activation quant | — | 40 |
| attention | 116 | 103 |
| GDN | 61 | 59 |
| norms / elementwise | 52 | 73 (`act_mul` back: 25 ms) |
| **total** | 2,077 | 1,341 |

## 3. Integration and policy

- `LinearEXL3.reconstruct_hgemm`: rows ≥ 1024 and `int8_eligible` take the INT8 path: `_int8_operands` (activation
  quant + INT8 reconstruct per chunk) and then `igemm_tma`. If the kernel does not cover a shape it falls through to
  FP16. `forward_swiglu` runs INT8 gate/up as two GEMMs + `silu_mul`, and also handles mixed policies (one side FP16).
  Decode (M ≤ 144, GEMV kernels) and 145–1023-row reconstruct GEMMs are unchanged.
- `exllamav3/modules/quant/exl3_int8.py` holds the switch and the policy:
  - `EXL3_PREFILL_INT8`: unset or 1 = on, only on compute capability 12.x; other GPUs keep the FP16 path. 0 = off.
  - `EXL3_PREFILL_INT8_FP16`: comma-separated regexes on module keys that stay FP16. Unset means `DEFAULT_FP16`, which
    is empty (all INT8).
  - `EXL3_PREFILL_INT8_POLICY=<file.json>`: `{"fp16": [regex, ...]}`, e.g. a policy file written by the study.
  - `set_enabled()` / `set_fp16_patterns()` toggle at runtime for one-process A/B. Decisions are evaluated per call,
    so nothing goes stale.
- Policy files from the layer-greedy study (§4): `results/numerics/20261003T113616Z_int8_policy_l{5,9,19,30}.json`.
  Each holds key-prefix regexes for the measured layers; nothing about this model lives in code.
- Bench: every result's `env` records all `EXL3_*` variables plus `prefill_int8` (effective on/off, keep-list).
  `prefill_ab` lines carry it as `int8`.
- VRAM: unchanged. Peak allocation in the 128k bench is 19.17 GB with and without INT8: the INT8 weight buffer is
  half the FP16 one, and the activation operands are small.
- No ninfer code was used. The GEMM follows our own `hgemm_tma.cu` structure, so no NOTICE entry is needed.

## 4. Partial quantization (mixed precision)

**Per-linear sensitivity does not work on this model.** The study measured KL when only one linear is INT8 (400
linears, 2 calibration windows). Every instance costs 6–13e-5 whatever its size: k_proj (0.3% of FLOPs) costs as
much as gate_proj (23%). The single-instance KLs sum to 2.8e-2, 12× the all-INT8 KL (2.4e-3 on those windows).
This is a floor: the exact FP32-accumulate GEMM (72 dB SQNR) and the FP16-KV-cache yardstick both already cost
~1.4e-4 (`04`). The floor is not the 8-bit cache either: with an FP16 KV cache (`CACHE16=1`,
`results/numerics/20261003T112646Z_int8_study*`) single instances still cost 5–6e-5. Any perturbation, however
small, costs some KL, so ranking linears by their single-instance KL ranks by noise. The resulting greedy curve
was poor: keeping 30% of the FLOPs in FP16 cut KL by only 23%.

**Per layer type** (only that type INT8; the floor sits under every row):

| type (FLOP share) | i8b128·i8b128 | i8b64·i8b64 | i8b64·i8b128 |
|---|---|---|---|
| MLP gate (23.4%) | 8.2e-4 | 7.1e-4 | 7.6e-4 |
| MLP up (23.4%) | 7.6e-4 | 6.9e-4 | 7.1e-4 |
| MLP down (23.4%) | 8.0e-4 | 7.5e-4 | 7.7e-4 |
| GDN in_proj_qkv (10.3%) | 4.3e-4 | 4.1e-4 | 4.3e-4 |
| GDN in_proj_z (6.2%) | 4.2e-4 | 3.9e-4 | 4.2e-4 |
| GDN out_proj (6.2%) | 4.1e-4 | 3.6e-4 | 4.0e-4 |
| attn q (4.1%) / o (2.1%) / k, v (0.3% each) | 2.1e-4 / 2.1e-4 / 1.7e-4, 1.9e-4 | ≈ −5% | ≈ −2% |

After subtracting the ~1.5e-4 floor, the type KLs are roughly proportional to FLOP share. No layer type is a cheap
sensitive outlier, and finer blocks for one type buy ≤ 13% of that type's KL. Rule "down_proj FP16" (23% of FLOPs)
gives 2.37e-3 (−22%). Rules "o/out_proj FP16" and "first+last 2 layers FP16" give −1 to −12%.

**Per decoder layer** (whole layer INT8, 6 linears, 2 calibration windows): there is clear structure above the floor.
Layers 33–44 cost 1.4–2.0e-4 each (peak at layer 36), layers 0–32 cost 1.0–1.4e-4, and layers 51–63 only 0.2–0.6e-4.
The FP16-cache run ranks the same layers on top (36, 35, 37, 38, 40, 41, 34). **Layer greedy:** rank layers by KL
per FLOP on the calibration windows, keep the top ones in FP16, and evaluate on all 4 windows. Windows 80k/120k are
held out from the ranking.

| policy | FP16 FLOPs | layers in FP16 | KL (calib / held-out / all) | real kernels: KL, top-1, ΔPPL | 8k tok/s (Δ vs FP16) |
|---|---|---|---|---|---|
| all-INT8 | 0% | — | 2.39e-3 / 3.67e-3 / 3.03e-3 | 3.01e-3, 0.984, +0.12% | 6,101 (+52.3%) |
| `l5` | 4.7% | 36, 35, 37 | 2.06e-3 / 3.17e-3 / 2.62e-3 | 2.71e-3, 0.986, +0.28% | ~5,950 (est.) |
| `l9` | 9.4% | + 38, 34, 39 | 1.71e-3 / 2.64e-3 / 2.18e-3 | 2.27e-3, 0.987, +0.24% | 5,815 (+45.1%) |
| `l19` | 18.8% | + 33, 40, 44, 43, 42, 41 | 1.22e-3 / 1.99e-3 / 1.60e-3 | 1.61e-3, 0.989, +0.16% | 5,541 (+38.3%) |
| `l30` | 29.7% | + 0, 32, 7, 31, 27, 28, 45 | 1.04e-3 / 1.64e-3 / 1.34e-3 | 1.35e-3, 0.989, +0.14% | ~5,250 (est.) |

The held-out windows improve by the same fraction as the calibration windows (−28% at `l9`, −46% at `l19`), so the
ranking generalizes across text positions. The tradeoff is close to linear: about −5% KL per −1% prefill speed up to
`l19`. The tail improves faster than the mean: max KL goes 0.34 → 0.13 (`l9`) → 0.07 (`l19`).

**Recommendation.**
- Code default: all-INT8 (`DEFAULT_FP16` empty). It needs no per-model data, and its KL is the 3.0e-3 the user
  accepted.
- For this production model: `EXL3_PREFILL_INT8_POLICY=results/numerics/20261003T113616Z_int8_policy_l9.json`. It
  costs ~5% of the INT8 speedup (+45% instead of +52% at 8k) for −25% mean KL, −27% p99 and 2.6× lower max KL.
- `l19` is the high-fidelity option: +38% at 8k, KL 1.6e-3, which is close to decode's existing INT8-GEMV cost
  (1.25e-3).
- For another model, produce the ranking and the policy files with
  `EXP=layer,glayer python -m bench.int8_study` (~6 min).

## 5. Validation

- **Real kernels vs emulator** (`bench.int8_eval`, `results/numerics/20261003T114722Z_int8_eval_policies.json`): every
  policy is within 0.03–0.09e-3 of the prediction. Per layer, kernel vs emulation relative RMS is ≤ 3e-3 (fp16
  `W_h`, tie rounding), with identical SQNR.
- **`chunk_numerics --int8-ab`** (the ≥1024-row path, FP16 vs INT8 prefill of a long context in one process):
  - 256-token FP16 tail after an 8k / 16k INT8 prefill: mean KL 3.1e-4 / 3.7e-4, top-1 99.2% / 99.6%. Only the
    context (KV cache and GDN state) differs; the tail's own projections run FP16 (256 rows).
  - 2048-token tail (its projections INT8 too) after 8k: mean KL **3.01e-3**, top-1 98.4%, matching the emulator's
    3.03e-3.
  - Both are deterministic (INT8 repeats are bit-exact).
- **`correctness --strict`**: PASS, bit-exact logits and identical generations. The harness's 512-row prefill,
  decode and verify never reach the INT8 path, so the stored FP16 reference keeps working as the strict gate for
  other work. The INT8 expectation check is `chunk_numerics --int8-ab` (fails above mean KL 6e-3 or below top-1 0.97).
- **Greedy MTP after long prompts** (`bench.int8_gen`): 4 prompts (4k and 16k tokens of workload text plus an
  instruction), 256 tokens each, FP16 vs INT8 prefill: 2 of 4 are identical, and the other two diverge at token 97
  and 119 (continuing fluently). MTP acceptance is within 0.01 (0.410/0.403, 0.615/0.615, 0.486/0.477, 0.512/0.503).
  TTFT at 16k drops from 4.3–5.3 s to 2.9 s; the 4k FP16 TTFTs include first-use warmup.
- **Decode / verify / MTP speed** (full suite, `EXL3_PREFILL_INT8=0` vs default): all neutral
  (`results/20261003T120315Z_fp16-full.json` vs `results/20261003T120738Z_int8-full.json`). Decode bs1 is +0.05..+0.12%,
  S=5 verify +0.1..+0.3%, bs4/bs8 +0.1..+0.2%, MTP decode +0.2..+0.4% with identical acceptance, plain decode ±0.1%.
  Greedy MTP outputs on the bench prompts are identical (short prompts never reach INT8). Full-suite prefill:
  4,311 → 6,840 / 4,015 → 6,158 / 3,536 → 5,098 / 3,068 → 4,193 / 2,413 → 3,068 tok/s at 2k / 8k / 32k / 64k / 128k
  (+58.7 / +53.4 / +44.2 / +36.7 / +27.1%).
- **Chunk size under INT8**: ABAB 3 rounds (`results/prefill_ab/int8_chunk_ab.jsonl`): chunk 4096 vs
  2048 is +5.1% at 8k (6,384 vs 6,068), +4.4% at 32k, −0.3% at 128k, with +0.04 GB peak. That is slightly more than
  under FP16 (+4.6 / +4.1 / −0.6%), because the per-chunk reconstruct is now a larger share. Numerics, 16k context:
  KL 2.7e-4 / max 5.8e-3 / top-1 99.6% vs chunk 2048, the same class as under FP16 (1.3e-4). Still a production
  `chunk_size` decision for the user.
- **Residual add in the down/o epilogue, re-tested on INT8** (31bd4cd wiring + an `igemm` epi-2 branch, ABAB 3
  rounds, `results/prefill_ab/int8_resid_ab.jsonl`): −0.4 / −0.3 / −0.4% at 2k / 8k / 32k, consistently slightly
  worse. Not kept. Unlike the FP16 version, this branch has no residual L2 prefetch, which was worth +0.5% there.

## 6. Next steps

1. Share the activation quantization between sibling projections (gate/up, q/k/v, GDN qkv/z). Rotate them in one
   sibling's basis and fold `H·diag(suh_i/suh_0)·H` into the other weights at reconstruct time. That gives one A
   operand, so a single-A fused SwiGLU tile (back to ~460 TOPS, `act_mul` gone: ~25 ms + ~15 ms of activation quant
   per 8k, ~3%). Needs an emulation run first: it changes the weight basis.
2. GEMM: the block scales cost ~8% (with 2-op promotion). Options: load scales via TMA into the stage, or stagger
   promotion across warps.
3. Reconstruct (13% of INT8 prefill): chunk 4096 halves it per token (+5% at 8k, §5); or cache the INT8 weights of a
   prefill's layers across its chunks when VRAM allows.
4. Prefill attention on the 8-bit cache (`03` option 2) is now a bigger share: 103 ms of 1,341 per 8k, dominant at
   128k (+27% there vs +52% at 8k).
