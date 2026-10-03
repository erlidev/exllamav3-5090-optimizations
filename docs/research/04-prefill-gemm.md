# 04 — Prefill GEMM: 8-bit numerics study, and a faster accuracy-preserving FP16 path

Context: `03-ninfer-reference.md` attributes 94% of the 8k prefill gap to ninfer (3.0×) to the weight-GEMM path. ninfer
runs W8A8 FP8 (unit-scale `kind::mxf8f6f4`) and W4A4 NVFP4 GEMMs. We run per-chunk EXL3→FP16 reconstruct + an FP16 GEMM
with FP16 accumulators (`hgemm_f16acc`) at ~220 TFLOPS. The plan was option 1 of 03 (FP8 W8A8 prefill GEMM on
per-chunk FP8-reconstructed EXL3 weights). The user made accuracy a hard constraint, so the numerics came first.

**Verdict.** FP8 E4M3 activations are clearly harmful on this model (mean KL ≈ 0.05, top-1 93%, PPL +2%), whatever
the basis or scale granularity. INT8 in EXL3's Hadamard-rotated basis is 7–16× better than FP8 but still not at
parity (best single-pass format: KL 3.1e-3, top-1 98.5%). Only a two-pass (error-feedback) activation with exact
weights reaches parity, and that costs as much as the FP16 path. So no 8-bit path was built. The work went into an
accuracy-preserving FP16 GEMM instead (§4), and any INT8 path needs a user decision (§3).

## 1. Numerics study

Script: `bench/prefill_numerics.py` (`python -m bench.prefill_numerics`, ~10 min). Results:
`results/numerics/20261003T0125Z_prefill_numerics.{json,log}`.

**Method.** Every EXL3 linear on the prefill path (`LinearEXL3.reconstruct_hgemm`, rows > 144; LM head excluded) is
replaced by an exact emulation: quantize the activations and weights in the given format, dequantize, and run an FP32
GEMM (TF32 off). That is numerically what a W8A8 kernel with FP32/INT32 accumulation and scales in the epilogue
computes. Two bases:
- `o` = original basis. Weights come from the fused `reconstruct_had_slice`; the raw activations are the input. This
  is ninfer's setup.
- `r` = EXL3's rotated basis: `x·diag(suh)·H128`, `W_hat` (decoded trellis values), output `·H128·diag(svh)`. That is
  where the decode GEMV already quantizes activations to INT8.

Formats:
- Activations: per-token E4M3 (`fp8t`); E4M3 with a power-of-two scale per 32 (`fp8mx`, i.e. MXFP8); per-token INT8
  (`i8t`); INT8 per token per 128/512-K block (`i8b128`/`i8b512`); INT8 + INT8 residual pass (`i8ef`, error feedback).
- Weights: per-output-channel E4M3 (`fp8c`), MXFP8, per-channel INT8 (`i8c`), INT8 per (channel, 128-K block)
  (`i8b128`).

Two measurements:
- **(a) Per-layer output SQNR** on real activations (window 0, M = 2048), against the exact FP32-accumulate GEMM of
  the original-basis weights.
- **(b) End-to-end** on 4 windows × 2048 tokens of the bench workload (offsets 0/40k/80k/120k; 8-bit KV, as
  production). Mean/p99/max KL(ref‖variant) uses the full 248k vocabulary. Top-1 agreement and PPL are against the
  **current FP16 prefill path** (fused reconstruct + `hgemm_f16acc`).

### (a) Output SQNR, dB (mean over the 64 layers of each type; last row: mean / worst layer)

| layer type | current f16acc | o fp8t·fp8c | o fp8mx·fp8mx | o i8t·i8c | r fp8t·fp8c | r i8t·i8c | r i8b128·i8c | r i8b128·i8b128 | r i8ef·i8c | r f16·i8c | r i8t·f16 | r i8b128·f16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GDN in_proj_qkv | 74.7 | 31.7 | 31.0 | 22.9 | 31.0 | 39.2 | 42.3 | 43.7 | 44.0 | 44.0 | 41.0 | 47.1 |
| GDN in_proj_z | 75.6 | 33.1 | 31.5 | 25.3 | 31.5 | 38.9 | 43.0 | 44.6 | 44.4 | 44.4 | 40.4 | 48.8 |
| GDN out_proj | 73.2 | 30.2 | 29.9 | 26.2 | 30.2 | 36.8 | 41.3 | 42.9 | 42.9 | 42.9 | 38.0 | 46.4 |
| MLP gate | 71.1 | 31.4 | 31.2 | 30.1 | 31.2 | 40.3 | 42.3 | 43.6 | 44.1 | 44.1 | 42.6 | 46.7 |
| MLP up | 70.2 | 29.6 | 29.6 | 27.9 | 29.5 | 39.2 | 40.5 | 41.8 | 42.5 | 42.5 | 41.9 | 44.7 |
| MLP down | 72.8 | 29.7 | 29.4 | 22.0 | 29.5 | 36.7 | 40.5 | 42.3 | 42.0 | 42.0 | 38.3 | 46.0 |
| attn q | 72.1 | 34.5 | 33.3 | 27.2 | 33.2 | 41.0 | 44.7 | 46.3 | 45.9 | 45.9 | 42.7 | 50.9 |
| attn k | 70.4 | 30.0 | 29.5 | 21.6 | 29.2 | 37.5 | 40.4 | 42.1 | 41.8 | 41.8 | 39.6 | 45.8 |
| attn v | 70.5 | 30.3 | 30.2 | 20.0 | 29.7 | 38.6 | 40.6 | 42.1 | 42.3 | 42.3 | 40.9 | 45.4 |
| attn o | 73.7 | 30.8 | 30.5 | 28.2 | 30.8 | 37.4 | 41.8 | 43.3 | 43.5 | 43.5 | 38.7 | 46.6 |
| **all** | 72.5 / 69.6 | 30.9 / 27.1 | 30.5 / 27.0 | 25.6 / 7.5 | 30.5 / 26.9 | 38.6 / 32.9 | 41.6 / 37.7 | 43.1 / 39.2 | 43.3 / 39.5 | 43.3 / 39.5 | 40.4 / 34.0 | 46.6 / 42.4 |

(The rotated-basis exact GEMM `r f16·f16` is 62.4 dB from the FP16 storage of `W_hat`. That confirms the emulated
rotation matches the kernels.)

### (b) End-to-end vs the current FP16 prefill path (4 × 2048 tokens)

| variant | mean KL | p99 KL | max KL | top-1 | PPL | ΔPPL |
|---|---|---|---|---|---|---|
| **yardstick: FP16 KV cache instead of 8-bit** | **1.36e-4** | 0.0015 | 0.005 | 0.9976 | 2.7941 | −0.02% |
| exact FP32-accumulate GEMM (`o f16·f16`) | 1.39e-4 | 0.0015 | 0.006 | 0.9968 | 2.7939 | −0.02% |
| o fp8t·fp8c (ninfer-style W8A8 FP8) | 4.92e-2 | 0.54 | 2.46 | 0.9303 | 2.8493 | +1.96% |
| o fp8mx·fp8mx (MXFP8) | 5.33e-2 | 0.60 | 3.18 | 0.9259 | 2.8536 | +2.12% |
| r fp8t·fp8c | 5.11e-2 | 0.57 | 2.73 | 0.9272 | 2.8537 | +2.12% |
| r fp8mx·fp8mx | 5.02e-2 | 0.56 | 3.31 | 0.9293 | 2.8720 | +2.78% |
| o i8t·i8c | 1.80e-1 | 1.87 | 6.05 | 0.8617 | 3.0413 | +8.83% |
| r i8t·i8c | 7.86e-3 | 0.088 | 0.42 | 0.9717 | 2.8031 | +0.31% |
| r i8b512·i8c | 5.00e-3 | 0.058 | 0.40 | 0.9768 | 2.7992 | +0.17% |
| r i8b128·i8c | 4.34e-3 | 0.048 | 0.38 | 0.9764 | 2.8020 | +0.27% |
| **r i8b128·i8b128** (best single-pass W8A8) | **3.11e-3** | 0.036 | 0.18 | 0.9851 | 2.7931 | −0.05% |
| r i8ef·i8c (2-pass activation) | 3.04e-3 | 0.033 | 0.37 | 0.9799 | 2.8004 | +0.21% |
| **r i8ef·f16** (2-pass activation, exact weights) | **1.82e-4** | 0.0022 | 0.016 | 0.9962 | 2.7948 | +0.01% |
| r f16·i8c (weight-only INT8) | 3.02e-3 | 0.032 | 0.34 | 0.9792 | 2.8006 | +0.22% |
| r f16·i8b128 | 1.83e-3 | 0.022 | 0.15 | 0.9895 | 2.7893 | −0.19% |
| r i8t·f16 (activation-only INT8) | 5.00e-3 | 0.057 | 0.37 | 0.9806 | 2.7997 | +0.19% |
| r i8b128·f16 | 1.50e-3 | 0.018 | 0.069 | 0.9899 | 2.7947 | +0.01% |
| o f16·fp8c (weight-only FP8) | 2.55e-2 | 0.28 | 1.16 | 0.9515 | 2.8223 | +1.00% |
| o fp8t·f16 (activation-only FP8) | 2.36e-2 | 0.25 | 1.25 | 0.9517 | 2.8250 | +1.09% |

**Second yardstick: decode already uses INT8 activations.** `EXL3_INT8_GEMV=2` (the default; INT8 activations with
per-slice scales after the input Hadamard, exact weights) vs `=0` (FP16 GEMV) on the correctness harness's decode
positions: mean KL 1.25e-3, top-1 0.992 (128 positions, so noisy). Production decode therefore already carries about
1.2e-3 KL from INT8 activations. That is the same class as `r i8b128·f16` (1.5e-3).

Reading:
- **FP8 E4M3 is limited by its 3-bit mantissa (≈31 dB per operand).** Rotation, per-token, per-channel and MX block
  scales make no difference. Each operand alone costs ~0.024 KL. Together they cost 0.05 KL, about 360× the KV
  yardstick and 40× decode's INT8. This is not acceptable here. ninfer gets away with it on a base model and
  calibrated checkpoints, but our measurement is on our weights and activations.
- **INT8 needs the rotated basis.** Original-basis INT8 is the worst variant (outlier channels; worst layer 7.5 dB).
  In the rotated basis, activations and weights are near-Gaussian, and INT8's uniform grid beats E4M3 by 8–12 dB.
- **The weight side matters as much as the activation side.** Per-channel INT8 on `W_hat` (43 dB, 3.0e-3 KL)
  costs as much as per-token INT8 activations. The mul1 codebook decodes to an integer grid (`W_hat` = (S − 510) /
  147.7 with S ∈ [0, 1020], a 10-bit integer), so per-channel INT8 rounds away ~2 bits. Per-128-K block scales help on
  both sides.
- **Best single-pass W8A8 (`r i8b128·i8b128`): KL 3.1e-3**, 23× the FP16-KV yardstick and ~2.5× what decode's INT8
  GEMV already costs. Top-1 98.5%, PPL change within noise. It needs per-128-K block scales on both operands,
  i.e. INT32→FP32 promotion every 128 K in the mainloop (no hardware block scaling for INT8).
- **Parity needs two passes.** Exact weights plus 2-pass INT8 activations (`i8ef·f16`) reach 1.8e-4, about equal to
  the yardstick. But exact weights need two INT8 passes on the weight side too (10-bit integer → hi/lo bytes). That
  makes 3–4 INT8 GEMMs = 1.5–2 FP16-f16acc GEMMs of tensor-core time, so there is nothing to gain over FP16.

## 2. MMA issue rates on the 5090

`bench/mma_rate.cu` (register-only, 8 independent chains per warp, 8 blocks/SM, sm_120a, unthrottled at ~2.8 GHz;
×~0.82 under the 475 W cap during real GEMMs):

| MMA | T(FL)OPS |
|---|---|
| `mma.m16n8k32.s32.s8.s8.s32` (INT8) | 985 |
| `kind::mxf8f6f4.block_scale` E4M3, unit scale, f32 accumulate | 968 |
| `kind::f8f6f4` E4M3, f32 accumulate (plain) | 488 (half rate, as ninfer found) |
| `m16n8k16.f16.f16.f16.f16` (FP16 accumulate) | 483 |
| `m16n8k16.f32.f16.f16.f32` (FP32 accumulate) | 242 |

INT8 IMMA runs at full rate (2× FP16-accumulate) with no `sm_120a` requirement. So INT8 would get the same tensor-core
speedup as FP8 at 8–12 dB better accuracy. Our `hgemm_f16acc` runs at ~220 TFLOPS ≈ 55% of the clock-adjusted FP16
peak. That headroom is accuracy-free.

## 3. Decision

- **No FP8 path.** It is clearly harmful (§1), so the `sm_120a` build flag (only needed for block-scaled FP8/FP4 MMA)
  was not changed either. The driver test is on record anyway: with both `sm_120` and `sm_120a` cubins in a fatbin,
  the 5090 driver loads `sm_120a`.
- **INT8 W8A8 (`r i8b128·i8b128`) needs a user decision.** 3.1e-3 KL is not negligible against the yardsticks.
  Potential: GEMM tensor time halves, worth ≈ +70–90% prefill at 8k if a kernel reaches 60–70% of INT8 peak with the
  per-128 promotion. It would be opt-in (`EXL3_PREFILL_INT8=1`) and never default without sign-off.
- **Pursued instead: accuracy-preserving FP16 work** (§4). A faster FP16-accumulate GEMM that is **bit-identical**
  to `hgemm_f16acc` (same MMA instruction, same 32-K FP16 partial sums, same FP32 addition order; tiling does not
  change any output element's arithmetic), then the reconstruct/norm fusions.

## 4. The FP16 GEMM is at the power wall; a bit-identical TMA kernel still gains 5%

**Power, not scheduling, sets FP16 GEMM throughput here.** Sustained gate/up GEMMs (M 2048, N 17408, K 5120, random
data, 4.5 s each) all sit at the 475 W cap:

| kernel | TFLOPS / TOPS | SM clock |
|---|---|---|
| `hgemm_f16acc` (cp.async, 128×128, current) | 238 | 1.94 GHz |
| new TMA kernel, 128×256 tile | 235 | 1.77 GHz |
| new TMA kernel, 128×128 tile | 250 | 1.73 GHz |
| cuBLAS FP16 (FP32 accumulate) | 190 | 2.29 GHz |
| cuBLASLt FP8 (`_scaled_mm`) | 430 | 1.91 GHz |
| cuBLASLt INT8 (`_int_mm`) | **522** | 1.72 GHz |

A kernel that does more work per clock just runs at a lower clock. At ~1.75 GHz the FP16-accumulate peak is ~300
TFLOPS, so `hgemm_f16acc` is already at ~80% of the power-limited ceiling. Only lower-energy math moves the GEMM:
INT8 runs at 2.2× the FP16 path at the same 475 W, FP8 at 1.8×. Better FP16 kernels can win only in energy per FLOP
(fewer shared-memory/register round trips, fewer CUDA-core ops), so the upside is single-digit percent.

**`hgemm_tma.cu`** (commit `5f45df9`, sm_120 only):
- TMA bulk-tensor loads with 128B swizzle into a 3-stage full/empty mbarrier ring. One producer warp issues them;
  8 consumer warps do the MMAs, so the mainloop has no address math or `__syncthreads`.
- 128×128×64 CTA tile, 64×32 warp tiles, token-fast raster.
- The arithmetic per output element is unchanged: two chained `m16n8k16` FP16-accumulate MMAs per 32-K slice, then
  `add.rn.f32.f16` into FP32 in K order. Outputs are **bit-identical** to `hgemm_f16acc` on every model shape and
  for M = 512/1024/1500/2048, FP16 and FP32 outputs (`python -m bench.hgemm_bench`). `bench correctness --strict`
  passes, and greedy MTP outputs are identical.
- Routed from `hgemm_recon` (the reconstruct path) when rows ≥ 256 and the grid has ≥ 128 CTAs. Otherwise the old
  kernel's 128×64 tile fills the GPU better (k/v projections below M 2048).
- It follows `EXL3_HGEMM_F16ACC` (same numerics). `EXL3_HGEMM_TMA=0` disables it; `EXL3_HGEMM_TMA_CFG=n` forces one of
  7 tile configs.
- The driver API `cuTensorMapEncodeTiled` is resolved through `CudaDrv`, so there is still no libcuda link. No
  `sm_120a` is needed.
- In-model, the 128×128×64 / 3-stage config beat 128×256 (−5%), 4 consumer warps at 64×64 (−4%) and BK 32 with 4–6
  stages (−1–2%). Interleaved norm/attention kernels leave power headroom, so the per-clock gain shows up more
  in-model than in the back-to-back microbench (+2–6%).

**Results** (full suite, same build, `EXL3_HGEMM_TMA=0` vs default, run back to back;
`results/20261003T055444Z_tma-off-full.json` vs `results/20261003T055912Z_tma-on-full.json`):

| prefill tok/s | 2k | 8k | 32k | 64k | 128k |
|---|---|---|---|---|---|
| before | 3,931 | 3,761 | 3,344 | 2,934 | 2,346 |
| after | 4,239 | 3,952 | 3,490 | 3,034 | 2,394 |
| Δ (noise ±2%) | +7.8% | +5.1% | +4.4% | +3.4% | +2.1% |

Decode bs1/bs4/bs8, S=5 verify, MTP decode/acceptance and plain decode are all within ±0.1%. Greedy MTP output tokens
are identical.

**nsys, 8k prefill (4 × 2048 chunks)** vs 03's profile (`results/profiles/20261003T060411Z_prefill8k-tma_categories.json`):

| category | before ms | after ms | Δ |
|---|---|---|---|
| weight GEMMs | 1,783.9 | 1,632.5 | −151 (−8.5%; 224 → 244 effective TFLOPS) |
| weight dequant (reconstruct) | 184.0 | 186.8 | ≈ |
| attention | 104.4 | 113.8 | (+9, thermal/noise; unchanged code) |
| GDN | 58.9 | 60.4 | ≈ |
| norms / elementwise | 81.3 | 85.8 | ≈ |
| **total kernel time** | 2,215 | 2,082 | −6.0% |

ninfer is still 2.9× faster at 8k (720 ms). The GEMM path is 1,819 vs 560 ms of that gap, and under the power cap
almost all of it is the precision of the tensor-core math.

## 5. Remaining work (ranked)

1. **User decision: opt-in INT8 W8A8 prefill (`r i8b128·i8b128`).**
   - Accuracy: KL 3.1e-3, top-1 98.5%, PPL change within noise. That is ~2.5× the KL that decode's default INT8
     GEMV already costs, and 23× the FP16-KV yardstick.
   - Speed: cuBLASLt INT8 reaches 522 TOPS under the cap vs our 244 FP16, so expect ≈ +70–90% prefill at 8k.
   - Build:
     - reconstruct to INT8 in the rotated basis with a per-(channel, 128-K) scale (writes half the bytes);
     - a fused `had_r_128` + per-(token, 128-K) INT8 activation quant kernel;
     - an IMMA GEMM (this TMA kernel with `s8` MMA) that promotes INT32 → FP32 every 128 K (magic-number convert +
       FFMA by s_a·s_w);
     - an output-side Hadamard + `svh` (epilogue or `had_r_128`).
   - No `sm_120a` is needed.
2. **Reconstruct into the GEMM producer** (03 option 5): 187 ms = 9% of prefill. It saves the 2-byte/weight
   DRAM write + read per chunk. Under the power cap the trellis decode competes for energy, so the gain is uncertain
   (est. 3–6%).
3. **Norm/elementwise fusions** (86 ms vs ninfer's 13 ms per 8k): `act_mul` into the gate/up epilogue (gate+up as one
   packed GEMM), residual add into the down/o epilogue, gated RMSNorm. Est. +2–3%.
4. **Prefill attention on the 8-bit cache** (03 option 2): 114 ms at 8k, the dominant term at 128k.
5. Small: the k/v projections (N 1024) still use `hgemm_f16acc` 128×64 or a cuBLAS kernel; split-K or a fused
   q/k/v GEMM would fill the GPU.
