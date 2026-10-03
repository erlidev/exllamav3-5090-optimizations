# 03 — ninfer reference measurement (NVFP4) and where its prefill speed comes from

ninfer (https://github.com/Neroued/ninfer, **Apache-2.0**, commit `d44ab584`, 2026-09-29) measured on our server with
the official `qwen3_8_27b_nvfp4.ninfer` artifact (base Qwen3.8-27B, sha256 `74d2c571…`), next to exllamav3 (EXL3
4.5 bpw Swift 1.5, 8-bit KV). Raw data: `results/ninfer/` (summary `20261003T0105Z_ninfer_nvfp4.json`, raw
`ninfer_bench` JSON/logs/GPU telemetry in `raw/`, repro scripts in `repro/`, kernel categories in `profiles/`).
exllamav3 profile: `results/profiles/20261003T011111Z_prefill8k_c2048_*`.

**License.** ninfer is Apache-2.0 (no NOTICE file). Ideas can be reused freely. Copied code must keep the
license and copyright notice and mark modified files (Apache-2.0 §4). The artifact and its sources (Qwen,
unsloth NVFP4) are Apache-2.0 too.

## Setup
- Build: separate throwaway image `ninfer-ref:local` = `exl3opt:latest` + apt `cmake pkg-config libav*-dev
  libcurl4-openssl-dev` (`results/ninfer/repro/Dockerfile`). Source and build are in `/opt/models/ninfer/src/ninfer`.
  Release build, nvcc **13.2.51** (ninfer validated 13.1; it published with 13.4), `sm_120a` only. It built
  cleanly with no patches. The artifact's minimum runtime revision is `98dada0e`, and HEAD loads it fine.
- Tool: `build/bench/ninfer_bench`, ninfer's product benchmark. It calls `Engine::prepare_tokens` and then
  `Engine::generate` once per rep. Settings: greedy, raw output, no stop tokens, prefix reuse off, CUDA graphs on
  (decode), `--kv-dtype fp8` (= `fp8-e4m3-row256`: E4M3 with one scale per 256-element head row, Hadamard-rotated),
  3 reps after 1 warmup, median reported. Runs go through `repro/run.sh`, which refuses to start if the GPU is busy.
- Inputs are identical token ids to our bench. Prefill uses `bench/data/workload.txt` tokenized by the exllamav3
  tokenizer (`--corpus`). MTP uses the three `bench/data/prompts.json` prompts rendered with the exllamav3 chat
  template, as `-pg P,256`, so exactly 256 greedy tokens like our `mtp_*` metrics.
- **Timing boundary.** ninfer's `prefill_seconds` is host wall time of the staged prefill, synced, and includes
  the final norm, LM head and sampling of the first token. Tokenization is outside. Our `prefill_tok_s` covers
  `model.prefill` chunks only, with no LM head. The difference is about 1 ms at most, so the two are comparable.
  ninfer `pp2048` with chunk 1024 is 2 chunks. Ours is 1 chunk of 2048.
- **GPU.** Both stacks ran under the same 475 W cap (`SW power cap` throttle active for the whole time either
  was loaded). During ninfer prefill the median SM clock was 2.31 GHz (range 1.90–2.72), 50–63 °C, 475 W.
  Published ninfer numbers come from driver 617.14 / CUDA 13.4, presumably at the stock 575 W.

## 1. Measurements (median of 3; spreads in the JSON, all < 1% except pp2048 ±3%)

| Metric | ninfer NVFP4, chunk 1024 | ninfer, chunk 2048 | exllamav3 EXL3 4.5 bpw (chunk 2048) | ninfer / exl3 |
|---|---|---|---|---|
| Prefill 2k, tok/s | 12,320 | 12,524 | 3,854 | 3.2× |
| Prefill 7,680 | **11,180** (published 12,819) | 11,593 | — | |
| Prefill 8k | 11,170 | 11,599 | 3,707 | 3.0× |
| Prefill 32k | 9,584 | 9,713 | 3,313 | 2.9× |
| Prefill 128k | 5,830 (published 6,199 @130k) | 5,865 | 2,331 | 2.5× |
| Prefill 8k, **BF16 KV** | 10,947 | | | |
| Decode bs1, short ctx (no spec) | 79.3 | | 75.8 (after GEMV work; 73.2 baseline) | 1.05× |
| Decode bs1 @32k | 75.2 | | 68.5 (66.5 baseline) | 1.10× |
| Plain decode on bench prompts (256 tok) | 79.1 | | 72.0 | |
| MTP4 decode code / prose / reasoning | 226.9 / 136.2 / 207.2 | | 184.8 / 121.5 / 190.1 | |
| MTP4 acceptance code / prose / reasoning | 0.77 / 0.36 / 0.68 | | 0.68 / 0.36 / 0.71 | |
| MTP4 e2e (3×256 tok / total wall) | 178.2 | | 151.3 (~152 now) | 1.18× |
| MTP3 decode c/p/r (accept) | 204.6 (0.85) / 142.3 (0.49) / 175.7 (0.68) | | — | |
| MTP3 / MTP4 e2e, ninfer proposal head (`--lm-head-draft`) | 176.3 / **192.6** | | — | |
| **MTP round cost** (ms per verify+draft round, MTP4) | **17.9** | | **20.1** | 1.12× |
| TTFT, 74–128-token prompts (plain / MTP4) | 16.6–18.1 / 21.0–22.5 ms | | 65–99 / 67–101 ms | ~4× |

Notes:
- The published 12,819 tok/s @7,680 is 13% above our 11,180. The likely cause is the power cap (475 W vs stock),
  since prefill is power-bound; the driver/CUDA difference and the workload (NIAH chat prompt over the HTTP
  server vs our prose ids) may also contribute. The published 260k point wasn't run (max-ctx 135k here).
- ninfer chunk 2048 is +1.6–3.8% over chunk 1024 up to 32k and neutral at 128k.
- FP8 KV makes prefill *faster* than BF16 KV (11,170 vs 10,947 @8k), because attention reads 1-byte KV with FP8 QK.
- Acceptance is not comparable: different weights (base vs Swift finetune, NVFP4 vs EXL3). The fair MTP number is
  the **round cost**. ninfer's MTP4 round is a constant 17.9 ms across prompts, ours is 20.1 ms. Spread over
  ~3.7 tokens/round, MTP e2e is +18%. ninfer's `--lm-head-draft` (a vocabulary-subset draft head) adds
  another +8% e2e.
- Decode: ninfer reads ~19 GB/token (18.98 GiB resident minus the 1.3 GB FP8 embedding; includes a 1.3 GB FP8
  LM head), so 79.3 tok/s is ~1.5 TB/s (≈85% of DRAM peak). We read 14.5 GB at 75.8 tok/s (1.1 TB/s, 61%).
  Despite ~30% more weight bytes they are 5% faster. Decode is not this note's focus; see 02-gemv-m1.

## 2. Prefill kernel breakdown at 8k (nsys, same 8192 workload tokens, KV 8-bit / FP8)

ninfer: `ninfer_bench -p 8192 -r 1 --warmup 1 --profile-measured` under nsys (8 chunks of 1024).
exllamav3: `python -m bench profile --mode prefill --context 0 --steps 4 --nsys` (4 chunks of 2048, positions
0..8k). Categories come from `bench/nsys_categories.py`. Both GPUs were ~99% busy (no launch gaps), so kernel time
≈ wall time.

| Category | ninfer ms | ninfer % | exllamav3 ms | exl3 % | exl3 / ninfer |
|---|---|---|---|---|---|
| Weight GEMMs | 545.3 | 75.7 | 1,783.9 | 80.5 | 3.27× |
| Weight dequant (EXL3 → FP16 reconstruct) | — | — | 184.1 | 8.3 | — |
| Activation quant + split-K reduce | 15.2 | 2.1 | 0.8 | 0.0 | |
| **GEMM path total** | **560.4** | 77.8 | **1,968.8** | 88.9 | **3.51×** |
| Full attention (+ KV append/quant, rope, split merge) | 78.6 | 10.9 | 104.4 | 4.7 | 1.33× |
| GDN (scan, prepare, conv1d, gating proj) | 68.3 | 9.5 | 58.9 | 2.7 | 0.86× |
| Norms / elementwise (rmsnorm, gated norm, act_mul, adds) | 13.1 | 1.8 | 81.3 | 3.7 | 6.2× |
| Other | 0.0 | 0.0 | 1.6 | 0.1 | |
| **Total kernel time** | **720.5** (11,227 tok/s) | | **2,215.0** (3,659 tok/s) | | **3.07×** |

**The GEMM path is 94% of the gap** (1,408 of 1,495 ms). Attention adds 26 ms and norm/elementwise 68 ms. GDN is
already slightly cheaper in exllamav3. The scan itself is a tie (FLA chunk-64 Triton: 46.1 ms; ninfer chunk-16
CUDA: 46.2 ms). ninfer's category also holds its fused BF16 a/b gating GEMM (7.5 ms) and a slower conv1d
(14.7 vs 12.4 ms).

### GEMM throughput (8,192 tokens = 398.95 TFLOP of projection math, 48.7 GFLOP/token)

| | Shape (N×K), tokens/call | Kernel | µs/call | TFLOPS |
|---|---|---|---|---|
| ninfer | MLP gate+up 34816×5120 (NVFP4, layers 0–55), T=1024 | `nvfp4_a4_tma_kernel` 256×128×128, 3 stages, SwiGLU epilogue | 393 | **928** |
| ninfer | MLP down 5120×17408 (NVFP4) | `nvfp4_a4_tma_kernel`, residual-add epilogue | 183 | **997** |
| ninfer | GDN qkvz 16384×5120 (FP8) | `fp8_a8_tma_mma_kernel` 128 tok×256 rows×128 K, 2 stages | 327 | 525 |
| ninfer | attn q/gate/k/v 14336×5120 (FP8) | same | 298 | 504 |
| ninfer | GDN out / attn o 5120×6144 (FP8) | same, residual-add epilogue | 109 | 591 |
| ninfer | MLP gate+up / down, layers 56–63 (FP8) | same, split-K tail | 707 / 336 | 516 / 544 |
| ninfer | **all GEMMs** | | | **732** |
| exl3 | MLP gate / up 17408×5120, T=2048 | `f16acc::gemm_kernel` 128×128×64, 2 stages | 1,620 | 225 |
| exl3 | down 5120×17408 + o-projs 5120×6144 | same | 1,128 | 218 |
| exl3 | GDN qkv 10240×5120 / z 6144×5120 | same | 972 / 585 | 221 / 220 |
| exl3 | attn q+gate 12288×5120 / k,v 1024×5120 | same | 1,205 / 113 | 214 / 190 |
| exl3 | **all GEMMs** (incl. reconstruct) | | | **224** (203) |

Peak references, dense, at boost clock: FP16 with FP16 accumulate ~419 TFLOPS (FP32 accumulate is half rate on
GeForce); FP8 block-scaled (`kind::mxf8f6f4`, FP32 accumulate) ~838; NVFP4 (`kind::mxf4nvf4`) ~1,676. Our runs are
power-capped at ~2.3 GHz. Utilization: exl3 HGEMM ~53%, ninfer FP8 ~63%, ninfer FP4 ~57%. **ninfer's speed comes
from lower-precision tensor-core math (2× from FP8, 4× from FP4), not from better kernels at equal precision.**
Its kernels are comparably efficient against their own peaks. It also never materializes a dequantized weight.

### Long context (fit `t(L) = a·L + b·L²` to the measured prefill times)
- ninfer: a = 84 µs/token (GEMM + per-token work), b = 0.667 ns/token² (attention). At 128k the quadratic term is
  51% of the time.
- exllamav3: a = 259 µs/token, b = 1.30 ns/token². At 128k it is 40% of the time.
- So ninfer's linear part is 3.1× cheaper and its attention 1.9× cheaper. The fits reproduce the 32k points within 1.5%.

## 3. ninfer prefill techniques (where to look)

All paths below are relative to the ninfer repo root, at `d44ab584`.

**Op sequence per layer (prefill, T = chunk).** `src/models/qwen3_5/execution/text.cpp`: `attn_mix`, `gdn_mix`,
`mlp_tail`. FFN is in `execution/ffn.cpp` and is 2 GEMMs: `ops::linear_swiglu` (gate+up packed into one weight,
SwiGLU in the epilogue, BF16 out) and `ops::linear_add` (down, residual add in the epilogue, written in place
into the residual). The attention/GDN output projections are also `linear_add`. The attention input projection
is one fused q/gate/k/v GEMM (`ops::attn_input_proj`, N=14336). The GDN input projection is one q/k/v/z GEMM
(`ops::gdn_input_proj`, N=16384), followed by `causal_conv1d_silu_split`. RMSNorm and the GDN a/b gating projection
are fused (`gdn_norm_gating_proj`, BF16 MMA, `src/ops/gdn_gating_proj/bf16/`). There is about 1,100 kernels per
1,024-token chunk, launched eagerly (no prefill CUDA graph; the GPU is 98.7% busy anyway).

**NVFP4 W4A4 GEMM** (MLP of layers 0–55, 62% of the GEMM FLOPs).
- Kernel: `src/ops/linear/nvfp4/nvfp4_a4_tma.cuh` → `nvfp4_a4_tma_kernel`. Schedule:
  `Nvfp4A4TmaMmaSchedule<256,3,1>` (`nvfp4_schedule.cuh`), tile 256 tokens × 128 weight rows × K 128, 3 stages,
  1 CTA/SM, 88 KB smem.
- Warp specialization: 1 producer warpgroup (128 threads, `setmaxnreg.dec 40`; only thread 0 issues) and
  8 consumer warps (4 along tokens × 2 along rows, `setmaxnreg.inc 232`).
- **TMA** (`cp.async.bulk.tensor.2d` with mbarrier `complete_tx`) loads activation codes, weight codes (64B swizzle),
  activation scales (tile-contiguous layout, so one wide request per 2 K-tiles) and weight scales into full/empty
  mbarrier ring buffers.
- MMA: `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
  (`src/ops/common/mma.cuh: mma_nvfp4_e4m3`). Fragments come from `ldmatrix` with an XOR swizzle; the E4M3 scales
  are per 16 K-elements for both operands.
- Rasterization is token-fast (`nvfp4_tma_raster_blocks`), so CTAs sharing a weight tile run together and the
  weight matrix is read once per wave.
- Epilogues: `src/ops/linear_swiglu/token_major_mma_epilogue.cuh` (gate and up rows are interleaved per CTA, "paired
  rows", so SwiGLU is computed in-tile) and `LinearResidualAddEpilogue`. Output is staged through smem as BF16 for
  128-bit stores.
- Activation quantization is a separate kernel before each GEMM: `nvfp4_a4_quantize.cuh`, `nvfp4_a4_quantize_kernel`,
  one thread per 16-element group. Per-group E4M3 scale = absmax·divisor/6, where `input_scale_divisor` is a
  **static per-tensor** activation scale from the NVFP4 checkpoint (`weight.input_scale_divisor`). Output is E2M1
  codes plus a tiled scale plane. Cost: 7.6 ms per 8k (1%).
- Routing (`nvfp4_linear_swiglu_plan.cpp`, `nvfp4_linear_add_plan.cpp`): T=1 uses a GEMV; T≤4/16 uses A16
  small-T kernels (weights dequantized, BF16 activations); T≥256 uses the TMA A4 path.

**FP8 W8A8 GEMM** (attention/GDN projections, MLP of layers 56–63, LM head; 38% of the GEMM FLOPs).
- Kernel: `src/ops/linear/fp8/fp8_a8_tma_mma.cuh` → `fp8_a8_tma_mma_kernel`. Bulk schedule
  `Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128,256,128,2,4,2,1>,170,4,8>` (`fp8_schedule.cuh`; per-shape choice
  in `src/ops/linear/fp8/shapes/n*_k*.cu`): 128 tokens × 256 rows × K 128, 2 stages, 1 producer warp + 8 consumer
  warps, TMA with 128B swizzle, token-fast raster.
- "Split only an underfilled final wave": the last partial wave of CTAs is split-K over ≤4 parts, sized for 170
  SMs, with a small reduce kernel.
- **Key trick** (`mma.cuh: mma_fp8_e4m3`): plain `mma ... e4m3.e4m3.f32` runs at half rate on GeForce, so they issue
  `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` with
  the unit scale `0x7F`. That gives full-rate FP8 with FP32 accumulation and needs no operand repacking.
- Scales are per-row FP32 (BF16 stored) for weights and per-token FP32 for activations, applied in the epilogue
  (`fp8_a8_mma_common.cuh`).
- Activation quantization: `src/ops/linear/fp8/fp8_a8.cu` → `fp8_a8_quantize_kernel`, one CTA per token,
  dynamic absmax/448, E4M3 with SATFINITE. 5.3 ms per 8k.
- Below T=17 the A16 path (weights decoded in-kernel, BF16 activations) is used.

**GDN chunked scan** (`src/ops/linear_attention/gated_delta_net/chunked/`).
- **Chunk size 16** (`launch.h: kChunkSize`).
- `prepare.cu: prepare_kernel` is parallel over (chunk, value head). It L2-normalizes q/k, takes a cumsum of g,
  builds the 16×16 `(I+L)^-1 diag(beta)` solve and the masked `exp(G_i-G_j)·QKᵀ` with BF16 MMA, and writes compact
  per-chunk packets (QkChunk 8 KB, ControlChunk 2.3 KB).
- `recurrence.cu: chunk_recurrence_kernel<DV>` is one CTA per (value head, value-column tile of 16/32/64; chosen by
  `value_tile()` for 170 SMs). It walks all chunks sequentially, keeping the FP32 state `Sᵀ[128×DV]` **in MMA
  accumulator registers**. Each chunk does a TF32 MMA for the K·S prediction, a BF16 MMA for Q·S, a TF32 MMA for
  the 16×16 solve, and a BF16 MMA for the state update.
- The next 2 chunk packets are double-buffered with `cp.async`.
- prepare + recurrence = 46.2 ms per 8k (recurrence 102 µs per layer per 1,024 chunk). That ties FLA's chunk-64
  path that we use (`chunk_gated_delta_rule_fwd_kernel_h` + `chunk_fwd_kernel_o` + kkt/solve/w_u + l2norm/cumsum
  = 46.1 ms per 8k). **Nothing to copy for speed.** The in-register state design is still interesting for
  fusing the scan with neighbouring ops.

**Prefill attention with FP8 KV** (`src/ops/softmax_attention/common/mxfp8_tiled_mma.cuh: mxfp8_kv_tiled_mma_kernel`;
schedule `Fp8KvTiledMmaSchedule<128,64,255>`; routing in `dense/causal_cache/fp8/plan.cpp`, with width > 80 →
Tiled).
- Tile: 128 query rows per CTA (8 warps × 16 rows), 64-key tiles, head dim 256, KV split into ≤8 partitions to
  fill 170 SMs (`mxfp8_tiled_partition`), then `causal_tiled_merge_kernel`.
- Attention runs **from the paged FP8 cache** (append first, `kv_cache_append_full_fp8_kernel`). K/V are stored
  Hadamard-rotated (D=256) with one FP16 scale per row.
- In-kernel, Q is Hadamard-rotated and quantized to FP8 per row. **QKᵀ uses the same unit-scale `mxf8f6f4` FP8
  MMA** (full rate, FP32 accumulate) with the Q/K scales applied to the scores. V is dequantized to FP16 in smem and
  PV runs as FP16 MMA (FP32 accumulate). KV loads use `cp.async`.

**What they don't do.** No thread-block clusters or TMA multicast, no persistent/stream-K GEMM (just the split
wave tail), no prefill CUDA graphs. Prefill chunk is 1,024 by default (`--prefill-chunk`, a multiple of 128).

## 4. What is transferable to exllamav3 with EXL3 weights

Today exllamav3 prefill (rows > 144, `modules/quant/exl3.py: reconstruct_hgemm`) **reconstructs every weight
matrix to FP16 on every chunk** (`reconstruct_had_kernel`, Hadamards folded in for rows ≥ 1024: 184 ms per 8k,
8.3%). It then runs `f16acc::gemm_kernel` (FP16 MMA with FP16 accumulators flushed to FP32 every 32 K;
`exllamav3_ext/hgemm_f16acc.cu`) at ~220 TFLOPS. A resident second copy of the weights in FP8/NVFP4 doesn't fit
in 32 GB. The options, ranked by expected prefill gain at 8k (current 3.7k tok/s, 2,215 ms per 8k):

1. **FP8 W8A8 prefill GEMM on EXL3 weights reconstructed per chunk to FP8.** Expected **~1.8–2.0× (≈6.5–7.5k
   tok/s at 8k, ≈1.45× at 128k).**
   - Reconstruct to E4M3 instead of FP16. Use a per-row scale, or better, real per-32-K UE8M0 block scales:
     `scale_vec::1X` takes them at no cost. That halves the reconstruct write traffic.
   - Quantize activations per token (ninfer `fp8_a8_quantize_kernel`; fusable with RMSNorm or `had_r_128`).
   - Run a TMA + warp-specialized FP8 GEMM using ninfer's unit-scale `kind::mxf8f6f4` MMA.
   - At ninfer's measured 500–590 TFLOPS: GEMM ≈ 750 ms, reconstruct + quant ≈ 50–100 ms per 8k, vs 1,968 ms today.
   - Needs the `sm_120a` build target, gated by device (`major == 12`). The GEMM kernel is new (~ninfer
     `fp8_a8_tma_mma.cuh`, with Apache attribution if code is copied).
   - Numerics change, so the correctness gate must report KL. ninfer runs 38% of its GEMM FLOPs W8A8 and
     still gets good eval scores. Rotated-basis activations (the non-fused path) are friendlier to per-token FP8 than the original
     basis. An output-side Hadamard can be fused into the epilogue (CTA tiles span ≥128 aligned output rows).
2. **Prefill attention: FP8 (or INT8) QKᵀ directly on the 8-bit cache, plus split-KV for occupancy.** Expected
   ~1.6–1.9× on the attention term:
   - ≈ +2–4% at 8k;
   - ≈ +20% at 128k today, ≈ +35% once (1) lands, since attention is then ~60% of 128k time.
   ninfer's quadratic term is 1.9× smaller than ours. Our `_paged_attn_prefill_kernel` + `dequant_cache_paged`
   dequantizes to FP16. With our int8 cache, `mma.sync m16n8k32 s8.s8.s32` IMMA for QKᵀ with per-row Q
   quantization is exact-accumulate and full rate. Use FP16-accumulate PV or block-scaled FP8 PV.
3. **GEMM epilogue fusions** (SwiGLU into gate/up as one packed N=2·17408 GEMM; residual add into down/o-proj).
   Plus a faster gated RMSNorm (ours 18 ms vs ninfer's fused ~4 ms per 8k). Expected ~50 ms per 8k: +2% now,
   ≈ +5% after (1). This is cheap to build into whatever kernel (1) produces.
4. **Optional lossy NVFP4 (W4A4) mode for the MLP**: requantize EXL3 tiles to NVFP4 per chunk, and quantize
   activations to E2M1 with per-16 E4M3 scales. ninfer needs a calibrated static per-tensor activation scale; we'd
   need calibration or a dynamic per-token second level. MLP is 70% of the FLOPs, so on top of (1) it is ≈ +25–30%
   (≈9–10k tok/s at 8k). But it double-quantizes (EXL3 → NVFP4) and adds A4 error. This should be opt-in only,
   after a KL/PPL study. The user rejected low-quality formats, so it is ranked last among the GEMM options.
5. **On-the-fly tile dequant (EXL3 trellis → FP8 in the GEMM producer warps, no materialization).** It saves the
   reconstruct pass (≈50–100 ms per 8k after (1), ~5–8%) and its temp buffer. But each weight tile is decoded once
   per 256-token tile (8× per 2,048 chunk), and trellis decode is ALU-heavy. Worth it only if (1)'s reconstruct
   stays significant. Note that W4A8 through `kind::f8f6f4` runs at the FP8 rate, so it gives no extra speed.

Not worth copying: their GDN scan (a tie with ours), prefill CUDA graphs (both stacks are ~99% busy in prefill), and
chunk 1024 (ninfer itself is 2–4% faster at 2048). A cheap experiment: our chunk 4096 should amortize the per-chunk
reconstruct (8.3% → ~4%) at the cost of activation memory.

For decode/MTP (not the focus here): ninfer's MTP round is 12% cheaper and its plain decode reaches ~85% of DRAM
bandwidth vs our 61%. Its short-prompt TTFT is ~4× lower (17 vs 65 ms; our short prompts take the EXL3 GEMM path
plus generator overhead). The draft proposal head (`--lm-head-draft`, a vocabulary-subset LM head for draft tokens)
is worth +8% MTP e2e for them. Our draft LM head is 10% of MTP GPU time (01-baseline-profile).
