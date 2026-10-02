# 01 — Baseline profile (upstream v1.5.3, unmodified)

Facts and numbers only; analysis and hypotheses come in later notes.
Setup: RTX 5090 @ 475 W limit, torch 2.11.0+cu130, nvcc 13.2, `TORCH_CUDA_ARCH_LIST=12.0`, cudaMallocAsync,
model Swift-1.5-Qwen3.8-27B 4.50 bpw (layers 4.515 bpw, head 5.0 bpw), 8-bit K/V cache, chunk 2048, MTP draft 4.
Sources: `results/baseline.json` (quick), `results/20261002T181329Z_baseline_full.json` (full),
`results/profiles/20261002T180759Z_decode_ctx512.json`, `results/profiles/20261002T180814Z_mtp_ctx512.json`,
`results/profiles/20261002T181849Z_decode_ctx512_nsys_*.csv`, `results/kernels/20261002T180941Z_kernels.json`.

## Throughput baseline
| Metric | ctx 0 | 4k | 32k | 64k | 128k |
|---|---|---|---|---|---|
| decode bs1, tok/s (`model.forward`) | 73.3 | 71.8 | 66.6 | 61.6 | 53.8 |
| S=5 verify forward, fwd/s | 62.2 | 60.5 | 51.0 | – | 33.1 |
| bs4 decode, tok/s | 253.9 | 243.4 | | | |
| bs8 decode, tok/s | 476.2 | 442.0 | | | |

| Prefill (tok/s, cumulative from 0) | 2k | 8k | 32k | 64k | 128k |
|---|---|---|---|---|---|
| | 3,853 | 3,739 | 3,354 | 2,910 | 2,331 |

End-to-end Generator, greedy, 256 new tokens: MTP draft 4 → code 185.4 / prose 121.9 / reasoning 190.7 tok/s
(acceptance 0.678 / 0.360 / 0.705), all prompts 151.8 tok/s e2e, TTFT 66–101 ms (74–128-token prompts).
Without draft (full suite): 72.0 tok/s decode, 70.4 tok/s e2e → MTP is ×2.15 e2e on this prompt mix.

## Roofline comparison (bs 1 decode)
- Weight bytes actually read per token: `get_storage_info()` gives 13.54 GiB (= 14.54 GB) for all Linear layers +
  LM head (the 16 GB in 00 was an overestimate) → DRAM roofline at 1792 GB/s ≈ **123 tok/s**
  (≈ 8.1 ms/token). The 00-research estimate was ~110 tok/s.
- Measured **73.3 tok/s** at ctx 0 = **60%** of the 123 tok/s roofline (67% of the 110 tok/s estimate).
  Effective weight-stream bandwidth ≈ 14.54 GB × 73.3 = **1.07 TB/s** (60% of peak).
- Under the profiler: 14.19 ms/token wall, of which GPU busy 13.25 ms (93.4%), GPU idle 0.94 ms/token.
  So most of the gap is **inside the kernels** (GEMV efficiency), not launch overhead/idle.

## Profile: bs1 decode, context 512 (20 steps, torch.profiler)
- 72.5 tok/s unprofiled, 70.5 profiled.
- **953 kernels/token**, 24 distinct kernels; per step 128 `cudaGraphLaunch` + 195 `cudaLaunchKernel` (323 launch
  API calls), 42 `cudaGraphExecKernelNodeSetParams`, 263 `cudaMallocAsync` + 263 `cudaFreeAsync`, 3 D2H memcpy,
  3 stream syncs.
- GPU idle 0.94 ms/token: 923 gaps < 5 µs per token (0.67 ms total), plus ~0.06 ms (5–20 µs), 0.05 ms
  (20–100 µs) and 0.11 ms (≥ 100 µs) per token.
- Kernel time by class: EXL3 GEMV 76.7%, EXL3 GEMM/mGEMM (fused multi-output, M=1) 10.0%, GDN (recurrent rule,
  conv1d, gated norm, ba-gemv, fused op) 6.3%, attention (paged decode split+combine, rope, KV quant) 2.9%,
  other (rms_norm, adds, act_mul) 4.2%.

| # | Kernel (decode, M=1) | % GPU | calls/token | avg µs |
|---|---|---|---|---|
| 1 | `exl3_gemv_int8_sq_kernel<5,1,true,…>` (K=5) | 25.9 | 125 | 27.5 |
| 2 | `exl3_gemv_int8_sq_kernel<5,1,false,…>` (K=5, incl. LM head ~495 µs) | 21.6 | 59 | 48.5 |
| 3 | `exl3_gemv_int8_sq_kernel<4,1,false,…>` (K=4) | 19.2 | 82 | 31.0 |
| 4 | `exl3_gemv_int8_sq_kernel<4,1,true,…>` (K=4) | 9.1 | 47 | 25.7 |
| 5 | `exl3_mgemm_kernel<4,…,256,4,3>` | 6.0 | 21 | 38.0 |
| 6 | `gdn_ba_gemv_kernel` | 2.4 | 48 | 6.6 |
| 7 | `exl3_mgemm_kernel<6,…,128,4,3>` | 2.3 | 16 | 19.3 |
| 8 | `cuda_recurrent_gated_delta_rule_kernel_128` | 1.7 | 48 | 4.8 |

nsys (`--cuda-graph-trace=node`) gives the same ranking and per-kernel averages.

## Profile: MTP generation (code prompt, ctx ≈ 600, 20 rounds)
- 203.4 tok/s unprofiled at this point of the generation; 167.6 under the profiler (profiler overhead is larger
  here, so use relative numbers). 3.5 tokens/round, 20.9 ms/round profiled.
- **1064 kernels/round = 304 kernels/token**, 40 distinct kernels; per round 137 graph launches + 249 kernel
  launches, 338 `cudaGraphExecKernelNodeSetParams`, 341 malloc/free async pairs, 32 D2H memcpy, 17 stream syncs.
- GPU busy 90.6%; idle 0.56 ms/token (≈ 1.96 ms/round): < 5 µs gaps 0.76 ms, 5–20 µs 0.35 ms, 20–100 µs
  0.54 ms (17 gaps), ≥ 100 µs 0.27 ms (2 gaps) per round, i.e. more mid-size host-induced gaps than plain decode.
- Kernel time by class: EXL3 GEMM/mGEMM (M=5 verify) 65.4%, EXL3 GEMV (draft head + its LM head) 18.7%, GDN 7.2%,
  attention 3.2%, other 3.3%.
- LM head: draft uses a full 248k-vocab GEMV per draft token (4 × 495 µs = 2.0 ms/round, 10.5% of GPU time),
  verify LM head M=5 ≈ 500 µs/round (2.6%).

| # | Kernel (MTP round) | % GPU | calls/round | avg µs |
|---|---|---|---|---|
| 1 | `exl3_gemm_kernel<4,…,32,256,4,3>` (verify, K=4) | 15.3 | 82 | 35.2 |
| 2 | `exl3_gemm_kernel<5,false,true,…,256,4,3>` (K=5) | 14.1 | 53 | 50.2 |
| 3 | `exl3_gemm_kernel<5,false,false,…,256,4,3>` (K=5) | 12.9 | 58 | 42.1 |
| 4 | `exl3_gemv_int8_sq_kernel<5,1,…>` (draft LM head) | 10.5 | 4 | 495.2 |
| 5 | `exl3_gemm_kernel<5,…,32,128,4,3>` | 8.7 | 72 | 22.8 |
| 6 | `exl3_gemv_kernel<4,true,2,1,0,…>` (MTP layer) | 5.2 | 26 | 37.7 |
| 7 | `cuda_recurrent_gated_delta_rule_kernel_128<true,…>` | 4.6 | 48 | 18.3 |

## Kernel microbench (single layers, L2 flushed before each call)
Per-call time and effective weight bandwidth (`python -m bench kernels`):

| Layer (in×out, K bits) | M=1 | M=5 | M=16 | M=64 |
|---|---|---|---|---|
| gdn.in_proj_qkv 5120×10240, K4 | 26.8 µs (979 GB/s) | 33.2 µs | – | – |
| gdn.out_proj 6144×5120, K5 | 32.9 µs (598 GB/s) | 31.1 µs | 31.3 µs | 94.6 µs |
| attn.q_proj 5120×12288, K4 | 30.9 µs (1020 GB/s) | 36.2 µs | – | – |
| attn.k_proj 5120×1024, K6 | 18.6 µs (212 GB/s) | 20.9 µs | – | – |
| mlp.gate_proj 5120×17408, K3 | 47.3 µs (708 GB/s) | 41.2 µs | – | – |
| mlp.down_proj 17408×5120, K4 | 45.3 µs (986 GB/s) | 57.5 µs | – | – |
| lm_head 5120×248320, K5 | 541.7 µs (1468 GB/s) | 567.6 µs | 586.1 µs | 2346 µs |

- With the L2 warm (back-to-back calls of the same layer) the same M=1 GEMVs run in 8–20 µs (up to 2.4 TB/s
  "effective"); the 96 MB L2 holds a whole layer, so un-flushed microbenchmarks overstate decode performance.
- Mid-size layers reach only 600–1000 GB/s cold at M=1; the LM head (0.8 GB) reaches 1.47 TB/s.
- M=1→5 costs +3…+27% per layer; M=64 is ~3× M=1 on mid-size layers.
- Prefill-size (M=2048) layers run at 190–250 TFLOP/s (fp16 dense equivalent).

## Reproducibility
- Greedy MTP generation is **bit-reproducible** across reps and separate processes (identical token hashes in
  all 6 quick/full runs); correctness logits are bit-exact on rerun (`results/correctness/…_check.json`).
- Run-to-run noise (3 separate quick runs): decode/verify/MTP metrics ±0.06–0.4%; prefill ±1.8–2.0%, and prefill
  falls monotonically with the starting GPU temperature (36 → 43 → 46 °C: 3396 → 3354 → 3335 tok/s at 32k;
  power limit 475 W; board power read at the end of each run was 432–439 W).
