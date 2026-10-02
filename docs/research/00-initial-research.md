# 00 — Initial research (setup phase)

## Hardware: RTX 5090 (GB202, sm_120 / compute capability 12.0)
| Item | Value | Notes |
|---|---|---|
| SMs | 170 | 4090 = 128, RTX Pro 6000 = 188. Any grid/split-K heuristic tuned on other cards is suspect. |
| Memory | 32 GB GDDR7, 512-bit, 28 Gbps → ~1792 GB/s | server reports mem clock max 14501 MHz |
| L2 | 96 MB | 4090: 72 MB. Large enough to hold e.g. a whole layer's activations/partials, short-context KV, hot small weights. |
| L1/smem per SM | 128 KB unified, ≤ ~99 KB dynamic smem per block | same class as sm_86/sm_89 — NOT Hopper/B200's 228 KB. exllamav3 `EXL3_SMEM_MAX_DEFAULT` = 90 KB. |
| Registers | 64K × 32-bit per SM, max 255/thread | |
| Tensor cores | mma.sync (HMMA/IMMA family) | **No wgmma, no tcgen05/TMEM** (those are sm_90a / sm_100a). |
| Low-precision MMA | FP8 e4m3/e5m2, FP6, FP4 via `mma.sync ... kind::f8f6f4`; block-scaled `mxf8f6f4` / `mxf4nvf4` | block-scaled forms need `sm_120a` (arch-specific) compile target. Build currently uses plain `12.0`. |
| FP16 MMA accumulate | GeForce: FP32-accumulate HMMA is **half rate** vs FP16-accumulate | exllamav3 already ships `hgemm_f16acc.cu`, enabled when `major == 12`. |
| TMA / clusters | `cp.async.bulk(.tensor)`, thread block clusters, DSMEM available (sm_90+ features) | Not used by EXL3 GEMM today (it uses `cp.async` + `ldmatrix`). |
| Power | server power limit **475 W** (stock 575 W), persistence mode off | Decode is bandwidth-bound (little power sensitivity); prefill is compute-bound (power-cap sensitive). Record limit + clocks with every benchmark. |
| Profiling | `RmProfilingAdminOnly: 1` | Nsight Compute HW counters blocked in the rootless container; nsys / torch.profiler / CUDA events work. Unblocking needs host `NVreg_RestrictProfilingOnRootUsers=0` (user decision). |

## Software baseline
- Production: TabbyAPI image `tabbyapi:0.0.8` (stack `/opt/stacks/tabbyapi`, currently stopped), exllamav3 **1.5.2** prebuilt wheel (cu132, torch 2.11.0+cu130), fla 0.5.2, triton 3.6.
- This repo vendors exllamav3 **v1.5.3** (`d3739fd`, == upstream master on 2026-10-02) under `exllamav3/`.
- Upstream already has sm_120-specific bits: `hgemm_f16acc` (FP16-acc HGEMM), sm_120-tuned quantization tile kernels, coop autotuner (`quant/coop_autotune.cu`), kernel map (`quant/exl3_kernel_map.cu`), CUDA-graph paths for attention/GDN, `gdn.cu` (v_split=4 heuristic for bsz 1).

## Test model: Swift-1.5-Qwen3.8-27B-exl3-SC-4.50bpw
`/opt/models/tabbyapi/Swift-1.5-Qwen3.8-27B-exl3-SC-4.50bpw` (17.9 GB incl. vision + MTP).
- Arch `Qwen3_5ForConditionalGeneration`; 64 layers = **48 Gated DeltaNet** (linear attention; 16 K-heads / 48 V-heads) + **16 full attention** (every 4th; 24 Q heads, 4 KV heads, head_dim 256).
- hidden 5120, MLP intermediate 17408, vocab 248320, max_pos 262144.
- EXL3 1.5.0 format: 4.5 bpw, head 5 bpw, codebook `mul1`, `out_scales: always`, vision 6 bpw, MTP 4 bpw.
- TabbyAPI production config: `cache_mode 8,8`, `max_seq_len 153600`, `cache_size 307200`, `chunk_size 2048`, MTP draft with `draft_num_tokens 4`, vision offloaded, `cuda_malloc_async`.

## Back-of-envelope rooflines (bs = 1)
- Weight bytes/token ≈ 27B × 4.5/8 ≈ 15.2 GB + LM head (248320×5120×5/8 ≈ 0.8 GB) ≈ **16 GB** → ideal ≈ 1792/16 ≈ **~110 tok/s** without speculation. Anything far below ~85-90 tok/s at short context means non-bandwidth overhead (dequant ALU, launch latency, sync, small kernels).
- 8-bit KV: 16 layers × 2 × 4 heads × 256 × 1 B = **32 KB/token of context** → at 100k context ≈ 3.2 GB extra reads per decoded token (~20% of the weight traffic).
- GDN recurrent state ≈ 48 layers × 48 heads × 128×128 × 4 B ≈ **150 MB/seq**, read+written each step (~2% of weight traffic, but latency-sensitive small kernels).
- ~64 layers × ~10–15 kernels ≈ 700–1000 launches/token: at ~100 tok/s, un-graphed launch overhead alone can be 20–30% of step time → CUDA-graph coverage of decode **and** the MTP verify step matters a lot.
- MTP (4 draft tokens): verify pass is a 5-token GEMM ("skinny GEMM", M=5) — a shape that sits between GEMV and GEMM kernels and is often poorly served.

## Candidate optimization areas (model-agnostic, 5090-first)
1. **EXL3 GEMV/skinny-GEMM kernel selection & tuning for 170 SMs** (kernel map, split-K, block counts, smem stages; M = 1, 2–8 (MTP verify), 16–64 (batched)).
2. **CUDA graph coverage / launch overhead** for decode + MTP draft/verify loop; host-side overhead (sync points, `.cpu()`, sampling over 248k vocab).
3. **Decode attention with quantized (8-bit) KV**: split-KV / flash-decoding parallelism given only 4 KV heads at bs 1 → must split along sequence to fill 170 SMs.
4. **GDN recurrent/decode kernels** (`gdn.cu`, conv1d): occupancy, fusion, v_split heuristic for 170 SMs.
5. **L2 residency (96 MB)**: access-policy windows for hot data (KV for short contexts, GDN states, MTP head weights), chunk-size choice for prefill so activations stay L2-resident.
6. **Build flags**: `sm_120a` target, nvcc 13.2, register/spill audit (`--ptxas-options=-v`), fast-math where safe.
7. **Prefill**: FP16-accumulate tensor-core paths, FP8 (`kind::f8f6f4`) for dequantized-tile GEMM / attention where accuracy allows; chunk size vs 170 SMs.
8. **Non-code levers (report only, user decides)**: power limit 475→575 W, memory clock offset (LACT), persistence mode, clock locking for reproducible benchmarks.

## Sources
- exllamav3 releases: https://github.com/turboderp-org/exllamav3/releases
- sm_120 field guide (ops notes): https://huggingface.co/datasets/witcheer/sm120-field-guide
- vLLM SM120 NVFP4 notes: https://discuss.vllm.ai/t/sm120-rtx-pro-6000-nvfp4-moe-performance-report-qwen3-5-397b/2536
- Upstream source review of this repo's vendored tree (arch.cuh, hgemm_f16acc.cu, quantize.cu, gdn.cu, eval/perf.py).
