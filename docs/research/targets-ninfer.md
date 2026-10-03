# Target: approach ninfer speeds (esp. prefill)

User goal: approach [ninfer](https://github.com/Neroued/ninfer) (C++/CUDA engine, RTX 5090 / sm_120a only,
CUDA 13.1) — **prefill is the priority**.

## ninfer published numbers (RTX 5090, Qwen3.8-27B)
| | groupwise-int | NVFP4 |
|---|---|---|
| Prefill, 7,680-token prompt | 3,331.9 tok/s | **12,819.1 tok/s** |
| Prefill, 260,096-token prompt | 2,139.4 tok/s | 4,016.4 tok/s |
| MTP3 decode C=1 (8,192-token gen) | 136.5 tok/s (44.4% accept) | 147.7 tok/s (46.2%) |
| MTP3 decode C=8 | 582.4 tok/s | 922.4 tok/s |
| "Structured output" decode | 214.7 tok/s | 231.7 tok/s |

Serving config: 1,024-token prefill chunks, CUDA graphs, exact-batch graph decode, FP8 E4M3 / NVFP4 /
K8V4 KV options, `sm_120a` block-scaled tensor-core paths.

## Our baseline (exllamav3 v1.5.3, EXL3 4.5 bpw, 8-bit KV, chunk 2048)
Prefill 3,853 / 3,739 / 3,354 / 2,910 / 2,331 tok/s at 2k / 8k / 32k / 64k / 128k; e2e MTP4 151.8 tok/s.
→ Already at parity with ninfer's int path; the gap is to NVFP4 (~3.4× at 8k, ~1.7× at long context).

## Implications
- Prefill GEMM must move to lower-precision tensor cores: dequantize EXL3 tiles on the fly to FP8
  (e4m3, `mma.sync kind::f8f6f4`, ~2× FP16 throughput) or FP4 block-scaled (`mxf4nvf4`, sm_120a)
  instead of FP16. A second resident FP8/NVFP4 weight copy does not fit in 32 GB next to EXL3 + KV.
- Long-context prefill gap (~1.7×) is attention/GDN-dominated → attention (FP8 QK/PV?) and GDN
  chunked kernels matter there.
- Add ninfer-comparable points to the bench (7,680-token prefill; chunk 1024 vs 2048).
- Reference run: ninfer **NVFP4 only** (`/opt/models/ninfer/Qwen3.8-27B-nvfp4-NInfer`). The groupwise-int
  format is out of scope (user: poor format, underperforms NVFP4) — don't download or test it.

## Measured on our server (2026-10-03)
See `03-ninfer-reference.md`. Under our 475 W cap: prefill 12.3k / 11.2k / 9.6k / 5.8k tok/s at 2k / 8k / 32k / 128k
(7,680: 11.2k vs the published 12.8k). 94% of the 8k prefill gap is the GEMM path (FP4/FP8 tensor cores vs FP16
reconstruct + HGEMM).
