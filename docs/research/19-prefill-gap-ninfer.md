# 19 — Where the remaining prefill gap to ninfer NVFP4 comes from, and what of it can be closed

Measure-first analysis; no optimization code changed. Question: prefill is still ~1.7–1.9× behind ninfer NVFP4
(2k / 8k / 32k / 128k = 6.66k / 6.88k / 5.79k / 3.52k vs 12.5k / 11.6k / 9.7k / 5.9k tok/s). Constraints (user): EXL3
weights, INT8 activations OK (KL 3e-3), FP8 activations rejected (KL ≈ 0.05), no per-model calibration, chunk 2048,
no persistent second weight copy.

**Answer in one paragraph.** Both stacks sit at the 475 W cap for the whole prefill, so J/token = power / throughput,
and the energy ratio is the speed ratio (1.6–1.8×). Per 2048-token chunk the gap is 130 ms at 8–16k context and 172 ms
at 28–36k. About **52 ms per chunk (31–40% of the gap) comes from ninfer's NVFP4 W4A4 MLP**. That part can't be closed
here: emulated W4A4 / A4 / W4 / MLP-only FP4 cost **KL 0.3–0.7**, 100–200× the accepted INT8 KL (§4). The other 60–70%
is how we implement things at 8 bits. ninfer's own FP8 layers (56–63) are only **1.28× faster per layer** than ours.
That part breaks down as:
- attention: 17 ms at 8–16k, 58 ms at 32k;
- 8-bit GEMM efficiency: 26 ms;
- unfused elementwise / norm / quant: 23 ms;
- the per-chunk INT8 weight rebuild: 9 ms at G = 4, 31 ms for a single 2k chunk;
- GDN glue and launch gaps: 3 ms.

The ranked list in §5 estimates **+12–18% prefill** from closable items. That would give ≈ 7.5k / 7.7k / 6.6k /
4.2k tok/s at 2k / 8k / 32k / 128k, leaving ~1.4–1.65× to ninfer, mostly the FP4 MLP plus its leaner attention format.

Tools added (bench only): `bench/opbreak.py` (NVTX-instrumented capture, energy runs, NVML logger), `bench/nsys_ops.py`
(kernel → layer/op attribution through NVTX for both stacks), FP4/INT4 formats in the emulator
(`prefill_numerics.quant4`, `EXP=fp4` in `int8_study`), q fake-quant in `chunk_numerics` (`EXL3OPT_QSIM`), and
FP4 kinds plus NVML energy per op in `bench/mma_rate.cu`. Data: `results/r19/`.

## 1. Method

- **Same GPU, same cap, same tokens.** RTX 5090, 475 W limit, driver 595.91. GPU idle (0%, 35–44 °C) before every
  run. Our stack runs in container `exl3opt-drafts`, current main (`ea92784`): INT8 prefill, G = 4 layer-major
  groups, qattn v2, 8-bit KV. ninfer `d44ab584` with the `qwen3_8_27b_nvfp4.ninfer` artifact, FP8 KV, chunk 2048,
  run through `ninfer-ref:local`. The image had disappeared and was rebuilt from
  `/opt/models/ninfer/src/refimg/Dockerfile`; the binary is unchanged. Inputs are the same workload token ids.
- **nsys, NVTX attribution.** Ours: `opbreak capture` puts NVTX ranges around every TransformerBlock / Attention /
  GatedDeltaNet / GatedMLP / Linear / norm forward (host-side only; GPU busy stays ≥ 99%). ninfer: its built-in
  ranges (`prefill.chunk`, `prefill.layer.{gdn,full}` with the layer index, `prefill.{gdn,attention}`,
  `prefill.post_mixer`), `--profile-measured`. `nsys_ops.py` maps each kernel to the range stack open at its launch
  and then to an op by name. ninfer GEMMs are mapped by order inside the mixer range: first = input projection,
  last = output projection.
- **Steady state vs cold start.** After an idle gap the cap's averaging window lets the first ~0.3 s run at a higher
  clock. Our first group after `cudaProfilerStart` ran ~10% faster in its early layers, and ninfer's first chunk was
  147 ms against 173 ms for its average chunk. So the context-depth comparisons use steady-state chunks:
  - ours: 8 chunks captured, the first group dropped (`--skip-groups 1`);
  - ninfer: chunks 4–7 of a 16k prompt and chunks 14–17 of a 36k prompt.

  The "ctx 0" column is deliberately cold for both, as the 2k benchmark is.
- **Energy.** `opbreak energy` (ours) and `opbreak nvmllog` beside `ninfer_bench -p 2048,8192,32768,131072 -r 3`
  sample NVML every 50 ms: instant power, the total-energy counter, SM clock and clock-event reasons.
  - On this board the energy counter reads a steady **~0.84× the instant power** (≈ 400 W vs 475 W) for both
    stacks. Ratios are unaffected; absolute J use the counter.
  - Per-op energy at the cap is P × t. Instruction-level energy per MMA op comes from `mma_rate 3` with random
    operands.

## 2. Side-by-side breakdown (ms per 2048-token chunk, summed over the 64 layers)

| op | ctx 0, cold (2k bench): ours / ninfer / gap | ctx 8–16k steady | ctx 28–36k steady |
|---|---|---|---|
| MLP gate+up GEMM | 90.4 / 46.0 / +44.4 (34%) | 100.9 / 54.6 / +46.3 (35%) | 100.3 / 54.0 / +46.2 (27%) |
| MLP down GEMM | 45.0 / 22.8 / +22.3 (17%) | 50.0 / 27.3 / +22.7 (17%) | 49.5 / 27.0 / +22.6 (13%) |
| GDN in/out + attn qkv/o GEMMs (8-bit in both) | 58.4 / 47.7 / +10.7 (8%) | 65.6 / 55.7 / +9.9 (8%) | 65.1 / 55.1 / +10.0 (6%) |
| INT8 weight rebuild (ours only) | 31.0 / — / +31.0 (24%) | 8.8 / — / +8.8 (7%) | 8.7 / — / +8.7 (5%) |
| activation quant + Hadamard (ninfer: + split-K reduce) | 9.1 / 3.2 / +5.9 (5%) | 10.0 / 3.4 / +6.6 (5%) | 9.9 / 3.4 / +6.5 (4%) |
| SwiGLU `act_mul` + residual adds (ninfer: in GEMM epilogues) | 9.0 / — / +9.0 (7%) | 9.5 / — / +9.5 (7%) | 9.5 / — / +9.5 (6%) |
| RMSNorm (input / post) | 5.2 / 1.3 / +3.9 (3%) | 6.5 / 1.3 / +5.2 (4%) | 6.5 / 1.3 / +5.2 (3%) |
| attention kernel + split merge | 6.1 / 7.3 / −1.2 | 61.6 / 44.7 / +16.9 (13%) | 161.1 / 102.8 / **+58.2 (34%)** |
| rope / qk-norm / KV write / output gate | 2.0 / 0.8 / +1.3 (1%) | 2.2 / 0.8 / +1.4 (1%) | 2.2 / 0.8 / +1.4 (1%) |
| GDN chunked scan | 10.9 / 10.4 / +0.5 | 11.9 / 11.6 / +0.3 | 11.8 / 11.4 / +0.4 |
| GDN conv1d + gated norm + gating + a/b proj | 8.1 / 6.0 / +2.1 (2%) | 8.4 / 6.9 / +1.6 (1%) | 8.4 / 6.8 / +1.6 (1%) |
| launch gaps (GPU idle inside the span) | 1.4 / 1.2 / +0.2 | 2.9 / 1.2 / +1.7 (1%) | 2.9 / 1.2 / +1.7 (1%) |
| **total (span)** | **276.7 / 146.8 / +129.9 (1.89×)** | **338.3 / 207.7 / +130.6 (1.63×)** | **435.9 / 264.2 / +171.7 (1.65×)** |

`results/r19/ops_*.json`. Kernels per chunk: ours ~2,200 (G = 4: 8,809 per 4 chunks), ninfer ~1,108. The nsys spans
are 5–10% faster than the benchmark wall clock for both stacks: no host overhead, no ninfer LM head. The ratios match
the benchmark ratios.

**Per layer** (28–36k, µs per layer per chunk): GDN layer **4,370 vs 2,594** (1.68×), attention layer **13,949 vs
8,640** (1.61×).
- In a GDN layer: gate+up 1,586 vs 843; down 786 vs 421; in-proj 761 vs 643; out-proj 274 vs 234; scan 246 vs 238;
  `act_mul` 103 vs 0; norms 102 vs 20; rebuild 138 vs 0; activation quant 151 vs 53; residual add 47 vs 0; gating
  glue 36 vs 0.
- In an attention layer: attention 10,067 vs 6,428; qkv 677 vs 580; o 284 vs 234; rope (includes our q/k norm) 76
  vs 27.
- ninfer runs layers **56–63 with FP8 W8A8 MLPs**. There a GDN layer is **4,381 vs 3,423 µs (1.28×)**, gate+up
  1,588 vs 1,394 and down 788 vs 692. That 1.28× is our gap at equal 8-bit precision. For its FP4 layers ninfer's
  gate+up / down take 766 / 383 µs: 953 TFLOPS.

**Decomposition** (counterfactual "ninfer with FP8 MLPs everywhere" = actual + 56 × (1,394 − 766 + 692 − 383) µs =
+52.5 ms per chunk):

| per chunk | 8–16k | 28–36k |
|---|---|---|
| ours | 338.3 ms | 435.9 ms |
| ninfer all-8-bit (counterfactual) | 260.2 ms (**ours 1.30×**) | 316.7 ms (**ours 1.38×**) |
| ninfer NVFP4 (actual) | 207.7 ms (FP4 factor 1.25×) | 264.2 ms (FP4 factor 1.20×) |

Of the 8-bit-implementation part (78 ms at 8–16k, 119 ms at 28–36k):

| part | 8–16k | 28–36k |
|---|---|---|
| attention | 17 | 58 |
| GEMM efficiency (MLP 16.3 + projections 10.0) | 26 | 26 |
| elementwise / norm / quant | 23 | 23 |
| rebuild | 9 | 9 |
| GDN glue + gaps | 3 | 3 |

## 3. Energy view

Both stacks are power-capped throughout (clock-event reason 0x4 at every length; instant power 474–493 W ours,
475–476 W ninfer). Energy runs, median of 2 / 3:

| | 2k | 8k | 32k | 128k |
|---|---|---|---|---|
| ours tok/s (this run, cool GPU) | 6,935 | 7,163 | 5,991 | 3,605 |
| ninfer tok/s | 12,548 | 11,673 | 9,761 | 5,874 |
| ours J/token (energy counter) | 0.057 | 0.055 | 0.067 | 0.113 |
| ninfer J/token | ≈ 0.032 † | 0.033 | 0.042 | 0.068 |
| ratio | 1.78 | 1.65 | 1.60 | 1.65 |
| SM clock while busy, ours / ninfer (MHz) | 2,150 / — | 2,157 / **1,978** | 2,177 / **2,068** | 2,369 / 2,296 |

† ninfer's 0.16 s pp2048 bursts are too short to separate in the trace; 400 W × its time.
`results/r19/energy_ours.jsonl`, `nvml_ninfer.jsonl.gz`, `ninfer_energy_pp.json`.

**ninfer gets more done per joule at a lower clock.** Its FP4/FP8 tensor work draws more power per cycle. So the
lever is energy per useful op, not cycles. Under a 575 W limit both stacks would speed up (HANDOFF item 9).

**Energy per useful op** (in-model, P × t at 475 W instant; × 0.84 for counter-based J):

| op class | ours | ninfer | MMA-only floor (random operands, `mma_rate`) |
|---|---|---|---|
| MLP GEMM, FP4 layers | INT8 459–465 TOPS → **1.03 pJ/op** | NVFP4 953 TFLOPS → **0.50 pJ/op** | INT8 0.33, NVFP4 0.17 pJ/op |
| MLP GEMM, FP8 layers 56–63 | INT8 462 → 1.03 | FP8 524–528 → **0.90** | FP8 (unit-scale `mxf8f6f4`) 0.37 |
| GDN / attention projections | INT8 444–470 → 1.01–1.07 | FP8 518–551 → 0.86–0.92 | |
| attention at 28–36k (26.4 TFLOP / chunk) | 164 TFLOPS → **2.9 pJ/FLOP** | 257 TFLOPS → **1.85 pJ/FLOP** | ours (2 IMMA QK + f16·f32 PV) 0.77, ninfer (FP8 QK + f16·f32 PV) 0.62 |
| INT8 weight rebuild | 38 GB DRAM traffic per group (13.7 GB trellis in, 24.4 GB INT8 out) at ~1.1 TB/s | — | DRAM-bound |

Instruction-level MMA energy (`results/r19/mma_rate_energy_rand.txt`, register-only, random operand bits, 2.81 GHz,
not capped):

| MMA | rate | power | energy |
|---|---|---|---|
| INT8 IMMA | 929 TOPS | 308 W | 0.33 pJ/op |
| FP8 unit-scale `mxf8f6f4` | 930 TOPS | 346 W | 0.37 pJ/op |
| plain `f8f6f4` FP8 / FP4 | half rate | | 0.44–0.47 pJ/op |
| NVFP4 `mxf4nvf4` | 1,862 TFLOPS | 323 W | **0.17 pJ/op** |
| f16 with f16 accumulate | | | 0.64 pJ/op |
| f16 with f32 accumulate | 240 TFLOPS | | **0.87 pJ/op** |

Which ops spend the most energy relative to ninfer:
1. **MLP GEMMs: 2.06× per op, from the MMA format.** NVFP4 halves the MMA energy and the operand bytes. Not closable
   (§4).
2. **Attention: 1.57× per FLOP, and most of it is not the MMA.** Non-MMA energy is 2.13 vs 1.23 pJ/FLOP (1.73×).
   That is softmax/promotion ALU, K/V smem fills and V dequant per 64-row tile, and the hi/lo second IMMA. This is
   the biggest closable energy item, and it grows with context (34% of the gap at 32k, ~50% at 128k).
3. **8-bit GEMMs: 1.12–1.20× per op.** Our per-128-K block-scale promotion and scale loads, the 128×128 CTA tile
   (25% more L2→smem bytes per MAC than ninfer's 128×256), and the small N = 1,024 k/v GEMMs. Our GEMM total is
   ~3× its MMA floor; ninfer FP8 is ~2.4×.
4. **Memory-bound glue** (rebuild 8.7 ms, elementwise / norm / quant 23 ms per chunk). ninfer has none of it or
   fuses it into epilogues. Our residual stream is fp32 (norms move ~3× ninfer's bf16 bytes), and SwiGLU and the
   residual add run as separate kernels.

## 4. What ninfer does differently per op (source, `d44ab584`), and the numerics of copying it

| op | ninfer | ours | transferable? |
|---|---|---|---|
| MLP GEMMs (layers 0–55) | NVFP4 W4A4 `mxf4nvf4` m16n8k64 (E2M1 + E4M3 per 16), TMA 256×128×128, 3 stages, producer warpgroup + 8 consumer warps (`setmaxnreg`), gate/up "paired rows" with SwiGLU in the epilogue, residual add in the down epilogue; activation quant is a separate cheap kernel with a static per-tensor scale from the checkpoint | INT8 W8A8 `m16n8k32` with per-128-K block scales on both sides, 128×128×128, gate and up as 2 GEMMs + `act_mul`, separate residual add | **No (numerics, below)** |
| projections + MLP layers 56–63 | FP8 W8A8 via unit-scale `kind::mxf8f6f4` (full rate), 128×256×128, per-row weight / per-token activation scales in the epilogue, split-K only for an underfilled last wave; q/gate/k/v as one N = 14,336 GEMM, GDN q/k/v/z as one N = 16,384 | INT8, separate q+g / k / v and qkv / z GEMMs (different `suh`), block-scale promotion every 128 K | Structure yes (§5 #2); FP8 no (KL ≈ 0.05) |
| attention (FP8 KV) | `mxfp8_kv_tiled_mma_kernel`: **128 query rows per CTA**, 8 warps × 16 rows × full head dim (fp32 acc in registers, 1 CTA/SM); Q Hadamard-rotated and quantized to **FP8 per row** in-kernel; **one** unit-scale FP8 MMA for QKᵀ with K stored H256-rotated E4M3 + **one scale per 256-dim row**; V dequantized to fp16 in smem once per 64-key tile, PV f16·f32acc (same as ours); ≤ 8 KV splits + merge (115 µs per layer even at ctx 0) | 64 rows per CTA (v2: 8 warps split keys / output dims), q as 16-bit fixed point → **two** IMMAs (hi/lo) per 32-key step, int8 K/V with a scale **per 32-group** → promotion per group | Partly (§5 #1): single-int8 q is at the KL floor; a 128-row CTA is exact |
| GDN scan | chunk-16 CUDA scan, state in MMA registers | FLA chunk-64 Triton | **Tie** (11.8 vs 11.4 ms); conv1d is ours-faster |
| GDN glue | a/b gating projection fused with RMSNorm (BF16 MMA); l2norm / cumsum / gating inside `prepare_kernel` | separate gating / l2norm / cumsum kernels (1.7 ms), fp16 a/b projection | small (§5 #5) |
| norms / residual | bf16 residual stream, 10 µs per RMSNorm | fp32 residual stream (exllamav3 numerics), 51 µs per norm incl. the fused residual add | fusion only; bf16 residual = numerics change, not proposed |
| scheduling | eager launch, ~1,100 kernels per chunk, no prefill graph, 98–99% busy | ~2,200 kernels per chunk, 99% busy, layer-major groups | gaps 1.7 ms; fusions reduce them |

**FP4 / INT4 numerics** (`EXP=fp4 python -m bench.int8_study`, exact emulation, 4 × 2048 windows, vs the FP16 prefill
path; `results/numerics/20261005T233957Z_int8_study.json`; weights are EXL3 reconstructed in the half-rotated basis,
then requantized):

| format (act · weight) | mean KL | p99 KL | top-1 | ΔPPL |
|---|---|---|---|---|
| h i8b128 · i8b128 (production) | 3.05e-3 | 0.034 | 0.985 | +0.20% |
| h nvfp4 · nvfp4 (W4A4, ninfer's MLP format) | **0.513** | 4.29 | 0.759 | +37.6% |
| h mxfp4 · mxfp4 | 0.692 | 5.48 | 0.720 | +52.4% |
| h nvfp4 · i8b128 (A4 only) | 0.298 | 2.84 | 0.818 | +18.0% |
| h i8b128 · nvfp4 (W4 only, EXL3 → NVFP4) | 0.306 | 3.18 | 0.825 | +18.8% |
| h i4b32 · i4b32 | 0.520 | 4.43 | 0.755 | +39.2% |
| MLP nvfp4 · nvfp4, rest production INT8 | 0.369 | 3.61 | 0.804 | +21.6% |

NVFP4 on rotated Gaussian-like data gives 20.4 dB SQNR per operand (INT8 b128: 43.8 dB; FP8: 31.5 dB). FP8 at 31 dB
already cost 0.024 KL per operand (04), and 11 dB more noise scales that to ~0.3, as measured. Any 4-bit operand
breaks the KL budget by two orders of magnitude, and a mixed W4A8 / W8A4 runs at the 8-bit MMA rate anyway. ninfer's
NVFP4 checkpoint carries this loss against BF16 too. Its users accept it as their baseline; we measure against our
own FP16 path. **The FP4 MLP (≈ 52 ms per chunk, ~18% of our chunk time) is the structural floor of the gap.**

**Attention q precision** (`EXL3OPT_QSIM=… python -m bench.chunk_numerics --context 16384 --against <base>`,
256-token tail after 16k of production prefill, vs current qattn; `results/r19/qsim_chunknum.txt`):

| q format | mean KL | max KL | top-1 |
|---|---|---|---|
| int8 per (row, 32-group), H32 basis (`i8g32`) | **2.45e-4** | 0.0037 | 1.000 |
| int8 per row (`i8row`) | 2.60e-4 | 0.0060 | 1.000 |
| FP8 E4M3 per (row, 32-group) | 4.49e-4 | 0.0072 | 0.996 |
| FP8 E4M3 per row (ninfer) | 6.33e-4 | 0.011 | 0.992 |
| yardstick: Triton attention instead of qattn (same q) | 2.65e-4 | 0.0073 | 1.000 |

Single-int8 q is **at the noise floor** of any attention change (the Triton-vs-qattn yardstick). FP8 q costs 2–2.4×
that, and gives no MMA advantage over one IMMA. (The 08 random-data test with outlier channels showed ~70× more
error per element for per-row int8 q; on the real model and context it doesn't show in the logits.) This is a
screening run (1 context, 256 positions). A full study (4 windows, 2048-token tail, 128k) is needed before
adoption.

## 5. Ranked closable items

Assumptions:
- Gains are per chunk at the depths above, converted with chunk time T(L) ≈ 275 ms + attention(avg past). Attention
  per chunk is ≈ 6 + 4.8 ms per 1k of past.
- Benchmark chunk averages: 2k 307 ms (cold, full rebuild), 8k 298, 32k 354, 128k 582 (attention 53%, as 18 found).
- Realization factors cover the power cap: 0.85 for compute-bound savings, 0.7 for memory-bound ones. That is
  roughly what 05 and 18 saw.

| # | item | what | numerics | nominal saving / chunk | est. prefill gain 2k / 8k / 32k / 128k | confidence |
|---|---|---|---|---|---|---|
| 1 | **Attention v3: ninfer-style 128-row CTA + single-int8 q** | (a) 128 query rows per CTA, 8 warps × 16 rows × full D (v1's per-warp arithmetic, so it can stay bit-identical to v1/v2): half the K/V smem fills and V dequant per row. (b) q as one int8 per (row, 32-group): one IMMA per 32 keys instead of two, scale folded into the per-group K promotion (08 measured −15% kernel for a per-row single q). Optional (c): per-row instead of per-32 K scales (cache format change incl. decode; needs its own KL study) | (a) exact; (b) KL +2.5e-4 = floor (§4, confirm with a full study) | −25…30% of attention: 5 / 17 / 44 / 85 ms at past 3k / 11k / 32k / 63k | ~0 / **+1.5% / +5% / +13%** | medium-high |
| 2 | **8-bit GEMM efficiency to ninfer-FP8 level** | 128×256 CTA tile with a producer warp and `setmaxnreg` (our 9-warp attempt spilled at 168 regs; ninfer gives consumers 232); merge siblings into one GEMM each (q/g/k/v N = 14,336, GDN qkv/z N = 16,384) through **shared activation quantization** (07 §3); split-K only for an underfilled last wave | shared quant: KL 3.05e-3 vs 3.03e-3 (07 §3); tiling exact | −10% of 215 ms INT8 GEMM ≈ 21 ms (ninfer FP8 is 1.12–1.20× per op, 1.2–1.3× per clock) | **+6% / +6% / +5% / +3%** | medium (04 saw a 128×256 FP16 tile lose under the cap; the gain is energy per MAC, not issue rate) |
| 3 | **Fuse the elementwise glue** | single-A gate+up GEMM N = 34,816 with SwiGLU epilogue (needs #2's shared quant; removes `act_mul` 6.5 ms and one quant); RMSNorm → rotated-INT8 activation quant in one kernel (norm emits the A operand of the next GEMM group); residual add in down/o epilogues with the L2 prefetch (06 tried it without the prefetch: −0.4%); rope + q/k norm (76 vs 27 µs) | shared quant as #2; the rest exact | ≈ 15 ms − ~1.5 ms of extra K-side mixing in the rebuild | **+3% / +3% / +2.7% / +1.6%** | medium-high |
| 4 | **Rebuild → GEMM through L2** | rebuild an N-slab (~16 MB) and run its GEMM over the G × 2048 rows right away, so the INT8 weights never round-trip DRAM (38 → 14 GB per group). Today's rebuild is DRAM-bound at ~1.1 TB/s | exact | ~50% of rebuild: 4.4 ms (G = 4), 15 ms (2k single chunk) | **+3.5% / +1% / +0.9% / +0.5%** | medium (L2 contention with 42 MB of G = 4 activations) |
| 5 | GDN glue | gating / l2norm / cumsum folded into the scan's prepare stage; gated norm emits the out_proj A operand | exact or quant-neutral | 1.6 ms | +0.5% | high, small |
| 6 | launch gaps | follow from #3 / #5 (2,200 → ~1,600 kernels per chunk) | — | ~1 ms | +0.3% | — |
| | **total (not additive to the last digit)** | | | | **≈ +13% / +12.5% / +15% / +18% → 7.5k / 7.7k / 6.6k / 4.2k tok/s** | |

Not recommended or not closable:
- **Persistent INT8 weights:** rejected by the user (22.7 GB). They would remove the rebuild: ~+2% at 8k / 32k,
  ~+7% at 2k.
- **Fusing W-dequant into the GEMM mainloop:** the trellis decode would be redone 16× per weight tile (07 §1). Only
  cluster/DSMEM multicast of decoded tiles could amortize it, and the prize is ≤ the 8.7 ms rebuild, which #4
  attacks more cheaply.
- **FP4 / INT4 activations or weights:** KL 0.3–0.7 (§4).
- **FP8 Q / FP8 KV attention:** worse KL than int8 q for the same MMA rate.
- **f16-accumulate PV:** 08: slower once the flush is included, and it is a numerics risk.
- **A bf16 residual stream:** numerics change.
- **Chunk 4096:** user decision for 2048.
- **Prefill CUDA graphs:** both stacks are already 99% busy.
- Outside the code: the **575 W power limit** (HANDOFF item 9) helps both stacks. ninfer runs at an even lower clock
  under the cap than we do.

**Order of work:**
1. #1a: exact; 128k is the context where ninfer's lead in absolute time is largest.
2. A full KL study for #1b and #2/#3's shared quantization: one emulator run each.
3. #2 together with #3: the same GEMM rework.
4. #4.

After all of it, ~1.4–1.65× would remain: the FP4 MLP (a 1.20–1.25× factor on its own), ninfer's per-row-scaled FP8
attention format, and its higher energy efficiency per GEMM op.
