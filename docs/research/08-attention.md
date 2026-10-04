# 08 — Full attention straight from the 8-bit KV cache (decode, MTP verify, prefill)

Scope: the 16 full-attention layers of the production model (24 Q heads, 4 KV heads, head_dim 256), with an 8-bit
K/V cache, on the RTX 5090 at 475 W. The kernels are general: any GQA ratio, head_dim 128 or 256, any bsz, and decode
with up to 64 query rows per kv head (G x q_len). Anything else (other bit widths, head_dim 64/512, windows,
softcap, sinks, non-causal spans) falls back to the existing Triton kernels. Both paths are on by default for compute
capability 12.x. `EXL3_QATTN_DECODE=0` and `EXL3_QATTN_PREFILL=0` disable them, and `=1` enables them on any sm_80+
device. Code: `exllamav3_ext/qattn/` and `modules/attention_fn/qattn.py`.

**Result** (full suites `results/20261003T165524Z_int8fu_full.json` → `results/20261004T020118Z_qattn_full.json`;
prefill from paired ABAB runs, `results/prefill_ab/qattn_pf*_ab.jsonl`):

| | 2k / 0 | 4k | 8k | 32k | 64k | 128k |
|---|---|---|---|---|---|---|
| prefill tok/s, ABAB vs Triton | −0.9% [−1.2, −0.6] | | −0.2% | +0.8% [+0.6, +1.0] | | **+4.3%** [+4.3, +4.4] |
| prefill, marginal 2048-chunk at depth (profiles) | −1.5% | | | +3.9% | +12% | **+20%** |
| decode bs1 tok/s | 75.6 → 76.4 (+1.1%) | 74.0 → 75.8 (+2.5%) | | 68.5 → 72.4 (+5.7%) | 63.3 → 69.1 (+9.1%) | 55.1 → 63.4 (**+15.0%**) |
| S=5 verify fwd/s | 62.2 → 62.4 | 60.5 → 61.8 (+2.2%) | | 51.0 → 59.6 (+16.8%) | | 33.2 → 52.6 (**+58.6%**) |
| MTP e2e / plain e2e | 151.3 → 155.2 (+2.6%) / 72.7 → 74.3 (+2.2%), greedy outputs identical | | | | | |

## 1. Baseline profile (torch.profiler, `results/profiles/*_base_*`)

**Prefill** (one 2048 chunk at the given past length). The path was: quantize the chunk into the cache, then
`dequant_cache_paged_window` writes an fp16 copy of the whole referenced window, then the Triton FA2 kernel runs.
The Triton kernel uses BLOCK_M 64 of one head, BLOCK_N 32, fp16 `tl.dot` (fp32-accumulate HMMA, half rate on GeForce:
242 TFLOPS peak unthrottled), plus a split-combine kernel.

| past | attention share of chunk time | `_paged_attn_prefill_kernel` per layer | TFLOPS | staging dequant per layer |
|---|---|---|---|---|
| 0 | 8.8% | 1.53 ms | 34 | 33 µs |
| 32k | 45.4% | 12.8 ms | 133 | 176 µs |
| 64k | 61.1% | 24.2 ms | 139 | 315 µs |
| 128k | 76.0% | 49.0 ms | 136 | 596 µs |

At long context the Triton kernel runs at ~70% of the power-capped fp32-accumulate peak. That kernel is good for its
format; a large gain needs a different MMA format.

**Decode** (graph-captured BC path). The Triton split kernel reads the packed cache directly (no fp16
materialization). It has 2 stages and BLOCK_N 32, with 2×85 splits at 4 kv heads. Rows = 16 per program, so S=5 runs
3 programs per kv head and reads K/V 3× (2 heads × 8 positions each).

| | split µs/layer | KV bytes/layer | achieved BW | + combine µs | attention share of step |
|---|---|---|---|---|---|
| S=1 4k | 24.5 | 8.9 MB | 0.36 TB/s | 9.6 | 3.6% |
| S=1 32k | 87.0 | 71 MB | 0.82 TB/s | 9.5 | 9.5% |
| S=1 128k | 308 | 285 MB | 0.93 TB/s | 10.3 | 25.7% |
| S=5 4k | 48.1 | 8.9 MB | 0.19 TB/s | 3.5 | 5.1% |
| S=5 32k | 242 | 71 MB | 0.29 TB/s | 3.5 | 20.5% |
| S=5 128k | 898 | 285 MB | 0.32 TB/s | 4.2 | 48.5% |

**ninfer** (`03`; source `src/ops/softmax_attention/dense/causal_cache/int8|fp8/`, Apache-2.0, no code copied). Its
int8-cache prefill kernel is structurally close to ours: 64 rows of one head, Q quantized per (row, 64-group) to int8
→ IMMA QK^T with per-group promotion, V dequantized to fp16 in smem, PV as f32-accumulate HMMA, 4 QK warps + 12 V/PV
warps. Its prefill attention term is 1.9× cheaper than our baseline (b = 0.667 vs 1.30 ns/token²). Note that it
quantizes Q to 8 bits, which we avoid (§4).

## 2. Decode / verify kernel (`qattn_decode.cu`, commit c1d211d)

- One CTA per (kv split, kv head, batch). Split ranges are computed from the device-side seqlens: every launched split
  gets an equal share of the live keys, and the grid stays fixed, which is graph-friendly. A loose block-table bound
  (generator: job max length) no longer idles splits. Split count = occupancy × SMs / (kv heads × bsz), at least 128
  keys each.
- Keys on M, query rows (G siblings × q_len) on N, 8 rows per warp n-tile: every K/V byte a CTA loads serves all
  rows of its kv head, so the S=5 verify reads K/V once.
- QK^T: `mma.m16n8k32.s32.u8.s8` with A = raw K bytes via ldmatrix (no conversion). B = q, rotated by H32 in fp32
  and held as 16-bit fixed point per row, split into hi/lo int8 halves. The two IMMAs give exact int32 sums. Per
  32-group: score += k_scale · (256·hi + lo − 127.5·Σq). The midpoint offset is folded into the accumulator init.
- PV: `m16n8k16` f16 → f32. P^T comes from the score fragment via `movmatrix.trans`. V^T fragments are built in
  registers from 16-byte smem loads with a permuted output-dim order, so each thread reads 32 contiguous bytes of 4
  keys. V dequant is fp16((raw − 127.5)·s), identical to the Triton dequant; the 1/128 goes into the normalization.
- cp.async ring. A merge kernel (8 warps per row) combines splits and undoes H32 in fp32.
- Tuned configs: S=1 uses 2 key-group warps × 16 keys, 2 stages (34 KB, 2 CTAs/SM). Multi-row-block (verify) uses
  one warp per 8-row block, 16-key stages, 3 deep. Deeper stages at 1 CTA/SM were 20% slower: CTAs per SM matter
  more than stage depth.

After (`results/profiles/*_after_*`):

| | split µs/layer | BW | combine µs | attention share |
|---|---|---|---|---|
| S=1 4k / 32k / 128k | 10.2 / 46.5 / 171 | 0.87 / 1.53 / **1.67 TB/s** | 2.1 / 3.1 / 3.8 | 1.3% / 5.1% / 15.9% |
| S=5 4k / 32k / 128k | 16.3 / 52.6 / 181 | 0.55 / 1.35 / **1.57 TB/s** | 2.4 / 3.6 / 4.8 | 1.9% / 5.6% / 16.2% |

At 128k the split kernel runs at ~93% of the 1.79 TB/s DRAM peak. Short contexts are latency-bound (few stages per
split plus the merge launch).

## 3. Prefill kernel (`qattn_prefill.cu`, commit 5d507c6)

- One CTA = 64 rows of one head (4 warps × 16), streaming 32-key K/V/scale tiles through a 3-deep cp.async ring
  (86 KB smem, 1 CTA/SM). Heavy (late) q-blocks launch first. Optional split-KV against wave quantization (≤ 4
  splits, partial buffers ≤ 128 MB) with a merge kernel.
- QK^T: the same exact hi/lo IMMA as decode, with q in smem as A fragments and raw K bytes as B fragments via
  ldmatrix. PV: f16 MMA with fp32 accumulation and V^T fragments built in registers. Each thread's accumulators cover
  whole 32-dim groups of its rows, so the output inverse H32 runs in registers. No fp16 staging copy of the window;
  that copy was a ~0.5 GB transient at 128k, and autosplit reserves its worst case.
- In-model attention kernel per layer and chunk: 1.53 → 1.46 ms (past 0), 12.8 → 10.6 ms (32k, 160 TFLOPS),
  24.2 → 19.8 ms (64k), 49.0 → 38.3 ms (128k, **174 TFLOPS**). Attention share at 128k: 76% → 70.6%.
- **Power-cap interaction.** In the same profiles the INT8 GEMMs after the attention run 4–9% slower: 637 → 662 ms
  per 8k (past 0) and 565 → 615 ms (32k). At 32k the attention saves 111 ms per chunk, but the GEMMs give back
  ~50 ms. End to end: ABAB −0.9 / −0.2 / +0.8% at 2k / 8k / 32k and +4.3% at 128k. The marginal chunk at depth gains
  +4 / +12 / +20% at 32k / 64k / 128k. Kept on by default: it is ~neutral below 32k, a clear win at long context,
  more accurate, and uses less VRAM. This is the one item that needs a user decision.
- The kernel is issue/ALU-bound rather than MMA-bound: hi/lo promotion plus V conversion per warp at 1 warp per
  scheduler. Speed-only variants on the micro benchmark, 32k, kernel time vs 9.71 ms:
  - single-int8 q (`EXL3_QATTN_PF_MODE=1`): 8.30 ms (−15%), but mean error 2.1e-3 vs 3e-5 (~70×). Rejected without
    an emulation study; it would need a per-(row, group) scale and a KL study first.
  - f16-accumulate PV with per-16-key flush (`=2`): 10.4 ms (slower; the flush ALU costs more than the MMA saves).
    Rejected.

  Both are kept only as experiment toggles.

## 4. Numerics

- **Kernel level** (`bench.qattn_test`; random K/V with outlier channels; reference = exact fp32 attention over the
  exactly dequantized cache): mean |error| of decode qattn 2–7e-5 vs Triton 8–20e-5; prefill qattn 2.4–8e-5 vs
  Triton 8–16e-5. Max errors are also 2–4× lower. The only new "quantization" is q as 16-bit fixed point per row,
  which is finer than its fp16 source for all but tiny elements. P was already fp16 in the Triton path.
- **In model, decode/verify** (`bench correctness`, 4 windows). The decode/verify segments amplify any rounding
  change heavily:
  - with qattn alone, a pure split-count change (fp32 merge order only) moves decode KL by 2.7–3.1e-3 and verify KL
    by 2.7–3.2e-4;
  - an exact fp32 reference kernel (`EXL3_QATTN_DEC_REF=1`, numerics only) vs Triton gives decode 2.47e-3 and verify
    3.79e-4;
  - vs qattn it gives 2.84e-3 and 3.26e-4;
  - qattn vs Triton gives 2.33e-3 and 2.70e-4.

  So the decode change is at the harness noise floor. MTP greedy outputs are identical; plain greedy code differs at
  token 6, as it does for the split-count perturbation.
- **In model, prefill.** Attention-only A/B (`chunk_numerics`, 16k context, Triton → qattn): KL 2.6e-4, top-1 1.0.
  Correctness prefill segment (512 rows): KL 1.3e-4, top-1 0.996, ΔPPL −0.004%. `chunk_numerics --int8-ab` (8k +
  2048 tail) gives 3.23–3.66e-3 depending only on the split count, against 3.01e-3 with Triton staging and 3.45e-3
  with Triton's own direct-dequant mode (`EXL3_QC_STAGING=0`). That is the same band, and all pass (threshold 6e-3).
- The correctness reference was regenerated for the new default path; `--strict` passes. The old reference is in
  `results/reference/pre08/`.

## 5. Next (ranked)

1. Prefill kernel efficiency / power. Dequantize V once per CTA into fp16 smem plus `ldmatrix.trans`, which removes
   the 4× per-warp conversion. Also BM 128 / 8 warps (half the L2 traffic, 2 warps per scheduler). Then check SM clock
   telemetry around the attention→GEMM transitions to understand the GEMM slowdown. Estimated kernel −15–25%, i.e.
   +4–8% prefill at 128k.
2. Q at 8 bits with a per-(row, 32-group) scale for prefill QK (ninfer-style). Kernel ~−15%. Needs the emulation /
   KL study first (the per-row single scale measured ~70× more error).
3. Decode at short context: PDL between split and merge, fewer/larger stages below ~8k (~1–2 µs per layer, +0.2–0.5%
   decode at ≤4k).
4. The prefill split heuristic uses the block-table bound, not the live length (it splits early chunks of long
   prompts needlessly; <0.5%).
5. head_dim 64 / 512 support (currently Triton fallback); other cache bit widths.
