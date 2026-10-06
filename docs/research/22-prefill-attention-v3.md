# 22 — Prefill attention v3: 128 rows per CTA, and int8 q (HANDOFF 7a.2)

**Result.** Two changes, both sm_12x, head_dim 256, in `exllamav3_ext/qattn/qattn_prefill_v3.cu`:

1. **v3 kernel, exact.** 128 query rows per CTA, bit-identical to v1/v2 at every split count (kernel at 1–4 splits,
   in-model logits at 32k and 128k, `correctness --strict`). Kernel −12.0% at 32k / −12.5% at 128k vs v2. Prefill
   **+6.7% at 128k**, +2.3% at 32k (paired ABAB). It runs where the key range is split (≥ 8k); below that v2 is faster.
   `EXL3_QATTN_PF_V3=0` = v2.
2. **Option, user decision: q as one int8 per row (`EXL3_QATTN_PF_Q8=row`, off by default).** One IMMA per 32 keys
   × 32 dims instead of the hi/lo pair. Kernel −25% vs v2. Prefill **+15.9% at 128k**, +5.7% at 32k, +1.5% at 8k.
   Long-context logit KL against the exact path sits inside the spread of equivalent attention variants (Triton, a
   different split count) at 16k/32k/128k, and correctness-suite KL is at the top of the known band (§4). But MTP
   acceptance on the 12-prompt set moved **τ −0.041 ± 0.023 paired (−1.2%, 1.8σ)**, against −0.019 ± 0.038 for the
   Triton yardstick (§5). Borderline rather than clearly noise, on the metric with the highest priority, so the
   default stays exact and the switch is left for the user.

| prefill tok/s (ABAB, 3 rounds, `--separate`) | 2k | 8k | 32k | 128k |
|---|---|---|---|---|
| v2 (`EXL3_QATTN_PF_V3=0`, before) | 6,682 | 7,019 | 5,895 | 3,563 |
| v3 exact (`EXL3_QATTN_PF_Q8=0`) | 6,686 (−0.0%) | 7,066 (+0.5%) | 6,041 (**+2.3%**) | 3,802 (**+6.7%**) |
| v3 + int8 q per row (`EXL3_QATTN_PF_Q8=row`) | 6,696 (+0.2%) | 7,126 (**+1.5%**) | 6,231 (**+5.7%**) | 4,128 (**+15.9%**) |
| v3 + int8 q per (row, 32-group) | 6,702 (+0.1%) | 7,110 (+1.2%) | 6,176 (+4.8%) | 4,025 (+13.0%) |
| paired Δ vs v2, [min, max]: exact | [−1.1, +0.1] | [−0.5, +0.9] | [+1.4, +2.7] | [+6.1, +6.8] |
| paired Δ vs v2: int8 row | [−1.0, +0.3] | [+0.0, +1.6] | [+4.3, +5.9] | [+14.8, +15.9] |

`results/prefill_ab/r22_v3_ab.jsonl`, 4 variants alternating, 2 reps per length per process, GPU idle, 44–59 °C.
The v2 medians reproduce the HANDOFF row within 0.3%. That run used the 2-stage exact kernel. The final in-place-V
3-stage exact kernel (§2.3, the default) was confirmed in a second session (`r22_final_ab.jsonl`, 2 rounds): exact
−0.2 / +0.3 / +2.3 / +6.8%, int8 row −0.1 / +1.1 / +5.3 / +15.6%.

## 1. What ninfer does differently (`mxfp8_kv_tiled_mma_kernel`, `src/ops/softmax_attention/common/`)

- **Tile:** 128 query rows per CTA, 8 warps × 16 rows, each warp computes the full head dim (fp32 accumulator,
  128 registers) and all keys of a 64-key tile. No cross-warp softmax exchange. 1 CTA/SM, ≤ 99 KB smem, ≤ 8 key splits.
- **Pipelining:** one stage. K/V codes for tile t+1 are issued after QK of tile t, once V(t) has been converted into
  a separate fp16 arena. The load overlaps softmax + PV. ldmatrix fragments are double-buffered against the MMAs.
- **Format:** Q is Hadamard-rotated and quantized to FP8 per row, in smem. K is E4M3 with **one scale per key**,
  applied once per score after the whole 256-dim dot. So there is **no per-group promotion**, and one MMA per
  16×8×32 block.
- **Softmax:** `exp2` via `ex2.approx` with the scale folded into an FFMA. The row max is applied in unscaled units.
  The row-sum all-reduce is deferred to the epilogue (we already do this). The rescale is unconditional; ours is lazy.

Instruction counts of the hot loop per warp and 32-key step make the difference concrete (SASS histogram,
`results/kernels/r22_sass_hist.sh`):

| kernel | warp tile | instructions | of which MMA | FLOP per instruction |
|---|---|---|---|---|
| v2 | 16 rows × 16 keys QK + 16 rows × 128 dims PV | 780 | 64 | 336 |
| v3 exact | 16 rows × 32 keys × 256 dims | 1,400 | 128 | 374 |
| v3 int8 row | same | 1,199 | 96 | 437 |
| ninfer (estimate from source) | 16 rows × 64 keys × 256 dims | ~750 | 192 | ~1,400 |

The dominant non-MMA cost for us is the **per-32-group promotion** of the int32 QK sums: per score and group, LEA
(hi·256 + lo) + I2FP + FFMA, plus the MOVs that build the IMMA accumulator quads {cA, cA, cB, cB} for the midpoint
correction (≈ 128 + 128 + 128 + 121 of the 1,400). That cost comes from the cache format: int8 with a scale per
32-group, which ninfer avoids with a per-key scale. With a per-key scale the promotion collapses to one multiply per
score. Changing the cache format was out of scope.

## 2. v3 design

### 2.1 128 rows, v1's per-warp arithmetic
8 warps × 16 rows. Every warp computes QK^T over the whole 32-key tile and PV over all 256 dims for its rows, which is
v1's per-warp sequence. The thread holds two whole 32-dim groups (lid, 4 + lid), so the inverse H32 still runs in
registers. Each tile fill, V dequant and K-scale conversion now serves 128 rows instead of 64, and v2's cross-warp
max / row-sum / P exchange and its pair barrier are gone. The V dequant (v2's layout and arithmetic, `ldmatrix.trans`)
and the lazy rescale (skipped when no alpha moved) are kept.

Registers: the accumulator is 128 registers. The hi/lo q pair is 64 KB for 128 rows, which does not fit next to the
ring. **q-lo lives in registers (32), q-hi in smem (32 KB)** and is read by `ldmatrix` once per group and tile.
255 registers with 44–52 B of spills (v1: 44 B, v2: 24 B); only 11–12 LDL remain in the loop.

### 2.2 Bit-exactness at every split count
v1's split rule assigns tiles per 64-row block (`t_lo = ntiles(block) · split / splits`), and the two 64-row halves
of a v3 CTA have different `ntiles`. The CTA streams the union of both halves' tile ranges. Each half (warps 0–3 /
4–7) computes only on its own v1 range and skips the other tiles uniformly per warp; the skipped warps still take part
in the loads and barriers. Every row therefore sees exactly v1's tiles, online-softmax steps and accumulation order.
Keys beyond half 0's `kend` are real data rather than zero-fill, but they are causally masked for all of half 0's
rows, so p = 0 and nothing changes.

The split count comes from the same heuristic as before (64-row programs), so it equals v2's. Checks:
- `qattn_test --pf-variants --v3`: `torch.equal` v1 vs v3 at splits 1–4, q_len 2048 and 1000, 2k–128k.
- `chunk_numerics --against` 32k and 128k (v2 reference vs v3, G = 4): bit-exact logits.
- `correctness --strict` PASS.

### 2.3 Pipelining (in-place V)
A separate 16 KB fp16 V tile left room for only 2 ring stages in exact mode (94.5 KB). The int8-q mode has no q-hi
in smem, and there 3 vs 2 stages measured −3.6% kernel time. The final exact kernel dequantizes V **in place into its
own stage's K+V bytes** (16 KB, exactly the fp16 tile):
- raw V words are loaded into registers before QK;
- a barrier follows once every warp has finished reading the stage;
- V is converted and stored, then a second barrier.

The q-lo staging then goes through the q-hi region in two phases, with hi words held in registers meanwhile. The
result is 3 stages in 95.5 KB, at the price of one more barrier per tile. Kernel −0.9% vs 2 stages (32k 8,152 → 8,077 µs,
128k 32,630 → 32,360; 4 runs, consistent), bit-exact. Default for the exact mode (`EXL3_QATTN_PF3_CFG=2` = 2-stage).
4 stages for the int8 modes exceed the per-block smem limit.

### 2.4 Short contexts
With one split, 384 CTAs (16 × 24) over 170 SMs with causal ragged lengths quantize worse than v2's 768. v3 exact is
5–12% *slower* at 2k–6k. So the exact v3 runs only where the heuristic splits the key range (≥ 8192 keys), and v2
runs below that. Both are bit-identical, so the switch point changes nothing numerically. The int8-q modes always
run v3: they are faster than v2 at every length (2k: 373 vs 384 µs).

### 2.5 Tried, neutral
- Adding the midpoint correction after the IMMA instead of as its accumulator init, to remove the quad MOVs: the MOVs
  turn into IADDs one for one; same instruction count, same time.
- The magic-number int→float conversion (accumulator init 0x4B400000 + corr), exact for |x| < 2^22: I2FP runs at
  ≥ 64/clk/SM on sm_120 (microbench: I2FP + FFMA + IADD at 69 elem/clk/SM, FFMA 130, IMAD 65, ex2 17). FADD + FADD
  is not cheaper than LEA + I2FP. Not built.
- `fma.rn.f32x2`: lowers to two FFMAs on sm_120 (packed fp32 is sm_100 only).

## 3. Kernel microbenchmark

`python -m bench.qattn_test --mode prefill --qlen 2048 --pf-variants --v3 --layers 4`, µs per layer and chunk at the
module's split count, random K/V with outlier channels (`results/kernels/r22_qattn_pf_v3.json`):

| context (q_len 2048) | splits | v1 | v2 | v3 exact | v3 int8 row | v3 int8 g32 |
|---|---|---|---|---|---|---|
| 2k | 1 | 421 | 393 | 422 (not used: v2 runs) | 373 (−5.1%) | 389 |
| 8k | 2 | 2,136 | 2,118 | 2,019 (−4.7%) | 1,723 (−18.6%) | 1,793 |
| 32k | 2 | 9,853 | 9,273 | **8,160 (−12.0%)** | **6,939 (−25.2%)** | 7,260 |
| 128k | 2 | 40,056 | 37,566 | **32,876 (−12.5%)** | **27,773 (−26.1%)** | 29,166 |

v1 = v2 = v3 exact (`torch.equal`) and v1 mode 1 = v3 int8 row at splits 1–4 in every row. Back-to-back runs drift
±1–2% under the cap.

Error vs exact fp32 attention (random data with outlier channels, 32k): exact 3.3e-5 mean; int8 row 1.7e-3, g32
1.3e-3. That is ~50× more per element on this adversarial data. On the real model it does not show above the noise
floor (§4); 08 saw the same for v1's mode 1.

## 4. Numerics of int8 q (track 2)

The single-int8 q is per row (absmax/127, H32 basis) or per (row, 32-group). Mode `row` equals v1's
`EXL3_QATTN_PF_MODE=1` bitwise, so v1 mode 1, v3 row and `EXL3OPT_QSIM=i8row` all describe the same numerics.

**Long context** (`python -m bench.attn_numerics`): production prefill of C tokens (INT8 GEMMs, G = 4), then the next
T tokens as one chunk. The tail's logits are compared to the exact path (hi/lo q). 4 windows at token offsets 0 /
24k / 48k / 72k. Yardsticks are equivalent attention implementations:
- Triton = FA2 over an fp16 dequantized copy;
- split1 = one key split instead of two, i.e. only the fp32 merge order changes.

`results/numerics/r22_attn_numerics_tail{2048,256}.json`; mean of 4 windows (max KL = max over windows):

| tail 2048 (production: tail on INT8 GEMMs) | 16k mean KL / top-1 / ΔPPL | 32k | 128k |
|---|---|---|---|
| int8 row | 2.97e-3 / 0.977 / +0.29% | 3.13e-3 / 0.978 / −0.06% | 3.13e-3 / 0.982 / −0.11% |
| int8 g32 | 3.02e-3 / 0.980 / +0.12% | 3.14e-3 / 0.978 / +0.05% | 3.13e-3 / 0.981 / −0.21% |
| yardstick: Triton | 2.96e-3 / 0.980 / +0.10% | 3.07e-3 / 0.978 / −0.10% | 3.18e-3 / 0.982 / −0.01% |
| yardstick: split1 | 2.99e-3 / 0.978 / −0.03% | 3.13e-3 / 0.979 / −0.06% | 3.11e-3 / 0.982 / −0.01% |

| tail 256 (FP16 GEMMs: lower floor) | 16k | 32k | 128k |
|---|---|---|---|
| int8 row | 2.89e-4 / 0.996 / +0.13% | 3.70e-4 / 0.990 / +0.02% | 3.28e-4 / 0.993 / +0.07% |
| int8 g32 | 2.66e-4 / 0.991 / +0.24% | 3.64e-4 / 0.994 / −0.03% | 3.40e-4 / 0.992 / +0.03% |
| yardstick: Triton | 2.67e-4 / 0.996 / +0.12% | 3.20e-4 / 0.994 / +0.03% | 3.34e-4 / 0.992 / +0.16% |
| yardstick: split1 | 2.73e-4 / 0.996 / +0.04% | 3.45e-4 / 0.995 / −0.03% | 2.93e-4 / 0.992 / −0.00% |

p99 KL is 0.025–0.032 at tail 2048 and 0.0022–0.0035 at tail 256 for all four variants. Max KL is within the
yardsticks' range too.
- **The noise floor is set by amplification, not by attention error.** A pure merge-order change (split1) costs as
  much KL as Triton or int8 q. With a 2048-token tail the INT8 activation quantization of the tail's own GEMMs
  amplifies any rounding change to ~3e-3, the same size as the accepted INT8-vs-FP16 KL.
- int8 row and g32 are indistinguishable from the yardsticks at every context and both tails. Per-group scales buy
  nothing measurable and cost 3–5% kernel time (one more multiply per score and group), so `row` is the better
  option.

**Correctness suite** vs the stored exact reference (`bench correctness`, 512-row prefill + decode/verify on its
cache):

| | prefill KL / top-1 | decode KL | verify KL | MTP / plain greedy |
|---|---|---|---|---|
| int8 row | 1.49e-4 / 0.997 | 3.49e-3 | 3.87e-3 | differ at 6 / 92 / 6 |
| int8 g32 | 1.36e-4 / 0.998 | 3.41e-3 | 3.83e-3 | identical / identical / 6 |
| yardstick: Triton prefill | 1.28e-4 / 0.996 | 3.38e-3 | 3.21e-3 | 6 / identical / identical |

The decode/verify segments amplify any prefill rounding change: 08 measured 2.5–3.1e-3 for split-count or
fp32-reference changes. int8 row is at the top of that band; the single-sample spread is ±15%.

With the exact default, the stored reference is unchanged and `--strict` passes. A reference regenerated with int8
row as default was rolled back with the default.

## 5. Power cap, decode / MTP

**Clock probes** (`bench/clock_probe.py`, 2 rounds alternating, `results/prefill_ab/r22_clock_probe.jsonl`):

| | attention ms (32k / 128k) | MHz in attention | GEMM segments ms (32k / 128k) | MHz in GEMMs | probed tok/s |
|---|---|---|---|---|---|
| v2 | 1,278 / 19,985 | 2,614 / 2,646 | 4,310 / 16,897 | 2,338 / 2,392 | 5,878 / 3,553 |
| v3 exact (2-stage) | 1,151 / 17,659 | 2,621 / 2,651 | 4,283 / 16,858 | 2,351 / 2,401 | 6,029 / 3,796 |
| v3 int8 row | 977 / 14,904 | 2,620 / 2,651 | 4,284 / 16,888 | 2,352 / 2,396 | 6,227 / 4,120 |

Unlike 18 and 20, the power cap takes nothing back. Attention time drops 10–12% (exact) and 24–25% (int8 row) at an
unchanged SM clock, and the GEMM segments run at the same or a slightly higher clock. The saving is energy per
attention FLOP, which 19 identified as the lever. Scaling 19's 2.9 pJ/FLOP at 28–36k by the attention time at equal
power and clock gives ≈ 2.6 (exact) and ≈ 2.2 pJ/FLOP (int8 row); ninfer is at 1.85.

**Decode / MTP.** Decode and verify never run the prefill kernel.
- **Exact default:** prompts under 8k run v2, and longer ones run v3, which is bit-identical. Every MTP output is
  therefore unchanged. Quick suite vs `baseline_v154` (`results/20261006T191448Z_r22-v3.json`): decode bs1 / S = 5 /
  MTP e2e +0.2…+0.3% (neutral), MTP acceptance and greedy outputs identical. `correctness --strict` PASS.
- **int8 row**, quick suite vs `baseline_v154` (`results/20261006T185833Z_r22-v3q8.json`): decode, verify and TTFT
  are neutral, but MTP greedy outputs change for 2 of 3 prompts (prompt prefill numerics). Acceptance: code 0.691 →
  0.678, prose 0.396 → 0.365, reasoning equal; MTP e2e −2.1%.
- **`bench spec`, MTP4, 12 prompts × 512** at the production cache, one process each
  (`results/spec/*_r22_exl3_*.json`):

| prefill attention | e2e tok/s | τ | paired Δτ vs exact (mean ± sem, range) | 32k context: τ / decode tok/s |
|---|---|---|---|---|
| exact (`EXL3_QATTN_PF_Q8=0`) | 184.3 | 3.291 | — | 2.78 / 151.8 |
| int8 row | 181.3 | 3.235 | −0.041 ± 0.023 [−0.20, +0.08] | 2.80 / 152.6 |
| yardstick: Triton prefill | 182.4 | 3.256 | −0.019 ± 0.038 [−0.24, +0.31] | 2.81 / 153.5 |

Any prefill rounding change reshuffles the greedy continuations and with them τ by up to ±0.3 per prompt (Triton). The
int8-row mean shift is 1.8 standard errors, from one realization. That is not enough to call it either noise or a
real loss of 1.2% MTP throughput on short prompts, where prefill is negligible. At 32k int8 row is as good as the
exact path. **Decision for the user:** turn `EXL3_QATTN_PF_Q8=row` on (+5.7% prefill at 32k, +15.9% at 128k), or
first run a larger acceptance study, e.g. several prompt sets or `ndt` 3–5.

## 6. Not done / follow-ups
- **The per-32-group K promotion is the remaining cost** (~1/3 of the loop). A per-key K scale, as in ninfer's format,
  would remove it but is a cache-format change (decode kernels and cache writer included) that needs its own KL
  study.
- 64-key tiles would halve the per-tile overhead (scale conversion, barriers, max shuffles). They are not
  bit-identical to v1/v2 because of different online-softmax steps, but would be acceptable on the int8-q path.
- TMA (2 × 128-byte swizzled boxes per K/V tile) instead of 1,088 cp.async per tile: ~60 fewer instructions per warp
  tile, and frees address registers.
- head_dim 128 has no v2/v3 instance (v1 runs it).
- v3 exact at one split: a split heuristic for 128-row CTAs could make v3 win below 8k as well, but would change the
  split count and so the fp32 merge order vs v2.
