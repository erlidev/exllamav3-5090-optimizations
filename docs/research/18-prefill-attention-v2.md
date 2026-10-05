# 18 — Prefill attention v2 on the 8-bit KV cache (HANDOFF items 5 and 7)

**Result.** Kept, default on for sm_12x (head_dim 256): `qattn_prefill2_kernel` (`exllamav3_ext/qattn/qattn_prefill_v2.cu`).
**Bit-identical** to the v1 kernel at every split count (outputs `torch.equal` at 1–4 key splits, q_len 2048 and 1000,
contexts 2k–128k; `correctness --strict` bit-exact). Kernel time −4…−7% (microbench, same split count; −6% in-model at 32k).
Prefill (paired ABAB vs v1): **+3.4% at 128k**, +1.4% at 32k, +0.5% at 8k, 2k unchanged. `EXL3_QATTN_PF_V2=0` keeps v1; `EXL3_QATTN_PREFILL=0` still disables the qattn
prefill path altogether (Triton).

| prefill tok/s (ABAB, 3 rounds, `--separate`) | 2k | 8k | 32k | 128k |
|---|---|---|---|---|
| qattn v1 (`EXL3_QATTN_PF_V2=0`, before) | 6,628 | 6,849 | 5,708 | 3,404 |
| **qattn v2 (default)** | 6,631 | **6,881** | **5,789** | **3,521** |
| Triton (`EXL3_QATTN_PREFILL=0`) | 6,624 | 6,817 | 5,619 | 3,246 |
| Δ v2 vs v1, median [min, max] | −0.1% [−1.3, +0.4] | +0.5% [−1.1, +0.5] | **+1.4%** [−0.0, +1.4] | **+3.4%** [+2.6, +3.5] |
| Δ Triton vs v1 | −0.1% [−2.0, +0.1] | −0.5% [−2.2, −0.3] | −1.6% [−3.2, −1.5] | −4.6% [−5.7, −4.5] |

`results/prefill_ab/r18_pfv2_ab.jsonl` (v1 / v2 / Triton alternating, 2 reps per length per process, GPU idle and
42 °C at the start). The v1 medians match the HANDOFF baseline (6,661 / 6,860 / 5,718 / 3,408) within 0.5%. The
128k gain (+3.4%) is about half the kernel gain × the kernel's 53% share (≈ +3.6%); 08 estimated +4–8% before the
power-cap behaviour (§3) was understood.

## 1. Profile of the v1 kernel

- **Time share** (nsys, one `prefill_ab --separate` pass incl. warmup, G = 4): the qattn prefill kernel is **52.8%** of
  GPU kernel time in a 128k prefill (21.6 of 41.0 s) and **18.5%** at 32k (1.47 of 7.9 s; the INT8 GEMMs are 61% there).
  `results/scratch/r18/nsys_base_*` (not committed).
- **Resources** (ptxas): 128 threads, 255 registers with 44 B of spills, 86 KB dynamic smem → 1 CTA per SM, i.e.
  **4 warps per SM, one per scheduler**. The fp32 accumulator alone is 128 registers per thread (16 rows × 256 dims per
  warp), which is why a second CTA or more warps could not fit.
- **Throughput:** 171–174 TFLOPS at 32k/128k (`bench.qattn_test --mode prefill`, 9.3 / 38.4 ms per layer and chunk).
  Measured MMA peaks (04): INT8 985 TOPS, fp16·fp32-acc 242 TFLOPS unthrottled; under the 475 W cap 522 / 190. QK^T
  costs 2 IMMAs per 32-key step (hi/lo q), PV one fp32-acc HMMA per 16 keys; at the capped rates the tensor work alone
  is ~81% of the v1 kernel time — little headroom without a cheaper MMA format.
- **Counters:** Nsight Compute is blocked (`ERR_NVGPUCTRPERM`; the host has `RmProfilingAdminOnly: 1`), so achieved
  issue/smem utilization could not be read directly; the numbers above come from ptxas, nsys and CUDA events.
- **Power:** while the kernel runs at 128k the board sits at 470–490 W with clock-event reason 0x4 (SW power cap),
  SM clock 2.6–2.8 GHz. The kernel is power-capped, not latency-bound in the classic sense: removing instructions and
  shared-memory traffic is what can still help.

## 2. Design of v2

Same grid (64 query rows of one head per CTA, heavy blocks first), same split heuristic and partial/merge path, same
q prep (H32 rotation, 16-bit fixed point split into hi/lo int8), same 32-key tiles. Changes:

1. **8 warps per 64 rows (2 per scheduler).** Warp (rb, h): rows 16 rb…16 rb + 15. QK^T: keys 16 h…16 h + 15 of the
   tile. PV: output groups 4 h…4 h + 3 (thread lid holds the whole 32-dim group 4 h + lid, so the inverse H32 still
   runs in registers). Accumulator 64 registers instead of 128.
2. **Exact cross-warp softmax.** The two warps of a row block exchange row maxima (max is exact), the per-n-tile
   pair sums `s[n][0] + s[n][1]` (each warp sums its own) and the P fragments through smem; every thread then rebuilds
   v1's row sum in v1's order `(((0 + p0) + p1) + p2) + p3` and the same `l = l * alpha + ls` FFMA. alpha, P and the
   PV accumulation order per element (keys 0–15, then 16–31) are unchanged, so outputs are bit-identical.
3. **V dequantized once per tile** into an fp16 tile in smem (16 KB, permuted output-dim order, XOR-swizzled 16-byte
   chunks), read with `ldmatrix.trans`; each value is the same `__hfma2(raw − 128, s, s/2)`. v1 converted every V byte
   in each of the 4 warps (4× redundant prmt/hsub2/hfma2). Thread mapping and swizzles are bank-conflict-free for the
   raw loads, the 16-byte stores and the ldmatrix rows.
4. **q fragments in registers** (64 registers; the 32 KB q staging buffer aliases the last cp.async stage + the V tile,
   freeing smem for a 3-deep ring). q in smem (2 stages) was **9% slower** than v1 — every tile re-reads 8 KB of q per
   warp, and smem traffic costs power.
5. **K scales as fp32 per warp** (one 8-byte smem load per promotion instead of two fp16 loads + two conversions) and
   **lazy rescale**: `acc *= alpha` is skipped when every alpha in the warp is exactly 1.0 (`x * 1.0f == x`).

Resources: 256 threads, 255 registers (≤ 24 B spills), 82 KB smem, 1 CTA/SM. Config sweep (`EXL3_QATTN_PF2_CFG`,
microbench, v2 vs v1 time): 3 stages + q in registers (default) +2.5 / +2.5 / +5.0% at 8k / 32k / 128k before step 5,
4 stages +4.4 / +4.2 / +5.5% (noise-level difference), 2 stages + q in smem −9 / −11 / −8%. Step 5: 128k +6.7%, 2k +7.5%.
Tried and dropped: per-row q-correction terms in registers instead of smem (neutral to −1%), forcing 1–4 key splits
(identical times at 32k/128k: the kernel is throughput/power-bound, wave quantization does not matter).

Microbench (`python -m bench.qattn_test --mode prefill --qlen 2048,1000 --pf-variants --layers 4`, v1 → v2 µs per
layer and chunk at the module's split count, outputs bit-identical at splits 1–4 in every row;
`results/kernels/r18_qattn_pf_v1_v2.json`, final kernel):

| context | q_len 2048 | q_len 1000 |
|---|---|---|
| 2k | 421 → 392 (+7.4%) | 330 → 311 (+6.1%) |
| 8k | 2,137 → 2,062 (+3.7%) | 1,160 → 1,116 (+3.9%) |
| 32k | 9,783 → 9,249 (+5.8%) | 4,653 → 4,614 (+0.8%) |
| 128k | 39,967 → 37,370 (+6.9%) | 19,561 → 18,379 (+6.4%) |

Back-to-back microbench runs are power-capped and drift ±2% between runs (an earlier run had 32k at +2.3%); in-model (probe runs, §3) attention time per 32k prefill drops 5.9% (1,331 → 1,253 ms).

## 3. Why the GEMMs slow down with the qattn kernel (power cap)

08 saw the INT8 GEMMs run 4–9% slower when qattn replaced Triton. NVML / nvidia-smi refresh clocks and power only every
~500 ms on this driver, so I added an in-stream probe (`bench/clock_probe.py`): a 1-thread kernel spinning 8,192 SM
cycles between `%globaltimer` reads gives the SM clock at that point of the stream; probes sit before/after every
prefill attention call and before every Linear forward, so consecutive probes also time each segment. Separate-length
prefill, G = 4, 2 rounds alternating Triton (`EXL3_QATTN_PREFILL=0`) / v1 / v2 (`results/scratch/r18/probe_ab.jsonl`):

| 32k prefill | attention ms | GEMM segments ms | SM MHz in GEMM segments | MHz at attention end | probed tok/s |
|---|---|---|---|---|---|
| Triton | 1,469 | 4,215 | 2,529 | 2,730 | 5,799 / 5,741 |
| qattn v1 | 1,331 | 4,298 (+2.0%) | 2,459 (−2.8%) | 2,624 | 5,845 / 5,793 |
| qattn v2 | 1,253 | 4,308 (+2.2%) | 2,451 (−3.1%) | 2,628 | 5,919 / 5,863 |

- The clock difference is the same in every time-since-attention bucket (0–2 ms, 2–20 ms, 20–100 ms after the last
  attention call: 2,480 / 2,456 / 2,448 MHz with v1 vs 2,567 / 2,528 / 2,513 with Triton). It is **not a transient
  after the attention kernel**, but a lower clock across the whole layer.
- The clock falls *during* the qattn kernel (2,757 MHz at its start → 2,624 at its end; Triton: 2,773 → 2,730).
- Under nsys (whose timeline gaps change the power picture) the kernels right after attention take identical time in
  all three variants: o_proj IGEMM 286.9 / 287.1 / 286.6 µs, gate/up IGEMM 812 / 812 / 811 µs; all non-attention
  kernels 6,532 / 6,531 / 6,516 ms per 32k run (+0.2%).
- At 8k (attention ≈ 8% of the time) there is no consistent difference (GEMM segments 1,091 / 1,071 / 1,077 ms,
  clocks within 20 MHz).

**Interpretation:** the board is at the 475 W cap throughout prefill, and the firmware sets the clock from power averaged
over a window much longer than one kernel. The qattn kernel does more work per second than Triton's (it is 9–15% faster
at the same clock), so it draws more power. The controller then lowers the clock for everything in the window,
including the GEMMs. Nothing is "triggered" at the attention→GEMM boundary; the attention speedup is partly paid back
from a shared energy budget. The net is still positive (v2 +2.1% probed tok/s over Triton at 32k).

**Mitigations:** none that are software-only and exact. What helps is **less energy per attention FLOP** (v2's fewer
instructions and less smem traffic; further: single-int8 q, 08 §5 #2, which needs a KL study) and, outside the code,
**raising the power limit** (HANDOFF item 9). Clock locking (`nvidia-smi -lgc`) needs root and would only move the cap.
Interleaving attention with GEMMs (other chunks' work) would not change the energy per token either.

## 4. Item 7 — qattn prefill at short context

08 had the qattn prefill at −0.9% vs Triton at 2k (one chunk, no past), which left open whether to gate it by context
length. With v2, Triton vs qattn, 4 rounds, 4 reps per length (`results/prefill_ab/r18_item7_short_ab.jsonl`):
2k 6,707 vs 6,696 tok/s, **Triton −0.2% [−0.5, −0.1]** (slower in every round); 8k −0.8% [−0.9, −0.8]. In the 3-way A/B
above: 2k −0.1%, then −0.5 / −1.6 / −4.6%. **qattn is neutral-or-better at every length, there is no crossover, and
item 7 resolves itself: keep it on everywhere; no context-length gating needed.** (It was already more accurate and
needs no fp16 staging copy.)

## 5. Correctness, decode/MTP

- Kernel level: v1 vs v2 `torch.equal` at 1, 2, 3, 4 splits for q_len 2048 and 1000 at 2k / 8k / 32k / 128k (random
  K/V with outlier channels, shuffled pages); error vs exact fp32 attention unchanged (mean 2.3e-5…8.1e-5).
- `python -m bench correctness --strict`: **PASS, bit-exact** (prefill / decode / verify segments KL 0, max |Δlogit| 0;
  greedy MTP and plain generations identical; `results/correctness/20261005T231647Z_r18-pfv2.json`).
- Quick suite vs `baseline_v154.json` (`results/20261005T231649Z_r18-pfv2.json`): decode bs1 0 / 4k / 32k +0.1%,
  S = 5 verify +0.1…+0.2%, MTP decode / e2e +0.1% (all neutral), MTP acceptance and greedy outputs identical. Its
  prefill rows (+0.8 / +6.7 / +8.8%) include 17's layer-major groups and the suite's thermal state; the ABAB above is
  the number for this change. Decode and verify never touch the prefill kernel.
- VRAM: unchanged (same partial buffers; smem 86 → 82 KB per CTA).

## 6. Not done / follow-ups
- head_dim 128 (v1 still runs it): with half the dims per warp a thread holds half a group, so the inverse H32
  needs one cross-lane butterfly stage. Straightforward, but no test model uses hd 128 with an 8-bit cache here.
- Less energy per attention FLOP is the remaining lever under the cap: single-int8 q with per-(row, 32-group) scales
  (08 §5 #2, kernel ~−15%, needs a KL study), or f16-accumulate PV (rejected in 08 for numerics + flush cost).
- `prefill_ab --separate` with a longest length below `G × 2048` (e.g. `--lengths 2048,4096` at G = 4) trips the
  recurrent-position assert in its warmup pass (`stop = max(2, G) * 2048` > length). Harness bug, not fixed here.
- Tools: `bench/clock_probe.py` (in-stream SM clock / segment timing; NVML is too coarse at 500 ms) and
  `bench.qattn_test --pf-variants`.
