# 14 — Small-M GEMV for the speculative verify (13 §5 #1b + #1)

**Result.** The MTP verify forward (M = draft length + 1 rows) now streams each weight matrix once for all rows through
the int8 per-slice-scale ("sq") GEMV of 02, with the per-row products on the tensor cores. It runs on sm_12x for
3 ≤ m ≤ 6 and replaces the autotuned fp16 tensor-core GEMM there.

| metric (same build, path toggled with `EXL3_GEMV_SMALLM=0`) | off | on | Δ |
|---|---|---|---|
| MTP4 e2e, 12 prompts × 512 tok (`bench spec`, 3 reps, spread ≤ 0.1%) | 161.2 | **170.7** | **+5.9%** |
| MTP5 e2e | 162.6 | 170.0 | +4.6% |
| MTP6 e2e (verify m = 7, above the default cap) | 161.3 | 161.7 | neutral (forcing m ≤ 8: 159.6, −1.0%) |
| MTP4 decode at 32k context (4 prompts × 384 tok, 2 repeats, identical) | 132.4 | **138.3** | **+4.4%** (tau 2.753 → 2.723) |
| S=5 verify fwd/s @0 / @32k (`fwd_ab`, 3 alternating rounds) | 61.74 / 59.16 | 66.34 / 63.25 | +7.4% / +6.9% |
| S=6 verify fwd/s @0 / @32k | 60.86 / 56.55 | 64.03 / 59.33 | +5.2% / +4.9% |
| M=1 decode fwd/s @0 / @32k | 76.04 / 72.03 | 76.04 / 72.04 | 0.0% (code path unchanged) |
| MTP4 round wall @0 / @32k (`mtp_profile` timer) | 19.70 / 20.79 ms | 18.56 / 19.65 ms | −1.14 ms (−5.8% / −5.5%) |
| verify GPU busy @0 (profiled) | 15.74 ms | 14.60 ms | −1.14 ms; now +2.0 ms over an M=1 step (was +3.15) |
| prefill 2k / 8k (`prefill_ab`, 2 rounds) | 6650 / 6349 | 6650 / 6348 | 0.0% |

Step 0 (PDL + L2 prefetch for the cooperative fp16 GEMM / MGEMM / QTIP GEMV) is a separate commit. It is bit-exact and
only +0.2% on the S=5 forward (paired, range +0.1…+0.2%), and it stays active in both columns above.

Correctness:
- Prefill and decode logits stay bit-exact. With `EXL3_GEMV_SMALLM=0` the whole `correctness --strict` gate passes.
- The verify segment now uses decode's int8-activation numerics. Against the stored reference (fp16 verify GEMMs) it
  gives top-1 0.994, mean KL 2.1e-3 and PPL +0.85% on 160 tokens. That is just over the default 2e-3 KL gate.
- For scale, decode's own int8 vs fp16 difference on the same harness (`EXL3_INT8_GEMV=0`) is top-1 0.992, KL 1.5e-3.
- MTP greedy generation stays lossless apart from near-ties:
  - At every draft length, every divergence from plain greedy takes plain's 2nd choice, at a top-2 probability gap
    ≤ 0.053 (old path: ≤ 0.043).
  - Most divergences fall at the same positions as with the old path. The one at code position 6 is the same
    near-tie (0.499 / 0.483) where plain decode itself flips between int8 and fp16.
  - Tau is unchanged: 3.291 vs 3.291 at MTP4.

## 1. Why M=5 was slow (13 §1a, re-measured)
- `exl3_gemm` takes the int8 sq GEMV only for m ≤ 2. At m ≥ 3 it falls to the QTIP GEMV (some K4 shapes) or the
  autotuned fp16 `exl3_gemm_kernel` / `exl3_mgemm_kernel`.
- L2-cold kernel time at M=5 vs M=1, baseline `results/kernels/20261004T172012Z_smallm-base.json`:
  - +25–50% on mid-size layers;
  - flat from M=3 to M=8 (the fp16 kernel is not weight-bound here).
- M=2 on the sq kernel costs only +1–3 µs over M=1.

## 2. What was built (`exl3_gemv_int8_kernel.cuh`, `exl3_gemv_int8.cu`, instances `comp_units/exl3_gemv_int8_inst_sq_*.cu`)
New `exl3_gemv_int8_sq_kernel<bits, M>` instances for M = 3..8, all bit widths (K1–K6 and the half-integer rates
1.5/2.5/3.5), fp16/fp32 output, plain int8 mode. The M ≤ 2 instances compile to the same code as before (register
counts 47/48/61/63/64 unchanged, decode bit-exact). Their only shared change is the workspace prefix, which now reserves
per-slice scales for 8 rows.

1. **Row products on the tensor cores.**
   - The mul1 codebook word `x * 0x83DCD12D` is 4 unsigned bytes whose sum is the codebook value; the M=1 kernel
     multiplies it by an int8 activation splat with one dp4a per weight per row.
   - `mma.m16n8k32.u8.s8.s32` does the same for 16 columns × 8 rows × 8 weights. A = the decoded words
     (one weight = 4 k-bytes), B = the activation byte-splats.
   - EXL3 tiles are stored in m16n8k16 fragment order, so a fixed k-permutation maps them onto the k32 MMA: weight
     slot j ↔ k = 2j (j < 4) or 2(j−4)+1, plus 8 for the second MMA.
   - Two MMAs per tile row replace 16 × M dp4a per lane. The int32 sums are exact, i.e. identical to the dp4a chains.
   - First try, plain multi-row dp4a: ALU-bound. It won only at M=3 and was 15–40% slower than the fp16 kernel at M=5
     (`..._smallm-v1-mb3.json`).
2. **Activations staged as int8 bytes.**
   - Rows are padded by 16 bytes, so the 8 rows' B-fragment loads hit distinct banks.
   - Byte-splatted with one multiply when the fragment is built.
   - Smem is 4× smaller than the M=1 kernel's uint32 splats. That matters: with M row regions, residency collapsed
     (two-wave launches at M ≥ 6).
3. **Parallel multi-row staging.**
   - One Hadamard pass over rows × 128-spans, with each warp's 4 spans' global loads issued before any transform.
   - The per-row slice max is folded in (smem `atomicMax` on non-negative float bits; order-independent).
   - One quantize pass. Arithmetic per element is that of `had_hf_r_128_inner` plus the M=1 staging.
4. **Warp-per-row split-K combine.**
   - Each warp combines one row for all 256 columns, lane = 8 columns (two 16-byte loads per slice).
   - Per element, the slice-ordered arithmetic is the same as in the M=1 epilogue.
   - The epilogue tmp buffer and the per-slice scales share smem with the dead row-half staging region.
5. **Occupancy.**
   - Pinned at 2 blocks/SM (128 registers): no spills, and the host checks that the grid it decomposes for is actually
     co-resident.
   - At 64 or 80 registers the MMA loop reloaded its state from local memory every iteration: +20–200% (sweep 0.4 below).
6. **Dispatch.**
   - `exl3_gemv_int8` sends 3 ≤ m ≤ `exl3_gemv_int8_sq_max_m()` to the sq kernel. That is 6 on compute capability 12.x
     and 2 elsewhere.
   - `EXL3_GEMV_SMALLM=0` disables it; `=N` caps m ≤ N (2..8) on any arch.
   - The fused same-input MGEMM bundles (GDN qkv+z, attention k+v) are untouched. They run the fp16 MGEMM at M=5, as
     they already do at M=1 (1.39 ms of the 14.6 ms verify).

**Crossover (keyed on m and device only).** Measured for every layer class of the model: K3/K4/K5/K6, n = 1024 … 248320,
k = 5120 / 6144 / 17408.
- m = 3..6: faster on every shape, except K5 gate at m = 6 (+3%).
- m = 8: mixed, −7…+9%. Per-row staging and the split-K combine grow with m, while the fp16 kernel is flat.

An m-only cap of 6 captures all of it. A finer shape rule would only matter for m = 7–8, where e2e MTP6 with m ≤ 8 lost
1%.

### Kernel microbench (L2-cold µs, `bench kernels`; base → new, `results/kernels/20261004T220429Z_smallm-v2.json` vs `..._172012Z_smallm-base.json`, new run with `EXL3_GEMV_SMALLM=8`)
| layer | M=1 | M=2 | M=4 | M=5 | M=6 | M=8 | GB/s @M=5 new |
|---|---|---|---|---|---|---|---|
| gdn qkv K4 5120×10240 | 20.3 → 20.6 | 22.8 → 22.8 | 27.5 → 23.3 | 26.0 → **24.3** | 26.0 → 25.1 | 26.7 → 27.0 | 1081 |
| gdn z K5 5120×6144 | 17.6 → 17.5 | 19.0 → 19.0 | 21.3 → 20.3 | 21.9 → **20.2** | 22.2 → 21.2 | 22.5 → 23.9 | 975 |
| gdn out K5 6144×5120 | 18.1 → 18.0 | 19.8 → 19.8 | 22.6 → 20.6 | 22.6 → **21.3** | 22.7 → 21.4 | 23.2 → 24.4 | 926 |
| attn q K4 5120×12288 | 23.1 → 23.3 | 25.4 → 25.4 | 28.9 → 26.2 | 29.0 → **26.9** | 29.1 → 27.7 | 29.4 → 29.6 | 1171 |
| attn k/v K6 5120×1024 | 11.4 → 11.2 | 13.5 → 13.5 | 16.5 → 14.9 | 16.7 → **15.1** | 16.7 → 15.5 | 16.7 → 16.5 | 262 |
| attn o K5 6144×5120 | 17.9 → 17.8 | 19.4 → 19.4 | 22.5 → 20.9 | 22.8 → **21.1** | 23.0 → 21.7 | 23.2 → 24.8 | 934 |
| mlp gate/up K3 5120×17408 | 25.9 → 26.0 | 27.4 → 27.4 | 35.2 → 30.2 | 34.9 → **28.7** | 35.4 → 30.0 | 35.7 → 33.3 | 1163 |
| mlp down K4 17408×5120 | 31.2 → 31.9 | 34.0 → 33.7 | 40.1 → 35.8 | 39.3 → **37.4** | 40.0 → 39.4 | 41.4 → 40.6 | 1194 |
| gdn qkv K5 5120×10240 | 25.7 → 25.9 | 28.0 → 28.1 | 30.6 → 27.6 | 30.9 → **27.9** | 31.3 → 28.9 | 31.5 → 31.9 | 1177 |
| mlp gate K5 5120×17408 | 38.6 → 39.0 | 40.3 → 40.4 | 42.1 → 42.1 | 41.5 → **41.1** | 41.6 → 42.9 | 41.8 → 45.2 | 1356 |
| mlp down K5 17408×5120 | 41.1 → 40.7 | 41.4 → 42.1 | 47.9 → 43.7 | 46.7 → **43.6** | 48.0 → 45.5 | 47.2 → 49.4 | 1278 |
| lm_head K5 5120×248320 | 497 → 496 | 523 → 522 | 535 → 535 | 538 → **520** | 539 → 526 | 540 → 555 | 1529 |

- M=1/M=2 run the unchanged kernels. The +0.7 µs on down K4 M=1 is within run-to-run spread here, and the in-model
  M=1 decode A/B is 0.0%.
- The M=5 microbench saves 1.5–6 µs per call, ~0.9 ms per verify over ~300 calls. In-model the verify drops 1.14 ms:
  PDL overlap at kernel boundaries adds to it.
- The profile's kernel-sum barely moves (13.44 → 13.35 ms) because PDL kernels start early and spin in
  `griddepcontrol.wait`. The union busy time is the measure.

## 3. Numerics
- The sq kernel quantizes activations to int8 per k-slice (32–64 rows), exactly as decode does.
- `bench.smallm_test` checks it on real layers:
  - Relative RMS vs the dequantized fp32 product is 0.70–0.85% at every M, the same as M=1.
  - Rows with the same k-slicing as an M=1 call are bit-identical to that call (k/v at every M; the M=1 path is
    exact).
  - The shared workspace counters are left clean.
- **Rejected: bit-identical rows to decode** (`..._smallm-final2.json`, `..._smallm-final3.json`).
  - Variant 1: decompose with the M=1 kernel's grid, which made every linear row of the verify bit-identical to a
    decode call. Verify KL vs reference 1.6e-3, PPL +0.33%.
  - Variant 2: launch only the resident blocks over that decomposition.
  - Both cost +5–25% kernel time on the big layers (qkv K4 M=5: 32 vs 24 µs). The M=1 slicing has 2× the units, and
    staging and combine scale with units × M.
  - The rest of the verify (attention, GDN at M=5) differs from decode anyway.

## 4. Generality / reuse
- Model-agnostic: any EXL3 mul1 linear with K ≤ 6 (`exl3_gemv_int8_max_k`), n % 256 == 0, k % 128 == 0, called with
  3..6 rows.
- So it covers MTP / DFlash verify, bs 3–6 decode and the shared experts of MoE models with m ≤ 6.
- **Dense / MoE reuse:**
  - The MMA unit (`gemv_int8_pair_row_mma` / `gemv_int8_pair_tail_mma`) and the multi-row staging are building blocks
    that take a weight pointer and an activation region.
  - An expert-batched variant would map (expert, slice, 256-column group) to units, with the rows of each expert
    gathered into its own int8 region: up to 8 tokens per expert per MMA.
  - The per-slice scales and the completion counter would become per (expert, column group). The kernel
    decomposition is the only part to generalize.
- The fused MGEMM bundles are the next candidate: a multi-matrix sq launch, as in 02 §6.2, would also cover M=1.

## 5. Tried and rejected (in LOG)
- 0.1 Plain multi-row dp4a (M=3..8): ALU-bound. M=5 +15–40% vs the fp16 kernel; M=8 up to +150%.
- 0.2 uint32 splats + static scale table: residency spiral (4 → 1 blocks/SM at M ≥ 6); two-wave launches.
- 0.3 `__noinline__` staging/epilogue to cut register pressure: stack frames 136–224 B, slower. Worse, the completion
  counters were left non-zero after some launches (found by `smallm_test` + a counter check): the last block of a
  column group did not run the combine. It was not reproducible under compute-sanitizer (memcheck / racecheck /
  synccheck clean) and went away when inlined. Root cause not identified; the code is inlined.
- 0.4 Register pin 4 / 3 / 2 blocks/SM: 64 and 80 registers spill inside the MMA loop. 2 blocks/SM (128 registers)
  is the only spill-free and fastest setting.
- 0.5 M=1-identical slicing (§3). 0.6 Default cap 8 (MTP6 e2e −1%).

## 6. Next
- The verify is still 2.0 ms above an M=1 step: GDN history writes 0.6, fused MGEMM bundles at M=5 (1.39 ms, also slow
  at M=1), and per-row staging/combine.
- 13 §5 #2–#7 are unchanged and stack with this.
- MTP5 no longer beats MTP4 here (170.0 vs 170.7): each extra draft position still costs ~0.7 ms (draft head + MTP layer
  + idle). It needs #2/#4 (13 §5) before longer drafts pay.
