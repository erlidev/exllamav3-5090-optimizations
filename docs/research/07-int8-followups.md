# 07 — INT8 prefill follow-ups: reconstruct, block scales, shared quantization, weight cache

Context: `06` made W8A8 INT8 the default prefill path on sm_120 (KL 3.0e-3 vs FP16, user-approved). At 8k it ran
~6.2k tok/s against ninfer's ~11.6k under the same 475 W cap. This round worked through `06` §6: the per-chunk weight
reconstruct (13.5% of 8k prefill), the block-scale overhead in the INT8 GEMM (~8% vs the no-scale mainloop), sharing
one activation quantization across sibling projections, and whatever else the 8k nsys breakdown showed.
Production config (user decision during this round): **all-INT8 without a layer policy, chunk 2048** (`LOG`). All A/Bs
below run that config.

**Result.** Both kept default changes are bit-identical to the `06` path: the same logits, the same KL vs FP16.

| prefill tok/s, all-INT8 | 2k | 8k | 32k | 64k | 128k |
|---|---|---|---|---|---|
| before: full suite `results/20261003T160424Z_baseline_int8_full.json` | 6,912 | 6,222 | 5,167 | 4,247 | 3,092 |
| after: full suite `results/20261003T165524Z_int8fu_full.json` | 7,239 | 6,475 | 5,336 | 4,356 | 3,148 |
| Δ (full suites, noise ±2%) | +4.7% | +4.1% | +3.3% | +2.6% | +1.8% |
| **paired ABAB, all kept changes vs old kernels** (`int8fu_combined*_ab.jsonl`) | **+5.0%** [+4.8, +5.3] | **+4.6%** [+4.6, +5.0] | **+3.9%** [+3.9, +4.1] | — | **+2.2%** [+2.2, +2.3] |
| + opt-in 8 GiB INT8 weight cache (§4, paired vs off) | +3.3% | +3.3% | +2.7% | — | +1.4% |

Decode, verify, batch decode, MTP and plain generation are unchanged (full suite, all within noise; greedy outputs and
MTP acceptance identical). `correctness --strict` passes after every step, and `chunk_numerics --int8-ab`
(8k + 2048-token tail) stays at KL 3.01e-3 / top-1 98.4%. 8k is now ~6.47k tok/s (ninfer ~11.6k): 1.8× to go.

| change | 2k | 8k | 32k | 128k | status |
|---|---|---|---|---|---|
| §1 reconstruct v2 (`EXL3_RECON_INT8_V=1` = old) | +2.4% [+2.2, +3.4] | +2.3% [+2.0, +3.0] | +1.8% [+1.7, +1.9] | +0.9% [+0.8, +1.0] | kept (3075900) |
| §2 fragment-ordered block scales (`EXL3_IGEMM_FO=0` = old) | +2.2% [+2.1, +2.3] | +2.1% [+1.9, +2.1] | +1.6% [+1.5, +1.7] | +0.9% [+0.8, +1.0] | kept (8283bbb) |
| §4 resident INT8 weight cache, 4 GiB | +1.7% [+1.4, +1.8] | +1.7% [+1.4, +1.8] | +1.3% [+1.1, +1.4] | — | opt-in, default off (affc9d9) |
| §4 resident INT8 weight cache, 8 GiB | +3.3% [+3.1, +3.8] | +3.3% [+3.0, +3.6] | +2.7% [+2.4, +2.9] | +1.4% [+1.3, +1.5] | opt-in, default off |
| §2 two-phase "split" mainloop (GEMM microbench) | | | | | −6% GEMM, rejected |
| §2 activation scales through the stage ring (`SA_SMEM`) | | | | | +0–1% GEMM, rejected |
| §3 shared activation quantization | | | | | KL OK (3.05e-3); not built, net < 1% |

Paired deltas are medians over alternating processes, with [min, max] over rounds: 3 rounds at 2k–32k, 2 at 128k
(`results/prefill_ab/{recon2,scalefo,wcache,int8fu_combined}*_ab.jsonl`). Run-to-run prefill noise is about ±2%, but the
paired per-round deltas of all kept changes have the same sign in every round.

## 1. Weight reconstruct (kept: 20% faster kernel, bit-identical)

`reconstruct_int8h` produced 89 MB of INT8 weights for a gate projection (K5: 50 MB trellis read + 89 MB write) in
135 µs, about 1.03 TB/s effective, against a practical ~1.6 TB/s. Item 1 offered three options:

- **Fuse trellis → INT8 into the GEMM producer: not viable.** A 128 × 128 weight tile would be rebuilt once per
  128-token M tile, 16× per 2048-token chunk. The decode alone (~12 integer ops per weight) costs ~75% of the
  tile's MMA issue time per SM sub-partition (256 threads × ~768 instructions vs 2 warps × 64 MMAs × ~16 clocks).
  The half-size INT8 B tile and the K-only rotation do not change that: the redo factor, not the Hadamard, is the
  problem. It would take cross-CTA sharing (clusters/DSMEM) to amortize. Not attempted.
- **Faster standalone kernel: kept.** `reconstruct_int8h_v2_kernel` (same arithmetic, so wq / sw are bit-identical;
  `bench/recon_test.py` checks 10 real layers, K3–K6):
  - each warp owns a 16-row band of the 128 × 128 tile end to end. The band's 8 packed sub-tiles are one contiguous
    chunk, and load → dequant → row transform need only `__syncwarp`;
  - the transformed rows stay in registers, and the per-warp column maxima go through fp16 slots in the warp's dead
    packed buffer (exact: they are |fp16| values);
  - INT8 quantization in registers, 4 × 4 byte transposes with `prmt`, then the column pieces are staged in the dead
    fp16 tile (conflict-free swizzle) and stored as whole 128-byte columns.

  | layer (bits) | old µs | v2 µs |
  |---|---|---|
  | MLP gate 17408 × 5120 (K5) | 135.5 | 108.0 |
  | MLP down 5120 × 17408 (K4) | 126.7 | 103.0 |
  | GDN qkv 10240 × 5120 (K4) | 68.1 | 55.3 |
  | GDN z / out (K5) | 43.5 | 34.1 |
  | attn k 1024 × 5120 (K6) | 8.7 | 7.6 |

  Gate K5 now runs at 1.29 TB/s effective. On the way: v2 with 16-byte scattered column stores was only −10% (a
  coalesced-store timing hack showed the stores cost ~12%). A persistent grid with register prefetch of the next
  tile's packed band gave nothing (the kernel is not load-latency bound). Both were removed. ncu is unavailable (no GPU
  counter permission in the rootless container), so the limiters come from such timing variants.
- **Reuse across chunks: built as an opt-in cache** (§4). Full reuse would need 22.7 GB of INT8 weights, and the
  production config has ~10 GB free.

nsys 8k: reconstruct 176.6 → 136.3 ms.

## 2. GEMM block-scale overhead (kept: fragment-ordered scales, +3% GEMM, bit-identical)

`06` attributed the ~8% gap between the INT8 GEMM (460 / 477 TOPS gate/up / down) and its no-scale mainloop
(499 / 515) to promotion: the MMA drain plus the FFMA burst at each 128-K block end. Timing-only variants (sustained,
M 2048; wrong results except where noted) say otherwise:

| variant (gate/up \| down TOPS) | |
|---|---|
| current | 462 \| 478 |
| constant scales, all 128 promotion FFMAs kept | **502 \| 521** (no-scale ceiling) |
| scale loads kept, 1-FFMA promotion (s_a loads become dead) | 499 \| 520 |
| warps 4–7 start 2 µs late (correct; promotions out of phase) | 456 \| 474 |
| 4 vector loads (same bytes) instead of 8 scalar s_a + 4 float2 s_w | 471 \| 492 |
| the same, prefetched one block ahead | 468 \| 489 |
| vector loads that always hit L1 | 481 \| 501 |

The FFMAs are free and the promotion bubble does not matter. The cost is the 12 scattered per-thread scale loads per
block (instructions + L1-miss path). Prefetching does not help, so this is not latency. Also measured:

- f32x2 packed FMA compiles for sm_120 but runs at half rate (`bench/ffma2_rate.cu`: 47.7 vs 95.4 TFLOPS). Rejected.
- Two-phase "split" mainloop (H0 rows' MMAs while H1's previous block is promoted, and vice versa; B fragments loaded
  twice): correct, 433 \| 450 (−6%). Rejected.
- Activation scales by a 1D bulk copy into the stage ring + LDS (`SA_SMEM`; the smem fits, 100.9 of 101.4 KB): +1% on
  gate/up, 0 elsewhere. Combined with fragment order it is still below plain FO. Rejected.
- **Kept: fragment-ordered ("FO") block-scale layout** (`igemm_layout.cuh`). Within each 128-row tile of `sa` (rows
  now padded to 128) and each 128-column tile of `sw`, the 8 scales a GEMM thread needs per block are contiguous:
  2 + 2 `LDG.128` instead of 8 + 4 loads.
  - `int8_quant_act` and both reconstruct kernels write the layout; other tilings (the dual SwiGLU, BK 64) read it
    through the index functions. `EXL3_IGEMM_FO=0` restores the plain layout.
  - Sustained TOPS: gate/up 461 → 477, down 480 → 497, qkv 458 → 470. cuBLASLt INT8 without scales: 509–541.
  - Correctness: `igemm_test` on all shapes, M ∈ {256, 1024, 1500, 1501, 2048, 4096}, all epilogues, SwiGLU
    bit-identity.

What remains (FO 477 vs ceiling 502) comes from still loading scales per block from L2. An L1-resident source reaches
481. That is < 1% of prefill, so I stopped here.

## 3. Shared activation quantization across siblings (emulated; not built)

Idea: gate/up, q/k/v and GDN qkv/z quantize one activation in the group reference's basis (`x·suh_ref → H128`).
Each sibling's weights absorb the difference along K: `W_s = (H·diag(suh/suh_ref)·H)·W_hat·H·diag(svh)`. That gives
one A operand, a single-A fused SwiGLU tile (no `act_mul`, no dual-A slowdown) and fewer quant calls.

| emulated, 4 × 2048 (`results/numerics/20261003T164204Z_int8_study.json`) | mean KL | p99 | max | top-1 | ΔPPL |
|---|---|---|---|---|---|
| `h` i8b128 · i8b128 (built) | 3.03e-3 | 0.033 | 0.206 | 0.9865 | +0.22% |
| `s` shared i8b128 · i8b128 | 3.05e-3 | 0.035 | 0.105 | 0.9841 | +0.16% |
| `s` / `h` f16 · f16 (checks the transform math) | 1.83e-4 / 1.83e-4 | | | | |

Accuracy does not change. The cost does:

- `suh` are scaled sign vectors (|suh| 0.006–0.017, varying), so `H·diag(d)·H` is a dense 128 × 128 mix along K.
  Every sibling tile (up, k, v, z: ~30% of the weight bytes, ~7.4 G weights per chunk) needs two extra 128-point
  passes in the reconstruct, with a CTA-wide exchange that breaks §1's warp-owned bands.
- A non-DRAM-bound measurement puts two passes at ~0.86 ns per 1,000 weights (gdn.z fp16: plain 24.5 µs vs
  both-sides Hadamard 51.7 µs). That is ~+25 ms per 8k.
- It would save ~35 ms per 8k: `act_mul` 25.5 ms plus ~25% of the 40 ms activation quant. Net < 1% of prefill
  before the power-cap discount on memory-bound savings (`05`).
- It would need a new reconstruct variant, sibling plumbing across the attention / GDN / MLP modules and a single-A
  SwiGLU kernel. Stopped at the emulation, per the < ~1% rule.

## 4. Resident INT8 weight cache (opt-in, `EXL3_PREFILL_INT8_WCACHE_GB`)

INT8 weights are a deterministic function of the trellis, so keeping them resident is bit-identical.

- Production config (153,600-token 8-bit cache, MTP draft) after an 8k prefill (`bench/vram_check.py`): 20.2 GB
  allocated, 20.6 GB peak, **~10.0 GB free** of 31.4 GB. All 401 prefill linears would need 22.7 GB of INT8 weights.
- Built: a per-device budget (`exl3_int8.py`, also `set_wcache_budget()`).
  - Linears claim it in first-use order and keep (wq, sw) resident. A cached linear skips its reconstruct in every
    later chunk and request.
  - Every cached byte saves the same reconstruct time, so the order does not matter.
  - Released on unload / CPU swap, and bypassed if the scale-layout toggle changes.
- Gain ≈ +0.4% prefill per GiB at 8k: +1.7% at 4 GiB, +3.3% at 8 GiB, +1.4% at 128k. Peak allocation grows by exactly
  the budget.
- Validation: chunk_numerics 16k with 8 GiB vs the saved reference is bit-exact, and `correctness --strict` passes
  with and without the cache.
- Default 0. The production budget is a user decision.

## 5. nsys, 8k prefill (all-INT8, defaults; `results/profiles/*_int8fu_categories.json`)

| category | `06` HEAD (`*_int8head`) ms | now ms |
|---|---|---|
| weight GEMMs | 852.6 | 848.0 |
| weight reconstruct | 176.6 | **136.3** |
| activation quant | 39.8 | 40.2 |
| attention | 102.5 | 103.2 |
| GDN | 58.3 | 58.8 |
| norms / elementwise | 73.3 | 73.4 (act_mul 25.5) |
| **total kernel time** | 1,304.7 (6,155 tok/s over the span) | **1,261.5** (6,349) |

The GEMM total barely moves in this single profile, even though FO raises sustained TOPS by 3% in isolation and the
paired A/B shows +2.1%. In-model GEMMs sit at the power cap, and one nsys run carries ±1–2% thermal noise. Effective
GEMM throughput is 399 TOP / 0.848 s = 470 TOPS.

Remaining INT8-path items, none ≥ 1% with confidence:
- `act_quant` (39 ms, already ~1.27 TB/s).
- `act_mul` (25.5 ms; removing it needs §3 or a gate-read SwiGLU epilogue, which resembles the neutral residual
  epilogue).
- Residual add (10.6 ms; epilogue version −0.3% in `06`).
- Norms (~21 ms) and small GDN copies (~5 ms).

## 6. Next steps (ranked)

1. **Layer-major multi-chunk prefill** (needs user input).
   - Run each layer over G consecutive 2048-token chunks before moving on: attention and GDN per chunk in order, the
     INT8 weights reconstructed once per layer per G chunks.
   - Bit-identical to chunk-2048 prefill: same per-chunk ops and cache/state sequence; the INT8 GEMM is row-independent.
   - Reconstruct (now 10.8% of 8k) drops by (1 − 1/G) for ~1 module's weights of VRAM. Estimate +5% at G = 2 (chunk
     4096 measured +5.1% at 8k, including the same reconstruct halving) and ~+7–8% at G = 4.
   - Needs a `Model.prefill` path over several chunks, plus generator support: MTP export states, page hashing and
     recurrent checkpoints per chunk.
   - Like chunk 4096 it lengthens one generator iteration (other sequences' decode waits for G chunks), which is
     why it needs a user decision.
2. **Production INT8 weight-cache budget** (user decision): ~+0.4% per GiB, up to ~+3–4% within the ~10 GB headroom.
3. Prefill attention on the 8-bit cache (`03` option 2): 103 ms per 8k (8%), dominant at 128k.
4. GEMM: the remaining ~5% to the no-scale ceiling, e.g. scales staged once per CTA for all blocks (K/128 × 128 × 4 B
   = 20–70 KB, so smem-bound). Speculative.
5. §3 shared quantization: only together with a cheaper K-side fold. Below 1% as analyzed.
