# 20 — 8-bit prefill GEMM efficiency: larger tiles, grouped sibling GEMMs, shared activation quantization (HANDOFF 7a.1)

Context: 19 put ~26 ms per 2048-token chunk of the ninfer gap on "8-bit GEMM efficiency" (our INT8 GEMMs at
~1.03 pJ/op vs ninfer FP8 0.90; 128 × 128 CTA tiles vs its 128 × 256; sibling projections as separate GEMMs with
separate activation quantizations) and estimated +3–6% prefill from 128 × 256 tiles plus merged siblings.

**Result.** Kept, default on (sm_12x, INT8 prefill path): a grouped INT8 GEMM kernel (`igemm_grp`) and **shared
activation quantization across sibling projections**. MLP gate/up run as **one GEMM with SwiGLU in the epilogue** on
one activation operand; attention q/k/v run as one launch on one operand. Prefill **+1.8% at 8k, +1.6% at 32k, +1.0%
at 128k, +0.6% at 2k** (paired ABAB, 6 rounds in two orders). The numerics change is within the noise of the accepted
INT8 path: KL vs FP16 3.05e-3 against 3.01e-3, top-1 0.9851 against 0.9846, ΔPPL +0.25% against +0.31%. Decode, verify
and MTP are bit-exact (`correctness --strict` PASS; the quick suite is neutral, with identical MTP outputs). Peak VRAM
+3 MB. Disable: `EXL3_IGEMM_SHARED=0` gives exact grouping only, bit-identical to the old path; `EXL3_IGEMM_GROUP=0`
turns grouping off entirely, also bit-identical.

**128 × 256 tiles do not pay** with per-128-K block scales (§1). The int32 block partials plus the fp32 totals of a
64 × 64 warp tile need 256 registers, so the tile only fits as sequential sub-tiles. As built, these run 2–6% below
128 × 128 on plain GEMMs. The SM clock rises at the same 475 W, so the loss is in instructions per cycle, not energy. The
only place a wider CTA wins is the single-A SwiGLU tile, where the gate and up columns of the same outputs sit in one CTA.

| prefill tok/s (paired, `--separate`, 2 reps per process) | 2k | 8k | 32k | 128k | peak alloc GB |
|---|---|---|---|---|---|
| `EXL3_IGEMM_GROUP=0` (= before 20, bit-identical) | 6,616 | 6,882 | 5,786 | 3,520 | 19.417 |
| **default (grouped + shared)** | 6,661 | **6,997** | **5,877** | **3,553** | 19.420 |
| Δ run 1 (order base / default / exact, 3 rounds) | +0.5% [−0.7, +0.7] | +1.7% [+0.5, +1.9] | +1.6% [+0.2, +1.6] | +0.9% [+0.0, +1.0] | |
| Δ run 2 (order default / base, 3 rounds) | +0.6% [+0.5, +0.9] | +1.9% [+1.8, +2.3] | +1.5% [+1.5, +1.9] | +1.0% [+1.0, +1.1] | |
| `EXL3_IGEMM_SHARED=0` (exact grouping: only attention q/k/v merged) | −0.2% [−1.8, −0.1] | −0.3% | −0.1% | −0.1% | 19.417 |

`results/prefill_ab/r20_grp_ab.jsonl` (base / default / exact) and `r20_grp_ab2.jsonl` (default / base). GPU idle
before each batch at 35–44 °C, 51–58 °C between processes. Round 1 of run 1 started the base variant cold (44 °C)
against warm ones, which explains the low minimum of the deltas there. Run 2 puts the default first in every round.
The GPU showed 58% utilization at the start of one process in run 2 (round 3, default variant); this was the
previous process tearing down. That round's delta is in line with the others.

## 1. Kernel: grouped INT8 GEMM v2 (`igemm_grp`, `igemm_tma.cu`)

One launch covers up to 4 **segments** that share M and K. Each segment has its own A tensor map (the same map when the
siblings share an activation operand), B map, scales, output, ldc and epilogue (fp16 / fp32 / fp32 add / SwiGLU,
chosen at runtime and uniform per CTA). Segment fields are selected with compile-time indices, so the main loop does
no dynamically indexed parameter loads; an early version that did ran 2% slower. The per-element arithmetic is v1's:
exact int32 block sums from the 1.5·2²³ bias and the two-FFMA promotion in block order. So **every tiling is
bit-identical to `igemm_tma`** for the same operands. `bench.igemm_grp_test` checks all 6 configurations × 7 shapes ×
M ∈ {2048, 1500} × 3 epilogues, the groups against separate v1 calls, single-A SwiGLU against two GEMMs + `silu_mul`,
and `int8_quant_act_multi` against separate quantizations: all exact.

**Why 128 × 256 does not fit as one warp tile.** With 8 warps (the 9th-warp producer caps registers at 168, 06), a
128 × 256 CTA gives each warp 64 × 64 outputs. The fp32 totals take 128 registers and the int32 block partials of the
current 128-K block another 128. So a warp walks its columns as sequential sub-tiles per scale block, keeping only one
sub-tile's partials live:
- `2 × 4` warps, 64 × 64 warp tile as 2 × (64 × 32), with A fragments reloaded per sub-tile;
- `4 × 2` warps, 32 × 128 as 4 × (32 × 32), with the block's A fragments kept in 32 registers. This reads 17% fewer
  smem bytes per MMA than v1.

Both use 255 registers with 8–128 B of stack. Stage options are 2 × 48 KB (BK 128) or 4 × 24 KB (BK 64, v1's 64B
swizzle). A 128B swizzle with 64-byte boxes made TMA write 128-byte rows and overflowed shared memory; that was
removed. Deferring the promotion of sub-tile h−1 behind the MMAs of sub-tile h (`PIPE`, two partial buffers) was
neutral at 128 × 128.

**Sustained TOPS at M = 2048 under the 475 W cap** (`results/r20/grp_tops_final.jsonl`, SM MHz from nvidia-smi):

| shape (N × K) | v1 128×128 | g0 128×128 (2×4) | g4 128×128 (4×2, A in regs) | g2 128×256 (2×4, 4×24 KB) | g3 128×256 (4×2) | g1 128×256 (2×48 KB) |
|---|---|---|---|---|---|---|
| gate/up 17408 × 5120 | 465 @1807 | 455 @1815 | 446 | 436 @1920 | 426 @1935 | 317 (spills) |
| down 5120 × 17408 | 476 | 475 | 466 | 458 | 445 | 322 |
| GDN qkv 10240 × 5120 | 455 | 453 | 442 | 445 | 434 | 318 |
| GDN z 6144 × 5120 | 480 | 477 | 470 | 444 @2392 | 432 | 296 |
| out/o 5120 × 6144 | 497 | 494 | 483 | 482 | 470 | 336 |
| attn q 12288 × 5120 | 445 | 444 | 432 | 433 | 424 | 314 |
| attn k/v 1024 × 5120 | 454 | 450 | 447 | 259 (64 CTAs) | 251 | 184 |

| group (one launch) | v1 separate | grouped g0 | single-A SwiGLU (g2 / g4) |
|---|---|---|---|
| attn q + k + v (12288 + 2 × 1024) | 436 | **447 (+2.5%)** | |
| GDN qkv + z (10240 + 6144) | 444 | 445 | |
| MLP gate + up (2 × 17408) | 453; with `silu_mul` **428** | 451 | **451 / 450 (+5.3% vs GEMMs + silu_mul)** |

Earlier builds of the same configurations: `grp_tops_v0`–`v3.jsonl`. At equal power the 128 × 256 tiles run at a
4–8% higher SM clock (1,920–2,300 vs 1,815 MHz on gate/up) but do 9–13% less work per clock. The power cap is not
what holds them back; the dependent sub-tile chain is (more promotion drains per MMA, fewer independent MMAs in
flight). The tile choice per call (`g_auto_cfg`) is keyed on the epilogue and the device's opt-in shared memory:
- SwiGLU segment: g2 (128 × 256, falling back to g4);
- plain segments: g0 (128 × 128);
- single projections stay on the v1 kernel, which is 0.2–2% faster than g0.

`EXL3_IGEMM_GRP_CFG` forces a configuration.

## 2. Sibling grouping and shared activation quantization

**Exact grouping** (`EXL3_IGEMM_SHARED=0`): `int8_quant_act_multi` reads x once and writes one INT8 operand per sibling
(each with its own `suh`), then one grouped launch runs. This is bit-identical: `chunk_numerics` at 16k matches a
reference saved from the pre-20 tree bit-for-bit, and `int8_eval` gives the same 3.01e-3. In-model it barely matters
(nsys below), because grouping only helps where separate launches waste tile waves. The rule
(`_group_saves_waves`, keyed on the SM count): group plain siblings only if one launch needs fewer 128 × 128 waves than
separate ones.
- Attention q/k/v (k and v alone are 128 CTAs on 170 SMs): 11 vs 12 waves, so they are grouped.
- GDN qkv/z: 13 vs 13 waves, so they stay separate. Grouped, their GEMM + quant + rebuild took 1.5% longer in nsys
  (20.52 vs 20.22 units), because g0 runs slightly below v1.

**Shared quantization** (default): the siblings use one activation operand in the first sibling's basis,
x_r = H128 · (x ∘ suh_r). Since x_s = x_r · H D H with D = diag(suh_s / suh_r) per 128-K block, each other sibling's
weights are premultiplied along K at rebuild time: W'_s = H D H · W_s. `reconstruct_int8h` gained an optional `kmix`
(= d / 128). It applies the K-side H · diag · H to the dequantized tile before the existing N-side pass, in packed fp16:
lane l holds 16 rows of a column pair, with 4 butterfly stages in registers, 3 over the 8-lane group, and
conflict-free smem access.

| real layers, x with outlier channels (`bench.shared_quant_test`) | rel. RMS vs FP16 product, own operand | shared operand | rebuild µs plain / with kmix |
|---|---|---|---|
| layer 0 up (K3) | 0.00841 | 0.00843 | 102.7 / 152.8 |
| layer 36 up (K5) | 0.00841 | 0.00855 | 107.7 / 159.6 |
| GDN z (K5) | 0.00841 | 0.00844 | 33.9 / 55.6 |
| attn k / v (K6) | 0.00837 / 0.00840 | 0.00859 / 0.00872 | 7.4 / 10.6 |

The fp32 fold check (x_s vs x_r · H D H) agrees to 4e-7. An fp32 K-mix pass gave 0.00840 on up at 185 µs; the first
version (lane = 4 rows, 5 shuffle stages) took 212 µs. The fp16 pass adds ~1% noise power to those siblings' weights
for −32 µs. The K-mix rebuild runs once per layer-major group (G = 4), so it costs ~0.3% of chunk time on the MLP
(nsys below) and 4× that for a single 2k chunk. This is why 2k gains least. The plain GDN group would not pay it back at G = 1 and
is not grouped anyway.

What it saves:
- MLP gate/up: one quantization instead of two; one GEMM with SwiGLU in the epilogue, with no `act_mul` pass and no
  fp16 g / u round trip (2 × 71 MB per chunk);
- attention: one quantization instead of three.

**nsys, 8 chunks past 8k** (`opbreak capture`, first group dropped, relative units per chunk;
`results/r20/nsys/ops_{g0,sh,ex}.json`):

| op (all layers) | before | shared (as first built: GDN grouped too) | exact grouping |
|---|---|---|---|
| MLP gate/up GEMM + `act_mul` | 51.12 + 3.25 | **51.95 + 0** | 51.98 + 3.25 |
| MLP gate/up activation quant | 1.21 | 0.56 | (in `act_mul` row) |
| MLP gate/up rebuild | 2.09 | 2.69 | 2.12 |
| attn qkv GEMM / quant / rebuild | 5.52 / 0.46 / 0.22 | 5.37 / 0.13 / 0.25 | 5.46 / 0.35 / 0.24 |
| GDN qkv+z GEMM / quant / rebuild | 18.64 / 0.87 / 0.71 | 18.84 / 0.40 / 0.93 | 19.03 / 0.72 / 0.77 |
| span per chunk | 191.6 | **188.5 (−1.6%)** | 192.3 |

The fused SwiGLU GEMM takes 4.4% less time than gate GEMM + up GEMM + `act_mul`. That matches the microbench's +5.3%.

## 3. Numerics

Shared quantization is a different realization of the same INT8 noise, not a bias. So the reference is the spread of
equivalent realizations (`int8_eval`: 4 × 2048 windows, real kernels vs the FP16 path; `results/numerics/*r20*`):

| variant | mean KL | p99 KL | max KL | top-1 | ΔPPL |
|---|---|---|---|---|---|
| before 20 (= `EXL3_IGEMM_SHARED=0`, bit-exact) | 3.01e-3 | 0.0316 | 0.131 | 0.9846 | +0.31% |
| **default (MLP + attention shared)** | **3.05e-3** | 0.0359 | 0.208 | **0.9851** | **+0.25%** |
| same, basis of the last sibling (`EXL3_IGEMM_SHARED_REF=last`) | 3.06e-3 | 0.0355 | 0.155 | 0.9858 | +0.33% |
| first build (GDN qkv/z shared too) | 3.10e-3 | 0.0345 | 0.269 | 0.9841 | +0.03% |
| first build, last-sibling basis | 3.04e-3 | 0.0350 | 0.269 | 0.9840 | +0.24% |
| 07 §3 emulation: per-projection / shared | 3.03e-3 / 3.05e-3 | 0.033 / 0.035 | 0.206 / 0.105 | 0.9865 / 0.9841 | +0.22% / +0.16% |

Equivalent realizations spread over 3.01–3.10e-3 in mean KL, 0.984–0.986 in top-1 and +0.03…+0.33% in ΔPPL, and the
max KL is a single-position statistic that moves 2× either way. The default sits inside that spread on every metric.

`chunk_numerics --int8-ab --context 8192 --tail 2048` (8k of INT8 prefill, then a 2048-token INT8 tail vs the same
in FP16) gives KL 3.71e-3 and top-1 0.980 against 3.66e-3 and 0.9775 before (threshold 6e-3 / 0.97: PASS). Repeats are
bit-exact. `correctness --strict` passes: its 512-row prefill, decode and verify never take the INT8 path.

## 4. Power cap (`bench.clock_probe --length 32768`, 2 × ABAB; `results/r20/clock_probe.jsonl`)

| | tok/s (probed) | time-weighted SM MHz | MLP segment (down probe → next) | attention segment |
|---|---|---|---|---|
| before | 5,772 / 5,770 | 2,456 | 2,380 MHz | 2,688 MHz |
| default | 5,872 / 5,877 (+1.8%) | **2,398 (−2.4%)** | 2,200 MHz | 2,610 MHz |

The fused SwiGLU GEMM does more tensor work per cycle and replaces a memory-bound `act_mul` that drew little power.
The cap's averaging therefore lowers the clock for the whole layer, attention included (as in 18 §3). At an equal
clock the change would be worth ~+4%. Under the 475 W cap it nets +1.6–1.8%.

## 5. Not done / follow-ups

- **A real 128 × 256 tile** needs fewer accumulator registers per output. Options: block-scale promotion into fewer
  registers (not exact), or **2-CTA clusters with TMA multicast of the shared A (or B) tile**. That gives the 128 × 256
  L2 → smem saving with 128 × 128 register tiles, but needs cross-CTA empty barriers. sm_120 multicast support and
  performance are untested.
- The norm → quant fusion and the residual epilogue (19 #3) can now build on the single A operand per sibling set.
- GDN qkv/z sharing would cost KL and rebuild time for ±0 on this model's shapes; the code supports it if a model's
  shapes waste waves.

## Files

- `exllamav3_ext/igemm_tma.cu`: `igemm_grp` kernel + configurations + `g_auto_cfg`, `int8_quant_act_multi`.
- `quant/reconstruct.cu`: `kmix` (K-side H diag H) in `reconstruct_int8h` v2.
- `modules/quant/exl3.py`: `int8_group_forward`, `_group_saves_waves`, the `_int8_weights(ref)` / `_int8_kmix` split;
  `forward_swiglu` uses the group first.
- `modules/linear.py`: `Linear.int8_inner`, `int8_group_linears`.
- `attn.py` / `gated_delta_net.py`: grouped prefill projections; `exl3_int8.WeightGroup` is keyed by (linear, basis).
- Bench: `bench/igemm_grp_test.py`, `bench/shared_quant_test.py`, `bench/prefill_ab_sep.sh`, the grouped-kernel
  attribution in `nsys_ops.py`.
