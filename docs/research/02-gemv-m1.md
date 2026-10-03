# 02 — M=1 EXL3 GEMV on sm_120: analysis and fixes

Scope: bs1 decode linears (`exl3_gemv_int8_sq_kernel`, ~76% of decode GPU time in the baseline).
Model/setup as in 01. All kernel numbers are from `python -m bench kernels` **after** the harness fixes below
(L2 evicted by a 256 MB read, CUPTI kernel durations); in-model numbers from nsys traces of `bench profile --mode decode`.

## 1. Harness/environment findings (fixed first; they distorted the baseline picture)
1. **The old kernel bench flushed L2 with a write** (`zero_()` of 256 MB). The 96 MB L2 was then full of dirty
   lines that every timed call had to write back first: M=1 times were inflated 10–70% (gdn.out_proj K5:
   30.5 → 18.7 µs, k_proj 18.6 → 13.0 µs) and the cold numbers did not match the in-model kernel times. Now a
   read-based flush; the corrected numbers agree with nsys in-model durations to within ~1 µs.
2. **CUDA event timing has ~2 µs granularity** on this GPU/driver (medians snapped to 20.4/22.6/24.6 µs steps).
   The bench now uses CUPTI kernel records (torch.profiler), trimmed mean of 200 calls: run-to-run ±0.5%.
3. **exllamav3's coop autotuner** (timing-based GEMM kernel choice, used by M>1 GEMM/mgemm) persists its picks
   in `~/.cache/exllamav3` — the container's ephemeral layer. The redeployed container re-tuned and picked
   different kernels: decode KL vs the stored reference 2.4e-3 (two fresh tunings differ by KL 3e-3) and the
   strict correctness gate failed **for unmodified upstream code**. The bench now pins the cache on `/cache`
   (seeded from `results/reference/coop_autotune_v1.bin`); reference + `results/baseline.json` were regenerated
   in this container (old baseline kept as `results/baseline_c1.json`; decode numbers unchanged, prose MTP
   acceptance 0.360 → 0.354 from the different tuning).

## 2. How M=1 is dispatched
`LinearEXL3.forward` → `exl3_gemm` → (mul1 codebook, int8 mode default) `exl3_gemv_int8` → `exl3_gemv_int8_sq`
for m ≤ 2 (K ≤ 6 on Hopper/Blackwell via `exl3_gemv_int8_max_k`), coop kernel / fp16 kernels otherwise.
Same-input pairs with equal K and narrow width (< 8192, `use_mgemm`) are fused into the fp16 `exl3_mgemm`
instead: GDN qkv+z when both have the same K (26/48 layers), attention k+v (K6). LM head: sq kernel.

Per-shape classes in this model (layer counts from the safetensors headers): GDN qkv 5120×10240 K4 (35) / K5 (13);
z 5120×6144 K4/K5; out_proj 6144×5120 mostly K5; MLP gate/up 5120×17408 K4 (35) / K5 (27) / K3 (2);
down 17408×5120 K4 (19) / K5 (45); attn q 5120×12288 K4/K5, k/v 5120×1024 K6, o 6144×5120 K5; LM head K5.

**Launch geometry** (host mirrors the device decomposition): `grid = occupancy × num_SMs` (capped 1024), occupancy
from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` → 850 blocks (5/SM, 48 regs) for K≤4, 680 (4/SM, 64 regs) for
K5/K6, 340 for the LM head (42 KB smem → 2/SM). Work unit = 256 columns × a k-slice of `rows_per` 16-row block rows,
`rows_per = max(r, min(2r, 32))` rounded to 8 with r = ceil(rows·n/256 / grid) ⇒ 32 rows for all mid-size layers,
ksplit = K-rows/32 (10 for k=5120, 34 for down_proj), i.e. ~1–2 units per SM, single wave. Each slice has its own
int8 activation scale, so **the numerics depend on grid ⇒ on register allocation** (see §4, pinning).
Nothing here is tuned for a particular SM count; it scales with `num_SMs` by construction.

**Inner loop**: 8 warps × (2 adjacent 16-col tiles); K4 "wide" unit: uint2 (8 B/lane, 256 B/warp contiguous) with a
2-row register prefetch; K3/K5/K7 "staged" unit: 16 B cp.async into a warp-private 4-deep smem ring; K6 narrow
pointer-based loads. Decode = mul1 hash (`x*0x83DCD12D`) + dp4a against int8 activation splats. In flight per SM:
~2.4 blocks × 8 warps × ~3 rows × 256–320 B ≈ 12–15 KB — enough by Little's law (170 SMs × 12 KB / ~1 µs ≈ 2 TB/s).
`--ptxas-options=-v`: 48/64 regs, no spills, 144 B static smem.

## 3. Where the time goes (bottleneck)
Phase knock-out experiment (kernel variants that skip a phase; L2-cold, after the epilogue fix):

| layer | full | −stage | −epilogue | −unit (no B stream) | −stage−unit | empty kernel |
|---|---|---|---|---|---|---|
| qkv K4 26 MB | 20.2 µs | 18.9 | 18.8 | 5.5 | 4.2 | 2.1 |
| gate K5 56 MB | 39.5 | 38.0 | 37.9 | 6.8 | 5.0 | 2.3 |
| down K5 56 MB | 41.7 | 40.4 | 38.4 | 11.0 | 9.5 | 2.3 |
| k_proj K6 3.9 MB | 11.3 | 10.2 | 9.4 | 5.9 | 4.8 | 1.6 |

* The **streaming phase runs at DRAM roofline**: full − (no B stream) = 14.7 µs for qkv's 26.25 MB (1.79 TB/s),
  30.7 µs for down.k5's 55.7 MB (1.81 TB/s). dp4a/trellis-decode ALU and load width are *not* the limit at K ≤ 5
  (sweeping grid 1–6×SMs is flat; L2 prefetch of the whole unit doesn't help).
* The gap to roofline is **fixed per-launch serial time with DRAM idle**: block launch/empty kernel ~2 µs, slice
  staging (Hadamard + max + quantize, 5 `__syncthreads`, before the first weight load) ~1.3 µs, and the
  split-K epilogue tail. Before fix 1 the epilogue was the biggest piece: only 2 warps of the last block combined
  ksplit partials with one L2 round trip per slice (~0.3–0.4 µs each) ⇒ 4–14 µs (k_proj ksplit 20, down 34).
  These dominate small layers (k_proj: 3.9 MB = 2.2 µs of DRAM time in an 11–13 µs kernel).
* In-model (nsys, baseline): K5 MLP class 111 calls × 40.4 µs = 4.5 ms/token (1.38 TB/s), K4 class 115 × 30.5 µs,
  qkv+z mgemm 26 × 39 µs (1.08 TB/s), k+v mgemm<6> 16 × 19 µs (0.41 TB/s). 0.8 ms/token idle in gaps, mostly at
  graph boundaries (eager `rms_norm` / residual add between per-layer graphs; 1–27 µs gaps).

## 4. Changes (one commit each)
| commit | change | kernel effect | decode bs1 @0/4k/32k vs baseline | MTP e2e |
|---|---|---|---|---|
| `69c0e52` | **Epilogue**: all 8 warps, one column per thread, 4 slices' L2 loads in flight per round trip, per-slice scales staged once in smem; arithmetic and slice order identical ⇒ bit-exact. **Register pinning** `__launch_bounds__(256, 5|4)` = the original natural allocation (48 regs m=1 K≤4, else 64): the grid (hence slicing/numerics) must not drift when code changes — without it K3 went 48→64 regs and K5 m=2 64→116 | M=1 −3…−5% mid layers, −13% k/v, −13% down K4 | +1.5% (74.4) | neutral |
| `de82c28` | **PDL on sm_120**: sq kernel launched with programmatic stream serialization; prologue prefetches its first unit's first 16 block rows to L2 (`cp.async.bulk.prefetch.L2`), then `griddepcontrol.wait`, then `launch_dependents`. `rms_norm`, `gated_rms_norm`, `act_mul`, `mul_sigmoid` trigger dependents at entry. Gated: device major ≥ 12 (host), `__CUDA_ARCH__ ≥ 1200` (device); `EXL3_GEMV_PDL=0` disables | in-model: gate→up pairs now run at 93–98% of DRAM peak (up starts 25–32 µs early and prefetches) | **+3.2% (75.6 / 74.0 / 68.5)** | neutral |
| `bd2b87e` | epilogue issues both rows' loads per batch at m=2 (bs2 decode) | M=2 −2…−6%, M=1 neutral | +3.3% (75.75) | neutral |

All three pass `bench correctness --strict` (bit-exact logits, identical greedy outputs). Quick-suite noise band
±0.5%; S=5 verify and prefill unchanged (prefill drifts ±2% with GPU temperature). `d9ee3f7` restores
`SQ_ROWS_MAX 512` (an experiment value had been swept into an unrelated concurrent commit).

Final per-layer M=1 (µs, L2-cold, before → after): qkv K4 21.1 → 20.3, z K5 18.2 → 17.5, out_proj 18.6 → 18.0,
q 24.2 → 23.0, k/v 13.1 → 11.3, gate K3 26.7 → 25.8, down K4 37.6 → 31.1, down K5 43.8 → 41.0, gate K5 39.3 → 38.5,
LM head 495 → 497 (1.6 TB/s, 89% of peak). In-model, after: wall 13.43 ms/token under nsys (13.89 before),
sq kernels 9.70 ms exclusive for ~13.2 GB (1.36 TB/s), mgemm 1.34 ms, idle 0.70 ms.

## 5. Tried and rejected (logged in LOG.md)
* Grid multiplier sweep 1–6×SMs: flat within ±1% except 1×SMs (−20…−35%); not a lever.
* L2 prefetch of the whole unit / next unit / first 4–32 rows at kernel start, without PDL: ±1% noise, LM head −6…−39%.
* Epilogue batch 8/16 slices: spills under the pinned register budget; no gain.
* PDL-launching `act_mul` as well (wait inside it): +0.2% (noise).
* Unfusing narrow same-input pairs (`EXL3_MGEMM_N_THRESHOLD=0`): decode +0.5% but S=5 verify −3.5% (the policy is
  shared with M>1).
* LM head row cap 160/96 (more blocks/SM): kernel neutral; changes LM-head numerics (MTP acceptance moved).
* `sm_120a`: nothing in this path needs it (dp4a, cp.async, `griddepcontrol`, bulk prefetch are all plain sm_90+/120);
  it only matters for block-scaled MMA (prefill/FP4 work).

## 6. Remaining candidates (ranked)
1. **Graph-boundary gaps (~0.7 ms/token idle ≈ 5%)**: per-layer graphs are separated by eagerly launched
   `rms_norm`/residual adds; the first GEMV of each graph can't use PDL and sees launch latency (1–27 µs gaps).
   Capture the norm/add into the layer graphs (or one graph per step) → also lets PDL cover qkv/gate. Est. 3–6%.
   (Launch/graph task, not kernel.)
2. **int8 sq path for the fused pairs at M=1**: qkv+z mgemm runs at 1.08 TB/s and k+v mgemm<6> at 0.41 TB/s.
   A multi-matrix sq kernel (units over (matrix, slice, nb256); per-matrix suh/svh; shared launch) or an M-gated
   unfuse policy: ~0.5–1.5%.
3. **Tall-K decomposition** (down_proj, ksplit 34): larger `rows_per` (e.g. 64) cuts the epilogue tail; grid-2×SM
   test gave down.k5 −4.6%, qkv.k5 −6% ⇒ ~0.7% decode. Changes per-slice scales (numerics; needs KL report).
4. Staging overlap (issue the first B rows before the Hadamard/quantize): measured ≤1% without PDL; mostly
   subsumed by the PDL prefetch.
5. LM head (89% of peak) and big gate/up pairs (93–98%): little left.

## 7. Note for the next task (small M = 2–8, MTP verify)
* The M=5 verify GEMMs (`exl3_gemm_kernel`/`mgemm`, fp16 tensor core, autotuned) cost only +3…+25% over M=1 per
  layer when L2-cold (gate K5 41.5 vs 38.5 µs; qkv K4 26.8 vs 20.3) — they suffer the same per-launch fixed costs,
  so **the same PDL + pre-wait weight prefetch applied to `exl3_gemm_kernel`/`exl3_mgemm_kernel` is the clearest
  win** (expected ~+1.5–3% on `fwd_s5_per_s`, i.e. most of MTP time). Their launches go through the coop
  autotuner (`CoopKernelAutotuner::launch*`), which is where the launch attribute would go.
* The sq kernel is templated on M and its workspace already reserves per-slice scales for m ≤ 4; instantiating
  M=4/8 (verify = 5 rows → M=8 with padding, or 4+1) could beat the fp16 GEMM at M≤8 on sm_120 since the int8
  stream is at roofline. Upstream measured it losing on 3090 — worth a quick microbench before anything else.
* Unfuse decisions (`use_mgemm`) are M-agnostic; an M-aware policy is needed if M=1 and M=5 prefer different kernels.
* Keep the tune cache pinned; any change in M>1 kernel candidates changes the autotuner's picks and numerics.
