# Experiment log

Append-only. One entry per experiment: date, area, hypothesis, change, result (with numbers and
noise), verdict (kept / reverted / neutral), commit.

## 2026-10-02 — setup
- Repo created, exllamav3 v1.5.3 vendored, bench container defined. Initial research in
  `docs/research/00-initial-research.md`.

## 2026-10-02 — bench harness + baseline (upstream v1.5.3, no code changes)
- Built `bench/` (`run` quick/full, `correctness`, `profile`, `kernels`, `compare`, `noise`); see
  `docs/BENCHMARK.md`. First JIT build of the extension in the container: 173 s, no environment changes needed.
  `scripts/sync.sh` now writes `.gitinfo.json` (commit + dirty-diff hash) on the server, since the synced copy
  has no `.git`.
- Harness fixes found while validating: (1) the first prefill pass with a new `batch_shape` and the first
  full-length MTP generation each carry a ~1 s one-time cost → warmups now use the measured shapes;
  (2) a verify-shaped forward (`recurrent_history=True`) must be followed by `state.rewind(0)` (as the
  generator does), otherwise the next step reads a non-normalized conv state (verify-segment PPL 14.9 → 2.67).
- Runtimes (warm cache): quick 69 s (load 3.7 s + warmup 1.3 s), full 269 s, correctness 16 s, profile ~15 s,
  kernels 6 s.
- Noise (3 separate quick runs → `bench/noise.json`): decode / S=5 / MTP metrics ±0.06–0.4%, prefill ±1.8–2.0%
  (tracks starting GPU temperature). `compare` floor is 0.5%.
- Determinism: correctness logits bit-exact across processes; greedy MTP output token hashes identical in all
  runs (bit-reproducible).
- Baseline (`results/baseline.json` = noise2 run): decode bs1 73.3 / 71.8 / 66.6 tok/s at ctx 0 / 4k / 32k;
  S=5 verify 62.2 / 60.5 / 51.0 fwd/s; prefill 3853 / 3739 / 3354 tok/s at 2k / 8k / 32k; MTP e2e 151.8 tok/s
  (code 185 / prose 122 / reasoning 191 tok/s, acceptance 0.68 / 0.36 / 0.71). Full suite:
  `results/20261002T181329Z_baseline_full.json`.
- Profile summary in `docs/research/01-baseline-profile.md`: bs1 decode = 60% of the 123 tok/s DRAM roofline
  (14.54 GB weights/token), GPU busy 93%, 953 kernels/token, EXL3 GEMV = 77% of GPU time.

## 2026-10-02 — bench harness fixes found during the GEMV work (container 2)
- Bench container redeployed (fresh /cache). Found: (1) `bench kernels` flushed L2 by *writing* 256 MB → every
  timed call first wrote back ~96 MB of dirty lines: M=1 cold times inflated 10–70%; now a 256 MB read.
  (2) CUDA-event timing quantized to ~2 µs → per-call kernel time now from CUPTI records (trimmed mean of 200).
  (3) The coop GEMM autotuner persisted its (timing-based) picks in the container's ephemeral `~/.cache`; the
  redeploy re-tuned → upstream code failed `correctness --strict` (decode KL 2.4e-3; two fresh tunings differ by
  3e-3). Bench now pins `EXLLAMAV3_TUNE_CACHE=/cache/exllamav3-autotune`, seeded from
  `results/reference/coop_autotune_v1.bin`; new reference + `results/baseline.json` (old: `baseline_c1.json`;
  decode identical 73.3 tok/s, prose MTP acceptance 0.360 → 0.354). Commits 8428a34, e9fb1f9, 8690ce3 (K5 targets).

## 2026-10-02 — M=1 EXL3 GEMV (int8 sq kernel) on sm_120 — see docs/research/02-gemv-m1.md
- Analysis: streaming phase at DRAM roofline (1.79–1.81 TB/s by phase knock-out); the gap is fixed serial time per
  launch: ~2 µs launch/empty, ~1.3 µs slice staging, split-K epilogue tail (2 warps, one L2 round trip per slice:
  4–14 µs at ksplit 10–34). Grid is occupancy×SMs; numerics depend on it (per-slice scales).
- KEPT 69c0e52 epilogue: all warps, batched (4) L2 loads, same arithmetic order + `__launch_bounds__` pinning the
  original 48/64-reg allocation (else grid/numerics drift). Strict bit-exact. Kernels M=1 −3…−14%; decode bs1
  +1.5% (74.4), MTP neutral.
- KEPT de82c28 PDL (sm_120 only): sq kernel launched programmatically, prefetches first 16 rows of its unit to L2,
  waits, triggers; triggers in rms_norm/gated_rms_norm/act_mul/mul_sigmoid. Bit-exact. Decode +3.2% vs baseline
  (75.6/74.0/68.5 @0/4k/32k, 2 runs), verify/MTP/prefill neutral. Prefetch depth sweep (with PDL, same build):
  0 rows +0%, 8 +1.4%, 16 +1.5%, full unit +0.4% (MTP −0.6%).
- KEPT bd2b87e m=2 epilogue: both rows' loads per batch. M=2 −2…−6%, M=1 neutral, bit-exact.
- FIX d9ee3f7: SQ_ROWS_MAX back to 512 (experiment value 160 had been swept into cebe1e9 by a concurrent commit).
- REJECTED (neutral/negative): grid 1–6×SMs (flat; 1× −20…−35%); L2 prefetch of unit/next unit/first rows without
  PDL (±1%, LM head −6…−39%); epilogue batch 8/16 (spills, no gain); PDL-launching act_mul (+0.2%);
  `EXL3_MGEMM_N_THRESHOLD=0` unfuse (decode +0.5%, S=5 −3.5%); LM-head row cap 160/96 (kernel neutral, numerics change);
  sm_120a (nothing in this path uses arch-specific features).
- Measurement caveat: the same source built with/without unrelated experiment code shifted decode by up to ±0.7%
  (codegen/layout); compare variants within one build where possible.
