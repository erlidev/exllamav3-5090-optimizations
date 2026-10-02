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
