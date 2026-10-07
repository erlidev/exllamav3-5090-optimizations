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

## 2026-10-03 — ninfer NVFP4 reference measurement + prefill breakdown — see docs/research/03-ninfer-reference.md
- ninfer `d44ab584` (Apache-2.0) built Release with nvcc 13.2 (no patches) in a throwaway `ninfer-ref:local` image
  (exl3opt + cmake/ffmpeg/curl). It ran the official `qwen3_8_27b_nvfp4.ninfer` (base Qwen3.8-27B) on the same token
  ids as our bench (workload.txt prefill; prompts.json chat tokens, greedy, 256 tokens). FP8 KV, 475 W cap
  (power-capped throughout, median SM 2.31 GHz), median of 3. Results in `results/ninfer/`.
- ninfer prefill 12,320 / 11,170 / 9,584 / 5,830 tok/s at 2k / 8k / 32k / 128k (chunk 1024; chunk 2048 +1.6–3.8%),
  and 11,180 at 7,680 (published 12,819; the gap is likely our 475 W cap). Ours: 3,854 / 3,707 / 3,313 / 2,331
  → 3.0× at 8k, 2.5× at 128k.
- Decode bs1 79.3 (ours 75.8) and 75.2 @32k (ours 68.5). MTP4 e2e on our prompts 178.2 (192.6 with their draft
  proposal head) vs ours ~152. MTP4 round cost 17.9 ms vs 20.1 ms. Acceptances are not comparable (different weights).
- nsys at 8k, same 8192 tokens: ninfer 720 ms vs exllamav3 2,215 ms of kernel time. The GEMM path is 560 vs 1,969 ms
  (exl3 = FP16 reconstruct 184 ms + f16acc HGEMM at ~220 TFLOPS; ninfer = NVFP4 W4A4 at 930–1000 TFLOPS + FP8 W8A8 at
  500–590 TFLOPS with unit-scale `kind::mxf8f6f4` for full-rate FP32 accumulation). That is **94% of the gap**.
  Attention 79 vs 104 ms, GDN 68 vs 59 ms (the scan itself ties at 46 ms), norms/elementwise 13 vs 81 ms.
- Ranked transferable options: (1) FP8 W8A8 prefill GEMM on per-chunk EXL3→FP8 reconstruct (~1.8–2.0× at 8k),
  (2) FP8/INT8 QK prefill attention on the 8-bit cache (+20–35% at 128k), (3) SwiGLU/residual epilogue fusions
  (+2–5%), (4) opt-in lossy NVFP4 MLP, (5) on-the-fly tile dequant.
- Harness: `bench/profile.py` prefill workload crashed on wrap-around (reused a recurrent state at position 8192;
  `--nsys` silently captured only 1 chunk) → it now recreates the state on wrap. New `bench/nsys_categories.py`
  (kernel-category breakdown of an nsys sqlite).

## 2026-10-03 — 8-bit prefill GEMM numerics study (FP8 vs INT8) — see docs/research/04-prefill-gemm.md
- Hypothesis (03 option 1): an FP8 W8A8 prefill GEMM (ninfer-style unit-scale `mxf8f6f4`) gives ~1.8–2× prefill.
  User constraint: accuracy first. Before writing any kernel, an exact PyTorch emulation of the 8-bit formats ran on
  every prefill EXL3 linear (`bench/prefill_numerics.py`). It measured per-layer SQNR on real activations and
  end-to-end KL / top-1 / PPL vs the current FP16 path on 4×2048 tokens.
- FP8 E4M3 (per-token/per-channel, MXFP8, original or rotated basis): ~31 dB SQNR, mean KL ≈ 0.05, top-1 0.93,
  PPL +2%, i.e. ~360× the FP16-KV-cache yardstick (1.36e-4). **Rejected.**
- INT8 in the rotated (Hadamard) basis: per-token/per-channel KL 7.9e-3. With per-128-K block scales on both sides,
  KL 3.1e-3, top-1 0.985, PPL −0.05%. Original-basis INT8 is far worse (KL 0.18). Parity (KL 1.8e-4) needs 2-pass
  activations + exact weights, which costs ≥ the FP16 path. Decode's existing INT8-activation GEMV (mode 2) costs
  ~1.2e-3 KL vs FP16 GEMV (second yardstick).
- MMA rates (`bench/mma_rate.cu`): INT8 985 TOPS = block-scaled FP8 968 = 2× FP16-acc 483 = 4× FP32-acc 242
  (unthrottled). Plain FP8 f32-acc is half rate.
- Decision: no FP8 path and no `sm_120a` flag change. INT8 W8A8 is left for a user decision (opt-in only). Pursue
  accuracy-preserving FP16 GEMM speed (current `hgemm_f16acc` ~220 TFLOPS ≈ 55% of peak).
- Side finding: `torch._scaled_mm` rowwise with fp16 output is wrong on sm_120 in torch 2.11 (bf16 output and
  tensorwise are fine). cuBLASLt FP8 rowwise reaches 410–470 TFLOPS at our shapes.

## 2026-10-03 — bit-identical TMA fp16-acc prefill GEMM on sm_120 (KEPT 5f45df9) — 04 §4
- Hypothesis: `hgemm_f16acc` reaches only ~55% of the FP16-acc peak, so TMA + warp specialization + bigger tiles
  could give ≥1.3× GEMM. Finding: sustained GEMMs are **power-bound** at 475 W. f16acc runs at 1.94 GHz; kernels
  with more work per clock drop to 1.73–1.77 GHz. So f16acc is at ~80% of the power-limited ceiling. cuBLASLt under
  the same cap: INT8 522 TOPS, FP8 430, FP16 f32-acc 190 (ours 238–250).
- `hgemm_tma.cu`: TMA (128B swizzle) + 3-stage mbarrier ring, 1 producer + 8 consumer warps, 128×128×64 tile, same
  per-element arithmetic (2 chained m16n8k16 f16-acc MMAs per 32 K, add.rn.f32.f16 in K order) → bit-identical to
  f16acc on all shapes/M/output dtypes; `correctness --strict` PASS; greedy outputs identical. Routed from
  `hgemm_recon` (rows ≥ 256, ≥ 128 CTAs); `EXL3_HGEMM_TMA=0` disables.
- Configs in-model (prefill 2k/8k, ABAB): 128×128×64/3st best; 128×128×32/4st −1.5%, /6st −1.5%, 64×64 warp tiles
  (4 warps) −4%, 128×256 −5%, 256×128 −6%.
- Full suite vs `EXL3_HGEMM_TMA=0` (same build, back to back): prefill +7.8/+5.1/+4.4/+3.4/+2.1% at 2k/8k/32k/64k/128k
  (4,239/3,952/3,490/3,034/2,394 tok/s); decode/verify/MTP ±0.1%. nsys 8k: GEMM 1,784 → 1,633 ms (244 TFLOPS),
  total 2,215 → 2,082 ms.

## 2026-10-03 — prefill fusions, narrow k/v, chunk size (accuracy-preserving) — see docs/research/05-prefill-fusions.md
- Hypothesis (04 §5): with the FP16 GEMM at the 475 W power wall, removing elementwise work/traffic (86 ms per 8k vs
  ninfer 13 ms) and amortizing the reconstruct (187 ms) gives a few %. All changes bit-identical by construction;
  verified with `epilogue_test`, `chunk_numerics --save/--against` (8k/16k long-chunk logits, fused path ≥ 1024 rows)
  and `correctness --strict`.
- KEPT 71f5b72 SwiGLU in the TMA GEMM epilogue (gate+up one GEMM, two tensor maps; act_mul_kernel_h half2 math),
  shared hooks in `gemm_epilogue.cuh`. Paired ABAB +0.9/+1.0/+1.0% at 2k/8k/32k. `EXL3_PREFILL_EPI=0`,
  `EXL3_HGEMM_TMA_SWIGLU=0`.
- KEPT 949c18a gated RMSNorm 8 rows/block for rows ≥ 4096: 19.9 → 7.9 ms per 8k; +0.4–0.85% on top of SwiGLU
  (alone 0.0%: non-additive under the cap). `EXL3_GNORM_ROWS=1`.
- REVERTED 31bd4cd/63247f1 residual add in down/o-proj epilogue (+L2 prefetch of the residual tile): +0.2% (range
  −0.3..+0.5), neutral. Kernel hook `hgemm_tma_epi(epi=2)` kept for re-test on a faster (INT8) GEMM.
- Combined: full suite prefill 4,312/4,043/3,557/3,082/2,420 at 2k..128k (+1.7/+2.3/+1.9/+1.6/+1.1% vs TMA-on full
  run); paired ABAB +1.7/+1.4/+1.4%. Decode/verify/MTP ±0.15%, greedy outputs identical. nsys 8k: norm/elementwise
  85.8 → 52.1 ms but GEMM +23 ms (lost power headroom); total 2,082 → 2,077 ms.
- NOT BUILT: k/v N=1024 projections are 12.3 ms per 8k at 224 TFLOPS (bound ~1.2 ms = 0.06%). Reconstruct-in-GEMM:
  bit-identical only by rebuilding each 128×128 Hadamard tile per M tile (16×/chunk) — not viable under the cap;
  descoped to the INT8 agent (user approved INT8 W8A8 mid-task).
- Chunk size (ABAB): 1024 −11.9/−11.1/−7.2% at 8k/32k/128k; 4096 +4.6/+4.1/−0.6% (after fusions), +0.04 GB peak.
  Not bit-identical: mean KL 1.3e-4 / max 2.3e-3 / top-1 100% at 16k (≈ the 8-bit-KV yardstick; the current chunk is
  attended unquantized). Production `chunk_size` change → user decision.
- Bench: `EXL3OPT_CHUNK`, `prefill_ab.sh` (ABAB), `ab_summary.py` (paired deltas), `chunk_numerics.py`,
  `epilogue_test.py`; prefill_ab reports peak VRAM. Caveat: prefill_ab lengths must be multiples of the chunk.

## 2026-10-03 — INT8 W8A8 prefill on sm_120, default on (KEPT d7a1f95 + promotion tweak) — see docs/research/06-int8-prefill.md
- User decision: build the single-pass INT8 path (04's best format, KL ~3.1e-3 accepted), default on for sm_120
  (`EXL3_PREFILL_INT8=0` off), decode untouched; study partial activation quantization as a configurable policy.
- Format (emulator, `bench/int8_study.py`): "half-rotated" weights W_hat.H128.diag(svh) (N side un-rotated, so the
  GEMM output is in the original basis and svh folds into the weight scales) = r basis accuracy: KL 3.03e-3 vs 3.11e-3.
  i8b64 both sides −14%, outlier channels in the rotated basis −8% (k=128) / −17% (k=512); in the original basis
  outliers matter (9.3e-3 → 3.6e-3) but stay worse than rotation. Not built.
- Kernels: `igemm_tma.cu` (TMA + m16n8k32 s8, per-128-K block scales, float-magic exact int32 → fp32 promotion,
  8 warps without producer warp: 9 warps cap registers at 168 and spilled), `int8_quant_act`, `reconstruct_int8h`.
  Promotion: 3-op 441/455 TOPS (gate/down), 2-FFMA 460/477; scale work removed (timing only) 499/515 ≈ cuBLASLt INT8
  509/537; promotion interleaved into the next block's MMAs 415 (worse); BK 64 360; dual-activation SwiGLU tile
  332–348 (gate/up have different suh) → model runs gate/up as 2 GEMMs + silu_mul. Reconstruct: 2 fp32 passes 272 ms/8k
  → fp16 single in-place pass 178 ms (FP16 path's reconstruct 190).
- Validation: real kernels vs emulator KL 3.01e-3 vs 3.03e-3 (all policies within 1e-4); chunk_numerics --int8-ab
  8k + 2048-token tail 3.01e-3 / top-1 98.4% (256-token FP16 tail: 3.1–3.7e-4); correctness --strict PASS (the
  harness never reaches ≥1024 rows: FP16 reference untouched); long-prompt greedy MTP 2/4 identical, others diverge
  at 97/119 of 256, acceptance ±0.01; full suite decode/verify/MTP/plain neutral (±0.4%), bench MTP outputs identical.
- Prefill ABAB (3 rounds): +55.0 / +52.3 / +44.2% at 2k/8k/32k (6,410 / 6,101 / 5,128), 128k +27.2% (3,074);
  full suite +58.7 / +53.4 / +44.2 / +36.7 / +27.1% at 2k..128k. Peak VRAM unchanged. nsys 8k: GEMM 1,655 → 887 ms,
  total 2,077 → 1,341 ms.
- Partial quantization: single-linear KL is floor-dominated (every one of 400 linears 6–13e-5 regardless of size,
  sum 12× the all-INT8 KL; same with an FP16 KV cache) → useless for ranking; instance-greedy at 30% FP16 FLOPs only
  −23%. Per layer type ≈ proportional to FLOPs. Per decoder layer: layers 33–44 most sensitive. Layer-greedy policy
  files (`results/numerics/20261003T113616Z_int8_policy_l*.json`, regex keep-lists via `EXL3_PREFILL_INT8_POLICY`):
  l9 (6 layers, 9.4% FLOPs) KL 2.27e-3, +45.1% at 8k; l19 (12 layers) 1.61e-3, +38.3%; held-out windows confirm.
  Recommendation: code default all-INT8; production model → l9.
- REVERTED (not committed): residual-add epilogue re-test on INT8 −0.3..−0.4% (ABAB 3 rounds).
- Chunk 4096 under INT8: +5.1 / +4.4 / −0.3% at 8k/32k/128k, KL 2.7e-4 vs 2048 → still a user decision.

## 2026-10-03 — user decision: production = l9 partial-INT8 policy, chunk 2048
- Production config: INT8 prefill with the `l9` policy (`06` §4; layers 34–39 FP16, real-kernel KL 2.27e-3 vs FP16,
  +45% at 8k vs FP16) and chunk size 2048 (4096 rejected).
- Policy copied to a stable path: `policies/swift-1.5-qwen3.8-27b-exl3-4.50bpw_int8_l9.json` (original
  `results/numerics/20261003T113616Z_int8_policy_l9.json` kept as is).
- The bench defaults to it (`bench/__init__.py` sets `EXL3_PREFILL_INT8_POLICY` unless the caller sets it or
  `EXL3_PREFILL_INT8_FP16`); `EXL3OPT_INT8_POLICY=all|fp16|<path>` switches. `env.prefill_int8.policy/policy_file`
  are recorded in every result. No layer indices in exllamav3 code.
- From here on, end-to-end prefill A/Bs use l9 as the primary config; kernel-level work may be measured on all-INT8.

## 2026-10-03 — correction: production = all-INT8, no layer policy (chunk 2048)
- The user switched the production config to **all-INT8 without a layer policy** (the code default). Rationale: the
  l9 policy is model-specific, and they don't want per-model calibration; the INT8 path should stay model-agnostic.
  Chunk size stays 2048.
- The bench default is back to all-INT8 (`bench/__init__.py`: `EXL3OPT_INT8_POLICY` unset = all-INT8, recorded as
  policy `none`). The l9 file stays in `policies/` as an optional example (`EXL3OPT_INT8_POLICY=l9`). The policy
  mechanism is unchanged. End-to-end A/Bs use all-INT8 as the primary config; the new comparison baseline is
  `results/baseline_int8.json` plus a full run. (A quick l9 run, `results/20261003T160103Z_baseline_l9.json`, had
  already finished; it is kept for reference but is not a baseline.)
- Re-baseline (all-INT8, HEAD e00f4fe = INT8 path incl. 2-FFMA promotion): `results/baseline_int8.json` (quick,
  = `20261003T160326Z_baseline_int8.json`) and `results/20261003T160424Z_baseline_int8_full.json` (full). Full:
  prefill 6,912 / 6,222 / 5,167 / 4,247 / 3,092 tok/s at 2k / 8k / 32k / 64k / 128k; decode bs1 75.9 / 74.2 / 68.6 /
  63.4 / 55.2 at 0 / 4k / 32k / 64k / 128k; MTP e2e 151.3, plain e2e 72.8. New comparison baseline; older ones kept.

## 2026-10-03 — INT8 follow-ups (07): faster INT8 weight reconstruct (KEPT) — see docs/research/07-int8-followups.md
- Baseline nsys 8k (HEAD, all-INT8; `results/profiles/*_int8head_categories.json`): total 1,304.7 ms; GEMM 852.6,
  reconstruct 176.6 (13.5%), act quant 39.8, attention 102.5, GDN 58.3, norm/elementwise 73.3 (act_mul 25.5).
- Hypothesis: `reconstruct_int8h` runs at ~1.0–1.2 TB/s effective (trellis read + INT8 write) vs ~1.6 practical;
  per-warp independence + register-resident rows + coalesced stores give ~20% on the kernel, ~2% prefill.
- `reconstruct_int8h_v2_kernel` (bit-identical wq / sw, `bench/recon_test.py` on 10 real layers K3–K6): each warp owns a
  16-row band end to end (contiguous packed load, dequant, row transform with only `__syncwarp`), rows stay in
  registers, column maxima via fp16 per-warp slots (exact), register 4x4 byte transposes, staged 128-byte column
  stores. Kernel 135.5 → 108.0 µs (gate K5), 127 → 103 (down K4), 43.5 → 34.1 (gdn z/out).
  Tried on the way: v2 with 16-byte scattered column stores −10% only (stores cost ~12%: a coalesced-store timing hack
  showed it); persistent grid + register prefetch of the next tile: no gain (not latency-bound). Removed.
- Paired ABAB (`EXL3_RECON_INT8_V=1` = old kernel): +2.4 / +2.3 / +1.8% at 2k / 8k / 32k (3 rounds, all positive;
  6,695 / 6,342 / 5,310 tok/s), +0.9% at 128k (2 rounds). In-model logits bit-exact (chunk_numerics 16k --against),
  correctness --strict PASS, int8-ab 8k + 2048 tail KL 3.01e-3 (unchanged). ncu is not available (no GPU counter
  permission in the rootless container).
- Rejected without building: f32x2 packed FMA for the promotion — compiles for sm_120 but runs at half rate (emulated;
  `bench/ffma2_rate.cu` microbench: 47.7 vs 95.4 TFLOPS).

## 2026-10-03 — INT8 GEMM block-scale overhead (07 §2): fragment-ordered scale layout (KEPT)
- Hypothesis (06 §6.2): the ~8% gap to the no-scale mainloop is MMA drain + promotion burst at each 128-K block end.
  **Wrong.** Timing-only variants (sustained, M 2048, gate/up | down TOPS): current 462 | 478; constant scales
  (no scale loads, all 128 FFMAs kept) 502 | 521 (= the no-scale ceiling); scale loads kept but 1-FFMA promotion
  (makes the 8 s_a loads dead) 499 | 520; warps 4–7 started 2 µs late (phase-shifted promotions) 456 | 474 (no
  effect); 4 vector loads (same bytes) instead of 8 scalar s_a + 4 float2 s_w 471 | 492; the same prefetched one block
  ahead 468 | 489 (not latency); vector loads that always hit L1 481 | 501. So the cost is the 12 scattered per-thread
  scale loads per block (L1-miss path + instructions), not the FFMAs.
- REJECTED: two-phase "split" mainloop (H0 MMAs || H1 promotion and vice versa, B fragments loaded twice): 433 | 450,
  −6% (bit-identical). Activation scales via a 1D bulk copy into the stage ring + LDS (`SA_SMEM`): +1% gate/up, 0
  elsewhere; with fragment order 469 | 487 (< plain FO). Both removed.
- KEPT: fragment-ordered ("FO") block-scale layout (`igemm_layout.cuh`): within each 128-row tile of `sa` (rows padded
  to 128) and 128-column tile of `sw`, a GEMM thread's 8 scales per block are contiguous → 2 + 2 `LDG.128` instead of
  8 + 4 loads. Producers (`int8_quant_act`, both `reconstruct_int8h` kernels) write it; non-default tilings read it via
  the index functions. `EXL3_IGEMM_FO=0` = plain layout. Sustained TOPS 477 / 497 / 470 (gate/up, down, qkv; was
  461 / 480 / 458, +3%). Bit-identical (igemm_test all shapes/M incl. 1501; chunk_numerics 16k FO=0 vs 1 bit-exact;
  correctness --strict PASS; int8-ab KL 3.01e-3 unchanged).
- Paired ABAB (FO=0 vs 1): +2.2 / +2.1 / +1.6% at 2k / 8k / 32k (3 rounds, ranges +1.5..+2.3), +0.9% at 128k (2
  rounds). 6,809 / 6,455 / 5,383 / 3,150 tok/s.

## 2026-10-03 — shared activation quantization across sibling projections (07 §3): emulated, NOT BUILT
- Idea (06 §6.1): gate/up, q/k/v and GDN qkv/z quantize one activation in the group reference's basis
  (x·suh_ref → H128); each sibling's weights absorb the difference along K, W_s = (H·diag(suh/suh_ref)·H)·W_hat·H·diag(svh).
  That gives one A operand → single-A fused SwiGLU (act_mul gone) and fewer quant calls.
- Emulation (`int8_study` basis `s`, 4 × 2048, `results/numerics/20261003T164204Z_int8_study.json`): mean KL
  **3.05e-3** vs 3.03e-3 for the built `h` format (p99 0.035 vs 0.033, max 0.105 vs 0.206, top-1 0.984 vs 0.987,
  ΔPPL +0.16 vs +0.22%) → accuracy unchanged within noise. Sanity: `s:f16:f16` = `h:f16:f16` = 1.83e-4.
- Cost side: suh are scaled sign vectors (|suh| ~0.006–0.017, varying), so H·diag(d)·H is a dense 128×128 mix along K:
  every sibling tile (up, k, v, z ≈ 30% of weight bytes, ~7.4 G weights per chunk) needs two extra 128-point passes
  in the reconstruct (with a CTA-wide exchange, breaking v2's warp-owned bands). Measured pass cost when not
  DRAM-bound (gdn.z fp16: plain reconstruct 24.5 µs vs both-sides Hadamard 51.7 µs) → ~+25 ms per 8k, vs ~35 ms saved
  (act_mul 25.5 + ~25% of the 40 ms quant). Net < 1% before the power-cap discount, plus a new reconstruct variant,
  cross-module sibling plumbing and a single-A SwiGLU kernel. Stopped here (task rule: < ~1%).

## 2026-10-03 — opt-in resident INT8 weight cache (07 §4, `EXL3_PREFILL_INT8_WCACHE_GB`, default off)
- Question (06 §6.3): reuse INT8 weights across chunks if VRAM allows. Production config (153,600-token 8-bit cache,
  MTP draft) after an 8k prefill: 20.2 GB allocated (peak 20.6), **~10.0 GB free** of 31.4 GB
  (`bench/vram_check.py`). INT8 weights of all 401 prefill linears: 22.7 GB, so only a subset fits.
- Built: `EXL3_PREFILL_INT8_WCACHE_GB=<GiB>` (exl3_int8.py budget per device; `set_wcache_budget()` at runtime):
  linears claim the budget in first-use order and keep their (wq, sw) resident; a cached linear skips its per-chunk
  reconstruct in every later chunk and request. Released on unload / CPU swap; invalidated if the scale layout
  toggle changes. Bit-identical (chunk_numerics 16k with 8 GB vs saved reference: bit-exact; correctness --strict PASS
  with and without). Default 0: no VRAM or behaviour change unless set.
- Paired ABAB vs 0 (3 rounds, bench cache 40k): 4 GB +1.7 / +1.7 / +1.3% at 2k / 8k / 32k; 8 GB +3.3 / +3.3 / +2.7%
  (7,030 / 6,654 / 5,521 tok/s), 128k +1.4% (2 rounds). ≈ +0.4% per GiB at 8k; peak allocation + exactly the budget.
- Production budget (e.g. 6–8 GB of the ~10 GB headroom) is a user decision (VRAM for other uses / safety margin).

## 2026-10-03 — INT8 follow-ups (07) summary — see docs/research/07-int8-followups.md
- Kept defaults (bit-identical): reconstruct v2 (3075900), fragment-ordered block scales (8283bbb). Combined paired
  ABAB vs the old kernels: +5.0 / +4.6 / +3.9 / +2.2% at 2k / 8k / 32k / 128k. Full suite vs `baseline_int8` full:
  prefill 7,239 / 6,475 / 5,336 / 4,356 / 3,148 tok/s (+4.7 / +4.1 / +3.3 / +2.6 / +1.8%); decode / verify / batch /
  MTP / plain neutral, outputs identical (`results/20261003T165524Z_int8fu_full.json`, quick `..165427Z_int8fu.json`).
- Opt-in: resident INT8 weight cache (affc9d9), +0.4% per GiB at 8k; production budget = user decision (~10 GB free).
- Not built: shared activation quantization (KL fine, net < 1%); GEMM split mainloop / SA_SMEM (rejected).
- nsys 8k (`results/profiles/*_int8fu_categories.json`): total 1,304.7 → 1,261.5 ms; reconstruct 176.6 → 136.3.
- Top next idea (needs user input): layer-major multi-chunk prefill (bit-identical to chunk 2048, reconstruct once
  per G chunks; est. +5% at G = 2, +7–8% at G = 4; lengthens one generator iteration like chunk 4096).

## 2026-10-03 — attention profile vs context (08 §1)
- Prefill (one 2048 chunk at past 0/32k/64k/128k, `results/profiles/*_base_pf*`): attention share 8.8 / 45 / 61 / 76%;
  Triton `_paged_attn_prefill_kernel` 1.53 / 12.8 / 24.2 / 49.0 ms per layer (34 / 133 / 139 / 136 TFLOPS, fp32-acc
  HMMA = half rate), plus the fp16 staging dequant of the whole window (0.03-0.6 ms per layer, ~0.5 GB transient at 128k).
- Decode (BC graph, Triton split kernel on the packed cache, no fp16 copy): S=1 0.36 / 0.82 / 0.93 TB/s at 4k / 32k /
  128k plus a 10 µs combine; S=5 0.19-0.32 TB/s (K/V re-read 3x: 16 rows per program = 2 heads x 8 positions).
  Attention 26% (S=1) / 49% (S=5) of the step at 128k.
- bench/profile.py: S>1 decode profiles now load the MTP history buffers (they crashed before).

## 2026-10-03 — qattn decode: CUDA flash-decoding from the 8-bit cache (KEPT, c1d211d) — see 08 §2
- Hypothesis: a split kernel that shares K/V across all G x q_len rows and fills the GPU from the live length reaches
  ~1.6 TB/s: decode +10-15% at 128k, S=5 ~3x faster at depth.
- Built: keys on M / rows on N; QK^T u8 x s8 IMMA on raw bytes with q as 16-bit fixed point (hi/lo int8, exact int32);
  PV f16 MMA with register-built V^T fragments; split ranges from device seqlens; merge kernel with fp32 H32.
- Config sweep (bench.qattn_test, 16 layers of cache): S=1 best = 2 key-group warps, 2 stages, 2 CTAs/SM (171.7 µs at
  128k = 1.66 TB/s); 3-4 stages at 1 CTA/SM 20% slower; more CTAs (510/680) no better. S=5 best = 1 warp per 8-row
  block, 16-key stages x 3 (180 µs = 1.58 TB/s; Triton 898 µs). Min keys per split 128 (256 starved 4k).
- Numerics: in-model decode KL vs Triton 2.35e-3 looked alarming; established the harness noise floor: an exact fp32
  reference kernel (EXL3_QATTN_DEC_REF) is 2.47e-3 / 3.79e-4 (decode / verify) from Triton and 2.84e-3 / 3.26e-4 from
  qattn, and a pure split-count change of qattn gives 2.7-3.1e-3 / 2.7-3.2e-4 -> noise level. Kernel-level error vs
  exact fp32 is 2.5-3.5x lower than Triton's. bench correctness gained --ref-dir for such studies.
- Full suite: decode +1.1 / +2.5 / +5.7 / +9.1 / +15.0% at 0 / 4k / 32k / 64k / 128k, S=5 +2.2 / +16.8 / +58.6% at
  4k / 32k / 128k, MTP e2e +2.6%, plain e2e +2.2%, bs4/bs8 @4k +2.4 / +3.6%, outputs identical.

## 2026-10-03 — qattn prefill: causal prefill from the 8-bit cache (KEPT, 5d507c6) — see 08 §3
- Hypothesis: exact hi/lo IMMA QK^T (2x the fp32-acc HMMA rate) + fp32-acc PV, no staging copy -> attention ~1.3x
  faster, ~+8-10% prefill at 128k.
- Kernel (micro, vs Triton incl. staging): 2k ctx 396 vs 491 µs, 32k 9.7 vs 11.8 ms, 128k 38.7 vs 48.5 ms (172 vs 137
  TFLOPS); error vs exact 2-3x lower. In-model per layer/chunk 12.8 -> 10.6 ms (32k), 49.0 -> 38.3 ms (128k).
- But the following INT8 GEMMs run 4-9% slower in the same profiles (power cap): ABAB -0.9 / -0.2 / +0.8% at 2k / 8k
  / 32k (3 rounds), +4.3% at 128k (2 rounds, +4.3/+4.4); marginal chunk +4 / +12 / +20% at 32k / 64k / 128k. Kept
  (long-context win, more accurate, -0.5 GB transient); default-on below 32k is a user decision.
- REJECTED (speed-only, micro 32k): single-int8 q per row (-15% kernel, ~70x error; would need per-group scales + KL
  study), f16-accumulate PV with per-16-key flush (+7% slower). Kept as EXL3_QATTN_PF_MODE toggles only.
- Numerics: attention-only KL 2.6e-4 at 16k (top-1 1.0); correctness prefill KL 1.3e-4; int8-ab 3.23-3.66e-3 vs
  3.01e-3 (Triton staging) / 3.45e-3 (Triton direct dequant) = same noise band, pass.
- Correctness reference regenerated for the new default path (old: results/reference/pre08/); --strict PASS.
- Full suite `results/20261004T020118Z_qattn_full.json` vs int8fu_full: prefill -7.9 / -2.2 / 0.0 / +1.1 / +3.8% at
  2k..128k (single run, 2k is the cold first chunk; the ABAB numbers above are the reliable ones), decode/verify/MTP
  as in the decode entry.

## 2026-10-04 — rebase onto upstream v1.5.4 (branch rebase-1.5.4) — see 09
- Pristine vendor commit 5682512 (tree == upstream v1.5.4^{tree}), then our 17 exllamav3/ commits replayed with
  `git format-patch -- exllamav3/` + `git am -3` (cebe1e9/d9ee3f7 dropped: an accidental SQ_ROWS_MAX change and its
  revert, net zero). One conflict: mlp.py (upstream `capture_sens` calibration hook) -> fused SwiGLU skipped when
  capture_sens is set. Delta vs vendor is otherwise textually identical to the old one.
- Correctness vs old reference: logits bit-exact (prefill/decode/verify), MTP gens identical, plain:code differs at
  token 16. Attributed to upstream 3bbc777 (EXL3 GEMM 32/48/64-row tiles + new autotune buckets for M > 16): the
  77-token prompt is ingested at M = 76 on that path; pristine v1.5.3 vs v1.5.4 at M = 73/76/127 not bit-exact (top-1
  0.986-1.0, KL 2-4.5e-4), M = 16/512 bit-exact; our tree all-switches-off == pristine v1.5.4 bit-exact.
- Reference regenerated (old in results/reference/pre154/, incl. old autotune seed; seed now = live tune cache);
  `--strict` PASS. All-switches-off (EXL3_GEMV_PDL/HGEMM_TMA/PREFILL_EPI/PREFILL_INT8/QATTN_DECODE/QATTN_PREFILL=0,
  EXL3_GNORM_ROWS=1) vs a pristine-v1.5.4 reference: `--strict` PASS.
- Quick `results/20261004T124031Z_rebase154.json`: decode/verify/MTP e2e unchanged vs pre-rebase (76.36 / 72.33 @32k,
  S5@32k 59.69, MTP e2e 155.3; outputs + acceptance identical to baseline_int8); prefill 6,854 / 6,533 / 5,512 (single
  cold run, treat as neutral); MTP TTFT reasoning 100.9 -> 67.7 ms (-33%, upstream multi-row tiles), code/prose -3%.

## 2026-10-04 — DFlash2 Phase A: draft quants, draft length, VRAM vs MTP (MEASUREMENT) — see 11
- Draft z-lab/Qwen3.8-27B-DFlash2 (public, 50307d4) -> /opt/models/exl3opt; EXL3 4/5/6/8 bpw via our convert.py
  (uncalibrated, ~1 min each). Runs in sibling container `exl3opt-drafts` (+ /drafts mount; compose now declares it).
- New `bench spec` (12 prompts x 512 greedy tokens, production 153,600-token 8-bit cache, per-round draft stats, VRAM
  accounting incl. the target's recurrent history, context sweep, losslessness vs plain greedy top-2).
- Short-context e2e (plain 75.1): MTP 3/4/5/6 = 157.1 / 162.9 / 164.2 / 162.7 (tau 2.99-3.65); DFlash2 ndt7 bf16 /
  8 / 6 / 5 / 4 bpw = 178.9 / 182.5 / 183.3 / 184.1 / 184.3 (tau 3.83 / 3.74 / 3.72 / 3.74 / 3.70). ndt 7 > 6 > 5 > 4
  for every quant; dyn7 never better. Repeats within 0.6%.
- Quant vs bf16 tau (paired, ndt7): 8/6/5 bpw -1.6/-2.1/-2.0% (indistinguishable), 4 bpw -3.0% (-1% vs 5 bpw).
- VRAM draft-side at rest (vs plain 19.11 GiB): MTP4 +1.09; DFlash2 5bpw/7 +3.89 (W 1.35 + stock KV 1.56 + recurrent
  history 0.99 vs 0.57 at ndt4: ~145 MiB per draft step). Flat from 0 to 128k context (all preallocated). bf16 fits
  (26.8 GiB device used @128k).
- Long context (2-4 prompts): DFlash2 5bpw/7 vs MTP4 139.9/141.5 @8k, 126.2/134.1 @32k, 115.3/119.1 @128k -> no gain.
- Lossless: all divergences (DFlash2 and MTP control) at plain's 2nd choice, top-2 gap <= 0.043, same positions.
- Recommendation: 5.0 bpw, static ndt 7 (+13% short-context e2e vs MTP4); Phase B ring would bring the cost to ~+2.4 GiB.
- 2026-10-04 — DFlash2 closed by user decision; see docs/research/12-dflash2-conclusion.md. Focus returns to MTP.

## 2026-10-04 — MTP4 round profile (MEASUREMENT, HANDOFF 2a) — see 13
- New `bench/mtp_profile.py`: per-round phase breakdown of the stock Generator's MTP4 rounds (timer / torch.profiler with
  launch-correlated phase attribution / per-module attribution), production config, GPU idle (0%, 34 C) before.
  Results `results/profiles/20261004T170804Z_mtp4-round.json`, plain M=1 reference `..._171115Z_plain-round.json`,
  kernels M=1/5/8 `results/kernels/20261004T171224Z_m1-vs-m5.json`.
- Round wall 19.38 / 19.80 / 20.43 / 23.15 ms at ctx 0 / 8k / 32k / 128k (plain M=1 step 13.08 / - / 13.84 / 15.80).
  ctx 0 GPU: verify 15.43 busy + 0.77 idle; draft MTP layer 4 x 0.197; draft LM head 4 x 0.497 (= 2.0 ms, 10% of the
  round); rollback/fixup/sampling 0.2 busy; GPU idle 1.78 ms total (draft-loop host syncs ~0.5, verify-internal 0.77,
  accept tail ~0.45). 15-17 cudaStreamSynchronize per round (draft ids D2H for the host-side embedding, per-position sampling).
- Verify M=5 = +2.84 ms over M=1 decode: linears ~+2.1 (int8 sq GEMV only for m <= 2; M=5 runs the autotuned fp16
  `exl3_gemm_kernel` / QTIP gemv, no PDL; microbench M=5 +8..+50% per layer, M=8 == M=5) + GDN history kernel +0.59
  (0.82 vs 0.23 ms; writes 720 MiB of states per verify). Rewind = 160.6 us state copy when a draft is rejected.
- Context scaling is all attention: +2.73 ms verify (qattn 180.6 us/layer @128k, ~1.5 TB/s) + 0.80 ms draft (1 layer
  read 5x per round). 163 -> 119 tok/s at 128k = -13% round cost, -16% acceptance (tau 3.29 short set vs 2.5-2.8 on the
  long-document prompts); at 8k the drop is nearly all acceptance (+2% round time).
- Ideal verify stream (14.54 GB weights + state + KV @1.79 TB/s) = 41% / 43% / 46% of the round at 0 / 32k / 128k.
- Ranked opportunities (13 §5): M<=8 int8 GEMV for verify (+8-13%), truncated-vocab draft head (up to +9% minus tau
  loss), state replay (+2.5-4%, -0.42/-0.56 GiB), draft-loop graphs (+1.5-3%), verify graph-boundary idle (+1.5-2.5%),
  batched greedy accept (+1-1.5%), fixup folded into draft step 0 (+1%), windowed draft attention (+3.5% @128k, -0.3 GiB).

## 2026-10-04 — Small-M verify GEMV (13 §5 #1b + #1) — see 14
- Hypothesis (13): the M=5 verify runs the fp16 GEMM / QTIP GEMV without PDL (+25-50% per layer over M=1, flat to
  M=8); a weight-streaming int8 GEMV reading the weights once for all rows should save ~1.5-2 ms per round (+8-13%).
  GPU idle (0%, 34-36 C) before every run; container exl3opt-drafts.
- Step 0: PDL + pre-wait L2 weight prefetch in the cooperative fp16 GEMM / MGEMM / QTIP GEMV (`exl3_pdl.cuh`,
  `EXL3_GEMM_PDL=0`): bit-exact, S=5 fwd +0.2% (paired 4 rounds, +0.1..+0.2), M=1 0.0%. Kept (also feeds the MGEMM
  bundles that stay on the fp16 path). `results/ab/20261004_gemm-pdl_fwd.jsonl`.
- Step 1 iterations (kernel microbench L2-cold, M=5 vs fp16 base):
  - plain multi-row dp4a sq instances M=3..8: ALU-bound, wins only at M=3 (qkv 27.3 -> 23.1), M=5 +15..+40%,
    M=8 up to +155%. Rejected.
  - row products on the tensor cores (mma.m16n8k32 u8.s8, A = decoded mul1 words, B = activation splats; exact = dp4a
    sums): unit loop flat in M (knock-out: no staging/no epilogue 18.0/18.5/19.3/18.9 us at M=1/3/5/8 for qkv), but
    staging (~1.3 us/row) and the split-K combine (down K4 M=8 +21 us) scale with M; uint32 splats + static scale table
    collapsed residency at M >= 6 (two waves; gate K3 M=6 66 us).
  - int8 byte activations (+16 B row pad, bank-conflict free), union smem (row halves | epilogue tmp + scales),
    batched-load Hadamard staging with folded max, warp-per-row combine (16 B loads), residency-consistent grid.
  - register pin sweep: 64/80 regs spill inside the MMA loop (+20..+200%); 2 blocks/SM (128 regs) spill-free and best.
  - `__noinline__` staging/epilogue: slower (ABI frames) and left completion counters non-zero after some launches
    (smallm_test + counter check; sanitizer clean, not reproducible in isolation); inlined. Root cause not found.
  - M=1-identical k-slicing (rows bit-identical to decode; verify KL 1.6e-3 vs 2.1e-3): +5..+25% kernel time on the
    big layers, also with a decoupled launch grid. Rejected.
- Final (`results/kernels/20261004T220429Z_smallm-v2.json` vs `..._172012Z_smallm-base.json`): M=5 -4..-19% on all
  shapes (K5 gate -1%), lm_head M=5 -3.5%; M=3..6 win everywhere (K5 gate M=6 +3%); M=8 mixed (-7..+9%) -> default
  cap m <= 6 on cc 12.x (`EXL3_GEMV_SMALLM=0` off, `=N` cap). M<=2 instances unchanged (regs 47/48/61/63/64).
- Correctness: prefill/decode bit-exact; `EXL3_GEMV_SMALLM=0` strict PASS. Verify segment top-1 0.9938, KL 2.13e-3,
  PPL +0.85% vs stored (fp16-verify) reference (int8 decode vs fp16 on the same harness: top-1 0.992, KL 1.5e-3).
  `bench.smallm_test`: rel RMS vs fp32 0.70-0.85% at all M, rows with M=1 slicing exact, counters clean.
- e2e (same build, toggled; `bench/smallm_e2e.sh`): MTP4 161.2 -> 170.7 (+5.9%), MTP5 162.6 -> 170.0 (+4.6%), MTP6
  161.3 -> 161.7 (cap; m<=8: 159.6); spreads <= 0.1%; tau unchanged (3.291). Lossless: all divergences at plain's 2nd
  choice, top-2 gap <= 0.053 (off: <= 0.043). 32k MTP4 132.4 -> 138.3 (+4.4%, 2 repeats identical). fwd S=5 +7.4% /
  +6.9% @32k, S=6 +5.2%, S=1 0.0%. Round wall 19.70 -> 18.56 ms (ctx 0), 20.79 -> 19.65 (32k); verify busy 15.74 ->
  14.60 ms (+2.0 over M=1, was +3.15). Prefill 2k/8k 0.0%. Results `results/spec/20261004T22*_smallm-*.json`,
  `results/profiles/20261004T2226*_smallm-prof-*.json`, `results/ab/20261004_smallm_*`.

## 2026-10-04/05 — Recurrent-state replay for speculative rollback (13 §5 #3) — see 15
- Hypothesis (13 §4): the history verify writes 720 MiB of per-token GDN states per MTP4 round (0.82 vs 0.23 ms for
  M=1) and keeps 4 extra 144 MiB states per slot. A read-only verify that records the update inputs (~21 KB/token/layer)
  plus a replay of the accepted tokens at commit should save ~0.5 ms/round (+2.5%) and ~0.56 GiB at MTP4, bit-exact.
  GPU idle (0%, 36-37 C) before the runs; container exl3opt-drafts.
- Implementation: `gdn_replay.cu` record kernels (state slice in registers, inputs copied to a per-slot replay buffer)
  + `batched_state_replay` (one launch over all layers) from `GDNState.rewind`; covers every `GDNLayerState` user
  (GDN, KDA, Mamba2; 128x128 and generic kernels); BC graphs patch the buffer pointer (`GP_gdn_rule_replay`);
  `flush_replay` in `prepare_for_recurrence` / `stash`. `EXL3_RECURRENT_REPLAY=0` disables.
- Kernel iterations (CUPTI per layer, S=5, bs1): history 18.8 us; record v1 (direct port, v_split 4) 10.8 us; +smem
  chunk preload / parallel norms / 1 barrier per token: 10.8 us (no change: not latency-bound); cause = 122 regs x 512
  threads -> 1 CTA/SM, 192 CTAs on 170 SMs = 2 waves; v_split 2 -> 7.2 us, 1 -> 7.5 us; final rule: largest split with
  bsz*nv*split <= SMs. Replay commit 197-205 us for 48 layers (old rewind copy 182-196 us, but only on rejection).
- Correctness: `bench.replay_test` all families x S=1..8 x bs1/2 bit-exact (outputs, replayed states vs history and
  in-place, untouched slots); `correctness --strict` vs a replay-off reference from the same build PASS (prefill /
  decode / verify bit-exact, generations identical); vs the stored reference identical to main (verify KL 2.13e-3 from
  14). e2e: 36/36 generations token-identical on vs off, same round counts. Upstream GDN unit tests pass.
- e2e (`bench/replay_e2e.sh`): MTP4 170.7 -> 176.7 (+3.5%), MTP5 170.1 -> 177.6 (+4.4%, now best), MTP6 161.7 -> 169.7
  (+4.9%); 32k MTP4 138.3 -> 143.3/143.4 (+3.7%, tau 2.723 both); fwd S=5/6/7 +3.5/+4.3/+5.0%, S=1 0.0%; round wall
  18.55 -> 17.98 ms (ctx 0), 19.64 -> 19.00 (32k); verify busy -0.68 ms, commit +0.02 ms. Note: one MTP4-on repeat
  (175.1) overlapped an accidental model load in the container (failed at load); median unaffected.
- VRAM (production cache, -ndt N): draft-side 1.190 -> 0.632 GiB (MTP4, -0.558), 1.332 -> 0.634 (MTP5, -0.698),
  1.473 -> 0.636 (MTP6, -0.837); history now ~2 MiB per draft position instead of 145 MiB.

## 2026-10-05 — MTP per-round overhead (13 §5 #4-#7) — see 16
- Step 0: correctness reference regenerated from main 791c256 (post 14/15; old one in results/reference/pre14/); strict
  passes bit-exact. GPU idle (0%, 35 C) before every run; container exl3opt-drafts.
- Baseline profile (main): round 17.93 ms (ctx 0) / 19.05 (32k), 18.7 stream syncs/round, profiled idle 1.74 ms
  (unprofiled wall - busy: 0.92). Trace gap analysis of the verify: E->G 128 x 2.06 us, G->E 128 x 1.64 us, E->E 69 x 0.39,
  intra-graph 630 x 0.07 -> 0.55 ms of boundary idle; graph->graph microbench ~2.7 us.
- #6 hypothesis: per-step D2H of drafted ids (host embedding lookup) + per-position sampling readbacks cost ~0.3-0.5 ms.
  Device-side lookup of the host bf16 embedding through a mapped alias (cudaHostRegister in place, 0.09 s / 2.5 GB),
  device draft loop (one readback), batched greedy acceptance (one sync), async fixup uploads. Syncs 18.7 -> 2, round
  17.92 -> 17.73 / 18.98 -> 18.69; MTP4 176.9 -> 179.5 (+1.5%), MTP5 177.5 -> 180.2 (+1.5%), 32k 143.55 -> 144.65 (+0.8%)
  / 137.65 -> 139.0 (+1.0%); token- and round-identical; S=1/S=5 fwd 0.0%. First 32k sweep read 0.0%: the table
  registration landed in the first timed generation -> moved to Generator construction. Kept.
- #4: after #6 the draft phase idles 0.10 ms/round (profiled upper bound, <=0.5%). Dropped as neutral, not implemented.
- #5 hypothesis: one graph per forward removes ~0.5 ms of boundary idle per verify and ~0.4-0.7 ms per decode step.
  Model-level torch CUDA graph (fwd_graph.py) over blocks + norms + head, BC classes launch inline when the stream is
  capturing (nested graph launch in capture: "operation not permitted", tested). First try never captured: Qwen3.5
  passes its own (mrope) positions tensor -> static positions buffer added. Round 17.73 -> 17.19 / 18.71 -> 18.34;
  MTP4 179.4 -> 184.3 (+2.7%), MTP5 180.2 -> 184.6 (+2.4%), 32k 144.7 -> 148.5 (+2.6%) / 139.2 -> 142.4 (+2.3%); plain
  decode e2e 74.4 -> 77.2 (+3.8%), step 13.20 -> 12.79 ms (32k 13.97 -> 13.75); identical tokens/rounds (MTP and plain);
  capture 4-8 ms, +0.03 GiB. Kept. Benign torch cudaMallocAsync warnings on graph eviction / exit.
- #7: fixup folded into draft step 0 (bs1, deferred for continuing jobs). Round -0.07 ms, but draft numerics change
  (M=A rows): MTP4 184.2 -> 185.2 (+0.5%, tau 3.291 -> 3.296), MTP5 184.6 -> 184.7 (tau 3.519 -> 3.509), 32k +0.6% /
  -0.1%; outputs differ at near-ties (11/12, 9/12 identical). Dropped (neutral for MTP5, breaks round identity).
- Total: MTP4 176.9 -> 184.3 (+4.2%), MTP5 177.5 -> 184.6 (+4.0%), 32k 143.5 -> 148.5 (+3.5%) / 137.65 -> 142.4
  (+3.5%), plain +3.8%; round 17.93 -> 17.19 ms (ctx 0), 19.05 -> 18.40 (32k), 21.12 at 128k; unprofiled idle 0.92 -> 0.28.

## 2026-10-05 — consolidation (HANDOFF items 4, graph hygiene, bench decode path, re-baseline)
- Item 4: removed the opt-in INT8 weight cache (`EXL3_PREFILL_INT8_WCACHE_GB`, affc9d9): `exl3.py` / `exl3_int8.py` are
  back to their pre-affc9d9 state (no other code used it; off by default). `correctness --strict` PASS bit-exact
  (`results/correctness/20261005T125229Z_rm-wcache.json`).
- Forward-graph hygiene (16 #5 follow-up). Root cause of the "Attempting uncaptured free of a captured allocation"
  warnings: under the cudaMallocAsync backend (bench default, TabbyAPI `cuda_malloc_async`) torch marks every allocation
  made during a capture as captured and warns on any later free outside a capture, whatever the teardown order. The
  only such tensors were the graph's outputs (logits, exported MTP hidden state), kept as the graph's static outputs
  and freed at eviction / unload / exit (diagnosed by address: exactly y and export_states warned). Fix
  (fwd_graph.py): output shapes recorded on the last eager warmup call, static outputs allocated before the capture,
  the graph copies into them as its last nodes, and every capture-time tensor is released inside the capture (own
  frame; errors returned as text so no traceback carries tensors out). A first try left a loop variable bound to an
  export tensor past the capture -> freeing it before the graph's first launch is cudaErrorInvalidValue (abort):
  capture-time tensors must never escape. Per-key bookkeeping (warmup counts, specs, refused keys) capped at 256.
  Result: no warnings (strict correctness run, 27-key LRU stress with 19 evictions, exit). `correctness --strict` PASS
  (`results/correctness/20261005T130341Z_fwdgraph-hygiene.json`). Copy cost (ABAB, spec 12x512 x3): MTP4 184.45 /
  184.18 vs old 184.26 / 184.21, plain 77.19 / 77.15 vs 77.16 / 77.15 -> neutral.
- Graph cache bound (stress: ctx 3.5k-36k x draft 0/4/6, 27 distinct keys): <= 8 graphs (LRU), <= 16 rows each; keys
  change with bsz, rows, block-table width (16-page = 4096-token steps of the live context), cache, slots, mode.
  VRAM: CUDA's graph memory pool stays at 32 MiB for 1..8 graphs (shared; cudaDeviceGraphMemAttribute), plus static
  outputs per graph (rows x 248,320 x 2 B: 0.5 MiB at S=1, 2.4 MiB at S=5, <= 7.6 MiB at 16 rows); device used flat
  after the 8th capture. Note: CUDA keeps the 32 MiB graph pool after reset()/unload until cudaDeviceGraphMemTrim.
- Bench harness: `measure.decode_pass` (bench run decode / S=5 / bs4-8, fwd_ab) now passes Generator-identical paged
  params (pinned block table padded to 16 pages, pinned lengths/positions/ids, stable recurrent slots across warmup +
  reps, MTP verifier export on verify) -> takes the model-level forward graph like production; `details.fwd_graph_keys`
  records it; `EXL3OPT_DECODE_PATH=legacy` = old batch_shape method. Smoke: graphs for (1,1), (1,5), (4,1); decode ctx0
  78.6 tok/s (legacy-method baselines ~76.4). Full suite gains the `bench spec` metrics (spec.py refactored into
  measure_e2e / measure_context / draft_side_bytes, reused): MTP4/MTP5/plain e2e 12x512, MTP4/MTP5 @32k, draft-side
  VRAM at the production config (smoke: 0.632 / 0.634 GiB = 15's values). Full loads via load_spec (-ndt 5, 8 slots).
- Re-baseline (GPU idle, 46 C at start; batch `results/scratch/baseline154.sh`): full suite on main 002b360 (all defaults)
  -> `results/baseline_v154.json` (12.2 min); same suite on pristine upstream v1.5.4 (scratch tree up154, its own build
  dir) -> `results/upstream_v154_full.json`; prefill ABAB ours/upstream x2 (`results/prefill_ab/v154_ours_vs_upstream_ab.jsonl`).
  Now vs upstream: prefill 6,661 / 6,325 / 5,326 / 3,262 vs 3,817 / 3,664 / 3,277 / 2,311 (2k/8k/32k/128k, ABAB; paired
  deltas within 0.1%); decode bs1 78.55 / 74.28 / 64.88 vs 71.74 / 67.18 / 57.16 (0/32k/128k); S=5 @32k 67.29 vs 52.83;
  MTP4 / MTP5 e2e 184.1 / 184.8 vs 159.7 / 161.2; @32k 148.8 / 142.8 vs 122.1 / 121.0; plain e2e 77.17 vs 70.65;
  draft-side VRAM 0.632 / 0.634 vs 1.19 / 1.33 GiB; tau 3.291 vs 3.286 (MTP4). MTP numbers match 16 (184.3 / 184.6).

## 2026-10-05 — Layer-major multi-chunk prefill (HANDOFF item 3) — see 17
- Hypothesis (07 §5/§6): the INT8 weight reconstruct is 10.8% of 8k prefill and runs once per layer per 2048-chunk;
  running each module over G consecutive chunks with one rebuild per group removes (1 − 1/G) of it, bit-exact.
  Estimate +5% at G = 2, +7–8% at G = 4; cost ~one block of INT8 weights (~0.4 GB) + G chunk hidden states.
- Built: `exllamav3/model/prefill_group.py` (`Model.prefill_group`, `Model.prefill_group_size`; module-type allowlist
  Embedding / norms / Linear / TransformerBlock over Attention or GatedDeltaNet with GatedMLP or MLP, else G = 1;
  per-chunk params, recurrent positions set per chunk), `exl3_int8.weight_group_scope` (reuse (wq, sw) per linear
  within a module's group, budget `EXL3_PREFILL_GROUP_WCACHE_MB` = 1024), generator: `Job.prefill_group_chunks`
  appends the chunks later steps would plan, stopping at cached pages / partial-page matches / recurrent checkpoint
  boundaries / the last-page stash; per-chunk post-processing (MTP shift + draft prefill, page bookkeeping, hashes)
  unchanged and after the forward. `EXL3_PREFILL_GROUP` (default 4 where INT8 prefill is on, 1 = off),
  `EXL3_PREFILL_GROUP_BUSY` (default 1: one chunk per step while other jobs decode). Bench: `prefill_ab --separate`,
  `measure.prefill_chunks`, `chunk_numerics` groups per env, `bench/prefill_gen.py` (generator hashes/TTFT/interleave).
- Correctness: `chunk_numerics --context 16384` G = 2 / 4 / 3 vs saved G = 1: bit-exact. Generator MTP4 greedy at
  5k / 16.5k / 40k prompts + prompt-cache reuse (+2k suffix): identical hashes for G = 1 / 2 / 4, 2 rounds.
  `correctness --strict` PASS (`results/correctness/20261005T183145Z_r17-group.json`).
- Prefill ABAB (`--separate`, 3 rounds, `results/prefill_ab/r17_group_ab.jsonl`), G = 4 vs 1: 2k −0.3% [−1.7, +0.1]
  (one chunk, noise), 8k **+8.1%** [+6.7, +8.2], 32k **+6.9%** [+5.6, +7.1], 128k **+4.3%** [+3.5, +4.3]; G = 2:
  +5.1 / +4.3 / +2.7%. G = 8 vs 4 (`r17_g4_vs_g8_ab.jsonl`): +0.6% 32k, +0.3% 128k (noise) for 2x step length and
  +0.16 GB -> default 4. Peak alloc over the run (128k): 18.97 -> 19.34 (G = 2) -> 19.42 (G = 4) -> 19.57 GiB (G = 8).
- Generator (`results/prefill_ab/r17_generator.jsonl`): TTFT 16.5k 2.865 -> 2.722 s (−5.0%), 40k 8.02 -> 7.64 s
  (−4.7%), 5k unchanged (the last ~4k prompt tokens stay ungrouped: near-end checkpoint every 2048). Peak +0.45 GiB.
  Interleave (A decoding MTP4 at 17.3 ms/step, B = 32.8k prompt): A's step gap while B prefills 398 ms (G = 1) /
  400 ms (G = 4, busy 1, default) / 681 ms (busy 2) / 1,261 ms (busy 4, max 1.56 s); B TTFT 6.52 / 6.55 / 6.24 /
  6.03 s.
- Quick suite vs baseline_v154 (`results/20261005T183147Z_r17-group.json`): prefill 8k +5.4%, 32k +6.3% (suite pass
  timed at marks: the 8k mark sees groups 1+3), decode / S=5 / MTP neutral (±0.1%), MTP outputs identical.
- Verdict: kept, default G = 4 / busy 1. GPU idle (0%, 34–50 C) before every batch; container exl3opt-drafts.

## 2026-10-05 — Prefill attention v2 on the 8-bit cache (HANDOFF items 5 + 7) — see 18
- Profile (v1): qattn prefill kernel = 52.8% of GPU kernel time in a 128k prefill, 18.5% at 32k (nsys, G = 4);
  128 threads, 255 regs (+44 B spills), 86 KB smem -> 1 CTA/SM = 1 warp per scheduler; 171-174 TFLOPS; ncu blocked
  (ERR_NVGPUCTRPERM, RmProfilingAdminOnly 1). nvidia-smi during the kernel: 470-490 W, reason 0x4 (SW power cap),
  2.6-2.8 GHz -> power-capped. NVML refreshes clock/power only every 500 ms.
- Hypothesis (08 §5 #1): 8 warps per 64 rows (2 per scheduler) + V dequantized once per tile into smem removes the 4x
  per-warp V conversion; estimate kernel -15-25%, prefill +4-8% at 128k.
- Built `qattn_prefill_v2.cu` (hd 256): warp pairs split QK keys / PV output groups (acc 128 -> 64 regs), row max / pair
  sums / P exchanged through smem with v1's summation order rebuilt -> bit-identical; V tile fp16 in swizzled smem
  (ldmatrix.trans); q fragments in registers; per-warp fp32 K scales; rescale skipped when alpha == 1 (exact).
  Mode bit 4 in ext.qattn_prefill; `EXL3_QATTN_PF_V2` (default on sm_12x, 0 = v1), `EXL3_QATTN_PF2_CFG` (experiments).
- Variants (microbench v1 -> v2): first version (3 stages, q in regs) +2.5/+2.5/+5.0% at 8k/32k/128k; q in smem with
  2 stages -9/-11/-8% (smem traffic); 4 stages = 3 stages (noise); + fp32 K scales + lazy rescale: +3.7/+5.8/+6.9%
  (2k +7.4%). Dropped: q corr terms in registers (neutral/-1%); forced 1-4 splits (identical: not wave-bound).
  Bit-identical to v1 at 1-4 splits in every configuration.
- Prefill ABAB (3 rounds, --separate; r18_pfv2_ab.jsonl): v2 vs v1 -0.1 / +0.5 / +1.4 / **+3.4%** at 2k/8k/32k/128k
  (6,631 / 6,881 / 5,789 / 3,521 tok/s); Triton vs v1 -0.1 / -0.5 / -1.6 / -4.6%. Below the +4-8% estimate: the kernel
  gain is ~7% at the cap, x 53% share, minus the power give-back below.
- Power/clock (bench/clock_probe.py, in-stream clock64/%globaltimer probes; r18_clock_probe.jsonl), 32k: GEMM segments
  4,215 ms @ 2,529 MHz (Triton) vs 4,298 @ 2,459 (v1) / 4,308 @ 2,451 (v2); the clock gap is the same 0-2 / 2-20 /
  20-100 ms after attention; clock falls during qattn (2,757 -> 2,624 MHz; Triton 2,773 -> 2,730). Under nsys the
  kernels right after attention take identical time (o_proj IGEMM 286.9 / 287.1 / 286.6 us). 8k: no difference.
  => not a transient: the cap's long averaging window lowers the whole layer's clock when the faster attention spends
  more of the budget. No exact software mitigation beyond fewer joules per attention FLOP; raising the power limit is
  the lever (HANDOFF 9).
- Item 7 (r18_item7_short_ab.jsonl, 4 rounds): Triton vs qattn v2 -0.2% [-0.5, -0.1] at 2k, -0.8% at 8k -> qattn
  neutral-or-better everywhere, no crossover, no gating needed.
- correctness --strict PASS bit-exact; quick suite decode/verify/MTP within +-0.2%, MTP outputs identical.
- Verdict: kept, default on. GPU idle (0%, 36-42 C) before each batch; container exl3opt-drafts.

## 2026-10-06 — Prefill gap to ninfer NVFP4: per-op / energy breakdown (analysis only) — see 19
- Question: prefill still ~1.7-1.9x behind ninfer NVFP4; where exactly, and what is closable under the constraints
  (EXL3 weights, INT8 activations, no FP8 activations, no calibration, chunk 2048, no persistent weight copy)?
- Tools (bench only): `bench/opbreak.py` (NVTX-instrumented capture per TransformerBlock/Attention/GDN/MLP/Linear/norm,
  `grp:` ranges per layer-major group; `energy` = per-length NVML energy counter + instant power/clock; `nvmllog`),
  `bench/nsys_ops.py` (kernel -> layer/op via the NVTX stack at launch, ours and ninfer's own ranges),
  `prefill_numerics.quant4` (nvfp4 / mxfp4 / i4bNN) + `EXP=fp4` in int8_study, `EXL3OPT_QSIM` q fake-quant in
  chunk_numerics, FP4 MMA kinds + NVML pJ/op in `bench/mma_rate.cu` (`-DRANDOM=1` random operands).
- ninfer-ref:local image was missing (pruned); rebuilt from /opt/models/ninfer/src/refimg/Dockerfile (binary unchanged).
- nsys, ms per 2048 chunk ours / ninfer: ctx 0 cold 276.7 / 146.8 (1.89x), 8-16k steady 338.3 / 207.7 (1.63x),
  28-36k steady 435.9 / 264.2 (1.65x). Gap at 28-36k: attention +58.2, MLP gate+up +46.2, down +22.6, 8-bit
  projection GEMMs +10.0, act_mul+residual +9.5, rebuild +8.7 (31.0 at a single cold 2k chunk), act quant +6.5,
  norms +5.2, GDN glue +1.6, gaps +1.7; GDN scan a tie (11.8 vs 11.4).
- ninfer layers 56-63 are FP8 MLPs: there a GDN layer is 4,381 vs 3,423 us (1.28x) = our gap at equal 8-bit precision;
  counterfactual all-FP8 ninfer: ours 1.30x (8-16k) / 1.38x (28-36k); FP4 MLP factor 1.25x / 1.20x (52.5 ms/chunk).
- Energy: both power-capped throughout (0x4); J/token (energy counter, ~0.84x instant power on this board) ours
  0.057/0.055/0.067/0.113 vs ninfer ~0.032/0.033/0.042/0.068 at 2k/8k/32k/128k; ninfer runs at a LOWER SM clock
  (1,978 vs 2,157 MHz at 8k). In-model pJ/op at 475 W: our INT8 GEMMs 1.01-1.07, ninfer FP8 0.86-0.92, NVFP4 0.50;
  attention 2.9 vs 1.85 pJ/FLOP (MMA floors 0.77 / 0.62 -> non-MMA energy 1.73x). MMA-only pJ/op (random operands):
  INT8 0.33, FP8 unit-scale 0.37, NVFP4 0.17, f16-f32acc 0.87.
- FP4 numerics (EXP=fp4, 4 x 2048, vs FP16 path): W4A4 nvfp4 KL 0.513 (+37.6% PPL), mxfp4 0.692, A4-only 0.298,
  W4-only 0.306, int4 b32 0.520, MLP-only nvfp4 0.369; production INT8 3.05e-3 -> FP4 not closable.
- q precision (chunk_numerics 16k + 256 tail vs qattn): int8 per (row,32) 2.45e-4, int8 per row 2.60e-4, FP8 per
  (row,32) 4.49e-4, FP8 per row 6.33e-4; yardstick Triton-vs-qattn 2.65e-4 -> single-int8 q at the noise floor.
- Ranked closable (19 §5): attention v3 (128-row CTA exact + single-int8 q) ~+1.5/+5/+13% at 8k/32k/128k; 8-bit GEMM
  efficiency (128x256 tile, merged sibling GEMMs via shared act quant) ~+5-6%; elementwise fusion (single-A SwiGLU,
  norm->quant, residual epilogue) ~+3%; rebuild->GEMM via L2 ~+1% (+3.5% at 2k); GDN glue +0.5%. Total est.
  +13/+12.5/+15/+18% at 2k/8k/32k/128k (-> ~7.5k/7.7k/6.6k/4.2k), ~1.4-1.65x to ninfer would remain.
- No exllamav3 code changed. GPU idle (0%, 35-44 C) before every run; container exl3opt-drafts. Data: results/r19/.

## 2026-10-06 — 8-bit prefill GEMM efficiency (HANDOFF 7a.1): tiles, grouped siblings, shared quant — see 20
- Hypothesis (19 #2): 128x256 CTA tiles (-25% L2->smem bytes/MAC) + sibling GEMMs merged through one activation
  quantization (gate/up with SwiGLU epilogue, q/k/v, GDN qkv/z): est. +3-6% prefill.
- Built `igemm_grp` (igemm_tma.cu): up to 4 segments per launch (own A/B maps, scales, output, runtime epilogue incl.
  single-A SwiGLU in registers), 6 tile configs; bit-identical to v1 per segment (igemm_grp_test: all configs/shapes/
  epilogues exact). `int8_quant_act_multi` (x read once, one operand per suh; exact). `reconstruct_int8h` kmix: K-side
  H diag(suh_s/suh_ref) H in packed fp16 for weights consuming a sibling's activation basis.
- 128x256: a 64x64 warp tile needs 256 regs for int32 block partials + fp32 totals -> only as sequential sub-tiles
  (2x4 warps 2x(64x32), or 4x2 warps with A in registers). Spills 8-128 B; plain GEMMs 2-6% below 128x128 (gate/up
  436 vs 465 TOPS) at a 4-8% higher SM clock at the same 475 W -> IPC-limited, not power. 2x48 KB stages: 317 (spills).
  128B swizzle with 64-byte TMA boxes overflowed smem (TMA writes 128-byte rows) -> 64B swizzle as v1. Deferred
  promotion (PIPE): neutral. Grouped kernel with dynamically indexed param fields was 2% slow -> compile-time selects.
- Kept configs: single projections stay v1; plain groups g0 (128x128); single-A SwiGLU g2 (128x256): 451 vs 428 TOPS-
  equivalent for gate+up GEMMs + silu_mul (+5.3%). Groups: attn qkv 447 vs 436 (+2.5%), GDN qkv+z 445 vs 444.
- Shared quant on real layers (shared_quant_test): rel. RMS vs FP16 0.00843 vs 0.00841 own-operand (up), fold exact in
  fp32 (4e-7); rebuild with kmix 153 vs 103 us (fp32 pass 185, first version 212).
- nsys 8k (+8 chunks): shared(all groups) span -1.6% (act_mul gone, gate/up GEMM+act_mul -4.4%, quant halved, rebuild
  +0.6 units); exact grouping +0.4%; GDN qkv/z grouping +1.5% on those ops -> rule `_group_saves_waves` (group plain
  siblings only if one launch saves 128x128 tile waves, SM count): attn qkv yes (11 vs 12), GDN no (13 vs 13).
- First ABAB (GDN grouped too) round 1: -1.5/+0.2/-0.1/-0.1% -> stopped, profiled (above), rule added.
- Final ABAB (prefill_ab --separate, 2 reps, 3+3 rounds, both orders; r20_grp_ab*.jsonl) vs EXL3_IGEMM_GROUP=0:
  +0.5/+1.7/+1.6/+0.9% and +0.6/+1.9/+1.5/+1.0% at 2k/8k/32k/128k; exact grouping (EXL3_IGEMM_SHARED=0) -0.2..-0.1%.
  Peak alloc 19.417 -> 19.420 GB.
- Numerics (int8_eval 4x2048 vs FP16): before 3.01e-3/top1 0.9846/dPPL +0.31%; default 3.05e-3/0.9851/+0.25%;
  last-sibling basis 3.06e-3/0.9858/+0.33%; first build (GDN shared) 3.10e-3 and 3.04e-3 -> within the spread of
  equivalent realizations. chunk_numerics int8-ab 8k+2048: 3.71e-3/0.980 vs 3.66e-3/0.9775. EXL3_IGEMM_SHARED=0 and
  EXL3_IGEMM_GROUP=0: chunk_numerics 16k bit-exact vs a reference from the pre-20 tree. correctness --strict PASS.
- clock_probe 32k: +1.8% tok/s, time-weighted SM clock 2,456 -> 2,398 MHz (MLP segment 2,380 -> 2,200, attention
  2,688 -> 2,610): the fused GEMM spends more of the 475 W budget; ~+4% at equal clock.
- Quick suite vs baseline_v154: decode / S=5 / MTP e2e neutral (+-0.1%), MTP outputs identical.
- Verdict: kept, default on (EXL3_IGEMM_SHARED=0 exact grouping, EXL3_IGEMM_GROUP=0 off). GPU idle (0%, 35-44 C)
  before each batch; container exl3opt-drafts.

## 2026-10-06 — Apples to apples on turboderp's 4.00 bpw EXL3 vs ninfer NVFP4 (HANDOFF 7b) — see 21
- Question: speed against ninfer on the same base model (official Qwen3.8-27B), not Swift 4.50. Model
  `SC_4.00bpw_H5_V6` (MTP head present, mtp_bits 4; vision tower not loaded). No exllamav3 changes; main 401fe8c.
- Harness: `EXL3OPT_MODEL` already selected the model everywhere (documented now); added `bench/ninfer_corpus.py`
  (ninfer `--corpus` id files from the bench tokenizer/template: workload, 12 spec prompts, 4 x 32k context prompts),
  `bench/a2a_batch.sh` (host-side batch: rotating prefill rounds ours / pristine upstream / ninfer, full suites, ninfer
  decode + spec blocks with `-pg P,511` = 512 outputs, MTP3 `bench spec` at the production cache, ninfer drift block),
  `bench/a2a_summary.py`. `ninfer-ref:local` had vanished again; rebuilt from refimg/Dockerfile.
- Batch 09:00-10:22 UTC, GPU idle before each step, 475 W. Prefill (3 rounds, --separate, paired): ours 6,709 / 7,039 /
  5,906 / 3,568, upstream 3,777 / 3,680 / 3,301 / 2,321, ninfer 12,529 / 11,379 / 9,528 / 5,805 (2k/8k/32k/128k);
  ninfer/ours 1.87 / 1.62 / 1.61 / 1.63 (same as on Swift, 19). Same-session 4.00 vs Swift 4.50 prefill (2 rounds):
  Swift -0.8 / -1.2 / -1.2 / -0.9%.
- Decode bs1 0/32k/128k: ours 85.0 / 80.1 / 69.3, upstream 76.5 / 71.4 / 60.0, ninfer 79.3 / 75.1 / 65.8. MTP4 e2e
  (12x512): ours 191.5 (tau 3.268), upstream 166.1 (3.246), ninfer 180.5 (3.265); MTP3: 185.7 / 161.5 / 173.0; ninfer
  MTP3 + --lm-head-draft 183.7; MTP5 ours 188.8. MTP4 @32k: 159.0 / 125.8 / 152.5 (ninfer tau 2.87 vs 2.78); MTP3 @32k
  159.5 / 134.1 / 143.8 (lm-head-draft 156.2). Plain e2e 83.5 / 75.3 / 78.9. ninfer block 2 reproduced block 1 within
  0.01%.
- VRAM at 153,600-token cache + MTP (nvidia-smi peak with a 32k prompt): ours 20.3, upstream 20.6, ninfer 25.6 GiB
  (ninfer weights 19.40 GiB incl. FP8 embedding; ours 12.42 + 0.31 GiB, embedding in host RAM).
- Quality: no bf16 on the host -> no KL run; turboderp's card: SC 4.00 H5 KL 0.0062 / PPL 1.3424, NVFP4 (unsloth)
  0.0092 / 1.3458 (bf16 1.3333).
- Verdict: on the same model class ours beats ninfer by 4-7% at every decode-side metric at equal acceptance (11% for
  MTP3 at 32k), and trails by 1.6x in prefill (FP4 MLP + 8-bit implementation gap, 19).

## 2026-10-06 — Prefill attention v3: 128 rows per CTA (exact) + int8 q option (HANDOFF 7a.2) — see 22
- Hypothesis (19): attention is the largest closable gap (161 vs 103 ms per chunk at 32k, 2.9 vs 1.85 pJ/FLOP, excess
  outside the MMAs). Studied ninfer's `mxfp8_kv_tiled_mma_kernel`: 128 rows/CTA, 8 warps x 16 rows x full D, 64-key
  tiles, single stage, FP8 q per row, K with ONE scale per key (no per-group promotion), exp2 with the scale in an
  FFMA. Our hot loop: v2 780 instr per warp tile (336 FLOP/instr) vs ninfer ~1,400 FLOP/instr; the biggest non-MMA
  item is the per-32-group promotion (LEA + I2FP + FFMA + accumulator-quad MOVs per score and group) -- cache format.
- ALU microbench (sm_120): FFMA 130/clk/SM, IMAD 65, I2FP+FFMA+IADD 69 elem, ex2 17; fma.rn.f32x2 lowers to 2 FFMA.
  -> magic-number int->float not cheaper than LEA + I2FP; not built.
- v3 kernel (`qattn_prefill_v3.cu`): 8 warps x 16 rows over all 256 dims (v1 per-warp arithmetic, no cross-warp
  exchange), q-lo in registers / q-hi in smem, v2's V dequant + lazy rescale; each 64-row half streams v1's split
  tile range -> torch.equal v1 at splits 1-4, in-model 32k/128k bit-exact, correctness --strict PASS. 255 regs,
  44-52 B spills. Kernel 32k 9,273 -> 8,160 us (-12.0%), 128k 37,566 -> 32,876 (-12.5%); 2k-6k 5-12% SLOWER at one
  split (384 CTAs quantize worse) -> exact v3 only where splits > 1 (>= 8k), v2 below (both exact).
- Tried: corr added after IMMA instead of as accumulator init (MOV -> IADD, neutral); in-place V dequant into the
  ring stage + two-phase q staging -> 3 stages for exact: kernel -0.9% (4 runs), kept; 4 stages for int8 q: exceeds
  smem; int8 q 3 vs 2 stages: -3.6%.
- int8 q options (EXL3_QATTN_PF_Q8=row|g32): one IMMA per 32x32; kernel -25% / -22% vs v2; row == v1 mode 1 bitwise.
- ABAB (3 rounds, --separate) vs v2: exact +0.0/+0.5/+2.3/+6.7%, int8 row +0.2/+1.5/+5.7/+15.9%, g32
  +0.1/+1.2/+4.8/+13.0% at 2k/8k/32k/128k; confirmation (3-stage exact, 2 rounds): +2.3/+6.8% and +5.3/+15.6% at
  32k/128k.
- clock_probe: attention ms 1,278 -> 1,151 (exact) / 977 (row) at 32k, 19,985 -> 17,659 / 14,904 at 128k at the SAME
  SM clock; GEMM segments unchanged or slightly faster -> no power-cap payback this time (energy per FLOP down:
  ~2.6 / ~2.2 pJ/FLOP vs 2.9).
- Numerics (bench.attn_numerics, 4 windows, vs exact path): tail 2048 mean KL row 2.97/3.13/3.13e-3, g32
  3.02/3.14/3.13e-3, Triton 2.96/3.07/3.18e-3, split1 2.99/3.13/3.11e-3 at 16k/32k/128k; tail 256: row
  2.9/3.7/3.3e-4, g32 2.7/3.6/3.4e-4, Triton 2.7/3.2/3.3e-4, split1 2.7/3.5/2.9e-4 -> within the yardsticks.
  correctness vs stored ref: row prefill/decode/verify KL 1.49e-4/3.49e-3/3.87e-3, g32 1.36e-4/3.41e-3/3.83e-3,
  Triton 1.28e-4/3.38e-3/3.21e-3.
- MTP: with int8 row as default the quick suite changed 2/3 greedy outputs, acceptance prose 0.396 -> 0.365, e2e
  -2.1%. bench spec MTP4 12x512: tau exact 3.291 / row 3.235 / Triton 3.256; paired dtau row -0.041 +- 0.023
  (1.8 sem), Triton -0.019 +- 0.038; 32k tau 2.78 / 2.80 / 2.81. Borderline -> int8 row NOT default (briefly made
  default + reference regenerated, rolled back; reference unchanged). Left as a switch for the user.
- Final default: v3 exact. correctness --strict PASS; quick suite decode/S=5/MTP +0.2..+0.3% neutral, MTP outputs
  identical. GPU idle (0%, 35-44 C) before each batch; container exl3opt-drafts.

## 2026-10-06 — 22 §7: paired acceptance / quality study of int8-row prefill q (EXL3_QATTN_PF_Q8=row)
- Hypothesis: the §5 12-prompt tau shift (-0.041 +- 0.023, 1.8 sem) is realization noise from reshuffled greedy
  continuations, not a bias; expected |dtau| < 0.02 on a large paired set, inside the exact-path yardsticks.
- Tool: bench/accept_study.py (+ .sh, data/accept_prompts.json): 108 short (12 spec + 96 new: code / reasoning /
  chat / 2k-6k docs), 40 long (8k-32k prose/code), 28 needle (32k / 128k, needle + distractor). MTP4 greedy x 512 at
  the production spec config, variants exact / row / triton / altsplit (split count 1<->2) / exact2 switched
  in-process per prompt (rotated order); teacher-forced KL / top-1 / NLL over the exact continuation.
- Sanity: exact2 == exact tokens 108/108, teacher-forced logits bit-exact 148/148; the 12 spec prompts reproduce
  section 5's separate-process numbers exactly (pooled tau 3.291 / 3.235 / 3.256).
- dtau vs exact (mean +- sem): short 108 row +0.004 +- 0.012 (Triton -0.001, altsplit +0.009); 96 new short row
  +0.010 +- 0.013; long 40 row +0.028 +- 0.022 (Triton +0.055, altsplit +0.059); short+long 148 row +0.011 +- 0.011
  (Triton +0.014, altsplit +0.023). Per-prompt dtau sd 0.12-0.18 for every variant; Triton - altsplit -0.011 +- 0.013.
- KL / top-1 vs exact: short row 3.76e-4 / 0.9955, Triton 3.58e-4 / 0.9951, altsplit 2.62e-4 / 0.9963; long
  4.22e-4 / 0.9931, 4.26e-4 / 0.9933, 4.01e-4 / 0.9932; dNLL of continuation +0.0001-0.0005 for all.
- Needle: 28/28 pass for every variant (32k and 128k), distractor never given; answer NLL within yardsticks.
- Speed: short e2e 180.5 = 180.5 tok/s; long TTFT 3.15 -> 3.08 s; 128k TTFT 36.3 -> 33.4 s.
- Conclusion: no measurable acceptance or quality loss -> int8 row is safe to enable by default (user decision;
  default unchanged in code). GPU idle before, 43-68 C, container exl3opt-drafts, 2 h 25 min. Results on the server
  in results/accept/r22b_* (not pulled: the local rsync pull was not permitted in this session).


## 2026-10-07 — 23: elementwise fusions on the INT8 prefill path (HANDOFF 7a.3)
- Measure first (nsys + NVTX, 2048-chunk group at ctx 0 and 40-48k, `results/r23/nsys/ops_base_*`): per chunk
  norms 6.5 ms, activation quants 8.2 ms (down_proj 3.9 of it), MLP residual add 3.0, GDN gated norm 1.9, rope 1.1,
  GDN glue / a-b proj / copies ~4.6; 1,949 kernels. Norms are DRAM-bound on the cold fp32 residual (layer-major
  groups). The single-A SwiGLU tile (20) holds whole 128-K blocks of down's input. Hypothesis: fusing quants into the
  producers + the residual into down's epilogue saves ~11 ms nominal, ~+3% (19 #3), about half of it under the cap.
- Built (all bit-identical, sm_12x INT8 path, `EXL3_FUSE_<NAME>=0` each, `EXL3_PF_FUSE=0` all; one shared quantizer
  `int8_act_quant.cuh`): SWIGLU_Q8 (SwiGLU GEMM epilogue emits down's INT8 operand via an smem-staged z tile),
  NORM_Q8 (RMSNorm + residual-in emit the sublayer's INT8 operands; bases learned per (sublayer, rows) through a
  PreQuant lookup at every quant site, misses quantize y as before), GNORM_Q8 (GDN gated norm emits out_proj's
  operand, no fp16 output), RESID_EPI (down GEMM `C += acc` with an L2 prefetch of the C tile; first version cost
  +40 us per call because load-add-store per pair serialized the loads -> all loads first: +22 us vs 47 us add kernel).
- Kernel tests (`bench.fusion_test`): all exact. Cold-L2 norm: 39.8 + 18.6 (quant) -> 47.0 us (32.7 without the fp16
  output); residual-in 93.4 + 18.6 -> 100.4; gated norm + quant 64.4 -> 29.8 us; SwiGLU GEMM 1,544 / + quant 1,599 /
  fused 1,563 us; down 729 + add 753 -> fused 749 us (back-to-back, capped).
- Profile after (`ops_{off,on}_*`, int8-row q): span 281.8 -> 276.6 ms (ctx 0), 434.6 -> 429.1 ms (40-48k); quants
  except o_proj gone, residual add gone, norms +1.7 ms (now incl. quant), GEMMs +4.7 ms (epilogues + clock); kernels
  1,949 -> 1,600 per chunk.
- Paired A/B (exact q, before b674104; 8k / 32k, 3 rounds): SWIGLU_Q8 alone +0.8 / +0.4%; leave-one-out vs all on:
  NORM_Q8 +0.5 / +0.5, GNORM_Q8 +0.8 / +0.7, RESID_EPI +1.1 / +1.0, all +2.9 / +2.6% (`r23_f1_ab`, `r23_each_ab`).
- Final A/B with the int8-row q default, all on vs `EXL3_PF_FUSE=0`, 2 runs x 3 rounds in both orders
  (`r23_final_ab{,2}.jsonl`): +2.1% 2k / +2.1% 8k / +1.9% 32k / +1.3% 128k (6-round median; round 1 of each run is
  cold-biased in opposite directions, warm rounds +1.4..+2.4% / 128k +1.1..+1.4%). Peak alloc 19.42 -> 19.44 GB.
- Correctness: the stored reference predated b674104 -> `--strict` FAILed with the new default even with fusions off
  (prefill KL 1.5e-4, decode 3.5e-3), PASSed with EXL3_QATTN_PF_Q8=0 -> regenerated from b674104 defaults with
  EXL3_PF_FUSE=0 (old in results/reference/pre22q8/, 6a8dd40). Fusions on: --strict PASS. Long-chunk logits (16k ctx,
  2048 INT8 tail) bit-exact vs fusions off, with each fusion off, and vs the unmodified pre-b674104 tree.
  int8-ab KL 3.66e-3 PASS. Quick suite on vs off: decode / S=5 / MTP within +-0.13%, MTP outputs identical.
- Not done (each <= 0.2%): rope / q-k norm into the attention q load, o_proj gate+quant and q/g deinterleave in the
  QKV epilogue, skipping the fp16 norm output for MLP/attention (needs a consumer contract), GDN a/b proj / copies.
- GPU idle before every batch (0%, 35-43 C); TabbyAPI held the GPU (30 GB) for a while mid-task; no run overlapped it
  (they would not fit in memory).
  Container exl3opt-drafts. A/B processes ran from snapshot trees (results/scratch/r23ab_*, own extension dir).
