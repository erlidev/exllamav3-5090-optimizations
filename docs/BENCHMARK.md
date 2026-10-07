# Benchmark harness — specification

Goal: answer "did this change make the 5090 faster, and is the output still right?" in **≤ 3 minutes**
(quick suite, warm JIT cache), with numbers stable enough to detect ~2% changes.

Entry point: `python -m bench <command>` inside the bench container (`scripts/dexec.sh ...`).

## Commands
| Command | What it does |
|---|---|
| `run --suite quick\|full [--tag T] [--compare FILE] [--reps N]` | Load model once, run the suite, write `results/<UTC-timestamp>_<tag>.json`, print a table (and a delta table vs `--compare`, flagging changes beyond noise). |
| `correctness [--update-reference]` | Fixed-token logits check vs stored reference (`results/reference/`): top-1 agreement, mean/max KL, max abs logit diff, PPL over a few windows; plus greedy-generation token match. Non-zero exit on failure thresholds. |
| `profile [--steps N] [--context L] [--mode decode\|mtp\|prefill]` | torch.profiler over N steps → top CUDA kernels (total time, count, avg), kernel launches per token, CPU/GPU gap; optional nsys wrapper. Writes `results/profiles/<ts>_<tag>.json`. |
| `kernels [--shapes model\|...]` | Model-free microbench of EXL3 linear kernels at this model's real layer shapes (q/k/v/o, GDN projections, MLP gate/up/down, LM head) for M ∈ {1, 2, 4, 5, 8, 16, 64, 2048}, using real layer tensors loaded from the model files — fast iteration on GEMV/GEMM. |
| `compare A.json B.json` | Delta table between two result files. |

## Default model setup (mirrors production TabbyAPI)
- Model `/models/Swift-1.5-Qwen3.8-27B-exl3-SC-4.50bpw`, text-only (no vision tower loaded).
- Cache: quantized 8-bit K / 8-bit V (`cache_mode 8,8` equivalent), chunk size 2048.
- `cache_size`: big enough for the longest test context (quick: 32k+; full: ~131k).
- MTP draft, 4 draft tokens, where speculative decoding is measured.

## Metrics
- **Prefill** tok/s at 2k, 8k, 32k (full adds 64k, 128k).
- **Decode (model.forward level)** tok/s at bs 1 at context depth 0, 4k, 32k (full adds 64k, 128k);
  also S = 5 forward (the MTP verify shape) per second.
- **End-to-end generator** (exllamav3 Generator, greedy, MTP draft 4): fixed prompts (code, prose,
  reasoning), 256 new tokens each → TTFT, decode tok/s, draft acceptance rate, and output token
  hash (correctness signal: identical for numerically-neutral changes).
- Optional batch: bs 4 / 8 decode (full suite).
- **Environment snapshot** in every result: git commit + dirty-diff hash, GPU name/driver/SM clocks/
  mem clock/power limit/temperature before & after, other GPU processes, torch/CUDA/nvcc versions,
  relevant env vars (TORCH_CUDA_ARCH_LIST etc.).

## Method
- Warmup before measuring; median of ≥ 3 reps with min/max spread; CUDA-event or synced timers.
- Deterministic inputs (fixed token stream, e.g. upstream `eval/perf.py` wikitext workload or a
  bundled text file — no network dependence at run time).
- Noise threshold per metric derived from repeated baseline runs; `compare` marks deltas inside the
  noise band as neutral.

---

# Implementation (bench/, as built)

All commands run inside the bench container: `scripts/sync.sh && scripts/dexec.sh 'python -m bench ...'`.
Runtimes below are with a warm JIT/Triton cache and the model files in the host page cache.

| Command | Runtime | Output |
|---|---|---|
| `run --suite quick [--tag T] [--compare results/baseline.json] [--reps N]` | ~70 s total (load 4 s + warmup 1 s) | `results/<ts>_<tag>.json` |
| `run --suite full` | ~12 min (the spec section is ~9 min of it) | same |
| `correctness [--update-reference] [--strict] [--tag T]` | ~16 s | `results/correctness/<ts>_<tag>.json`; exit 1 on failure |
| `profile --mode decode\|mtp\|prefill [--steps 20] [--context 512] [--seqlen 5] [--trace] [--nsys]` | ~15 s | `results/profiles/<ts>_<tag>.json` |
| `kernels [--m 1,2,4,5,8,16,64,2048] [--iters 50] [--compare K.json]` | ~6 s | `results/kernels/<ts>_<tag>.json` |
| `compare A.json B.json` | instant | delta table (run or kernels results) |
| `noise R1.json R2.json R3.json ...` | instant | rewrites `bench/noise.json` |

Files: `bench/model.py` (loading via `exllamav3.model_init.init`, workload text, prompts), `bench/measure.py`
(prefill / forward-level decode / generator), `bench/run.py` (suite definitions), `bench/correctness.py`,
`bench/profile.py`, `bench/kernels.py`, `bench/report.py` (tables, compare, noise), `bench/env.py` (snapshot),
`bench/data/` (bundled `workload.txt` = upstream eval text *Pride and Prejudice* (public domain, ~165k tokens);
`prompts.json` = code / prose / reasoning chat prompts).

## Model setup
**Alternate model:** `EXL3OPT_MODEL=<dir>` replaces the default test model for every bench entry point (`run`, `spec`,
`prefill_ab`, `mtp_profile`, ...; recorded as `model.model_dir` and in `env`). The default stays Swift-1.5 4.50 bpw.
Example (21): `EXL3OPT_MODEL=/drafts/Qwen3.8-27B-exl3-SC_4.00bpw_H5_V6` in the `exl3opt-drafts` container. The
correctness reference is per model (only valid for the default).
`model_init.init` with `-cq 8,8 -chunk_size 2048 --mtp -ndt 4` (+ `model.warmup()` timed separately); the
vision component is never instantiated. `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` is set by default to
mirror TabbyAPI's `cuda_malloc_async: true` (`EXL3OPT_ALLOC=native` opts out). Quick: cache 40960 tokens,
1 recurrent-state slot (model_init default). Full: cache 132096 tokens, 8 slots (needed for bs 4/8), loaded through
`bench.spec.load_spec` (same `model_init` path plus per-load VRAM accounting) with `-ndt 5`, i.e. recurrent history
for the MTP5 measurements; the `mtp_*` metrics still draft 4 tokens.

## What each metric is
- `prefill_tok_s@N`: one chunked (2048) prefill pass from position 0 to the largest N with a fresh recurrent
  state; cumulative time is read at every N (the first k chunks of a long pass are exactly a shorter prefill),
  so one pass yields all lengths. Warmup: 2 chunks with the same `batch_shape` (first use of a shape costs ~1 s).
  3 passes, median. Chunks run layer-major in groups of `EXL3_PREFILL_GROUP` (default 4, see 17;
  `measure.prefill_chunks`); a group never straddles a mark, so marks inside the pass (8k after the 2k mark) see
  shorter groups than a fresh prefill of that length (`prefill_ab --separate` measures each length on its own).
- `decode_bs1_tok_s@D`: 64 `model.forward` steps of 1 token at context depth D (KV < D comes from the preceding
  prefill; GDN states are test states, as upstream `eval/perf.py`), argmax + host readback each step. **Since
  2026-10-05 the forward gets the parameters exactly as `Generator.iterate_gen` builds them** (paged: pinned block
  table padded to 16 pages with one page range per row, pinned cache lengths, RoPE positions for models with position
  offsets, pinned input ids, `pinned_staging`, recurrent states whose slots stay fixed across the warmup and the reps),
  so it takes the production path including the model-level forward graph (16 §4); the 16-step warmup captures the
  graph. `details.fwd_graph_keys` lists the (bsz, seqlen) shapes that ran as graphs. Older results used contiguous
  `batch_shape` paging (upstream `eval/perf.py`), which never takes the forward graph; `EXL3OPT_DECODE_PATH=legacy`
  restores that method for comparisons with them (`results/baseline_v154.json` and later use the paged path).
- `fwd_s5_per_s@D`: same with 5 tokens per forward and `recurrent_history=True` + `state.rewind(0)`, plus the MTP
  draft's verifier parameters (hidden-state export), i.e. the MTP verify step (forward passes per second, not tokens).
- `decode_bs{4,8}_tok_s@D` (full): batched decode, total tokens/s (paged, one page range and recurrent slot per row,
  as concurrent Generator jobs).
- `mtp_*[prompt]`: fresh `Generator` per rep (fresh page table, so no prompt-cache reuse), `GreedySampler`, MTP
  draft 4, no stop conditions → exactly 256 new tokens. `decode_tok_s` = new tokens / `time_generate`,
  `ttft_ms` = enqueue + prefill time, `acceptance` = accepted / (accepted + rejected) draft tokens,
  `mtp_e2e_tok_s[all]` = 3×256 tokens / summed wall time. Output token hashes go to `details.generate`
  (identical hash = identical greedy output). Full adds `plain_*` (no draft).
- Full only, the `bench spec` production metrics (same functions and prompts as `bench spec`, see below):
  `spec_e2e_tok_s[plain|4|5]` (12 prompts x 512 tokens, `--reps` reps, wall time incl. TTFT), `spec_tau[4|5]`,
  `spec_acceptance[4|5]`; `spec_ctx_decode_tok_s@32768[4|5]` / `spec_ctx_tau@32768[4|5]` (4 generations of 384 tokens
  after a 32,768-token workload excerpt, pooled; min/max = per prompt); `vram_draft_side_gib[4|5]` = draft weights +
  draft KV cache + the target's extra recurrent history for that draft length, **stated for the production config**
  (153,600-token cache, one recurrent slot) from the measured components (draft KV bytes per token x 153,600, history
  per slot), so it is comparable with `bench spec` / 15. Details (VRAM accounting, per-prompt token hashes, context
  peaks) go to `details.spec`.
- Every result has `env` (git commit + dirty-diff hash from `.gitinfo.json` written by `scripts/sync.sh`, since
  the server copy has no `.git`; content hash of the exllamav3 sources; versions; env vars), `gpu_before` /
  `gpu_after` (clocks, power limit, temperature, throttle reasons, other compute apps), `model`, `timings`.

## Noise and compare
`bench/noise.json` holds a relative band per metric, derived (`python -m bench noise ...`) from separate quick
runs as max(range of run medians / mean, half the median within-run spread). `compare` / `--compare` marks a
delta as BETTER/WORSE only if |delta| exceeds max(band, 0.5%); metrics missing from noise.json default to ±2%.
It also reports whether greedy MTP output tokens are identical.

## Correctness
Teacher-forced on the bundled text through the production cache path (8-bit K/V, recurrent states), 4 windows:
512-token prefill forward (M = 512), then 32 single-token decode steps (M = 1), then 8 five-token verify steps
(M = 5, recurrent history + rewind). Reference (`results/reference/logits_ref.pt`, ~1.5 MB) stores per position
the top-64 logits/ids, logsumexp and target log-prob, plus a sha256 of each segment's full logits. Reported per
segment: bit-exact, top-1 agreement, mean/max KL(ref‖new) (top-64 + lumped tail), max |Δlogit| on the ref top-64,
PPL and ΔPPL. Plus 128-token greedy generations (2 prompts with MTP, 1 without) vs reference tokens.
Default failure thresholds: top-1 < 0.97, mean KL > 2e-3, |ΔPPL| > 0.5%. `--strict` additionally requires
bit-exact logits and identical generations (use for changes meant to be numerically neutral).

## Profile
torch.profiler (CUPTI) over N steps after warmup; the chrome-trace export is parsed into top kernels (total,
count, per token, avg, % of kernel time), kernels per token, launch API calls and graph launches per step,
GPU busy fraction (union of kernel/memcpy/memset intervals vs wall time of the profiled steps), and inter-kernel
gap histogram. Also an unprofiled tok/s of the same steps. `--nsys` reruns the workload under
`nsys profile --capture-range=cudaProfilerApi` and saves `nsys stats` CSVs (`.nsys-rep` is git-ignored).
`python bench/nsys_categories.py <report.sqlite> --tokens N [--json OUT]` (stdlib only, runs locally or in a container)
breaks a capture down into kernel categories (weight GEMM, weight dequant, activation quant, attention, GDN,
norm/elementwise) for exllamav3 and ninfer kernel names. The sqlite sits next to the `.nsys-rep`. `--mode prefill
--context 0 --steps 4` profiles exactly the 4 chunks covering positions 0..8k.

## Kernels
Loads single `Linear` modules (layer 0 GDN projections + MLP, layer 3 attention projections, LM head, plus K5
qkv/gate/down from layers 29/36) from the model files and calls `Linear.forward` (same kernel selection as in the
model). Primary time is the trimmed mean (200 calls) of the per-call **kernel** time from CUPTI records, with the L2
evicted by a 256 MB **read** before each call (a write-flush leaves ~96 MB of dirty lines that the timed call must
write back: +10–70% at M=1; CUDA events have ~2 µs granularity here). The L2-hot back-to-back time is reported too.

## Autotune cache
exllamav3's coop GEMM autotuner picks kernels by timing and changes numerics with its picks. The bench pins it to
`/cache/exllamav3-autotune/` (seeded from `results/reference/coop_autotune_v1.bin` if missing); regenerate the
reference together with that file if the cache is ever reset.

## Practicalities
- `results/` is not pushed by `scripts/sync.sh` (the server is the source of truth). `results/baseline.json`
  and `results/reference/` live on the server; if you change them locally, push them with
  `rsync -a -e "ssh -o ControlPath=$HOME/.ssh/cm/ubuntu-5090.sock" results/baseline.json ubuntu-5090:/opt/stacks/exl3opt-dev/results/`.
- The container cannot write into `bench/` (rootless UID mapping), so run `python -m bench noise ...` and
  `compare` locally on pulled results (they need only `tabulate`, no torch).
- Prefill is power-capped (475 W) and drifts with GPU temperature (~-0.6% per +3 °C at the start of a run);
  its noise band is ~±2%. Decode-side metrics are an order of magnitude tighter.
- Changes to anything in the decode path should keep `mtp_acceptance[*]` and the output hashes identical when
  meant to be numerically neutral; `correctness --strict` is the hard gate for that.

## Prefill GEMM tools (04-prefill-gemm)
- `python -m bench.prefill_ab [--lengths 2048,8192,32768] [--reps 3] [--separate]`: prefill-only measurement, one JSON
  line (with peak allocated/reserved and the layer-major group size). Env toggles are read per process, so alternate
  A/B processes (ABAB) to cancel thermal drift. `--separate`: each length is its own prefill from position 0 (needed to
  compare `EXL3_PREFILL_GROUP` settings at full groups; 17).
- `python -m bench.prefill_gen [--contexts 5000,16500,40000] [--interleave 32768]` (17): Generator + MTP4, greedy
  generations after long prompts and after the same prompt + 2k tokens (prompt-cache reuse): output hashes, TTFT, peak;
  then job A decoding while job B's long prompt prefills: A's step gaps and B's TTFT. Compare hashes across env
  settings (`EXL3_PREFILL_GROUP`, `EXL3_PREFILL_GROUP_BUSY`).
- `python -m bench.hgemm_bench [--m ...] [--cfgs 4,5,6] [--fp32-out]`: `hgemm_f16acc` vs `hgemm_tma` configs at the
  model's projection shapes, with a bit-exactness check. Back-to-back numbers understate in-model differences
  because sustained GEMMs are power-capped.
- `python -m bench.prefill_numerics`: exact PyTorch emulation of 8-bit prefill GEMM formats (FP8/INT8, original vs
  rotated basis). Per-layer SQNR + end-to-end KL/top-1/PPL vs the FP16 path (~10 min).
- `bench/mma_rate.cu`: register-only MMA issue-rate microbenchmark (`nvcc -arch=sm_120a`).

## Production INT8 policy (bench default)
User decision (2026-10-03): production runs **all-INT8 with no layer policy** (the exllamav3 code default) and **chunk
size 2048**: model-agnostic, no per-model calibration. The bench therefore uses all-INT8 by default
(`env.prefill_int8.policy` = `none`). `bench/__init__.py` offers `EXL3OPT_INT8_POLICY=l9` (the optional example
policy `policies/swift-1.5-qwen3.8-27b-exl3-4.50bpw_int8_l9.json`, `06` §4), `=fp16` (FP16 prefill path,
`EXL3_PREFILL_INT8=0`) or `=<path>` (any policy file); a caller that sets `EXL3_PREFILL_INT8_POLICY` /
`EXL3_PREFILL_INT8_FP16` itself is left alone (`policy` = `caller`). Every result records `policy` / `policy_file`
and the effective keep-list. Comparison baseline from then on: `results/baseline_int8.json` (quick) plus the full run
`results/20261003T160424Z_baseline_int8_full.json` (see LOG); older baselines are kept.

## INT8 prefill tools (06-int8-prefill)
The INT8 prefill path (`exllamav3/modules/quant/exl3_int8.py`) is **on by default on sm_120** for prefill GEMMs with
>= 1024 rows; `EXL3_PREFILL_INT8=0` restores the FP16 path. It is not bit-identical (KL ~3e-3 vs FP16 on 2048-token
windows). `bench correctness` never reaches it (512-row prefill, decode, verify), so the stored FP16 reference and
`--strict` keep working for other changes. Every result's `env` records all `EXL3_*` variables plus the effective
setting (`env.prefill_int8`: on/off on device 0, FP16 keep-list); `prefill_ab` lines carry it as `int8`.
- `python -m bench.int8_eval [--policies "all;l9=@file.json;name=regex|regex"] [--layer-check N]`: real-kernel
  end-to-end KL / top-1 / PPL vs the FP16 path on 4 x 2048-token windows (same metrics as the emulator), one process;
  `--layer-check` compares kernel outputs to the exact emulation per layer.
- `python -m bench.chunk_numerics --chunks 2048 --int8-ab [--context 8192,16384] [--tail 256|2048]`: FP16 vs INT8 prefill
  of a long context, compared on the next `tail` tokens' logits; exits 1 above the thresholds (mean KL 6e-3, top-1
  0.97). Use it as the INT8 expectation check; bit-exactness checks of other prefill work (`--save`/`--against`)
  should run both sides in the same `EXL3_PREFILL_INT8` setting (or with `EXL3_PREFILL_INT8=0`).
- `python -m bench.int8_gen [--contexts 4096,16384]`: greedy MTP generations after long prompts, FP16 vs INT8
  (first divergence, acceptance, TTFT).
- `python -m bench.igemm_test [--m 2048] [--cfgs 0,1,2] [--sustain 2]`: INT8 GEMM correctness (vs FP32 reference, all
  epilogues, SwiGLU bit-identity) + sustained TOPS vs cuBLASLt INT8 and the FP16 TMA GEMM.
- `EXP=fmt,outlier,type,inst,layer,greedy,glayer python -m bench.int8_study`: emulated format / mixed-precision study;
  `glayer` writes `results/numerics/<ts>_int8_policy_l<N>.json` policy files (FP16 keep-lists for
  `EXL3_PREFILL_INT8_POLICY`). `CACHE16=1` uses an FP16 KV cache.
- `python -m bench.recon_test [--variants 1,2]`: INT8 weight reconstruct kernels on 10 real layers: bit-identity of
  wq / sw against the first variant (`EXL3_RECON_INT8_V=1` = original kernel, default = v2) + per-call time (07 §1).
- INT8 toggles from 07: `EXL3_IGEMM_FO=0` (plain instead of fragment-ordered block-scale layout; producers and GEMM),
  `EXL3_RECON_INT8_V=1` (original reconstruct kernel). Both bit-identical to the defaults. (The opt-in resident INT8
  weight cache `EXL3_PREFILL_INT8_WCACHE_GB` of 07 §4 was removed on 2026-10-05.)
  `int8_study` basis `s` emulates one shared activation quantization per sibling group (gate/up, q/k/v, GDN qkv/z).
- `bash bench/prof8k.sh TAG [ENV=...]`: nsys 8k prefill + kernel categories. `bash bench/int8_validate.sh`: the full
  validation batch of 06.

## Quantized-cache attention tools (08-attention)
- `python -m bench.qattn_test --mode decode|prefill [--ctx 4096,32768,131072] [--qlen 1,5|2048] [--layers 16] [--prof]`:
  model-free check of the qattn kernels and the Triton path against exact fp32 attention over the exactly dequantized
  8-bit cache (random K/V with outlier channels, shuffled pages, `--layers` caches so the loop streams from DRAM);
  decode is timed through a CUDA graph. Reports error, µs per layer, GB/s (decode) or TFLOPS (prefill).
- `python -m bench correctness --ref-dir DIR [--update-reference]`: compare against (or write) an alternate reference,
  e.g. an exact fp32 decode attention run (`EXL3_QATTN_DEC_REF=1`, numerics only). The decode / verify segments
  amplify rounding-level attention changes to KL ~2.5e-3 / ~3e-4 (08 §4); use a perturbation baseline before reading
  KL there.
- Toggles: `EXL3_QATTN_DECODE=0`, `EXL3_QATTN_PREFILL=0` (back to Triton); experiments: `EXL3_QATTN_DEC_CFG=kg,t,nst`,
  `EXL3_QATTN_DEC_CTAS`, `EXL3_QATTN_DEC_MINKEYS`, `EXL3_QATTN_PF_SPLITS`, `EXL3_QATTN_PF_MODE` (1 int8 q, 2 f16-acc PV).
- The correctness reference was regenerated with the qattn prefill path (old one in `results/reference/pre08/`).
- `--pf-variants` (18): calls the v1 and v2 prefill kernels directly (ext mode 0 / 4), checks `torch.equal` of their
  outputs at 1–4 key splits and times both at the module's split count. Toggles: `EXL3_QATTN_PF_V2=0` (v1),
  `EXL3_QATTN_PF2_CFG` (v2 stage/q-placement experiments).
- `python -m bench.clock_probe --length 32768 [--cycles 8192] [--dump F]` (18): one separate-length prefill with
  in-stream probe kernels (clock64 over %globaltimer = SM clock at that point) before/after every prefill attention call
  and before every Linear forward; prints segment GPU times and SM MHz per segment kind (`CLOCKPROBE {...}`), plus NVML
  power (only refreshed every ~500 ms by the driver, so not usable per kernel). Alternate env settings across processes.

## Speculative decoding: `bench spec` (11-dflash2-phaseA)
`python -m bench spec --draft none|mtp|<draft dir> [--ndt 4,5,7,dyn7] [--ref results/spec/<plain>.json]` measures one
draft per process at the **production cache** (153,600 tokens, 8-bit K/V, chunk 2048, 1 recurrent slot; `--cache-size`
to change). Results go to `results/spec/<ts>_<tag>.json`; `python -m bench spec-table results/spec/*.json` prints the
summary tables (runs locally). `bench/spec_sweep.sh` is the Phase A sweep (plain, MTP 3-6, DFlash2 bf16/8/6/5/4 bpw x
4/5/6/7/dyn7).
- **Loading**: through `model_init.init` exactly like `bench.model.load` (`--mtp` or `-dm <dir>`, `-ndt max(--ndt)`).
  The draft cache is a full-size 8-bit cache as model_init/TabbyAPI create it (the generator requires equal sizes).
- **Prompts**: `bench/data/spec_prompts.json`, 12 chat prompts (the 3 quick-suite prompts + code writing/refactoring,
  math/logic with thinking, summarization of a workload excerpt, explanation, planning, JSON, translation).
  `--tokens` (default 256, sweep 512) new tokens each, no stop conditions, greedy, fresh Generator per generation.
- **Metrics per draft length** (`--ndt`, `dynN` = `dynamic_draft_tokens` with ceiling N; its confidence calibrator is
  carried across our per-generation Generators the way a long-lived server keeps it):
  `spec_e2e_tok_s[<ndt>]` = 12 x tokens / summed wall time incl. TTFT, median over `--reps` (min/max kept);
  from `record_draft_stats` (exact per verify round): **tau** = mean tokens per verify round (accepted + 1),
  **acceptance** = accepted / drafted, `p_accept_ge[k]`, mean window. Acceptance comes from rep 0 (greedy is
  reproducible across reps; `reproducible_across_reps` records it). Spread: per-prompt tau, its range and the standard
  error of the prompt mean (`tau_prompt_sem`); differences in tau below ~2 sem are noise.
- **VRAM accounting** (`vram` in the result, bytes): each `Model.load` is wrapped to record its allocation delta
  (draft is loaded first, as model_init does). `draft_weights` = draft load delta - draft KV tensors;
  `draft_cache_kv` (+ `draft_cache_bytes_per_token`); `target_weights`, `target_cache_kv`, `target_recurrent_states`;
  `recurrent_history_bytes[h]` = the target's GDN state slots for history depth h (speculative decoding on this
  recurrent target needs h >= draft length: ~145 MiB per step per slot); `mem_after_warmup` / `mem_after_sweep`
  (torch allocated / reserved, device used = total - free incl. CUDA context).
- **Context sweep** (`--contexts 0,8192,32768,131072`, draft length `--ctx-ndt`, `--no-e2e` to run only this):
  `--ctx-prompts N` generations (halved at >= 100k) of `--ctx-tokens` after a workload excerpt of that length + one of
  4 instructions (summarize / characters / quotes / continuation; decode tok/s and tau pooled); reports peak torch allocated / reserved over the job
  (prefill + decode; `reset_peak_memory_stats` before each), memory after, decode tok/s and tau at that depth.
- **Losslessness**: a `--draft none` run stores the plain greedy tokens + top-2 probabilities per position; later runs
  with `--ref` report per prompt whether the speculative output is identical, the first divergence and the plain
  top-2 gap there (a lossless decoder only diverges where the target's top-2 are near-tied and the verify-shape
  numerics flip the argmax; MTP is the control).
- The drafts live on the host in `/opt/models/exl3opt` (bf16 download + our EXL3 conversions), mounted at `/drafts`
  (`EXL3OPT_DRAFTS` in `compose.komodo.yml`). Until the bench stack is redeployed with that mount, run in a sibling
  container with the same image/volumes plus `/drafts` (label `exl3opt.role=drafts`, `EXL3OPT_ROLE=drafts scripts/dexec.sh`).

## MTP round profiler: `bench.mtp_profile` (13-mtp-profile)
`python -m bench.mtp_profile [--contexts 0,32768,131072] [--draft mtp|none] [--trace] [--tag T]` loads the production spec
config (`bench.spec.load_spec`: 153,600-token 8-bit cache, MTP draft 4, bs1) and, per context depth, runs one greedy
generation through the stock `Generator` (ctx 0: prompt `code`; else workload excerpt + "summarize", as `bench spec`).
Each `iterate()` (= one speculative round) is measured in three passes: `timer` (perf_counter around the generator phases,
unperturbed wall + tau), `prof` (torch.profiler; every GPU op attributed to the phase range enclosing its launch call, graph
kernels via the graph launch's correlation id; per round GPU busy, idle gaps charged to the phase that ends them, launches,
host syncs, kernel categories) and `attrib` (plus ranges around every module forward: kernel time per module type).
Phases: `d.fwd<i>` / `d.head<i>` (MTP step i / target LM head + argmax), `v.fwd` (verify forward), `v.sample`, `v.rewind`,
`d.fixup` (MTP draft-KV prefill of accepted tokens). Only instance / class attribute patches, exllamav3 untouched.
`--draft none` profiles plain M=1 decode rounds the same way. Output: `results/profiles/<ts>_<tag>.json`.

## Small-M verify GEMV tools (14-verify-smallm-gemv)
- `python -m bench.fwd_ab [--seqlens 1,5] [--depths 0,32768] [--ndt 4]`: forward-level decode (S=1) / verify (S>1, recurrent
  history + rewind) passes per second, one `FWD` JSON line; `bash bench/fwd_ab.sh OUT "ARGS" ROUNDS "envA" "envB"` alternates
  processes (env toggles are per process), `python -m bench.fwd_ab --summary OUT` prints medians + paired deltas (local).
  `--ndt` sets the loaded draft length, i.e. the recurrent history depth (S <= ndt + 1). Uses `measure.decode_pass`, i.e. the paged
  Generator-path parameters (model-level forward graph) since 2026-10-05; results before that are per-layer-graph only.
- `python -m bench.smallm_test [--m 3,...,8]`: small-M int8 GEMV on real layers: each row of an M-row call vs separate M=1
  calls (exact when both use the same k-slicing), relative RMS vs the dequantized fp32 product, and M=1 outputs before/after
  (the shared workspace's completion counters must stay clean). Set `EXL3_GEMV_SMALLM=8` to cover m = 7, 8.
- `bash bench/smallm_e2e.sh` (detached): the 14 validation batch (fwd A/B, MTP 4/5/6 spec on/off vs the plain reference,
  32k context sweep, mtp_profile, prefill spot check).
- Toggles: `EXL3_GEMV_SMALLM=0` (m >= 3 back to the fp16 GEMM), `=N` (cap m <= N, 2..8; default 6 on sm_12x);
  `EXL3_GEMM_PDL=0` (no PDL for the cooperative fp16 GEMM / MGEMM / QTIP GEMV kernels).

## Recurrent-state replay tools (15-recurrent-replay)
- `python -m bench.replay_test [--timing]`: model-free bit-exactness of the replay path for every `GDNLayerState` kernel
  family (GDN 128x128, KDA, generic GDN head dims, Mamba2), windows S = 1..8, bs 1 / 2 with slot remapping: recording vs
  history outputs, replayed state vs history state and an in-place pass, untouched slots. `--timing`: 48-layer verify
  kernel (history vs record) and commit (rewind copy vs replay) with CUDA events.
- `bash bench/replay_e2e.sh` (detached): fwd A/B, mtp_profile, MTP 4/5/6 spec, 32k context, VRAM per draft length, each
  with `EXL3_RECURRENT_REPLAY=1/0`.
- Bit-exact check against the legacy path: write a reference with `EXL3_RECURRENT_REPLAY=0 python -m bench correctness
  --ref-dir DIR --update-reference`, then `python -m bench correctness --ref-dir DIR --strict`.
- `bench spec` `vram.recurrent_history_bytes[h]` accounts replay mode (one state + h + 1 input rows) and records
  `vram.recurrent_replay`.


## MTP round-overhead tools (16-mtp-round-overhead)
- `bash bench/r16_e2e.sh` (detached; `NAME=…`, `OFF="ENV=0 …"`, optional `ON`, `STAGES` from `prof spec ctx fwd plainprof
  plain`): one build, a feature toggled per process — mtp_profile 0/32k, `bench spec` MTP4/5 (12 × 512, 3 reps), 32k
  context sweep MTP4/5, fwd A/B, `mtp_profile --draft none`, plain e2e.
- `python -m bench.spec_ident A.json B.json` (local): token identity per prompt and verify-round counts of two spec runs.
- Toggles: `EXL3_SPEC_DEVICE_DRAFT=0`, `EXL3_SPEC_BATCH_ACCEPT=0`, `EXL3_EMBED_DEVICE_IDS=0` (host round trips in the
  draft loop / acceptance), `EXL3_FWD_GRAPH=0` (model-level forward graph; `EXL3_FWD_GRAPH_DEBUG=1` reports refused captures).
- The forward graph only applies to paged calls (block table + cache lengths, as the Generator makes them). Since
  2026-10-05 `bench run` decode / S=5 and `fwd_ab` pass Generator-identical paged parameters and measure it
  (`EXL3OPT_DECODE_PATH=legacy`: the old `batch_shape` method, per-layer graphs only). Under CUPTI (`mtp_profile` prof
  pass) a graphed verify shows ~0.6 ms of tracing-induced gaps; use the timer pass (unprofiled wall) for it.
- Graph cache bound: at most 8 graphs (LRU; key = bsz, rows, block-table width in 16-page steps, cache, recurrent
  slots, history/replay mode, exports), <= 16 rows each. Device memory: CUDA's graph memory pool is shared by the
  graphs (32 MiB for 1-8 graphs here) plus static outputs (logits rows x vocab x 2 B: 0.5 / 2.4 MiB at S = 1 / 5).
  Captured tensors never outlive their capture, so evictions and exit print no cudaMallocAsync warnings.
- The table registration of the device-side embedding lookup (~0.09 s for a 2.5 GB bf16 table) happens when a Generator
  with an MTP draft is created; measure after that.

## Per-op prefill breakdown / energy tools (19-prefill-gap-ninfer)
- `nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -o R python -m bench.opbreak capture
  --past P --chunks N [--group G]`: prefills 0..P unprofiled, then captures N chunks with NVTX ranges per module forward
  (`blk:/attn:/gdn:/mlp:/lin:/norm:/gnorm:<key>`) and `grp:<i>` per layer-major group. Then
  `nsys export --type sqlite` and `python bench/nsys_ops.py R.sqlite --stack ours --nchunks N [--skip-groups 1]`
  (per layer type and op, µs per chunk; `--skip-groups 1` drops the clock-boosted first group after the profiler-start
  idle gap). ninfer: `ninfer_bench ... --profile-measured` under the same nsys flags, then `--stack ninfer --chunks i,j,..`
  (its own `prefill.*` NVTX ranges).
- `python -m bench.opbreak energy --lengths 2048,8192,32768,131072`: J/token from the NVML total-energy counter plus mean
  instant power / SM clock / reasons per length. `python -m bench.opbreak nvmllog --out F` logs NVML every 50 ms until
  killed (to measure another process, e.g. ninfer). The energy counter reads ~0.84x the instant power on this board.
- `EXP=fp4 python -m bench.int8_study`: 4-bit formats (`nvfp4`, `mxfp4`, `i4bNN` in `prefill_numerics.quant4`).
- `EXL3OPT_QSIM=i8g32|i8row|fp8g32|fp8row python -m bench.chunk_numerics --against base.pt`: prefill attention q
  fake-quantized before the qattn kernel (numerics screening only).
- `bench/mma_rate.cu [seconds]`: adds NVFP4 / FP4 MMA kinds and, with a duration, sustained NVML power and pJ/op
  (`-DRANDOM=1` = random operand bits).

## INT8 GEMM efficiency tools (20-int8-gemm-efficiency)
- `python -m bench.igemm_grp_test [--m 2048,1500,256] [--cfgs 0,...,5] [--sustain 2] [--no-time] [--no-check]`: grouped
  INT8 GEMM v2 (`igemm_grp`): exact equality vs the v1 kernel for every tile configuration / shape / epilogue, sibling
  groups as one launch vs separate v1 calls, single-A SwiGLU vs two GEMMs + `silu_mul`, `int8_quant_act_multi` vs
  separate quantizations; then sustained TOPS per configuration with nvidia-smi clock / power (`*_smi`).
- `python -m bench.shared_quant_test`: shared activation quantization on real sibling layers: relative RMS error of
  the shared path (one operand in the first sibling's basis + K-mixed weights) vs the per-projection path, both vs the
  FP16 product; fp32 check of the fold; rebuild time with / without the K-side mix.
- `bash bench/prefill_ab_sep.sh OUT LENGTHS REPS ROUNDS "envA" "envB" ...`: like `prefill_ab.sh` but each length is
  its own prefill (`--separate`), GPU temperature logged per process; `"-"` = no extra env.
- Toggles: `EXL3_IGEMM_GROUP=0` (no sibling grouping: per-projection quantization + v1 GEMMs, i.e. the pre-20 path,
  bit-identical to it), `EXL3_IGEMM_SHARED=0` (exact grouping only: bit-identical to `EXL3_IGEMM_GROUP=0`),
  `EXL3_IGEMM_GRP_CFG=N` (force a tile configuration of the grouped kernel), `EXL3_IGEMM_SHARED_REF=last`
  (experiment: shared basis of the last sibling instead of the first; numerics noise baseline).
- `nsys_ops.py` attributes the grouped attention kernels (launched by the module, outside any Linear range) to
  `qkv_proj:*`.

## Apples-to-apples vs ninfer (21-apples-to-apples-4bpw)
- `EXL3OPT_MODEL=... python -m bench.ninfer_corpus --out DIR [--ctx 32768] [--ctx-prompts 4]`: writes ninfer_bench
  `--corpus` id files from the bench model's tokenizer/template: `workload_ids.txt` (prefill), `spec_<name>.txt` (the 12
  `bench spec` prompts), `ctx<L>_<i>.txt` (context-sweep prompts) and `manifest.json` (token counts for `-pg P,G`).
- `bench/a2a_batch.sh` (runs on the server **host**, detached; `STAGES`, `ROUNDS`, `MODEL`): prefill rounds rotating
  ours / pristine upstream (`results/scratch/up154`) / ninfer (`prefill_ab --separate` vs `ninfer_bench -p`), full suites
  ours and upstream, ninfer decode (tg128, pp32k/128k+tg128) and spec blocks (12 prompts x `-pg P,511` = 512 outputs,
  plain / MTP4 / MTP3 / MTP3 + `--lm-head-draft`; 4 x 32k prompts x 384 outputs), `bench spec` MTP3 for ours and
  upstream, a second ninfer block as a drift check; nvidia-smi log at 1 Hz. Output: `results/a2a/`.
- `python bench/a2a_summary.py results/a2a --ours-full F --up-full F --ours-mtp3 F --up-mtp3 F [--json OUT]` (local):
  ninfer results mapped onto our metric names / definitions (see its docstring), prefill medians and paired ratios.

## Prefill attention v3 tools (22-prefill-attention-v3)
- `python -m bench.qattn_test --mode prefill --qlen 2048 --pf-variants --v3`: also the v3 kernel (ext mode 8, must equal
  v1 bitwise at splits 1-4) and its int8-q options (mode 9 = int8 per row, must equal v1's mode 1; mode 25 = int8 per
  (row, group)) with their error vs fp32 attention and per-layer time.
- `python -m bench.attn_numerics [--contexts 16384,32768,131072] [--tail 2048|256] [--windows 4] [--variants
  exact,row,g32,triton,split1]`: long-context tail logits of prefill attention variants vs the exact path (mean / p99 /
  max KL, top-1, PPL), switched in-process; `triton` and `split1` are the noise yardsticks (with a 2048-token tail even
  a merge-order change gives KL ~3e-3 through the tail's INT8 GEMMs; the 256-token tail has a ~3e-4 floor).
- Toggles: `EXL3_QATTN_PF_V3=0` (v2 everywhere), `EXL3_QATTN_PF_Q8=row|g32` (int8 q, v3 at every length; default
  exact), `EXL3_QATTN_PF3_CFG=2` (experiment: 2-stage exact layout with a separate fp16 V tile).
- `results/kernels/r22_sass_hist.sh OBJ FUNC`: instruction histogram of a kernel's main loop from `cuobjdump -sass`.
- `python -m bench.accept_study gen --set short|long|needle --out F.jsonl [--variants exact,row,triton,altsplit,exact2]`
  (22 §7): paired MTP4 acceptance of prefill attention variants. Production spec config (`bench.spec.load_spec`, stock
  Generator, greedy, no stop conditions); every prompt runs every variant in one process, switched in-process, order
  rotated per prompt; per prompt and variant: tokens, tau, wall / TTFT / decode tok/s, identity vs exact (needle set:
  answer text, pass / distractor). Prompt sets in `bench/data/accept_prompts.json`: `short` = the 12 spec prompts + 96
  (code, reasoning, chat, 2k-6k documents), `long` = 40 documents of 8k-32k (prose / code), `needle` = 16 at 32k + 12 at
  128k (needle + similar distractor). Variants: `exact`, `exact2` (determinism), `row`, `g32`, `triton` (Triton
  prefill), `altsplit` (exact kernel at a different key-split count: merge order only). Resumable (JSONL).
- `python -m bench.accept_study kl --gen F.jsonl --out F_kl.jsonl`: teacher-forced full-vocab KL(exact || variant),
  top-1 and NLL over the exact variant's generated continuation (prompt prefill with the variant, then MTP-verify-shaped
  5-row windows). `python -m bench.accept_study summary FILES` (local): paired tables (mean dtau ± sem, z, row minus
  each yardstick). `bash bench/accept_study.sh` (detached; `STAGES`, `TAG`) runs all six stages + an nvidia-smi log.

## INT8 prefill fusion tools (23-int8-prefill-fusions)
- `python -m bench.fusion_test [--m 2048,1500,256] [--tests swiglu_q8,norm_q8,gnorm_q8,resid_epi] [--no-time]`: exact
  equality of every fused producer vs the unfused ops (SwiGLU GEMM emitting down's INT8 operand, RMSNorm / residual-in
  norm emitting 1-3 bases, GDN gated norm emitting out_proj's operand, INT8 GEMM with the residual add in the epilogue)
  plus per-call times (norm / residual tests with a cold L2).
- In-model bit-exactness: `EXL3_PF_FUSE=0 python -m bench.chunk_numerics --chunks 2048 --context 16384 --tail 2048 --save
  F`, then the same with `--against F` (default, or `EXL3_FUSE_<NAME>=0`); `bench correctness` never reaches these paths.
- `opbreak capture` also wraps the fused entry points (`GatedMLP.forward_resid`, `RMSNorm.forward_q8`,
  `GatedRMSNorm.forward_q8`, `LinearEXL3.forward_int8_q`), so `nsys_ops.py` keeps attributing their kernels.
- Toggles: `EXL3_PF_FUSE=0` (all fusions off), `EXL3_FUSE_SWIGLU_Q8=0`, `EXL3_FUSE_NORM_Q8=0`, `EXL3_FUSE_GNORM_Q8=0`,
  `EXL3_FUSE_RESID_EPI=0`; `exl3_int8.set_fusion(name, on)` for in-process A/B. Every result's `env.prefill_int8.fusions`
  records the effective state.
