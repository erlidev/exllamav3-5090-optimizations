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
