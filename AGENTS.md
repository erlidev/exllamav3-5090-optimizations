# AGENTS.md — exllamav3-5090-optimizations

Goal: make exllamav3 faster on the **RTX 5090 (sm_120)**, preferring **model-agnostic** changes
(kernels, launch/graph overhead, build flags, heuristics keyed on device properties). The test
model is the production TabbyAPI model (Qwen3.8-27B Swift 1.5, EXL3 4.50 bpw, 8-bit KV cache, MTP
draft 4) — but optimizations must not be special-cased to it.

## Layout
- `exllamav3/` — vendored upstream exllamav3 **v1.5.4** (`16a4979`, vendor commit `5682512`; was v1.5.3 / `4bb8403`, see
  `docs/research/09-rebase-1.5.4.md`). Our changes are commits on top;
  `git diff <vendor-commit> -- exllamav3/` shows the full delta vs upstream.
- `bench/` — benchmark + correctness harness (see `docs/BENCHMARK.md`).
- `docker/Dockerfile`, `compose.komodo.yml` — the bench container (Komodo stack on the server).
- `scripts/` — `remote.sh` (ssh), `sync.sh` (push working tree to server), `dexec.sh` (run in container).
- `docs/research/` — research notes, one file per investigation (`NN-topic.md`).
- `docs/LOG.md` — append-only experiment log (every experiment, including failed/neutral ones).
- `results/` — benchmark JSON (committed). Current baseline: `results/baseline_v154.json` (full suite on main after 16 +
  consolidation; `results/upstream_v154_full.json` = the same suite on pristine upstream v1.5.4; see `docs/HANDOFF.md`).

## Server / workflow
- Server: `ubuntu-5090` (Ubuntu, RTX 5090, power limit 475 W, 60 GB RAM, 16 cores). Docker is
  **rootless** (`dockersvc`); `eric` can use it. Do NOT touch other stacks/containers (TabbyAPI,
  gitea, caddy, komodo, ...). Do not start TabbyAPI. No sudo changes.
- **SSH only through `scripts/remote.sh` / `scripts/sync.sh` / `scripts/dexec.sh`** — they share ONE
  persistent multiplexed session (ControlMaster socket `~/.ssh/cm/ubuntu-5090.sock`). Never open
  ad-hoc ssh connections without that ControlPath.
- Edit code **locally**, then:
  ```
  scripts/sync.sh                                  # rsync working tree -> /opt/stacks/exl3opt-dev
  scripts/dexec.sh python -m bench run --suite quick --tag my-change --compare results/baseline_v154.json
  ```
- In the container: `/workspace` = synced tree, `/models` = model dir (ro), `/cache` = JIT build +
  triton cache (persistent volume). exllamav3 is imported from `/workspace/exllamav3` and its
  CUDA extension JIT-compiles (ninja, incremental) on first import after a change —
  first full build takes several minutes; later edits only rebuild touched `.cu` files.
- Long jobs: run them detached in the container and poll, e.g.
  `scripts/dexec.sh 'nohup python -m bench run ... > results/scratch/run.log 2>&1 &'`.
- Before benchmarking check the GPU is idle (`scripts/remote.sh nvidia-smi`). If another process
  is using the GPU, note it in the result; don't kill it.
- Pull results back with `rsync` over the same socket (see `scripts/sync.sh` for the ssh command),
  e.g. `rsync -a -e "ssh -o ControlPath=$HOME/.ssh/cm/ubuntu-5090.sock" ubuntu-5090:/opt/stacks/exl3opt-dev/results/ results/`.

## Rules for optimization work
1. **Measure first.** Profile (torch.profiler / nsys / CUDA events) before changing code; state the
   hypothesis and expected gain in `docs/LOG.md`.
2. **Correctness gate.** Every change must pass `python -m bench correctness` against the stored
   reference (bit-exact where the change is meant to be numerically neutral; otherwise report
   KL / top-1 agreement / PPL deltas and justify).
3. **Noise-aware.** Report median + spread over repeats; a gain smaller than the measured
   run-to-run noise is "neutral". Record GPU clocks/power/temperature (the harness does this).
4. **5090 gating.** Device-specific paths are selected at runtime from device properties
   (`major == 12`, SM count, smem limits), never by model name; other GPUs keep upstream behavior.
5. **Small commits.** One optimization per commit, message `opt(<area>): <what> (+X% <metric>)`.
   Commit locally; don't push (the coordinator pushes). Never commit model weights or large
   binaries (`*.nsys-rep` etc. are git-ignored).
6. Keep diffs to `exllamav3/` minimal and upstream-friendly (they may be upstreamed later).
