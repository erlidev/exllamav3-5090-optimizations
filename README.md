# exllamav3-5090-optimizations

Performance work on [exllamav3](https://github.com/turboderp-org/exllamav3) targeting the
**NVIDIA RTX 5090 (Blackwell consumer, sm_120)**, with a quick benchmark/correctness harness.

- `exllamav3/` — vendored upstream v1.5.3 + our optimization commits
- `bench/` — benchmark harness (`docs/BENCHMARK.md`)
- `docs/research/` — research notes; `docs/LOG.md` — experiment log
- Runs on the `ubuntu-5090` server in a Komodo-managed container (`compose.komodo.yml`)

Quick start (from a workstation with the `ubuntu-5090` SSH alias):
```
scripts/sync.sh
scripts/dexec.sh python -m bench run --suite quick --tag my-change --compare results/baseline.json   # ~70 s
scripts/dexec.sh python -m bench correctness            # logits + greedy-generation check vs results/reference/
scripts/dexec.sh python -m bench profile --mode decode  # top kernels, launches/token, GPU idle
scripts/dexec.sh python -m bench kernels                # EXL3 linear microbench at the model's layer shapes
```
Pull results back: `rsync -a --exclude scratch -e "ssh -o ControlPath=$HOME/.ssh/cm/ubuntu-5090.sock" ubuntu-5090:/opt/stacks/exl3opt-dev/results/ results/`.
See `AGENTS.md` for the full workflow and rules, and `docs/HANDOFF.md` for current state and the next-session queue. `docs/BENCHMARK.md` for the harness.
