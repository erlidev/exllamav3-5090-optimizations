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
scripts/dexec.sh python -m bench run --suite quick --tag baseline
```
See `AGENTS.md` for the full workflow and rules.
