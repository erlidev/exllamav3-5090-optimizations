# Handoff — state at end of session 1 (2026-10-04)

Start here in a new session. Then read `AGENTS.md` (workflow and rules), `docs/BENCHMARK.md` (harness), and the research notes `docs/research/00`–`08` in order. `docs/LOG.md` holds every experiment.

## Infrastructure
- **Repo:** `erlidev/exllamav3-5090-optimizations` (private). exllamav3 v1.5.4 (`16a4979`) is vendored in `exllamav3/` (vendor commit `5682512`; rebased from v1.5.3, see `docs/research/09-rebase-1.5.4.md`), and all our changes are commits on top of it. Use `git diff 5682512 -- exllamav3/` to see the full delta against upstream.
- **Server:** `ubuntu-5090`. The Komodo stack `exllamav3-5090-optimizations` (compose file `compose.komodo.yml`) runs one idle bench container (label `exl3opt.role=bench`).
  - Code is synced with `scripts/sync.sh` into `/opt/stacks/exl3opt-dev`, which the container sees as `/workspace`.
  - Run commands inside the container with `scripts/dexec.sh`.
  - All SSH goes through one ControlMaster socket: `~/.ssh/cm/ubuntu-5090.sock`.
  - Leave Komodo "Poll for updates / Auto update" **off**: a redeploy restarts the container and kills running benchmarks.
- **ninfer reference:** source and build are in `/opt/models/ninfer/src` (image `ninfer-ref:local`); the Qwen3.8-27B NVFP4 artifact is in `/opt/models/ninfer/Qwen3.8-27B-nvfp4-NInfer`. Groupwise-int is out of scope (user decision).
- **TabbyAPI production** (`/opt/stacks/tabbyapi`, currently stopped) still uses stock exllamav3 1.5.2. **Nothing from this fork is deployed yet.**
- **Lessons:**
  - Never `git commit -a` while a subagent has uncommitted edits.
  - Prefill drifts about ±2% with GPU temperature (475 W cap). Trust paired alternating A/B runs (`bench/prefill_ab.py`) over single full-suite runs.

## Results so far
Median tok/s on the RTX 5090 at its 475 W power limit. The test model is Swift-1.5 Qwen3.8-27B EXL3 4.50 bpw with an 8-bit KV cache.

| Metric | Upstream v1.5.3 baseline | Now | ninfer NVFP4 |
|---|---|---|---|
| Prefill 2k | 3,854 | ~7,200 † | 12,524 |
| Prefill 8k | 3,707 | ~6,450 † | 11,599 |
| Prefill 32k | 3,313 | ~5,380 | 9,713 |
| Prefill 128k | 2,331 | ~3,280 | 5,865 |
| Decode bs1, ctx 0 | 73.3 | 76.4 | 79.3 (short) |
| Decode bs1, 32k | 66.6 | 72.4 | 75.2 |
| Decode bs1, 128k | 53.8 | 63.4 | — |
| MTP4 e2e | 151.8 | 155.2 | 178 (MTP4) |

† From paired A/B runs. The single full run `results/20261004T020118Z_qattn_full.json` measured prefill 6,665 at 2k and 6,335 at 8k; its other numbers match. The latest quick baseline is `results/baseline_int8.json`, recorded before the attention work in 08.

**Changes kept** (each is gated to sm_12x and has a disable switch):
- **Decode GEMV, 02:** faster split-K reduction plus programmatic dependent launch with L2 weight prefetch. Disable: `EXL3_GEMV_PDL=0`.
- **Prefill FP16 GEMM, 04:** TMA warp-specialized kernel, bit-identical output. Disable: `EXL3_HGEMM_TMA=0`.
- **Prefill fusions, 05:** SwiGLU in the GEMM epilogue, faster gated RMSNorm. Bit-identical.
- **INT8 prefill, 06/07:** INT8 activations in EXL3's Hadamard-rotated basis with per-128-block scales and INT8 IMMA GEMMs at about 477 TOPS. **Default on, all layers.** KL 3.0e-3 against FP16 prefill; the user accepted that. Disable: `EXL3_PREFILL_INT8=0`. An optional per-model policy exists (`EXL3_PREFILL_INT8_POLICY`, example `policies/*_int8_l9.json`) but is unused by decision, since per-model calibration is unwanted.
- **Attention on the 8-bit KV cache, 08:** direct-read decode/verify kernels and a prefill kernel. Disable: `EXL3_QATTN_DECODE=0` and `EXL3_QATTN_PREFILL=0`. The correctness reference was regenerated for this; the old one is in `results/reference/pre08/`.

**Rejected:**
- FP8 activations: KL ≈ 0.05.
- Chunk 4096: user prefers 2048.
- The l9 partial-INT8 policy: model-specific.
- Weight caching: a bad VRAM tradeoff.
- The `sm_120a` build target: nothing needs it.

## Next-session queue, in order
1. ~~**Update to upstream v1.5.4.**~~ **Done 2026-10-04** (vendor commit `5682512`, see `docs/research/09-rebase-1.5.4.md`). Bit-exact logits, no regressions. The correctness reference was regenerated because of upstream's new short-prompt GEMM tiles; the old one is in `results/reference/pre154/`.
2. **DFlash2 instead of MTP.** The user is switching speculative decoding to DFlash2, which recently landed in exllamav3. Steps:
   - Research is done (`docs/research/10-dflash2.md`): DFlash2 is already in v1.5.4, so no merge is needed. The draft is `z-lab/Qwen3.8-27B-DFlash2` (1.9B params).
   - Phase A: quantize the draft at 4, 5, 6 and 8 bpw, then measure acceptance, e2e tok/s and VRAM against bf16 and MTP4.
   - **Phase A done** (`docs/research/11-dflash2-phaseA.md`): 5.0 bpw draft, fixed draft length 7.
     - Speed: 184 tok/s against MTP4's 163, +13% on short prompts. Level with MTP4 or slightly behind at 8k–128k.
     - VRAM beyond the plain model: 3.89 GiB against MTP4's 1.09. That is draft weights 1.35 + draft KV 1.56 + target recurrent-state history 0.99 (one ~145 MiB state per draft token).
   - Phase C (after B): stop keeping one full target recurrent state per draft position. Instead, roll back by replaying the accepted tokens' small per-token inputs through the recurrence. Saves ~0.85 GiB for DFlash2 and ~0.45 for MTP, and applies to any hybrid-recurrent model.
   - Phase D: find out why DFlash2 gives no speedup at 8k+ context. Profile the draft, verify and accept steps per round at 32k against short context.
   - Phase B: a windowed ring for the draft KV cache. The draft only attends over a 2048-token window, but stock exllamav3 allocates its KV at full context size.
     - **User decision (2026-10-04): cache draft windows like prefix caching.**
       - Keep draft KV pages keyed by the target's page hashes in a bounded LRU pool, retaining only the last window (about 8–9 pages of 256 tokens) of each finished sequence.
       - The user sets the number of cached windows. Each one is about 20 MiB in 8-bit; look at upstream's host-memory pool for recurrent-state checkpoints, added in v1.5.4, as a model or for host offload.
       - On a prefix hit, restore whatever window pages are cached. For pages that aren't cached, fall back to option (a): accept lower acceptance until the window refills. Never recompute.
       - The cost must stay fixed (number of windows × window size) and must not depend on context length.
   - Add DFlash2 end-to-end metrics to the bench, and re-baseline.
   - MTP-specific optimization is **cancelled**.
   - **Critical user requirement: DFlash2 must be lean on VRAM.**
     - Its VRAM use should match MTP, or come as close as possible.
     - Its VRAM must not grow with context length. Avoid any draft-side KV or cache that scales with context.
     - Don't quantize the draft so hard that acceptance drops. DFlash2 is only worth it if its acceptance rate keeps it faster end to end than MTP.
     - Report the draft's VRAM, both at rest and across context lengths, next to its acceptance rate and e2e tok/s, all compared with MTP.
3. **Layer-major multi-chunk prefill (approved).** Run each layer over G chunks of 2048, so the INT8 weight rebuild happens once per G chunks. The output stays bit-identical to chunk 2048. Estimated +5% at G=2 and +7–8% at G=4 (07 §next). Needs a model prefill path plus generator support. Tradeoff: one generator step is longer while prefill runs.
4. **Remove the weight-cache code** (`EXL3_PREFILL_INT8_WCACHE_GB`, commit affc9d9). The user doesn't want it; removing it keeps the upstream delta small.
5. **Faster prefill attention kernel:** dequantize V once per block into shared memory, 128-row blocks. Estimated +4–8% at 128k (08). Also investigate why the GEMMs after the attention kernel slow down under the power cap, using clock telemetry.
6. **Decode graph-boundary idle,** about 0.7 ms per token (~5%). Norms and residual adds run outside the per-layer CUDA graphs (02).
7. **Open user decision:** keep the qattn prefill kernel on at short context? It is −0.9% at 2k and +4.3% at 128k. Gating it by context length needs plumbing.
8. **Deploy to TabbyAPI** when the user asks: a build of this fork in the TabbyAPI image, with the default env (INT8 prefill on, chunk 2048).
9. **Non-code levers, user's call:**
   - Raise the power limit from 475 W toward 575 W; prefill is power-bound.
   - Allow Nsight Compute counters with the host option `NVreg_RestrictProfilingOnRootUsers=0`.
