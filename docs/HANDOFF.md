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
| MTP4 e2e (`bench spec`, 12 prompts) | 161.2 (pre-14) | **184.3** (MTP5: 184.6) | 178 (MTP4) |
| MTP4 decode @32k (`bench spec --contexts 32768`) | 132.4 (pre-14) | **148.5** (MTP5: 142.4) | — |
| Plain decode e2e via Generator (`bench spec --draft none`) | — | **77.2** (74.4 before 16) | — |

† From paired A/B runs. The single full run `results/20261004T020118Z_qattn_full.json` measured prefill 6,665 at 2k and 6,335 at 8k; its other numbers match. The latest quick baseline is `results/baseline_int8.json`, recorded before the attention work in 08.

**Changes kept** (each is gated to sm_12x and has a disable switch):
- **Decode GEMV, 02:** faster split-K reduction plus programmatic dependent launch with L2 weight prefetch. Disable: `EXL3_GEMV_PDL=0`.
- **Prefill FP16 GEMM, 04:** TMA warp-specialized kernel, bit-identical output. Disable: `EXL3_HGEMM_TMA=0`.
- **Prefill fusions, 05:** SwiGLU in the GEMM epilogue, faster gated RMSNorm. Bit-identical.
- **INT8 prefill, 06/07:** INT8 activations in EXL3's Hadamard-rotated basis with per-128-block scales and INT8 IMMA GEMMs at about 477 TOPS. **Default on, all layers.** KL 3.0e-3 against FP16 prefill; the user accepted that. Disable: `EXL3_PREFILL_INT8=0`. An optional per-model policy exists (`EXL3_PREFILL_INT8_POLICY`, example `policies/*_int8_l9.json`) but is unused by decision, since per-model calibration is unwanted.
- **Speculative-verify small-M GEMV, 14:** m = 3..6 rows run the int8 sq GEMV with the row products on the tensor cores (sm_12x); MTP4 e2e +5.9% (161.2 → 170.7 on `bench spec`), +4.4% at 32k; verify numerics now int8 like decode (lossless apart from near-ties). Disable: `EXL3_GEMV_SMALLM=0`. Also PDL for the cooperative fp16 GEMM/MGEMM/QTIP kernels (+0.2% S=5, bit-exact; `EXL3_GEMM_PDL=0`).
- **Recurrent-state replay, 15:** the speculative verify keeps the GDN/KDA/Mamba2 state read-only and records the
  per-token update inputs; the commit after acceptance replays the accepted tokens (bit-exact, generic plain CUDA, all
  `GDNLayerState` models). MTP4 e2e +3.5% (170.7 → 176.7), MTP5 +4.4% (→ 177.6, now the fastest draft length), MTP6
  +4.9%, 32k +3.7%; draft-side VRAM −0.56 / −0.70 / −0.84 GiB at MTP4/5/6. Disable: `EXL3_RECURRENT_REPLAY=0`.
- **MTP round overhead, 16:** (a) device-resident MTP draft loop (drafted ids looked up through a zero-copy mapped
  alias of the host embedding table) + batched greedy acceptance: 18.7 → 2 host syncs per round, +1.5% MTP4/5. Disable:
  `EXL3_SPEC_DEVICE_DRAFT=0`, `EXL3_SPEC_BATCH_ACCEPT=0`, `EXL3_EMBED_DEVICE_IDS=0`. (b) Model-level CUDA graph for small
  paged forwards (verify and bs1 decode; module-type allowlist, BC blocks launch inline into the capture): +2.7% MTP4,
  +2.4% MTP5, +2.6% @32k, plain decode +3.8% (this also covers queue item 6). Disable: `EXL3_FWD_GRAPH=0`. Bit-exact,
  round-identical. Round 17.93 → 17.19 ms. Dropped: draft-loop graph (#4, ≤ 0.1 ms left) and fixup folding (#7, neutral,
  changes draft numerics). Correctness reference regenerated after 14/15 (old: `results/reference/pre14/`).
- **Attention on the 8-bit KV cache, 08:** direct-read decode/verify kernels and a prefill kernel. Disable: `EXL3_QATTN_DECODE=0` and `EXL3_QATTN_PREFILL=0`. The correctness reference was regenerated for this; the old one is in `results/reference/pre08/`.

**Rejected:**
- FP8 activations: KL ≈ 0.05.
- Chunk 4096: user prefers 2048.
- The l9 partial-INT8 policy: model-specific.
- Weight caching: a bad VRAM tradeoff.
- The `sm_120a` build target: nothing needs it.

## Next-session queue, in order
1. ~~**Update to upstream v1.5.4.**~~ **Done 2026-10-04** (vendor commit `5682512`, see `docs/research/09-rebase-1.5.4.md`). Bit-exact logits, no regressions. The correctness reference was regenerated because of upstream's new short-prompt GEMM tiles; the old one is in `results/reference/pre154/`.
2. ~~**DFlash2 instead of MTP.**~~ **Closed 2026-10-04 by user decision.** The focus is back on optimizing MTP. On Swift-1.5 DFlash2 is only +13% on short prompts and gives no gain at 8k+. Its ceiling is about 1.14× because of acceptance, and it uses much more VRAM. See `docs/research/12-dflash2-conclusion.md`.
2a. **MTP optimization (reinstated, top priority).** Measure first: break down an MTP4 round (draft passes, verify, accept/rollback, graph-boundary idle) at short context and at 32k/128k.
   - Candidates:
     - recurrent-state replay instead of keeping one state per draft position (~0.45 GiB VRAM; generic to hybrid-recurrent models);
     - the drop in spec-decode throughput at long context (163 → 119 tok/s at 128k);
     - per-round overhead in the draft passes;
     - item 6 (graph-boundary idle).
   - Production config is MTP draft length 4. The bench has a spec mode in `bench/spec.py`.
   - **Profile done 2026-10-04** (`docs/research/13-mtp-profile.md`, tool `bench/mtp_profile.py`): round 19.4 ms at ctx 0 → 23.2 ms at 128k; verify 80% (M=5 linears run the fp16 GEMM path, +2.8 ms over M=1), draft LM head 2.0 ms, GPU idle 1.8 ms. Ranked list in 13 §5; start with #1b/#1 (multi-row int8 GEMV + PDL for the verify).
   - **#3 done 2026-10-05** (`docs/research/15-recurrent-replay.md`): replay instead of per-position states, +3.5% MTP4,
     −0.56 GiB; MTP5 now beats MTP4 by 0.5% (consider for production). Remaining replay gain: R2 (fold into next verify).
   - **#1b/#1 done 2026-10-04** (`docs/research/14-verify-smallm-gemv.md`): MTP4 e2e +5.9%, round 19.70 → 18.56 ms. MTP5 no longer beats MTP4 (170.0 vs 170.7) until the per-draft-position cost drops (#2/#4). Next: #4/#6/#7 (host-side, lossless), #3, then the fused MGEMM bundles at M=5 (1.39 ms of the verify).
   - **#4–#7 done 2026-10-05** (`docs/research/16-mtp-round-overhead.md`): #6 + #5 kept (+4.2% MTP4, +4.0% MTP5, +3.5%
     @32k, plain +3.8%), #4/#7 dropped. The round is now ~98% GPU busy; the draft LM head (2.0 ms, 12%) and verify GEMMs
     are what is left.
   - **Deferred by user (2026-10-04): truncated-vocab draft head (13 #2).** It needs a per-model token-frequency list, which users would have to generate for each new model. Revisit later.
3. **Layer-major multi-chunk prefill (approved).** Run each layer over G chunks of 2048, so the INT8 weight rebuild happens once per G chunks. The output stays bit-identical to chunk 2048. Estimated +5% at G=2 and +7–8% at G=4 (07 §next). Needs a model prefill path plus generator support. Tradeoff: one generator step is longer while prefill runs.
4. **Remove the weight-cache code** (`EXL3_PREFILL_INT8_WCACHE_GB`, commit affc9d9). The user doesn't want it; removing it keeps the upstream delta small.
5. **Faster prefill attention kernel:** dequantize V once per block into shared memory, 128-row blocks. Estimated +4–8% at 128k (08). Also investigate why the GEMMs after the attention kernel slow down under the power cap, using clock telemetry.
6. ~~**Decode graph-boundary idle.**~~ **Done 2026-10-05** with the model-level forward graph (16 §4): plain decode step
   13.20 → 12.79 ms. Note: `bench run` / `fwd_ab` forward-level decode passes `batch_shape`, so they still measure the
   per-layer-graph path; Generator-based benches (`bench spec`, `mtp_profile`) see the graph.
7. **Open user decision:** keep the qattn prefill kernel on at short context? It is −0.9% at 2k and +4.3% at 128k. Gating it by context length needs plumbing.
8. **Deploy to TabbyAPI** when the user asks: a build of this fork in the TabbyAPI image, with the default env (INT8 prefill on, chunk 2048).
9. **Non-code levers, user's call:**
   - Raise the power limit from 475 W toward 575 W; prefill is power-bound.
   - Allow Nsight Compute counters with the host option `NVreg_RestrictProfilingOnRootUsers=0`.
