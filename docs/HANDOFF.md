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
Median tok/s on the RTX 5090 at its 475 W power limit. The test model is Swift-1.5 Qwen3.8-27B EXL3 4.50 bpw with an 8-bit
KV cache. Re-baselined 2026-10-05: `results/baseline_v154.json` (full suite on main, all defaults) and
`results/upstream_v154_full.json` (the same suite on pristine upstream v1.5.4, scratch tree `results/scratch/up154` on the
server with its own extension build). Both use the same harness, whose forward-level decode now takes the Generator's
paged path (model-level graph where present, see `docs/BENCHMARK.md`). Prefill comes from alternating A/B runs
(`results/prefill_ab/v154_ours_vs_upstream_ab.jsonl`, 2 rounds, paired deltas within ±0.1%); the single full runs agree
within 0.5%.

| Metric | Upstream v1.5.4 | Now | ninfer NVFP4 |
|---|---|---|---|
| Prefill 2k | 3,817 | **6,661** (+75%) ¶ | 12,524 |
| Prefill 8k | 3,664 | **6,997** (+91%) ¶ | 11,599 |
| Prefill 32k | 3,277 | **6,047** (+85%) ∆ | 9,713 |
| Prefill 128k | 2,311 | **3,810** (+65%) ∆ | 5,865 |
| Decode bs1, ctx 0 | 71.7 | **78.6** (+9.5%) | 79.3 (short) |
| Decode bs1, 32k | 67.2 | **74.3** (+10.6%) | 75.2 |
| Decode bs1, 128k | 57.2 | **64.9** (+13.5%) | — |
| Verify forward S=5 @32k (fwd/s) | 52.8 | **67.3** (+27%) | — |
| MTP4 e2e (`bench spec`, 12 prompts × 512) | 159.7 | **184.1** (+15.3%) | 178 (MTP4) |
| MTP5 e2e | 161.2 | **184.8** (+14.6%) | — |
| MTP4 decode @32k | 122.1 | **148.8** (+21.9%) | — |
| MTP5 decode @32k | 121.0 | **142.8** (+18.0%) | — |
| Plain decode e2e via Generator (12 × 512) | 70.6 | **77.2** (+9.2%) | — |
| Draft-side VRAM MTP4 / MTP5 (GiB) | 1.19 / 1.33 | **0.632 / 0.634** | — |

‡ After 17 (layer-major prefill, G = 4; 2026-10-05): `results/prefill_ab/r17_group_ab.jsonl`, each length a separate
prefill (`prefill_ab --separate`), +8.1% / +6.9% / +4.3% paired vs G = 1 (whose medians there, 6,341 / 5,341 / 3,267,
match the baseline row within 0.3%). Generator TTFT at 16.5k / 40k prompts: 2.87 → 2.72 s / 8.02 → 7.64 s.

§ After 18 (prefill attention v2, 2026-10-05): `results/prefill_ab/r18_pfv2_ab.jsonl`, ABAB v1 / v2 / Triton, each length
separate, 3 rounds: v2 vs v1 −0.1 / +0.5 / +1.4 / +3.4% at 2k / 8k / 32k / 128k (v1 medians 6,628 / 6,849 / 5,708 / 3,404
reproduce the ‡ row within 0.5%). Bit-identical outputs.

¶ After 20 (grouped INT8 GEMMs + shared activation quantization, 2026-10-06): `results/prefill_ab/r20_grp_ab*.jsonl`,
each length separate, 3 + 3 rounds in both orders, vs `EXL3_IGEMM_GROUP=0` (= before, whose medians 6,616 / 6,882 /
5,786 / 3,520 reproduce the § row within 0.7%): +0.5…0.6 / +1.7…1.9 / +1.5…1.6 / +0.9…1.0%. Not bit-identical (KL vs
FP16 3.05e-3 vs 3.01e-3, within the realization spread, see 20 §3).

∆ After 22 (prefill attention v3, 2026-10-06): `results/prefill_ab/r22_final_ab.jsonl`, same-session paired vs v2
(`EXL3_QATTN_PF_V3=0`, medians 6,708 / 7,043 / 5,910 / 3,567): −0.2 / +0.3 / +2.3 / +6.8% (first session, 3 rounds:
+0.0 / +0.5 / +2.3 / +6.7%). Bit-identical. 2k / 8k rows unchanged (neutral). With the opt-in int8 q
(`EXL3_QATTN_PF_Q8=row`): +5.7% at 32k / +15.9% at 128k vs v2, i.e. ≈ 6,230 / 4,128; pending a user decision (see 7a.2).

◊ After 23 (INT8 prefill elementwise fusions, 2026-10-07, on top of the int8-row q default of b674104):
`results/prefill_ab/r23_final_ab{,2}.jsonl`, paired vs `EXL3_PF_FUSE=0` (medians 6,745 / 7,161 / 6,261 / 4,137), 2 × 3
rounds in both orders: +2.1 / +2.1 / +1.9 / +1.3% → 6,870 / 7,310 / 6,374 / 4,189 tok/s at 2k / 8k / 32k / 128k.
Bit-identical. The correctness reference was regenerated for b674104's default (old one: `results/reference/pre22q8/`).

**Apples to apples on the same base model (21, 2026-10-06).** turboderp's official Qwen3.8-27B EXL3 `SC_4.00bpw_H5_V6`
(has an MTP head) vs ninfer NVFP4, one session, alternating; upstream = pristine v1.5.4 on the same 4.00 bpw model
(`docs/research/21-apples-to-apples-4bpw.md`, `results/a2a/`, `results/*_a2a4_*.json`):

| Metric (4.00 bpw unless noted) | Upstream v1.5.4 | Ours | Ours, Swift 4.50 | ninfer NVFP4 |
|---|---|---|---|---|
| Prefill 2k / 8k / 32k / 128k | 3,777 / 3,680 / 3,301 / 2,321 | **6,709 / 7,039 / 5,906 / 3,568** | 6,661 / 6,997 / 5,877 / 3,553 | 12,529 / 11,379 / 9,528 / 5,805 |
| Decode bs1 ctx 0 / 32k / 128k | 76.5 / 71.4 / 60.0 | **85.0 / 80.1 / 69.3** | 78.6 / 74.3 / 64.9 | 79.3 / 75.1 / 65.8 |
| MTP4 e2e 12 × 512 (τ) | 166.1 (3.25) | **191.5** (3.27) | 184.1 (3.29) | 180.5 (3.27); MTP3 + lm-head-draft 183.7 |
| MTP3 e2e (τ) | 161.5 (2.96) | **185.7** (2.97) | — | 173.0 (3.02) |
| MTP4 @32k (τ) | 125.8 (2.76) | **159.0** (2.78) | 148.8 (2.72) | 152.5 (2.87) |
| Plain e2e | 75.3 | **83.5** | 77.2 | 78.9 |
| Device peak, 153,600-token cache + MTP (GiB) | 20.6 | **20.3** | — | 25.6 |

ninfer prefill is 1.61–1.63× ours at 8k–128k (1.87× at 2k), the same as on Swift. Every decode-side metric is 4–7%
faster on ours at equal acceptance (11% for MTP3 at 32k); ninfer reads 19.4 GiB of weights per token against our
12.4 GiB. KV formats differ (ours int8 per-32 vs ninfer FP8 per-row-256, both ~35 KB per token). Quality (turboderp's card, vs bf16): SC 4.00 bpw KL 0.0062 / PPL 1.3424 vs
NVFP4 (unsloth) 0.0092 / 1.3458; ninfer additionally quantizes activations (W4A4 MLPs).

Acceptance is unchanged (tau 3.29 vs 3.29 at MTP4); MTP5 is still marginally the fastest draft length at short context
(+0.4%), MTP4 wins at 32k. The old table's "upstream" column was v1.5.3 measured with the legacy `batch_shape` decode
(e.g. decode 73.3 / 66.6 / 53.8); `EXL3OPT_DECODE_PATH=legacy` reproduces that method.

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
  The graph's outputs are allocated outside the capture, so it prints no cudaMallocAsync "uncaptured free" warnings
  (fixed 2026-10-05). Its cache holds at most 8 graphs (LRU), using a 32 MiB shared CUDA graph pool plus ≤ 7.6 MiB of
  outputs per graph.
- **Layer-major multi-chunk prefill, 17:** each module runs over G = 4 consecutive 2048-token chunks (attention and
  GDN per chunk in order, so the cache/state sequence is unchanged) and every INT8 linear rebuilds its weights once per
  group instead of per chunk. Bit-exact (logits and generator outputs), +8.1% 8k / +6.9% 32k / +4.3% 128k prefill,
  +0.45 GiB peak. Module-type allowlist (attention, GDN, dense MLP), else G = 1. The generator groups a job's prefill
  only while no other job is decoding (`EXL3_PREFILL_GROUP_BUSY`, default 1). Disable: `EXL3_PREFILL_GROUP=1`.
- **Attention on the 8-bit KV cache, 08:** direct-read decode/verify kernels and a prefill kernel. Disable: `EXL3_QATTN_DECODE=0` and `EXL3_QATTN_PREFILL=0`. The correctness reference was regenerated for this; the old one is in `results/reference/pre08/`.
- **Prefill attention v2, 18:** `qattn_prefill_v2.cu` (head_dim 256): 8 warps per 64 rows (warp pairs split QK keys /
  PV output groups), V dequantized once per tile into fp16 smem (`ldmatrix.trans`), q fragments in registers, exact
  cross-warp softmax. **Bit-identical** to the v1 kernel at every split count; kernel −4…−7%; prefill +3.4% at 128k,
  +1.4% at 32k. Disable: `EXL3_QATTN_PF_V2=0` (v1; `EXL3_QATTN_PREFILL=0` = Triton as before).
- **Prefill attention v3, 22:** `qattn_prefill_v3.cu` (head_dim 256): 128 query rows per CTA (8 warps × 16 rows over
  the whole head dim, no cross-warp softmax exchange), V dequantized in place in its ring stage, 3-stage ring; each
  64-row half streams v1's split range → **bit-identical** to v1/v2 at every split count. Runs where the key range is
  split (≥ 8k), v2 below. Kernel −12% at 32k/128k, attention time −10/−12% at an unchanged SM clock (no power-cap
  payback); prefill +2.3% 32k / +6.8% 128k. Disable: `EXL3_QATTN_PF_V3=0` (v2). Option, off: `EXL3_QATTN_PF_Q8=row`
  (int8 q per row, one IMMA instead of hi/lo; see 7a.2).

- **INT8 prefill elementwise fusions, 23:** the gate/up SwiGLU epilogue quantizes down_proj's input in registers /
  smem, the pre-sublayer RMSNorm (also with the residual-in add) and the GDN gated norm emit their consumers' INT8
  operands, and the MLP residual add runs in down's GEMM epilogue. A shared quantizer (`int8_act_quant.cuh`) makes
  them bit-identical. The bases a norm emits are learned per sublayer through `exl3_int8.PreQuant`; a miss falls back
  to quantizing. Prefill +2.1% 2k / +2.1% 8k / +1.9% 32k / +1.3% 128k, kernels per chunk 1,949 → 1,600. Disable:
  `EXL3_PF_FUSE=0` (all) or `EXL3_FUSE_{SWIGLU_Q8,NORM_Q8,GNORM_Q8,RESID_EPI}=0`.
- **Grouped INT8 GEMMs + shared activation quantization, 20:** `igemm_grp` runs sibling projections as one launch
  (bit-identical per segment to the v1 kernel); MLP gate/up share one activation quantization (gate's basis, up's
  weights premultiplied along K at rebuild: `reconstruct_int8h` kmix) and run as one GEMM with SwiGLU in the epilogue
  (no `act_mul`); attention q/k/v share one operand and one launch; GDN qkv/z stay separate (grouping saves no tile
  waves there; rule keyed on SM count). Prefill +1.8% 8k / +1.6% 32k / +1.0% 128k / +0.6% 2k; KL vs FP16 3.05e-3 vs
  3.01e-3 (top-1 0.9851 vs 0.9846, ΔPPL +0.25% vs +0.31%), within the spread of equivalent realizations. Peak +3 MB.
  Disable: `EXL3_IGEMM_SHARED=0` (exact grouping, bit-identical to before), `EXL3_IGEMM_GROUP=0` (off, bit-identical).

**Rejected:**
- FP8 activations: KL ≈ 0.05.
- Chunk 4096: user prefers 2048.
- The l9 partial-INT8 policy: model-specific.
- Weight caching: a bad VRAM tradeoff. The opt-in code (`EXL3_PREFILL_INT8_WCACHE_GB`) was removed on 2026-10-05.
- The `sm_120a` build target: nothing needs it.
- 128 × 256 INT8 GEMM tiles (20 §1): with per-128-K block scales a 64 × 64 warp tile needs 256 registers, and the
  sub-tiled versions run 2–6% below 128 × 128 on plain GEMMs. Only the single-A SwiGLU tile uses 128 × 256.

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
3. ~~**Layer-major multi-chunk prefill (approved).**~~ **Done 2026-10-05** (`docs/research/17-layer-major-prefill.md`):
   G = 4 chunks of 2048 per group by default, bit-exact; prefill +8.1% 8k, +6.9% 32k, +4.3% 128k (ABAB), generator TTFT
   −5% at 16k–40k, peak VRAM +0.45 GiB. While other jobs decode the generator keeps one chunk per step
   (`EXL3_PREFILL_GROUP_BUSY=1`; =4 would raise their step gap 0.4 → 1.26 s during a 32k prefill for −7.5% TTFT).
   Follow-ups (small): group across the near-end recurrent checkpoints (moves checkpoints, ~+2% TTFT), MTP draft prefill.
4. ~~**Remove the weight-cache code**~~ **Done 2026-10-05** (`EXL3_PREFILL_INT8_WCACHE_GB`, affc9d9 reverted; `exl3.py` / `exl3_int8.py` back to their pre-cache state, `--strict` bit-exact).
5. ~~**Faster prefill attention kernel.**~~ **Done 2026-10-05** (`docs/research/18-prefill-attention-v2.md`): v2 kernel,
   bit-identical, +3.4% prefill 128k / +1.4% 32k (below the +4–8% estimate: power cap). Profile: v1 was 53% of a 128k
   prefill, 1 warp per scheduler, power-capped (0x4, 470–490 W). GEMM slowdown: **not** a transient after attention
   (under nsys the next GEMMs take identical time); the cap's averaging lowers the SM clock for the whole layer by ~3%
   (2,529 → 2,451 MHz at 32k, in-stream probes `bench/clock_probe.py`) when the faster attention kernel spends more of
   the 475 W budget. No exact software fix; less energy per attention FLOP (single-int8 q, needs a KL study) or a
   higher power limit (item 9). Follow-up: hd 128 in v2.
6. ~~**Decode graph-boundary idle.**~~ **Done 2026-10-05** with the model-level forward graph (16 §4): plain decode step
   13.20 → 12.79 ms. Since 2026-10-05 `bench run` / `fwd_ab` measure forward-level decode through the Generator's paged
   path, so they see the graph too (`EXL3OPT_DECODE_PATH=legacy` = old method).
7. ~~**Open user decision: qattn prefill at short context.**~~ **Resolved 2026-10-05 by 18:** with v2, Triton is −0.2%
   [−0.5, −0.1] at 2k and −0.8% at 8k vs qattn (4 rounds, `results/prefill_ab/r18_item7_short_ab.jsonl`) and further
   behind at longer contexts. There is no crossover, so qattn stays on at all lengths and needs no gating.
7a. **Prefill gap closing (from 19, ranked).** About 1.65× behind ninfer at 32k. ~52 ms per chunk of that comes from ninfer's FP4 MLP and can't be closed within our KL budget; the other ~119 ms is closable implementation work.
   1. ~~8-bit GEMM efficiency~~ **Done 2026-10-06** (`docs/research/20-int8-gemm-efficiency.md`): grouped sibling GEMMs
      + shared activation quantization + single-A SwiGLU epilogue, +1.8% 8k / +1.6% 32k / +1.0% 128k / +0.6% 2k (below the
      +3–6% estimate). The power cap took ~half: the SM clock fell 2.4% at 32k. 128 × 256 tiles were rejected (registers,
      see Rejected). Follow-up: 2-CTA clusters with TMA multicast of the shared tile, which would give the 128 × 256
      L2 saving with 128 × 128 register tiles.
   2. ~~Attention rework~~ **Done 2026-10-06** (`docs/research/22-prefill-attention-v3.md`): v3 kernel, 128 rows per
      CTA, bit-identical, default on: +2.3% 32k / +6.8% 128k. **Open user decision:** `EXL3_QATTN_PF_Q8=row` (q as one
      int8 per row) gives +5.7% 32k / +15.9% 128k vs v2 (kernel −25%). Its long-context KL vs the exact path is inside
      the spread of equivalent variants (Triton, split count; 16k/32k/128k, 4 windows, 2048- and 256-token tails), and
      correctness-suite KL is at the top of the known band. But MTP4 τ on the 12-prompt set moved −0.041 ± 0.023
      paired (−1.2%, 1.8σ; Triton yardstick −0.019 ± 0.038), and at 32k τ is equal. Turn it on, or first run a larger
      acceptance study. The remaining attention cost is the per-32-group K promotion (cache format; a per-key K scale
      would remove it, but needs a cache-format change and its own KL study). Follow-ups: 64-key tiles on the int8
      path, TMA K/V loads.
   3. ~~Elementwise fusions for the INT8 path~~ **Done 2026-10-07** (`docs/research/23-int8-prefill-fusions.md`):
      SWIGLU_Q8 (SwiGLU epilogue emits down's INT8 operand), NORM_Q8 (RMSNorm emits the sublayer's INT8 operands),
      GNORM_Q8 (GDN gated norm emits out_proj's operand), RESID_EPI (MLP residual add in down's epilogue, with an L2
      prefetch). All bit-identical, +2.1% 2k / +2.1% 8k / +1.9% 32k / +1.3% 128k (below the +3% estimate: about half of
      the 11 ms nominal saving goes to epilogue cost and the power cap's clock). Left (each <= 0.2%): rope / q-k norm
      into the attention q load, o_proj gate + quant and the q/g deinterleave in the QKV epilogue, skipping the fp16
      norm output (needs a consumer contract), GDN a/b projections and copies (item 5).
   4. Weight rebuild streamed into the GEMM through L2. Est. +3.5% at 2k, about +1% elsewhere.
   5. GDN small ops. Est. +0.5%.
7b. **User decisions (2026-10-05):**
   - Don't add other model architectures yet (MoE, Qwen4).
   - Deploy to TabbyAPI only at the very end of the optimizations.
   - Don't raise the power limit.
   - For an apples-to-apples comparison with ninfer, benchmark turboderp's official 4.00 bpw quant: branch `SC_4.00bpw_H5_V6`, with a quantized vision tower. It is on the host at `/opt/models/exl3opt/Qwen3.8-27B-exl3-SC_4.00bpw_H5_V6` (`/drafts/...` in the `exl3opt-drafts` container). Swift-1.5 4.50 bpw stays the main test model. **Done 2026-10-06:** see 21 and the apples-to-apples table above (`EXL3OPT_MODEL=<dir>` selects it in the harness).
8. **Deploy to TabbyAPI** when the user asks: a build of this fork in the TabbyAPI image, with the default env (INT8 prefill on, chunk 2048).
9. **Non-code levers, user's call:**
   - Raise the power limit from 475 W toward 575 W; prefill is power-bound (18 §3: the cap costs the GEMMs ~3% clock
     whenever attention gets faster).
   - Allow Nsight Compute counters with the host option `NVreg_RestrictProfilingOnRootUsers=0`.
