# 13 — Where an MTP4 round goes (profile, HANDOFF 2a)

Measurement only, no optimization code. The question: where does the time of one MTP4 speculative round go at short,
32k and 128k context, why does spec-decode throughput fall from 163 to 119 tok/s at 128k, and what is worth optimizing?

**Short answer.**
- One round takes 19.4 ms at context 0 and 23.2 ms at 128k (unprofiled wall).
- The 5-token target verify is 76–77% of the round: 15.4 ms GPU at context 0. The M=1 decode forward of the same model is 12.6 ms. The 2.8 ms difference is the M=5 linear path (~2.1 ms: fp16 tensor-core GEMMs, no PDL) plus the GDN history writes (+0.6 ms).
- The 4 MTP draft steps cost 3.3 ms. **Most of that (2.0 ms) is the full 248k-vocab LM head, run once per draft token**; the MTP layer itself is only 0.8 ms.
- The GPU is idle 1.6–1.8 ms per round. The idle sits at three host round trips: about 15–17 host syncs per round, one per draft token plus per-position sampling.
- Going from context 0 to 128k adds +3.8 ms per round, and essentially all of it is attention: +2.7 ms verify (16 layers), +0.8 ms draft (1 layer, read 5× per round).
- The rest of the 163 → 119 drop is acceptance: the long-document prompts reach tau 2.5–2.8, against 3.29 on the short prompt set.
- Of the round, 41% (short context) to 46% (128k) is the ideal weight + KV stream of the verify.

## Setup
- **Model and config:** production, as in `bench spec`.
  - Swift-1.5 Qwen3.8-27B, EXL3 4.50 bpw.
  - 8-bit K/V cache with 153,600 tokens, chunk 2048, 1 recurrent slot.
  - Built-in MTP head, `num_draft_tokens = 4`, bs1, greedy decoding through the stock `Generator`.
- **Container and GPU:** `exl3opt-drafts`. The GPU was idle before the runs (0%, 2 MiB used, 34 °C) at the 475 W cap; SM clock 2625 MHz during the runs, no throttle reasons.
- **Tool:** new `python -m bench.mtp_profile` (`bench/mtp_profile.py`, see BENCHMARK.md). It patches instance and class attributes only; exllamav3 itself is untouched.
  - **Measured unit:** one `Generator.iterate()` = one round: 4 sequential MTP draft steps → 5-token verify → accept/rollback → MTP draft-KV fixup.
  - **Pass 1 (timer):** `perf_counter` around the phases, 80 rounds, no CUPTI. Gives the unperturbed wall time and tau.
  - **Pass 2 (prof):** torch.profiler with ranges around the same phases, 30 rounds.
    - Every GPU op is attributed to the phase whose range enclosed its launch API call. Kernels inside graphs carry the graph launch's correlation id.
    - GPU idle gaps are charged to the phase of the op that ends the gap, i.e. what the GPU was waiting for.
  - **Pass 3 (attrib):** pass 2 plus ranges around every module forward, 16 rounds. Gives kernel time per module type; its CPU timing is perturbed.
  - **Edge rounds:** the first and last round of each profiled window are dropped.
- **Contexts and prompts:**
  - Context 0 uses prompt `code` (77 prompt tokens).
  - 8k / 32k / 128k use a workload excerpt plus the "summarize" instruction, exactly as in `bench spec --contexts`.
- **Plain decode reference:** the same tool with `--draft none` (M=1 decode rounds, same cache).
- **Kernel microbenchmark:** `bench kernels --m 1,5,8`.
- **Results:**
  - `results/profiles/20261004T170804Z_mtp4-round.json`
  - `results/profiles/20261004T171115Z_plain-round.json`
  - `results/kernels/20261004T171224Z_m1-vs-m5.json`
- **Profiler overhead and noise:**
  - The profiled GPU period per round is 2–4% longer than the unprofiled wall (20.18 vs 19.38 ms at context 0). The idle-gap figures are therefore slight upper bounds.
  - Kernel times in the prof and attrib passes agree within about 1%.
  - The ranges are generator-level, so the kernel attribution does not depend on prompt or acceptance. Only the rollback and fixup counts per round do.

## 1. Round breakdown (GPU timeline per round, ms)

Busy is GPU time with any kernel, memcpy or memset running in that phase. Idle is the gap before the phase's ops.
- **Draft MTP layer:** the input fc + one full-attention transformer block (attention + MLP) + norm, run 4×.
- **Draft LM head:** the target `lm_head` (248,320 × 5120, 5.0 bpw, 0.80 GB) plus the argmax, run 4×.

| component | ctx 0 busy | idle | 8k busy | idle | 32k busy | idle | 128k busy | idle |
|---|---|---|---|---|---|---|---|---|
| draft MTP layer ×4 | 0.79 | 0.46 | 0.84 | 0.46 | 0.97 | 0.43 | 1.48 | 0.41 |
| – of which draft attention | 0.06 | | 0.10 | | 0.23 | | 0.74 | |
| draft LM head ×4 | **1.99** | 0.01 | 1.99 | 0.01 | 1.99 | 0.01 | 1.99 | 0.01 |
| draft loop entry (pinned copies) | 0.00 | 0.06 | 0.00 | 0.05 | 0.00 | 0.04 | 0.00 | 0.05 |
| **verify forward, 5 tokens** | **15.43** | 0.77 | 15.59 | 0.77 | 16.08 | 0.76 | 18.20 | 0.78 |
| – verify attention (qattn + rope/cache/gate) | 0.34 | | 0.49 | | 1.01 | | 3.07 | |
| sampling and accept, per position on CPU | 0.02 | 0.23 | 0.01 | 0.08 | 0.01 | 0.10 | 0.02 | 0.16 |
| recurrent rollback (state + conv rewind) | 0.07 | 0.14 | 0.17 | 0.18 | 0.15 | 0.16 | 0.12 | 0.15 |
| MTP draft-KV fixup (accepted tokens) | 0.09 | 0.11 | 0.07 | 0.04 | 0.09 | 0.05 | 0.20 | 0.08 |
| **total GPU period (profiled)** | **18.40 + 1.78 = 20.18** | | 18.66 + 1.60 = 20.27 | | 19.30 + 1.56 = 20.86 | | 22.01 + 1.63 = 23.64 | |
| round wall, unprofiled | **19.38** | | 19.80 | | 20.43 | | **23.15** | |
| tau / tok/s (this prompt) | 3.90 / 201 | | 2.63 / 133 | | 2.74 / 134 | | 2.49 / 108 | |
| plain M=1 decode step (same tool) | 12.59 + 0.71 = 13.08 | | | | 13.29 + 0.72 = 13.84 | | 15.26 + 0.71 = 15.80 | |

**Shares at context 0:**
- verify 80% (76% busy + 4% idle);
- draft LM head 10%;
- draft MTP layer 4% (+2% idle);
- GPU idle 9% in total;
- rollback, fixup and sampling together 3.5%.

**At 128k:** verify 80%, of which attention is 13 points; draft attention is 3%.

### 1a. Verify forward (5 tokens), per module (attrib pass, kernel ms per round)
| module | bytes/round | ctx 0 | 32k | 128k | kernels / path |
|---|---|---|---|---|---|
| MLP (64 layers) | 9.62 GB | 8.01 | 8.12 | 8.20 | 7.14 ms `exl3_gemm_kernel` (fp16 TC, autotuned) + 0.81 ms QTIP `exl3_gemv_kernel<4>` (25 calls) |
| GDN (48 layers) | 3.16 GB + state | 4.61 | 4.66 | 4.70 | 3.09 GEMM (qkv+z mgemm, out) + **0.82 recurrent (history kernel)** + 0.63 conv/ba/gated-norm |
| attention (16 layers) | 0.97 GB + KV | 1.47 | 2.17 | 4.29 | 1.10 GEMM + qattn verify: 0.34 / 1.01 / 3.07 (180.6 µs/layer @128k) |
| lm_head (M=5) | 0.80 GB | 0.50 | 0.50 | 0.50 | `exl3_gemm_kernel<5,…,16,512>`, 1.59 TB/s |
| block-level norms + residual adds (eager) | – | 0.47 | 0.48 | 0.48 | `rms_norm`, `add`; outside the per-layer graphs |

- **Launches per verify:** 956 GPU ops from 326 launch API calls, 128 of them graph launches (two per layer).
- **CPU time to issue a verify:** 1.5–2.1 ms (timer pass). It is fully hidden behind the 15–18 ms of GPU work.

**M=5 path used by the verify.**
- `exl3_gemm` takes the int8 per-slice-scale GEMV (the decode path with PDL and L2 prefetch, 02) only for m ≤ 2 (`exl3_gemv_int8`: `size_m <= 2`).
- At M=5 it falls through to:
  - the QTIP-style `exl3_gemv_kernel`, whose heuristic was tuned on the 3090 and fires only for some K4 shapes;
  - otherwise the autotuned fp16 tensor-core `exl3_gemm_kernel` / `exl3_mgemm_kernel`.
- **Neither has PDL.** The verify therefore runs a less optimized path than M=1 decode.
- **Kernel microbench** (L2-cold, µs, M=1 → M=5 → M=8):

  | layer | M=1 | M=5 | M=8 | M=5 vs M=1 |
  |---|---|---|---|---|
  | qkv K4 | 20.3 | 26.7 | 26.7 | +32% |
  | z K5 | 17.6 | 22.3 | 22.5 | +27% |
  | gate K3 | 26.0 | 35.4 | 35.7 | +36% |
  | down K4 | 31.2 | 39.4 | 42.9 | +26% |
  | gate K5 | 38.5 | 41.5 | 41.8 | +8% |
  | down K5 | 40.8 | 48.0 | 48.6 | +18% |
  | k/v K6 | 11.4 | 17.0 | 17.1 | +50% |
  | lm_head | 497 | 520 | 547 | +5% |

  - M=8 costs the same as M=5: verify cost is flat in window size up to 8 rows.
- **In model:** verify busy is 15.43 ms against 12.59 ms for M=1 decode, +2.84 ms (+23%).
  - Linears account for about +2.1 ms of that.
  - The GDN recurrent kernel accounts for +0.59 ms (0.82 vs 0.23 ms: it writes one fp32 state per token, see §3).
  - Attention +0.11 ms; norms and conv are the same.

### 1b. Draft step (MTP layer + head), per step
- **MTP layer:** 0.197 ms busy at context 0 for 0.21 GB of weights (1.07 TB/s).
  - The parts: `dm.mlp` 0.128, `dm.attn` 0.064, the fc 0.027.
  - 23 GPU ops from 13 launches + 2 graph launches. M=1 int8 sq GEMVs.
- **Draft attention:** grows with context, because each step reads the whole draft KV (2 KB/token, 268 MB at 128k):
  - 7.7 µs at context 0;
  - 48 µs at 32k;
  - 174 µs + combine at 128k.
- **Head:** `exl3_gemv_int8_sq_kernel<5,1>` 494.7 µs (0.80 GB, 1.61 TB/s) + argmax 5.7 µs. That is 2.5× the MTP layer.
- **GPU idle per step:** ~0.11–0.13 ms, nearly all one 20–100 µs gap before the step's first kernel.
  - Every step ends with blocking D2H copies of the new id (`draft_ids_pinned.copy_`, `batch_ids.copy_`): 2 `cudaStreamSynchronize` per step in `iterate_draftmodel_mtp_gen`, plus 1 in the next forward.
  - The reason is that the next step's token embedding is a host-side table lookup: Qwen3.5 MTP borrows the target's `TableEmbedding`, quantized, rows decoded on device from ids that stay on the CPU.
  - So the GPU waits while the CPU wakes up, embeds, and relaunches roughly 15 ops (CPU per step ≈ 0.09–0.12 ms unprofiled).
  - The draft loop is serialized by the host 4 times per round.

### 1c. Accept / rollback tail
- **Sampling:**
  - Per position: `Job.receive_logits` → GreedySampler argmax → `.item()` comparison with the draft. That is 2–4 blocking D2H copies per round, one per examined position.
  - The first copy absorbs the verify (CPU blocked 13–16 ms). Each later one costs a launch-to-readback round trip of about 50 µs of GPU idle.
  - Tail idle in sampling is 0.08–0.23 ms per round.
- **Recurrent rollback (`GDNState.rewind`):**
  - `batched_state_rewind_kernel` costs 160.6 µs when a draft token is rejected. It copies the 144 MiB state of the accepted position into slot 0, read + write, at 1.88 TB/s.
  - It ran in 39–100% of rounds depending on acceptance.
  - Plus the conv rewind, 6.5 µs every round.
  - Plus ~0.15 ms idle before it: the CPU finishes the sampling bookkeeping first.
- **MTP fixup (`draft_model.prefill`):** runs the MTP layer over accepted tokens 1..A-1 to fill the draft KV.
  - 0.07–0.20 ms busy (one more weight pass plus a full draft-KV read) + 0.04–0.11 ms idle.
  - Only when A ≥ 2.
- **Host syncs per round:** 15–17 `cudaStreamSynchronize`.
  - Draft: 8 + 4.
  - Sampling: 2–4.
  - Fixup: 1–1.6.
- **CPU-side shares** (timer pass, ctx 0, ms): `draft` 3.06, of which 2.36 is blocked in syncs while the head runs; verify issue 1.51; sampling 14.48 (mostly waiting for the verify); rewind 0.10; fixup 0.15.
  - The CPU is never the critical path inside the verify. It is the critical path at each of the ~6 round trips per round.
- **Recurrent checkpoints:** not observed in the profiled windows (the interval is 2048 tokens). A stash every ~700 rounds is under 0.01 ms per round amortized.

## 2. Context scaling: why 163 → 119 tok/s
| | ctx 0 | 8k | 32k | 128k |
|---|---|---|---|---|
| round wall (ms) | 19.38 | 19.80 (+0.42) | 20.43 (+1.05) | 23.15 (+3.77) |
| Δ verify attention (vs ctx 0) | – | +0.15 | +0.67 | +2.73 |
| Δ draft attention (4 steps + fixup) | – | +0.04 | +0.19 | +0.80 |
| Phase A tau (11) | 3.29 (12 short prompts) | 2.81 | 2.75 | 2.77 |
| tau / round → tok/s | 3.29 / ~20.2 → 163 | 2.81 / 19.80 → 142 (meas. 141.5) | 2.75 / 20.43 → 135 (134.1) | 2.77 / 23.15 → 120 (119.1) |

- **The whole per-round growth with context is attention.**
  - The verify reads the 16 layers' 8-bit KV once for all 5 rows, at 1.5 TB/s at 128k (~85% of DRAM peak; 08 already fixed this).
  - The draft reads its single layer's KV 5 times per round (4 steps + fixup). At 128k that is 0.88 ms, 29% of the verify's attention cost, for 1/16 of the layers.
  - Weights, GDN and the head are flat.
- **Most of the 163 → 141.5 drop at 8k is not context cost** (+2% round time). It is acceptance: the long-context instructions are prose and summarization of a novel, with tau 2.5–2.8. That matches the short `prose` prompt (tau 2.47).
- **At 128k the drop splits about evenly:**
  - cost: 163 → 142 if tau stayed at 3.29 (−13%);
  - acceptance: 142 → 119 (−16%).
- **Same prompt, short vs long context:** this run's 128k round would deliver 3.29 / 23.15 = 142 tok/s at the short-prompt tau.

## 3. Ideal vs overhead
**Ideal round** = the bytes that must stream from DRAM at the measured 1.79 TB/s peak.
- Verify:
  - target weights on GPU 14.54 GB (MLP 9.62, GDN 3.16, attention 0.97, lm_head 0.80) → 8.12 ms;
  - GDN state read + write 0.30 GB → 0.17 ms;
  - KV: 16 layers × 2.18 KB/token (incl. scales; 71 MB per layer at 32k, 285 MB at 128k) → +0.16 / +0.64 / +2.55 ms at 8k / 32k / 128k.
- Draft: 4 × (0.21 GB MTP layer + 0.80 GB head) = 4.04 GB → 2.26 ms, plus the draft KV 5× per round (+0.8 ms at 128k).

| ms per round | ctx 0 | 32k | 128k |
|---|---|---|---|
| ideal verify stream (weights + state + KV) | 8.3 (41%) | 8.9 (43%) | 10.8 (46%) |
| verify excess at the M=1 path's efficiency (decode-shared: launch/epilogue fixed costs, 02; attention ~83% of peak) | 4.3 | 4.4 | 4.4 |
| verify excess from M=5 (GEMM path + GDN history writes) | 2.8 | 2.8 | 2.9 |
| draft busy (head 1.99 + MTP layer) | 2.8 | 3.0 | 3.5 |
| rollback + fixup + sampling busy | 0.2 | 0.25 | 0.35 |
| GPU idle (verify-internal 0.77, draft loop ~0.5, tail ~0.3–0.5) | 1.8 | 1.6 | 1.6 |
| total (profiled period) | 20.2 | 20.9 | 23.6 |

- The 4.5 bpw, 27B verify at ~1.7 TB/s effective, "~15 GB/round", is 8.8 ms: 44% of the short-context round.
- The ideal round including an ideal draft (10.6 ms at context 0) would be 53% of today's.

## 4. Recurrent-state replay, assessed for this model
**Model numbers.**
- 48 GDN layers, each with 16 k-heads and 48 v-heads, head dim 128/128, conv kernel 4, `fdim_qkv` 10240.
- **Recurrent state:** 48 × 128 × 128 fp32 = 3.0 MiB per layer, **144 MiB per full state**.
- **Today (`GDNLayerState`):** `recurrent_state[slot, max_history + 1, …]` is 5 states for MTP4 = 720 MiB.
  - 576 MiB of it is history (0.56 GiB). Phase A measured 0.57 GiB.
  - Conv state (10240 × (4 + 4) bf16) is 7.5 MiB in total, so it is not a VRAM issue.

**How the verify works today.**
- `cuda_recurrent_gated_delta_rule_kernel_128<save_history=true>` re-reads the state from global memory every token.
- It writes the state after tokens 1–4 into history slots and the final state into slot 0. That is **720 MiB of DRAM writes per verify**: 0.82 ms against 0.23 ms for the M=1 kernel.
- Rollback copies the accepted position's state into slot 0: 160 µs, 288 MiB moved, in most rounds.

**Per-token inputs a replay needs.**
- The delta rule consumes post-conv q, k, v plus g and beta:
  - q and k: 2 × 16 × 128 bf16;
  - v: 48 × 128 bf16;
  - g: 48 fp32; beta: 48 bf16.
- That is **20.8 KB per token per layer, 4.0 MB for 4 positions × 48 layers.**
- Alternatively keep only g and beta (69 KB in total) and recompute conv(q, k, v) from the existing conv window, which already holds the last K + history pre-conv inputs.

**Replay kernel.**
- Per (layer, v-head) CTA: load the 64 KB state slice, apply a ≤ 4 rank-1 delta updates in registers, write it back.
- 288 MiB in total → **~0.16–0.18 ms in one batched launch over all 48 layers**, about the same as today's rewind copy. Compute is negligible (~0.2 GFLOP).
- It is bit-exact achievable: it is the same fp32 recurrence on the same inputs in the same order.

**Variants.**
- **R1, ping-pong + replay on rejection:**
  - The verify reads S and writes only the final state S′ (a register-resident M=5 kernel, no history writes).
  - Full accept swaps S and S′. Partial accept replays a tokens in place on S.
  - VRAM: 2 states = 288 MiB instead of 720 → **−0.42 GiB**.
  - Time: the verify GDN kernel drops from 0.82 to an estimated 0.30–0.35 ms; rollback cost is unchanged → **−0.5 ms per round (+2.5% e2e)**.
- **R2, deferred replay fused into the next verify:**
  - The next round's GDN kernel first replays the previous round's accepted prefix from the 4 MB input buffer, writes S once, then runs the 5 new tokens without writing state.
  - VRAM: one state → **−0.56 GiB**.
  - It also removes the separate rollback launch and its ~0.15 ms idle gap → about −0.75 ms per round (+4%).
  - Risk: every other state consumer (checkpoint stash, prefill, plain decode, TP, banned-string rewind) needs a "flush pending replay" hook.
- **Longer drafts and DFlash2:** the savings grow with draft length, because history costs 144 MiB per draft position on this model. With replay, ndt 5–6 cost no extra VRAM, and DFlash2 ndt 7 would save 0.85–0.99 GiB.
- **Generality:** all GDN / KDA hybrids (Qwen3-Next / 3.5 / 3.8, Kimi-linear: KDA's channel-wise g is 24.6 KB per token per layer, still small) and Mamba2-style states. Not applicable to dense or MoE models without a recurrent state.

## 5. Ranked opportunities
- **Gains** are per round at constant tau: e2e = tau / round.
- **ctx 0** is the 19.4 ms round, **128k** the 23.2 ms round.
- **Generality** columns: hybrid recurrent / dense / MoE.

| # | opportunity | saves (ms/round) | e2e est. (ctx 0 / 128k) | VRAM | generality (hyb / dense / MoE) | risk | effort |
|---|---|---|---|---|---|---|---|
| 1 | **Multi-row (M ≤ 8) int8 GEMV for the verify** (sq kernel instantiated for M 5–8 + PDL/L2 prefetch, M-aware `use_mgemm` policy) | 1.5–2.2 | **+8–13% / +7–10%** | 0 | yes / yes / dense parts only (experts see different rows) | medium: dp4a ALU ×5 per weight byte untested; changes verify numerics, toward decode's int8 path | medium-high |
| 1b | — cheap first step: PDL + pre-wait L2 prefetch in `exl3_gemm_kernel` / `mgemm` / QTIP gemv (02 §7) | 0.3–0.6 | +1.5–3% | 0 | all | low, bit-exact | low |
| 2 | **Truncated-vocab draft head** (FR-Spec-style frequency subset, e.g. 32k of 248k tokens, as a gathered EXL3 sub-tensor of 16-column tiles + an id map) | up to 1.75 | **+9% / +8%** minus any tau loss | +~0.1 GB | all drafters that borrow the target head (MTP, DFlash) | **acceptance**: token-id prefixes are a bad proxy here (ids < 32k cover only 88% of greedy outputs, translate 46%), so a corpus-frequency subset is needed (multilingual), plus a tau study | medium |
| 2b | — alternative: low-bit draft-only head copy (~2.5–3 bpw, requantized) | ~0.9 | +4–5% | +0.45 GB | all | small tau change | medium |
| 3 | **Recurrent-state replay** (§4, R1 → R2) | 0.5 (R1) / 0.75 (R2) | +2.5% / +4% | **−0.42 / −0.56 GiB** (more at longer drafts) | hybrid only | R1 low-medium (bit-exact possible), R2 medium (state-consumer hooks) | medium |
| 4 | **Host round trips in the draft loop**: graph-capture each MTP step (input layer + block + head + argmax; 13 launches + 2 graphs → 1); with a device-side embedding for the draft (e.g. only #2's subset rows), the whole 4-step loop becomes one graph with one sync | 0.3 (per-step graphs) – 0.55 (one graph) | +1.5–3% | 0 (+subset rows with #2) | all MTP / AR drafters | low (draft only, lossless) | low-medium |
| 5 | **Verify graph-boundary idle** (HANDOFF 6 for the M=5 shape: eager norm/residual between the per-layer graphs, ~950 sub-5 µs gaps = 0.62 ms, plus a ~0.13 ms start gap while the verify batch is assembled after the last draft sync; prebuild the block table and seqlens during the draft) | 0.3–0.5 | +1.5–2.5% | 0 | all (plain decode too: 0.71 ms idle) | low | medium |
| 6 | **Batched greedy acceptance** (one argmax over the 5 rows + 1 D2H; compare on CPU; launch rewind and fixup before the bookkeeping) instead of a per-position sampler + `.item()` | 0.2–0.3 | +1–1.5% | 0 | all spec decoding (greedy / no-filter fast path) | low | low |
| 7 | **Fold the MTP fixup into draft step 0** (one MTP forward over the A accepted tokens instead of A−1 + 1) | 0.15 / 0.3 | +1% / +1.3% | 0 | MTP-family (Qwen, GLM, DeepSeek, MiMo) | low (draft numerics only) | low-medium |
| 8 | **Windowed MTP attention + ring draft KV** at long context (draft attends to the last W ≈ 4–8k tokens) | 0.03 (8k) / 0.19 (32k) / 0.8 (128k) | +0% / +3.5% | **−0.3 GiB** draft KV | MTP heads with full attention | acceptance at depth unknown (DFlash2 tolerated a 2048-token window) | medium |
| – | Verify attention at 128k (3.07 ms) | – | – | – | – | already at ~85% of DRAM bandwidth for 8-bit KV; only a smaller KV format would help (user decision) | – |

**Interactions.**
- **Longer drafts:** M=8 verifies cost the same as M=5 (§1a). Each extra draft position today costs ~0.69 ms (0.2 MTP layer + 0.5 head + 0.12 idle) and 144 MiB of history.
  - With #2 + #3 + #4 that drops to ~0.25 ms and 0 MiB.
  - MTP5/6 (tau 3.50/3.65 vs 3.29) would then become the better production setting: about another +3–5%.
- **Combined ceiling:** #1 + #2 + #3 + #4 + #5 + #6 + #7 together remove ~5–6 ms of the 19.4 ms short-context round. That is about +35–40% e2e at constant tau, toward ~220 tok/s on the Phase A prompt set.
- **Suggested order:**
  1. **#1b → #1:** largest, model-agnostic, also helps bs2–8. Microbench sq at M=5 first.
  2. **#4 + #6 + #7:** cheap host-side work, all lossless.
  3. **#3 (R1):** VRAM plus time, hybrid models.
  4. **#2:** needs an acceptance study before any code.
  5. **#8:** only if long-context traffic matters.
