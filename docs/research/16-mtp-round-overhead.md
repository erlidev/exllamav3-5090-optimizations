# 16 — Per-round overhead of MTP speculative decoding (13 §5 #4–#7)

**Result.** Two changes kept, two dropped. MTP4 e2e 176.9 → **184.3 tok/s (+4.2%)**, MTP5 177.5 → **184.6 (+4.0%)**,
32k MTP4 143.5 → **148.5 (+3.5%)**, MTP5 137.65 → **142.4 (+3.5%)**, plain bs1 decode e2e 74.4 → **77.2 (+3.8%)**.
Everything bit-exact: `correctness --strict` passes against the regenerated reference, all MTP generations are
token-identical with identical round counts (spec_ident: 12/12 prompts, 1867 / 1746 rounds at MTP4 / MTP5).

| # | change | kept | MTP4 e2e | MTP5 e2e | MTP4 @32k | MTP5 @32k | other |
|---|---|---|---|---|---|---|---|
| 6 | device-resident draft loop + batched greedy acceptance | yes | 176.9 → 179.5 (+1.5%) | 177.5 → 180.2 (+1.5%) | 143.55 → 144.65 (+0.8%) | 137.65 → 139.0 (+1.0%) | host syncs/round 18.7 → 2 |
| 4 | CUDA-graph the MTP draft loop | **dropped** | – | – | – | – | ceiling ≤ 0.1 ms/round after #6 |
| 5 | model-level CUDA graph of the verify / decode forward | yes | 179.4 → 184.3 (+2.7%) | 180.2 → 184.6 (+2.4%) | 144.7 → 148.5 (+2.6%) | 139.2 → 142.4 (+2.3%) | plain decode 74.4 → 77.2 (+3.8%) |
| 7 | fold the MTP fixup into draft step 0 | **dropped** | 184.2 → 185.2 (+0.5%) | 184.6 → 184.7 (0.0%) | 148.5 → 149.4 (+0.6%) | 142.2 → 142.1 (−0.1%) | changes draft numerics → tau ±0.3%, outputs differ at near-ties |

e2e: `bench spec`, 12 prompts × 512 tokens, 3 reps, spreads ≤ 0.1% (every arm). 32k: 4 prompts × 384 tokens after a
32,768-token excerpt, the #6 row is the mean of 2 alternating repeats (identical to ±0.1). Each row is measured on the
same build with the feature's env switch toggled, so each delta is against everything before it.

## 0. Correctness reference
The stored reference predated the small-M verify GEMV (14), so the default gate failed on the verify segment (KL 2.13e-3,
known). Regenerated from main (all defaults on, commit 791c256); the old one is in `results/reference/pre14/`. `--strict`
passed bit-exact against it immediately after, and after every change below.

## 1. Round breakdown, before → after (MTP4, `bench.mtp_profile`, ms per round)
GPU busy + idle-before per phase (prof pass; CUPTI tracing inflates the CPU-side gaps, so "unprofiled idle" = unprofiled
round wall − profiled busy is the better idle figure).

| phase | ctx 0 before | ctx 0 after | 32k before | 32k after | 128k after |
|---|---|---|---|---|---|
| draft MTP layer ×4 | 0.80 + 0.46 | 0.82 + 0.07 | 0.99 + 0.46 | 1.00 + 0.05 | 1.51 + 0.05 |
| draft LM head ×4 | 2.00 + 0.01 | 2.00 + 0.01 | 2.00 + 0.01 | 2.00 + 0.01 | 2.00 + 0.01 |
| draft entry | 0.00 + 0.06 | 0.01 + 0.01 | 0.00 + 0.05 | 0.01 + 0.01 | 0.01 + 0.01 |
| verify forward (5 tokens) | 13.87 + 0.68 | 13.76 + 0.63 † | 14.58 + 0.68 | 14.45 + 0.67 † | 16.55 + 0.62 † |
| sampling / acceptance | 0.03 + 0.29 | 0.01 + 0.01 | 0.01 + 0.10 | 0.01 + 0.01 | 0.01 + 0.01 |
| recurrent commit (replay) | 0.19 + 0.17 | 0.19 + 0.32 | 0.18 + 0.18 | 0.18 + 0.24 | 0.19 + 0.26 |
| MTP draft-KV fixup | 0.11 + 0.07 | 0.12 + 0.01 | 0.08 + 0.04 | 0.08 + 0.00 | 0.24 + 0.01 |
| **round wall, unprofiled** | **17.93** | **17.19 (−4.1%)** | **19.05** | **18.40 (−3.4%)** | 21.12 |
| GPU busy (profiled) | 17.01 | 16.92 | 17.84 | 17.74 | 20.50 |
| unprofiled idle (wall − busy) | 0.92 | **0.28** | 1.21 | 0.67 | 0.63 |
| host stream syncs / round | 18.7 | **2.0** | 15.1 | 2.0 | 2.0 |
| launch API calls / round | 430 | 97 | 415 | 91 | 95 |

† With the verify as one graph, CUPTI kernel tracing serializes the graph's kernel nodes and reports ~0.6 ms of gaps
that the unprofiled wall does not show (the round wall drops by 0.54 ms with the graph, and verify busy drops 0.1 ms
because PDL now overlaps the former boundaries). The profiled idle column for the verify is not meaningful after #5.

The commit's idle-before grows (0.17 → 0.32 profiled): the single post-verify sync now absorbs the host bookkeeping
(receive_sample per token) that used to be spread over the per-position syncs. Unprofiled it is ≲ 0.1 ms (all non-verify
idle together is ~0.28 ms at ctx 0).

## 2. #6 — device-resident draft loop + batched greedy acceptance (kept)
Measured first (13 §1b/1c, re-profiled on main: `results/profiles/20261005T031657Z_r16-base.json`): 18.7 stream syncs per
round. Per draft step 2 blocking D2H copies of the drafted id (the next step's embedding is a host-side lookup: the
target's bf16 `nn.Embedding`, 248,320 × 5120 = 2.5 GB, is held in RAM, `prefer_cpu`), plus a pageable H2D of the
embedding output; 4–5 `.item()` readbacks in the per-position sampling; 2 in the fixup (pageable `seqlens + 1`).

What changed (`generator.py`, `embedding.py`, `sampler/`):
1. **Device-side lookup of a host-resident embedding table from device ids** (`Embedding._device_view`). The host table
   is page-locked in place (`cudaHostRegister` PORTABLE|MAPPED, ~0.09 s for 2.5 GB, done at Generator construction for
   MTP drafting) and aliased as a CUDA tensor (`ext.pinned_cuda_view`); `F.embedding` (or index_select + the on-device
   ngram decode for a quantized `TableEmbedding` in RAM) gathers the rows over PCIe (5 rows × 10 KB per step). Same bytes,
   same bf16→fp16 conversion: bit-identical. Tables streamed from disk keep the host path. `EXL3_EMBED_DEVICE_IDS=0`.
2. **MTP draft loop on the device** (`Generator._mtp_draft_device`): drafted ids feed the next step on the device, cache
   lengths advance in a device tensor (`seqlens += 1`, stream-ordered after the step that read it), one D2H copy + one
   sync after the last step. Used when no confidence calibrator is active and the target is not TP
   (`EXL3_SPEC_DEVICE_DRAFT=0` restores the host loop). The fixup's ids / lengths are uploaded asynchronously.
3. **Batched greedy acceptance** (`_sample_positions_batched`): for jobs whose sampler is positionwise-greedy
   (`Sampler.greedy_positionwise`: argmax after optional temperature / min-p / top-k / top-p, no penalties, no RNG) and
   which have no logit mask, forced token, probabilities or CFG, all verified positions are sampled in one sampler call and
   read back with one sync for the whole batch. The per-position loop still makes every decision (stop conditions,
   requeue, banned strings, checkpoint boundaries) and takes the precomputed token only while the job's sampling state
   still matches (mask/forced state re-checked per position, otherwise `receive_logits` as before); the job's RNG is
   advanced exactly as the per-position path would. `EXL3_SPEC_BATCH_ACCEPT=0`.

Result: 18.7 → 2 syncs per round (one after the draft loop, one after the verify), round 17.92 → 17.73 ms (ctx 0),
18.98 → 18.69 (32k); +1.5% MTP4/MTP5 e2e, +0.8/+1.0% at 32k. The first 32k sweep read 0.0% because the 0.09 s table
registration landed inside the first timed generation; it is now done when the Generator is created.

## 3. #4 — CUDA-graph the draft loop (dropped, measured neutral)
After #6 the draft loop has no host round trip; the CPU issues the 4 steps (~0.15 ms each) far ahead of the GPU (~0.7 ms
each). Remaining GPU idle inside the whole draft phase: 0.10 ms per round profiled at ctx 0, 0.09 at 32k (d.fwd1–3:
0.011 ms each, mostly the two BC graph boundaries per step), i.e. ≤ 0.5% upper bound and likely ~0.2% unprofiled.
A graph would also need the MTP input layer in the forward-graph allowlist. Not implemented; the infrastructure of #5
would make it a small follow-up if the head gets cheaper (13 #2) and the draft share grows.

## 4. #5 — model-level CUDA graph for small paged forwards (kept; covers plain decode, HANDOFF item 6)
Measured first (`mtp_profile --trace` chrome trace of main, GPU gaps classified by the launch kind of the ops on both sides, 12 verifies):

| boundary in the verify | per verify | avg gap | GPU idle |
|---|---|---|---|
| eager kernel → BC graph | 128 | 2.06 µs | 0.264 ms |
| BC graph → eager kernel | 128 | 1.64 µs | 0.210 ms |
| eager → eager | 69 | 0.39 µs | 0.027 ms |
| inside a BC graph (PDL) | 630 | 0.07 µs | 0.046 ms |

Per layer: attn_norm (eager) → attention/GDN BC graph → fused residual + mlp_norm (eager) → MLP BC graph → residual add
(eager). A microbenchmark put a graph → graph boundary at ~2.7 µs too, so folding the norms into the BC graphs would
have saved only ~0.15 ms; one graph per forward removes all ~320 boundaries.

Design (`model/fwd_graph.py`, `Model.forward`, BC classes):
- The BC classes (`BC_Attention`, `BC_GatedDeltaNetSplit`, `BC_Mamba2`, `BC_GatedMLP`, `BC_MLP`) check
  `stream_is_capturing()` and, inside an outer capture, launch their kernels directly into it (graph launches and nested
  captures are illegal inside a capture, verified with a CUDA test). They require one prior eager run of the slot.
- Everything after the embedding (blocks, final norm, LM head) is captured with `torch.cuda.graph` on the 3rd occurrence
  of a key; per step the embedding output, block table, cache lengths and RoPE positions are copied into static device
  buffers (stream-ordered, from the generator's pinned staging), then one replay. Outputs (logits, exported hidden state
  for MTP) are the graph's static tensors, consumed before the next forward as before.
- Key: bsz, q_len, block-table width, cache identity (weakref-checked), recurrent slots, history/replay mode, position
  source, export requests, `last_tokens_only`. ≤ 16 rows, LRU of 8 graphs, capture 4–8 ms, +0.03 GiB device memory.
- Eligibility keyed on module types, never the model: not TP, no layer map, Embedding first, then TransformerBlock over
  Attention (BC built, no QSA) / GatedDeltaNet (BC split) and GatedMLP (BC), RMSNorm, Linear, single device. Forward
  params outside an allowlist (e.g. prefill, `batch_shape`, indexed embeddings, the MTP draft's `target_hidden`) → eager.
  A failed capture marks the key eager. `EXL3_FWD_GRAPH=0` disables.

Result: verify round −0.54 ms (17.73 → 17.19 ms ctx 0), −0.37 ms at 32k; plain decode step 13.20 → 12.79 ms (ctx 0,
+3.2%), 13.97 → 13.75 (32k, +1.6%), plain e2e +3.8%. Bit-exact (same kernels, same arguments). The original version
printed "uncaptured free of a captured allocation" warnings under `cudaMallocAsync` on graph eviction / exit: its outputs
were capture-time allocations. **Fixed 2026-10-05** (LOG "consolidation"): outputs are allocated before the capture and
written by the graph's last nodes, every capture-time tensor is released inside the capture; copy cost neutral. Cache
bound: ≤ 8 graphs (LRU), CUDA graph pool 32 MiB shared + ≤ 7.6 MiB static outputs per graph.

## 5. #7 — fold the MTP fixup into draft step 0 (dropped, neutral)
Implemented (bs1: the accepted tokens' MTP pass rides with draft step 0 as an (A)-row forward, head on the last row;
deferred only for continuing jobs; flushed as a separate pass otherwise). Round −0.07 ms (17.21 → 17.13 ms ctx 0), but the
M=A draft rows have different numerics than the M=A−1 + M=1 passes, so drafts change: tau 3.291 → 3.296 (MTP4), 3.519 →
3.509 (MTP5), 32k MTP5 2.850 → 2.834. Net e2e: MTP4 +0.5%, MTP5 0.0%, 32k MTP4 +0.6%, MTP5 −0.1%; generations are no
longer round-identical and differ at near-ties (11/12 and 9/12 prompts identical). Below the bar for production (MTP5)
and it breaks bit-identical rounds; dropped.

## 6. Files and results
- Code: `generator/generator.py`, `generator/sampler/{sampler,custom}.py`, `modules/embedding.py` (#6);
  `model/fwd_graph.py`, `model/model.py`, `exllamav3_ext/graph.cuh`, `libtorch/{attention,gated_delta_net,mlp}.cpp` (#5).
- Bench: `bench/r16_e2e.sh` (per-feature on/off batch), `bench/spec_ident.py` (token / round identity of two spec runs).
- Results: profiles `results/profiles/20261005T031657Z_r16-base.json`, `*_r16-dev6-prof-{on,off}.json`,
  `*_r16-fg-prof-{on,off}.json`, `*_r16-fg-plainprof-{on,off}.json`, `*_r16-fold-prof-{on,off}.json`, `*_r16-final.json`;
  spec `results/spec/20261005T0332*–0341*_r16-dev6-*`, `*_r16-dev6b-ctx32k-*`, `*_r16-fg-*`, `*_r16-fold-*`;
  correctness `results/correctness/20261005T031635Z_ref-post15-check.json`, `*_r16-*.json`.

## 7. Next
- Remaining unprofiled idle is ~0.3 ms per round at ctx 0 (0.6–0.7 at 32k/128k): the post-verify bookkeeping before the
  commit, and the draft → verify sync. A device-side verify input (draft ids never leave the device; page bookkeeping
  deferred to the post-verify sync) would remove the second.
- The round is now 98% GPU busy: further gains are kernel-side (draft LM head 2.0 ms = 12%, 13 #2; verify GEMMs).
