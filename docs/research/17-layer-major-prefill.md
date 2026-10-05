# 17 — Layer-major multi-chunk prefill (HANDOFF item 3)

**Result.** Kept, default on (sm_12x with INT8 prefill): **G = 4** chunks of 2048 per group. Prefill
**+8.1% at 8k, +6.9% at 32k, +4.3% at 128k** (paired ABAB), 2k unchanged (one chunk). Bit-identical to chunk-2048
prefill: logits after 16k of grouped prefill equal the per-chunk ones exactly (G = 2, 3, 4), and the Generator produces
the same greedy MTP tokens at every G, including prompt-cache reuse. Peak VRAM +0.45 GiB (the rebuilt INT8 weights of
one transformer block plus three more chunk hidden states). Generator TTFT −5% at 16k–40k. While other jobs decode,
the generator keeps one chunk per step by default (`EXL3_PREFILL_GROUP_BUSY=1`), so their token latency is unchanged.
Disable: `EXL3_PREFILL_GROUP=1`.

| prefill tok/s (paired ABAB, 3 rounds) | 2k | 8k | 32k | 128k | peak alloc GiB |
|---|---|---|---|---|---|
| G = 1 (per-chunk prefill, as before) | 6,635 | 6,341 | 5,341 | 3,267 | 18.97 |
| G = 2 | 6,634 | 6,665 | 5,572 | 3,356 | 19.34 (+0.37) |
| **G = 4 (default)** | 6,628 | **6,860** | **5,718** | **3,408** | 19.42 (+0.45) |
| Δ G = 2 vs 1, median [min, max] | −0.2% [−1.3, +0.0] | +5.1% [+4.1, +5.2] | +4.3% [+3.3, +4.3] | +2.7% [+2.1, +2.7] | |
| Δ G = 4 vs 1 | −0.3% [−1.7, +0.1] | **+8.1%** [+6.7, +8.2] | **+6.9%** [+5.6, +7.1] | **+4.3%** [+3.5, +4.3] | |
| Δ G = 8 vs 4 (2 rounds) | | | +0.6% [+0.2, +1.0] | +0.3% [−0.1, +0.6] | 19.57 (+0.16) |

`bench.prefill_ab --separate --reps 2` (each length its own prefill from position 0), alternating G = 1 / 2 / 4
processes, 3 rounds (`results/prefill_ab/r17_group_ab.jsonl`); G = 8 vs 4: `r17_g4_vs_g8_ab.jsonl` (one pass to
128k timed at 32k, groups aligned). Peak = `max_memory_allocated` over the whole run (dominated by the 128k pass).
GPU idle and 34–50 °C before every batch. The estimate in 07 §6 was +5% at G = 2 and +7–8% at G = 4; the measured gain
matches the reconstruct share (10.8% of 8k prefill in 07 §5; G = 4 removes 3/4 of it, 8.1%) and shrinks with context
as attention grows.

## 1. Design

**Model level** (`exllamav3/model/prefill_group.py`, `Model.prefill_group(chunks, forward = False)`,
`Model.prefill_group_size(busy)`): the caller passes G consecutive chunks of the same sequence(s), each with its own
params dict exactly as for a separate `Model.prefill` / `Model.forward` call. Then:
1. Every chunk's params are prepared (`prepare_inputs`: attention metadata, cache lengths, RoPE, recurrent slots), with
   the recurrent states' host-side `position` set to that chunk's start (the batch_shape path asserts it).
2. For each module in `fwd_modules`: open an INT8 weight-group scope and run the module over chunk 0, 1, …, G−1 in
   order (`prepare_for_device` + `forward`), setting the recurrent positions to the chunk's start around each call.
   Prefill mode stops after the last cache-writing module (`params["prefill"]`, as `prefill_ls`); forward mode runs
   to the head with each chunk's `last_tokens_only` / export requests (MTP needs the post-norm states of every chunk).
3. Recurrent positions advance per chunk in order (`advance_recurrent_states`).

Why it is bit-identical: at layer l, chunk g's attention reads the K/V that chunks < g wrote into the cache **at layer
l** (already done, since the module ran them first), and a GDN layer reads the conv/recurrent state its slot holds after
chunk g − 1 **at layer l** (the state is per layer and per slot, updated in place). Every kernel sees the same inputs
as in per-chunk prefill; linears are row-independent and the reused INT8 weights are a deterministic function of the
trellis. No module reads anything that differs between the two orders.

**INT8 weight reuse** (`exl3_int8.weight_group_scope`, `LinearEXL3._int8_operands`): inside the scope, the first
chunk's `reconstruct_int8h` result (wq, sw) is kept per linear and returned for the later chunks; the activation
quantization still runs per chunk. Budget `EXL3_PREFILL_GROUP_WCACHE_MB` (default 1024; a block of this model needs
~0.39 GB: MLP 3 × 89 MB + GDN/attention projections), linears past it rebuild per chunk. Released when the module's
group ends. The FP16 prefill path (`EXL3_PREFILL_INT8=0`, other GPUs) is not cached, so the default G is 1 there.

**Module-type allowlist** (keyed on classes, never the model): `Embedding`, `RMSNorm`, `LayerNorm`, `Linear`, and
`TransformerBlock` over `Attention` (no QSA indexer) or `GatedDeltaNet`, with `GatedMLP` / `MLP` and RMSNorm/LayerNorm
norms, no hyper-connections. Anything else (sliding-window / MLA / DSA / Mamba2 / short-conv / MoE blocks, PLE, …),
tensor-parallel or layer-mapped loading, CPU-hosted experts or prefetching embeddings → G = 1 for that model. Modules
that read `state.position` during the forward (sliding attention, DSA, DeepSeek-V4) would work with the per-chunk
position handling but are not tested; MoE blocks would be bit-exact (per-token routing, no cross-chunk state) but
their expert weights do not take the LinearEXL3 reconstruct path, so there is nothing to amortize yet. Adding a class
to the allowlist after a `chunk_numerics --save/--against` check is all it takes.

**Generator** (`Job.prefill`, `Job.prefill_group_chunks`, `Generator.prefill_group`): a prefill step plans its first
chunk exactly as before, then appends up to G − 1 following chunks of the same sequence, each with the boundaries a
later step would have chosen (next `max_chunk_size` tokens cut at a page boundary; for recurrent models the cut at the
last page boundary). The group stops wherever the regular planning would do more: complete (cached) pages in range,
a possible partial-page K/V copy (non-recurrent models), a recurrent checkpoint due at the previous chunk's end
(`is_checkpoint_boundary(position=…)`; so the checkpoint stash positions are unchanged), or a last-page chunk (stashed
right after it). After the group forward, each chunk's post-processing runs in order exactly as before: MTP carry/shift
and draft-model prefill (per chunk, from the chunk's exported states), page bookkeeping and hashing, progress, the
last-page stash. Bookkeeping still happens only after the forward succeeded. Multimodal embeddings, alternative RoPE
tables and DFlash drafting keep one chunk per step.

Group sizes: `EXL3_PREFILL_GROUP` (default 4 where the INT8 prefill path is on, else 1; `=1` disables everything) and
`EXL3_PREFILL_GROUP_BUSY` (default 1), the group size used in a step where some other job is already decoding.

## 2. Correctness
- `chunk_numerics --context 16384 --save` with G = 1, `--against` with G = 2, 4, 3 (groups 3+3+2): bit-exact logits
  (max |Δlogit| 0, repeat bit-exact).
- Generator, MTP4 greedy, fresh generator per prompt (`bench.prefill_gen`, `results/prefill_ab/r17_generator.jsonl`):
  prompts of 5,023 / 16,523 / 40,023 tokens and the same prompts + 2,000 tokens on the same generator (cached prefix
  pages skipped by the regular path, then grouped): identical output hashes for G = 1, 2, 4 (both rounds).
- `correctness --strict` (default G = 4): PASS, bit-exact (it never reaches a multi-chunk prefill; decode / verify paths
  unchanged; `results/correctness/20261005T183145Z_r17-group.json`). Quick suite: §4.

## 3. Generator: TTFT and decode latency of other sequences
Fresh `Generator`, MTP4, one job (`prefill_gen`, mean of 2 rounds):

| prompt tokens | TTFT G = 1 | TTFT G = 4 | Δ | peak alloc G = 1 → 4 |
|---|---|---|---|---|
| 5,023 | 1.039 s | 1.044 s | 0 (no group: see below) | 17.45 → 17.45 GiB |
| 16,523 | 2.865 s | 2.722 s | −5.0% | 17.58 → 18.03 |
| 40,023 | 8.021 s | 7.641 s | −4.7% | 17.59 → 18.04 |

The generator gains less than raw prefill because the last ~4k tokens of a prompt stay ungrouped: the near-end
recurrent checkpoint interval (2048, `is_checkpoint_boundary`) puts a checkpoint after each of those chunks, and a
checkpoint needs the whole model's state at that position. A 5k prompt is all "near end". Grouping across those
boundaries would only move checkpoints (prompt-cache resume granularity), not outputs; kept exact for now.

Decode latency of a running job while another job's 32,797-token prompt prefills (job A: MTP4 decode, 17.3 ms per
step alone; B enqueued after 24 steps; A's step-to-step wall time while B prefills, 2 rounds):

| setting | A gap median | A gap max | A steps during B's prefill | B TTFT |
|---|---|---|---|---|
| G = 1 (before) | 398 ms | 494 ms | 17 | 6.52 s |
| **G = 4, busy = 1 (default)** | 400 ms | 497 ms | 17 | 6.55 s |
| G = 2, busy = 2 | 681 ms | 872 ms | 10 | 6.24 s (−4.3%) |
| G = 4, busy = 4 | 1,261 ms | 1,563 ms | 6 | 6.03 s (−7.5%) |

A G-chunk step delays every decoding sequence by ~G chunk times (~0.3–0.5 s each at 32k), so busy = 1 is the default:
with other jobs decoding, the prefilling job runs as before; alone (the usual single-user case), it gets the groups.
`EXL3_PREFILL_GROUP_BUSY=4` trades the others' latency for that job's TTFT.

## 4. Decode / MTP unaffected
Decode, verify and MTP steps never take the group path; the generator only groups prefill chunks. Quick suite
(default env, `results/20261005T183147Z_r17-group.json`) vs `results/baseline_v154.json`: decode bs1 at 0 / 4k / 32k,
S = 5 verify and MTP decode all within ±0.1%, MTP acceptance and greedy outputs identical, MTP TTFT −0.5…−0.8% (short
prompts, one chunk: noise-level). Its prefill rows (+5.4% 8k, +6.3% 32k) come from one pass timed at 2k/8k/32k, where
groups break at the marks (the 8k mark sees groups of 1 + 3), so they understate a fresh 8k prefill.

## 5. Not done / follow-ups
- Group the MTP draft model's per-chunk prefill too (one layer; ≤ 0.2% of prefill).
- Relax the near-end checkpoint boundaries for groups (TTFT +~2% on long prompts; moves checkpoints).
- Cache FP16 reconstructs as well (for `EXL3_PREFILL_INT8=0` / other GPUs; 2× the memory per block).
- Sub-block order (attention over G chunks, then MLP over G) would cut the weight cache to max(attn, MLP) ≈ 0.28 GB
  but needs a split `TransformerBlock.forward`; not worth the upstream diff at +0.45 GB.
