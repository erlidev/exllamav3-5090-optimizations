# 15 — Recurrent-state replay for speculative rollback (13 §5 #3)

**Result.** On hybrid recurrent models the speculative verify no longer stores one full recurrent state per draft
position. The verify reads the state without writing it and records each token's update inputs. Once acceptance is
known, the commit replays the accepted tokens into the state. The result is bit-identical to the old path: same
logits, same tokens, same acceptance.

The test model has 48 GDN layers. Its recurrent state is 144 MiB per slot; the replay inputs are 20.3 KiB per token
per layer (0.95 MiB per position for the whole model).

| metric (same build, path toggled with `EXL3_RECURRENT_REPLAY=0`) | off | on | Δ |
|---|---|---|---|
| MTP4 e2e, 12 prompts × 512 tok (`bench spec`, 3 reps) | 170.7 [170.7–170.8] | **176.7** [175.1–176.9] | **+3.5%** |
| MTP5 e2e | 170.1 [170.0–170.2] | **177.6** [177.5–177.6] | **+4.4%** |
| MTP6 e2e | 161.7 [161.7–161.7] | 169.7 [169.6–169.7] | +4.9% |
| MTP4 decode at 32k (4 prompts × 384 tok, 2 repeats) | 138.3 / 138.3 | **143.3 / 143.4** | **+3.7%** (tau 2.723 both) |
| S=5 verify + commit, fwd/s (`fwd_ab`, 3 alternating rounds, ndt 6) | 66.39 | 68.70 | +3.5% [+3.3, +3.4] |
| S=6 / S=7 verify + commit | 64.03 / 59.76 | 66.81 / 62.76 | +4.3% / +5.0% |
| M=1 decode fwd/s | 76.03 | 76.00 | 0.0% (path unchanged) |
| MTP4 round wall @0 / @32k (`mtp_profile` timer) | 18.55 / 19.64 ms | 17.98 / 19.00 ms | −0.57 / −0.64 ms |
| verify GPU busy @0 / @32k (profiled) | 14.57 / 15.28 ms | 13.89 / 14.59 ms | −0.68 / −0.69 ms |
| commit (`v.rewind`) GPU busy @32k | 0.159 ms | 0.182 ms | +0.02 ms (replay runs every round) |

The `off` column reproduces the 14 numbers exactly (170.7 / 170.0–170.1 / 161.7).
- The MTP4 `on` minimum (175.1) is one repeat. I accidentally started a second model load in the container during it;
  the load failed at once with out-of-memory. The other two repeats are 176.7 and 176.9.
- **MTP5 is now the fastest draft length** (177.6 vs 176.7, +0.5%). It gains more than MTP4 because each extra
  draft position cost a full history-state write in the verify and now costs a ~21 KB record.
- MTP6 still loses (169.7) because its verify (m = 7) runs above the small-M GEMV cap of 14.

**VRAM** at the production cache (153,600 tokens, 8-bit K/V, 1 recurrent slot), loaded with `-ndt N` as TabbyAPI does
(`bench spec --no-e2e`, `vram` accounting). GiB.

| draft length | recurrent states off → on | of which history (draft-side) off → on | draft-side total (weights 0.313 + KV 0.311 + history) off → on | allocated after warmup off → on | device used off → on |
|---|---|---|---|---|---|
| MTP4 | 0.710 → 0.153 | 0.566 → **0.008** | 1.190 → **0.632** (−0.558) | 20.202 → 19.644 | 21.427 → 20.865 (−0.56) |
| MTP5 | 0.852 → 0.154 | 0.708 → 0.010 | 1.332 → 0.634 (−0.698) | 20.349 → 19.652 | 21.583 → 20.896 (−0.69) |
| MTP6 | 0.994 → 0.156 | 0.849 → 0.012 | 1.473 → 0.636 (−0.837) | 20.497 → 19.660 | 21.740 → 20.896 (−0.84) |

- History now costs ~2 MiB per draft position: the replay rows plus the conv window. It used to cost 145 MiB.
- Peak allocation during the 32k context sweep also drops by 0.558 GiB (20.728 → 20.170).
- Each extra slot (bs > 1) saves `ndt × 144 MiB` on this model.

**Correctness.**
- `correctness --strict` against a reference written with `EXL3_RECURRENT_REPLAY=0` from the same build
  (`--ref-dir`) passes. Prefill, decode and the verify segment (8 five-token verify windows, each committed with
  `rewind(0)`) are bit-exact, and the 3 greedy generations, including MTP with partial acceptance, are identical.
- Against the stored reference the result is the same as main after 14: verify KL 2.13e-3, PPL +0.85%. That comes
  from the int8 small-M verify, not from this change; the replay-off run gives identical numbers.
- e2e: all 36 generations (MTP 4/5/6 × 12 prompts × 512 tokens) are token-identical between on and off, with the
  same round counts (1867 / 1746 / 1679). Losslessness against plain greedy is therefore unchanged from main: 0/12
  fully identical at 512 tokens, with divergences only at near-ties (14).
- Kernel level (`bench.replay_test`, model-free): for every kernel family and window S = 1..8, the recording pass
  gives the same outputs as the history pass and leaves the state untouched.
  - Families: GDN 128×128 at bs 1 and 2 with slot remapping, KDA per-channel decay, generic GDN 64×64 and 64×128,
    and Mamba2.
  - For every accepted length n ≤ S, the replayed state equals both the stored history state and a plain in-place
    pass over n tokens, bit for bit, and other slots are untouched.
- The upstream `tests/test_gated_delta_rule.py` passes: 24 tests, run on cuda:0 because the test file hardcodes
  cuda:1. `tests/test_generator_checkpoint_intervals.py` passes with replay on and off.

## 1. Design
Old path (`GDNLayerState`, upstream):
- `recurrent_state[slot, max_history + 1, nv, dk, dv]`.
- The verify kernel (`save_history`) writes the state after every token into history slots 1..S−1 and the final state
  into slot 0: 720 MiB of writes per MTP4 verify on this model.
- `rewind(k)` copies slot `S−k` back to slot 0 (288 MiB moved) whenever a draft was rejected.

New path:
1. **Record (verify).** `gdn_record_kernel_128` / `gdn_record_kernel` (`exllamav3_ext/gdn_replay.cu`).
   - The kernel reads the slot's state once and keeps its column slice in registers across the window. It writes no
     state.
   - It computes the outputs exactly like the history kernel.
   - It copies each token's update inputs into a per-slot replay buffer `uint8 [num_slots, max_history + 1, row_bytes]`
     owned by `GDNLayerState`. The inputs are the raw post-conv k and v (bf16), the log decay g (fp32, per head; per
     k-channel for KDA) and beta (bf16).
   - Rows are 20,768 B on this model: k + v + g + beta. q is not needed, because the state update does not use it.
2. **Commit (replay).** `GDNState.rewind(num_rejected)` already runs after every verify; the generator calls
   `rewind(0)` on full acceptance, which the conv window needed already. It now launches `batched_state_replay`.
   - One launch per device and kernel geometry covers all layers. It applies the first `S − num_rejected` recorded
     tokens to the state in place: state read + write once, 288 MiB.
   - The conv window rollback is unchanged. It was already a 7.5 MiB window copy, 6.5 µs, in the same rewind.
3. **Bookkeeping.**
   - `advance_recurrent_states` sets `state.replay_len = S` after a history pass when the cache is in replay mode
     (`Cache.recurrent_replay`).
   - `rewind` consumes it.
   - `flush_replay()` (= `rewind(0)` if anything is pending) runs in `prepare_for_recurrence`, i.e. before any
     forward of a GDNState model, and in `stash()`. A caller that forgets the commit therefore still gets a
     consistent full-window state; with the old path the conv window would have gone stale.
   - `free()` / `reset()` drop a pending window.
   - TP: the pending length is passed through `mp_cache_recurrent_rewind`; the layer states carry `replay` in
     `tp_export`.
4. **Plumbing.**
   - `cuda_recurrent_gated_delta_rule(_gr)` / `cuda_recurrent_mamba2(_gr)` take an optional `replay` tensor:
     history + replay means record.
   - The BC graph paths (`BC_GatedDeltaNetSplit` incl. KDA, `BC_Mamba2`) pass it through. The captured graph patches
     the buffer pointer as a new site, `GP_gdn_rule_replay`, and snapshots the record mode with the other state
     geometry, so a mismatch falls back to eager.
   - The torch paths pass it through `gated_delta_rule_fn` and `Mamba2.forward`.

**Scope (keyed on the state class, not the model).** Every recurrent layer whose state is a `GDNLayerState` is
covered:
- `GatedDeltaNet`: Qwen3-Next, Qwen3.5/3.6/3.8, Qwen4-exp, OLMo-hybrid; and KDA mode in Kimi-Linear and GLM-5-next.
- `Mamba2`: Nemotron-H.
Kernel paths: the 128×128 kernels (GDN, KDA) and the generic kernel (other head dims up to 256, Mamba2).

Not touched:
- ShortConv (LFM2) has only a conv window. SWA layers keep a KV window. DSV4 has its own state. These keep their own
  rewind.

Mode selection:
- Replay is on whenever the cache has a recurrent history (`max_history > 0`, i.e. speculative decoding with any
  drafter: MTP, DFlash2, n-gram).
- It works for any draft length up to `max_history` and any batch size: per-slot rows, slot remapping, one replay
  launch per job's state, as with the old rewind.
- It is plain CUDA and not device-gated. The only device property used is the SM count, in the record kernel's grid
  heuristic.
- `EXL3_RECURRENT_REPLAY=0` restores the history states.

## 2. Bit-exactness
The record and replay bodies repeat the legacy kernels' arithmetic expression for expression:
- the q/k L2 norm uses the same warp-xor tree and the same 4-warp partials;
- the state dot product is summed in the same per-column order over the same `GDN_SUBK = 4` k-slices, then the slices
  are added in index order;
- the update is `state * g + k * v * beta`;
- the output partials are reduced the same way.

The state slice of a thread holds the same fp32 values that the history kernel re-reads from memory, so every
intermediate result is identical. The column split across CTAs (v_split) does not enter the per-column math, so the
record and replay kernels can use their own launch geometry. FMA contraction comes out the same; the kernel test
checks it at every window length.

## 3. Kernel cost (Qwen3.8 shape, 48 layers × 48 v-heads × 128×128; CUPTI kernel time per layer, back-to-back loop over the 48 layers; `bench.replay_test --timing` gives the CUDA-event totals)
| S (window) | history kernel | in-place (no history) | record v1 (v_split 4) | **record final** |
|---|---|---|---|---|
| 1 | 6.5 µs | 5.6 µs | 5.5 | 4.4 |
| 5 (MTP4) | 18.8 µs | 13.3 µs | 10.8 | **7.2** |
| 8 | 27.9 µs | 19.5 µs | 14.5 | 9.2 |
| bs 2, S=5 | 34.2 µs | 18.6 µs | 9.2 | 9.2 |

- **Commit:** replay of 48 layers is 197–205 µs for n = 1..5, about the same as the old rewind copy (182–196 µs).
  The replay is bandwidth-bound: 288 MiB at ~1.5 TB/s. The old copy ran only when a draft was rejected (40–100% of
  rounds); the replay runs every round. That is the +0.02 ms in the table above.
- **Record iterations:**
  1. A direct port with the state in registers: 10.8 µs at S=5.
  2. Preloading each chunk's inputs into shared memory, with the q/k norms of up to 4 tokens reduced in parallel and
     one barrier per token: no change. That ruled out per-token latency as the cost.
  3. The cause was occupancy. The kernel holds the state slice in registers (122 regs × 512 threads, one CTA per SM),
     so the legacy v_split = 4 at bs 1 gives 48 × 4 = 192 CTAs on 170 SMs, i.e. two waves.
     - v_split = 2: 96 CTAs, 7.2 µs.
     - v_split = 1: 7.5 µs.
     - Final rule: the largest split in {4, 2, 1} that keeps `bsz × nv × v_split ≤ SM count`. bs 2 uses split 1.
  - The preload structure stays: it is not slower and it shortens the replay.
- **Per verify:** 48 × (18.8 − 7.2) = −0.56 ms of kernel time. The profile measures −0.68 ms of verify busy,
  including DRAM write-back pressure on the next kernels.
- **Net per round** about −0.6 ms, i.e. −3.1% round wall at ctx 0. That matches the +3.5% e2e at MTP4.

## 4. Assessment vs 13 §4
- 13 estimated R1 at −0.5 ms/round (+2.5%) and −0.42 GiB. This implementation is closer to R1 than R2: the verify is
  read-only and the commit is a separate replay.
- It also drops the second state copy R1 needed (no ping-pong), so it reaches R2's VRAM: −0.56 GiB at MTP4.
- Measured: +3.5% e2e, −0.56 GiB.
- R2 (folding the replay into the next verify) would save another ~0.1 ms of state read plus the ~0.17 ms idle gap
  before the rewind. It would need every state consumer (plain decode, prefill chunks, checkpoint stash) to apply a
  pending replay first. Not done.

## 5. Files
- `exllamav3_ext/gdn_replay.cu` (new): record / replay kernels, row layout, `batched_state_replay`.
- `gdn.cu`, `gdn.cuh`, `graph.cuh`, `bindings.cpp`, `libtorch/gated_delta_net.{h,cpp}`, `gated_delta_net_bc.h`:
  replay argument and graph patch site.
- `modules/gated_delta_net.py`: `GDNLayerState` replay mode, `GDNState.replay_len` / `flush_replay`, rewind jobs.
- `mamba2.py`, `gated_delta_net_fn/gated_delta_rule.py`: pass the buffer.
- `cache/cache.py`: `Cache.recurrent_replay`.
- `cache/recurrent_util.py`: pending length and flush hook.
- Bench:
  - `bench/replay_test.py` (kernel bit-exactness, `--timing`);
  - `bench/replay_e2e.sh` (this batch);
  - `bench/spec.py` (history accounting in replay mode, `vram.recurrent_replay`).
- Results:
  - `results/spec/20261005T025440Z_replay-on.json`, `..._030012Z_replay-off.json`;
  - `results/spec/20261005T0305*–0308*_replay-ctx32k-*.json`;
  - `results/spec/20261005T0309*_replay-vram{4,5,6}-*.json`;
  - `results/profiles/20261005T025353Z_replay-prof-on.json`, `..._025417Z_replay-prof-off.json`;
  - `results/ab/20261005_replay_fwd.jsonl`;
  - `results/correctness/20261004T225500Z_replay-vs-off.json`.

## 6. Next
- MTP5 becomes the production candidate (+0.5% over MTP4, same VRAM). The margin is small; re-check after the
  draft-side items (13 #2, #4), which make extra positions cheaper still.
- Raising the small-M GEMV cap to m = 7 would let MTP6 compete.
- R2 (fused deferred replay) is the remaining replay-side gain, ~0.25 ms per round.
