# 09 — Update to upstream exllamav3 v1.5.4

Scope: re-vendor upstream v1.5.4 (`16a4979`, 86 commits after v1.5.3 `d3739fd`) and re-apply our optimizations on
top. Branch `rebase-1.5.4`.

## Approach
- `5682512 vendor: exllamav3 v1.5.4 (16a4979)` replaces `exllamav3/` with the pristine upstream tree. Its tree
  hash equals upstream `v1.5.4^{tree}` (`f8956e46`). The old vendor commit `4bb8403` likewise equals `v1.5.3^{tree}`.
- Our 17 commits that touch `exllamav3/` were exported with `git format-patch 4bb8403..main -- exllamav3/` and
  replayed with `git am -3`, so each keeps its message, author and date. Two of them were dropped because together
  they cancel out: `cebe1e9` (a docs commit that accidentally set `SQ_ROWS_MAX` to 160) and `d9ee3f7` (which restored
  512).
- From now on, `git diff 5682512 -- exllamav3/` shows exactly our delta against v1.5.4. That delta is textually
  identical to the old `git diff 4bb8403 main -- exllamav3/` (checked by diffing the two diffs), apart from the one
  conflict below.

## Conflicts
- **Textual, one:** `modules/mlp.py`, in commit `fbfd2e0` (SwiGLU in the TMA GEMM epilogue). Upstream added a
  calibration hook: when `params` contains `capture_sens`, it calls `capture_out_sensitivity(...)`, which needs
  the unfused `g` and `u`. Resolution: the fused path is skipped when `"capture_sens"` is in `params`, and the hook
  runs inside the unfused fallback. Inference never sets `capture_sens`, so inference behavior is unchanged.
- **Semantic, reviewed, no action needed:**
  - `exl3_gemv_int8.cu`: upstream's missing `_chk` flag fix merges cleanly.
  - `activation.cu`: the new `act_mul_check` asserts don't affect our PDL triggers in `activation_kernels.cuh`.
  - `bc_attn.py`: Triton pointers are now compiled with 16-byte divisibility, plus a `block_table` alignment
    assert. Our qattn decode hook sits beside this code and is unaffected.
  - `triton_paged.py`: the sliding-window split change only touches the Triton fallback.
  - `reduction.cuh`: added `__syncthreads`.
  - `q_cache_kernels.cuh`: sliding-window off-by-one fix. Our kernels don't use windows.
  - `linear.py`: codebook markers now come from the loader. `epi_inner` is unchanged.
- No kept change became obsolete. Upstream did not touch `quant/exl3.py`, `norm.cu`, `reconstruct.cu`, the hgemm
  files or any of our new files.

## Validation (RTX 5090, 475 W)
- **Correctness against the old reference (all our switches on):** prefill, decode and verify logits are bit-exact,
  and both MTP greedy generations are identical. The plain (non-MTP) `code` generation differs at token 16. This is
  upstream drift, not a rebase error:
  - **Upstream changed prompt ingestion.** The generator runs the prompt (77 tokens) as one forward with M = 76.
    That is below `AUTO_RECONSTRUCT_THRESHOLD` (144), so it goes through the EXL3 GEMM. Upstream `3bbc777` added
    32-, 48- and 64-row GEMM tiles and re-bucketed the coop autotune key for M > 16, which changes this path.
  - **Measured with `m77.py`** (prompt-length forward, logits A/B): pristine v1.5.3 against pristine v1.5.4 at
    M = 76 / 73 / 127 is not bit-exact. Top-1 agreement is 0.987 / 0.986 / 1.000, and KL is 4.3e-4 / 4.5e-4 /
    1.9e-4. At M = 16 and M = 512 the two are bit-exact.
  - **Our tree with every switch off equals pristine v1.5.4 at M = 76 / 73 / 127** (bit-exact).
  - **Why only one generation flipped:** the plain trajectory has a near-tie at token 16, and the small upstream
    change in the prompt's KV entries is enough to flip it.
- **Reference regenerated** for v1.5.4. The old one is in `results/reference/pre154/`, together with the old
  autotune seed. The seed `results/reference/coop_autotune_v1.bin` now equals the live `/cache` tune file, which
  includes the tuned new M buckets. Afterwards, `correctness --strict` passes.
- **Disable switches:** with `EXL3_GEMV_PDL=0 EXL3_HGEMM_TMA=0 EXL3_PREFILL_EPI=0 EXL3_PREFILL_INT8=0
  EXL3_QATTN_DECODE=0 EXL3_QATTN_PREFILL=0 EXL3_GNORM_ROWS=1`, our tree passes `--strict` against a reference
  produced by pristine v1.5.4: all logits bit-exact and all three generations identical. Our delta is fully
  switchable back to upstream.
- **Pristine v1.5.3 against pristine v1.5.4, upstream-only drift:** the Triton decode path drifts as well (decode KL
  2.6e-3, verify 4.0e-4; prefill at M = 512 bit-exact). The likely cause is the `:16` pointer specialization in
  `bc_attn`. It does not affect our default path, because qattn decode replaces those Triton kernels on sm_120.
- **Quick suite** (`results/20261004T124031Z_rebase154.json`): compared with `baseline_int8.json` (recorded before
  08), and with the last pre-rebase run (`20261004T020118Z_qattn_full.json`, a full suite):

  | metric | baseline_int8 | qattn_full (pre-rebase) | rebase154 |
  |---|---|---|---|
  | prefill 2k / 8k / 32k | 6,560 / 6,213 / 5,222 | 6,665 / 6,335 / 5,334 | 6,854 / 6,533 / 5,512 |
  | decode bs1 ctx0 / 4k / 32k | 75.84 / 74.17 / 68.58 | 76.41 / 75.78 / 72.36 | 76.36 / 75.68 / 72.33 |
  | S=5 verify @32k | 51.03 | 59.62 | 59.69 |
  | MTP e2e | 151.5 | 155.2 | 155.3 |
  | MTP TTFT code / prose / reasoning (ms) | 66.3 / 66.3 / 100.9 | 66.6 / 66.6 / 101.0 | 64.2 / 64.3 / **67.7** |

  - **Decode, verify and MTP e2e** are the same as before the rebase.
  - **MTP greedy outputs** match the baseline and the acceptance rates are identical.
  - **Prefill** is +3% over the single pre-rebase full run. That is within the thermal drift band and comes from
    a cold start (35 °C), so treat it as neutral until a paired A/B run.
  - **Reasoning prompt TTFT dropped 33%** (128 tokens, M = 127). This is upstream's multi-row EXL3 GEMM tiles.
    The 64-row tile reads and decodes each weight once for 64 rows instead of once per 16 rows. The shorter
    prompts (M = 73–76) gain about 3%.

## What v1.5.4 changes upstream (relevant parts)
- **DFlash / DFlash2:** v1.5.3 already contained full DFlash and DFlash2 support: `architecture/dflash.py`,
  `dflash2.py`, `dflash_laguna.py`, `modules/arch_specific/dflash2.py`, `exllamav3_ext/dflash2.cu` and
  `eval/spec_decode.py`. v1.5.4 only adds a fix: `5752795` (*DFlash2: account for striding in walk_block() when
  bsz>1*) makes `DFlash2Selector.walk_block` take `.contiguous()` of the generator's strided `state[:, 1:]` view,
  with a new test. So the DFlash2 work (queue item 2) didn't need this update. It now builds on v1.5.4 anyway.
- **MTP / generator:**
  - Requeue a drafting job on a page boundary (`112bdfb`, PR #424, plus follow-up `52cb858`, which expands the
    cache allocation by up to one page instead of shrinking the requeue window).
  - Fix an MTP edge case where a page hash was skipped when prompt length % PAGE_SIZE == 1 (`8583d65`).
  - Defer page hashing across text boundaries.
  - Clone the rewind state.
  - Keep the logit mask in step with the active filters.
  - Don't drop previous `rq_new_tokens` on a second requeue.
  - New `Job.set_sampler / set_filters / set_banned_strings` for changes mid-generation (`402cd17`).
  - `model.prefetch_tokens()` hooks for the n-gram / trellis embedding prefetch.
- **Cache:**
  - `HostPool` for GDN/PLE checkpoint stashes, replacing `.cpu()` so host RAM is returned (`2dffb5b`).
    `Generator` releases it after pruning.
  - `Cache.num_recurrent_layers` fix.
  - DSA staged-pool cap.
  - QCache off-by-one for unaligned sliding-window geometries.
- **Kernels:**
  - EXL3 GEMM 32-, 48- and 64-row tiles for batched decode and short prefill, with per-tile-height autotune
    buckets (`3bbc777`, PR #433). This changes numerics for 17 ≤ M ≤ 144 (see above).
  - `bc_attn` decode split/combine kernels compiled with 16-byte pointer divisibility.
  - Triton paged decode splits the sliding window instead of the whole sequence (#421).
  - `__syncthreads` fixes in reductions and RoPE.
  - `act_mul` input asserts.
  - TP all-reduce, gather and broadcast race fixes.
- **Other:**
  - Trellis-quantized token embedding with disk streaming (#410).
  - Loader speedups.
  - Transformers 5 integration.
  - Quantizer changes: per-tensor Hessian factoring with channel scales, auto out-scales by default.
  - CPU MoE offload memory bounds.
  - MiMo, GLM and Gemma template fixes.
  - Plus about 20 latent-bug fixes.
- **Runtime:** none of the changes needs a new dependency. The JIT build works unchanged; a full rebuild plus the first
  correctness run took about 4 minutes in the container.
