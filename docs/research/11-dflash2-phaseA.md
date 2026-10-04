# 11 — DFlash2 Phase A: draft quantization, draft length, VRAM, vs MTP

Phase A of HANDOFF item 2. The question: which draft quantization keeps acceptance, which draft length is fastest,
and what DFlash2 costs in VRAM compared with MTP. The windowed draft-KV ring (Phase B) is **not** implemented here.
The stock draft KV cost is measured instead.

## Setup
- **Draft:** `z-lab/Qwen3.8-27B-DFlash2` (revision `50307d4`, public and not gated, 3.85 GB bf16, sha256 checked against the LFS oid). It is stored on the host in `/opt/models/exl3opt/Qwen3.8-27B-DFlash2`.
- **Conversions:** our `convert.py -b 4.0/5.0/6.0/8.0`, uncalibrated (`uncalibrated_quantize`), about 1 min each, written to `/opt/models/exl3opt/Qwen3.8-27B-DFlash2-exl3-<b>bpw`.
  - Upstream's module split is kept. Selector codebooks, conv `base_kernel`s and norms stay bf16.
  - The `fc`, attention/MLP and conv `kernel_projection` Linears are quantized.
  - Sizes on disk: 1.1, 1.3, 1.5 and 2.0 GB.
- **Container:** `/models` is read-only and the bench stack has no drafts mount yet. The runs used a sibling container `exl3opt-drafts`, which has the same image, workspace and `/cache` volume plus `/opt/models/exl3opt:/drafts`; select it with `EXL3OPT_ROLE=drafts scripts/dexec.sh`. `compose.komodo.yml` now declares the `/drafts` mount (`EXL3OPT_DRAFTS`), which takes effect on the next redeploy.
- **Harness:** new `python -m bench spec` (docs/BENCHMARK.md). The sweep script is `bench/spec_sweep.sh`.
  - Production cache: 153,600 tokens, 8-bit K/V, chunk 2048, 1 recurrent slot.
  - 12 chat prompts × 512 greedy tokens, 3 timing reps, a fresh Generator per generation.
  - tau and acceptance come from the generator's per-round draft stats.
- **GPU:** idle at 475 W, nothing else running. The sweep, the cross-process repeats (`rep2-*`) and the context runs all completed.
- **Definitions:**
  - **tau** is the mean number of tokens per verify round (accepted + 1).
  - **accept** is accepted / drafted.
  - **Draft-side VRAM** is torch-allocated memory at rest minus the plain run's (19.11 GiB). It includes the target's extra recurrent-state history. Rows measured with a larger history are corrected to history = ndt.
- **Noise:** the cross-process repeats reproduce e2e within 0.0–0.6% (MTP4 162.9/163.5, MTP5 164.2/165.1, DFlash 5 bpw ndt7 184.1/184.3, 4 bpw 184.3/184.4, 8 bpw 182.5/182.5). The spread within a run is ≤0.1% for static draft lengths and 1–3% for `dyn7`.

## 1. End to end, short-context prompt set (12 prompts x 512 tokens)
Draft-length sweep at ndt 4, 5, 6, 7 and dyn7. Plain greedy (no draft) runs at 75.1 tok/s. The full per-config table is in `results/spec/*.json` (`python -m bench spec-table`).

| config | e2e tok/s (run / repeat) | vs MTP4 | tau | accept | draft W GiB | draft KV GiB | rec. history GiB | draft-side total GiB |
|---|---|---|---|---|---|---|---|---|
| MTP 3 | 157.1 | -3.5% | 2.990 | 0.663 | 0.31 (0.18 net) | 0.31 | 0.42 | 0.96 |
| **MTP 4 (production)** | 162.9 / 163.5 | — | 3.291 | 0.573 | 0.31 (0.18 net) | 0.31 | 0.57 | **1.09** |
| MTP 5 (best MTP) | 164.2 / 165.1 | +0.8% | 3.501 | 0.500 | 0.31 | 0.31 | 0.71 | 1.24 |
| MTP 6 | 162.7 | -0.1% | 3.651 | 0.442 | 0.31 | 0.31 | 0.85 | 1.38 |
| DFlash2 bf16, 7 | 178.9 | +9.8% | 3.826 | 0.404 | 3.62 | 1.56 | 0.99 | 6.16 |
| DFlash2 8.0 bpw, 7 | 182.5 / 182.5 | +12.0% | 3.744 | 0.392 | 1.93 | 1.56 | 0.99 | 4.48 |
| DFlash2 6.0 bpw, 7 | 183.3 | +12.5% | 3.724 | 0.389 | 1.52 | 1.56 | 0.99 | 4.06 |
| **DFlash2 5.0 bpw, 7** | **184.1 / 184.3** | **+13.0%** | 3.735 | 0.391 | 1.35 | 1.56 | 0.99 | **3.89** |
| DFlash2 4.0 bpw, 7 | 184.3 / 184.4 | +13.1% | 3.697 | 0.385 | 1.18 | 1.56 | 0.99 | 3.72 |
| DFlash2 5.0 bpw, 6 | 182.6 | +12.1% | 3.642 | 0.440 | 1.35 | 1.56 | 0.85 | 3.75 |
| DFlash2 5.0 bpw, 5 | 176.3 | +8.2% | 3.454 | 0.491 | 1.35 | 1.56 | 0.71 | 3.61 |
| DFlash2 5.0 bpw, 4 | 167.9 | +3.1% | 3.230 | 0.558 | 1.35 | 1.56 | 0.57 | 3.47 |
| DFlash2 5.0 bpw, dyn7 | 183.1 / 183.6 | +12.4% | 3.852 | 0.469 | 1.35 | 1.56 | 0.99 | 3.89 |

- **Draft length:** for every DFlash2 quant the order is ndt 7 > 6 > 5 > 4.
  - bf16 reaches +9.8 / +7.5 / +3.2 / -0.5%.
  - The quants are 2–4 points better at every length.
  - Dynamic draft (`dyn7`, confidence 0.4, calibrator kept across generations) is never better than static 7. It is -0.5% at 5 bpw and -4 to -6% at bf16, 8, 6 and 4 bpw, with 1–3% within-run spread. It truncates windows (accept rises to about 0.47), but the DFlash block costs the same at any length, and shorter verify windows save little.
- **Quantization vs acceptance:** paired per-prompt tau difference against bf16 at ndt 7 (mean ± sem over 12 prompts):

  | quant | Δtau vs bf16 | relative |
  |---|---|---|
  | 8.0 bpw | -0.069 ± 0.028 | -1.6% |
  | 6.0 bpw | -0.089 ± 0.028 | -2.1% |
  | 5.0 bpw | -0.083 ± 0.033 | -2.0% |
  | 4.0 bpw | -0.126 ± 0.030 | -3.0% |

  - 8, 6 and 5 bpw are indistinguishable from each other (8 vs 5: +0.014 ± 0.022).
  - 4 bpw is the only one with a further measurable drop (4 vs 5: -0.043 ± 0.029, 11 of 12 prompts below bf16).
  - All quants lose about 2% against bf16, probably from the quantized `fc`/projection path; even 8 bpw does.
  - The smaller draft forward more than pays for that: bf16 is the slowest DFlash2 variant e2e.
- **DFlash2 vs MTP at equal length:** at ndt 4 their tau is equal (3.23 vs 3.29, paired Δ -0.02 ± 0.08).
  - DFlash2's first-position acceptance is lower than MTP's: P(≥1 accepted) is 0.76–0.78 vs 0.84.
  - DFlash2 wins on the tail. Its whole block of 8 costs one cheap draft forward, while MTP pays a forward per token. MTP flattens out at 5 (tau 3.50 → 3.65 from 5 to 6, e2e lower at 6).
  - Per prompt, DFlash2 5 bpw/7 runs at 0.81–1.43× MTP4 decode speed:
    - best on structured output and code: json 6.48 vs 4.53 tau, code_lru 5.89 vs 4.10, logic 4.92 vs 3.48;
    - worse on translation (2.44 vs 3.01) and code refactoring (3.08 vs 3.05, but more verify cost).
- **Acceptance vs z-lab's numbers:** z-lab reports a mean acceptance length of 4.10–5.46 on base Qwen3.8 (H200), against MTP7's 3.74–5.02. On the Swift-1.5 finetune with our prompt mix, DFlash2 bf16 reaches tau 3.83 (block 8) and MTP 3.29–3.65.
  - Both are lower than z-lab's numbers, and DFlash2's lead over MTP is smaller: +13% e2e instead of about 1.3×.
  - We did not measure the base model, so the finetune and the prompt mix cannot be separated.

## 2. Context depth: VRAM and speed (production cache, 153,600 tokens)
VRAM (GiB, torch allocated) for MTP4 (history 4) and DFlash2 5 bpw/7 (history 7), against the plain target:

| | at rest | peak @0 | peak @8k | peak @32k | peak @128k | device used @128k |
|---|---|---|---|---|---|---|
| plain (no draft) | 19.11 | 19.14 | 19.64 | 19.64 | 19.64 | 20.50 |
| MTP 4 | 20.20 (+1.09) | 20.22 | 20.73 (+1.09) | 20.73 | 20.73 (+1.09) | 21.60 (+1.10) |
| DFlash2 5.0 bpw, 7 | 23.01 (+3.89) | 23.03 | 23.65 (+4.01) | 23.65 | 23.65 (+4.01) | 24.54 (+4.04) |
| DFlash2 4.0 bpw, 7 | 22.84 (+3.72) | 22.86 | 23.47 | 23.47 | 23.47 (+3.83) | 24.35 |
| DFlash2 bf16, 7 | 25.28 (+6.16) | 25.30 | 25.89 | 25.90 | 25.90 (+6.26) | 26.76 |

- **No VRAM growth with context in any configuration.** Both draft caches are preallocated at the full 153,600 tokens, so the cost is paid up front. The peak is reached at the first 2048-token prefill chunk and is flat from 8k to 128k.
  - DFlash2 adds about 0.1 GiB more prefill transient than MTP: the 5 exported target hidden-state taps per chunk.
- bf16 plus the production cache fits: 26.8 GiB device used at 128k.
- **Breakdown of DFlash2 5 bpw/7 (+3.89 GiB at rest):**
  - weights 1.35 (about 0.24 of which is bf16 selector codebooks);
  - stock draft KV 1.56 (10,880 B/token × 153,600);
  - target recurrent history 0.99, versus 0.57 at MTP4. The GDN state slots cost about 145 MiB per draft-length step per slot, an often-missed cost of long drafts on this hybrid target.
- **MTP4 (+1.09):** 0.31 weights loaded, 0.18 net (about 0.13 GiB is tensors the target load then reuses), plus 0.31 KV and 0.57 history.
- **Projected Phase B (ring of about 25 MiB):** DFlash2 5 bpw/7 would cost about 2.36 GiB, +1.27 over MTP4. ndt 5 would save another 0.28 GiB but gives up about 4 points of e2e.
- **Note for deployment:** `model_init` sizes the recurrent history as max(draft default = 7, ndt), so a DFlash2 run at ndt < 7 still allocates history 7 unless the loader passes it explicitly.

Decode speed at depth (tok/s; 4 long-context instructions at 8k/32k and 2 at 128k, 384 tokens each, pooled):

| | 8k | 32k | 128k | tau 8k / 32k / 128k |
|---|---|---|---|---|
| MTP 4 | 141.5 | 134.1 | 119.1 | 2.81 / 2.75 / 2.77 |
| MTP 5 | 142.7 | 129.9 | 103.4 | 2.98 / 2.87 / 2.88 |
| DFlash2 5.0 bpw, 7 | 139.9 | 126.2 | 115.3 | 2.80 / 2.64 / 3.00 |
| DFlash2 5.0 bpw, 5 | 142.8 | 128.4 | 114.3 | 2.77 / 2.61 / 2.89 |

- **At 8k–128k the DFlash2 advantage disappears.** Acceptance on long-document tasks drops to tau 2.6–3.0 for both drafts. DFlash2 also gains nothing from its draft attending over only a 2048-token window of draft KV. Its 8-row verify window costs more than MTP's 5 rows at depth.
- Within the spread of these 2–4 prompts (per-prompt speeds vary ±20%), DFlash2 is at par with MTP4 at 8k and 128k and about 6% behind at 32k.
- The single-prompt context runs (`ctx-*`) agree: -6% at 8k, ±0 at 32k, -6% at 128k. These numbers are noisier than §1 and should be read as "no gain at long context", not as a precise delta.

## 3. Losslessness
Plain greedy tokens and top-2 probabilities come from the `--draft none` run. Each spec run is compared against them per prompt (512 tokens).
- **MTP (control):** 0–2 of 12 prompts are identical over 512 tokens. At every divergence the speculative run took the plain run's **second** choice, with a top-2 probability gap ≤ 0.043. These are near-ties flipped by verify-shape numerics: k+1-row forwards versus 1-row decode.
- **DFlash2:** every configuration behaves the same way.
  - 0–3 of 12 identical, all divergences on plain's second choice, maximum gap 0.043.
  - The divergence positions are mostly the same ones MTP hits (code@6, summarize@21, travel@28, ...).
  - The DFlash2 quants at ndt 7 produce token-identical output to each other on 9–11 of 12 prompts. They share the verify shape, and the draft only changes how many tokens are accepted, never which ones.
- Verdict: lossless modulo the known batch-shape numerics. No divergence at a non-tied position.

## Recommendation
- **Draft: EXL3 5.0 bpw, static `num_draft_tokens = 7` (full block), no dynamic draft.**
  - +13.0% e2e over production MTP4 (184.2 vs 163.2 tok/s, repeat-averaged) and +12% over MTP's best length (MTP5) on short chat prompts.
  - Acceptance is equal to 6 and 8 bpw.
  - 4.0 bpw is as fast today but shows a measurable acceptance loss (-1% tau vs 5 bpw, -3% vs bf16) for only 0.17 GiB saved. That conflicts with "don't quantize so hard that acceptance drops".
  - bf16 is slower and costs 2.3 GiB more.
- **VRAM, honestly:** DFlash2 5 bpw/7 costs +3.89 GiB, against MTP4's +1.09 GiB, a 2.8 GiB gap. Neither grows with context.
  - Phase B (ring) would close about 1.5 GiB of that gap, leaving +1.27 GiB over MTP4. Weights (1.35) and the longer recurrent history (+0.42) remain.
  - It cannot match MTP, as 10 predicted.
- **Speed caveat:** the gain is a short-context gain. At 8k–128k DFlash2 is at par with MTP4 or slightly behind (§2).
  - If production traffic is mostly long-context (RAG, long chats), DFlash2 buys little for 2.8 GiB (1.3 GiB after Phase B).
  - This is a user decision to take before Phase B.

## Problems / notes
- Swift-1.5 acceptance is well below z-lab's base-model numbers (tau 3.7–3.8 against their 4.1–5.5). See §1.
- `dyn7` is noisy and not better: the per-Generator calibrator needs a burn-in, and the DFlash2 block cost is fixed.
- The bench stack needs a redeploy with the new `/drafts` mount. Until then use the `exl3opt-drafts` sibling container, which is left running and idle with no GPU memory.
- Results: `results/spec/` holds the plain run, the MTP sweep, five DFlash2 sweeps, the `rep2-*` repeats, the `ctx-*` single-prompt context runs and the `lctx-*` 4/2-prompt long-context runs.
