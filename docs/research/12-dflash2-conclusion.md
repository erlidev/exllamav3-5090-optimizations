# 12 — DFlash2: conclusion (closed 2026-10-04)

**Decision (user, 2026-10-04): DFlash2 work is closed and the focus goes back to optimizing MTP.** DFlash2 stays usable as upstream ships it (v1.5.4). We are not investing in it further.

## Findings (details in 10 and 11)
- **Speed vs MTP4:**
  - Best config is the 5.0 bpw draft with draft length 7: 184 tok/s against MTP4's 163, +13% on short prompts.
  - At 8k / 32k / 128k it runs 140 / 126 / 115 tok/s against MTP4's 141.5 / 134 / 119, so the gain is gone or slightly negative.
- **Acceptance limits the gain.** Rounds take about the same time for both: ~20.3 ms for DFlash2 (tau 3.74) and ~20.2 ms for MTP4 (tau 3.29), because the target verify pass dominates. So the best DFlash2 can do is about tau_dflash / tau_mtp ≈ 1.14× at short context, even with a free draft.
- **Swift-1.5 hurts acceptance.** z-lab's ~1.3× needs their tau of 4.1–5.5, measured on base Qwen. On the Swift-1.5 finetune tau is about 3.7. Getting it back would mean retraining the draft for this one model, which the user rules out.
- **VRAM:**
  - On top of the plain model, DFlash2 takes 3.89 GiB against MTP4's 1.09: draft weights 1.35, draft KV 1.56, target recurrent-state history 0.99.
  - It never grows with context, because both caches are allocated up front.
  - With every planned fix (windowed draft KV, recurrent-state replay) it would still be about 1.5 GiB against about 0.65 GiB for MTP.
- **Quantizing the draft:** 8, 6 and 5 bpw lose about 2% acceptance against bf16 and can't be told apart; 4 bpw loses about 3%.
- **Losslessness:** apart from near-tie batch numerics, output matches plain greedy decoding.

## Not built
- Phase B: a windowed draft-KV ring plus an LRU cache of draft windows keyed by prefix hashes. The design is in HANDOFF history and 10. It was stopped before any code was written.

## Carried over to MTP (applies to any hybrid-recurrent model)
- Recurrent-state replay instead of keeping one state per draft position. Saves about 0.45 GiB for MTP4.
- Spec-decode throughput at long context: MTP4 also drops, from 163 to 119 tok/s at 128k.

## Leftovers
- Draft weights are on the host in `/opt/models/exl3opt`.
- The `exl3opt-drafts` container is still running and idle.
- The bench spec mode (`bench/spec.py`) supports both MTP and DFlash2.
