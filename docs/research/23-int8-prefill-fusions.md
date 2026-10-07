# 23 — Elementwise fusions on the INT8 prefill path (HANDOFF 7a.3)

**Result.** Four fusions, all bit-identical, sm_12x INT8 prefill path only, each with its own switch. All are on by
default:

| fusion (`EXL3_FUSE_<NAME>=0` disables it; `EXL3_PF_FUSE=0` disables all) | what it removes | paired gain 8k / 32k |
|---|---|---|
| `SWIGLU_Q8`: the gate/up SwiGLU GEMM epilogue emits down_proj's INT8 operand | down_proj's activation quant (60 µs per layer) and the fp16 `silu(g)·u` round trip (71 MB written, then read) | +0.8% / +0.4% |
| `NORM_Q8`: the pre-sublayer RMSNorm also emits the sublayer's INT8 input operand(s) | gate/up, attention q/k/v and GDN qkv + z activation quants (16–36 µs per sublayer) | +0.5% / +0.5% |
| `GNORM_Q8`: the GDN gated output norm emits out_proj's INT8 operand | out_proj's quant and the fp16 norm output (20 µs per GDN layer) | +0.8% / +0.7% |
| `RESID_EPI`: the MLP residual add in down_proj's GEMM epilogue (with an L2 prefetch of the residual tile) | the fp32 `x += mlp(x)` kernel (47 µs per layer) | +1.1% / +1.0% |
| **all four vs `EXL3_PF_FUSE=0`** | 349 of 1,949 kernels per chunk | **+2.9% / +2.6%** |

**Final paired A/B (int8-row q default of b674104), all four vs off: +2.1% 2k / +2.1% 8k / +1.9% 32k / +1.3% 128k** (median of 6 rounds in both orders, §4). Peak VRAM +0.02 GB.

`correctness --strict` passes (bit-exact). Long-chunk logits (16k context, a 2048-token INT8 tail) are bit-identical
with all fusions on, each one off, and all off. The INT8 expectation check (`chunk_numerics --int8-ab`) passes.
The quick suite with fusions on vs off shows decode, S=5 verify and MTP neutral, with identical greedy outputs.
Measured gains per fusion are leave-one-out (all on vs that one off, 3 rounds; `SWIGLU_Q8` was measured first, on
its own). They add up to the total (sum 3.2% / 2.6% vs 2.9% / 2.6% measured).

The nominal saving is 11.4 ms per 2048-token chunk. About half of it is realized: the GEMMs that absorb the work run
4.7 ms longer, partly through their epilogues (quant +2.5 ms on gate/up, residual +0.8 ms on down) and partly through
the power cap's clock (§3).

## 1. Profile before (measure first)

nsys with NVTX attribution (`bench/opbreak.py capture` + `bench/nsys_ops.py`), one layer-major group of 4 chunks at
context 0 (cold, as in the 2k bench) and 4 steady-state chunks past 40k (8 captured, first group dropped). Same
build with `EXL3_PF_FUSE=0` / default, int8-row q default; `results/r23/nsys/ops_{off,on}_p{0,32768}.{json,txt}`
(the first baseline, before b674104, is `ops_base_*`).

| ms per chunk (all 64 layers) | ctx 0: before → after | 40–48k: before → after |
|---|---|---|
| RMSNorm (input + post-attention; after: incl. the quant) | 6.48 → 8.14 | 6.54 → 8.26 |
| activation quant: down_proj | 3.88 → 0 | 3.94 → 0 |
| activation quant: gate/up, GDN qkv, GDN z, GDN out_proj, attn q/k/v | 4.32 → 0 | 4.36 → 0 |
| activation quant: attn o_proj (not fused) | 0.29 → 0.29 | 0.29 → 0.29 |
| residual add (MLP) | 2.98 → 0 | 2.97 → 0 |
| GDN gated norm (after: incl. out_proj quant) | 1.93 → 1.86 | 1.96 → 1.87 |
| gate/up SwiGLU GEMM (after: + down quant epilogue) | 98.6 → 101.3 | 100.5 → 103.0 |
| down_proj GEMM (after: + residual epilogue) | 48.9 → 49.9 | 50.0 → 50.7 |
| other GEMMs (clock) | 64.0 → 64.5 | 64.5 → 65.0 |
| span per chunk | **281.8 → 276.6 (−1.9%)** | **434.6 → 429.1 (−1.3%)** |
| kernels per chunk | 1,949 → 1,600 | 1,949 → 1,600 |

The remaining standalone elementwise work per chunk (not fused, §5): GDN conv1d 3.2 ms, GDN gating / copies 1.7 ms,
GDN a/b fp16 projections 1.6 ms, attention RoPE + q/k norm 1.1 ms, deinterleave of the q/gate projection + sigmoid
gate 1.0 ms, split merge 0.7 ms, o_proj quant 0.3 ms.

Two observations shaped the work:
- **The norms are DRAM-bound on the fp32 residual stream.** With layer-major groups (17) a chunk's residual (42 MB) is
  cold when the next block reads it. A norm reads 42 MB and writes a 21 MB fp16 output, and the post-attention norm
  also reads the 42 MB attention output and writes the residual back. The norm kernel (one 1,024-thread block per row,
  one block per SM) is close to DRAM speed when cold (39.8 µs for 63 MB). A fused quant therefore costs almost
  nothing in the norm, and the gain is the quant kernel's reads and its launch.
- **The SwiGLU tile already holds whole 128-K blocks of down_proj's input.** The single-A gate/up tile (20) is
  128 rows × 128 output columns, which is exactly one per-128-K quantization block of the next GEMM. The epilogue can
  quantize it without any cross-CTA exchange.

## 2. Implementation

**One quantizer definition.** `exllamav3_ext/int8_act_quant.cuh`: `int8_quant_block128()` is the per-(row, 128-K block)
warp routine that `quant_act_kernel` used inline (x·suh in fp32, 128-point Hadamard as 2 in-register stages plus 5
shuffle stages, absmax, round). The standalone quantizers and every fused producer now call it. A producer only has
to reproduce the fp16 values the unfused path would have written, in the same lane layout (lane l holds elements
4l..4l+3 of the block). Then the INT8 operand and the block scale are bit-identical.

**`SWIGLU_Q8`** (`igemm_tma.cu`, `igemm_grp_swiglu_q`). This only applies on the 128 × 256 tilings (BN/2 = 128 output
columns). After the main loop, the CTA stages `z = swiglu_pair(half(g), half(u))` as fp16 in the idle stage ring. The
row pitch is 136 halves, so the fragment stores hit 32 distinct banks. Then each warp quantizes 16 rows in down's
basis and writes `xq` (int8) and the block scale (fragment-ordered layout). Down then runs on that operand
(`LinearEXL3.forward_int8_q`). `GatedMLP._swiglu_down_q8` takes this path when gate, up and down are all INT8-eligible
and the shared-quant SwiGLU path applies (20). Otherwise everything is unchanged. Back-to-back microbench (random
data, M = 2048, power-capped): plain SwiGLU GEMM 1,544 µs, + quant kernel 1,599 µs, fused 1,563 µs.

**`NORM_Q8`** (`norm.cu` `rms_norm_q8`, `RMSNorm.forward_q8`, `TransformerBlock._pre_norm`). The kernel uses
`rms_norm_kernel`'s launch shape and arithmetic: one block per row, the same thread → float4 column mapping, the same
per-thread accumulation order and block reduction. Plain and residual-in (`r += x`) modes are supported, with fp32 /
fp16 input and fp16 / bf16 weight. It keeps each thread's (at most two) columns in registers instead of re-reading
them; the values are identical. The 32 lanes of a warp own exactly one 128-K block, so each warp quantizes from the
fp16-rounded output for 1–4 bases. The fp16 output is still written (GDN's a/b projections read it), but the kernel
can skip it.

**Which bases to emit is learned, not predicted.** The block wraps the sublayer call in
`exl3_int8.prequant_scope(PreQuant(y, ops))`. Every INT8 activation quantization site (`LinearEXL3._int8_act`, the
shared and exact grouped paths) first looks up an operand for its own basis. The lookup matches on the same storage
and shape as y. A miss quantizes y as before, since y is always written. After the call, the block stores the bases
that were used or missed per (sublayer, row count) and emits exactly those next time. This gives:
- MLP: the gate basis (shared SwiGLU operand);
- attention: the q basis (shared q/k/v operand);
- GDN: qkv and z (two bases, since GDN does not share them, 20).

No consumer logic is duplicated. A path change (policy, fusion toggles, LoRA, ...) costs at most one call of extra or
missing quantizations, never correctness. The fusion is keyed on module types (any `TransformerBlock` with an `RMSNorm`
pre-norm), not on the model.

**`GNORM_Q8`** (`norm.cu` `gated_rms_norm_q8`, `GatedRMSNorm.forward_q8`, `GatedDeltaNet._gnorm_o_q8`). The kernel is
`gated_rms_norm_kernel<32>`: one warp per 128-wide head row, 8 rows per block, as the unfused kernel launches for long
inputs. Head h of token m is 128-K block h of out_proj's input, so each warp quantizes its own row. The fp16 output is
not written: only out_proj reads it, and if out_proj's GEMM is not covered the module reruns the unfused norm. Kernel:
gated norm + quant 64.4 µs → fused 29.8 µs (L2-resident).

**`RESID_EPI`** (`igemm_kernel` epilogue 2, `GatedMLP.forward_resid`). The block passes its fp32 residual. Down
(already on `SWIGLU_Q8`'s operand) runs with `C += acc`, which is bit-identical to `x += y` for an fp32 y. This only
applies when the MLP output and the residual are fp32, with no residual scalar, post-norm, hyperconnection, TP or bias.

05 / 06 had found the residual epilogue neutral to negative. Two changes make it pay here:
- an L2 bulk prefetch of the CTA's C tile, issued 8 k-tiles before the end;
- issuing all C-tile loads before the first store. The previous load-add-store per pair serialized the loads behind
  the possibly aliasing stores. Down's epilogue cost dropped from +40 µs to +22 µs per call, against 47 µs for the add
  kernel.

Tests: `python -m bench.fusion_test` (new) checks exact equality of every fused producer against the unfused ops:
- SwiGLU-q8 at M = 2048 / 1500 / 256, with act_limit 0 and 8;
- norm-q8 at dims 1152–8192, plain and residual-in, 1–3 bases, with and without the fp16 output;
- gnorm-q8 with fp32 / bf16 gate and weight;
- resid-epi.

It also times each pair.

## 3. Why only about half of the nominal saving shows

All four fusions remove memory-bound work, and the card runs at its 475 W cap throughout prefill (19 §3). A
memory-bound kernel draws less power than the GEMMs, so removing it raises the average power and lowers the clock of
everything around it. 05 estimated that a memory-bound millisecond saved is worth about a third of a millisecond. The
measured ratio is similar to that or better: about 5.4 ms of span per 11.4 ms nominal under nsys (§1), and +2.6–2.9% in
the paired benchmark. The epilogue costs are real work, not clock: the gate/up GEMM's quant epilogue (+25 µs per call)
and down's residual epilogue (+22 µs) run with the tensor cores idle (1 CTA per SM).

## 4. Benchmarks

**Final paired A/B** (`results/prefill_ab/r23_final_ab.jsonl`, `EXL3_PF_FUSE=0` vs default, `--separate`, 2 reps per
process, 3 rounds, GPU idle before, int8-row q default):

Two runs, three rounds each, in both orders (`r23_final_ab.jsonl`: off first; `r23_final_ab2.jsonl`: on first).

| prefill tok/s | 2k | 8k | 32k | 128k | peak alloc GB |
|---|---|---|---|---|---|
| `EXL3_PF_FUSE=0` (before, bit-identical) | 6,745 | 7,161 | 6,261 | 4,137 | 19.42 |
| **default (four fusions)** | **6,870** | **7,310** | **6,374** | **4,189** | 19.44 |
| paired Δ, median of 6 rounds | **+2.1%** | **+2.1%** | **+1.9%** | **+1.3%** | |
| per round, off-first run | +0.1 / +1.4 / +2.1 | +0.1 / +1.7 / +1.9 | −0.1 / +1.5 / +1.8 | −0.2 / +1.1 / +1.2 | |
| per round, on-first run | +4.1 / +2.3 / +2.1 | +4.2 / +2.4 / +2.2 | +4.0 / +2.1 / +1.9 | +2.7 / +1.4 / +1.3 | |

The medians are the mean of the two runs' variant medians. Round 1 of each run starts its first variant on a cold GPU
(35–37 °C against 48–50 °C for the second), and that biases the two runs in opposite directions. The warm rounds 2–3
of both runs agree: +1.4…+2.4% at 2k–32k and +1.1…+1.4% at 128k. GPU idle before each batch, 35–56 °C. The gain is
smaller at 128k because attention is half of the chunk time there. Under exact q (the leave-one-out run below,
8k / 32k) the total was +2.9% / +2.6%.

**Per fusion** (`results/prefill_ab/r23_f1_ab.jsonl`: `SWIGLU_Q8` off vs on, before the others existed;
`r23_each_ab.jsonl`: leave-one-out, both before b674104, i.e. exact q; 8k / 32k, 3 rounds):

| variant | 8k | 32k |
|---|---|---|
| `EXL3_FUSE_SWIGLU_Q8=0` (only fusion at that point) | 7,271 | 6,213 |
| `SWIGLU_Q8` on | 7,320 (+0.8% [+0.7, +1.1]) | 6,239 (+0.4% [+0.4, +0.6]) |
| all four on | 7,349 | 6,255 |
| `NORM_Q8` off | −0.5% [−0.7, −0.4] | −0.5% [−0.8, −0.4] |
| `GNORM_Q8` off | −0.8% [−1.2, −0.4] | −0.7% [−1.3, −0.4] |
| `RESID_EPI` off | −1.1% [−1.7, −0.7] | −1.0% [−1.7, −0.7] |
| all off (`EXL3_PF_FUSE=0`) | −2.8% [−3.6, −2.4] | −2.5% [−3.4, −2.1] |

**Correctness.**
- The stored reference predated b674104 (int8-row q default). `correctness --strict` failed against it with the new
  default, even with the fusions off (prefill KL 1.5e-4, decode 3.5e-3: the q change), and passed with
  `EXL3_QATTN_PF_Q8=0`. So the reference was regenerated from b674104 defaults with `EXL3_PF_FUSE=0` (old one in
  `results/reference/pre22q8/`, commit 6a8dd40).
- With the fusions on, `--strict` passes. The suite's prefill, decode and verify never reach the INT8 path, so the
  hard gate for these fusions is the long-chunk check: `chunk_numerics --context 16384 --tail 2048 --against` a file
  saved with `EXL3_PF_FUSE=0` is bit-exact with all on and with each one off. The same check was bit-exact against a
  file saved from the unmodified tree before b674104.
- `chunk_numerics --int8-ab --context 8192 --tail 2048`: KL 3.66e-3, top-1 0.981 (PASS; necessarily the same as with the fusions off, which are bit-exact).
- Quick suite, fusions on vs off (`results/20261007T05*_r23-fusions*.json`): decode bs1 / S=5 / MTP within ±0.13%,
  greedy MTP outputs identical. The quick suite's single-pass prefill moved +0.6%; it is not paired.

## 5. Not done / follow-ups

- **RoPE into q/k handling.** The rope kernel (with the q/k RMSNorm) is a generic one-block-per-token kernel at 70 µs
  per attention layer (1.1 ms per chunk). The q/k norm needs the whole 256-wide head, which a 128-column GEMM tile does
  not hold. Folding it into the attention kernel's q load (and the cache write) is possible but bit-identity requires
  reproducing the norm's block reduction order. The worth is ≤ 0.2%.
- **Attention o_proj operand:** `mul_sigmoid` (output gate) + o_proj quant as one kernel, and the q/gate deinterleave
  in the QKV GEMM epilogue (a per-CTA output pointer remap, since 128-column tiles never straddle a 256-wide head):
  about 0.8 ms per chunk together, ≤ 0.15%.
- **Skip the fp16 norm output** when the consumer reads it only through INT8 operands (MLP, attention): −14 µs per
  norm (cold L2, 21 MB not written), about 1 ms per chunk. This needs a guarantee that no other reader exists. The
  learned plan can't give that (a direct read of y bypasses the lookup), so it would need an explicit consumer
  contract.
- **GDN glue (7a.5):** the a/b fp16 projections read the norm output twice (14 µs each; one N = 96 GEMM would read it
  once but cuBLAS's kernel choice changes the rounding), plus three dtype copies (10 µs each) and the conv1d. Only the
  gated-norm fusion was trivially adjacent.
- **Residual into o_proj / out_proj:** the post-attention norm already fuses that add (`rms_norm_res_in`). Moving it
  into the GEMM epilogue saves only the 42 MB attention-output read and costs an epilogue like down's. Not worth it.

## Files

- `exllamav3_ext/int8_act_quant.cuh` (new), `igemm_tma.cu` (quantizer refactor, `igemm_grp_swiglu_q`, residual
  epilogue prefetch + batched loads), `norm.cu` / `norm.cuh` (`rms_norm_q8`, `gated_rms_norm_q8`), `bindings.cpp`,
  `hgemm.cuh`.
- `modules/quant/exl3_int8.py` (switches `FUSIONS` / `fusion_on` / `set_fusion`, `PreQuant` / `prequant_scope`),
  `quant/exl3.py` (`_int8_act`, `forward_int8_q`, `forward_swiglu_q8`), `linear.py` (`int8_inner_rows`), `mlp.py`
  (`_swiglu_down_q8`, `forward_resid`), `rmsnorm.py` (`forward_q8`), `gated_rmsnorm.py` (`forward_q8`),
  `gated_delta_net.py` (`_gnorm_o_q8`), `transformer.py` (`_pre_norm`, `_sub_forward`, residual wiring).
- Bench: `bench/fusion_test.py`; `bench/opbreak.py` wraps the new entry points in NVTX ranges.
