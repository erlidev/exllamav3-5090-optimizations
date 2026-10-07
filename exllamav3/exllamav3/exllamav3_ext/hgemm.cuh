#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include "graph.cuh"

void hgemm_gr
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c,
    Graph* graph
);

void hgemm
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c
);
void hgemm_batched
(
    at::Tensor a,
    at::Tensor w,
    at::Tensor c
);

// fp16-accumulator tensor-core GEMM with fp32 accumulation across K (hgemm_f16acc.cu): full
// rate on GeForce, where the fp32-accumulator MMA runs at half rate. hgemm_f16acc_try runs it
// when the device gains (rate probe, EXL3_HGEMM_F16ACC=0/1 overrides) and the shape is covered
// (K % 64, N % 128, aligned packed input rows and nonoverlapping output rows/batches).
// Shape/batch heuristics decide whether it pays; hgemm_recon adds the cuBLAS fallback.
bool hgemm_f16acc_try(const at::Tensor& a, const at::Tensor& b, at::Tensor& c);
void hgemm_f16acc(at::Tensor a, at::Tensor b, at::Tensor c);
int hgemm_f16acc_status(int device);
void hgemm_recon(at::Tensor a, at::Tensor b, at::Tensor c);

// TMA + warp-specialized fp16-accumulator GEMM (hgemm_tma.cu), compute capability 12.x: same per-element
// arithmetic as hgemm_f16acc (bit-identical), faster operand delivery. hgemm_tma_try returns false when the
// device/shape is not covered (EXL3_HGEMM_TMA=0 disables); hgemm_tma forces a configuration (benchmarks).
#define HGEMM_TMA_MIN_ROWS 256
bool hgemm_tma_try(const at::Tensor& a, const at::Tensor& b, at::Tensor& c);
bool hgemm_tma(at::Tensor a, at::Tensor b, at::Tensor c, int64_t cfg);
// Fused epilogues (2: fp32 c += a @ b; 3: c = silu(a @ b) * (a @ b2)); false = not covered, use the unfused ops
bool hgemm_tma_epi(at::Tensor a, at::Tensor b, c10::optional<at::Tensor> b2, at::Tensor c, int64_t epi, double act_limit);

// INT8 prefill GEMM (igemm_tma.cu, compute capability 12.x): per-128-K block scales on both operands, see the file
// header. int8_quant_act: x * suh -> H128 -> per (token, 128-K block) INT8. igemm_tma returns false when not covered.
void int8_quant_act(at::Tensor x, at::Tensor suh, at::Tensor xq, at::Tensor sa);
bool igemm_tma(at::Tensor xq, at::Tensor sa, at::Tensor wq, at::Tensor sw,
               c10::optional<at::Tensor> xq2, c10::optional<at::Tensor> sa2,
               c10::optional<at::Tensor> wq2, c10::optional<at::Tensor> sw2,
               at::Tensor c, int64_t epi, double act_limit, int64_t cfg);
// Grouped INT8 GEMM v2 (igemm_tma.cu): up to 4 sibling segments sharing M and K in one launch, per-segment A / B /
// scales / output / epilogue (3 = SwiGLU with a single A operand and (wq2, sw2) as the up projection), tile
// configuration chosen per call; bit-identical to igemm_tma per segment. int8_quant_act_multi: one read of x, one
// INT8 activation operand per suh (bit-identical to separate int8_quant_act calls).
bool igemm_grp(std::vector<at::Tensor> xq, std::vector<at::Tensor> sa, std::vector<at::Tensor> wq,
               std::vector<at::Tensor> sw, std::vector<at::Tensor> wq2, std::vector<at::Tensor> sw2,
               std::vector<at::Tensor> out, std::vector<int64_t> epi, double act_limit, int64_t cfg);
void int8_quant_act_multi(at::Tensor x, std::vector<at::Tensor> suh, std::vector<at::Tensor> xq, std::vector<at::Tensor> sa);
// Single-A SwiGLU GEMM whose epilogue emits the consumer's INT8 operand (23-int8-prefill-fusions); bit-identical to
// igemm_grp epi 3 + int8_quant_act(product, qsuh, qxq, qsa)
bool igemm_grp_swiglu_q(at::Tensor xq, at::Tensor sa, at::Tensor wq, at::Tensor sw, at::Tensor wq2, at::Tensor sw2,
                        at::Tensor qxq, at::Tensor qsa, at::Tensor qsuh, double act_limit, int64_t cfg);
