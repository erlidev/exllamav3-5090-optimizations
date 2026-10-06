#pragma once

#include <ATen/Tensor.h>
#include <vector>

class Graph;

// Attention straight from the 8-bit quantized paged KV cache (qattn_decode.cu, qattn_prefill.cu)

namespace qattn {

bool qattn_decode_supported(int head_dim, int n_q, int n_kv, int q_len);
std::vector<int64_t> qattn_decode_geometry(int bsz, int q_len, int n_q, int n_kv, int head_dim, int device);
void qattn_decode_gr
(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& part_o,
    const at::Tensor& part_ml,
    const at::Tensor& out,
    float sm_scale,
    bool causal,
    int cap,
    Graph* graph
);

// v2 prefill kernel (qattn_prefill_v2.cu): kernel, dynamic smem and block size for head_dim hd, or false
bool qattn_prefill2_select(int hd, void** kp, int* smem, int* threads);

// v3 prefill kernel (qattn_prefill_v3.cu, 128 rows per CTA): q mode qm (0 = exact hi/lo, 1 = int8 per row,
// 2 = int8 per (row, group)); rows per CTA in *bm
bool qattn_prefill3_select(int hd, int qm, void** kp, int* smem, int* threads, int* bm);

}  // namespace qattn

bool qattn_decode_supported(int head_dim, int n_q, int n_kv, int q_len);
std::vector<int64_t> qattn_decode_geometry(int bsz, int q_len, int n_q, int n_kv, int head_dim, int device);
void qattn_decode
(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& part_o,
    const at::Tensor& part_ml,
    const at::Tensor& out,
    float sm_scale,
    bool causal,
    int cap
);

bool qattn_prefill_supported(int head_dim, int n_q, int n_kv);
int qattn_prefill_splits(int bsz, int q_len, int n_q, int max_k, int device);
void qattn_prefill
(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& out,
    float sm_scale,
    int splits,
    int mode,
    const c10::optional<at::Tensor>& part_o,
    const c10::optional<at::Tensor>& part_ml
);
