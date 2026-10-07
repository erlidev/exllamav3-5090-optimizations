#pragma once

#include <ATen/Tensor.h>
#include <vector>

class Graph;

void rms_norm
(
    at::Tensor x,
    const c10::optional<at::Tensor> w,
    at::Tensor y,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool span_heads,
    bool add_residual,
    int w_groups = 1
);

void rms_norm_gr
(
    at::Tensor x,
    const c10::optional<at::Tensor> w,
    at::Tensor y,
    float epsilon,
    float constant_bias,
    float constant_scale,
    Graph* graph
);

void rms_norm_res_in
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    at::Tensor r,
    float epsilon,
    float constant_bias,
    float constant_scale
);

void gated_rms_norm
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    int w_groups = 1,
    bool gate_first = false,
    int gate_act = 0
);

void gated_rms_norm_gr
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    Graph* graph,
    int w_groups = 1,
    bool gate_first = false,
    int gate_act = 0
);

void rms_norm_gr
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& w,
    at::Tensor& y,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool span_heads,
    Graph* graph
);

// INT8 prefill fusions (norm.cu): norms that also emit the INT8 activation operands of their consumers
void rms_norm_q8
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    c10::optional<at::Tensor> y,
    c10::optional<at::Tensor> r,
    float epsilon,
    float constant_bias,
    float constant_scale,
    std::vector<at::Tensor> suh,
    std::vector<at::Tensor> xq,
    std::vector<at::Tensor> sa
);

void gated_rms_norm_q8
(
    at::Tensor x,
    at::Tensor w,
    c10::optional<at::Tensor> y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    bool gate_first,
    int gate_act,
    std::vector<at::Tensor> suh,
    std::vector<at::Tensor> xq,
    std::vector<at::Tensor> sa
);
