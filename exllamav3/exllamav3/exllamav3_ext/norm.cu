#include <cstdlib>
#include <cuda_fp16.h>
#include "norm.cuh"
#include "graph.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"

#define NUM_THREADS 1024
using bfloat16 = __nv_bfloat16;

template <int num_threads>
__device__ inline float reduce(float sum, int warp_id, int lane_id)
{
    if constexpr (num_threads <= 32)
    {
        // Shuffle to sum across lanes
        __shared__ float sums[num_threads / 32];
        for(int offset = warpSize / 2; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffff, sum, offset);
        return sum;
    }
    else
    {
        // Shuffle to sum across lanes
        __shared__ float sums[num_threads / 32];
        for(int offset = warpSize / 2; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffff, sum, offset);
        if (lane_id == 0) sums[warp_id] = sum;
        __syncthreads();

        // Load partial sums from across warps, shuffle again across lanes
        #if defined(USE_ROCM)
            sum = lane_id < num_threads / 32 ? sums[lane_id] : 0.0f;
        #else
            sum = sums[lane_id];
        #endif
        for(int offset = warpSize / 2; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffff, sum, offset);

        return sum;
    }
}

template <bool clamp>
__device__ inline void read_half4(float4& f4, const half4* addr)
{
    half4 h4;
    READ64(h4, addr);
    f4.x = LOW_TO_FLOAT(h4.x);
    f4.y = HIGH_TO_FLOAT(h4.x);
    f4.z = LOW_TO_FLOAT(h4.y);
    f4.w = HIGH_TO_FLOAT(h4.y);
    if constexpr (clamp)
    {
        f4.x = CLAMP_FP16(f4.x);
        f4.y = CLAMP_FP16(f4.y);
        f4.z = CLAMP_FP16(f4.z);
        f4.w = CLAMP_FP16(f4.w);
    }
}

__device__ inline void read_bfloat164(float4& f4, const bfloat164* addr)
{
    bfloat164 h4;
    READ64(h4, addr);
    f4.x = __bfloat162float(__low2bfloat16(h4.x));
    f4.y = __bfloat162float(__high2bfloat16(h4.x));
    f4.z = __bfloat162float(__low2bfloat16(h4.y));
    f4.w = __bfloat162float(__high2bfloat16(h4.y));
}

__device__ inline void read_float4(float4& f4, const float4* addr)
{
    READ128(f4, addr);
}

__device__ inline void write_half4(const float4& f4, half4* addr)
{
    half4 h4
    (
        __halves2half2(__float2half_rn(f4.x), __float2half_rn(f4.y)),
        __halves2half2(__float2half_rn(f4.z), __float2half_rn(f4.w))
    );
    WRITE64(addr, h4);
}

__device__ inline void write_bfloat164(const float4& f4, bfloat164* addr)
{
    bfloat164 h4
    (
        __halves2bfloat162(__float2bfloat16_rz(f4.x), __float2bfloat16_rz(f4.y)),
        __halves2bfloat162(__float2bfloat16_rz(f4.z), __float2bfloat16_rz(f4.w))
    );
    WRITE64(addr, h4);
}


__device__ inline void write_float4(const float4& f4, float4* addr)
{
    WRITE128(addr, f4);
}

__device__ inline float sum_sq4(float lsum, const float4& f4)
{
    lsum = fma(f4.x, f4.x, lsum);
    lsum = fma(f4.y, f4.y, lsum);
    lsum = fma(f4.z, f4.z, lsum);
    lsum = fma(f4.w, f4.w, lsum);
    return lsum;
}

__device__ inline void apply4(float4& x4, const float4& w4, const float rmf)
{
    x4.x = x4.x * w4.x * rmf;
    x4.y = x4.y * w4.y * rmf;
    x4.z = x4.z * w4.z * rmf;
    x4.w = x4.w * w4.w * rmf;
}

__device__ inline void apply4_nw(float4& x4, const float rmf)
{
    x4.x = x4.x * rmf;
    x4.y = x4.y * rmf;
    x4.z = x4.z * rmf;
    x4.w = x4.w * rmf;
}

__device__ __forceinline__ float _silu(float x)
{
    float e     = __expf(-x);
    float recip = __fdividef(1.0f, 1.0f + e);
    return x * recip;
}

__device__ __forceinline__ float _sigmoid_f(float x)
{
    return __fdividef(1.0f, 1.0f + __expf(-x));
}


// Block-size-agnostic reduction (any multiple of 32 threads)
__device__ inline float reduce_dyn(float sum, int warp_id, int lane_id)
{
    __shared__ float sums[32];
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    int num_warps = blockDim.x / 32;
    if (num_warps == 1) return sum;
    if (lane_id == 0) sums[warp_id] = sum;
    __syncthreads();
    sum = lane_id < num_warps ? sums[lane_id] : 0.0f;
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    return sum;
}

// res_mode 0: y = norm(x) * w
// res_mode 1: y += norm(x) * w                            (post-norm residual accumulate)
// res_mode 2: r += x; y = norm(r) * w                     (fused pre-norm residual add)
#define RES_NONE 0
#define RES_POST 1
#define RES_IN 2

template <int res_mode, typename input_t, typename output_t, typename weight_t, typename residual_t>
__global__ __launch_bounds__(NUM_THREADS)
void rms_norm_kernel
(
    const input_t* __restrict__ x,
    const weight_t* __restrict__ w,
    output_t* __restrict__ y,
    residual_t* __restrict__ r,
    const float epsilon,
    const int rows,
    const int dim,
    const float constant_bias,
    const float constant_scale,
    const int w_groups          // weight spans w_groups rows, cycled by row index (grouped norm)
)
{
    pdl_trigger_dependents();

    constexpr bool input_fp32 = std::is_same_v<input_t, float>;
    constexpr bool output_fp32 = std::is_same_v<output_t, float>;
    constexpr bool input_fp16 = std::is_same_v<input_t, half>;
    constexpr bool output_fp16 = std::is_same_v<output_t, half>;
    static_assert(input_fp32 || input_fp16, "rms_norm_kernel: input must be float or half type");
    static_assert(output_fp32 || output_fp16, "rms_norm_kernel: output must be float or half type");
    constexpr bool weight_bf16 = std::is_same_v<weight_t, bfloat16>;
    constexpr bool residual_fp16 = std::is_same_v<residual_t, half>;

    int t = threadIdx.x;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int row = blockIdx.x;
    const size_t row_off = (size_t) row * dim;   // 64-bit: rows * dim can exceed 2^31 elements

    if (w && w_groups > 1)
        w += (size_t) (row % w_groups) * dim;

    int columns = dim / 4;
    bool single = columns <= blockDim.x;

    auto read_in = [&] (float4& f4, const input_t* addr)
    {
        if constexpr (input_fp16) read_half4<true>(f4, (const half4*) addr);
        if constexpr (input_fp32) read_float4(f4, (const float4*) addr);
    };

    auto add_resid_in = [&] (float4& x4, int column)
    {
        // r += x, rounded to the residual dtype so the result matches an unfused add
        float4 r4;
        if constexpr (residual_fp16) read_half4<false>(r4, ((const half4*) (r + row_off)) + column);
        else                         read_float4(r4, ((const float4*) (r + row_off)) + column);
        x4.x += r4.x;
        x4.y += r4.y;
        x4.z += r4.z;
        x4.w += r4.w;
        if constexpr (residual_fp16)
        {
            half4 h4
            (
                __halves2half2(__float2half_rn(x4.x), __float2half_rn(x4.y)),
                __halves2half2(__float2half_rn(x4.z), __float2half_rn(x4.w))
            );
            WRITE64(((half4*) (r + row_off)) + column, h4);
            x4.x = LOW_TO_FLOAT(h4.x);
            x4.y = HIGH_TO_FLOAT(h4.x);
            x4.z = LOW_TO_FLOAT(h4.y);
            x4.w = HIGH_TO_FLOAT(h4.y);
        }
        else
            write_float4(x4, ((float4*) (r + row_off)) + column);
    };

    auto apply_out = [&] (float4& x4, int column, float rmf)
    {
        if (w)
        {
            float4 w4;
            if constexpr (weight_bf16) read_bfloat164   (w4, ((const bfloat164*) w) + column);
            else                       read_half4<false>(w4, ((const half4*)     w) + column);
            if (constant_bias != 0.0f)
            {
                w4.x += constant_bias;
                w4.y += constant_bias;
                w4.z += constant_bias;
                w4.w += constant_bias;
            }
            apply4(x4, w4, rmf);
        }
        else
        {
            apply4_nw(x4, rmf);
        }

        if constexpr (res_mode == RES_POST)
        {
            float4 r4;
            if constexpr (output_fp16) read_half4<false>(r4, ((half4*) (y + row_off)) + column);
            if constexpr (output_fp32) read_float4(r4, ((float4*) (y + row_off)) + column);
            x4.x += r4.x;
            x4.y += r4.y;
            x4.z += r4.z;
            x4.w += r4.w;
        }

        if constexpr (output_fp16) write_half4(x4, ((half4*) (y + row_off)) + column);
        if constexpr (output_fp32) write_float4(x4, ((float4*) (y + row_off)) + column);
    };

    if (single)
    {
        // One float4 per thread: keep the value in a register between the two phases
        float4 x4 = {};
        float sum = 0.0f;
        if (t < columns)
        {
            read_in(x4, x + row_off + 4 * t);
            if constexpr (res_mode == RES_IN) add_resid_in(x4, t);
            sum = sum_sq4(sum, x4);
        }
        sum = reduce_dyn(sum, warp_id, lane_id);
        float rmf = rsqrtf(sum / (float) dim + epsilon) * constant_scale;
        if (t < columns)
            apply_out(x4, t, rmf);
    }
    else
    {
        float sum = 0.0f;
        for (int column = t; column < columns; column += blockDim.x)
        {
            float4 x4;
            read_in(x4, x + row_off + 4 * column);
            if constexpr (res_mode == RES_IN) add_resid_in(x4, column);
            sum = sum_sq4(sum, x4);
        }
        sum = reduce_dyn(sum, warp_id, lane_id);
        float rmf = rsqrtf(sum / (float) dim + epsilon) * constant_scale;

        for (int column = t; column < columns; column += blockDim.x)
        {
            float4 x4;
            // For RES_IN the summed values were written back to r in the first pass
            if constexpr (res_mode == RES_IN)
            {
                if constexpr (residual_fp16) read_half4<false>(x4, ((const half4*) (r + row_off)) + column);
                else                         read_float4(x4, ((const float4*) (r + row_off)) + column);
            }
            else
                read_in(x4, x + row_off + 4 * column);
            apply_out(x4, column, rmf);
        }
    }
}

/*
Compute RMSNorm: y = x * w / sqrt(row_mean(x * x) + epsilon)
- Can operate in-place if y == x
- x can be either float or half dtype
- y can be either float or half dtype
- w can be either bfloat16 or half dtype
*/
void rms_norm_impl
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    c10::optional<at::Tensor> r,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool span_heads,
    int res_mode,
    Graph* graph = nullptr,
    int w_groups = 1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    if (span_heads)
    {
        x = x.flatten(-2);
        y = y.flatten(-2);
    }

    TORCH_CHECK_DIV(x, -1, 4);
    TORCH_CHECK_SHAPES_FULL(x, y);
    TORCH_CHECK(w_groups == 1 || !span_heads, "rms_norm: w_groups and span_heads are exclusive");

    auto tx = x.scalar_type();
    auto tw = at::kHalf;  // intentional, type is irrelevant if w is None
    auto ty = y.scalar_type();

    const half* w_ptr = (const half*) OPTPTR(w);
    if (w_ptr)
    {
        if (w_groups == 1)
        {
            TORCH_CHECK_SHAPES(x, -1, w.value(), 0, 1);
        }
        else
        {
            TORCH_CHECK(w.value().numel() == (int64_t) w_groups * x.size(-1),
                        "rms_norm: w must have w_groups * dim elements");
        }
        tw = w.value().scalar_type();
    }

    void* r_ptr = OPTPTR(r);
    if (res_mode == RES_IN)
    {
        TORCH_CHECK(r_ptr, "rms_norm: res_mode RES_IN requires residual tensor");
        TORCH_CHECK_SHAPES_FULL(x, r.value());
    }

    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= x.size(i);
    int dim = x.size(-1);

    // Size the block to the row so short rows don't idle warps through the reduction
    int threads = MIN(NUM_THREADS, CEIL_DIVIDE(dim / 4, 32) * 32);

    dim3 blockDim(threads, 1, 1);
    dim3 gridDim(rows, 1, 1);

    auto tr = res_mode == RES_IN ? r.value().scalar_type() : tx;

    // Launch macro
    #define __(_tx, __tx, _tw, __tw, _ty, __ty, _res, _tr, __tr)                                   \
    if (tx == at::_tx && tw == at::_tw && ty == at::_ty && res_mode == _res && tr == at::_tr)      \
        rms_norm_kernel<_res, __tx, __ty, __tw, __tr><<<gridDim, blockDim, 0, stream>>>            \
        (                                                                                          \
            (const __tx*) x.data_ptr(),                                                            \
            (const __tw*) w_ptr,                                                                   \
            (__ty*) y.data_ptr(),                                                                  \
            (__tr*) r_ptr,                                                                         \
            epsilon,                                                                \
            rows,                                                                   \
            dim,                                                                    \
            constant_bias,                                                          \
            constant_scale,                                                         \
            w_groups                                                                \
        );

    //      x_type________ w_type_____________  y_type_______        mode      r_type
         __(kHalf,  half,  kHalf,     half,     kHalf,  half,  RES_NONE, kHalf,  half)
    else __(kHalf,  half,  kHalf,     half,     kFloat, float, RES_NONE, kHalf,  half)
    else __(kFloat, float, kHalf,     half,     kHalf,  half,  RES_NONE, kFloat, float)
    else __(kFloat, float, kHalf,     half,     kFloat, float, RES_NONE, kFloat, float)
    else __(kHalf,  half,  kBFloat16, bfloat16, kHalf,  half,  RES_NONE, kHalf,  half)
    else __(kHalf,  half,  kBFloat16, bfloat16, kFloat, float, RES_NONE, kHalf,  half)
    else __(kFloat, float, kBFloat16, bfloat16, kHalf,  half,  RES_NONE, kFloat, float)
    else __(kFloat, float, kBFloat16, bfloat16, kFloat, float, RES_NONE, kFloat, float)
    else __(kHalf,  half,  kHalf,     half,     kHalf,  half,  RES_POST, kHalf,  half)
    else __(kHalf,  half,  kHalf,     half,     kFloat, float, RES_POST, kHalf,  half)
    else __(kFloat, float, kHalf,     half,     kHalf,  half,  RES_POST, kFloat, float)
    else __(kFloat, float, kHalf,     half,     kFloat, float, RES_POST, kFloat, float)
    else __(kHalf,  half,  kBFloat16, bfloat16, kHalf,  half,  RES_POST, kHalf,  half)
    else __(kHalf,  half,  kBFloat16, bfloat16, kFloat, float, RES_POST, kHalf,  half)
    else __(kFloat, float, kBFloat16, bfloat16, kHalf,  half,  RES_POST, kFloat, float)
    else __(kFloat, float, kBFloat16, bfloat16, kFloat, float, RES_POST, kFloat, float)
    else __(kHalf,  half,  kHalf,     half,     kHalf,  half,  RES_IN,   kHalf,  half)
    else __(kHalf,  half,  kHalf,     half,     kHalf,  half,  RES_IN,   kFloat, float)
    else __(kFloat, float, kHalf,     half,     kHalf,  half,  RES_IN,   kHalf,  half)
    else __(kFloat, float, kHalf,     half,     kHalf,  half,  RES_IN,   kFloat, float)
    else __(kHalf,  half,  kBFloat16, bfloat16, kHalf,  half,  RES_IN,   kHalf,  half)
    else __(kHalf,  half,  kBFloat16, bfloat16, kHalf,  half,  RES_IN,   kFloat, float)
    else __(kFloat, float, kBFloat16, bfloat16, kHalf,  half,  RES_IN,   kHalf,  half)
    else __(kFloat, float, kBFloat16, bfloat16, kHalf,  half,  RES_IN,   kFloat, float)

    else TORCH_CHECK(false, "rms_norm: Invalid datatypes for input/output");
    #undef __

    cuda_check(cudaPeekAtLastError());
}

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
)
{
    c10::optional<at::Tensor> no_r = {};
    rms_norm_impl(x, w, y, no_r, epsilon, constant_bias, constant_scale, span_heads,
                  RES_NONE, graph);
}

void rms_norm
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool span_heads,
    bool add_residual,
    int w_groups
)
{
    rms_norm_impl(x, w, y, {}, epsilon, constant_bias, constant_scale, span_heads,
                  add_residual ? RES_POST : RES_NONE, nullptr, w_groups);
}

// Graphable variant: launches on the capture stream, records nothing (BC callers norm between
// static buffers)
void rms_norm_gr
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    float epsilon,
    float constant_bias,
    float constant_scale,
    Graph* graph
)
{
    rms_norm_impl(x, w, y, {}, epsilon, constant_bias, constant_scale, false, RES_NONE, graph);
}

// Fused pre-norm residual add: r += x (in place), y = norm(r) * w
void rms_norm_res_in
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    at::Tensor r,
    float epsilon,
    float constant_bias,
    float constant_scale
)
{
    rms_norm_impl(x, w, y, r, epsilon, constant_bias, constant_scale, false, RES_IN);
}


// num_threads == 32 ("small", dim <= 256): one warp per row; a block may hold several rows (one per warp, each with
// exactly the single-warp arithmetic), see GNORM_ROWS_PER_BLOCK
template <int num_threads, typename output_t, typename weight_t, typename gate_t>
__global__ __launch_bounds__(num_threads == 32 ? 256 : num_threads)
void gated_rms_norm_kernel
(
    const bfloat16* __restrict__ x,
    const weight_t* __restrict__ w,
    output_t* __restrict__ y,
    const gate_t* __restrict__ g,
    const float epsilon,
    const int rows,
    const int dim,
    float constant_bias,
    const int w_groups,         // weight spans w_groups rows, cycled by row index (Mamba2 group norm)
    const bool gate_first,      // apply silu(g) before the norm instead of after (Mamba2 style)
    const int gate_act          // 0 = silu (GDN/Mamba2), 1 = sigmoid (KDA)
)
{
    pdl_trigger_dependents();

    #define _gate_fn(v) (gate_act == 1 ? _sigmoid_f(v) : _silu(v))
    constexpr bool output_fp32 = std::is_same_v<output_t, float>;
    constexpr bool output_fp16 = std::is_same_v<output_t, half>;
    constexpr bool weight_bf16 = std::is_same_v<weight_t, bfloat16>;
    constexpr bool gate_fp32   = std::is_same_v<gate_t,   float>;

    int t = threadIdx.x;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int row = blockIdx.x;
    if constexpr (num_threads == 32)
    {
        t = lane_id;
        row = blockIdx.x * (blockDim.x / 32) + warp_id;
        if (row >= rows) return;
    }
    const size_t row_off = (size_t) row * dim;   // 64-bit: rows * dim can exceed 2^31 elements

    int columns = dim / 4;
    const weight_t* w_row = w + (size_t) (row % w_groups) * dim;

    // Compute sum of squares
    float sum = 0.0f;
    for (int column = t; column < columns; column += num_threads)
    {
        float4 x4;
        read_bfloat164(x4, ((const bfloat164*) (x + row_off)) + column);
        if (gate_first)
        {
            float4 g4;
            if constexpr (gate_fp32)   read_float4   (g4, ((const float4*)    (g + row_off)) + column);
            else                       read_bfloat164(g4, ((const bfloat164*) (g + row_off)) + column);
            x4.x *= _gate_fn(g4.x);
            x4.y *= _gate_fn(g4.y);
            x4.z *= _gate_fn(g4.z);
            x4.w *= _gate_fn(g4.w);
        }
        sum = sum_sq4(sum, x4);
    }
    sum = reduce<num_threads>(sum, warp_id, lane_id);

    // Get norm
    float rmf = rsqrtf(sum / (float)dim + epsilon);

    // Normalize x, scaling by w * silu(g)
    for (int column = t; column < columns; column += num_threads)
    {
        float4 x4;
        float4 w4;
        float4 g4;

        read_bfloat164(x4, ((const bfloat164*) (x + row_off)) + column);
        if constexpr (weight_bf16) read_bfloat164(w4, ((const bfloat164*) w_row) + column);
        else                       read_float4   (w4, ((const float4*)    w_row) + column);
        if constexpr (gate_fp32)   read_float4   (g4, ((const float4*)    (g + row_off)) + column);
        else                       read_bfloat164(g4, ((const bfloat164*) (g + row_off)) + column);

        if (constant_bias != 0.0f)
        {
            w4.x += constant_bias;
            w4.y += constant_bias;
            w4.z += constant_bias;
            w4.w += constant_bias;
        }

        if (gate_first)
        {
            x4.x *= _gate_fn(g4.x);
            x4.y *= _gate_fn(g4.y);
            x4.z *= _gate_fn(g4.z);
            x4.w *= _gate_fn(g4.w);

            apply4(x4, w4, rmf);
        }
        else
        {
            apply4(x4, w4, rmf);

            x4.x *= _gate_fn(g4.x);
            x4.y *= _gate_fn(g4.y);
            x4.z *= _gate_fn(g4.z);
            x4.w *= _gate_fn(g4.w);
        }

        if constexpr (output_fp16) write_half4(x4, ((half4*) (y + row_off)) + column);
        if constexpr (output_fp32) write_float4(x4, ((float4*) (y + row_off)) + column);
    }
    #undef _gate_fn
}


/*
Compute RMSNorm: y = x * w / sqrt(row_mean(x * x) + epsilon) * act(g), act = silu or sigmoid
- bfloat16 input only, half/float output
- w_groups > 1: w holds w_groups weight rows of size dim, selected by (row % w_groups). Used for
  Mamba2 group norm where the norm spans dim channels but the weight covers the full inner dim
- gate_first: y = norm(x * silu(g)) * w instead of norm(x) * w * silu(g) (Mamba2 style)
*/
void gated_rms_norm_gr
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    Graph* graph,
    int w_groups,
    bool gate_first,
    int gate_act
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIV(x, -1, 4);
    if (w_groups == 1)
    {
        TORCH_CHECK_SHAPES(x, -1, w, 0, 1);
    }
    else
    {
        TORCH_CHECK(w.numel() == (int64_t) w_groups * x.size(-1),
                    "gated_rms_norm: w must have w_groups * dim elements");
    }
    TORCH_CHECK_SHAPES_FULL(x, g);

    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= x.size(i);
    int dim = x.size(-1);

    bool small = (dim <= 256);

    // Small rows: pack 8 rows (warps) per block for long inputs (prefill); one-warp blocks reach only ~1 TB/s on
    // sm_120. Per-row arithmetic is unchanged (bit-identical). EXL3_GNORM_ROWS=1 restores one row per block
    static const int rpb_env = [] { const char* e = std::getenv("EXL3_GNORM_ROWS"); return e ? std::atoi(e) : 8; }();
    const int rpb = (small && rows >= 4096 && rpb_env >= 1 && rpb_env <= 8) ? rpb_env : 1;
    dim3 blockDim(small ? 32 * rpb : NUM_THREADS, 1, 1);
    dim3 gridDim((rows + rpb - 1) / rpb, 1, 1);

    auto tx = x.dtype();
    auto tw = w.dtype();
    auto ty = y.dtype();
    auto tg = g.dtype();

    // Launch macro
    #define __(_tx, __tx, _tw, __tw, _ty, __ty, _tg, __tg, _small, __num_threads)               \
    if (small == _small && tx == at::_tx && tw == at::_tw && ty == at::_ty && tg == at::_tg)    \
        gated_rms_norm_kernel<__num_threads><<<gridDim, blockDim, 0, stream>>>                  \
        (                                                                                       \
            (const __tx*) x.data_ptr(),                                                         \
            (const __tw*) w.data_ptr(),                                                         \
            (__ty*) y.data_ptr(),                                                               \
            (const __tg*) g.data_ptr(),                                                         \
            epsilon,                                                                            \
            rows,                                                                               \
            dim,                                                                                \
            constant_bias,                                                                      \
            w_groups,                                                                           \
            gate_first,                                                                         \
            gate_act                                                                            \
        );

    //      x_type_____________  w_type_____________  y_type_______  g_type_____________  small  num_threads
         __(kBFloat16, bfloat16, kFloat,    float,    kHalf,  half,  kBFloat16, bfloat16, true,  32         )
    else __(kBFloat16, bfloat16, kFloat,    float,    kHalf,  half,  kBFloat16, bfloat16, false, NUM_THREADS)
    else __(kBFloat16, bfloat16, kFloat,    float,    kFloat, float, kBFloat16, bfloat16, true,  32         )
    else __(kBFloat16, bfloat16, kFloat,    float,    kFloat, float, kBFloat16, bfloat16, false, NUM_THREADS)
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16, kHalf,  half,  kBFloat16, bfloat16, true,  32         )
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16, kHalf,  half,  kBFloat16, bfloat16, false, NUM_THREADS)
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16, kFloat, float, kBFloat16, bfloat16, true,  32         )
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16, kFloat, float, kBFloat16, bfloat16, false, NUM_THREADS)
    else __(kBFloat16, bfloat16, kFloat,    float,    kHalf,  half,  kFloat,    float,    true,  32         )
    else __(kBFloat16, bfloat16, kFloat,    float,    kHalf,  half,  kFloat,    float,    false, NUM_THREADS)
    else __(kBFloat16, bfloat16, kFloat,    float,    kFloat, float, kFloat,    float,    true,  32         )
    else __(kBFloat16, bfloat16, kFloat,    float,    kFloat, float, kFloat,    float,    false, NUM_THREADS)
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16, kHalf,  half,  kFloat,    float,    true,  32         )
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16, kHalf,  half,  kFloat,    float,    false, NUM_THREADS)
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16, kFloat, float, kFloat,    float,    true,  32         )
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16, kFloat, float, kFloat,    float,    false, NUM_THREADS)

    else TORCH_CHECK(false, "gated_rms_norm: Invalid datatypes for input/output");
    #undef __

    cuda_check(cudaPeekAtLastError());
}

void gated_rms_norm
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    int w_groups,
    bool gate_first,
    int gate_act
)
{
    gated_rms_norm_gr(x, w, y, g, epsilon, constant_bias, nullptr, w_groups, gate_first, gate_act);
}


// ---------------------------------------------------------------------------------------------------------------
// INT8 prefill fusions (sm_120, fork note 23-int8-prefill-fusions): norms that also emit the INT8 activation operands
// of the GEMMs that consume their output (igemm_tma.cu: x * suh -> H128 -> per (row, 128-K block) INT8, block scales in
// the igemm_layout.cuh layout). The norm arithmetic is exactly rms_norm_kernel's / gated_rms_norm_kernel's (same
// thread -> column mapping, same accumulation and reduction order), and each warp quantizes whole 128-element blocks
// with int8_quant_block128 from the fp16-rounded output values, so the operands are bit-identical to the unfused norm
// followed by int8_quant_act (one per basis). The fp16 output is written only if y is given.

#include "int8_act_quant.cuh"
#include "igemm_layout.cuh"

#define NQ8_MAX 4

struct NormQ8
{
    const half* suh[NQ8_MAX];
    int8_t* xq[NQ8_MAX];
    float* sa[NQ8_MAX];
    int ld_sa[NQ8_MAX];
    int S;
};

__device__ __forceinline__ half4 to_half4(const float4& f4)
{
    return half4
    (
        __halves2half2(__float2half_rn(f4.x), __float2half_rn(f4.y)),
        __halves2half2(__float2half_rn(f4.z), __float2half_rn(f4.w))
    );
}

// Quantize the warp's 128-element block kb of row m (lane l holds elements 4l .. 4l + 3) for every basis
__device__ __forceinline__ void nq8_emit(const NormQ8& q, const half4 h4, int m, int kb, int K, int lane, bool fo)
{
    const int rs = fo ? igemm_fo_row(m) : m;
    #pragma unroll 1
    for (int s = 0; s < q.S; ++s)
    {
        const half4 s4 = reinterpret_cast<const half4*>(q.suh[s] + kb * 128)[lane];
        int8_quant_block128_store(h4, s4, lane, q.xq[s] + (size_t) m * K + kb * 128,
                                  q.sa[s] + (size_t) kb * q.ld_sa[s] + rs);
    }
}

// rms_norm_kernel (res_mode RES_NONE / RES_IN, fp16 output) + INT8 operands. One block per row, blockDim.x =
// min(1024, dim / 4) (dim % 128 == 0, dim <= 8192: at most two float4 columns per thread, kept in registers instead of
// re-read; the values are the same)
template <int res_mode, typename input_t, typename weight_t, typename residual_t>
__global__ __launch_bounds__(NUM_THREADS)
void rms_norm_q8_kernel
(
    const input_t* __restrict__ x,
    const weight_t* __restrict__ w,
    half* __restrict__ y,
    residual_t* __restrict__ r,
    const float epsilon,
    const int rows,
    const int dim,
    const float constant_bias,
    const float constant_scale,
    const __grid_constant__ NormQ8 q,
    const bool fo
)
{
    pdl_trigger_dependents();

    constexpr bool input_fp16 = std::is_same_v<input_t, half>;
    constexpr bool weight_bf16 = std::is_same_v<weight_t, bfloat16>;
    constexpr bool residual_fp16 = std::is_same_v<residual_t, half>;

    const int t = threadIdx.x;
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int row = blockIdx.x;
    const size_t row_off = (size_t) row * dim;
    const int columns = dim / 4;

    float4 xv[2];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        const int column = t + i * blockDim.x;
        if (column >= columns) break;
        float4 x4;
        if constexpr (input_fp16) read_half4<true>(x4, ((const half4*) (x + row_off)) + column);
        else                      read_float4(x4, ((const float4*) (x + row_off)) + column);
        if constexpr (res_mode == RES_IN)
        {
            // r += x, rounded to the residual dtype (rms_norm_kernel's add_resid_in)
            float4 r4;
            if constexpr (residual_fp16) read_half4<false>(r4, ((const half4*) (r + row_off)) + column);
            else                         read_float4(r4, ((const float4*) (r + row_off)) + column);
            x4.x += r4.x;
            x4.y += r4.y;
            x4.z += r4.z;
            x4.w += r4.w;
            if constexpr (residual_fp16)
            {
                const half4 h4 = to_half4(x4);
                WRITE64(((half4*) (r + row_off)) + column, h4);
                x4.x = LOW_TO_FLOAT(h4.x);
                x4.y = HIGH_TO_FLOAT(h4.x);
                x4.z = LOW_TO_FLOAT(h4.y);
                x4.w = HIGH_TO_FLOAT(h4.y);
            }
            else
                write_float4(x4, ((float4*) (r + row_off)) + column);
        }
        sum = sum_sq4(sum, x4);
        xv[i] = x4;
    }
    sum = reduce_dyn(sum, warp_id, lane_id);
    const float rmf = rsqrtf(sum / (float) dim + epsilon) * constant_scale;

    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        const int column = t + i * blockDim.x;
        if (column >= columns) break;           // warp-uniform: columns % 32 == 0, blockDim.x % 32 == 0
        float4 x4 = xv[i];
        if (w)
        {
            float4 w4;
            if constexpr (weight_bf16) read_bfloat164   (w4, ((const bfloat164*) w) + column);
            else                       read_half4<false>(w4, ((const half4*)     w) + column);
            if (constant_bias != 0.0f)
            {
                w4.x += constant_bias;
                w4.y += constant_bias;
                w4.z += constant_bias;
                w4.w += constant_bias;
            }
            apply4(x4, w4, rmf);
        }
        else
            apply4_nw(x4, rmf);
        const half4 h4 = to_half4(x4);
        if (y) WRITE64(((half4*) (y + row_off)) + column, h4);
        nq8_emit(q, h4, row, column / 32, dim, lane_id, fo);
    }
}

static void nq8_fill(NormQ8& q, const std::vector<at::Tensor>& suh, const std::vector<at::Tensor>& xq,
                     const std::vector<at::Tensor>& sa, int rows, int dim, const at::Device& dev, bool fo)
{
    const size_t S = suh.size();
    TORCH_CHECK(S >= 1 && S <= NQ8_MAX && xq.size() == S && sa.size() == S, "norm_q8: operand lists");
    memset(&q, 0, sizeof(q));
    q.S = (int) S;
    for (size_t i = 0; i < S; ++i)
    {
        TORCH_CHECK(suh[i].device() == dev && suh[i].dtype() == at::kHalf && suh[i].is_contiguous() &&
                    suh[i].numel() == dim, "norm_q8: suh");
        TORCH_CHECK(xq[i].device() == dev && xq[i].dtype() == at::kChar && xq[i].is_contiguous() &&
                    xq[i].numel() == (int64_t) rows * dim, "norm_q8: xq");
        TORCH_CHECK(sa[i].device() == dev && sa[i].dtype() == at::kFloat && sa[i].is_contiguous() && sa[i].dim() == 2 &&
                    sa[i].size(0) == dim / 128 && sa[i].size(1) >= (fo ? (rows + 127) / 128 * 128 : rows),
                    "norm_q8: sa");
        q.suh[i] = (const half*) suh[i].data_ptr();
        q.xq[i] = (int8_t*) xq[i].data_ptr();
        q.sa[i] = (float*) sa[i].data_ptr();
        q.ld_sa[i] = (int) sa[i].size(1);
    }
}

// y (optional, fp16) = norm(x) * w; with r: r += x first and y = norm(r) * w (rms_norm_res_in). Also writes, for every
// basis i, xq[i] [rows, dim] int8 + sa[i] block scales = int8_quant_act(y, suh[i]). dim % 128 == 0, dim <= 8192.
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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.is_contiguous(), "rms_norm_q8: x must be contiguous");
    const int dim = x.size(-1);
    const int rows = (int) (x.numel() / dim);
    TORCH_CHECK(dim % 128 == 0 && dim <= 8192, "rms_norm_q8: dim");
    if (y.has_value())
    {
        TORCH_CHECK(y->dtype() == at::kHalf && y->is_contiguous() && y->numel() == x.numel(), "rms_norm_q8: y");
    }
    const bool res_in = r.has_value();
    if (res_in)
    {
        TORCH_CHECK(r->is_contiguous() && r->numel() == x.numel(), "rms_norm_q8: r");
    }
    const bool fo = igemm_scales_fo();
    NormQ8 q;
    nq8_fill(q, suh, xq, sa, rows, dim, x.device(), fo);
    if (!rows) return;

    auto tx = x.scalar_type();
    auto tw = w.has_value() ? w->scalar_type() : at::kHalf;
    auto tr = res_in ? r->scalar_type() : tx;
    const void* w_ptr = OPTPTR(w);
    if (w_ptr) TORCH_CHECK(w->numel() == dim, "rms_norm_q8: w");
    half* y_ptr = (half*) OPTPTR(y);
    void* r_ptr = OPTPTR(r);
    const int threads = MIN(NUM_THREADS, CEIL_DIVIDE(dim / 4, 32) * 32);

    #define __(_tx, __tx, _tw, __tw, _res, _tr, __tr)                                                   \
    if (tx == at::_tx && tw == at::_tw && (res_in ? RES_IN : RES_NONE) == _res && tr == at::_tr)        \
        rms_norm_q8_kernel<_res, __tx, __tw, __tr><<<rows, threads, 0, stream>>>                        \
        (                                                                                               \
            (const __tx*) x.data_ptr(), (const __tw*) w_ptr, y_ptr, (__tr*) r_ptr, epsilon, rows, dim,  \
            constant_bias, constant_scale, q, fo                                                        \
        );

         __(kFloat, float, kHalf,     half,     RES_NONE, kFloat, float)
    else __(kFloat, float, kBFloat16, bfloat16, RES_NONE, kFloat, float)
    else __(kHalf,  half,  kHalf,     half,     RES_NONE, kHalf,  half)
    else __(kHalf,  half,  kBFloat16, bfloat16, RES_NONE, kHalf,  half)
    else __(kFloat, float, kHalf,     half,     RES_IN,   kFloat, float)
    else __(kFloat, float, kBFloat16, bfloat16, RES_IN,   kFloat, float)
    else __(kHalf,  half,  kHalf,     half,     RES_IN,   kFloat, float)
    else __(kHalf,  half,  kBFloat16, bfloat16, RES_IN,   kFloat, float)
    else __(kFloat, float, kHalf,     half,     RES_IN,   kHalf,  half)
    else __(kFloat, float, kBFloat16, bfloat16, RES_IN,   kHalf,  half)
    else __(kHalf,  half,  kHalf,     half,     RES_IN,   kHalf,  half)
    else __(kHalf,  half,  kBFloat16, bfloat16, RES_IN,   kHalf,  half)
    else TORCH_CHECK(false, "rms_norm_q8: unsupported dtypes");
    #undef __

    cuda_check(cudaPeekAtLastError());
}


// gated_rms_norm_kernel<32> (one warp per row of dim == 128, 8 rows per block) + the INT8 operand of the projection
// that reads the output as [rows / H, H * 128] (row = token * H + head: head h is 128-K block h of token m). Same
// per-row arithmetic as the unfused kernel (which packs rows the same way for long inputs); y optional.
template <typename weight_t, typename gate_t>
__global__ __launch_bounds__(256)
void gated_rms_norm_q8_kernel
(
    const bfloat16* __restrict__ x,
    const weight_t* __restrict__ w,
    half* __restrict__ y,
    const gate_t* __restrict__ g,
    const float epsilon,
    const int rows,
    const int heads,
    float constant_bias,
    const bool gate_first,
    const int gate_act,
    const __grid_constant__ NormQ8 q,
    const bool fo
)
{
    pdl_trigger_dependents();

    #define _gate_fn(v) (gate_act == 1 ? _sigmoid_f(v) : _silu(v))
    constexpr bool weight_bf16 = std::is_same_v<weight_t, bfloat16>;
    constexpr bool gate_fp32   = std::is_same_v<gate_t,   float>;
    constexpr int dim = 128;

    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int t = lane_id;
    const int row = blockIdx.x * (blockDim.x / 32) + warp_id;
    if (row >= rows) return;
    const size_t row_off = (size_t) row * dim;
    const int column = t;      // dim / 4 == 32 columns: one per lane

    float sum = 0.0f;
    {
        float4 x4;
        read_bfloat164(x4, ((const bfloat164*) (x + row_off)) + column);
        if (gate_first)
        {
            float4 g4;
            if constexpr (gate_fp32)   read_float4   (g4, ((const float4*)    (g + row_off)) + column);
            else                       read_bfloat164(g4, ((const bfloat164*) (g + row_off)) + column);
            x4.x *= _gate_fn(g4.x);
            x4.y *= _gate_fn(g4.y);
            x4.z *= _gate_fn(g4.z);
            x4.w *= _gate_fn(g4.w);
        }
        sum = sum_sq4(sum, x4);
    }
    sum = reduce<32>(sum, warp_id, lane_id);
    float rmf = rsqrtf(sum / (float)dim + epsilon);

    float4 x4;
    float4 w4;
    float4 g4;
    read_bfloat164(x4, ((const bfloat164*) (x + row_off)) + column);
    if constexpr (weight_bf16) read_bfloat164(w4, ((const bfloat164*) w) + column);
    else                       read_float4   (w4, ((const float4*)    w) + column);
    if constexpr (gate_fp32)   read_float4   (g4, ((const float4*)    (g + row_off)) + column);
    else                       read_bfloat164(g4, ((const bfloat164*) (g + row_off)) + column);
    if (constant_bias != 0.0f)
    {
        w4.x += constant_bias;
        w4.y += constant_bias;
        w4.z += constant_bias;
        w4.w += constant_bias;
    }
    if (gate_first)
    {
        x4.x *= _gate_fn(g4.x);
        x4.y *= _gate_fn(g4.y);
        x4.z *= _gate_fn(g4.z);
        x4.w *= _gate_fn(g4.w);
        apply4(x4, w4, rmf);
    }
    else
    {
        apply4(x4, w4, rmf);
        x4.x *= _gate_fn(g4.x);
        x4.y *= _gate_fn(g4.y);
        x4.z *= _gate_fn(g4.z);
        x4.w *= _gate_fn(g4.w);
    }
    const half4 h4 = to_half4(x4);
    if (y) WRITE64(((half4*) (y + row_off)) + column, h4);
    nq8_emit(q, h4, row / heads, row % heads, heads * dim, lane_id, fo);
    #undef _gate_fn
}

// x [..., H, 128] bf16, gate like x (fp32 or bf16), w [128] (fp32 or bf16), y optional fp16 like x: y = gated norm
// (gated_rms_norm with w_groups 1); xq[i] [tokens, H * 128] int8 + sa[i] = int8_quant_act(y viewed as [tokens, H * 128],
// suh[i])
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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == at::kBFloat16 && x.is_contiguous() && x.dim() >= 2 && x.size(-1) == 128,
                "gated_rms_norm_q8: x");
    TORCH_CHECK(g.is_contiguous() && g.numel() == x.numel(), "gated_rms_norm_q8: g");
    TORCH_CHECK(w.numel() == 128 && w.is_contiguous(), "gated_rms_norm_q8: w");
    const int heads = x.size(-2);
    const int rows = (int) (x.numel() / 128);
    const int tokens = rows / heads;
    if (y.has_value())
    {
        TORCH_CHECK(y->dtype() == at::kHalf && y->is_contiguous() && y->numel() == x.numel(), "gated_rms_norm_q8: y");
    }
    const bool fo = igemm_scales_fo();
    NormQ8 q;
    nq8_fill(q, suh, xq, sa, tokens, heads * 128, x.device(), fo);
    if (!rows) return;
    half* y_ptr = (half*) OPTPTR(y);
    const int blocks = (rows + 7) / 8;

    auto tw = w.scalar_type();
    auto tg = g.scalar_type();
    #define __(_tw, __tw, _tg, __tg)                                                                    \
    if (tw == at::_tw && tg == at::_tg)                                                                 \
        gated_rms_norm_q8_kernel<__tw, __tg><<<blocks, 256, 0, stream>>>                                \
        (                                                                                               \
            (const bfloat16*) x.data_ptr(), (const __tw*) w.data_ptr(), y_ptr, (const __tg*) g.data_ptr(), \
            epsilon, rows, heads, constant_bias, gate_first, gate_act, q, fo                            \
        );
         __(kFloat,    float,    kFloat,    float)
    else __(kFloat,    float,    kBFloat16, bfloat16)
    else __(kBFloat16, bfloat16, kFloat,    float)
    else __(kBFloat16, bfloat16, kBFloat16, bfloat16)
    else TORCH_CHECK(false, "gated_rms_norm_q8: unsupported dtypes");
    #undef __

    cuda_check(cudaPeekAtLastError());
}
