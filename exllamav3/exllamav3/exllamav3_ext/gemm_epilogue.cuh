#pragma once

// Post-accumulate epilogue hooks for the prefill (reconstruct-path) GEMMs, shared by any kernel whose consumer warps
// hold m16n8 C fragments (fp16 mma.m16n8k16, int8 mma.m16n8k32 after scaling to fp32, ...): every thread owns pairs
// of adjacent output columns (col, col + 1) of one row, given here as two fp32 accumulator values v0, v1.
//
//   EPI_F16      C = half(acc)
//   EPI_F32      C = acc
//   EPI_F32_ADD  C = C + acc (fp32): the residual add `x += y`, bit-identical to an EPI_F32 GEMM + torch add
//   EPI_SWIGLU   the CTA holds a gate tile and the matching up tile (same output columns); the gate warps stage
//                half(acc_gate) through shared memory (swiglu_stage_put), the up warps finish with
//                C = silu(half(acc_gate)) * half(acc_up) (swiglu_pair), bit-identical to two EPI_F16 GEMMs +
//                silu_mul (act_mul_kernel_h, including the act_limit clamps)
//
// Kernels call epi_store_pair() for the plain epilogues and, for SwiGLU: a consumer-only named barrier, gate warps
// swiglu_stage_put(), barrier, up warps swiglu_stage_get() + swiglu_pair() + a half2 store.

#include <cuda_fp16.h>

namespace gemm_epi
{

enum { EPI_F16 = 0, EPI_F32 = 1, EPI_F32_ADD = 2, EPI_SWIGLU = 3 };

// Must match _silu(half2) in activation_kernels.cuh exactly
__device__ __forceinline__ half2 silu_h2(half2 x)
{
    half2 one = __float2half2_rn(1.0f);
    half2 neg_x = __hneg2(x);
    half2 e = h2exp(neg_x);
    half2 sum = __hadd2(one, e);
    half2 r = h2rcp(sum);
    half2 result = __hmul2(x, r);
    return result;
}

// act_mul_kernel_h<ACT_SILU> on one half2 pair (gate g2, up u2)
__device__ __forceinline__ half2 swiglu_pair(half2 g2, half2 u2, float act_limit)
{
    half2 x2 = silu_h2(g2);
    if (act_limit != 0.0f)
    {
        u2 = __hmax2(u2, __float2half2_rn(-act_limit));
        u2 = __hmin2(u2, __float2half2_rn(act_limit));
        x2 = __hmin2(x2, __float2half2_rn(act_limit));
    }
    return __hmul2(x2, u2);
}

// Plain epilogues: store (or accumulate) one column pair. c points at C[row, col].
template <int EPI>
__device__ __forceinline__ void epi_store_pair(void* c, float v0, float v1)
{
    if constexpr (EPI == EPI_F32_ADD)
    {
        float2* p = reinterpret_cast<float2*>(c);
        const float2 r = *p;
        *p = make_float2(r.x + v0, r.y + v1);
    }
    else if constexpr (EPI == EPI_F32)
    {
        *reinterpret_cast<float2*>(c) = make_float2(v0, v1);
    }
    else
    {
        *reinterpret_cast<half2*>(c) = __floats2half2_rn(v0, v1);
    }
}

// SwiGLU staging buffer: [rows][cols / 2] 32-bit words with a row pitch of cols / 2 + 4 words, which makes the
// fragment pattern (8 rows x 4 column pairs per warp instruction) bank-conflict free.
template <int COLS>
struct SwigluStage
{
    static constexpr int PITCH = COLS / 2 + 4;
    static constexpr int bytes(int rows) { return rows * PITCH * 4; }
};

template <int COLS>
__device__ __forceinline__ void swiglu_stage_put(uint32_t* xs, int r, int c, float v0, float v1)
{
    half2 v = __floats2half2_rn(v0, v1);
    xs[r * SwigluStage<COLS>::PITCH + c / 2] = *reinterpret_cast<uint32_t*>(&v);
}

template <int COLS>
__device__ __forceinline__ half2 swiglu_stage_get(const uint32_t* xs, int r, int c)
{
    uint32_t w = xs[r * SwigluStage<COLS>::PITCH + c / 2];
    return *reinterpret_cast<half2*>(&w);
}

} // namespace gemm_epi
