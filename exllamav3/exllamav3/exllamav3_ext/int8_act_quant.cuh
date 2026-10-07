#pragma once

// INT8 activation quantization of one (row, 128-K block) by one warp, for the sm_120 INT8 prefill GEMMs
// (igemm_tma.cu): h = H128 . (x * suh) / sqrt(128) in fp32 (natural-order Sylvester, as had_r_128), sa = max |h| / 127,
// xq = round(h / sa). Lane l holds the block's elements 4l .. 4l + 3 exactly as stored in fp16 (v) and the matching
// suh entries (s). The one definition used by the standalone quantizers (quant_act_kernel, quant_act_multi_kernel) and
// by every producer kernel that emits the operand directly (fused prefill epilogues / norms, see the fork's
// docs/research/23-int8-prefill-fusions.md), so all of them produce bit-identical operands for the same fp16 input.

#include <cuda_fp16.h>
#include "util.cuh"
#include "quant/hadamard_inner.cuh"

// Returns the lane's four INT8 values packed little-endian (element 4l in the low byte) and the block scale
// (identical in every lane)
__device__ __forceinline__ uint32_t int8_quant_block128(const half4 v, const half4 s, const int lane, float& scale)
{
    float v0 = __low2float(v.x) * __low2float(s.x);
    float v1 = __high2float(v.x) * __high2float(s.x);
    float v2 = __low2float(v.y) * __low2float(s.y);
    float v3 = __high2float(v.y) * __high2float(s.y);
    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    constexpr float r = 0.08838834764831845f;
    h0 *= r; h1 *= r; h2 *= r; h3 *= r;
    float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
    #pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    auto q8 = [&] (float h) { return (uint32_t) (max(-127, min(127, __float2int_rn(h * inv))) & 0xff); };
    scale = amax / 127.f;
    return q8(h0) | (q8(h1) << 8) | (q8(h2) << 16) | (q8(h3) << 24);
}

// Quantize and store: xq_blk = &xq[m, kb * 128], sa_entry = &sa[kb, row index of m in the scale layout]
__device__ __forceinline__ void int8_quant_block128_store(const half4 v, const half4 s, const int lane,
                                                          int8_t* __restrict__ xq_blk, float* __restrict__ sa_entry)
{
    float scale;
    const uint32_t w = int8_quant_block128(v, s, lane, scale);
    reinterpret_cast<uint32_t*>(xq_blk)[lane] = w;
    if (lane == 0) *sa_entry = scale;
}
