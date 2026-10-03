#pragma once

// Shared device helpers for the 8-bit quantized-cache attention kernels (qattn_decode.cu,
// qattn_prefill.cu).
//
// Cache format (cache/q_cache_kernels.cuh): per token and kv head, groups of 32 values are rotated
// by H32 / sqrt(32), scaled by their absmax s (one fp16 per group) and quantized on the midpoint
// grid. At 8 bits a group is 32 plain bytes, raw = clamp(floor(v / s * 128 + 128), 0, 255), and
// dequantizes to (raw - 127.5) * s / 128. The rotation is orthonormal and block-diagonal, so the
// kernels work in the rotated domain: q is rotated once, the output once at the end.

#include <cuda_fp16.h>
#include <cstdint>

namespace qattn {

constexpr int PAGE = 256;
constexpr float NEG_INF = -__builtin_huge_valf();

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16-byte async copy, zero-filled when !valid (src-size 0: nothing is read)
__device__ __forceinline__ void cp_async16_zfill(void* smem, const void* gmem, bool valid)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}

// 8-byte async copy (.ca: .cg only takes 16), zero-filled when !valid
__device__ __forceinline__ void cp_async8_zfill(void* smem, const void* gmem, bool valid)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_u32(smem)), "l"(gmem), "r"(valid ? 8 : 0));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int n>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(n)); }

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}

// D = A(u8, 16x32 row) * B(s8, 32x8 col) + C, exact int32 accumulation
__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const int (&c)[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// D = A(s8, 16x32 row) * B(u8, 32x8 col) + C
__device__ __forceinline__ void mma_s8u8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const int (&c)[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// D = A(f16, 16x16 row) * B(f16, 16x8 col) + C, fp32 accumulation
__device__ __forceinline__ void mma_f16_f32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// D = A(f16) * B(f16) + C, fp16 accumulation (full rate on GeForce)
__device__ __forceinline__ void mma_f16_f16(uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t x)
{
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel)
{
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ uint32_t h2_as_u32(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ half2 u32_as_h2(uint32_t u) { return *reinterpret_cast<half2*>(&u); }

// Two raw cache bytes (byte 0/1 of x for lo, byte 2/3 for hi) -> half2 of (raw - 128), exact:
// 0x64XX is the fp16 1024 + XX
__device__ __forceinline__ half2 bytes_lo_to_c(uint32_t x)
{
    return __hsub2(u32_as_h2(prmt(x, 0x64646464u, 0x4140u)), __float2half2_rn(1152.0f));
}
__device__ __forceinline__ half2 bytes_hi_to_c(uint32_t x)
{
    return __hsub2(u32_as_h2(prmt(x, 0x64646464u, 0x4342u)), __float2half2_rn(1152.0f));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi)
{
    return h2_as_u32(__floats2half2_rn(lo, hi));
}

// In-register butterfly H2 stage
__device__ __forceinline__ void bfly(float& a, float& b)
{
    float s = a + b;
    float d = a - b;
    a = s;
    b = d;
}

// Butterfly stage across lanes (partner lane ^ mask); the lane with the mask bit set takes a - b
__device__ __forceinline__ float bfly_x(float v, int mask, int lane)
{
    float p = __shfl_xor_sync(0xffffffffu, v, mask);
    return (lane & mask) ? (p - v) : (v + p);
}

}  // namespace qattn
