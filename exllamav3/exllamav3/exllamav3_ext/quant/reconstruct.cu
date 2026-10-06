#include <cuda_fp16.h>
#include "reconstruct.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "bits_k.cuh"
#include "hadamard_inner.cuh"
#include "../igemm_layout.cuh"
#include <cstdlib>
#include <algorithm>

template <int K, int cb, bool HALF = false>
__device__ __forceinline__
void reconstruct_tile
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);  // in uint16s

    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int k = blockIdx.y;
    int n = blockIdx.x * 8;
    int tiles_n = gridDim.x;
    int out_blocks_n = tiles_n * 8;

    // Load packed 16*128 tile
    __shared__ uint32_t s_packed[8][packed_size / 2];
    g_packed += (k * packed_blocks_n + packed_n_offset + n) * packed_size;
    if (t < packed_size)
        ((int4*) s_packed)[t] = ((int4*) g_packed)[t];
    __syncthreads();

    // Dequant
    register FragB frag[2];
    dq_dispatch<K, cb, HALF>(s_packed[warp_id], lane_id * 8, frag[0], frag[1]);

    // Shuffle from tensor core layout to row major tile
//    __shared__ half tile[16 * 8 * 16];
    __shared__ half2 tile[16][8][8];

    half2 n0 = __shfl_down_sync(0xFFFFFFFF, frag[0][0], 4, 32);
    half2 n1 = __shfl_down_sync(0xFFFFFFFF, frag[0][1], 4, 32);
    half2 n2 = __shfl_down_sync(0xFFFFFFFF, frag[1][0], 4, 32);
    half2 n3 = __shfl_down_sync(0xFFFFFFFF, frag[1][1], 4, 32);

    if (!(lane_id & 4))
    {
        half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
        half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
        half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
        half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
        half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
        half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
        half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
        half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
        int r0 = (lane_id % 4) * 2;
        int r1 = r0 + 1;
        int r2 = r0 + 8;
        int r3 = r0 + 9;
        int c0 = lane_id / 8;
        int c1 = c0 + 4;
        tile[r0][warp_id][c0] = m0;
        tile[r1][warp_id][c0] = m1;
        tile[r2][warp_id][c0] = m2;
        tile[r3][warp_id][c0] = m3;
        tile[r0][warp_id][c1] = m4;
        tile[r1][warp_id][c1] = m5;
        tile[r2][warp_id][c1] = m6;
        tile[r3][warp_id][c1] = m7;
    }
    __syncthreads();

    // Store unpacked tile
    int r = t / 16;
    int c = t % 16;
    int4* tile_int4 = (reinterpret_cast<int4*> (tile));
    int4* out_int4 = ((int4*) g_unpacked) + (k * 16 + r) * 2 * out_blocks_n + n * 2 + c;
    *out_int4 = tile_int4[t];
}

template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(256)
void reconstruct_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset
)
{
    reconstruct_tile<K, cb, HALF>(g_unpacked, g_packed, packed_blocks_n, packed_n_offset);
}

// Batched variant: blockIdx.z selects the matrix from a pointer table, outputs are consecutive
// [k, n] slabs out_stride halfs apart. Whole matrices only.
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(256)
void reconstruct_batch_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* const* __restrict__ packed_ptrs,
    int packed_blocks_n,
    size_t out_stride
)
{
    int b = blockIdx.z;
    reconstruct_tile<K, cb, HALF>(g_unpacked + (size_t) b * out_stride, packed_ptrs[b], packed_blocks_n, 0);
}

// Index cb * 8 + K - 1 for integer K; 24 + K - 1 for the half-integer rates 1.5 / 2.5 / 3.5 (mul1 only)
#define __(i, cb) reconstruct_batch_kernel<i, cb>
constexpr auto reconstruct_batch_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_batch_kernel<1, 2, true>, reconstruct_batch_kernel<2, 2, true>, reconstruct_batch_kernel<3, 2, true>
};
#undef __

// Index cb * 8 + K - 1 for integer K; 24 + K - 1 for the half-integer rates 1.5 / 2.5 / 3.5 (mul1 only)
#define __(i, cb) reconstruct_kernel<i, cb>
constexpr auto reconstruct_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_kernel<1, 2, true>, reconstruct_kernel<2, 2, true>, reconstruct_kernel<3, 2, true>
};
#undef __

/*
Reconstruct encoded+packed tensor
*/
void reconstruct_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // The kernel-instance tables hold 24 entries: K in 1..8 x {plain, mcg, mul1}.
    // K is derived from the checkpoint (trellis.shape[-1] // 16), so an untrusted
    // model file can drive cbi outside the table and launch whatever pointer lies
    // there. Bound both the input and the computed index.
    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK_DTYPE(unpacked, kHalf);

    int rows = packed.size(0);
    int packed_cols = packed.size(1);

    if (unpacked.numel() == 0)
        return;

    TORCH_CHECK(unpacked.size(1) % 128 == 0, "unpacked N dimension must be divisible by 128");
    TORCH_CHECK(n_offset % 128 == 0, "n_offset must be divisible by 128");
    TORCH_CHECK(n_offset >= 0, "n_offset must be non-negative");
    TORCH_CHECK(n_offset + unpacked.size(1) <= packed.size(1) * 16, "reconstruct slice exceeds packed tensor bounds");

    int cols = unpacked.size(1) / 16;
    int packed_n_offset = n_offset / 16;

    dim3 blockDim(256);
    dim3 gridDim(cols / 8, rows);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    reconstruct_kernel_instances[cbi]<<<gridDim, blockDim, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        packed_cols,
        packed_n_offset
    );
    cuda_check(cudaPeekAtLastError());
}


// Fused reconstruct + both-side Hadamard: emits W = diag(suh) . H128 . W_hat . H128 . diag(svh)
// (per 128x128 tile, 1/sqrt(128) per side), i.e. the ORIGINAL-basis weights, so the hgemm
// prefill path can run on the raw input with no standalone input/output had_r_128 launches.
//
// 128x128 tile lives in shared memory with an XOR swizzle on the half4 chunk index
// (chunk ^= (row >> 2) & 31) making all phases bank-conflict-free except the 16-lane dequant
// scatter; both transforms reuse the natural-order Sylvester butterfly (symmetric, so
// column-then-row order is H W H).
#define RH_THREADS 256

// Load one packed 128x128 tile (k block kb, n block nb) and dequantize it into the swizzled shared tile
// (stile[R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p] = half pair q, element p of row R; R = k, q * 2 + p = n)
template <int K, int cb, bool HALF>
__device__ __forceinline__
void rh_load_dequant
(
    const uint16_t* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset,
    uint32_t (*s_packed)[8][(16 * K + (HALF ? 8 : 0)) / 2],
    half2* stile
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int kb = blockIdx.y;
    int n = blockIdx.x * 8;

    auto tix = [&] (int R, int q, int p)
    {
        return R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p;
    };

    constexpr int j_int4 = packed_size / 8;
    for (int u = t; u < 8 * 8 * j_int4; u += RH_THREADS)
    {
        int j = u / (8 * j_int4);
        int r = u % (8 * j_int4);
        const uint16_t* gp = g_packed +
            ((size_t) ((kb * 8 + j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) s_packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    for (int jj = 0; jj < 8 * 8 / (RH_THREADS / 32); ++jj)
    {
        int j = (warp_id / 8) * (8 / (RH_THREADS / 256)) + jj;
        int wn = warp_id % 8;
        register FragB frag[2];
        dq_dispatch<K, cb, HALF>(s_packed[j][wn], lane_id * 8, frag[0], frag[1]);

        half2 n0 = __shfl_down_sync(0xFFFFFFFF, frag[0][0], 4, 32);
        half2 n1 = __shfl_down_sync(0xFFFFFFFF, frag[0][1], 4, 32);
        half2 n2 = __shfl_down_sync(0xFFFFFFFF, frag[1][0], 4, 32);
        half2 n3 = __shfl_down_sync(0xFFFFFFFF, frag[1][1], 4, 32);

        if (!(lane_id & 4))
        {
            half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
            half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
            half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
            half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
            half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
            half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
            half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
            half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
            int r0 = j * 16 + (lane_id % 4) * 2;
            int r1 = r0 + 1;
            int r2 = r0 + 8;
            int r3 = r0 + 9;
            int c0 = lane_id / 8;
            int q0 = (wn * 8 + c0) >> 1, p0 = c0 & 1;
            int q1 = (wn * 8 + c0 + 4) >> 1, p1 = c0 & 1;
            stile[tix(r0, q0, p0)] = m0;
            stile[tix(r1, q0, p0)] = m1;
            stile[tix(r2, q0, p0)] = m2;
            stile[tix(r3, q0, p0)] = m3;
            stile[tix(r0, q1, p1)] = m4;
            stile[tix(r1, q1, p1)] = m5;
            stile[tix(r2, q1, p1)] = m6;
            stile[tix(r3, q1, p1)] = m7;
        }
    }
    __syncthreads();
}

template <int K, int cb, bool HALF = false>
__device__ __forceinline__
void reconstruct_had_tile
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    constexpr float r_scale = 0.08838834764831845f;

    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int kb = blockIdx.y;
    int nb = blockIdx.x;
    int n = nb * 8;
    int row_len = gridDim.x * 128;

    __shared__ uint32_t s_packed[8][8][packed_size / 2];
    __shared__ half2 stile[128 * 64];
    rh_load_dequant<K, cb, HALF>(g_packed, packed_blocks_n, packed_n_offset, s_packed, stile);

    const half2 rs2 = __float2half2_rn(r_scale);
    constexpr int CHUNKS_PW = 32 / (RH_THREADS / 32);
    #pragma unroll
    for (int qq = 0; qq < CHUNKS_PW; ++qq)
    {
        int q = warp_id * CHUNKS_PW + qq;
        int qs = q ^ lane_id;
        // a[i]/b[i]: 4 columns x row (4 * lane + i), all four rows share swizzle == lane
        half2 a[4], b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            half4 v = *((const half4*) (stile + (lane_id * 4 + i) * 64 + qs * 2));
            a[i] = v.x;
            b[i] = v.y;
        }
        // butterfly over the 4 rows, two columns at a time, fp16 with pre-applied scale
        #pragma unroll
        for (int x = 0; x < 2; ++x)
        {
            half2* v = x == 0 ? a : b;
            half2 s0 = __hadd2(v[0], v[1]), d0 = __hsub2(v[0], v[1]);
            half2 s1 = __hadd2(v[2], v[3]), d1 = __hsub2(v[2], v[3]);
            v[0] = __hmul2(__hadd2(s0, s1), rs2);
            v[1] = __hmul2(__hadd2(d0, d1), rs2);
            v[2] = __hmul2(__hsub2(s0, s1), rs2);
            v[3] = __hmul2(__hsub2(d0, d1), rs2);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = shuffle_had_h2x32(v[i], lane_id);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            half4 v;
            v.x = a[i];
            v.y = b[i];
            *((half4*) (stile + (lane_id * 4 + i) * 64 + qs * 2)) = v;
        }
    }
    __syncthreads();

    // Row transform fused with the store: after the lane butterfly, lane l holds the
    // FINAL columns 4l..4l+3 of row R. Apply the sign scales in registers and write the
    // coalesced 256-byte row directly.
    constexpr int ROWS_PW = 128 / (RH_THREADS / 32);
    const half4 sv4 = ((const half4*) svh)[nb * 32 + lane_id];
    #pragma unroll
    for (int rr = 0; rr < ROWS_PW; ++rr)
    {
        int R = warp_id * ROWS_PW + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        half2 v01 = stile[base];
        half2 v23 = stile[base + 1];
        float v0 = __low2float(v01), v1 = __high2float(v01);
        float v2 = __low2float(v23), v3 = __high2float(v23);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        half2 h01 = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
        half2 h23 = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
        h01 = shuffle_had_h2x32(h01, lane_id);
        h23 = shuffle_had_h2x32(h23, lane_id);
        half2 su2 = __half2half2(suh[kb * 128 + R]);
        half4 v;
        v.x = __hmul2(__hmul2(h01, su2), sv4.x);
        v.y = __hmul2(__hmul2(h23, su2), sv4.y);
        *((half4*) (g_unpacked + (size_t) (kb * 128 + R) * row_len + nb * 128 + lane_id * 4)) = v;
    }
}


template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    reconstruct_had_tile<K, cb, HALF>(g_unpacked, g_packed, suh, svh, packed_blocks_n, packed_n_offset);
}

// INT8 reconstruct for the sm_120 INT8 prefill GEMM, "half-rotated" basis: W_h = W_hat . H128 . diag(svh) (the
// N-side Hadamard and svh applied, the K side left in EXL3's rotated basis, where the activations are quantized).
// Each column n of a 128x128 tile (one 128-K block) is quantized symmetrically to INT8 with its own fp32 scale:
//   wq[n, k] = round(W_h[k, n] / sw[kb, n]),  sw[kb, n] = max_k |W_h[k, n]| / 127   (k in block kb)
// Output wq is [N, K] (K contiguous, the col-major B operand of mma.m16n8k32.s8), sw is [K / 128, N] fp32.
// The N-side transform is the fp16 row phase of reconstruct_had_tile (W_h rounded to fp16 before INT8 quantization,
// ~40x below the INT8 error). Pass 1 transforms the rows in place and takes the column absmax, pass 2 quantizes;
// the INT8 rows are written back into the shared tile and stored transposed as 128-byte columns.
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_int8h_kernel
(
    int8_t* __restrict__ g_wq,
    float* __restrict__ g_sw,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset,
    int size_k,
    int size_n,
    bool fo
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    constexpr float r_scale = 0.08838834764831845f;
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int kb = blockIdx.y;
    int nb = blockIdx.x;

    __shared__ uint32_t s_packed[8][8][packed_size / 2];
    __shared__ half2 stile[128 * 64];
    rh_load_dequant<K, cb, HALF>(g_packed, packed_blocks_n, packed_n_offset, s_packed, stile);

    // s_packed is dead now: reuse it for the column absmax (fp32 bits; non-negative floats order as uints)
    uint32_t* colmax = &s_packed[0][0][0];
    static_assert(8 * 8 * (packed_size / 2) >= 256, "colmax");
    if (t < 128) colmax[t] = 0;
    __syncthreads();

    // Pass 1: N-side transform of each row with exactly the arithmetic of reconstruct_had_tile's row phase (first
    // butterfly stage in fp32, then half2 shuffles, 1/sqrt(128) and svh in half2), written back in place; column absmax
    const half2 rs2 = __float2half2_rn(r_scale);
    const half4 sv4 = ((const half4*) svh)[nb * 32 + lane_id];
    constexpr int ROWS_PW = 128 / (RH_THREADS / 32);
    float amax[4] = {};
    for (int rr = 0; rr < ROWS_PW; ++rr)
    {
        int R = warp_id * ROWS_PW + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        half2 v01 = stile[base];
        half2 v23 = stile[base + 1];
        float v0 = __low2float(v01), v1 = __high2float(v01);
        float v2 = __low2float(v23), v3 = __high2float(v23);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        half2 h01 = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
        half2 h23 = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
        h01 = __hmul2(shuffle_had_h2x32(h01, lane_id), sv4.x);
        h23 = __hmul2(shuffle_had_h2x32(h23, lane_id), sv4.y);
        stile[base] = h01;
        stile[base + 1] = h23;
        amax[0] = fmaxf(amax[0], fabsf(__low2float(h01)));
        amax[1] = fmaxf(amax[1], fabsf(__high2float(h01)));
        amax[2] = fmaxf(amax[2], fabsf(__low2float(h23)));
        amax[3] = fmaxf(amax[3], fabsf(__high2float(h23)));
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) atomicMax(&colmax[lane_id * 4 + e], __float_as_uint(amax[e]));
    __syncthreads();

    float inv[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e)
    {
        float m = __uint_as_float(colmax[lane_id * 4 + e]);
        inv[e] = m > 0.0f ? 127.0f / m : 0.0f;
    }
    if (warp_id == 0)
    {
        float4 sc = make_float4(__uint_as_float(colmax[lane_id * 4 + 0]) / 127.0f,
                                __uint_as_float(colmax[lane_id * 4 + 1]) / 127.0f,
                                __uint_as_float(colmax[lane_id * 4 + 2]) / 127.0f,
                                __uint_as_float(colmax[lane_id * 4 + 3]) / 127.0f);
        float* sw_row = g_sw + (size_t) kb * size_n;
        if (fo)
        {
            const int n = nb * 128 + lane_id * 4;
            sw_row[igemm_fo_col(n + 0)] = sc.x; sw_row[igemm_fo_col(n + 1)] = sc.y;
            sw_row[igemm_fo_col(n + 2)] = sc.z; sw_row[igemm_fo_col(n + 3)] = sc.w;
        }
        else
            *((float4*) (sw_row + nb * 128 + lane_id * 4)) = sc;
    }

    // Pass 2: quantize; row R's 128 INT8 values go to bytes [R * 256, R * 256 + 128) of the shared tile, word index
    // (column / 4) ^ ((R >> 2) & 31) (conflict-free for both this store and the transposed reads below)
    uint32_t* sw32 = reinterpret_cast<uint32_t*>(stile);
    for (int rr = 0; rr < ROWS_PW; ++rr)
    {
        int R = warp_id * ROWS_PW + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        half2 h01 = stile[base];
        half2 h23 = stile[base + 1];
        float h[4] = { __low2float(h01), __high2float(h01), __low2float(h23), __high2float(h23) };
        uint32_t w = 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            int q = __float2int_rn(h[e] * inv[e]);
            q = max(-127, min(127, q));
            w |= ((uint32_t) (q & 0xff)) << (8 * e);
        }
        __syncwarp();   // every lane has read row R before it is overwritten
        sw32[R * 64 + (lane_id ^ ((R >> 2) & 31))] = w;
    }
    __syncthreads();

    // Transposed store: warp w writes columns w*16 .. w*16+15; lane l packs k = 4l..4l+3 (rows 4l..4l+3)
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(stile);
    #pragma unroll 4
    for (int cc = 0; cc < 16; ++cc)
    {
        int c = warp_id * 16 + cc;
        uint32_t w = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int R = lane_id * 4 + i;
            uint8_t b = sb[R * 256 + (((c >> 2) ^ ((R >> 2) & 31)) << 2) + (c & 3)];
            w |= ((uint32_t) b) << (8 * i);
        }
        *((uint32_t*) (g_wq + (size_t) (nb * 128 + c) * size_k + kb * 128 + lane_id * 4)) = w;
    }
}

#define __(i, cb) reconstruct_int8h_kernel<i, cb>
constexpr auto reconstruct_int8h_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_int8h_kernel<1, 2, true>, reconstruct_int8h_kernel<2, 2, true>, reconstruct_int8h_kernel<3, 2, true>
};
#undef __

// Same output as reconstruct_int8h_kernel (bit-identical wq / sw), restructured: warp w owns the 16-row band
// k = 16w .. 16w + 15 of the tile end to end. It loads that band's 8 packed 16x16 sub-tiles (one contiguous chunk),
// dequantizes them (same dq_dispatch per sub-tile) into its own rows of the swizzled tile, and runs the N-side row
// transform with only __syncwarp in between; the transformed rows stay in registers. One CTA barrier exchanges the
// per-warp column maxima, then each lane quantizes its 16 rows x 4 columns and transposes them with byte permutes;
// the column pieces are staged in shared memory and stored as whole 128-byte columns (no byte gathers).
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_int8h_v2_kernel
(
    int8_t* __restrict__ g_wq,
    float* __restrict__ g_sw,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset,
    int size_k,
    int size_n,
    bool fo,
    const float* __restrict__ kmix
)
{
    static_assert(RH_THREADS == 256, "one warp per 16-row band");
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);     // uint16 per 16x16 sub-tile; 2 * packed_size % 16 == 0
    constexpr float r_scale = 0.08838834764831845f;
    const int t = threadIdx.x;
    const int lane_id = t % 32;
    const int warp_id = t / 32;
    const int kb = blockIdx.y;
    const int nb = blockIdx.x;

    __shared__ uint32_t s_packed[8][8][packed_size / 2];
    __shared__ half2 stile[128 * 64];
    // Per-warp column maxima (as fp16: they are |fp16| values, exact) live in the warp's own packed buffer, dead
    // after its dequant (>= 256 bytes for every K)
    static_assert(8 * (packed_size / 2) * 4 >= 256, "wmax");
    auto wmax = [&] (int w) { return reinterpret_cast<half*>(&s_packed[w][0][0]); };

    auto tix = [&] (int R, int q, int p)
    {
        return R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p;
    };

    // Load: band j = warp_id, sub-tiles wn = 0..7 are consecutive in the packed tensor
    {
        const int4* gp = (const int4*) (g_packed +
            ((size_t) ((kb * 8 + warp_id) * packed_blocks_n + packed_n_offset + nb * 8)) * packed_size);
        int4* sp = (int4*) s_packed[warp_id];
        #pragma unroll
        for (int u = lane_id; u < packed_size; u += 32) sp[u] = gp[u];
    }
    __syncwarp();

    // Dequant (identical per-sub-tile code to rh_load_dequant, j = warp_id)
    #pragma unroll 2
    for (int wn = 0; wn < 8; ++wn)
    {
        const int j = warp_id;
        register FragB frag[2];
        dq_dispatch<K, cb, HALF>(s_packed[j][wn], lane_id * 8, frag[0], frag[1]);

        half2 n0 = __shfl_down_sync(0xFFFFFFFF, frag[0][0], 4, 32);
        half2 n1 = __shfl_down_sync(0xFFFFFFFF, frag[0][1], 4, 32);
        half2 n2 = __shfl_down_sync(0xFFFFFFFF, frag[1][0], 4, 32);
        half2 n3 = __shfl_down_sync(0xFFFFFFFF, frag[1][1], 4, 32);

        if (!(lane_id & 4))
        {
            half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
            half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
            half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
            half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
            half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
            half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
            half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
            half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
            int r0 = j * 16 + (lane_id % 4) * 2;
            int r1 = r0 + 1;
            int r2 = r0 + 8;
            int r3 = r0 + 9;
            int c0 = lane_id / 8;
            int q0 = (wn * 8 + c0) >> 1, p0 = c0 & 1;
            int q1 = (wn * 8 + c0 + 4) >> 1, p1 = c0 & 1;
            stile[tix(r0, q0, p0)] = m0;
            stile[tix(r1, q0, p0)] = m1;
            stile[tix(r2, q0, p0)] = m2;
            stile[tix(r3, q0, p0)] = m3;
            stile[tix(r0, q1, p1)] = m4;
            stile[tix(r1, q1, p1)] = m5;
            stile[tix(r2, q1, p1)] = m6;
            stile[tix(r3, q1, p1)] = m7;
        }
    }
    __syncwarp();

    // Optional K-side mix (shared activation quantization across sibling projections, see reconstruct_int8h):
    // every column of the tile becomes H . diag(kmix) . H . column (unnormalized natural-order H128 twice, kmix
    // carries the 1/128). Packed fp16 butterflies on column pairs (the N-side pass below is fp16 too; ~1e-3 relative
    // rounding vs ~8e-3 of the INT8 weight quantization). Warp w owns half2 columns 8w .. 8w + 7 in two passes of 4;
    // lane l holds rows 16 (l % 8) .. + 15 of half2 column l / 8: 4 butterfly stages in registers, 3 over the 8-lane
    // group; conflict-free smem access with the tile's swizzle.
    if (kmix)
    {
        __syncthreads();
        const int rb = lane_id & 7;
        half2 d[16];
        #pragma unroll
        for (int r = 0; r < 16; r += 4)
        {
            const float4 d4 = *reinterpret_cast<const float4*>(kmix + kb * 128 + rb * 16 + r);
            d[r] = __float2half2_rn(d4.x); d[r + 1] = __float2half2_rn(d4.y);
            d[r + 2] = __float2half2_rn(d4.z); d[r + 3] = __float2half2_rn(d4.w);
        }
        half2 sgn[3];
        #pragma unroll
        for (int b = 0; b < 3; ++b) sgn[b] = __float2half2_rn((rb >> b) & 1 ? -1.0f : 1.0f);
        auto hadamard = [&] (half2 (&x)[16])
        {
            #pragma unroll
            for (int st = 1; st < 16; st <<= 1)
                #pragma unroll
                for (int r = 0; r < 16; ++r)
                    if (!(r & st))
                    {
                        const half2 a = x[r], b = x[r + st];
                        x[r] = __hadd2(a, b); x[r + st] = __hsub2(a, b);
                    }
            #pragma unroll
            for (int b = 0; b < 3; ++b)
                #pragma unroll
                for (int r = 0; r < 16; ++r)
                {
                    const half2 pv = __shfl_xor_sync(0xffffffff, x[r], 1 << b);
                    x[r] = __hfma2(sgn[b], x[r], pv);
                }
        };
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass)
        {
            const int c2 = warp_id * 8 + pass * 4 + (lane_id >> 3);
            half2 x[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r)
            {
                const int R = rb * 16 + r;
                x[r] = stile[R * 64 + (((c2 >> 1) ^ ((R >> 2) & 31)) << 1) + (c2 & 1)];
            }
            hadamard(x);
            #pragma unroll
            for (int r = 0; r < 16; ++r) x[r] = __hmul2(x[r], d[r]);
            hadamard(x);
            #pragma unroll
            for (int r = 0; r < 16; ++r)
            {
                const int R = rb * 16 + r;
                stile[R * 64 + (((c2 >> 1) ^ ((R >> 2) & 31)) << 1) + (c2 & 1)] = x[r];
            }
        }
        __syncthreads();
    }

    // Pass 1: N-side row transform (exactly reconstruct_int8h_kernel's arithmetic), rows kept in registers
    const half2 rs2 = __float2half2_rn(r_scale);
    const half4 sv4 = ((const half4*) svh)[nb * 32 + lane_id];
    half2 hv[16][2];
    float amax[4] = {};
    #pragma unroll
    for (int rr = 0; rr < 16; ++rr)
    {
        int R = warp_id * 16 + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        half2 v01 = stile[base];
        half2 v23 = stile[base + 1];
        float v0 = __low2float(v01), v1 = __high2float(v01);
        float v2 = __low2float(v23), v3 = __high2float(v23);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        half2 h01 = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
        half2 h23 = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
        h01 = __hmul2(shuffle_had_h2x32(h01, lane_id), sv4.x);
        h23 = __hmul2(shuffle_had_h2x32(h23, lane_id), sv4.y);
        hv[rr][0] = h01;
        hv[rr][1] = h23;
        amax[0] = fmaxf(amax[0], fabsf(__low2float(h01)));
        amax[1] = fmaxf(amax[1], fabsf(__high2float(h01)));
        amax[2] = fmaxf(amax[2], fabsf(__low2float(h23)));
        amax[3] = fmaxf(amax[3], fabsf(__high2float(h23)));
    }
    {
        half4 hm;
        hm.x = __floats2half2_rn(amax[0], amax[1]);
        hm.y = __floats2half2_rn(amax[2], amax[3]);
        *((half4*) (wmax(warp_id) + lane_id * 4)) = hm;
    }
    __syncthreads();

    float m[4] = {};
    #pragma unroll
    for (int w = 0; w < 8; ++w)
    {
        half4 v = *((const half4*) (wmax(w) + lane_id * 4));
        m[0] = fmaxf(m[0], __low2float(v.x)); m[1] = fmaxf(m[1], __high2float(v.x));
        m[2] = fmaxf(m[2], __low2float(v.y)); m[3] = fmaxf(m[3], __high2float(v.y));
    }
    float inv[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) inv[e] = m[e] > 0.0f ? 127.0f / m[e] : 0.0f;
    if (warp_id == 0)
    {
        float* sw_row = g_sw + (size_t) kb * size_n;
        if (fo)
        {
            const int n = nb * 128 + lane_id * 4;
            #pragma unroll
            for (int e = 0; e < 4; ++e) sw_row[igemm_fo_col(n + e)] = m[e] / 127.0f;
        }
        else
            *((float4*) (sw_row + nb * 128 + lane_id * 4)) =
                make_float4(m[0] / 127.0f, m[1] / 127.0f, m[2] / 127.0f, m[3] / 127.0f);
    }

    // Pass 2: quantize (row word: byte e = column lane * 4 + e), 4x4 byte transposes, 16-byte column stores
    uint32_t wr[16];
    #pragma unroll
    for (int rr = 0; rr < 16; ++rr)
    {
        float h[4] = { __low2float(hv[rr][0]), __high2float(hv[rr][0]), __low2float(hv[rr][1]), __high2float(hv[rr][1]) };
        uint32_t w = 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            int q = __float2int_rn(h[e] * inv[e]);
            q = max(-127, min(127, q));
            w |= ((uint32_t) (q & 0xff)) << (8 * e);
        }
        wr[rr] = w;
    }
    uint32_t col[4][4];     // col[e][a]: column e, rows 4a .. 4a + 3
    #pragma unroll
    for (int a = 0; a < 4; ++a)
    {
        uint32_t t0 = __byte_perm(wr[4 * a + 0], wr[4 * a + 1], 0x5140);
        uint32_t t1 = __byte_perm(wr[4 * a + 0], wr[4 * a + 1], 0x7362);
        uint32_t t2 = __byte_perm(wr[4 * a + 2], wr[4 * a + 3], 0x5140);
        uint32_t t3 = __byte_perm(wr[4 * a + 2], wr[4 * a + 3], 0x7362);
        col[0][a] = __byte_perm(t0, t2, 0x5410);
        col[1][a] = __byte_perm(t0, t2, 0x7632);
        col[2][a] = __byte_perm(t1, t3, 0x5410);
        col[3][a] = __byte_perm(t1, t3, 0x7632);
    }
    // Stage the transposed INT8 tile in the (now dead) fp16 tile: column c's 128 bytes at c * 128, 16-byte chunk
    // j (rows 16j .. 16j + 15) at position j ^ ((c >> 2) & 7) (conflict-free writes and reads), then store whole
    // 128-byte columns (one warp instruction = 4 columns)
    uint8_t* st8 = reinterpret_cast<uint8_t*>(stile);
    #pragma unroll
    for (int e = 0; e < 4; ++e)
    {
        const int c = lane_id * 4 + e;
        *((int4*) (st8 + c * 128 + ((warp_id ^ ((c >> 2) & 7)) << 4))) =
            make_int4((int) col[e][0], (int) col[e][1], (int) col[e][2], (int) col[e][3]);
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it)
    {
        const int c = warp_id * 16 + it * 4 + (lane_id >> 3);
        const int j = lane_id & 7;
        *((int4*) (g_wq + (size_t) (nb * 128 + c) * size_k + kb * 128 + j * 16)) =
            *((const int4*) (st8 + c * 128 + ((j ^ ((c >> 2) & 7)) << 4)));
    }
}

#define __(i, cb) reconstruct_int8h_v2_kernel<i, cb>
constexpr auto reconstruct_int8h_v2_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_int8h_v2_kernel<1, 2, true>, reconstruct_int8h_v2_kernel<2, 2, true>, reconstruct_int8h_v2_kernel<3, 2, true>
};
#undef __


// Batched variant: blockIdx.z selects the matrix from per-matrix pointer tables, the outputs
// are consecutive [k, n] slabs out_stride halfs apart. Whole matrices only (no n slicing).
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_batch_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* const* __restrict__ packed_ptrs,
    const half* const* __restrict__ suh_ptrs,
    const half* const* __restrict__ svh_ptrs,
    int packed_blocks_n,
    size_t out_stride
)
{
    int b = blockIdx.z;
    reconstruct_had_tile<K, cb, HALF>
    (
        g_unpacked + (size_t) b * out_stride,
        packed_ptrs[b],
        suh_ptrs[b],
        svh_ptrs[b],
        packed_blocks_n,
        0
    );
}

// Index cb * 8 + K - 1 for integer K; 24 + K - 1 for the half-integer rates 1.5 / 2.5 / 3.5 (mul1 only)
#define __(i, cb) reconstruct_had_batch_kernel<i, cb>
constexpr auto reconstruct_had_batch_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_had_batch_kernel<1, 2, true>, reconstruct_had_batch_kernel<2, 2, true>, reconstruct_had_batch_kernel<3, 2, true>
};
#undef __

// Index cb * 8 + K - 1 for integer K; 24 + K - 1 for the half-integer rates 1.5 / 2.5 / 3.5 (mul1 only)
#define __(i, cb) reconstruct_had_kernel<i, cb>
constexpr auto reconstruct_had_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_had_kernel<1, 2, true>, reconstruct_had_kernel<2, 2, true>, reconstruct_had_kernel<3, 2, true>
};
#undef __

/*
Reconstruct in the original (unrotated) basis: fused suh/H/W_hat/H/svh. Both dims must be
multiples of 128. n_offset slices along n; svh must be pre-offset by the caller.
*/
void reconstruct_had_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    at::Tensor suh,
    at::Tensor svh,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // The kernel-instance tables hold 24 entries: K in 1..8 x {plain, mcg, mul1}.
    // K is derived from the checkpoint (trellis.shape[-1] // 16), so an untrusted
    // model file can drive cbi outside the table and launch whatever pointer lies
    // there. Bound both the input and the computed index.
    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DTYPE(suh, kHalf);
    TORCH_CHECK_DTYPE(svh, kHalf);

    if (unpacked.numel() == 0)
        return;

    TORCH_CHECK(unpacked.size(0) % 128 == 0, "reconstruct_had: K dimension must be divisible by 128");
    TORCH_CHECK(unpacked.size(1) % 128 == 0, "reconstruct_had: N dimension must be divisible by 128");
    TORCH_CHECK(n_offset % 128 == 0, "n_offset must be divisible by 128");
    TORCH_CHECK(n_offset >= 0, "n_offset must be non-negative");
    TORCH_CHECK(n_offset + unpacked.size(1) <= packed.size(1) * 16, "reconstruct slice exceeds packed tensor bounds");
    TORCH_CHECK(suh.numel() >= unpacked.size(0), "reconstruct_had: suh size");
    TORCH_CHECK(svh.numel() >= unpacked.size(1), "reconstruct_had: svh size");

    dim3 blockDim(256);
    dim3 gridDim(unpacked.size(1) / 128, unpacked.size(0) / 128);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_had_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    reconstruct_had_kernel_instances[cbi]<<<gridDim, RH_THREADS, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        (const half*) suh.data_ptr(),
        (const half*) svh.data_ptr(),
        packed.size(1),
        (int) (n_offset / 16)
    );
    cuda_check(cudaPeekAtLastError());
}

void reconstruct
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1
)
{
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 1, 16);
    reconstruct_slice(unpacked, packed, K_, mcg, mul1, 0);
}


/*
Batched reconstruct_had over B whole matrices of one shape: unpacked is [B, k, n] fp16
(contiguous), packed_ptrs / suh_ptrs / svh_ptrs are int64 device tensors of B addresses of
[k/16, n/16, 16K] trellis tensors and their k-length suh / n-length svh vectors. One launch
dequantizes all B matrices into the original basis (see reconstruct_had_slice).
*/
void reconstruct_had_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    at::Tensor suh_ptrs,
    at::Tensor svh_ptrs,
    float K_,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK(unpacked.is_contiguous(), "reconstruct_had_batch: unpacked must be contiguous");
    TORCH_CHECK_DTYPE(packed_ptrs, kLong);
    TORCH_CHECK_DTYPE(suh_ptrs, kLong);
    TORCH_CHECK_DTYPE(svh_ptrs, kLong);
    TORCH_CHECK(packed_ptrs.device() == unpacked.device(), "reconstruct_had_batch: pointer tables must be on the output device");
    TORCH_CHECK(packed_ptrs.is_contiguous() && suh_ptrs.is_contiguous() && svh_ptrs.is_contiguous(),
                "reconstruct_had_batch: pointer tables must be contiguous");

    int batch = unpacked.size(0);
    int k = unpacked.size(1);
    int n = unpacked.size(2);
    TORCH_CHECK(packed_ptrs.numel() >= batch && suh_ptrs.numel() >= batch && svh_ptrs.numel() >= batch,
                "reconstruct_had_batch: pointer table too short");
    if (!batch || !unpacked.numel())
        return;
    TORCH_CHECK(k % 128 == 0, "reconstruct_had_batch: K dimension must be divisible by 128");
    TORCH_CHECK(n % 128 == 0, "reconstruct_had_batch: N dimension must be divisible by 128");

    dim3 blockDim(RH_THREADS);
    dim3 gridDim(n / 128, k / 128, batch);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_had_batch_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    reconstruct_had_batch_kernel_instances[cbi]<<<gridDim, blockDim, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t* const*) packed_ptrs.data_ptr(),
        (const half* const*) suh_ptrs.data_ptr(),
        (const half* const*) svh_ptrs.data_ptr(),
        n / 16,
        (size_t) k * n
    );
    cuda_check(cudaPeekAtLastError());
}


/*
Batched reconstruct over B whole matrices of one shape: unpacked is [B, k, n] fp16 (contiguous),
packed_ptrs an int64 device tensor of B addresses of [k/16, n/16, 16K] trellis tensors. One
launch dequantizes all B matrices (rotated basis, as reconstruct).
*/
void reconstruct_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    float K_,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK(unpacked.is_contiguous(), "reconstruct_batch: unpacked must be contiguous");
    TORCH_CHECK_DTYPE(packed_ptrs, kLong);
    TORCH_CHECK(packed_ptrs.device() == unpacked.device(), "reconstruct_batch: pointer table must be on the output device");
    TORCH_CHECK(packed_ptrs.is_contiguous(), "reconstruct_batch: pointer table must be contiguous");

    int batch = unpacked.size(0);
    int k = unpacked.size(1);
    int n = unpacked.size(2);
    TORCH_CHECK(packed_ptrs.numel() >= batch, "reconstruct_batch: pointer table too short");
    if (!batch || !unpacked.numel())
        return;
    TORCH_CHECK(k % 16 == 0, "reconstruct_batch: K dimension must be divisible by 16");
    TORCH_CHECK(n % 128 == 0, "reconstruct_batch: N dimension must be divisible by 128");

    dim3 blockDim(256);
    dim3 gridDim(n / 128, k / 16, batch);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_batch_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    reconstruct_batch_kernel_instances[cbi]<<<gridDim, blockDim, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t* const*) packed_ptrs.data_ptr(),
        n / 16,
        (size_t) k * n
    );
    cuda_check(cudaPeekAtLastError());
}


/*
INT8 reconstruct (half-rotated basis, see reconstruct_int8h_kernel): wq [N, K] int8, sw [K / 128, N] fp32 from the
trellis of a [K, N] EXL3 tensor; both dims multiples of 128. sw is in the GEMM's block-scale layout (igemm_layout.cuh). n_offset slices along n (svh pre-offset by the caller,
wq / sw hold only the slice).
kmix (optional, fp32 [K]): weights for an activation operand quantized in a sibling projection's basis (shared
activation quantization): with d = suh_self / suh_ref, x * suh_self . H = (x * suh_ref . H) . H diag(d) H per 128-K
block, so each 128-K block of the weight is premultiplied by H diag(d) H (kmix = d / 128 for the unnormalized H).
*/
void reconstruct_int8h
(
    at::Tensor wq,
    at::Tensor sw,
    at::Tensor packed,
    at::Tensor svh,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset,
    c10::optional<at::Tensor> kmix
)
{
    const at::cuda::OptionalCUDAGuard device_guard(wq.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK(wq.dtype() == at::kChar, "reconstruct_int8h: wq must be int8");
    if (kmix.has_value())
    {
        TORCH_CHECK_DTYPE((*kmix), kFloat);
        TORCH_CHECK(kmix->is_contiguous() && kmix->numel() == wq.size(1) && kmix->device() == wq.device(),
                    "reconstruct_int8h: kmix must be fp32 [K] on the weight's device");
    }
    TORCH_CHECK_DTYPE(sw, kFloat);
    TORCH_CHECK_DTYPE(svh, kHalf);
    TORCH_CHECK(wq.dim() == 2 && sw.dim() == 2 && wq.is_contiguous() && sw.is_contiguous(), "reconstruct_int8h: layout");
    int size_n = wq.size(0);
    int size_k = wq.size(1);
    TORCH_CHECK(size_k == packed.size(0) * 16, "reconstruct_int8h: K mismatch");
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK(size_k % 128 == 0 && size_n % 128 == 0, "reconstruct_int8h: dims must be divisible by 128");
    TORCH_CHECK(sw.size(0) == size_k / 128 && sw.size(1) == size_n, "reconstruct_int8h: sw shape");
    TORCH_CHECK(n_offset % 128 == 0 && n_offset >= 0, "n_offset must be a non-negative multiple of 128");
    TORCH_CHECK(n_offset + size_n <= packed.size(1) * 16, "reconstruct slice exceeds packed tensor bounds");
    TORCH_CHECK(svh.numel() >= size_n, "reconstruct_int8h: svh size");
    if (!wq.numel()) return;

    dim3 gridDim(size_n / 128, size_k / 128);
    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_int8h_kernel_instances.size(), "kernel index out of range: ", cbi);

    // EXL3_RECON_INT8_V=1 selects the original kernel (same output; A/B and bit-identity tests), read per call
    const char* ve = std::getenv("EXL3_RECON_INT8_V");
    const int ver = ve && ve[0] == '1' && !kmix.has_value() ? 1 : 2;
    if (ver == 1)
        reconstruct_int8h_kernel_instances[cbi]<<<gridDim, RH_THREADS, 0, stream>>>
        (
            (int8_t*) wq.data_ptr(), (float*) sw.data_ptr(), (const uint16_t*) packed.data_ptr(),
            (const half*) svh.data_ptr(), packed.size(1), (int) (n_offset / 16), size_k, size_n, igemm_scales_fo()
        );
    else
        reconstruct_int8h_v2_kernel_instances[cbi]<<<gridDim, RH_THREADS, 0, stream>>>
        (
            (int8_t*) wq.data_ptr(), (float*) sw.data_ptr(), (const uint16_t*) packed.data_ptr(),
            (const half*) svh.data_ptr(), packed.size(1), (int) (n_offset / 16), size_k, size_n, igemm_scales_fo(),
            kmix.has_value() ? (const float*) kmix->data_ptr() : nullptr
        );
    cuda_check(cudaPeekAtLastError());
}
