// INT8 prefill GEMM for GeForce Blackwell (sm_120): TMA + warp-specialized, mma.sync m16n8k32 s8.s8.s32 (full rate on
// GeForce, 2x the fp16-accumulate MMA), with per-128-K block scales on both operands.
//
//   C[m, n] = sum_kb sa[kb, m] * sw[kb, n] * sum_{k in kb} xq[m, k] * wq[n, k]
//
// xq [M, K] int8 (packed rows), wq [N, K] int8 (packed rows, i.e. the col-major B operand), sa [K/128, ld_sa] fp32,
// sw [K/128, N] fp32, both in the block-scale layout of igemm_layout.cuh (fragment order by default). Each 128-K block is accumulated exactly in int32 (|sum| <= 128 * 127^2 < 2^22) and promoted to
// the fp32 accumulator with its scale product. The int32 accumulator starts at the bit pattern of 1.5 * 2^23, so
// the promotion is one FADD (exact int -> float) + FMUL + FFMA, no I2F.
//
// Structure follows hgemm_tma.cu: one producer warp issues TMA bulk-tensor loads (128B swizzle for 128-byte rows,
// 64B for 64-byte rows) into a STAGES-deep full/empty mbarrier ring, 8 consumer warps (2 x 4, 64 x 32 warp tiles)
// load fragments with ldmatrix (an int8 m16n8k32 A/B fragment has the same 8 x 16-byte matrix layout as the fp16
// m16n8k16 one) and run the MMAs; token-fast raster. Epilogues are the shared hooks in gemm_epilogue.cuh (fp16 /
// fp32 store, fp32 residual add, SwiGLU gate+up pairs). For SwiGLU the gate and up GEMMs have different activation
// operands (each EXL3 linear has its own input sign/scale vector suh), so the CTA loads two A tiles.
//
// Also here: the fused activation quantizer for this GEMM (x * suh -> 128-point Hadamard -> per (token, 128-K block)
// symmetric INT8), int8_quant_act().

#include <cuda_fp16.h>
#include <cuda.h>
#include "hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "cuda_drv.h"
#include "gemm_epilogue.cuh"
#include "igemm_layout.cuh"
#include "int8_act_quant.cuh"
#include "quant/hadamard_inner.cuh"
#include "quant/exl3_devctx.cuh"
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>
#include <cstring>
#include <type_traits>

namespace igemm
{

using namespace gemm_epi;

template <int BM_, int BN_, int BK_, int STAGES_, int WARPS_M_, int WARPS_N_, bool DUAL_A_>
struct Cfg
{
    static constexpr int BM = BM_, BN = BN_, BK = BK_, STAGES = STAGES_;
    static constexpr int WARPS_M = WARPS_M_, WARPS_N = WARPS_N_;
    static constexpr bool DUAL_A = DUAL_A_;
    static constexpr int CWARPS = WARPS_M * WARPS_N;
    static constexpr int THREADS = CWARPS * 32;     // no dedicated producer warp (see the kernel)
    static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
    static constexpr int MT = WM / 16, NT = WN / 8;
    static constexpr int A_BYTES = BM * BK;
    static constexpr int B_BYTES = BN * BK;
    static constexpr int STAGE_BYTES = A_BYTES * (DUAL_A ? 2 : 1) + B_BYTES;
    static constexpr int KT_PER_BLOCK = 128 / BK;     // k tiles per scale block
    static constexpr int SMEM_BYTES = STAGES * STAGE_BYTES + 1024 + 2 * STAGES * 8;
    static_assert(BK == 64 || BK == 128, "BK");
    static_assert(NT % 2 == 0 && WM % 16 == 0, "tile");
    static_assert(A_BYTES % 1024 == 0 && B_BYTES % 1024 == 0, "swizzle atoms must stay 1024-byte aligned");
    static_assert(SMEM_BYTES <= 101376, "smem");
};

template <int ROW_BYTES>
__device__ __forceinline__ uint32_t swz(uint32_t o)
{
    return o ^ (((o >> 7) & (ROW_BYTES / 16 - 1)) << 4);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init()
{
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity)
{
    asm volatile(
        "{\n"
        ".reg .pred done;\n"
        "wait_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        "@!done bra wait_%=;\n"
        "}\n"
        :: "r"(bar), "r"(parity), "r"(0x989680) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_prefetch_l2(const void* p, uint32_t bytes)
{
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// d = a * b + c (int32), c given separately (first MMA of a scale block starts from the float-magic bias)
__device__ __forceinline__ void mma_s8_init(int* d, const uint32_t* a, const uint32_t* b, int c)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c));
}
__device__ __forceinline__ void mma_s8(int* d, const uint32_t* a, const uint32_t* b)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#endif

constexpr int MAGIC_I = 0x4B400000;     // bit pattern of 12582912.0f = 1.5 * 2^23
constexpr float MAGIC_F = 12582912.0f;

template <class C, int EPI, bool FO>
__global__ void __launch_bounds__(C::THREADS, 1)
igemm_kernel
(
    const __grid_constant__ CUtensorMap tm_a,
    const __grid_constant__ CUtensorMap tm_a2,
    const __grid_constant__ CUtensorMap tm_b,
    const __grid_constant__ CUtensorMap tm_b2,
    const float* __restrict__ sa,
    const float* __restrict__ sa2,
    const float* __restrict__ sw,
    const float* __restrict__ sw2,
    void* __restrict__ out,
    int M, int N, int K, int ldc, int ld_sa,
    float act_limit
)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int BM = C::BM, BN = C::BN, BK = C::BK, STAGES = C::STAGES;
    constexpr int MT = C::MT, NT = C::NT, WM = C::WM, WN = C::WN;

    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t bar_full = base + STAGES * C::STAGE_BYTES;
    const uint32_t bar_empty = bar_full + STAGES * 8;

    static_assert(EPI != EPI_SWIGLU || (C::DUAL_A && BN == 128 && C::WARPS_N % 2 == 0), "SwiGLU: 64 gate + 64 up columns");
    constexpr int BN_OUT = EPI == EPI_SWIGLU ? BN / 2 : BN;
    const int m_tiles = (M + BM - 1) / BM;
    const int m0 = (blockIdx.x % m_tiles) * BM;
    const int n0 = (blockIdx.x / m_tiles) * BN_OUT;
    const int KT = K / BK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (threadIdx.x == 0)
    {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s)
        {
            mbar_init(bar_full + 8 * s, 1);
            mbar_init(bar_empty + 8 * s, C::CWARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();

    // Producer: thread 0 (also a consumer). A dedicated producer warp would make 9 warps per CTA, i.e. 3 warps on
    // one SM sub-partition, which caps registers at 168 per thread; the int32 block partials + fp32 totals of a
    // 64x32 warp tile need more. With 8 warps the cap is 255. Stage s of k tile kt is refilled with tile kt + STAGES
    // one iteration late (after thread 0's own MMAs of kt + 1), when every warp has normally released it already.
    auto issue = [&] (int kt)
    {
        const int s = kt % STAGES;
        mbar_expect_tx(bar_full + 8 * s, C::STAGE_BYTES);
        const uint32_t sa_ = base + s * C::STAGE_BYTES;
        tma_load_2d(sa_, &tm_a, kt * BK, m0, bar_full + 8 * s);
        if constexpr (C::DUAL_A)
            tma_load_2d(sa_ + C::A_BYTES, &tm_a2, kt * BK, m0, bar_full + 8 * s);
        const uint32_t sb_ = sa_ + C::A_BYTES * (C::DUAL_A ? 2 : 1);
        if constexpr (EPI == EPI_SWIGLU)
        {
            tma_load_2d(sb_, &tm_b, kt * BK, n0, bar_full + 8 * s);
            tma_load_2d(sb_ + (BN / 2) * BK, &tm_b2, kt * BK, n0, bar_full + 8 * s);
        }
        else
            tma_load_2d(sb_, &tm_b, kt * BK, n0, bar_full + 8 * s);
    };
    if (threadIdx.x == 0)
        for (int kt = 0; kt < min(STAGES, KT); ++kt) issue(kt);

    const int wm = warp / C::WARPS_N, wn = warp % C::WARPS_N;
    // SwiGLU: the right half of the warp grid computes the up tile (second A operand, second scale vectors)
    const bool second = EPI == EPI_SWIGLU && wn >= C::WARPS_N / 2;
    const float* __restrict__ sa_p = second ? sa2 : sa;
    const float* __restrict__ sw_p = second ? sw2 : sw;
    const int a_off = second ? C::A_BYTES : 0;
    const int a_row = lane & 15, a_kc = lane >> 4;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_kc = (lane >> 3) & 1;
    const int g = lane >> 2, t = lane & 3;
    // Scale pointers: this thread's rows (plain layout: clamped, rows >= M hold zero-filled activations; FO: rows
    // >= M map into the padded tile and only reach accumulators that are never stored) and weight columns (the
    // e = 0, 1 pair is adjacent in both layouts)
    const float* pa[MT][2];
    const float* pw[NT];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            const int r = m0 + wm * WM + i * 16 + g + h * 8;
            pa[i][h] = sa_p + (FO ? igemm_fo_row(r) : min(r, M - 1));
        }
    #pragma unroll
    for (int j = 0; j < NT; ++j)
    {
        const int c = wn * WN + j * 8 + t * 2;                     // column within the CTA's B tile
        const int n = EPI == EPI_SWIGLU ? n0 + (c % (BN / 2)) : n0 + c;
        pw[j] = sw_p + (FO ? igemm_fo_col(n) : n);
    }
    // FO with the default tiling: the 8 activation and 8 weight scales of a block are two float4 each
    constexpr bool VEC = FO && EPI != EPI_SWIGLU && C::WARPS_M == 2 && C::WARPS_N == 4 && MT == 4 && NT == 4 &&
                         BM == 128 && BN == 128;
    const float* pa_v = sa_p + m0 + (wm * 8 + g) * 8;
    const float* pw_v = sw_p + n0 + (wn * 4 + t) * 8;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    int ai[MT][NT][4];

    for (int kt = 0; kt < KT; ++kt)
    {
        const int s = kt % STAGES;
        const int kq = kt % C::KT_PER_BLOCK;
        const bool last_of_block = kq == C::KT_PER_BLOCK - 1;
        // The block's scales are loaded at the start of its last k tile; the MMAs below hide the latency
        float s_a[MT][2], s_w[NT][2];
        if (last_of_block)
        {
            const size_t kb = kt / C::KT_PER_BLOCK;
            if constexpr (VEC)
            {
                const float4 a0 = __ldg(reinterpret_cast<const float4*>(pa_v + kb * ld_sa));
                const float4 a1 = __ldg(reinterpret_cast<const float4*>(pa_v + kb * ld_sa + 4));
                s_a[0][0] = a0.x; s_a[0][1] = a0.y; s_a[1][0] = a0.z; s_a[1][1] = a0.w;
                s_a[2][0] = a1.x; s_a[2][1] = a1.y; s_a[3][0] = a1.z; s_a[3][1] = a1.w;
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        s_a[i][h] = __ldg(pa[i][h] + kb * ld_sa);
            }
            if constexpr (VEC)
            {
                const float4 w0 = __ldg(reinterpret_cast<const float4*>(pw_v + kb * N));
                const float4 w1 = __ldg(reinterpret_cast<const float4*>(pw_v + kb * N + 4));
                s_w[0][0] = w0.x; s_w[0][1] = w0.y; s_w[1][0] = w0.z; s_w[1][1] = w0.w;
                s_w[2][0] = w1.x; s_w[2][1] = w1.y; s_w[3][0] = w1.z; s_w[3][1] = w1.w;
            }
            else
            {
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                {
                    const float2 w2 = __ldg(reinterpret_cast<const float2*>(pw[j] + kb * N));
                    s_w[j][0] = w2.x; s_w[j][1] = w2.y;
                }
            }
        }

        mbar_wait(bar_full + 8 * s, (kt / STAGES) & 1);
        const uint32_t sA = base + s * C::STAGE_BYTES + a_off;
        const uint32_t sB = base + s * C::STAGE_BYTES + C::A_BYTES * (C::DUAL_A ? 2 : 1);

        #pragma unroll
        for (int kk = 0; kk < BK / 32; ++kk)
        {
            uint32_t af[MT][4];
            uint32_t bf[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
            {
                const uint32_t o = (wm * WM + i * 16 + a_row) * BK + (kk * 2 + a_kc) * 16;
                ldsm_x4(af[i], sA + swz<BK>(o));
            }
            #pragma unroll
            for (int j = 0; j < NT; j += 2)
            {
                const uint32_t o = (wn * WN + j * 8 + b_row) * BK + (kk * 2 + b_kc) * 16;
                uint32_t r[4];
                ldsm_x4(r, sB + swz<BK>(o));
                bf[j][0] = r[0]; bf[j][1] = r[1];
                bf[j + 1][0] = r[2]; bf[j + 1][1] = r[3];
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                {
                    if (kk == 0 && kq == 0) mma_s8_init(ai[i][j], af[i], bf[j], MAGIC_I);
                    else mma_s8(ai[i][j], af[i], bf[j]);
                }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_empty + 8 * s);

        // Refill the stage released one iteration ago
        if (threadIdx.x == 0 && kt >= 1 && kt - 1 + STAGES < KT)
        {
            const int sp = (kt - 1) % STAGES;
            mbar_wait(bar_empty + 8 * sp, ((kt - 1) / STAGES) & 1);
            issue(kt - 1 + STAGES);
        }

        // Residual-add epilogue: prefetch this CTA's C tile (BM rows x BN fp32) into L2 a few k tiles before the end,
        // so the epilogue's read of the residual stream is not exposed (1 CTA per SM; 05 / 06: without it the fused
        // add lost to the separate add kernel)
        if constexpr (EPI == EPI_F32_ADD)
        {
            constexpr int PF_AHEAD = 8;
            if (kt == max(KT - PF_AHEAD, 0) && threadIdx.x < BM && m0 + (int) threadIdx.x < M)
                bulk_prefetch_l2(reinterpret_cast<const float*>(out) + (long long) (m0 + threadIdx.x) * ldc + n0,
                                 BN * 4);
        }

        if (last_of_block)
        {
            // acc += (I * s_a) * s_w with I * s_a = fma(MAGIC + I, s_a, -MAGIC * s_a): two FFMAs per element (the
            // rounding of MAGIC * s_a perturbs I by at most 0.5 units, far below the INT8 rounding error)
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const float sa_ = s_a[i][h], nb = -MAGIC_F * sa_;
                    #pragma unroll
                    for (int j = 0; j < NT; ++j)
                        #pragma unroll
                        for (int e = 0; e < 2; ++e)
                        {
                            const float t = fmaf(__int_as_float(ai[i][j][h * 2 + e]), sa_, nb);
                            acc[i][j][h * 2 + e] = fmaf(t, s_w[j][e], acc[i][j][h * 2 + e]);
                        }
                }
        }
    }
    // Last refill (stage of tile KT - 1 is not refilled; nothing pending): all TMA writes completed before the
    // final full-barrier waits, so the ring is idle for the epilogue staging below

    if constexpr (EPI == EPI_SWIGLU)
    {
        using Stage = SwigluStage<BN_OUT>;
        static_assert(Stage::bytes(BM) <= C::STAGES * C::STAGE_BYTES, "SwiGLU staging");
        uint32_t* xs = reinterpret_cast<uint32_t*>(smem_raw + (base - smem_u32(smem_raw)));
        const int pc = (wn % (C::WARPS_N / 2)) * WN;
        asm volatile("bar.sync 1, %0;" :: "n"(C::CWARPS * 32) : "memory");
        if (!second)
        {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        swiglu_stage_put<BN_OUT>(xs, wm * WM + i * 16 + g + h * 8, pc + j * 8 + t * 2,
                                                 acc[i][j][h * 2], acc[i][j][h * 2 + 1]);
        }
        asm volatile("bar.sync 1, %0;" :: "n"(C::CWARPS * 32) : "memory");
        if (second)
        {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        const int r = wm * WM + i * 16 + g + h * 8;
                        const int row = m0 + r;
                        if (row >= M) continue;
                        const int c = pc + j * 8 + t * 2;
                        const half2 u2 = __floats2half2_rn(acc[i][j][h * 2], acc[i][j][h * 2 + 1]);
                        half* p = reinterpret_cast<half*>(out) + (long long) row * ldc + n0 + c;
                        *reinterpret_cast<half2*>(p) = swiglu_pair(swiglu_stage_get<BN_OUT>(xs, r, c), u2, act_limit);
                    }
        }
        return;
    }

    if constexpr (EPI == EPI_F32_ADD)
    {
        // C += acc: issue every load of the C tile before the first store (a load-add-store per pair would serialize
        // the loads behind the possibly aliasing stores); same additions as epi_store_pair<EPI_F32_ADD>
        float2 cr[MT][NT][2];
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const int row = m0 + wm * WM + i * 16 + g + h * 8;
                    const int col = n0 + wn * WN + j * 8 + t * 2;
                    if (row < M)
                        cr[i][j][h] = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(out) +
                                                                       (long long) row * ldc + col);
                }
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const int row = m0 + wm * WM + i * 16 + g + h * 8;
                    const int col = n0 + wn * WN + j * 8 + t * 2;
                    if (row < M)
                        *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + (long long) row * ldc + col) =
                            make_float2(cr[i][j][h].x + acc[i][j][h * 2], cr[i][j][h].y + acc[i][j][h * 2 + 1]);
                }
        return;
    }

    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
        {
            const int col = n0 + wn * WN + j * 8 + t * 2;
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const int row = m0 + wm * WM + i * 16 + g + h * 8;
                if (row >= M) continue;
                char* c = reinterpret_cast<char*>(out) + ((long long) row * ldc + col) * (EPI == EPI_F16 ? 2 : 4);
                epi_store_pair<EPI>(c, acc[i][j][h * 2], acc[i][j][h * 2 + 1]);
            }
        }
#endif
}

// Configurations (cfg index of the forced entry point)
using Cfg0 = Cfg<128, 128, 128, 3, 2, 4, false>;   // default plain: 64x32 warp tiles, 3 x 32 KB stages
using Cfg1 = Cfg<128, 128, 64, 6, 2, 4, false>;    // 6 x 16 KB stages
using Cfg2 = Cfg<128, 128, 128, 3, 4, 2, false>;   // 32x64 warp tiles
using Cfg3 = Cfg<128, 128, 64, 4, 2, 4, true>;     // SwiGLU (two A tiles): 4 x 24 KB stages
using Cfg4 = Cfg<128, 128, 128, 2, 2, 4, true>;    // SwiGLU: 2 x 48 KB stages
constexpr int NUM_CFGS = 5;

static CUtensorMap make_map(const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_inner, uint32_t box_outer)
{
    CUtensorMap m;
    cuuint64_t dims[2] = { inner, outer };
    cuuint64_t strides[1] = { inner };
    cuuint32_t box[2] = { box_inner, box_outer };
    cuuint32_t elem_strides[2] = { 1, 1 };
    cuda_check_drv(CudaDrv::instance().tensor_map_encode_tiled(
        &m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, box_inner == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return m;
}

// act: activation operand (scale rows may be padded: ld_sa = s.size(1) >= rows, FO needs whole 128-row tiles)
static bool operand_ok(const at::Tensor& q, const at::Tensor& s, int64_t rows, int64_t K, const at::Device& dev,
                       bool act, bool fo)
{
    if (!q.is_cuda() || q.device() != dev || q.dtype() != at::kChar || q.dim() != 2) return false;
    if (q.size(0) != rows || q.size(1) != K || !q.is_contiguous() || ((uintptr_t) q.data_ptr() & 15)) return false;
    if (!s.is_cuda() || s.device() != dev || s.dtype() != at::kFloat || s.dim() != 2) return false;
    if (s.size(0) != K / 128 || !s.is_contiguous() || ((uintptr_t) s.data_ptr() & (fo ? 15 : 7))) return false;
    if (act ? (s.size(1) < (fo ? (rows + 127) / 128 * 128 : rows) || (fo && s.size(1) % 4)) : s.size(1) != rows)
        return false;
    if (s.size(1) > std::numeric_limits<int>::max() / 2) return false;
    return true;
}

template <class C>
static bool covered(const at::Tensor& xq, const at::Tensor& sa, const at::Tensor& wq, const at::Tensor& sw,
                    const at::Tensor& c, int epi)
{
    if (xq.dim() != 2 || wq.dim() != 2 || c.dim() != 2) return false;
    const int64_t M = xq.size(0), K = xq.size(1), N = wq.size(0);
    if (M < 1 || K < 128 || K % 128 || N < 1) return false;
    const int bn = epi == EPI_SWIGLU ? C::BN / 2 : C::BN;
    if (N % bn) return false;
    const bool fo = igemm_scales_fo();
    if (M > std::numeric_limits<int>::max() / 2 || K > std::numeric_limits<int>::max() / 2 ||
        N > std::numeric_limits<int>::max() / 2) return false;
    if (!operand_ok(xq, sa, M, K, xq.device(), true, fo) || !operand_ok(wq, sw, N, K, xq.device(), false, fo)) return false;
    if (!c.is_cuda() || c.device() != xq.device()) return false;
    if (c.dtype() != at::kHalf && c.dtype() != at::kFloat) return false;
    if ((epi == EPI_F32_ADD || epi == EPI_F32) && c.dtype() != at::kFloat) return false;
    if ((epi == EPI_F16 || epi == EPI_SWIGLU) && c.dtype() != at::kHalf) return false;
    if (c.size(0) != M || c.size(1) != N || c.stride(1) != 1) return false;
    if (c.stride(0) < N || c.stride(0) > std::numeric_limits<int>::max() || c.stride(0) % 2 != 0) return false;
    if ((uintptr_t) c.data_ptr() & (c.dtype() == at::kFloat ? 7 : 3)) return false;
    return true;
}

template <class C, int EPI, bool FO>
static void launch_fo(const at::Tensor& xq, const at::Tensor& sa, const at::Tensor& wq, const at::Tensor& sw,
                   const at::Tensor* xq2, const at::Tensor* sa2, const at::Tensor* wq2, const at::Tensor* sw2,
                   const at::Tensor& c, float act_limit, cudaStream_t stream)
{
    auto kern = igemm_kernel<C, EPI, FO>;
    static std::once_flag attr_set[MAX_DEVICES];
    const int device = xq.device().index();
    TORCH_CHECK(device >= 0 && device < MAX_DEVICES, "igemm_tma: device index");
    std::call_once(attr_set[device], [&]()
    {
        cuda_check(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_BYTES));
    });
    const int M = xq.size(0), K = xq.size(1), N = wq.size(0);
    const int bn_load = EPI == EPI_SWIGLU ? C::BN / 2 : C::BN;
    const CUtensorMap tm_a = make_map(xq.data_ptr(), K, M, C::BK, C::BM);
    const CUtensorMap tm_a2 = xq2 ? make_map(xq2->data_ptr(), K, M, C::BK, C::BM) : tm_a;
    const CUtensorMap tm_b = make_map(wq.data_ptr(), K, N, C::BK, bn_load);
    const CUtensorMap tm_b2 = wq2 ? make_map(wq2->data_ptr(), K, N, C::BK, bn_load) : tm_b;
    const int grid = ((M + C::BM - 1) / C::BM) * (N / bn_load);
    kern<<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(
        tm_a, tm_a2, tm_b, tm_b2,
        (const float*) sa.data_ptr(), (const float*) (sa2 ? sa2->data_ptr() : sa.data_ptr()),
        (const float*) sw.data_ptr(), (const float*) (sw2 ? sw2->data_ptr() : sw.data_ptr()),
        c.data_ptr(), M, N, K, (int) c.stride(0), (int) sa.size(1), act_limit);
    cuda_check(cudaPeekAtLastError());
}

template <class C, int EPI>
static void launch(const at::Tensor& xq, const at::Tensor& sa, const at::Tensor& wq, const at::Tensor& sw,
                   const at::Tensor* xq2, const at::Tensor* sa2, const at::Tensor* wq2, const at::Tensor* sw2,
                   const at::Tensor& c, float act_limit, cudaStream_t stream)
{
    if (igemm_scales_fo()) launch_fo<C, EPI, true>(xq, sa, wq, sw, xq2, sa2, wq2, sw2, c, act_limit, stream);
    else launch_fo<C, EPI, false>(xq, sa, wq, sw, xq2, sa2, wq2, sw2, c, act_limit, stream);
}

// EXL3_PREFILL_INT8_GEMM: 0 = off; the INT8 path is only built for compute capability 12.x
static bool device_ok(int device)
{
    if (device < 0 || device >= MAX_DEVICES) return false;
    static int major[MAX_DEVICES] = {};
    if (!major[device]) major[device] = at::cuda::getDeviceProperties(device)->major;
    return major[device] == 12;
}

template <class C>
static bool run_plain(const at::Tensor& xq, const at::Tensor& sa, const at::Tensor& wq, const at::Tensor& sw,
                      const at::Tensor& c, int epi, cudaStream_t stream)
{
    if (!covered<C>(xq, sa, wq, sw, c, epi)) return false;
    if (epi == EPI_F16) launch<C, EPI_F16>(xq, sa, wq, sw, nullptr, nullptr, nullptr, nullptr, c, 0.f, stream);
    else if (epi == EPI_F32) launch<C, EPI_F32>(xq, sa, wq, sw, nullptr, nullptr, nullptr, nullptr, c, 0.f, stream);
    else if (epi == EPI_F32_ADD) launch<C, EPI_F32_ADD>(xq, sa, wq, sw, nullptr, nullptr, nullptr, nullptr, c, 0.f, stream);
    else return false;
    return true;
}

template <class C>
static bool run_swiglu(const at::Tensor& xq, const at::Tensor& sa, const at::Tensor& wq, const at::Tensor& sw,
                       const at::Tensor& xq2, const at::Tensor& sa2, const at::Tensor& wq2, const at::Tensor& sw2,
                       const at::Tensor& c, float act_limit, cudaStream_t stream)
{
    if (!covered<C>(xq, sa, wq, sw, c, EPI_SWIGLU) || !covered<C>(xq2, sa2, wq2, sw2, c, EPI_SWIGLU)) return false;
    launch<C, EPI_SWIGLU>(xq, sa, wq, sw, &xq2, &sa2, &wq2, &sw2, c, act_limit, stream);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Grouped INT8 GEMM v2 (igemm_grp): one launch over up to GMAX_SEG "segments" (sibling projections of one input:
// q/k/v, GDN qkv/z, MLP gate/up), each with its own A operand map (the same map when the siblings share one
// activation quantization), B operand, scales, output and epilogue. Same per-element arithmetic as igemm_kernel
// (exact int32 block sums, the same two-FFMA promotion in the same block order), so every tiling is bit-identical
// to the v1 kernel for the same operands.
//
// CTA tile 128 x BN (BN = 128 or 256) on 8 warps, WARPS_M x WARPS_N = 2 x 4 (64 x BN/4 warp tiles, v1's layout) or
// 4 x 2 (32 x BN/2, A fragments of a whole 128-K block kept in registers). A warp walks its columns as sequential
// WM x 32 sub-tiles per scale block, so only one sub-tile's int32 block partials are live: the int32 partials plus
// fp32 totals of a 64 x 64 warp tile would need 256 registers, which is why a plain 128 x 256 tile does not fit
// (see g_auto_cfg for what the measurements say about the split tiles). BK = 64 uses v1's 64B swizzle.
// Epilogue per segment (runtime, uniform per CTA): fp16 / fp32 / fp32 add, or SwiGLU with a single A operand: the
// B tile holds 128 gate rows and the matching 128 up rows; a warp's sub-tiles h and h + HALVES/2 are the gate and
// up tiles of the same output columns, and C = silu(half(g)) * half(u) is formed in registers (bit-identical to two
// fp16 GEMMs + silu_mul).

constexpr int GMAX_SEG = 4;

struct GSeg
{
    CUtensorMap tm_a;
    CUtensorMap tm_b;
    CUtensorMap tm_b2;      // SwiGLU: up projection
    const float* sa;
    const float* sw;
    const float* sw2;       // SwiGLU: up projection
    void* out;
    int ldc;
    int ld_sa;
    int N;                  // columns of B (output columns; SwiGLU: of each of gate / up)
    int epi;
    int cta_start;          // first CTA index of this segment
    int n_tiles;
};

// SwiGLU epilogue that emits the consumer's INT8 operand instead of the fp16 product (23-int8-prefill-fusions): with
// 128-column output tiles (BN = 256) a CTA holds whole 128-K blocks of the next GEMM's input (MLP down), so it
// stages z = silu(g) * u (fp16, exactly the values the fp16 store would write) in shared memory and quantizes each
// (row, block) with int8_quant_block128 in z's consumer basis (q_suh), bit-identical to the fp16 store followed by
// int8_quant_act. q_xq == nullptr: plain fp16 store.
struct GQuantOut
{
    int8_t* q_xq;           // [M, N] int8 (row stride q_ldx)
    float* q_sa;            // [N / 128, q_ld_sa] block scales (igemm_layout.cuh)
    const half* q_suh;      // [N] input sign / scale vector of the consumer
    int q_ldx;
    int q_ld_sa;
};

struct GParams
{
    GSeg seg[GMAX_SEG];
    int nseg;
    int M, K;
    float act_limit;
    GQuantOut q;
};

template <int BM_, int BN_, int BK_, int STAGES_, bool EARLY_, bool PIPE_, int WARPS_M_>
struct GCfg
{
    static constexpr int BM = BM_, BN = BN_, BK = BK_, STAGES = STAGES_;
    static constexpr bool EARLY = EARLY_;      // refill a stage as soon as it is released (else one tile late)
    static constexpr bool PIPE = PIPE_;        // promotion of sub-tile h - 1 deferred behind the MMAs of sub-tile h
                                               // (two int32 partial buffers; measured neutral at 128 x 128)
    static constexpr int WARPS_M = WARPS_M_, WARPS_N = 8 / WARPS_M_, CWARPS = 8, THREADS = 256;
    static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
    static constexpr int HALVES = WN / 32;      // WM x 32 sub-tiles per warp
    static constexpr int MT = WM / 16, NT = 4;
    static constexpr bool A_RES = MT == 2;      // A fragments of a whole block stay in registers (32 x BN/2 warps)
    static constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK;
    static constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static constexpr int KTPB = 128 / BK;
    static constexpr int SMEM_BYTES = STAGES * STAGE_BYTES + 1024 + 2 * STAGES * 8;
    static_assert(BM == 128 && (BN == 128 || BN == 256) && (WARPS_M == 2 || WARPS_M == 4), "tile");
    static_assert(BK == 64 || BK == 128, "BK");
    static_assert(SMEM_BYTES <= 101376, "smem");
};

template <class C, bool FO>
__global__ void __launch_bounds__(C::THREADS, 1)
igemm_grp_kernel(const __grid_constant__ GParams p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int BM = C::BM, BN = C::BN, BK = C::BK, STAGES = C::STAGES, HALVES = C::HALVES;
    constexpr int MT = C::MT, NT = C::NT, WM = C::WM, WN = C::WN, KTPB = C::KTPB;

    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t bar_full = base + STAGES * C::STAGE_BYTES;
    const uint32_t bar_empty = bar_full + STAGES * 8;

    // Segment of this CTA
    int si = 0;
    #pragma unroll
    for (int s = 1; s < GMAX_SEG; ++s)
        if (s < p.nseg && (int) blockIdx.x >= p.seg[s].cta_start) si = s;
    // this segment's fields (compile-time indices only: no dynamically indexed parameter loads in the main loop)
    const CUtensorMap* tm_a = &p.seg[0].tm_a;
    const CUtensorMap* tm_b = &p.seg[0].tm_b;
    const CUtensorMap* tm_b2 = &p.seg[0].tm_b2;
    const float* g_sa = p.seg[0].sa;
    const float* g_sw = p.seg[0].sw;
    const float* g_sw2 = p.seg[0].sw2;
    void* g_out = p.seg[0].out;
    int ldc = p.seg[0].ldc, ld_sa = p.seg[0].ld_sa, N = p.seg[0].N, epi = p.seg[0].epi, cta_start = 0;
    #pragma unroll
    for (int s = 1; s < GMAX_SEG; ++s)
        if (s == si)
        {
            tm_a = &p.seg[s].tm_a; tm_b = &p.seg[s].tm_b; tm_b2 = &p.seg[s].tm_b2;
            g_sa = p.seg[s].sa; g_sw = p.seg[s].sw; g_sw2 = p.seg[s].sw2; g_out = p.seg[s].out;
            ldc = p.seg[s].ldc; ld_sa = p.seg[s].ld_sa; N = p.seg[s].N; epi = p.seg[s].epi; cta_start = p.seg[s].cta_start;
        }
    const bool swg = epi == EPI_SWIGLU;
    const int M = p.M, K = p.K;
    const int m_tiles = (M + BM - 1) / BM;
    const int local = blockIdx.x - cta_start;
    const int m0 = (local % m_tiles) * BM;
    const int nt = local / m_tiles;
    const int n0 = nt * (swg ? BN / 2 : BN);      // first output column (SwiGLU: of gate and of up)
    const int KT = K / BK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (threadIdx.x == 0)
    {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s)
        {
            mbar_init(bar_full + 8 * s, 1);
            mbar_init(bar_empty + 8 * s, C::CWARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();

    auto issue = [&] (int kt)
    {
        const int s = kt % STAGES;
        mbar_expect_tx(bar_full + 8 * s, C::STAGE_BYTES);
        const uint32_t sa_ = base + s * C::STAGE_BYTES;
        tma_load_2d(sa_, tm_a, kt * BK, m0, bar_full + 8 * s);
        const uint32_t sb_ = sa_ + C::A_BYTES;
        if (swg)
        {
            tma_load_2d(sb_, tm_b, kt * BK, n0, bar_full + 8 * s);
            tma_load_2d(sb_ + (BN / 2) * BK, tm_b2, kt * BK, n0, bar_full + 8 * s);
        }
        else
            tma_load_2d(sb_, tm_b, kt * BK, n0, bar_full + 8 * s);
    };
    if (threadIdx.x == 0)
        for (int kt = 0; kt < min(STAGES, KT); ++kt) issue(kt);

    const int wm = warp / C::WARPS_N, wn = warp % C::WARPS_N;
    const int a_row = lane & 15, a_kc = lane >> 4;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_kc = (lane >> 3) & 1;
    const int g = lane >> 2, t = lane & 3;

    // Sub-tile h: B tile column base within the CTA tile, first global weight column, and (SwiGLU) up or gate
    auto bcol = [&] (int h) { return swg ? (h / (HALVES / 2)) * (BN / 2) + wn * (WN / 2) + (h % (HALVES / 2)) * 32
                                         : wn * WN + h * 32; };
    auto wcol = [&] (int h) { return swg ? n0 + wn * (WN / 2) + (h % (HALVES / 2)) * 32 : n0 + wn * WN + h * 32; };

    float acc[MT][HALVES * NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < HALVES * NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

    const int KB = K / 128;
    for (int kb = 0; kb < KB; ++kb)
    {
        // A_RES: A fragments of the whole block (4 k32 steps x MT x 4 registers), else loaded per sub-tile and k step
        uint32_t af[C::A_RES ? 4 : 1][MT][4];
        auto load_a = [&] (uint32_t (&a)[MT][4], int q, int kk)
        {
            const uint32_t sA = base + ((kb * KTPB + q) % STAGES) * C::STAGE_BYTES;
            #pragma unroll
            for (int i = 0; i < MT; ++i)
            {
                const uint32_t o = (wm * WM + i * 16 + a_row) * BK + (kk * 2 + a_kc) * 16;
                ldsm_x4(a[i], sA + swz<BK>(o));
            }
        };
        #pragma unroll
        for (int q = 0; q < KTPB; ++q)
        {
            const int kt = kb * KTPB + q;
            mbar_wait(bar_full + 8 * (kt % STAGES), (kt / STAGES) & 1);
            if constexpr (C::A_RES)
            {
                #pragma unroll
                for (int kk = 0; kk < BK / 32; ++kk) load_a(af[q * (BK / 32) + kk], q, kk);
            }
        }

        // activation scales of this thread's 4 rows (FO: rows wm * 32 + i * 16 + hh * 8 + g are one float4)
        float s_a[MT][2];
        if constexpr (FO && MT == 2)
        {
            const float4 a0 = __ldg(reinterpret_cast<const float4*>(
                g_sa + (size_t) kb * ld_sa + m0 + ((wm >> 1) * 8 + g) * 8 + (wm & 1) * 4));
            s_a[0][0] = a0.x; s_a[0][1] = a0.y; s_a[1][0] = a0.z; s_a[1][1] = a0.w;
        }
        else if constexpr (FO)
        {
            const float* pa_v = g_sa + (size_t) kb * ld_sa + m0 + (wm * 8 + g) * 8;
            const float4 a0 = __ldg(reinterpret_cast<const float4*>(pa_v));
            const float4 a1 = __ldg(reinterpret_cast<const float4*>(pa_v + 4));
            s_a[0][0] = a0.x; s_a[0][1] = a0.y; s_a[1][0] = a0.z; s_a[1][1] = a0.w;
            s_a[2][0] = a1.x; s_a[2][1] = a1.y; s_a[3][0] = a1.z; s_a[3][1] = a1.w;
        }
        else
        {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                    s_a[i][hh] = __ldg(g_sa + (size_t) kb * ld_sa + min(m0 + wm * WM + i * 16 + g + hh * 8, M - 1));
        }

        // Sub-tiles: MMAs of sub-tile h, then (PIPE) the promotion of sub-tile h - 1, whose int32 partials sit in the
        // other buffer, so the promotion FFMAs never wait on the MMA pipeline drain
        constexpr int NB = C::PIPE ? 2 : 1;
        int ai[NB][MT][NT][4];
        float s_w[NB][NT][2];
        auto promote = [&] (int h)
        {
            const int b = h % NB;
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                {
                    const float sa_ = s_a[i][hh], nb = -MAGIC_F * sa_;
                    #pragma unroll
                    for (int j = 0; j < NT; ++j)
                        #pragma unroll
                        for (int e = 0; e < 2; ++e)
                        {
                            const float tt = fmaf(__int_as_float(ai[b][i][j][hh * 2 + e]), sa_, nb);
                            acc[i][h * NT + j][hh * 2 + e] = fmaf(tt, s_w[b][j][e], acc[i][h * NT + j][hh * 2 + e]);
                        }
                }
        };
        #pragma unroll
        for (int h = 0; h < HALVES; ++h)
        {
            const int b = h % NB;
            // weight scales of this sub-tile: in FO a 32-column group at tile offset c0 is v1's warp column c0 / 32
            {
                const float* swp = (swg && h >= HALVES / 2) ? g_sw2 : g_sw;
                const int n = wcol(h);
                if constexpr (FO)
                {
                    const float* pw_v = swp + (size_t) kb * N + (n & ~127) + (((n & 127) >> 5) * 4 + t) * 8;
                    const float4 w0 = __ldg(reinterpret_cast<const float4*>(pw_v));
                    const float4 w1 = __ldg(reinterpret_cast<const float4*>(pw_v + 4));
                    s_w[b][0][0] = w0.x; s_w[b][0][1] = w0.y; s_w[b][1][0] = w0.z; s_w[b][1][1] = w0.w;
                    s_w[b][2][0] = w1.x; s_w[b][2][1] = w1.y; s_w[b][3][0] = w1.z; s_w[b][3][1] = w1.w;
                }
                else
                {
                    #pragma unroll
                    for (int j = 0; j < NT; ++j)
                    {
                        const float2 w2 = __ldg(reinterpret_cast<const float2*>(swp + (size_t) kb * N + n + j * 8 + t * 2));
                        s_w[b][j][0] = w2.x; s_w[b][j][1] = w2.y;
                    }
                }
            }
            const int bc = bcol(h);

            #pragma unroll
            for (int q = 0; q < KTPB; ++q)
            {
                const int kt = kb * KTPB + q;
                const int s = kt % STAGES;
                const uint32_t sB = base + s * C::STAGE_BYTES + C::A_BYTES;
                #pragma unroll
                for (int kk = 0; kk < BK / 32; ++kk)
                {
                    if constexpr (!C::A_RES) load_a(af[0], q, kk);
                    uint32_t bf[NT][2];
                    #pragma unroll
                    for (int j = 0; j < NT; j += 2)
                    {
                        const uint32_t o = (bc + j * 8 + b_row) * BK + (kk * 2 + b_kc) * 16;
                        uint32_t r[4];
                        ldsm_x4(r, sB + swz<BK>(o));
                        bf[j][0] = r[0]; bf[j][1] = r[1];
                        bf[j + 1][0] = r[2]; bf[j + 1][1] = r[3];
                    }
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                        {
                            const int ak = C::A_RES ? q * (BK / 32) + kk : 0;
                            if (kk == 0 && q == 0) mma_s8_init(ai[b][i][j], af[ak][i], bf[j], MAGIC_I);
                            else mma_s8(ai[b][i][j], af[ak][i], bf[j]);
                        }
                    if (C::PIPE && h > 0 && q == 0 && kk == 0) promote(h - 1);
                }

                if (h == HALVES - 1)
                {
                    __syncwarp();
                    if (lane == 0) mbar_arrive(bar_empty + 8 * s);
                    if (threadIdx.x == 0)
                    {
                        if constexpr (C::EARLY)
                        {
                            if (kt + STAGES < KT)
                            {
                                mbar_wait(bar_empty + 8 * s, (kt / STAGES) & 1);
                                issue(kt + STAGES);
                            }
                        }
                        else if (kt >= 1 && kt - 1 + STAGES < KT)
                        {
                            const int sp = (kt - 1) % STAGES;
                            mbar_wait(bar_empty + 8 * sp, ((kt - 1) / STAGES) & 1);
                            issue(kt - 1 + STAGES);
                        }
                    }
                }
            }
            if (!C::PIPE) promote(h);
        }
        if (C::PIPE) promote(HALVES - 1);
    }

    if (swg)
    {
        constexpr int HU = HALVES / 2;
        if constexpr (BN == 256)
        {
            if (p.q.q_xq != nullptr)
            {
                // z tile [128 rows][128 columns] fp16 in the (now idle) stage ring, row pitch 136 halves: the
                // fragment stores (8 rows x 4 column pairs per instruction) hit 32 distinct banks
                constexpr int ZP = 136;
                static_assert(BM * ZP * 2 <= STAGES * C::STAGE_BYTES, "z staging");
                half* zs = reinterpret_cast<half*>(smem_raw + (base - smem_u32(smem_raw)));
                __syncthreads();    // every warp is past its last ldmatrix of the ring; no TMA load is pending
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int h = 0; h < HU; ++h)
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                            #pragma unroll
                            for (int hh = 0; hh < 2; ++hh)
                            {
                                const int r = wm * WM + i * 16 + g + hh * 8;
                                const int c = wn * (WN / 2) + h * 32 + j * 8 + t * 2;
                                const half2 g2 = __floats2half2_rn(acc[i][h * NT + j][hh * 2], acc[i][h * NT + j][hh * 2 + 1]);
                                const half2 u2 = __floats2half2_rn(acc[i][(h + HU) * NT + j][hh * 2], acc[i][(h + HU) * NT + j][hh * 2 + 1]);
                                *reinterpret_cast<half2*>(zs + r * ZP + c) = swiglu_pair(g2, u2, p.act_limit);
                            }
                __syncthreads();
                // one warp per row (16 rows per warp), lane l: elements 4l .. 4l + 3 of the block (int8_quant_act)
                const half4 sv = reinterpret_cast<const half4*>(p.q.q_suh + n0)[lane];
                float* sa_blk = p.q.q_sa + (size_t) (n0 / 128) * p.q.q_ld_sa;
                #pragma unroll 4
                for (int rr = 0; rr < BM / 8; ++rr)
                {
                    const int r = warp * (BM / 8) + rr;
                    const int row = m0 + r;
                    if (row >= M) break;
                    const half4 v = *reinterpret_cast<const half4*>(zs + r * ZP + 4 * lane);
                    int8_quant_block128_store(v, sv, lane, p.q.q_xq + (size_t) row * p.q.q_ldx + n0,
                                              sa_blk + (FO ? igemm_fo_row(row) : row));
                }
                return;
            }
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int h = 0; h < HU; ++h)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    #pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                    {
                        const int row = m0 + wm * WM + i * 16 + g + hh * 8;
                        if (row >= M) continue;
                        const int col = n0 + wn * (WN / 2) + h * 32 + j * 8 + t * 2;
                        const half2 g2 = __floats2half2_rn(acc[i][h * NT + j][hh * 2], acc[i][h * NT + j][hh * 2 + 1]);
                        const half2 u2 = __floats2half2_rn(acc[i][(h + HU) * NT + j][hh * 2], acc[i][(h + HU) * NT + j][hh * 2 + 1]);
                        half* pp = reinterpret_cast<half*>(g_out) + (long long) row * ldc + col;
                        *reinterpret_cast<half2*>(pp) = swiglu_pair(g2, u2, p.act_limit);
                    }
        return;
    }

    auto store = [&] (auto epi_c)
    {
        constexpr int E = decltype(epi_c)::value;
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int h = 0; h < HALVES; ++h)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                {
                    const int col = n0 + wn * WN + h * 32 + j * 8 + t * 2;
                    #pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                    {
                        const int row = m0 + wm * WM + i * 16 + g + hh * 8;
                        if (row >= M) continue;
                        char* c = reinterpret_cast<char*>(g_out) + ((long long) row * ldc + col) * (E == EPI_F16 ? 2 : 4);
                        epi_store_pair<E>(c, acc[i][h * NT + j][hh * 2], acc[i][h * NT + j][hh * 2 + 1]);
                    }
                }
    };
    if (epi == EPI_F16) store(std::integral_constant<int, EPI_F16>());
    else if (epi == EPI_F32) store(std::integral_constant<int, EPI_F32>());
    else store(std::integral_constant<int, EPI_F32_ADD>());
#endif
}
// Configurations (index = cfg of igemm_grp)
//                 BM   BN   BK  ST  EARLY  PIPE  WARPS_M
using GCfg0 = GCfg<128, 128, 128, 3, false, false, 2>;   // v1 tiling: 64 x 32 warp tiles, 3 x 32 KB stages
using GCfg1 = GCfg<128, 256, 128, 2, true,  false, 2>;   // 128 x 256, 64 x 64 warp tiles as 2 x (64 x 32), 2 x 48 KB
using GCfg2 = GCfg<128, 256, 64,  4, true,  false, 2>;   // same, 4 x 24 KB stages
using GCfg3 = GCfg<128, 256, 64,  4, true,  false, 4>;   // 128 x 256, 32 x 128 warp tiles, A in registers
using GCfg4 = GCfg<128, 128, 128, 3, false, false, 4>;   // 128 x 128, 32 x 64 warp tiles, A in registers
using GCfg5 = GCfg<128, 256, 128, 2, true,  false, 4>;
constexpr int G_NUM_CFGS = 6;
constexpr int G_BN[G_NUM_CFGS] = { 128, 256, 256, 256, 128, 256 };
constexpr bool G_SWG[G_NUM_CFGS] = { false, true, true, true, true, true };    // SwiGLU needs >= 2 sub-tiles per warp

static CUtensorMap make_map_g(const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_inner, uint32_t box_outer)
{
    CUtensorMap m;
    cuuint64_t dims[2] = { inner, outer };
    cuuint64_t strides[1] = { inner };
    cuuint32_t box[2] = { box_inner, box_outer };
    cuuint32_t elem_strides[2] = { 1, 1 };
    cuda_check_drv(CudaDrv::instance().tensor_map_encode_tiled(
        &m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, box_inner == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return m;
}

struct GSegHost
{
    at::Tensor xq, sa, wq, sw, wq2, sw2, out;
    int epi;
};

template <class C, bool FO>
static void g_launch(const std::vector<GSegHost>& segs, int M, int K, float act_limit, const GQuantOut* qo,
                     cudaStream_t stream)
{
    auto kern = igemm_grp_kernel<C, FO>;
    static std::once_flag attr_set[MAX_DEVICES];
    const int device = segs[0].xq.device().index();
    std::call_once(attr_set[device], [&]()
    {
        cuda_check(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_BYTES));
    });
    GParams p;
    memset(&p, 0, sizeof(p));
    p.nseg = (int) segs.size();
    p.M = M; p.K = K; p.act_limit = act_limit;
    if (qo) p.q = *qo;
    const int m_tiles = (M + C::BM - 1) / C::BM;
    int cta = 0;
    for (int i = 0; i < p.nseg; ++i)
    {
        const GSegHost& h = segs[i];
        GSeg& s = p.seg[i];
        const bool swg = h.epi == EPI_SWIGLU;
        const int N = h.wq.size(0);
        const int box_n = swg ? C::BN / 2 : C::BN;
        s.tm_a = make_map_g(h.xq.data_ptr(), K, M, C::BK, C::BM);
        s.tm_b = make_map_g(h.wq.data_ptr(), K, N, C::BK, box_n);
        s.tm_b2 = swg ? make_map_g(h.wq2.data_ptr(), K, N, C::BK, box_n) : s.tm_b;
        s.sa = (const float*) h.sa.data_ptr();
        s.sw = (const float*) h.sw.data_ptr();
        s.sw2 = swg ? (const float*) h.sw2.data_ptr() : s.sw;
        s.out = h.out.data_ptr();
        s.ldc = h.out.dim() == 2 ? (int) h.out.stride(0) : 0;
        s.ld_sa = (int) h.sa.size(1);
        s.N = N;
        s.epi = h.epi;
        s.n_tiles = N / box_n;
        s.cta_start = cta;
        cta += m_tiles * s.n_tiles;
    }
    kern<<<cta, C::THREADS, C::SMEM_BYTES, stream>>>(p);
    cuda_check(cudaPeekAtLastError());
}

template <class C>
static void g_run(const std::vector<GSegHost>& segs, int M, int K, float act_limit, const GQuantOut* qo,
                  cudaStream_t stream)
{
    if (igemm_scales_fo()) g_launch<C, true>(segs, M, K, act_limit, qo, stream);
    else g_launch<C, false>(segs, M, K, act_limit, qo, stream);
}

// Tile choice per call (all configurations are bit-identical). Measured on the RTX 5090 under its 475 W cap
// (20-int8-gemm-efficiency, bench/igemm_grp_test.py): with the per-128-K block scales a 128 x 256 tile does not fit
// in registers without splitting the warp tile into sequential sub-tiles, and for plain epilogues it runs 2-6%
// below 128 x 128 (fewer instructions per cycle, the clock rises at the same power); with a single-A SwiGLU
// segment (gate + up columns of the same outputs in one CTA) 128 x 256 / 64-K stages is the fastest (+5% vs two
// GEMMs + silu_mul). Configurations needing more shared memory than the device offers are skipped.
static int g_auto_cfg(const std::vector<GSegHost>& segs, int device)
{
    static int smem_optin[MAX_DEVICES] = {};
    if (!smem_optin[device]) smem_optin[device] = (int) at::cuda::getDeviceProperties(device)->sharedMemPerBlockOptin;
    bool swiglu = false;
    for (auto& s : segs) swiglu |= s.epi == EPI_SWIGLU;
    if (swiglu && smem_optin[device] >= GCfg2::SMEM_BYTES) return 2;
    if (swiglu && smem_optin[device] >= GCfg4::SMEM_BYTES) return 4;
    if (smem_optin[device] >= GCfg0::SMEM_BYTES) return 0;
    return -1;
}

// ---------------------------------------------------------------------------------------------------------------
// Activation quantizer: one warp per (row, 128-K block). xq[m, kb*128 + i] = round(h_i / sa[kb, m]), where
// h = H128 . (x[m, kb*128 ..] * suh[kb*128 ..]) / sqrt(128) in fp32 (natural-order Sylvester, as had_r_128) and
// sa[kb, m] = max_i |h_i| / 127.

__global__ void __launch_bounds__(256)
quant_act_kernel(const half* __restrict__ x, const half* __restrict__ suh, int8_t* __restrict__ xq,
                 float* __restrict__ sa, int M, int K, int ldx, int ld_sa, bool fo)
{
    const int KB = K / 128;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= M * KB) return;
    const int m = wid / KB, kb = wid % KB;
    const half4 v = reinterpret_cast<const half4*>(x + (size_t) m * ldx + kb * 128)[lane];
    const half4 s = reinterpret_cast<const half4*>(suh + kb * 128)[lane];
    int8_quant_block128_store(v, s, lane, xq + (size_t) m * K + kb * 128,
                              sa + (size_t) kb * ld_sa + (fo ? igemm_fo_row(m) : m));
}


// Multi-basis variant (sibling projections with their own suh, exact grouping): x is read once per (row, block),
// each sibling s gets xq[s] / sa[s] exactly as quant_act_kernel would produce them.
struct QMulti
{
    const half* suh[GMAX_SEG];
    int8_t* xq[GMAX_SEG];
    float* sa[GMAX_SEG];
    int ld_sa[GMAX_SEG];
    int S;
};

__global__ void __launch_bounds__(256)
quant_act_multi_kernel(const half* __restrict__ x, const __grid_constant__ QMulti q, int M, int K, int ldx, bool fo)
{
    const int KB = K / 128;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= M * KB) return;
    const int m = wid / KB, kb = wid % KB;
    const half4 v = reinterpret_cast<const half4*>(x + (size_t) m * ldx + kb * 128)[lane];
    #pragma unroll 1
    for (int si = 0; si < q.S; ++si)
    {
        const half4 s = reinterpret_cast<const half4*>(q.suh[si] + kb * 128)[lane];
        int8_quant_block128_store(v, s, lane, q.xq[si] + (size_t) m * K + kb * 128,
                                  q.sa[si] + (size_t) kb * q.ld_sa[si] + (fo ? igemm_fo_row(m) : m));
    }
}

} // namespace igemm

// x [M, K] fp16 (rows may be strided, 8-byte aligned), suh [K] fp16 -> xq [M, K] int8, sa [K/128, ld_sa] fp32 in the
// GEMM's block-scale layout (igemm_layout.cuh; ld_sa = sa.size(1) >= M, rounded up to 128 for the fragment order)
void int8_quant_act(at::Tensor x, at::Tensor suh, at::Tensor xq, at::Tensor sa)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(suh, kHalf);
    TORCH_CHECK(xq.dtype() == at::kChar, "int8_quant_act: xq must be int8");
    TORCH_CHECK_DTYPE(sa, kFloat);
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1, "int8_quant_act: x must be 2D with contiguous rows");
    const int M = x.size(0), K = x.size(1);
    TORCH_CHECK(K % 128 == 0, "int8_quant_act: K must be a multiple of 128");
    TORCH_CHECK(x.stride(0) % 4 == 0 && ((uintptr_t) x.data_ptr() & 7) == 0, "int8_quant_act: x alignment");
    TORCH_CHECK(suh.numel() == K, "int8_quant_act: suh size");
    TORCH_CHECK(xq.is_contiguous() && xq.size(0) == M && xq.size(1) == K, "int8_quant_act: xq shape");
    const bool fo = igemm_scales_fo();
    TORCH_CHECK(sa.is_contiguous() && sa.size(0) == K / 128 && sa.size(1) >= (fo ? (M + 127) / 128 * 128 : M),
                "int8_quant_act: sa shape");
    if (!M) return;
    const int64_t warps = (int64_t) M * (K / 128);
    const int blocks = (int) ((warps * 32 + 255) / 256);
    igemm::quant_act_kernel<<<blocks, 256, 0, stream>>>(
        (const half*) x.data_ptr(), (const half*) suh.data_ptr(), (int8_t*) xq.data_ptr(), (float*) sa.data_ptr(),
        M, K, (int) x.stride(0), (int) sa.size(1), fo);
    cuda_check(cudaPeekAtLastError());
}

// INT8 prefill GEMM (sm_120 only; false = device/shape not covered, the caller uses the fp16 path).
//   epi 0: c fp16 = A @ B        epi 1: c fp32 = A @ B        epi 2: c fp32 += A @ B
//   epi 3: c fp16 = silu(A @ B) * (A2 @ B2)   (xq2/sa2/wq2/sw2 = the up projection's operands)
// cfg < 0: default configuration for the epilogue; otherwise force configuration cfg (benchmarks)
bool igemm_tma(at::Tensor xq, at::Tensor sa, at::Tensor wq, at::Tensor sw,
               c10::optional<at::Tensor> xq2, c10::optional<at::Tensor> sa2,
               c10::optional<at::Tensor> wq2, c10::optional<at::Tensor> sw2,
               at::Tensor c, int64_t epi, double act_limit, int64_t cfg)
{
    using namespace igemm;
    if (!xq.is_cuda() || !device_ok(xq.device().index())) return false;
    const at::cuda::OptionalCUDAGuard device_guard(xq.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    static const int forced = [] { const char* e = std::getenv("EXL3_IGEMM_CFG"); return e ? std::atoi(e) : -1; }();
    if (cfg < 0) cfg = forced;
    if (epi == EPI_SWIGLU)
    {
        if (!xq2.has_value() || !sa2.has_value() || !wq2.has_value() || !sw2.has_value()) return false;
        if (cfg < 0) cfg = 3;
        switch (cfg)
        {
            case 3: return run_swiglu<Cfg3>(xq, sa, wq, sw, *xq2, *sa2, *wq2, *sw2, c, (float) act_limit, stream);
            case 4: return run_swiglu<Cfg4>(xq, sa, wq, sw, *xq2, *sa2, *wq2, *sw2, c, (float) act_limit, stream);
            default: return false;
        }
    }
    if (cfg < 0) cfg = 0;
    switch (cfg)
    {
        case 0: return run_plain<Cfg0>(xq, sa, wq, sw, c, (int) epi, stream);
        case 1: return run_plain<Cfg1>(xq, sa, wq, sw, c, (int) epi, stream);
        case 2: return run_plain<Cfg2>(xq, sa, wq, sw, c, (int) epi, stream);
        default: return false;
    }
}

// x [M, K] fp16 -> for each s: xq[s] [M, K] int8, sa[s] scales, in the basis of suh[s] (bit-identical to separate
// int8_quant_act calls; x is read once)
void int8_quant_act_multi(at::Tensor x, std::vector<at::Tensor> suh, std::vector<at::Tensor> xq, std::vector<at::Tensor> sa)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(x, kHalf);
    const size_t S = suh.size();
    TORCH_CHECK(S >= 1 && S <= igemm::GMAX_SEG && xq.size() == S && sa.size() == S, "int8_quant_act_multi: lists");
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1, "int8_quant_act_multi: x must be 2D with contiguous rows");
    const int M = x.size(0), K = x.size(1);
    TORCH_CHECK(K % 128 == 0, "int8_quant_act_multi: K must be a multiple of 128");
    TORCH_CHECK(x.stride(0) % 4 == 0 && ((uintptr_t) x.data_ptr() & 7) == 0, "int8_quant_act_multi: x alignment");
    const bool fo = igemm_scales_fo();
    igemm::QMulti q;
    memset(&q, 0, sizeof(q));
    q.S = (int) S;
    for (size_t i = 0; i < S; ++i)
    {
        TORCH_CHECK_DTYPE(suh[i], kHalf);
        TORCH_CHECK(suh[i].numel() == K && suh[i].is_contiguous(), "int8_quant_act_multi: suh size");
        TORCH_CHECK(xq[i].dtype() == at::kChar && xq[i].is_contiguous() && xq[i].size(0) == M && xq[i].size(1) == K,
                    "int8_quant_act_multi: xq shape");
        TORCH_CHECK(sa[i].dtype() == at::kFloat && sa[i].is_contiguous() && sa[i].size(0) == K / 128 &&
                    sa[i].size(1) >= (fo ? (M + 127) / 128 * 128 : M), "int8_quant_act_multi: sa shape");
        q.suh[i] = (const half*) suh[i].data_ptr();
        q.xq[i] = (int8_t*) xq[i].data_ptr();
        q.sa[i] = (float*) sa[i].data_ptr();
        q.ld_sa[i] = (int) sa[i].size(1);
    }
    if (!M) return;
    const int64_t warps = (int64_t) M * (K / 128);
    const int blocks = (int) ((warps * 32 + 255) / 256);
    igemm::quant_act_multi_kernel<<<blocks, 256, 0, stream>>>((const half*) x.data_ptr(), q, M, K, (int) x.stride(0), fo);
    cuda_check(cudaPeekAtLastError());
}

// Grouped INT8 GEMM v2 (sm_120): segments i = 0..n-1 share M and K; segment i computes out[i] from (xq[i], sa[i])
// and (wq[i], sw[i]) with epilogue epi[i] (0 fp16, 1 fp32, 2 fp32 add, 3 SwiGLU with (wq2[i], sw2[i]) as the up
// projection; wq2 / sw2 entries of other segments are ignored). False = not covered (the caller falls back).
// cfg < 0: tile configuration chosen per call (EXL3_IGEMM_GRP_CFG forces one).
static bool igemm_grp_impl(std::vector<at::Tensor>& xq, std::vector<at::Tensor>& sa, std::vector<at::Tensor>& wq,
                           std::vector<at::Tensor>& sw, std::vector<at::Tensor>& wq2, std::vector<at::Tensor>& sw2,
                           std::vector<at::Tensor>& out, std::vector<int64_t>& epi, double act_limit, int64_t cfg,
                           const at::Tensor* qxq, const at::Tensor* qsa, const at::Tensor* qsuh)
{
    using namespace igemm;
    const size_t n = xq.size();
    if (n < 1 || n > GMAX_SEG || sa.size() != n || wq.size() != n || sw.size() != n || wq2.size() != n ||
        sw2.size() != n || out.size() != n || epi.size() != n) return false;
    if (!xq[0].is_cuda() || !device_ok(xq[0].device().index())) return false;
    const at::Device dev = xq[0].device();
    const at::cuda::OptionalCUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (xq[0].dim() != 2) return false;
    const int64_t M = xq[0].size(0), K = xq[0].size(1);
    if (M < 1 || K < 128 || K % 128 || M > std::numeric_limits<int>::max() / 2 || K > std::numeric_limits<int>::max() / 2)
        return false;
    const bool fo = igemm_scales_fo();
    bool any_swiglu = false;
    std::vector<GSegHost> segs(n);
    for (size_t i = 0; i < n; ++i)
    {
        const int e = (int) epi[i];
        if (e < EPI_F16 || e > EPI_SWIGLU) return false;
        const bool swg = e == EPI_SWIGLU;
        any_swiglu |= swg;
        if (wq[i].dim() != 2 || out[i].dim() != 2) return false;
        const int64_t N = wq[i].size(0);
        if (N < 128 || N % 128 || N > std::numeric_limits<int>::max() / 2) return false;
        if (!operand_ok(xq[i], sa[i], M, K, dev, true, fo) || !operand_ok(wq[i], sw[i], N, K, dev, false, fo)) return false;
        if (swg && !operand_ok(wq2[i], sw2[i], N, K, dev, false, fo)) return false;
        const at::Tensor& c = out[i];
        if (!qxq)       // (with the INT8 operand output the fp16 product is not written)
        {
            if (!c.is_cuda() || c.device() != dev) return false;
            if ((e == EPI_F32_ADD || e == EPI_F32) ? c.dtype() != at::kFloat : c.dtype() != at::kHalf) return false;
            if (c.size(0) != M || c.size(1) != N || c.stride(1) != 1) return false;
            if (c.stride(0) < N || c.stride(0) > std::numeric_limits<int>::max() || c.stride(0) % 2 != 0) return false;
            if ((uintptr_t) c.data_ptr() & (c.dtype() == at::kFloat ? 7 : 3)) return false;
        }
        segs[i] = { xq[i], sa[i], wq[i], sw[i], swg ? wq2[i] : wq[i], swg ? sw2[i] : sw[i], c, e };
    }
    static const int forced = [] { const char* e = std::getenv("EXL3_IGEMM_GRP_CFG"); return e ? std::atoi(e) : -1; }();
    if (cfg < 0) cfg = forced;
    if (cfg < 0) cfg = g_auto_cfg(segs, dev.index());
    if (cfg < 0 || cfg >= G_NUM_CFGS) return false;
    // coverage of the chosen tiling: N divisible by the (output) tile width
    for (auto& s : segs)
    {
        const int bn = s.epi == EPI_SWIGLU ? G_BN[cfg] / 2 : G_BN[cfg];
        if (s.wq.size(0) % bn) return false;
        if (s.epi == EPI_SWIGLU && !G_SWG[cfg]) return false;
    }
    // INT8 operand out of the SwiGLU epilogue: one SwiGLU segment, 128-column output tiles
    GQuantOut qo = {};
    if (qxq)
    {
        if (n != 1 || segs[0].epi != EPI_SWIGLU || G_BN[cfg] != 256) return false;
        const int64_t N = segs[0].wq.size(0);
        if (!operand_ok(*qxq, *qsa, M, N, dev, true, fo)) return false;
        if (!qsuh->is_cuda() || qsuh->device() != dev || qsuh->dtype() != at::kHalf || !qsuh->is_contiguous() ||
            qsuh->numel() != N || ((uintptr_t) qsuh->data_ptr() & 7)) return false;
        qo.q_xq = (int8_t*) qxq->data_ptr();
        qo.q_sa = (float*) qsa->data_ptr();
        qo.q_suh = (const half*) qsuh->data_ptr();
        qo.q_ldx = (int) N;
        qo.q_ld_sa = (int) qsa->size(1);
    }
    const GQuantOut* qp = qxq ? &qo : nullptr;
    const float lim = (float) act_limit;
    switch (cfg)
    {
        case 0: g_run<GCfg0>(segs, (int) M, (int) K, lim, qp, stream); break;
        case 1: g_run<GCfg1>(segs, (int) M, (int) K, lim, qp, stream); break;
        case 2: g_run<GCfg2>(segs, (int) M, (int) K, lim, qp, stream); break;
        case 3: g_run<GCfg3>(segs, (int) M, (int) K, lim, qp, stream); break;
        case 4: g_run<GCfg4>(segs, (int) M, (int) K, lim, qp, stream); break;
        case 5: g_run<GCfg5>(segs, (int) M, (int) K, lim, qp, stream); break;
        default: return false;
    }
    return true;
}

bool igemm_grp(std::vector<at::Tensor> xq, std::vector<at::Tensor> sa, std::vector<at::Tensor> wq,
               std::vector<at::Tensor> sw, std::vector<at::Tensor> wq2, std::vector<at::Tensor> sw2,
               std::vector<at::Tensor> out, std::vector<int64_t> epi, double act_limit, int64_t cfg)
{
    return igemm_grp_impl(xq, sa, wq, sw, wq2, sw2, out, epi, act_limit, cfg, nullptr, nullptr, nullptr);
}

// Single-A SwiGLU GEMM (gate wq / sw, up wq2 / sw2 on one activation operand xq / sa) whose epilogue emits the
// consumer's INT8 operand (qxq [M, N] int8, qsa block scales, in the basis of qsuh [N]) instead of the fp16 product.
// Bit-identical to igemm_grp with epi 3 followed by int8_quant_act(product, qsuh, qxq, qsa). False = not covered
// (needs a 128 x 256 tiling).
bool igemm_grp_swiglu_q(at::Tensor xq, at::Tensor sa, at::Tensor wq, at::Tensor sw, at::Tensor wq2, at::Tensor sw2,
                        at::Tensor qxq, at::Tensor qsa, at::Tensor qsuh, double act_limit, int64_t cfg)
{
    std::vector<at::Tensor> vxq = { xq }, vsa = { sa }, vwq = { wq }, vsw = { sw }, vwq2 = { wq2 }, vsw2 = { sw2 };
    std::vector<at::Tensor> vout = { qxq };
    std::vector<int64_t> vepi = { igemm::EPI_SWIGLU };
    return igemm_grp_impl(vxq, vsa, vwq, vsw, vwq2, vsw2, vout, vepi, act_limit, cfg, &qxq, &qsa, &qsuh);
}
