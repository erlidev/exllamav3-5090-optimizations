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
#include "quant/hadamard_inner.cuh"
#include "quant/exl3_devctx.cuh"
#include <cstdlib>
#include <limits>
#include <mutex>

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
    const uint32_t w = q8(h0) | (q8(h1) << 8) | (q8(h2) << 16) | (q8(h3) << 24);
    reinterpret_cast<uint32_t*>(xq + (size_t) m * K + kb * 128)[lane] = w;
    if (lane == 0) sa[(size_t) kb * ld_sa + (fo ? igemm_fo_row(m) : m)] = amax / 127.f;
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
