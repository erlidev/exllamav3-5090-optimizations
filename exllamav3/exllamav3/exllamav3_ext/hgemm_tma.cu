// TMA + warp-specialized fp16-accumulator GEMM for the reconstruct (prefill) path on GeForce Blackwell.
//
// Arithmetic per output element is identical to hgemm_f16acc's sm_120 ("tuned") layout: every 32-wide K slice
// is two chained m16n8k16 fp16-accumulator MMAs started from zero, and the fp16 partial is added to an fp32 total
// (add.rn.f32.f16) in ascending K order. The CTA tile, the warp tiling and the schedule do not enter that per-element
// computation, so the results are bit-identical to hgemm_f16acc.
//
// What differs is how the operands get to the tensor cores:
//   - one producer warp issues TMA bulk-tensor loads (A: [BM x BK] box; B: BN/64 boxes of [BK x 64]) with
//     64B/128B swizzle into a STAGES-deep ring guarded by full/empty mbarriers; no consumer thread computes
//     addresses or waits on cp.async groups, and there is no CTA-wide __syncthreads in the mainloop;
//   - 8 consumer warps with 64x64 warp tiles (128x256 CTA tile): 2x fewer shared-memory fragment loads per MMA
//     than the 64x32 warp tiles of the cp.async kernel;
//   - token-fast raster: consecutive CTAs share one weight column tile, so each weight tile is read from DRAM once
//     per wave while the activation stays L2-resident.
//
// C = A @ B, A [M, K] fp16 (packed rows), B [K, N] fp16 (packed rows), C [M, N] fp16 or fp32 with row stride ldc.
// K % BK == 0, N % BN == 0, 16-byte aligned A/B; M arbitrary (TMA zero-fills rows >= M, stores are predicated).

#include <cuda_fp16.h>
#include <cuda.h>
#include "hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "cuda_drv.h"
#include "quant/exl3_devctx.cuh"
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace tmagemm
{

template <int BM_, int BN_, int BK_, int STAGES_, int WARPS_M_, int WARPS_N_>
struct Cfg
{
    static constexpr int BM = BM_, BN = BN_, BK = BK_, STAGES = STAGES_;
    static constexpr int WARPS_M = WARPS_M_, WARPS_N = WARPS_N_;
    static constexpr int CWARPS = WARPS_M * WARPS_N;
    static constexpr int THREADS = (CWARPS + 1) * 32;
    static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
    static constexpr int MT = WM / 16, NT = WN / 8;
    static constexpr int A_ROW_BYTES = BK * 2;
    static constexpr int A_BYTES = BM * A_ROW_BYTES;
    static constexpr int B_BOXES = BN / 64;
    static constexpr int B_BOX_BYTES = BK * 128;
    static constexpr int B_BYTES = B_BOXES * B_BOX_BYTES;
    static constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static constexpr int SMEM_BYTES = STAGES * STAGE_BYTES + 1024 + 2 * STAGES * 8;
    static_assert(BK == 32 || BK == 64, "BK");
    static_assert(BM <= 256 && BN % 64 == 0 && NT % 2 == 0 && WM % 16 == 0, "tile");
    static_assert(A_BYTES % 1024 == 0 && B_BOX_BYTES % 1024 == 0, "swizzle atoms must stay 1024-byte aligned");
    static_assert(SMEM_BYTES <= 101376, "smem");
};

// TMA swizzle (Swizzle<log2(ROW_BYTES/16), 4, 3>): the 16-byte chunk index is XORed with address bits 7.., counted
// from a 1024-byte aligned box base.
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
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma_f16(uint32_t* c, const uint32_t* a, const uint32_t* b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Same conversion + addition as hgemm_f16acc (add_half_pair): bit-identical fp32 totals
__device__ __forceinline__ void add_half_pair(float& a, float& b, uint32_t h)
{
#if __CUDA_ARCH__ >= 1000
    asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; "
                 "add.rn.f32.f16 %0, lo, %0; add.rn.f32.f16 %1, hi, %1; }"
                 : "+f"(a), "+f"(b) : "r"(h));
#else
    float2 f = __half22float2(*reinterpret_cast<half2*>(&h));
    a += f.x;
    b += f.y;
#endif
}

#endif

template <class C, bool OUT_F32>
__global__ void __launch_bounds__(C::THREADS, 1)
gemm_kernel
(
    const __grid_constant__ CUtensorMap tm_a,
    const __grid_constant__ CUtensorMap tm_b,
    void* __restrict__ out,
    int M, int N, int K, int ldc
)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int BM = C::BM, BN = C::BN, BK = C::BK, STAGES = C::STAGES;
    constexpr int MT = C::MT, NT = C::NT, WM = C::WM, WN = C::WN;

    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t bar_full = base + STAGES * C::STAGE_BYTES;
    const uint32_t bar_empty = bar_full + STAGES * 8;

    const int m_tiles = (M + BM - 1) / BM;
    const int m0 = (blockIdx.x % m_tiles) * BM;
    const int n0 = (blockIdx.x / m_tiles) * BN;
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

    // Producer warp: one thread streams the K tiles through the ring
    if (warp == C::CWARPS)
    {
        if (lane == 0)
        {
            for (int kt = 0; kt < KT; ++kt)
            {
                const int s = kt % STAGES;
                mbar_wait(bar_empty + 8 * s, ((kt / STAGES) & 1) ^ 1);
                mbar_expect_tx(bar_full + 8 * s, C::STAGE_BYTES);
                const uint32_t sa = base + s * C::STAGE_BYTES;
                tma_load_2d(sa, &tm_a, kt * BK, m0, bar_full + 8 * s);
                #pragma unroll
                for (int b = 0; b < C::B_BOXES; ++b)
                    tma_load_2d(sa + C::A_BYTES + b * C::B_BOX_BYTES, &tm_b, n0 + b * 64, kt * BK, bar_full + 8 * s);
            }
        }
        return;
    }

    // Consumer warps
    const int wm = warp / C::WARPS_N, wn = warp % C::WARPS_N;
    const int a_row = lane & 15, a_kc = lane >> 4;
    const int b_krow = (lane & 7) + ((lane >> 3) & 1) * 8, b_nc = lane >> 4;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

    for (int kt = 0; kt < KT; ++kt)
    {
        const int s = kt % STAGES;
        mbar_wait(bar_full + 8 * s, (kt / STAGES) & 1);
        const uint32_t sA = base + s * C::STAGE_BYTES;
        const uint32_t sB = sA + C::A_BYTES;

        #pragma unroll
        for (int kk = 0; kk < BK / 16; kk += 2)
        {
            uint32_t af[2][MT][4];
            uint32_t bf[2][NT][2];
            #pragma unroll
            for (int q = 0; q < 2; ++q)
            {
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                {
                    const uint32_t o = (wm * WM + i * 16 + a_row) * C::A_ROW_BYTES + ((kk + q) * 2 + a_kc) * 16;
                    ldsm_x4(af[q][i], sA + swz<C::A_ROW_BYTES>(o));
                }
                #pragma unroll
                for (int j = 0; j < NT; j += 2)
                {
                    const int n = wn * WN + j * 8 + b_nc * 8;
                    const uint32_t o = ((kk + q) * 16 + b_krow) * 128 + (n % 64) * 2;
                    uint32_t r[4];
                    ldsm_x4_t(r, sB + (n / 64) * C::B_BOX_BYTES + swz<128>(o));
                    bf[q][j][0] = r[0]; bf[q][j][1] = r[1];
                    bf[q][j + 1][0] = r[2]; bf[q][j + 1][1] = r[3];
                }
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                {
                    uint32_t h[2] = {};
                    mma_f16(h, af[0][i], bf[0][j]);
                    mma_f16(h, af[1][i], bf[1][j]);
                    add_half_pair(acc[i][j][0], acc[i][j][1], h[0]);
                    add_half_pair(acc[i][j][2], acc[i][j][3], h[1]);
                }
        }
        // All of this warp's shared reads for the stage are complete (their results fed the MMAs above)
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_empty + 8 * s);
    }

    const int g = lane >> 2, t = lane & 3;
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
                const float v0 = acc[i][j][h * 2], v1 = acc[i][j][h * 2 + 1];
                if constexpr (OUT_F32)
                {
                    float* c = reinterpret_cast<float*>(out) + (long long) row * ldc + col;
                    *reinterpret_cast<float2*>(c) = make_float2(v0, v1);
                }
                else
                {
                    half* c = reinterpret_cast<half*>(out) + (long long) row * ldc + col;
                    *reinterpret_cast<half2*>(c) = __floats2half2_rn(v0, v1);
                }
            }
        }
#endif
}

// Kernel configurations (index = cfg argument of the forced entry point)
using Cfg0 = Cfg<128, 256, 32, 4, 2, 4>;  // default: 64x64 warp tiles, 4 x 24 KB stages
using Cfg1 = Cfg<128, 256, 64, 2, 2, 4>;  // 2 x 48 KB stages
using Cfg2 = Cfg<256, 128, 32, 4, 4, 2>;  // tall tile
using Cfg3 = Cfg<128, 128, 64, 3, 2, 2>;  // 4 consumer warps, 64x64
using Cfg4 = Cfg<128, 128, 32, 4, 2, 4>;  // 8 consumer warps, 64x32 (narrow N)
using Cfg5 = Cfg<128, 128, 32, 6, 2, 4>;  // as 4, 6 stages
using Cfg6 = Cfg<128, 128, 64, 3, 2, 4>;  // as 4, BK 64, 3 stages
constexpr int NUM_CFGS = 7;

static CUtensorMap make_map(const void* ptr, uint64_t inner, uint64_t outer, uint64_t row_bytes,
                            uint32_t box_inner, uint32_t box_outer, CUtensorMapSwizzle swizzle)
{
    CUtensorMap m;
    cuuint64_t dims[2] = { inner, outer };
    cuuint64_t strides[1] = { row_bytes };
    cuuint32_t box[2] = { box_inner, box_outer };
    cuuint32_t elem_strides[2] = { 1, 1 };
    cuda_check_drv(CudaDrv::instance().tensor_map_encode_tiled(
        &m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return m;
}

template <class C>
static bool covered(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c)
{
    if (!a.is_cuda() || a.device() != b.device() || a.device() != c.device()) return false;
    if (a.dtype() != at::kHalf || b.dtype() != at::kHalf) return false;
    if (c.dtype() != at::kHalf && c.dtype() != at::kFloat) return false;
    if (a.dim() != 2 || b.dim() != 2 || c.dim() != 2) return false;
    int64_t M = a.size(0), K = a.size(1), N = b.size(1);
    if (b.size(0) != K || c.size(0) != M || c.size(1) != N) return false;
    if (M < 1 || K < C::BK || K % C::BK != 0 || N % C::BN != 0) return false;
    if (M > std::numeric_limits<int>::max() / 2 || K > std::numeric_limits<int>::max() / 2 ||
        N > std::numeric_limits<int>::max() / 2) return false;
    if (a.stride(1) != 1 || b.stride(1) != 1 || c.stride(1) != 1) return false;
    if (a.stride(0) != K || b.stride(0) != N) return false;
    if (c.stride(0) < N || c.stride(0) > std::numeric_limits<int>::max() || c.stride(0) % 2 != 0) return false;
    const uintptr_t out_align = c.dtype() == at::kFloat ? 8 : 4;
    if (((uintptr_t) a.data_ptr() & 15) || ((uintptr_t) b.data_ptr() & 15) ||
        ((uintptr_t) c.data_ptr() & (out_align - 1))) return false;
    return true;
}

template <class C, bool OUT_F32>
static void launch(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c, cudaStream_t stream)
{
    auto kern = gemm_kernel<C, OUT_F32>;
    static std::once_flag attr_set[MAX_DEVICES];
    const int device = a.device().index();
    TORCH_CHECK(device >= 0 && device < MAX_DEVICES, "hgemm_tma: device index");
    std::call_once(attr_set[device], [&]()
    {
        cuda_check(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_BYTES));
    });
    const int M = a.size(0), K = a.size(1), N = b.size(1);
    const CUtensorMap tm_a = make_map(a.data_ptr(), K, M, (uint64_t) K * 2, C::BK, C::BM,
                                      C::BK == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
    const CUtensorMap tm_b = make_map(b.data_ptr(), N, K, (uint64_t) N * 2, 64, C::BK, CU_TENSOR_MAP_SWIZZLE_128B);
    const int grid = ((M + C::BM - 1) / C::BM) * (N / C::BN);
    kern<<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(tm_a, tm_b, c.data_ptr(), M, N, K, (int) c.stride(0));
    cuda_check(cudaPeekAtLastError());
}

template <class C>
static bool try_cfg(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c, cudaStream_t stream)
{
    if (!covered<C>(a, b, c)) return false;
    if (c.dtype() == at::kFloat) launch<C, true>(a, b, c, stream);
    else launch<C, false>(a, b, c, stream);
    return true;
}

static bool run_cfg(int cfg, const at::Tensor& a, const at::Tensor& b, const at::Tensor& c, cudaStream_t stream)
{
    switch (cfg)
    {
        case 0: return try_cfg<Cfg0>(a, b, c, stream);
        case 1: return try_cfg<Cfg1>(a, b, c, stream);
        case 2: return try_cfg<Cfg2>(a, b, c, stream);
        case 3: return try_cfg<Cfg3>(a, b, c, stream);
        case 4: return try_cfg<Cfg4>(a, b, c, stream);
        case 5: return try_cfg<Cfg5>(a, b, c, stream);
        case 6: return try_cfg<Cfg6>(a, b, c, stream);
        default: return false;
    }
}

// EXL3_HGEMM_TMA: 0 = off, unset/1 = on (GeForce Blackwell, compute capability 12.x, only)
static bool enabled(int device)
{
    static const int env = [] { const char* e = std::getenv("EXL3_HGEMM_TMA"); return e ? std::atoi(e) : 1; }();
    if (env == 0 || device < 0 || device >= MAX_DEVICES) return false;
    static int major[MAX_DEVICES] = {};
    if (!major[device]) major[device] = at::cuda::getDeviceProperties(device)->major;
    return major[device] == 12;
}

// 128x128 tile, 8 consumer warps (64x32 warp tiles), BK 64 x 3 stages: fastest in-model under the power cap.
// Below ~3/4 of a wave of CTAs the cp.async kernel's 128x64 tile fills the GPU better.
// EXL3_HGEMM_TMA_CFG=<n> forces configuration n (experiments)
static int pick_cfg(const at::Tensor& a, const at::Tensor& b)
{
    static const int forced = [] { const char* e = std::getenv("EXL3_HGEMM_TMA_CFG"); return e ? std::atoi(e) : -1; }();
    const int64_t ctas = (a.size(0) + 127) / 128 * (b.size(1) / 128);
    if (ctas < 128) return -1;
    return forced >= 0 ? forced : 6;
}

} // namespace tmagemm

// Reconstruct-path GEMM on sm_120 (bit-identical to hgemm_f16acc); false = shape/device not covered
bool hgemm_tma_try(const at::Tensor& a, const at::Tensor& b, at::Tensor& c)
{
    if (!a.is_cuda() || !tmagemm::enabled(a.device().index())) return false;
    if (a.dim() != 2 || a.size(0) < HGEMM_TMA_MIN_ROWS) return false;
    if (!hgemm_f16acc_status(a.device().index())) return false;  // same numerics: follow EXL3_HGEMM_F16ACC
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    return tmagemm::run_cfg(tmagemm::pick_cfg(a, b), a, b, c, stream);
}

// Forced entry point (tests / benchmarks): returns false if the configuration doesn't cover the shape
bool hgemm_tma(at::Tensor a, at::Tensor b, at::Tensor c, int64_t cfg)
{
    TORCH_CHECK(a.is_cuda() && at::cuda::getDeviceProperties(a.device().index())->major >= 9,
                "hgemm_tma: needs compute capability 9.0+");
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    return tmagemm::run_cfg((int) cfg, a, b, c, stream);
}
