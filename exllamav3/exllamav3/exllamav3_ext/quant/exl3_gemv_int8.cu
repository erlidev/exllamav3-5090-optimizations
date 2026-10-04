#include <cuda_fp16.h>
#include "exl3_gemv_int8.cuh"
#include "exl3_gemv_int8_kernel.cuh"
#include "comp_units/exl3_gemv_int8_instances.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "exl3_devctx.cuh"
#include "hadamard_inner.cuh"
#include <cooperative_groups.h>
#include <cstdlib>
#include <set>
#include <map>


// Mode 0: disabled; 1: int8 + error-feedback residual pass (~15-16 bit effective activation
// precision, KL at parity with fp16 or better); 2: plain int8 (cheaper, ~0.9% output RMS deviation).
static int _exl3_gemv_int8_mode = 0;
bool _exl3_gemv_int8_mode_chk = false;

static int exl3_gemv_int8_mode()
{
    if (_exl3_gemv_int8_mode_chk) return _exl3_gemv_int8_mode;
    const char* e = getenv("EXL3_INT8_GEMV");
    _exl3_gemv_int8_mode = e ? atoi(e) : 2;
    _exl3_gemv_int8_mode_chk = true;
    return _exl3_gemv_int8_mode;
}

bool exl3_gemv_int8_enabled()
{
    return exl3_gemv_int8_mode() != 0;
}

// Highest K the int8 path accepts; above it the regular kernel wins. The fp16 pipeline must be
// compute/latency-limited for the reduced per-weight work to matter, and where that ends is
// per-arch. Ampere is DRAM-bound from K = 6 up (3090: int8 -29/-22/-9/-6% at K=2/3/4/5, then
// -11..-26% on wide shapes at K=6); Ada is marginal at K=6 (4090: -0..+7%, residual mode loses)
// and keeps the conservative gate. Hopper's fp16 kernel is per-SM INT-throughput-bound at K = 6
// (H200, issue #242: +26/+57% per call, +16% e2e), and Blackwell measures the same way (5090:
// +7..+19% at K=6 across shapes, fp16 kernel at only ~65-78% of DRAM peak; K=7/8 are flat).
// EXL3_INT8_GEMV_MAX_K overrides the per-arch default for testing on unmeasured parts (kernel
// instances exist up to K = 8; at m == 1, K = 7..8 fall through to the cooperative kernel)
int exl3_gemv_int8_max_k(int device)
{
    static const int env_max_k = [] { const char* e = getenv("EXL3_INT8_GEMV_MAX_K"); return e ? atoi(e) : 0; }();
    if (env_max_k) return MIN(env_max_k, 8);
    int cc = DevCtx::instance().get_cc(device);
    return (cc == CC_HOPPER || cc == CC_BLACKWELL) ? 6 : 5;
}

// Programmatic dependent launch for the m == 1 kernel: compute capability 12.x (the kernel's
// prefetch-then-wait prologue is compiled for sm_120+ only). EXL3_GEMV_PDL=0 turns it off
static bool exl3_gemv_int8_pdl(int device)
{
    static const int env = [] { const char* e = getenv("EXL3_GEMV_PDL"); return e ? atoi(e) : -1; }();
    static int major[MAX_DEVICES] = {};
    if (env == 0) return false;
    if (!major[device]) cuda_check(cudaDeviceGetAttribute(&major[device], cudaDevAttrComputeCapabilityMajor, device));
    return major[device] >= 12;
}

// Small-M path: m = 3..SQ_SMALLM_DEFAULT_M rows (e.g. the speculative-decoding verify) through the
// sq kernel, which streams the weights once for all rows (int8 activations, per-slice scales, the
// row products on the tensor cores, PDL + L2 prefetch) instead of the fp16 tensor-core kernel.
// Compute capability 12.x. Measured on the RTX 5090 over every layer class of a 27B 4-5 bpw model
// (K3-K6, n = 1024 ... 248320): -2..-20% vs the autotuned fp16 kernel at m = 3..6 on all shapes
// (K5 gate at m = 6 within +3%), mixed at m = 8 (-7..+9%: per-row staging and split-K combine grow
// with m while the fp16 kernel is flat), hence the default cap of 6. EXL3_GEMV_SMALLM=0 disables
// it, =N caps it at m <= N (2..8) on any arch. Returns the largest m the sq kernel takes.
#define SQ_SMALLM_DEFAULT_M 6
static int exl3_gemv_int8_sq_max_m(int device)
{
    static const int env = [] { const char* e = getenv("EXL3_GEMV_SMALLM"); return e ? atoi(e) : -1; }();
    static int major[MAX_DEVICES] = {};
    if (env == 0) return 2;
    if (env > 0) return MAX(2, MIN(env, SQ_MAX_M));
    if (!major[device]) cuda_check(cudaDeviceGetAttribute(&major[device], cudaDevAttrComputeCapabilityMajor, device));
    return major[device] == 12 ? SQ_SMALLM_DEFAULT_M : 2;
}

struct GemvInt8Workspace
{
    int* ws = nullptr;
    size_t ws_ints = 0;
};

static GemvInt8Workspace gemv_ws[MAX_DEVICES];
static std::set<void*> gemv_attr_set[MAX_DEVICES];
static std::map<std::pair<void*, size_t>, int> gemv_occ_cache[MAX_DEVICES];

typedef void (*gemv_int8_coop_fn)
    (const half*, const uint16_t*, void*, int, int, int, int*, const half*, half*, const half*);

static void* select_gemv_int8_kernel(int K, bool half_k, bool c_fp32, bool residual)
{
    if (half_k) switch (K)
    {
        case 1: return exl3_gemv_int8_coop_sel_h1(c_fp32, residual);
        case 2: return exl3_gemv_int8_coop_sel_h2(c_fp32, residual);
        case 3: return exl3_gemv_int8_coop_sel_h3(c_fp32, residual);
        default: return nullptr;
    }
    switch (K)
    {
        case 1: return exl3_gemv_int8_coop_sel_k1(c_fp32, residual);
        case 2: return exl3_gemv_int8_coop_sel_k2(c_fp32, residual);
        case 3: return exl3_gemv_int8_coop_sel_k3(c_fp32, residual);
        case 4: return exl3_gemv_int8_coop_sel_k4(c_fp32, residual);
        case 5: return exl3_gemv_int8_coop_sel_k5(c_fp32, residual);
        case 6: return exl3_gemv_int8_coop_sel_k6(c_fp32, residual);
        case 7: return exl3_gemv_int8_coop_sel_k7(c_fp32, residual);
        case 8: return exl3_gemv_int8_coop_sel_k8(c_fp32, residual);
    }
    return nullptr;
}

static void* select_gemv_int8_sq_kernel(int K, bool half_k, int M, bool c_fp32, bool residual)
{
    if (half_k) switch (K)
    {
        case 1: return exl3_gemv_int8_sq_sel_h1(M, c_fp32, residual);
        case 2: return exl3_gemv_int8_sq_sel_h2(M, c_fp32, residual);
        case 3: return exl3_gemv_int8_sq_sel_h3(M, c_fp32, residual);
        default: return nullptr;
    }
    switch (K)
    {
        case 1: return exl3_gemv_int8_sq_sel_k1(M, c_fp32, residual);
        case 2: return exl3_gemv_int8_sq_sel_k2(M, c_fp32, residual);
        case 3: return exl3_gemv_int8_sq_sel_k3(M, c_fp32, residual);
        case 4: return exl3_gemv_int8_sq_sel_k4(M, c_fp32, residual);
        case 5: return exl3_gemv_int8_sq_sel_k5(M, c_fp32, residual);
        case 6: return exl3_gemv_int8_sq_sel_k6(M, c_fp32, residual);
    }
    return nullptr;
}

// Fixed-size per-device workspace shared by the sq and coop paths, allocated once and never
// reallocated: the pointer is baked as a kernel argument into captured CUDA graphs, so growing the
// buffer would leave every previously captured graph with a dangling workspace pointer (and let a
// reallocation clobber the self-resetting completion counters at the start of the buffer). Zeroed
// at allocation so the counters begin at zero. Callers must reject work that exceeds the fixed size
// (returns nullptr) and fall through to a non-workspace path.
#define GEMV_INT8_WS_INTS (WORKSPACE_SIZE / sizeof(int))    // 16 MB
static int* gemv_int8_get_ws(int device, size_t ws_ints)
{
    if (ws_ints > GEMV_INT8_WS_INTS) return nullptr;
    GemvInt8Workspace& ws = gemv_ws[device];
    if (!ws.ws)
    {
        cuda_check(cudaMalloc(&ws.ws, GEMV_INT8_WS_INTS * sizeof(int)));
        cuda_check(cudaMemset(ws.ws, 0, GEMV_INT8_WS_INTS * sizeof(int)));
        ws.ws_ints = GEMV_INT8_WS_INTS;
    }
    return ws.ws;
}

// m == 1 fast path: per-slice-scale kernel, regular launch. Returns false to fall through to the
// cooperative kernel (and from there to the regular fp16 kernel).
static bool exl3_gemv_int8_sq
(
    const half* A_ptr, const uint16_t* B_ptr, void* C_ptr,
    int size_m, int size_k, int size_n, int K, bool half_k, bool c_fp32, bool residual,
    const half* suh_ptr, half* A_had_ptr, const half* svh_ptr,
    int device, int num_sms, cudaStream_t stream, Graph* graph
)
{
    if (size_m > SQ_MAX_M) return false;
    int M = size_m;
    void* fn = select_gemv_int8_sq_kernel(K, half_k, M, c_fp32, residual);
    if (!fn) return false;

    int rows_max = gemv_int8_sq_rows_max(M, residual);

    // Mirror of the kernel's work decomposition (single-wave rule with a half-wave floor)
    auto decomp = [&] (int grid_, int& ksplit, int& rows_per)
    {
        int rows_total = size_k / 16;
        int nb256 = size_n / 256;
        int r = CEIL_DIVIDE(rows_total * nb256, grid_);
        rows_per = (MAX(r, MIN(2 * r, 32)) + 7) & ~7;
        rows_per = MAX(rows_per, SQ_MINROWS);
        rows_per = MIN(rows_per, rows_max);
        rows_per = MIN(rows_per, (rows_total + 7) & ~7);
        ksplit = CEIL_DIVIDE(rows_total, rows_per);
    };
    // Mirror of the kernel's shared layout (small-M path: union of M row-half regions and the
    // epilogue's tmp + per-slice scales, plus M padded int8 activation rows; see the kernel)
    bool smallm = gemv_int8_sq_par_stage(M);
    auto smem_for = [&] (int rows_per) -> size_t
    {
        int ksplit_ = MIN(CEIL_DIVIDE(size_k / 16, rows_per), SQ_KSPLIT_CAP);
        return (size_t) gemv_int8_sq_smem_bytes(K, half_k, M, residual, rows_per, ksplit_);
    };

    if (gemv_attr_set[device].find(fn) == gemv_attr_set[device].end())
    {
        // Shape-independent bound (the small-M scale table is at most SQ_KSPLIT_CAP x M)
        size_t smem_bound = smallm ? (size_t) gemv_int8_sq_smem_bytes(K, half_k, M, residual, rows_max, SQ_KSPLIT_CAP)
                                   : smem_for(rows_max);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bound);
        // Match the tensor-core kernels' shared-memory carveout: these kernels interleave with
        // them (hundreds of launches per decoded token), and a smaller carveout would make the GPU
        // drain and reconfigure the SMs on every transition - measured at ~4 us per launch in
        // graph replay
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        gemv_attr_set[device].insert(fn);
        cuda_check(cudaPeekAtLastError());
    }

    int ksplit, rows_per;
    decomp(6 * num_sms, ksplit, rows_per);
    size_t smem_guess = smem_for(rows_per);
    int maxb;
    auto occ_key = std::make_pair(fn, smem_guess);
    auto occ_it = gemv_occ_cache[device].find(occ_key);
    if (occ_it != gemv_occ_cache[device].end()) maxb = occ_it->second;
    else
    {
        maxb = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, fn, NUM_THREADS, smem_guess);
        gemv_occ_cache[device][occ_key] = maxb;
    }
    int grid = MIN(MAX(maxb, 1) * num_sms, 1024);
    decomp(grid, ksplit, rows_per);
    size_t smem = smem_for(rows_per);
    // Small-M path: the shared memory per block grows with M, so check that the grid (which sets the
    // decomposition) is actually co-resident at the final size and shrink it otherwise (one wave)
    if (smallm)
    {
        for (int it = 0; it < 4; ++it)
        {
            int maxb2 = 1;
            auto key2 = std::make_pair(fn, smem);
            auto it2 = gemv_occ_cache[device].find(key2);
            if (it2 != gemv_occ_cache[device].end()) maxb2 = it2->second;
            else
            {
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb2, fn, NUM_THREADS, smem);
                gemv_occ_cache[device][key2] = maxb2;
            }
            if (MAX(maxb2, 1) * num_sms >= grid) break;
            grid = MIN(MAX(maxb2, 1) * num_sms, 1024);
            decomp(grid, ksplit, rows_per);
            smem = smem_for(rows_per);
        }
    }
    if (ksplit > SQ_KSPLIT_CAP) return false;
    if (size_n / 256 > SQ_COUNTERS_CAP) return false;

    int pstride = size_n * (residual ? 2 : 1);
    int* ws_ptr = gemv_int8_get_ws(device, SQ_WS_RESERVED + (size_t) ksplit * M * pstride);
    if (!ws_ptr) return false;

    void* kernelArgs[] =
    {
        (void*) &A_ptr,
        (void*) &B_ptr,
        (void*) &C_ptr,
        (void*) &size_m,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &ws_ptr,
        (void*) &suh_ptr,
        (void*) &A_had_ptr,
        (void*) &svh_ptr
    };

    // sm_120: programmatic dependent launch (the kernel prefetches weights and then waits on the
    // previous grid; see exl3_gemv_int8_sq_kernel). EXL3_GEMV_PDL=0 disables it
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(NUM_THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = exl3_gemv_int8_pdl(device) ? 1 : 0;
    cudaError_t err = cudaLaunchKernelExC(&cfg, fn, kernelArgs);
    if (err != cudaSuccess)
    {
        // Nothing was captured: the caller's fallback kernel records its own parameter sites
        cudaGetLastError();
        return false;
    }
    if (graph)
    {
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_gemm_B_trellis, 1);
        graph->record_param(fn, GP_gemm_C, 2);
        graph->record_param(fn, GP_gemm_B_suh, 7);
        graph->record_param(fn, GP_gemm_A_had, 8);
        graph->record_param(fn, GP_gemm_B_svh, 9);
        graph->record_param(fn, GP_end, 0);
    }
    return true;
}

bool exl3_gemv_int8
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    cudaStream_t stream,
    Graph* graph
)
{
    if (!suh.has_value() || !A_had.has_value() || !svh.has_value()) return false;

    // 16 * K uint16 per tile, 16 * K + 8 at the half-integer rates (mul1 only, which this path is anyway)
    const int tile_u16 = B.size(2);
    const bool half_k = (tile_u16 % 16) != 0;
    int K = tile_u16 / 16;
    if (half_k && (tile_u16 % 16 != 8 || K > 3)) return false;
    int size_k = A.size(-1);
    int size_n = B.size(1) * 16;
    int size_m = A.numel() / size_k;
    if (size_n % 256) return false;
    if (size_k % 128) return false;

    int device;
    cudaGetDevice(&device);
    // Half-integer rates take the gate of the integer rate above them
    if (K < 1 || K + (half_k ? 1 : 0) > exl3_gemv_int8_max_k(device)) return false;

    // Both int8 kernels below size their shared memory against a fixed ~80 KB budget baked into
    // gemv_int8_sq_rows_max() and the coop path's 768-row bound, and - critically - the kernels
    // recompute rows_per from those same constants on the device, so the host cannot simply ask
    // for less without desyncing the two. On Turing (64 KB) the cudaFuncSetAttribute would fail
    // and the following cuda_check would abort the process. This path is a decode-time
    // optimization over the regular fp16 tensor-core kernel, which handles the same work, so
    // declining is a performance loss and nothing more.
    if (DevCtx::instance().get_smem_max(device) < 80 * 1024) return false;

    int num_sms = DevCtx::instance().get_num_sms(device);
    bool c_fp32 = C.dtype() == at::kFloat;
    bool residual = exl3_gemv_int8_mode() == 1;

    // Per-slice-scale kernel: m == 1, plus m == 2 in plain int8 mode (rows share the decoded
    // weights and the B stream; measured on 3090, larger m and batched residual lose to the fp16
    // tensor-core kernel), plus m = 3..8 on the small-M path (sm_12x, see exl3_gemv_int8_sq_max_m).
    // Falls through to the cooperative kernel on a constraint miss at m == 1; batched rows beyond
    // the gate go straight to the regular kernel.
    if (size_m <= (residual ? 1 : exl3_gemv_int8_sq_max_m(device)) && exl3_gemv_int8_sq(
        (const half*) A.data_ptr(), (const uint16_t*) B.data_ptr(), C.data_ptr(),
        size_m, size_k, size_n, K, half_k, c_fp32, residual,
        (const half*) suh->data_ptr(), (half*) A_had->data_ptr(), (const half*) svh->data_ptr(),
        device, num_sms, stream, graph))
        return true;
    if (size_m > 1) return false;

    void* fn = select_gemv_int8_kernel(K, half_k, c_fp32, residual);
    if (!fn) return false;

    // Mirror the kernel's work decomposition for the shared memory size; grid = max co-resident
    // blocks (natural register allocation measures faster than forcing higher occupancy)
    auto smem_for_grid = [&] (int grid_) -> size_t
    {
        int rows_total = size_k / 16;
        int nb256 = size_n / 256;
        int smem_rows_max = residual ? 384 : 768;
        int ksplit = CEIL_DIVIDE(4 * grid_, nb256);
        ksplit = MAX(ksplit, CEIL_DIVIDE(rows_total, smem_rows_max));
        ksplit = MIN(ksplit, rows_total);
        int rows_per = CEIL_DIVIDE(rows_total, ksplit);
        size_t stage = (size_t) gemv_int8_stage_bytes(K, half_k);
        return MAX((size_t) rows_per * 16 * 4 * (residual ? 2 : 1) + stage, (size_t) 8 * 128 * 4);
    };

    if (gemv_attr_set[device].find(fn) == gemv_attr_set[device].end())
    {
        // Upper bound over all shapes: smem_rows_max * 64 B
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 768 * 16 * 4 + GEMV_STAGE_MAX_BYTES);
        // Match the tensor-core kernels' shared-memory carveout: these kernels interleave with
        // them (hundreds of launches per decoded token), and a smaller carveout would make the GPU
        // drain and reconfigure the SMs on every transition - measured at ~4 us per launch in
        // graph replay
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        gemv_attr_set[device].insert(fn);
        cuda_check(cudaPeekAtLastError());
    }

    size_t smem_guess = smem_for_grid(6 * num_sms);
    int maxb;
    auto occ_key = std::make_pair(fn, smem_guess);
    auto occ_it = gemv_occ_cache[device].find(occ_key);
    if (occ_it != gemv_occ_cache[device].end()) maxb = occ_it->second;
    else
    {
        maxb = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, fn, NUM_THREADS, smem_guess);
        gemv_occ_cache[device][occ_key] = maxb;
    }
    int grid = MIN(MAX(maxb, 1) * num_sms, 1024);
    size_t smem = smem_for_grid(grid);

    // Coop region beyond the sq-reserved prefix: [2n accs][4m qsums][grid partial maxes]
    size_t ws_ints = SQ_WS_RESERVED + (size_t) 2 * size_n + 4 * size_m + 1024;
    int* ws_base = gemv_int8_get_ws(device, ws_ints);
    if (!ws_base) return false;
    int* ws_ptr = ws_base + SQ_WS_RESERVED;

    const half* A_ptr = (const half*) A.data_ptr();
    const uint16_t* B_ptr = (const uint16_t*) B.data_ptr();
    void* C_ptr = C.data_ptr();
    const half* suh_ptr = (const half*) suh->data_ptr();
    half* A_had_ptr = (half*) A_had->data_ptr();   // scratch; used through a raw half* like the regular kernel
    const half* svh_ptr = (const half*) svh->data_ptr();

    void* kernelArgs[] =
    {
        (void*) &A_ptr,
        (void*) &B_ptr,
        (void*) &C_ptr,
        (void*) &size_m,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &ws_ptr,
        (void*) &suh_ptr,
        (void*) &A_had_ptr,
        (void*) &svh_ptr
    };

    auto add_graph_args = [&](void* kernel_ptr)
    {
        if (graph)
        {
            graph->record_param(kernel_ptr, GP_gemm_A, 0);
            graph->record_param(kernel_ptr, GP_gemm_B_trellis, 1);
            graph->record_param(kernel_ptr, GP_gemm_C, 2);
            graph->record_param(kernel_ptr, GP_gemm_B_suh, 7);
            graph->record_param(kernel_ptr, GP_gemm_A_had, 8);
            graph->record_param(kernel_ptr, GP_gemm_B_svh, 9);
            graph->record_param(kernel_ptr, GP_end, 0);
        }
    };

    cudaError_t err = cudaLaunchCooperativeKernel(fn, grid, NUM_THREADS, kernelArgs, smem, stream);
    if (err != cudaSuccess)
    {
        // e.g. cooperative launch unsupported or co-residency violated: fall back to the regular kernel
        // (which records its own graph parameter sites)
        cudaGetLastError();
        return false;
    }
    add_graph_args((void*) fn);
    return true;
}
