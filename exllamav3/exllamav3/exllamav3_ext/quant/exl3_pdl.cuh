#pragma once

// Programmatic dependent launch (PDL) for the cooperative EXL3 GEMM/GEMV kernels on sm_120+.
//
// Host: exl3_coop_launch() launches a cooperative kernel, with programmatic stream serialization
// when requested (falls back to a plain cooperative launch if the driver rejects the combination).
// Device: exl3_pdl_prologue() prefetches this block's share of the read-only weights into L2,
// then waits on the previous grid (griddepcontrol.wait) and lets the next PDL launch start. A
// kernel must not touch anything the previous grid may write (activations, workspace, locks,
// index lists) before the prologue. Without a programmatic launch the wait returns immediately,
// so the prologue is harmless on regular launches.

#include <cuda_runtime.h>
#include <cstdlib>
#include "../util.h"
#include "exl3_devctx.cuh"   // MAX_DEVICES

#define EXL3_PDL_PREFETCH_BYTES (32 * 1024)   // weight bytes per block prefetched before the wait
#define EXL3_PDL_PREFETCH_CHUNK 2048

// Prefetch [base + share * block, + min(share, EXL3_PDL_PREFETCH_BYTES)) with share = total / blocks
// (16-byte multiple), then wait on the previous grid and trigger dependents
__device__ __forceinline__ void exl3_pdl_prologue_part(const void* base, size_t total_bytes, unsigned int block, unsigned int blocks)
{
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if (base && total_bytes)
    {
        size_t share = (total_bytes / blocks) & ~(size_t) 15;
        size_t bytes = share < EXL3_PDL_PREFETCH_BYTES ? share : EXL3_PDL_PREFETCH_BYTES;
        const char* p = ((const char*) base) + share * block;
        int threads = blockDim.x * blockDim.y * blockDim.z;
        int t = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
        for (size_t off = (size_t) t * EXL3_PDL_PREFETCH_CHUNK; off < bytes; off += (size_t) threads * EXL3_PDL_PREFETCH_CHUNK)
        {
            size_t n = bytes - off;
            if (n > EXL3_PDL_PREFETCH_CHUNK) n = EXL3_PDL_PREFETCH_CHUNK;
            asm volatile ("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p + off), "r"((unsigned int) n) : "memory");
        }
    }
    asm volatile ("griddepcontrol.wait;" ::: "memory");
    asm volatile ("griddepcontrol.launch_dependents;" ::: "memory");
    #endif
}

// Whole grid shares the tensor (linear block index)
__device__ __forceinline__ void exl3_pdl_prologue(const void* base, size_t total_bytes)
{
    exl3_pdl_prologue_part(base, total_bytes,
                           blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z),
                           gridDim.x * gridDim.y * gridDim.z);
}

// PDL for the cooperative GEMM/GEMV kernels (all carry exl3_pdl_prologue): compute capability
// 12.x. EXL3_GEMM_PDL=0 disables it
static inline bool exl3_gemm_pdl_enabled(int device)
{
    static const int env = [] { const char* e = getenv("EXL3_GEMM_PDL"); return e ? atoi(e) : -1; }();
    static int major[MAX_DEVICES] = {};
    if (env == 0) return false;
    if (!major[device]) cudaDeviceGetAttribute(&major[device], cudaDevAttrComputeCapabilityMajor, device);
    return major[device] == 12;
}

static inline cudaError_t exl3_coop_launch
(
    const void* kernel, dim3 grid, dim3 block, void** args, size_t smem, cudaStream_t stream, bool pdl
)
{
    if (pdl)
    {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[2];
        attr[0].id = cudaLaunchAttributeCooperative;
        attr[0].val.cooperative = 1;
        attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 2;
        cudaError_t err = cudaLaunchKernelExC(&cfg, kernel, args);
        if (err == cudaSuccess) return err;
        cudaGetLastError();
    }
    return cudaLaunchCooperativeKernel(kernel, grid, block, args, smem, stream);
}
