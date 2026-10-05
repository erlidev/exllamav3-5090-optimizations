// MMA issue-rate microbenchmark (register-only, 8 independent accumulator chains per warp).
// `mma_rate [seconds]`: with a duration, each kind also runs sustained for that long and NVML (dlopen'd) reports the
// average board power, SM clock and energy per op (19-prefill-gap-ninfer). Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 mma_rate.cu -ldl
// (-DRANDOM=1: new pseudo-random operand bits every iteration, so the datapath toggles as with real data)
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <chrono>
#define CH 8
#define ITERS 4096

#ifndef RANDOM
#define RANDOM 0
#endif
template <int KIND>
__global__ void k(float* out, int seed) {
    unsigned a0 = seed * 0x01010101u, a1 = a0 ^ 0x55, a2 = a0 + 7, a3 = a0 * 3;
    unsigned b0 = a0 ^ 0x1234, b1 = a1 + 0x77;
    float acc[CH][4] = {};
    int iacc[CH][4] = {};
    unsigned hacc[CH][2] = {};
    for (int it = 0; it < ITERS; ++it) {
        if (RANDOM) {   // fresh operand bits every iteration (data toggling, as in a real GEMM): 6 IMADs per CH MMAs
            a0 = a0 * 1664525u + 1013904223u; a1 = a1 * 22695477u + 1u; a2 = a2 * 1103515245u + 12345u;
            a3 = a3 * 134775813u + 1u; b0 = b0 * 214013u + 2531011u; b1 = b1 * 69069u + 1u;
        }
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            if constexpr (KIND == 0) {  // s8 m16n8k32 s32
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(iacc[c][0]), "+r"(iacc[c][1]), "+r"(iacc[c][2]), "+r"(iacc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if constexpr (KIND == 1) {  // e4m3 plain f32 acc (kind::f8f6f4)
                asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if constexpr (KIND == 2) {  // e4m3 block-scaled unit scale
                unsigned s = 0x7F; unsigned short z = 0;
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                    : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(s), "h"(z), "h"(z), "r"(s), "h"(z), "h"(z));
            } else if constexpr (KIND == 3) {  // f16 m16n8k16 f16 acc
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                    : "+r"(hacc[c][0]), "+r"(hacc[c][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if constexpr (KIND == 4) {  // f16 m16n8k16 f32 acc
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if constexpr (KIND == 5) {  // NVFP4: e2m1 x e2m1, ue4m3 scale per 16 (scale_vec::4X), f32 acc
                unsigned s = 0x38383838u; unsigned short z = 0;   // ue4m3 1.0 in every byte
                asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                    : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(s), "h"(z), "h"(z), "r"(s), "h"(z), "h"(z));
            } else if constexpr (KIND == 6) {  // e2m1 x e2m1 via kind::f8f6f4 (no block scale), f32 acc
                asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e2m1.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
    float s = 0;
    for (int c = 0; c < CH; ++c) for (int j = 0; j < 4; ++j) s += acc[c][j] + iacc[c][j] + (j < 2 ? (float) hacc[c][j] : 0);
    if (s == 1.2345f) out[0] = s;
}

typedef int (*nvml_fn0)();
typedef int (*nvml_h)(unsigned, void**);
typedef int (*nvml_e)(void*, unsigned long long*);
typedef int (*nvml_c)(void*, int, unsigned*);

int main(int argc, char** argv) {
    double secs = argc > 1 ? atof(argv[1]) : 0.0;
    void* nv = secs > 0 ? dlopen("libnvidia-ml.so.1", RTLD_NOW) : nullptr;
    void* dev = nullptr; nvml_e energy = nullptr; nvml_c clock = nullptr;
    if (nv) {
        ((nvml_fn0) dlsym(nv, "nvmlInit_v2"))();
        ((nvml_h) dlsym(nv, "nvmlDeviceGetHandleByIndex_v2"))(0, &dev);
        energy = (nvml_e) dlsym(nv, "nvmlDeviceGetTotalEnergyConsumption");
        clock = (nvml_c) dlsym(nv, "nvmlDeviceGetClockInfo");
    }
    float* d; cudaMalloc(&d, 4);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const char* names[] = {"s8 m16n8k32 s32", "e4m3 f8f6f4 f32 (plain)", "e4m3 mxf8f6f4 unit-scale f32", "f16 m16n8k16 f16acc",
                           "f16 m16n8k16 f32acc", "e2m1 mxf4nvf4 4X ue4m3 f32", "e2m1 f8f6f4 (plain) f32"};
    double macs_per[] = {16 * 8 * 32, 16 * 8 * 32, 16 * 8 * 32, 16 * 8 * 16, 16 * 8 * 16, 16 * 8 * 64, 16 * 8 * 32};
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    for (int kind = 0; kind < 7; ++kind) {
        auto launch = [&] {
            dim3 g(sms * 8), b(256);
            switch (kind) { case 0: k<0><<<g, b>>>(d, 1); break; case 1: k<1><<<g, b>>>(d, 1); break; case 2: k<2><<<g, b>>>(d, 1); break;
                            case 3: k<3><<<g, b>>>(d, 1); break; case 4: k<4><<<g, b>>>(d, 1); break; case 5: k<5><<<g, b>>>(d, 1); break;
                            case 6: k<6><<<g, b>>>(d, 1); break; }
        };
        launch(); cudaDeviceSynchronize();
        cudaEventRecord(e0); for (int r = 0; r < 5; ++r) launch(); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        double ops_per_launch = (double) sms * 8 * 8 * (double) ITERS * CH * macs_per[kind] * 2;
        printf("%-32s %7.1f T(FL)OPS burst   err=%s\n", names[kind], 5.0 * ops_per_launch / ms / 1e9, cudaGetErrorString(cudaGetLastError()));
        if (nv && energy) {
            // sustained: 1 s warm-in (power controller settles), then `secs` measured
            auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.0) { launch(); cudaDeviceSynchronize(); }
            unsigned long long j0, j1; unsigned mhz_sum = 0, mhz_n = 0;
            energy(dev, &j0);
            long n = 0; t0 = std::chrono::steady_clock::now();
            double el = 0;
            while ((el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) < secs) {
                for (int r = 0; r < 4; ++r) launch();
                cudaDeviceSynchronize(); n += 4;
                unsigned c; if (clock && clock(dev, 1, &c) == 0) { mhz_sum += c; ++mhz_n; }
            }
            energy(dev, &j1);
            double J = (j1 - j0) / 1000.0, ops = n * ops_per_launch;
            printf("    sustained %.2f s: %7.1f T(FL)OPS  %6.1f W  %5.0f MHz  %.3f pJ/op\n", el, ops / el / 1e12, J / el,
                   mhz_n ? (double) mhz_sum / mhz_n : 0.0, J / ops * 1e12);
            cudaDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();   // cool-down between kinds
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() < 3.0) {}
        }
    }
}
