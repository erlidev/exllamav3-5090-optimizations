// MMA issue-rate microbenchmark (register-only, 8 independent accumulator chains per warp).
#include <cstdio>
#include <cstdint>
#define CH 8
#define ITERS 4096

template <int KIND>
__global__ void k(float* out, int seed) {
    unsigned a0 = seed * 0x01010101u, a1 = a0 ^ 0x55, a2 = a0 + 7, a3 = a0 * 3;
    unsigned b0 = a0 ^ 0x1234, b1 = a1 + 0x77;
    float acc[CH][4] = {};
    int iacc[CH][4] = {};
    unsigned hacc[CH][2] = {};
    for (int it = 0; it < ITERS; ++it) {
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
            }
        }
    }
    float s = 0;
    for (int c = 0; c < CH; ++c) for (int j = 0; j < 4; ++j) s += acc[c][j] + iacc[c][j] + (j < 2 ? (float) hacc[c][j] : 0);
    if (s == 1.2345f) out[0] = s;
}

int main() {
    float* d; cudaMalloc(&d, 4);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const char* names[] = {"s8 m16n8k32 s32", "e4m3 f8f6f4 f32 (plain)", "e4m3 mxf8f6f4 unit-scale f32", "f16 m16n8k16 f16acc", "f16 m16n8k16 f32acc"};
    double macs_per[] = {16 * 8 * 32, 16 * 8 * 32, 16 * 8 * 32, 16 * 8 * 16, 16 * 8 * 16};
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    for (int kind = 0; kind < 5; ++kind) {
        auto launch = [&] {
            dim3 g(sms * 8), b(256);
            switch (kind) { case 0: k<0><<<g, b>>>(d, 1); break; case 1: k<1><<<g, b>>>(d, 1); break; case 2: k<2><<<g, b>>>(d, 1); break;
                            case 3: k<3><<<g, b>>>(d, 1); break; case 4: k<4><<<g, b>>>(d, 1); break; }
        };
        launch(); cudaDeviceSynchronize();
        cudaEventRecord(e0); for (int r = 0; r < 5; ++r) launch(); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        double ops = 5.0 * sms * 8 * 8 * (double) ITERS * CH * macs_per[kind] * 2;
        printf("%-32s %7.1f T(FL)OPS   err=%s\n", names[kind], ops / ms / 1e9, cudaGetErrorString(cudaGetLastError()));
    }
}
