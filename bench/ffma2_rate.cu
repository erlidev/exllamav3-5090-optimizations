// f32x2 packed FMA (fma.rn.f32x2) vs scalar FFMA issue rate on sm_120 (07 §2): nvcc -O3 -arch=sm_120 bench/ffma2_rate.cu
#include <cstdio>
#include <cuda_runtime.h>
__device__ __forceinline__ float2 ffma2(float2 a, float2 b, float2 c) {
  unsigned long long ra = *reinterpret_cast<unsigned long long*>(&a), rb = *reinterpret_cast<unsigned long long*>(&b), rc = *reinterpret_cast<unsigned long long*>(&c), rd;
  asm volatile("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(rd) : "l"(ra), "l"(rb), "l"(rc));
  return *reinterpret_cast<float2*>(&rd);
}
template<bool PACKED>
__global__ void k(float* out, int iters) {
  float2 a[8]; float2 b = make_float2(1.0001f, 0.9999f), c = make_float2(1e-7f, 2e-7f);
  for (int i = 0; i < 8; ++i) a[i] = make_float2(threadIdx.x + i, i);
  for (int it = 0; it < iters; ++it)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (PACKED) a[i] = ffma2(a[i], b, c);
      else { a[i].x = fmaf(a[i].x, b.x, c.x); a[i].y = fmaf(a[i].y, b.y, c.y); }
    }
  float s = 0; for (int i = 0; i < 8; ++i) s += a[i].x + a[i].y;
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
int main() {
  float* o; cudaMalloc(&o, 170*8*256*4);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  for (int p = 0; p < 2; ++p) for (int rep = 0; rep < 3; ++rep) {
    cudaEventRecord(e0);
    if (p) k<true><<<170*8, 256>>>(o, 20000); else k<false><<<170*8, 256>>>(o, 20000);
    cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1);
    double flops = 170.0*8*256*20000*8*2*2;
    printf("%s %.3f ms  %.1f TFLOPS (elementwise fma*2)\n", p ? "f32x2" : "scalar", ms, flops/ms/1e9);
  }
  float h[4]; cudaMemcpy(h, o, 16, cudaMemcpyDeviceToHost); printf("%f %s\n", h[0], cudaGetErrorString(cudaGetLastError()));
}
