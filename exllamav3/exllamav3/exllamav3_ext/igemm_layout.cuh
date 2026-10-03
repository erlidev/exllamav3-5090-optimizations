#pragma once

// Block-scale layout of the sm_120 INT8 prefill GEMM operands (igemm_tma.cu), shared by the producers
// (int8_quant_act, reconstruct_int8h) and the GEMM.
//
//   sa [K / 128, ld_sa] fp32: activation scale of (128-K block, row m); ld_sa >= M (the caller pads to 128 rows)
//   sw [K / 128, N]     fp32: weight scale of (128-K block, column n); N % 128 == 0
//
// Fragment order ("FO", default): within every 128-row tile of sa and 128-column tile of sw the entries are
// permuted so that the 8 scales one GEMM thread needs per block are contiguous (two 16-byte loads instead of 8
// scattered 4-byte ones), for the default CTA tiling of igemm_tma.cu: 2 x 4 warps with 64 x 32 warp tiles, thread
// (g = lane / 4, t = lane % 4) owning rows wm * 64 + i * 16 + h * 8 + g (i < 4, h < 2) and columns
// wn * 32 + j * 8 + t * 2 + e (j < 4, e < 2):
//   row r of a tile    -> (wm * 8 + g) * 8 + i * 2 + h
//   column c of a tile -> (wn * 4 + t) * 8 + j * 2 + e
// Other tilings read FO scales through the same index functions. EXL3_IGEMM_FO=0 selects the plain layout
// (entry m / n at its natural position), read per call by every producer and the GEMM.

#include <cstdlib>

__host__ __device__ __forceinline__ int igemm_fo_row(int m)
{
    const int r = m & 127;
    return (m & ~127) + ((r >> 6) * 8 + (r & 7)) * 8 + ((r >> 4) & 3) * 2 + ((r >> 3) & 1);
}

__host__ __device__ __forceinline__ int igemm_fo_col(int n)
{
    const int c = n & 127;
    return (n & ~127) + ((c >> 5) * 4 + ((c >> 1) & 3)) * 8 + ((c >> 3) & 3) * 2 + (c & 1);
}

inline bool igemm_scales_fo()
{
    const char* e = std::getenv("EXL3_IGEMM_FO");
    return !(e && e[0] == '0');
}
