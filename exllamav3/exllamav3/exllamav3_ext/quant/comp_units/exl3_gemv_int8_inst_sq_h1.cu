#include "exl3_gemv_int8_instances.cuh"
#include "../exl3_gemv_int8_kernel.cuh"

// 1.5 bpw
void* exl3_gemv_int8_sq_sel_h1(int M, bool c_fp32, bool residual)
{
    #define SELM_(M_) \
        if (c_fp32)  return residual ? (void*) exl3_gemv_int8_sq_kernel<1, M_, true, true, true> \
                                     : (void*) exl3_gemv_int8_sq_kernel<1, M_, true, false, true>; \
        else         return residual ? (void*) exl3_gemv_int8_sq_kernel<1, M_, false, true, true> \
                                     : (void*) exl3_gemv_int8_sq_kernel<1, M_, false, false, true>;
    // Small-M path (m = 3..8, plain int8 mode only)
    #define SELMS_(M_) \
        if (residual) return nullptr; \
        return c_fp32 ? (void*) exl3_gemv_int8_sq_kernel<1, M_, true, false, true> \
                      : (void*) exl3_gemv_int8_sq_kernel<1, M_, false, false, true>;
    switch (M)
    {
        case 1: { SELM_(1) }
        case 2: { SELM_(2) }
        case 3: { SELMS_(3) }
        case 4: { SELMS_(4) }
        case 5: { SELMS_(5) }
        case 6: { SELMS_(6) }
        case 7: { SELMS_(7) }
        case 8: { SELMS_(8) }
    }
    #undef SELMS_
    #undef SELM_
    return nullptr;
}
