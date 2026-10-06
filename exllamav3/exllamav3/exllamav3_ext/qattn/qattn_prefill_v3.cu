// Causal prefill attention from the 8-bit paged KV cache, v3 (head_dim 256): 128 query rows per CTA.
//
// - 8 warps x 16 rows, every warp computes QK^T over the whole 32-key tile and PV over the whole head
//   dim for its rows (v1's per-warp arithmetic: fp32 accumulator 128 registers, no cross-warp softmax
//   exchange). Each K/V tile fill, V dequantization and K scale conversion now serves 128 rows
//   instead of 64.
// - V is dequantized once per tile into an fp16 tile in shared memory (v2's layout and arithmetic,
//   read with ldmatrix.trans); K group scales are converted to fp32 once per tile per warp.
// - QM 0 (default, exact): q as 16-bit fixed point split into hi/lo int8 (v1/v2 numerics). The hi
//   half is read from shared memory every tile, the lo half stays in registers (64 KB of q would not
//   fit next to the K/V ring). Bit-identical to the v1/v2 kernels at every split count: each 64-row
//   half of the CTA streams exactly the key tiles of v1's block for those rows (v1's split rule), so
//   every row sees the same tiles, the same online-softmax steps and the same accumulation order.
// - QM 1 (numerics option): q as one int8 per row (absmax / 127), one IMMA per 32 keys x 32 dims
//   instead of two, q fragments in registers. Same numerics as v1's mode 1.
// - QM 2 (numerics option): q as one int8 per (row, 32-group) with its own scale (folded into the
//   per-group promotion: one extra multiply per score and group).
// Same grid order (heavy blocks first), split heuristic, partial layout and merge kernel as v1/v2.

#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "qattn_common.cuh"
#include "qattn.cuh"

namespace qattn {

__device__ __forceinline__ int p3_swz(int key, int c) { return c ^ (key & 7); }

// IPV: V is dequantized in place into its own ring stage (the K + V byte region, 16 KB, after QK has
// consumed it) instead of a separate fp16 tile; the q staging then goes through the q-hi region in two
// phases. Frees 16 KB, i.e. one more ring stage for the exact mode, for one more barrier per tile.
template <int NST, int QM, bool IPV>
struct Pf3Geom
{
    static constexpr int HD = 256;
    static constexpr int BM = 128;
    static constexpr int BN = 32;
    static constexpr int G32 = HD / 32;
    static constexpr int CH = HD / 16;                             // 16-byte chunks per key row
    static constexpr int SB = HD / 16;                             // scale bytes per key
    static constexpr int QH_OFF = 0;                               // q hi (QM 0): [BM][HD], swizzled
    static constexpr int QC_OFF = QH_OFF + (QM == 0 ? BM * HD : 0);  // int corr[BM][G32]
    static constexpr int QS_OFF = QC_OFF + BM * G32 * 4;           // float rowscale[BM]
    static constexpr int QG_OFF = QS_OFF + BM * 4;                 // float group scale[BM][G32] (QM 2)
    static constexpr int KF_OFF = QG_OFF + (QM == 2 ? BM * G32 * 4 : 0);   // float kscale[8 warps][G32][BN]
    static constexpr int SMALL = KF_OFF + 8 * G32 * BN * 4;
    static constexpr int ST_OFF = (SMALL + 127) / 128 * 128;
    static constexpr int K_OFF = 0;
    static constexpr int V_OFF = BN * HD;
    static constexpr int KS_OFF = 2 * BN * HD;
    static constexpr int VS_OFF = KS_OFF + BN * SB;
    static constexpr int STAGE = VS_OFF + BN * SB;
    static constexpr int VF_OFF = ST_OFF + NST * STAGE;            // half Vf[2][BN][HD / 2] (!IPV)
    static constexpr int VF_BYTES = IPV ? 0 : BN * HD * 2;
    static_assert(!IPV || QM == 0, "in-place V needs the q-hi region for staging");
    static constexpr int QR_OFF = IPV ? QH_OFF : ST_OFF + (NST - 1) * STAGE;   // staging of the register-resident
    static constexpr int QR_BYTES = BM * HD;                       // q part (aliases the last stage + Vf, or q hi)
    static constexpr int END_A = VF_OFF + VF_BYTES;
    static constexpr int END_B = QR_OFF + QR_BYTES;
    static constexpr int SMEM = END_A > END_B ? END_A : END_B;
};

template <int NST, int QM, bool IPV>
__global__ void __launch_bounds__(256, 1)
qattn_prefill3_kernel
(
    const half* __restrict__ q,             // [bsz, q_len, n_q, HD]
    const uint8_t* __restrict__ kc,         // [pages, 256, n_kv * HD]
    const uint8_t* __restrict__ vc,
    const half* __restrict__ ksc,           // [pages, 256, n_kv * HD / 32]
    const half* __restrict__ vsc,
    const int* __restrict__ block_table,    // [bsz, pages_per_seq]
    const int* __restrict__ seqlens,        // [bsz] keys before the chunk
    half* __restrict__ out,                 // [bsz, q_len, n_q, HD]
    float* __restrict__ part_o,             // [splits, bsz, q_len, n_q, HD] (splits > 1)
    float* __restrict__ part_ml,            // [splits, bsz, q_len, n_q, 2]
    int pages_per_seq,
    int q_len,
    int n_q,
    int n_kv,
    int splits,
    float scale_log2
)
{
    using Gm = Pf3Geom<NST, QM, IPV>;
    constexpr int HD = Gm::HD;
    constexpr int BM = Gm::BM;
    constexpr int BN = Gm::BN;
    constexpr int NT = 256;
    constexpr int G32 = Gm::G32;
    constexpr int NOH = HD / 16;        // PV n-tiles per V half (16), 2 halves per warp
    constexpr int VFH = BN * HD / 2;    // halves per V tile half
    constexpr bool HILO = QM == 0;

    extern __shared__ __align__(128) uint8_t smem[];
    const uint8_t* sqh = smem + Gm::QH_OFF;
    int* s_corr = reinterpret_cast<int*>(smem + Gm::QC_OFF);
    float* s_rs = reinterpret_cast<float*>(smem + Gm::QS_OFF);
    float* s_qg = reinterpret_cast<float*>(smem + Gm::QG_OFF);
    uint8_t* sst = smem + Gm::ST_OFF;
    half* svf0 = reinterpret_cast<half*>(smem + Gm::VF_OFF);
    uint8_t* sqr = smem + Gm::QR_OFF;

    const int qb = gridDim.x - 1 - blockIdx.x;    // heavy (late) blocks first
    const int qh = blockIdx.y;
    const int b = blockIdx.z / splits;
    const int split = blockIdx.z - b * splits;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int rb = warp & 3;
    const int hh = warp >> 2;           // row half of this warp (rows 64 hh ..), V dequant half
    float* s_kf = reinterpret_cast<float*>(smem + Gm::KF_OFF) + warp * (G32 * BN);
    const int G = n_q / n_kv;
    const int kvh = qh / G;

    const int r0 = qb * BM;
    const int past = seqlens[b];
    const int total = past + q_len;
    const int kend = min(total, past + r0 + BM);

    // Key-tile range of each 64-row half: v1's rule for v1's block of those rows
    int t_lo_h[2], t_hi_h[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        const int rh = r0 + 64 * h;
        if (rh < q_len)
        {
            const int kend_h = min(total, past + rh + 64);
            const int nt = (kend_h + BN - 1) / BN;
            t_lo_h[h] = (int) (((long) nt * split) / splits);
            t_hi_h[h] = (int) (((long) nt * (split + 1)) / splits);
        }
        else
        {
            t_lo_h[h] = t_hi_h[h] = 0;
        }
    }
    int T0 = 0, T1 = 0;
    {
        bool any = false;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            if (t_hi_h[h] > t_lo_h[h])
            {
                T0 = any ? min(T0, t_lo_h[h]) : t_lo_h[h];
                T1 = any ? max(T1, t_hi_h[h]) : t_hi_h[h];
                any = true;
            }
        }
    }
    const int nst = T1 - T0;
    const int my_lo = t_lo_h[hh];
    const int my_hi = t_hi_h[hh];
    const int t_full = (past + r0 + 64 * hh + 1) / BN;

    const int* bt = block_table + (size_t) b * pages_per_seq;
    const size_t row_b = (size_t) n_kv * HD;
    const size_t srow = (size_t) n_kv * G32;

    auto issue = [&] (int ti)
    {
        uint8_t* sb = sst + (ti % NST) * Gm::STAGE;
        const int kbase = (T0 + ti) * BN;
        const int page = kbase / PAGE;
        const int phys = bt[min(page, pages_per_seq - 1)];
        const size_t tok0 = (size_t) phys * PAGE + (kbase % PAGE);
        #pragma unroll
        for (int i = tid; i < BN * Gm::CH; i += NT)
        {
            int key = i / Gm::CH;
            int c = i % Gm::CH;
            bool valid = kbase + key < kend;
            size_t go = (tok0 + key) * row_b + (size_t) kvh * HD + c * 16;
            cp_async16_zfill(sb + Gm::K_OFF + key * HD + p3_swz(key, c) * 16, kc + go, valid);
            cp_async16_zfill(sb + Gm::V_OFF + key * HD + p3_swz(key, c) * 16, vc + go, valid);
        }
        constexpr int SC = Gm::SB / 16;
        if (tid < BN * SC)
        {
            int key = tid / SC;
            int c = tid % SC;
            bool valid = kbase + key < kend;
            size_t go = (tok0 + key) * srow + (size_t) kvh * G32 + c * 8;
            cp_async16_zfill(sb + Gm::KS_OFF + key * Gm::SB + c * 16, ksc + go, valid);
            cp_async16_zfill(sb + Gm::VS_OFF + key * Gm::SB + c * 16, vsc + go, valid);
        }
    };

    #pragma unroll
    for (int s = 0; s < NST - 1; ++s)
    {
        if (s < nst) issue(s);
        cp_async_commit();
    }

    // Query prep (v1's arithmetic): warp w rotates/quantizes rows 16w..16w+15; lane owns dims 8*lane..8*lane+7
    uint2 hreg[IPV ? 16 : 1];    // IPV: q hi words held until the lo staging (same region) has been read
    {
        constexpr float r32 = 0.17677669529663688110f;
        constexpr int PREP_UNROLL = IPV ? 16 : 1;    // IPV indexes hreg[i]
        #pragma unroll PREP_UNROLL
        for (int i = 0; i < 16; ++i)
        {
            const int row = warp * 16 + i;
            const int qr_i = r0 + row;
            float v[8];
            float amax = 0.0f;
            const int d0 = lane * 8;
            if (qr_i < q_len)
            {
                uint4 u = *reinterpret_cast<const uint4*>(q + (((size_t) b * q_len + qr_i) * n_q + qh) * HD + d0);
                float2 f;
                f = __half22float2(u32_as_h2(u.x)); v[0] = f.x; v[1] = f.y;
                f = __half22float2(u32_as_h2(u.y)); v[2] = f.x; v[3] = f.y;
                f = __half22float2(u32_as_h2(u.z)); v[4] = f.x; v[5] = f.y;
                f = __half22float2(u32_as_h2(u.w)); v[6] = f.x; v[7] = f.y;
            }
            else
            {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            }
            bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
            bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
            bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                v[j] = bfly_x(v[j], 1, lane);
                v[j] = bfly_x(v[j], 2, lane);
                v[j] *= r32;
                amax = fmaxf(amax, fabsf(v[j]));
            }
            if constexpr (QM == 2)
            {
                // per 32-group absmax: the group's 4 lanes
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            }
            else
            {
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            }

            constexpr float QMAX = HILO ? 32639.0f : 127.0f;
            const float qinv = amax > 0.0f ? QMAX / amax : 0.0f;
            const int g = d0 / 32;
            int qsum = 0;
            uint32_t hw[2] = {0, 0}, lw[2] = {0, 0};
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int Q = __float2int_rn(v[j] * qinv);
                if constexpr (HILO)
                {
                    Q = max(-32639, min(32639, Q));
                    int h = (Q + 128) >> 8;
                    int l = Q - (h << 8);
                    hw[j >> 2] |= ((uint32_t) (h & 0xff)) << (8 * (j & 3));
                    lw[j >> 2] |= ((uint32_t) (l & 0xff)) << (8 * (j & 3));
                }
                else
                {
                    Q = max(-127, min(127, Q));
                    lw[j >> 2] |= ((uint32_t) (Q & 0xff)) << (8 * (j & 3));
                }
                qsum += Q;
            }
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            const int c16 = d0 / 16;
            const int off = row * HD + p3_swz(row, c16) * 16 + (d0 & 15);
            if constexpr (IPV)
                hreg[i] = make_uint2(hw[0], hw[1]);
            else if constexpr (HILO)
                *reinterpret_cast<uint2*>(smem + Gm::QH_OFF + off) = make_uint2(hw[0], hw[1]);
            *reinterpret_cast<uint2*>(sqr + off) = make_uint2(lw[0], lw[1]);
            if ((lane & 3) == 0)
            {
                s_corr[row * G32 + g] = -((255 * qsum) >> 1);
                if constexpr (QM == 2) s_qg[row * G32 + g] = amax / QMAX;
            }
            if (lane == 0)
                s_rs[row] = (QM == 2 ? 1.0f : amax / QMAX) * scale_log2 * (1.0f / 128.0f);
        }
    }
    __syncthreads();

    const int rw = warp * 16;
    const int rowA = rw + gid;
    const int rowB = rowA + 8;
    const float rsA = s_rs[rowA];
    const float rsB = s_rs[rowB];
    const int qpA = past + r0 + rowA;
    const int qpB = past + r0 + rowB;
    const bool rvA = r0 + rowA < q_len;
    const bool rvB = r0 + rowB < q_len;

    const int aq_row = rw + (lane & 7) + ((lane >> 3) & 1) * 8;    // Q A-frag rows
    const int aq_ch = lane >> 4;
    const int bk_key = (lane & 7) + ((lane >> 4) & 1) * 8;         // K B-frags: keys 0-7 / 8-15
    const int bk_ch = (lane >> 3) & 1;
    const int vt_key = (lane & 7) + ((lane >> 3) & 1) * 8;         // V^T frags (ldmatrix.trans)
    const int vt_no = lane >> 4;
    const int dq_key = rb * 8 + (lane & 7);                        // V dequant: key, half, dim quad
    const int dq_oq = lane >> 3;

    // register-resident q fragments (QM 0: lo halves; else the int8 q); the staging buffer is
    // overwritten after the first loop barrier
    uint32_t qfr[G32][4];
    #pragma unroll
    for (int g = 0; g < G32; ++g)
        ldsm_x4(qfr[g], sqr + aq_row * HD + p3_swz(aq_row, 2 * g + aq_ch) * 16);
    if constexpr (IPV)
    {
        __syncthreads();    // lo staging read by every warp
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            const int row = warp * 16 + i;
            const int d0 = lane * 8;
            *reinterpret_cast<uint2*>(smem + Gm::QH_OFF + row * HD + p3_swz(row, d0 / 16) * 16 + (d0 & 15)) = hreg[i];
        }
        // visible to the QK ldmatrix after the first loop barrier
    }

    float m[2] = {NEG_INF, NEG_INF};
    float l[2] = {0.0f, 0.0f};
    float acc[2 * NOH][4];
    #pragma unroll
    for (int i = 0; i < 2 * NOH; ++i)
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    for (int ti = 0; ti < nst; ++ti)
    {
        cp_async_wait<NST - 2>();
        __syncthreads();
        if (ti + NST - 1 < nst) issue(ti + NST - 1);
        cp_async_commit();

        const uint8_t* sb = sst + (ti % NST) * Gm::STAGE;
        const uint8_t* sk = sb + Gm::K_OFF;
        const uint8_t* sv = sb + Gm::V_OFF;
        const half* sks = reinterpret_cast<const half*>(sb + Gm::KS_OFF);
        const half* svs = reinterpret_cast<const half*>(sb + Gm::VS_OFF);
        const int t = T0 + ti;
        const int kt0 = t * BN;
        const bool act = t >= my_lo && t < my_hi;      // warp-uniform

        // ---- V tile -> fp16 Vf[hh][key][no ^ (key & 7)][n], n = 2j + (o >= 16), dim = (4hh + j) * 32 + o,
        //      o = no (+ 16). Thread: key dq_key, half hh, no = 4 dq_oq .. 4 dq_oq + 3 (as v2).
        //      IPV: raw words loaded here, converted and stored over the stage's K/V bytes after barrier B
        half* svf = IPV ? reinterpret_cast<half*>(const_cast<uint8_t*>(sb)) : svf0;
        uint32_t wa[4], wb[4];
        uint2 s4;
        {
            const uint8_t* vrow = sv + dq_key * HD;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int gg = 4 * hh + j;
                wa[j] = *reinterpret_cast<const uint32_t*>(vrow + p3_swz(dq_key, 2 * gg) * 16 + dq_oq * 4);
                wb[j] = *reinterpret_cast<const uint32_t*>(vrow + p3_swz(dq_key, 2 * gg + 1) * 16 + dq_oq * 4);
            }
            s4 = *reinterpret_cast<const uint2*>(svs + dq_key * G32 + 4 * hh);
        }
        auto v_dequant = [&] ()
        {
            half2 sc[4], hs[4];
            {
                const half2 s01 = u32_as_h2(s4.x);
                const half2 s23 = u32_as_h2(s4.y);
                sc[0] = __low2half2(s01); sc[1] = __high2half2(s01);
                sc[2] = __low2half2(s23); sc[3] = __high2half2(s23);
                #pragma unroll
                for (int j = 0; j < 4; ++j) hs[j] = __hmul2(sc[j], __float2half2_rn(0.5f));
            }
            uint32_t r[4][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const uint32_t x01 = prmt(wa[j], wb[j], 0x5140u);
                const uint32_t x23 = prmt(wa[j], wb[j], 0x7362u);
                r[0][j] = h2_as_u32(__hfma2(bytes_lo_to_c(x01), sc[j], hs[j]));
                r[1][j] = h2_as_u32(__hfma2(bytes_hi_to_c(x01), sc[j], hs[j]));
                r[2][j] = h2_as_u32(__hfma2(bytes_lo_to_c(x23), sc[j], hs[j]));
                r[3][j] = h2_as_u32(__hfma2(bytes_hi_to_c(x23), sc[j], hs[j]));
            }
            half* vdst = svf + hh * VFH + dq_key * (HD / 2);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                *reinterpret_cast<uint4*>(vdst + p3_swz(dq_key, 4 * dq_oq + i) * 8) = make_uint4(r[i][0], r[i][1], r[i][2], r[i][3]);
        };
        if constexpr (!IPV) v_dequant();

        float s[4][4];
        float alpha[2] = {1.0f, 1.0f};
        if (act)
        {
            // ---- K scales of the tile as fp32, [g][key] (warp-local copy): lane = key
            {
                const uint4 u = *reinterpret_cast<const uint4*>(sks + lane * G32);
                const float2 a0 = __half22float2(u32_as_h2(u.x));
                const float2 a1 = __half22float2(u32_as_h2(u.y));
                const float2 a2 = __half22float2(u32_as_h2(u.z));
                const float2 a3 = __half22float2(u32_as_h2(u.w));
                s_kf[0 * BN + lane] = a0.x; s_kf[1 * BN + lane] = a0.y;
                s_kf[2 * BN + lane] = a1.x; s_kf[3 * BN + lane] = a1.y;
                s_kf[4 * BN + lane] = a2.x; s_kf[5 * BN + lane] = a2.y;
                s_kf[6 * BN + lane] = a3.x; s_kf[7 * BN + lane] = a3.y;
                __syncwarp();
            }

            // ---- S = Q K^T over the 32 keys of the tile
            #pragma unroll
            for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;

            #pragma unroll
            for (int g = 0; g < G32; ++g)
            {
                uint32_t ah[4];
                if constexpr (HILO)
                    ldsm_x4(ah, sqh + aq_row * HD + p3_swz(aq_row, 2 * g + aq_ch) * 16);
                const int cA = s_corr[rowA * G32 + g];
                const int cB = s_corr[rowB * G32 + g];
                float qgA = 1.0f, qgB = 1.0f;
                if constexpr (QM == 2)
                {
                    qgA = s_qg[rowA * G32 + g];
                    qgB = s_qg[rowB * G32 + g];
                }
                #pragma unroll
                for (int n2 = 0; n2 < 2; ++n2)
                {
                    uint32_t kb[4];
                    const int key = n2 * 16 + bk_key;
                    ldsm_x4(kb, sk + key * HD + p3_swz(key, 2 * g + bk_ch) * 16);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        const int n = n2 * 2 + h;
                        int ci[4] = {cA, cA, cB, cB};
                        float tf[4];
                        if constexpr (HILO)
                        {
                            int dh[4], dl[4];
                            int z[4] = {0, 0, 0, 0};
                            mma_s8u8(dh, ah, kb[2 * h], kb[2 * h + 1], z);
                            mma_s8u8(dl, qfr[g], kb[2 * h], kb[2 * h + 1], ci);
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) tf[e] = (float) (dh[e] * 256 + dl[e]);
                        }
                        else
                        {
                            int dq[4];
                            mma_s8u8(dq, qfr[g], kb[2 * h], kb[2 * h + 1], ci);
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) tf[e] = (float) dq[e];
                        }
                        const float2 f = *reinterpret_cast<const float2*>(s_kf + g * BN + n * 8 + 2 * lid);
                        if constexpr (QM == 2)
                        {
                            s[n][0] = fmaf(tf[0], f.x * qgA, s[n][0]);
                            s[n][1] = fmaf(tf[1], f.y * qgA, s[n][1]);
                            s[n][2] = fmaf(tf[2], f.x * qgB, s[n][2]);
                            s[n][3] = fmaf(tf[3], f.y * qgB, s[n][3]);
                        }
                        else
                        {
                            s[n][0] = fmaf(tf[0], f.x, s[n][0]);
                            s[n][1] = fmaf(tf[1], f.y, s[n][1]);
                            s[n][2] = fmaf(tf[2], f.x, s[n][2]);
                            s[n][3] = fmaf(tf[3], f.y, s[n][3]);
                        }
                    }
                }
            }

            // ---- scale, mask, online softmax (v1's sequence)
            const bool masked = t >= t_full;
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                const int k0 = kt0 + n * 8 + 2 * lid;
                s[n][0] *= rsA; s[n][1] *= rsA; s[n][2] *= rsB; s[n][3] *= rsB;
                if (masked)
                {
                    if (!(rvA && k0 <= qpA)) s[n][0] = NEG_INF;
                    if (!(rvA && k0 + 1 <= qpA)) s[n][1] = NEG_INF;
                    if (!(rvB && k0 <= qpB)) s[n][2] = NEG_INF;
                    if (!(rvB && k0 + 1 <= qpB)) s[n][3] = NEG_INF;
                }
            }
            #pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                float mx = NEG_INF;
                #pragma unroll
                for (int n = 0; n < 4; ++n) mx = fmaxf(mx, fmaxf(s[n][2 * e], s[n][2 * e + 1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                float mn = fmaxf(m[e], mx);
                float mu = (mn == NEG_INF) ? 0.0f : mn;
                alpha[e] = exp2f(m[e] - mu);
                float ls = 0.0f;
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                {
                    s[n][2 * e] = exp2f(s[n][2 * e] - mu);
                    s[n][2 * e + 1] = exp2f(s[n][2 * e + 1] - mu);
                    ls += s[n][2 * e] + s[n][2 * e + 1];
                }
                l[e] = l[e] * alpha[e] + ls;
                m[e] = mn;
            }
            // x * 1.0f == x, so skipping the rescale when no row max moved in this warp is exact
            if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f))
            {
                #pragma unroll
                for (int i = 0; i < 2 * NOH; ++i)
                {
                    acc[i][0] *= alpha[0];
                    acc[i][1] *= alpha[0];
                    acc[i][2] *= alpha[1];
                    acc[i][3] *= alpha[1];
                }
            }
        }

        __syncthreads();    // !IPV: V tile complete; IPV: every read of this stage's K / V bytes done
        if constexpr (IPV)
        {
            v_dequant();
            __syncthreads();    // V tile complete
        }

        if (act)
        {
            // ---- O += P V, all output dims, 16 keys per step
            uint32_t pa[2][4];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                pa[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
                pa[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
                pa[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
                pa[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
            }
            #pragma unroll
            for (int hv = 0; hv < 2; ++hv)
            {
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    const half* vbase = svf + hv * VFH + (j * 16 + vt_key) * (HD / 2);
                    #pragma unroll
                    for (int np = 0; np < NOH / 2; ++np)
                    {
                        uint32_t vb[4];
                        ldsm_x4_trans(vb, vbase + p3_swz(j * 16 + vt_key, 2 * np + vt_no) * 8);
                        mma_f16_f32(acc[hv * NOH + 2 * np], pa[j][0], pa[j][1], pa[j][2], pa[j][3], vb[0], vb[1]);
                        mma_f16_f32(acc[hv * NOH + 2 * np + 1], pa[j][0], pa[j][1], pa[j][2], pa[j][3], vb[2], vb[3]);
                    }
                }
            }
        }
    }

    cp_async_wait<0>();

    #pragma unroll
    for (int e = 0; e < 2; ++e)
    {
        l[e] += __shfl_xor_sync(0xffffffffu, l[e], 1);
        l[e] += __shfl_xor_sync(0xffffffffu, l[e], 2);
    }

    // acc[hv * 16 + no][0]: row A, dim grp * 32 + no; [1]: row A, grp * 32 + 16 + no; [2], [3]: row B;
    // grp = 4 hv + lid
    #pragma unroll
    for (int e = 0; e < 2; ++e)
    {
        const int row = e ? rowB : rowA;
        const int qr_i = r0 + row;
        if (qr_i >= q_len) continue;
        const size_t orow = ((size_t) b * q_len + qr_i) * n_q + qh;
        if (splits > 1)
        {
            const size_t prow = (size_t) split * ((size_t) gridDim.z / splits) * q_len * n_q + orow;
            #pragma unroll
            for (int hv = 0; hv < 2; ++hv)
            {
                float* po = part_o + prow * HD + (4 * hv + lid) * 32;
                #pragma unroll
                for (int w = 0; w < 4; ++w)
                {
                    const int a = hv * NOH + 4 * w;
                    *reinterpret_cast<float4*>(po + 4 * w) =
                        make_float4(acc[a][2 * e], acc[a + 1][2 * e], acc[a + 2][2 * e], acc[a + 3][2 * e]);
                    *reinterpret_cast<float4*>(po + 16 + 4 * w) =
                        make_float4(acc[a][2 * e + 1], acc[a + 1][2 * e + 1], acc[a + 2][2 * e + 1], acc[a + 3][2 * e + 1]);
                }
            }
            if (lid == 0)
                *reinterpret_cast<float2*>(part_ml + prow * 2) = make_float2(m[e], l[e]);
        }
        else
        {
            const float inv = l[e] > 0.0f ? 1.0f / (l[e] * 128.0f) : 0.0f;
            constexpr float r32 = 0.17677669529663688110f;
            #pragma unroll
            for (int hv = 0; hv < 2; ++hv)
            {
                float v[32];
                #pragma unroll
                for (int i = 0; i < 16; ++i)
                {
                    v[i] = acc[hv * NOH + i][2 * e] * inv;
                    v[16 + i] = acc[hv * NOH + i][2 * e + 1] * inv;
                }
                #pragma unroll
                for (int st = 1; st < 32; st <<= 1)
                    #pragma unroll
                    for (int i = 0; i < 32; ++i)
                        if (!(i & st)) bfly(v[i], v[i + st]);
                uint32_t hv2[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) hv2[i] = pack_h2(v[2 * i] * r32, v[2 * i + 1] * r32);
                uint4* dst = reinterpret_cast<uint4*>(out + orow * HD + (4 * hv + lid) * 32);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = make_uint4(hv2[4 * i], hv2[4 * i + 1], hv2[4 * i + 2], hv2[4 * i + 3]);
            }
        }
    }
}

template <int NST, int QM, bool IPV = false>
static void pf3_inst(void** kp, int* smem)
{
    *kp = (void*) qattn_prefill3_kernel<NST, QM, IPV>;
    *smem = Pf3Geom<NST, QM, IPV>::SMEM;
}

// v3 instance for head_dim hd and q mode qm (0 = exact hi/lo, 1 = int8 per row, 2 = int8 per (row, group)),
// or false (caller falls back). Rows per CTA in *bm. Defaults: exact = 3 stages with V dequantized in place
// (a separate fp16 V tile only leaves room for 2), int8 q = 3 stages + separate V tile. cfg
// (EXL3_QATTN_PF3_CFG, experiments): 2 = two stages (exact: separate V tile). Four stages for the int8-q
// modes exceed the per-block shared memory limit.
bool qattn_prefill3_select(int hd, int qm, void** kp, int* smem, int* threads, int* bm)
{
    if (hd != 256) return false;
    static int cfg = -1;
    if (cfg < 0)
    {
        const char* s = getenv("EXL3_QATTN_PF3_CFG");
        cfg = s && *s ? atoi(s) : 0;
    }
    switch (qm)
    {
        case 0: if (cfg == 2) pf3_inst<2, 0>(kp, smem); else pf3_inst<3, 0, true>(kp, smem); break;
        case 1: if (cfg == 2) pf3_inst<2, 1>(kp, smem); else pf3_inst<3, 1>(kp, smem); break;
        case 2: if (cfg == 2) pf3_inst<2, 2>(kp, smem); else pf3_inst<3, 2>(kp, smem); break;
        default: return false;
    }
    *threads = 256;
    *bm = 128;
    return true;
}

}  // namespace qattn
