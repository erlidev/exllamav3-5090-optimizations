// Causal prefill attention from the 8-bit paged KV cache, v2 (head_dim 256). Same math, same
// results as qattn_prefill_kernel (bit-identical outputs), different work split:
//
// - 8 warps per 64-row block: warp (rb, h) owns rows 16 rb..16 rb + 15. For QK^T it computes keys
//   16 h..16 h + 15 of each 32-key tile; for PV it owns output groups 4 h..4 h + 3 (thread lid holds
//   the whole 32-dim group 4 h + lid, so the inverse H32 still runs in registers). The fp32
//   accumulator is 64 registers instead of 128, which leaves room for 2 warps per scheduler.
// - The two warps of a row block exchange their row maxima, the per-n-tile partial row sums and
//   the P fragments through shared memory. Every value is produced by the same instruction
//   sequence as in v1 (max is exact; the row sum is re-assembled in v1's order), so m, l, P and
//   alpha are bit-identical.
// - V is dequantized once per tile into an fp16 tile in shared memory (swizzled, permuted output
//   dim order) and read with ldmatrix.trans, instead of being converted from raw bytes by every
//   warp. Each value is the same __hfma2((raw - 128), s, s / 2) as before.
// - QREG (default): the q hi/lo fragments stay in registers instead of being re-read from shared
//   memory every tile; the q staging buffer then aliases the last cp.async stage + the V tile.
// - Each warp converts its 16 keys' K group scales to fp32 once per tile (one 8-byte load per
//   promotion instead of two fp16 loads + conversions), and the accumulator rescale is skipped when
//   every alpha in the warp is exactly 1 (x * 1.0f == x, so this is exact).
// Same grid, split heuristic and partial-buffer layout as v1; still 1 CTA per SM (82 KB smem).

#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "qattn_common.cuh"
#include "qattn.cuh"

namespace qattn {

__device__ __forceinline__ int p2_swz(int key, int c) { return c ^ (key & 7); }

__device__ __forceinline__ void p2_bar(int id, int n)
{
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
}

template <int HD, int NST, bool QREG>
struct Pf2Geom
{
    static constexpr int BM = 64;
    static constexpr int BN = 32;
    static constexpr int G32 = HD / 32;
    static constexpr int CH = HD / 16;                         // 16-byte chunks per key row
    static constexpr int SB = HD / 16;                         // scale bytes per key
    static constexpr int Q_BYTES = BM * HD * 2;                // hi + lo
    static constexpr int QC_OFF = 0;                           // int corr[BM][G32]
    static constexpr int QS_OFF = QC_OFF + BM * G32 * 4;       // float rowscale[BM]
    static constexpr int XM_OFF = QS_OFF + BM * 4;             // float rowmax[2][BM]
    static constexpr int XP_OFF = XM_OFF + 2 * BM * 4;         // uint4 P[4][2][32]
    static constexpr int XL_OFF = XP_OFF + 4 * 2 * 32 * 16;    // float2 pair sums[4][BN / 8][32]
    static constexpr int KF_OFF = XL_OFF + 4 * (BN / 8) * 32 * 8;     // float kscale[8 warps][G32][16 keys]
    static constexpr int SMALL = KF_OFF + 8 * G32 * 16 * 4;
    static constexpr int ST_OFF = (SMALL + 127) / 128 * 128;
    static constexpr int K_OFF = 0;
    static constexpr int V_OFF = BN * HD;
    static constexpr int KS_OFF = 2 * BN * HD;
    static constexpr int VS_OFF = KS_OFF + BN * SB;
    static constexpr int STAGE = VS_OFF + BN * SB;
    static constexpr int VF_OFF = ST_OFF + NST * STAGE;        // half Vf[2][BN][HD / 2]
    static constexpr int VF_BYTES = BN * HD * 2;
    static constexpr int Q_OFF = QREG ? ST_OFF + (NST - 1) * STAGE : VF_OFF + VF_BYTES;
    static constexpr int END_A = VF_OFF + VF_BYTES;
    static constexpr int END_B = Q_OFF + Q_BYTES;
    static constexpr int SMEM = END_A > END_B ? END_A : END_B;
};

template <int HD, int NST, bool QREG>
__global__ void __launch_bounds__(256, 1)
qattn_prefill2_kernel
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
    static_assert(HD == 256, "qattn_prefill2: head_dim 256 only");
    using Gm = Pf2Geom<HD, NST, QREG>;
    constexpr int BM = Gm::BM;
    constexpr int BN = Gm::BN;
    constexpr int NT = 256;
    constexpr int G32 = Gm::G32;
    constexpr int NOH = HD / 16;        // PV n-tiles per warp (half the output dims)
    constexpr int VFH = BN * HD / 2;    // halves per V tile half

    extern __shared__ __align__(128) uint8_t smem[];
    int* s_corr = reinterpret_cast<int*>(smem + Gm::QC_OFF);
    float* s_rs = reinterpret_cast<float*>(smem + Gm::QS_OFF);
    float* s_xm = reinterpret_cast<float*>(smem + Gm::XM_OFF);
    uint4* s_xp = reinterpret_cast<uint4*>(smem + Gm::XP_OFF);
    float2* s_xl = reinterpret_cast<float2*>(smem + Gm::XL_OFF);
    uint8_t* sst = smem + Gm::ST_OFF;
    half* svf = reinterpret_cast<half*>(smem + Gm::VF_OFF);
    uint8_t* sq = smem + Gm::Q_OFF;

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
    const int hh = warp >> 2;
    float* s_kf = reinterpret_cast<float*>(smem + Gm::KF_OFF) + warp * (G32 * 16);
    const int G = n_q / n_kv;
    const int kvh = qh / G;

    const int r0 = qb * BM;
    const int past = seqlens[b];
    const int total = past + q_len;
    const int kend = min(total, past + r0 + BM);
    const int ntiles_all = (kend + BN - 1) / BN;
    const int t_lo = (int) (((long) ntiles_all * split) / splits);
    const int t_hi = (int) (((long) ntiles_all * (split + 1)) / splits);
    const int nst = t_hi - t_lo;
    const int t_full = (past + r0 + 1) / BN;

    const int* bt = block_table + (size_t) b * pages_per_seq;
    const size_t row_b = (size_t) n_kv * HD;
    const size_t srow = (size_t) n_kv * G32;

    auto issue = [&] (int ti)
    {
        uint8_t* sb = sst + (ti % NST) * Gm::STAGE;
        const int kbase = (t_lo + ti) * BN;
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
            cp_async16_zfill(sb + Gm::K_OFF + key * HD + p2_swz(key, c) * 16, kc + go, valid);
            cp_async16_zfill(sb + Gm::V_OFF + key * HD + p2_swz(key, c) * 16, vc + go, valid);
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

    // Query prep (as v1): warp w rotates/quantizes rows 8w..8w+7; lane owns dims 8*lane..8*lane+7
    {
        constexpr float r32 = 0.17677669529663688110f;
        for (int i = 0; i < BM / 8; ++i)
        {
            const int row = warp * (BM / 8) + i;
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
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

            constexpr float QMAX = 32639.0f;
            const float qinv = amax > 0.0f ? QMAX / amax : 0.0f;
            const int g = d0 / 32;
            int qsum = 0;
            uint32_t hw[2] = {0, 0}, lw[2] = {0, 0};
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int Q = __float2int_rn(v[j] * qinv);
                Q = max(-32639, min(32639, Q));
                int h = (Q + 128) >> 8;
                int l = Q - (h << 8);
                hw[j >> 2] |= ((uint32_t) (h & 0xff)) << (8 * (j & 3));
                lw[j >> 2] |= ((uint32_t) (l & 0xff)) << (8 * (j & 3));
                qsum += Q;
            }
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            const int c16 = d0 / 16;
            uint8_t* dst = sq + row * HD + p2_swz(row, c16) * 16 + (d0 & 15);
            *reinterpret_cast<uint2*>(dst) = make_uint2(hw[0], hw[1]);
            *reinterpret_cast<uint2*>(dst + BM * HD) = make_uint2(lw[0], lw[1]);
            if ((lane & 3) == 0)
                s_corr[row * G32 + g] = -((255 * qsum) >> 1);
            if (lane == 0)
                s_rs[row] = (amax / QMAX) * scale_log2 * (1.0f / 128.0f);
        }
    }
    __syncthreads();

    const int rw = rb * 16;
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

    // QREG: q fragments stay in registers (the staging buffer is overwritten after the first loop barrier)
    uint32_t qfh[G32][4], qfl[G32][4];
    if constexpr (QREG)
    {
        #pragma unroll
        for (int g = 0; g < G32; ++g)
        {
            const uint8_t* qa = sq + aq_row * HD + p2_swz(aq_row, 2 * g + aq_ch) * 16;
            ldsm_x4(qfh[g], qa);
            ldsm_x4(qfl[g], qa + BM * HD);
        }
    }

    float m[2] = {NEG_INF, NEG_INF};
    float l[2] = {0.0f, 0.0f};
    float acc[NOH][4];
    #pragma unroll
    for (int i = 0; i < NOH; ++i)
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
        const int kt0 = (t_lo + ti) * BN;

        // ---- V tile -> fp16 Vf[hh][key][no ^ (key & 7)][n], n = 2j + (o >= 16), dim = (4hh + j) * 32 + o,
        //      o = no (+ 16). Thread: key dq_key, half hh, no = 4 dq_oq .. 4 dq_oq + 3
        {
            const uint8_t* vrow = sv + dq_key * HD;
            uint32_t wa[4], wb[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int gg = 4 * hh + j;
                wa[j] = *reinterpret_cast<const uint32_t*>(vrow + p2_swz(dq_key, 2 * gg) * 16 + dq_oq * 4);
                wb[j] = *reinterpret_cast<const uint32_t*>(vrow + p2_swz(dq_key, 2 * gg + 1) * 16 + dq_oq * 4);
            }
            const uint2 s4 = *reinterpret_cast<const uint2*>(svs + dq_key * G32 + 4 * hh);
            half2 sc[4], hs[4];
            {
                const half2 s01 = u32_as_h2(s4.x);
                const half2 s23 = u32_as_h2(s4.y);
                sc[0] = __low2half2(s01); sc[1] = __high2half2(s01);
                sc[2] = __low2half2(s23); sc[3] = __high2half2(s23);
                #pragma unroll
                for (int j = 0; j < 4; ++j) hs[j] = __hmul2(sc[j], __float2half2_rn(0.5f));
            }
            uint32_t r[4][4];   // [i = no - 4 dq_oq][j]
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
                *reinterpret_cast<uint4*>(vdst + p2_swz(dq_key, 4 * dq_oq + i) * 8) = make_uint4(r[i][0], r[i][1], r[i][2], r[i][3]);
        }

        // ---- this warp's 16 keys' K scales as fp32, [g][key] (warp-local copy)
        {
            const int kl = lane & 15;
            const int g0 = (lane >> 4) * (G32 / 2);
            const uint2 u = *reinterpret_cast<const uint2*>(sks + (hh * 16 + kl) * G32 + g0);
            const float2 a = __half22float2(u32_as_h2(u.x));
            const float2 c = __half22float2(u32_as_h2(u.y));
            s_kf[(g0 + 0) * 16 + kl] = a.x;
            s_kf[(g0 + 1) * 16 + kl] = a.y;
            s_kf[(g0 + 2) * 16 + kl] = c.x;
            s_kf[(g0 + 3) * 16 + kl] = c.y;
            __syncwarp();
        }

        // ---- S = Q K^T for keys 16 hh .. 16 hh + 15 (n-tiles 2 hh, 2 hh + 1)
        float s[2][4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;

        #pragma unroll
        for (int g = 0; g < G32; ++g)
        {
            uint32_t ahr[4], alr[4];
            if constexpr (QREG)
            {
                #pragma unroll
                for (int k = 0; k < 4; ++k) { ahr[k] = qfh[g][k]; alr[k] = qfl[g][k]; }
            }
            else
            {
                const uint8_t* qa = sq + aq_row * HD + p2_swz(aq_row, 2 * g + aq_ch) * 16;
                ldsm_x4(ahr, qa);
                ldsm_x4(alr, qa + BM * HD);
            }
            const int cA = s_corr[rowA * G32 + g];
            const int cB = s_corr[rowB * G32 + g];
            uint32_t kb[4];
            const int key = hh * 16 + bk_key;
            ldsm_x4(kb, sk + key * HD + p2_swz(key, 2 * g + bk_ch) * 16);
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                int dh[4], dl[4];
                int ci[4] = {cA, cA, cB, cB};
                int z[4] = {0, 0, 0, 0};
                mma_s8u8(dh, ahr, kb[2 * h], kb[2 * h + 1], z);
                mma_s8u8(dl, alr, kb[2 * h], kb[2 * h + 1], ci);
                float tf[4];
                #pragma unroll
                for (int e = 0; e < 4; ++e) tf[e] = (float) (dh[e] * 256 + dl[e]);
                const float2 f = *reinterpret_cast<const float2*>(s_kf + g * 16 + h * 8 + 2 * lid);
                s[h][0] = fmaf(tf[0], f.x, s[h][0]);
                s[h][1] = fmaf(tf[1], f.y, s[h][1]);
                s[h][2] = fmaf(tf[2], f.x, s[h][2]);
                s[h][3] = fmaf(tf[3], f.y, s[h][3]);
            }
        }

        // ---- scale, mask, row max over this warp's 16 keys
        const bool masked = (t_lo + ti) >= t_full;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            const int k0 = kt0 + (hh * 2 + h) * 8 + 2 * lid;
            s[h][0] *= rsA; s[h][1] *= rsA; s[h][2] *= rsB; s[h][3] *= rsB;
            if (masked)
            {
                if (!(rvA && k0 <= qpA)) s[h][0] = NEG_INF;
                if (!(rvA && k0 + 1 <= qpA)) s[h][1] = NEG_INF;
                if (!(rvB && k0 <= qpB)) s[h][2] = NEG_INF;
                if (!(rvB && k0 + 1 <= qpB)) s[h][3] = NEG_INF;
            }
        }
        float mx[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            float x = NEG_INF;
            #pragma unroll
            for (int h = 0; h < 2; ++h) x = fmaxf(x, fmaxf(s[h][2 * e], s[h][2 * e + 1]));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
            mx[e] = x;
            if (lid == 0) s_xm[hh * BM + rw + gid + 8 * e] = x;
        }

        __syncthreads();    // V tile written, row maxima of both halves visible

        float alpha[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            const float x = fmaxf(mx[e], s_xm[(hh ^ 1) * BM + rw + gid + 8 * e]);
            float mn = fmaxf(m[e], x);
            float mu = (mn == NEG_INF) ? 0.0f : mn;
            alpha[e] = exp2f(m[e] - mu);
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                s[h][2 * e] = exp2f(s[h][2 * e] - mu);
                s[h][2 * e + 1] = exp2f(s[h][2 * e + 1] - mu);
            }
            m[e] = mn;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            s_xl[(rb * 4 + hh * 2 + h) * 32 + lane] = make_float2(s[h][0] + s[h][1], s[h][2] + s[h][3]);
        const uint4 pown = make_uint4(pack_h2(s[0][0], s[0][1]), pack_h2(s[0][2], s[0][3]),
                                      pack_h2(s[1][0], s[1][1]), pack_h2(s[1][2], s[1][3]));
        s_xp[(rb * 2 + hh) * 32 + lane] = pown;

        p2_bar(1 + rb, 64);    // the two warps of this row block

        // row sums in v1's order: ls = (((0 + p0) + p1) + p2) + p3
        {
            float2 p[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) p[n] = s_xl[(rb * 4 + n) * 32 + lane];
            float ls0 = 0.0f, ls1 = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n) { ls0 += p[n].x; ls1 += p[n].y; }
            l[0] = l[0] * alpha[0] + ls0;
            l[1] = l[1] * alpha[1] + ls1;
        }
        const uint4 poth = s_xp[(rb * 2 + (hh ^ 1)) * 32 + lane];
        // x * 1.0f == x, so skipping the rescale when no row max moved in this warp is exact
        if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f))
        {
            #pragma unroll
            for (int i = 0; i < NOH; ++i)
            {
                acc[i][0] *= alpha[0];
                acc[i][1] *= alpha[0];
                acc[i][2] *= alpha[1];
                acc[i][3] *= alpha[1];
            }
        }

        // ---- O += P V over this warp's output groups, 16 keys per step
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const uint4 pa = (j == hh) ? pown : poth;
            const half* vbase = svf + hh * VFH + (j * 16 + vt_key) * (HD / 2);
            #pragma unroll
            for (int np = 0; np < NOH / 2; ++np)
            {
                uint32_t vb[4];
                ldsm_x4_trans(vb, vbase + p2_swz(j * 16 + vt_key, 2 * np + vt_no) * 8);
                mma_f16_f32(acc[2 * np], pa.x, pa.y, pa.z, pa.w, vb[0], vb[1]);
                mma_f16_f32(acc[2 * np + 1], pa.x, pa.y, pa.z, pa.w, vb[2], vb[3]);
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

    // acc[no][0]: row A, dim grp * 32 + no; [1]: row A, grp * 32 + 16 + no; [2], [3]: row B
    const int grp = 4 * hh + lid;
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
            float* po = part_o + prow * HD + grp * 32;
            #pragma unroll
            for (int w = 0; w < 4; ++w)
            {
                *reinterpret_cast<float4*>(po + 4 * w) =
                    make_float4(acc[4 * w][2 * e], acc[4 * w + 1][2 * e], acc[4 * w + 2][2 * e], acc[4 * w + 3][2 * e]);
                *reinterpret_cast<float4*>(po + 16 + 4 * w) =
                    make_float4(acc[4 * w][2 * e + 1], acc[4 * w + 1][2 * e + 1], acc[4 * w + 2][2 * e + 1], acc[4 * w + 3][2 * e + 1]);
            }
            if (lid == 0 && hh == 0)
                *reinterpret_cast<float2*>(part_ml + prow * 2) = make_float2(m[e], l[e]);
        }
        else
        {
            const float inv = l[e] > 0.0f ? 1.0f / (l[e] * 128.0f) : 0.0f;
            constexpr float r32 = 0.17677669529663688110f;
            float v[32];
            #pragma unroll
            for (int i = 0; i < 16; ++i)
            {
                v[i] = acc[i][2 * e] * inv;
                v[16 + i] = acc[i][2 * e + 1] * inv;
            }
            #pragma unroll
            for (int st = 1; st < 32; st <<= 1)
                #pragma unroll
                for (int i = 0; i < 32; ++i)
                    if (!(i & st)) bfly(v[i], v[i + st]);
            uint32_t hv[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) hv[i] = pack_h2(v[2 * i] * r32, v[2 * i + 1] * r32);
            uint4* dst = reinterpret_cast<uint4*>(out + orow * HD + grp * 32);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = make_uint4(hv[4 * i], hv[4 * i + 1], hv[4 * i + 2], hv[4 * i + 3]);
        }
    }
}

template <int HD, int NST, bool QREG>
static void pf2_inst(void** kp, int* smem)
{
    *kp = (void*) qattn_prefill2_kernel<HD, NST, QREG>;
    *smem = Pf2Geom<HD, NST, QREG>::SMEM;
}

// v2 instance for head_dim hd, or false (caller falls back to v1). cfg (EXL3_QATTN_PF2_CFG, experiments):
// 0 = default, 1 = 2 stages + q in smem, 2 = 3 stages + q in registers, 3 = 4 stages + q in registers
bool qattn_prefill2_select(int hd, void** kp, int* smem, int* threads)
{
    if (hd != 256) return false;
    static int cfg = -1;
    if (cfg < 0)
    {
        const char* s = getenv("EXL3_QATTN_PF2_CFG");
        cfg = s && *s ? atoi(s) : 0;
    }
    switch (cfg)
    {
        case 1: pf2_inst<256, 2, false>(kp, smem); break;
        case 3: pf2_inst<256, 4, true>(kp, smem); break;
        default: pf2_inst<256, 3, true>(kp, smem); break;
    }
    *threads = 256;
    return true;
}

}  // namespace qattn
