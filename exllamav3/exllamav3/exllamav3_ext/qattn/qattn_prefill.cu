// Causal prefill attention straight from the 8-bit quantized paged KV cache (chunked prefill: the
// chunk's own K/V are already in the cache). Written for sm_120 (RTX 5090), runs on sm_80+.
//
// One CTA = BM = 64 query rows of one head (4 warps x 16 rows), streaming BN-key tiles of K, V
// and their group scales through a cp.async ring. FA2-style online softmax with P kept in
// registers.
// - QK^T: S = Q K^T with mma m16n8k32 s8 x u8 -> s32. A = q rotated by H32 (fp32) and held as
//   16-bit fixed point per row, split into hi/lo int8 halves in smem (QHILO; two exact IMMAs, q
//   keeps ~15 bits, more than its fp16 source) or a single int8 (per-row absmax / 127; numerics
//   experiments only). B = raw K bytes via ldmatrix, no conversion. Per 32-value group the exact
//   int32 sums are promoted with the key's group scale; the midpoint offset (raw - 127.5) folds
//   into the accumulator init as -127.5 * sum(q).
// - PV: O = P V with mma m16n8k16 f16 x f16 -> f32 (PV16: f16 accumulate per 16 keys, flushed to
//   fp32; numerics experiments). V^T fragments are built in registers from 16-byte smem loads
//   with a permuted output-dim order: thread (g, l) of a warp reads 32 consecutive bytes (one
//   group at hd 256) of 4 keys, and its accumulators cover whole 32-dim groups of its rows, so
//   the inverse H32 rotation of the output runs in-register. V dequantizes exactly like the
//   Triton path: fp16((raw - 127.5) * s), with the 1/128 folded into the normalization.
// Long contexts split the key range over grid.z (partials + a merge kernel) to even out waves.

#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "qattn_common.cuh"
#include "qattn.cuh"

namespace qattn {

__device__ __forceinline__ int pf_kswz(int key, int c) { return c ^ (key & 7); }

template <int HD>
__device__ __forceinline__ int pf_vswz(int key, int c)
{
    if constexpr (HD == 128) return c ^ (((key >> 1) & 3) << 1);
    else return c ^ (((key >> 1) & 1) | (((key >> 2) & 1) << 2));
}

template <int HD, int BM, int BN, int NST, bool QHILO>
struct PfGeom
{
    static constexpr int G32 = HD / 32;
    static constexpr int CH = HD / 16;
    static constexpr int SB = HD / 16;                       // scale bytes per key
    static constexpr int Q_BYTES = BM * HD * (QHILO ? 2 : 1);
    static constexpr int QC_OFF = Q_BYTES;                   // int corr[BM][G32]
    static constexpr int QS_OFF = QC_OFF + BM * G32 * 4;     // float rowscale[BM]
    static constexpr int ST_OFF = QS_OFF + BM * 4;
    static constexpr int K_OFF = 0;
    static constexpr int V_OFF = BN * HD;
    static constexpr int KS_OFF = 2 * BN * HD;
    static constexpr int VS_OFF = KS_OFF + BN * SB;
    static constexpr int STAGE = VS_OFF + BN * SB;
    static constexpr int SMEM = ST_OFF + NST * STAGE;
};

template <int HD, int BM, int BN, int NST, bool QHILO, bool PV16>
__global__ void __launch_bounds__(BM * 2)
qattn_prefill_kernel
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
    using Gm = PfGeom<HD, BM, BN, NST, QHILO>;
    constexpr int NT = BM * 2;          // 4 warps per 64 rows
    constexpr int G32 = Gm::G32;
    constexpr int NTILE = BN / 8;       // QK n-tiles per key tile
    constexpr int NO = HD / 8;          // PV n-tiles (output dims, permuted)
    constexpr int VW = HD / 32;         // V words per key per thread

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* sq = smem;
    int* s_corr = reinterpret_cast<int*>(smem + Gm::QC_OFF);
    float* s_rs = reinterpret_cast<float*>(smem + Gm::QS_OFF);
    uint8_t* sst = smem + Gm::ST_OFF;

    const int qb = gridDim.x - 1 - blockIdx.x;    // heavy (late) blocks first
    const int qh = blockIdx.y;
    const int b = blockIdx.z / splits;
    const int split = blockIdx.z - b * splits;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lid = lane & 3;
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
    // tiles strictly below every row's causal limit need no mask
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
            cp_async16_zfill(sb + Gm::K_OFF + key * HD + pf_kswz(key, c) * 16, kc + go, valid);
            cp_async16_zfill(sb + Gm::V_OFF + key * HD + pf_vswz<HD>(key, c) * 16, vc + go, valid);
        }
        if constexpr (Gm::SB >= 16)
        {
            constexpr int SC = Gm::SB / 16;
            for (int i = tid; i < BN * SC; i += NT)
            {
                int key = i / SC;
                int c = i % SC;
                bool valid = kbase + key < kend;
                size_t go = (tok0 + key) * srow + (size_t) kvh * G32 + c * 8;
                cp_async16_zfill(sb + Gm::KS_OFF + key * Gm::SB + c * 16, ksc + go, valid);
                cp_async16_zfill(sb + Gm::VS_OFF + key * Gm::SB + c * 16, vsc + go, valid);
            }
        }
        else
        {
            for (int i = tid; i < BN; i += NT)
            {
                bool valid = kbase + i < kend;
                size_t go = (tok0 + i) * srow + (size_t) kvh * G32;
                cp_async8_zfill(sb + Gm::KS_OFF + i * Gm::SB, ksc + go, valid);
                cp_async8_zfill(sb + Gm::VS_OFF + i * Gm::SB, vsc + go, valid);
            }
        }
    };

    #pragma unroll
    for (int s = 0; s < NST - 1; ++s)
    {
        if (s < nst) issue(s);
        cp_async_commit();
    }

    // Query prep: warp w rotates/quantizes rows 16w..16w+15; lane owns dims 8*lane..8*lane+7
    // (group lane/4, in-group bits 0-2 in registers, bits 3-4 across lanes ^1, ^2)
    {
        constexpr float r32 = 0.17677669529663688110f;
        for (int i = 0; i < 16; ++i)
        {
            const int row = warp * 16 + i;
            const int qr_i = r0 + row;
            // HD 256: one 8-dim slice per lane; HD 128: lanes 0..15 hold the row
            constexpr int nslice = HD / 256 > 0 ? HD / 256 : 1;
            float x[nslice][8];
            float amax = 0.0f;
            #pragma unroll
            for (int c = 0; c < nslice; ++c)
            {
                const int d0 = (c * 32 + lane) * 8;
                bool act = d0 < HD && qr_i < q_len;
                float* v = x[c];
                if (act)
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
            }
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

            constexpr float QMAX = QHILO ? 32639.0f : 127.0f;
            const float qinv = amax > 0.0f ? QMAX / amax : 0.0f;
            #pragma unroll
            for (int c = 0; c < nslice; ++c)
            {
                const int d0 = (c * 32 + lane) * 8;
                const int g = d0 / 32;
                int qsum = 0;
                uint32_t hw[2] = {0, 0}, lw[2] = {0, 0};
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    int Q = __float2int_rn(x[c][j] * qinv);
                    if constexpr (QHILO)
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
                        hw[j >> 2] |= ((uint32_t) (Q & 0xff)) << (8 * (j & 3));
                    }
                    qsum += Q;
                }
                qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
                qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
                if (d0 < HD)
                {
                    // 16-byte chunk c16 = d0 / 16 of the row, swizzled; 8 bytes per lane
                    const int c16 = d0 / 16;
                    uint8_t* dst = sq + row * HD + pf_kswz(row, c16) * 16 + (d0 & 15);
                    *reinterpret_cast<uint2*>(dst) = make_uint2(hw[0], hw[1]);
                    if constexpr (QHILO)
                        *reinterpret_cast<uint2*>(dst + BM * HD) = make_uint2(lw[0], lw[1]);
                    if ((lane & 3) == 0)
                        s_corr[row * G32 + g] = -((255 * qsum) >> 1);
                }
            }
            if (lane == 0)
                s_rs[row] = (amax / QMAX) * scale_log2 * (1.0f / 128.0f);
        }
    }
    __syncthreads();

    // Accumulator rows of this thread: warp * 16 + gid (+8)
    const int rw = warp * 16;
    const int rowA = rw + gid;
    const int rowB = rowA + 8;
    const float rsA = s_rs[rowA];
    const float rsB = s_rs[rowB];
    const int qpA = past + r0 + rowA;
    const int qpB = past + r0 + rowB;
    const bool rvA = r0 + rowA < q_len;
    const bool rvB = r0 + rowB < q_len;

    float m[2] = {NEG_INF, NEG_INF};
    float l[2] = {0.0f, 0.0f};
    float acc[NO][4];
    #pragma unroll
    for (int i = 0; i < NO; ++i)
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    // ldmatrix lane addressing
    const int aq_row = rw + (lane & 7) + ((lane >> 3) & 1) * 8;    // Q A-frag rows
    const int aq_ch = lane >> 4;                                   // +0 / +1 chunk within group
    const int bk_key = (lane & 7) + ((lane >> 4) & 1) * 8;         // K B-frags: keys 0-7 / 8-15
    const int bk_ch = (lane >> 3) & 1;                             // bytes 0-15 / 16-31
    const int grpV = (gid * (HD / 8)) / 32;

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

        // ---- S = Q K^T
        float s[NTILE][4];
        #pragma unroll
        for (int n = 0; n < NTILE; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;

        #pragma unroll
        for (int g = 0; g < G32; ++g)
        {
            uint32_t ah[4], al[4];
            const uint8_t* qa = sq + aq_row * HD + pf_kswz(aq_row, 2 * g + aq_ch) * 16;
            ldsm_x4(ah, qa);
            if constexpr (QHILO) ldsm_x4(al, qa + BM * HD);
            const int cA = s_corr[rowA * G32 + g];
            const int cB = s_corr[rowB * G32 + g];
            #pragma unroll
            for (int n2 = 0; n2 < NTILE / 2; ++n2)
            {
                // two n-tiles (16 keys): {b0, b1} of keys 0-7 and of keys 8-15
                uint32_t kb[4];
                const int key = n2 * 16 + bk_key;
                ldsm_x4(kb, sk + key * HD + pf_kswz(key, 2 * g + bk_ch) * 16);
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const int n = n2 * 2 + h;
                    int dh[4];
                    int ci[4] = {cA, cA, cB, cB};
                    float tf[4];
                    if constexpr (QHILO)
                    {
                        int dl[4];
                        int z[4] = {0, 0, 0, 0};
                        mma_s8u8(dh, ah, kb[2 * h], kb[2 * h + 1], z);
                        mma_s8u8(dl, al, kb[2 * h], kb[2 * h + 1], ci);
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) tf[e] = (float) (dh[e] * 256 + dl[e]);
                    }
                    else
                    {
                        mma_s8u8(dh, ah, kb[2 * h], kb[2 * h + 1], ci);
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) tf[e] = (float) dh[e];
                    }
                    // key scales of keys 2lid, 2lid+1 of this n-tile
                    const int k0 = n * 8 + 2 * lid;
                    const float f0 = __half2float(sks[k0 * G32 + g]);
                    const float f1 = __half2float(sks[(k0 + 1) * G32 + g]);
                    s[n][0] = fmaf(tf[0], f0, s[n][0]);
                    s[n][1] = fmaf(tf[1], f1, s[n][1]);
                    s[n][2] = fmaf(tf[2], f0, s[n][2]);
                    s[n][3] = fmaf(tf[3], f1, s[n][3]);
                }
            }
        }

        // ---- scale, mask, online softmax (rows rowA / rowB, reduce over the 4 lanes of a row)
        const bool masked = (t_lo + ti) >= t_full;
        #pragma unroll
        for (int n = 0; n < NTILE; ++n)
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
        float alpha[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            float mx = NEG_INF;
            #pragma unroll
            for (int n = 0; n < NTILE; ++n) mx = fmaxf(mx, fmaxf(s[n][2 * e], s[n][2 * e + 1]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            float mn = fmaxf(m[e], mx);
            float mu = (mn == NEG_INF) ? 0.0f : mn;
            alpha[e] = exp2f(m[e] - mu);
            float ls = 0.0f;
            #pragma unroll
            for (int n = 0; n < NTILE; ++n)
            {
                s[n][2 * e] = exp2f(s[n][2 * e] - mu);
                s[n][2 * e + 1] = exp2f(s[n][2 * e + 1] - mu);
                ls += s[n][2 * e] + s[n][2 * e + 1];
            }
            l[e] = l[e] * alpha[e] + ls;
            m[e] = mn;
        }
        #pragma unroll
        for (int i = 0; i < NO; ++i)
        {
            acc[i][0] *= alpha[0];
            acc[i][1] *= alpha[0];
            acc[i][2] *= alpha[1];
            acc[i][3] *= alpha[1];
        }

        // ---- O += P V, 16 keys per step
        #pragma unroll
        for (int j = 0; j < BN / 16; ++j)
        {
            const uint32_t pa0 = pack_h2(s[2 * j][0], s[2 * j][1]);
            const uint32_t pa1 = pack_h2(s[2 * j][2], s[2 * j][3]);
            const uint32_t pa2 = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
            const uint32_t pa3 = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);

            uint32_t vw[4][VW];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                const int key = j * 16 + 2 * lid + (kk & 1) + (kk >> 1) * 8;
                #pragma unroll
                for (int c = 0; c < HD / 128; ++c)
                {
                    uint4 u = *reinterpret_cast<const uint4*>(sv + key * HD + pf_vswz<HD>(key, gid * (HD / 128) + c) * 16);
                    vw[kk][4 * c + 0] = u.x; vw[kk][4 * c + 1] = u.y;
                    vw[kk][4 * c + 2] = u.z; vw[kk][4 * c + 3] = u.w;
                }
            }
            half2 sc2[2], hs2[2];
            #pragma unroll
            for (int pr = 0; pr < 2; ++pr)
            {
                const int key = j * 16 + 2 * lid + pr * 8;
                sc2[pr] = __halves2half2(svs[key * G32 + grpV], svs[(key + 1) * G32 + grpV]);
                hs2[pr] = __hmul2(sc2[pr], __float2half2_rn(0.5f));
            }
            #pragma unroll
            for (int w = 0; w < VW; ++w)
            {
                uint32_t x01[2], x89[2];
                x01[0] = prmt(vw[0][w], vw[1][w], 0x5140u);
                x01[1] = prmt(vw[0][w], vw[1][w], 0x7362u);
                x89[0] = prmt(vw[2][w], vw[3][w], 0x5140u);
                x89[1] = prmt(vw[2][w], vw[3][w], 0x7362u);
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                {
                    const int no = 4 * w + t;    // output n-tile: dims (2l)*HD/8 + no, (2l+1)*HD/8 + no
                    half2 c0 = (t & 1) ? bytes_hi_to_c(x01[t >> 1]) : bytes_lo_to_c(x01[t >> 1]);
                    half2 c1 = (t & 1) ? bytes_hi_to_c(x89[t >> 1]) : bytes_lo_to_c(x89[t >> 1]);
                    uint32_t b0 = h2_as_u32(__hfma2(c0, sc2[0], hs2[0]));
                    uint32_t b1 = h2_as_u32(__hfma2(c1, sc2[1], hs2[1]));
                    if constexpr (PV16)
                    {
                        uint32_t d[2] = {0, 0};
                        mma_f16_f16(d, pa0, pa1, pa2, pa3, b0, b1);
                        float2 lo = __half22float2(u32_as_h2(d[0]));
                        float2 hi = __half22float2(u32_as_h2(d[1]));
                        acc[no][0] += lo.x; acc[no][1] += lo.y;
                        acc[no][2] += hi.x; acc[no][3] += hi.y;
                    }
                    else
                    {
                        mma_f16_f32(acc[no], pa0, pa1, pa2, pa3, b0, b1);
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

    // acc[no][0]: row A, dim (2l) * HD/8 + no; [1]: row A, (2l+1) * HD/8 + no; [2], [3]: row B
    const int d0 = (2 * lid) * (HD / 8);
    const int d1 = (2 * lid + 1) * (HD / 8);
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
            float* po = part_o + prow * HD;
            #pragma unroll
            for (int w = 0; w < NO / 4; ++w)
            {
                *reinterpret_cast<float4*>(po + d0 + 4 * w) =
                    make_float4(acc[4 * w][2 * e], acc[4 * w + 1][2 * e], acc[4 * w + 2][2 * e], acc[4 * w + 3][2 * e]);
                *reinterpret_cast<float4*>(po + d1 + 4 * w) =
                    make_float4(acc[4 * w][2 * e + 1], acc[4 * w + 1][2 * e + 1], acc[4 * w + 2][2 * e + 1], acc[4 * w + 3][2 * e + 1]);
            }
            if (lid == 0)
                *reinterpret_cast<float2*>(part_ml + prow * 2) = make_float2(m[e], l[e]);
        }
        else
        {
            const float inv = l[e] > 0.0f ? 1.0f / (l[e] * 128.0f) : 0.0f;
            constexpr float r32 = 0.17677669529663688110f;
            // NO/32 groups per half: at hd 256 dims d0..d0+31 and d1..d1+31 are whole groups
            #pragma unroll
            for (int hsel = 0; hsel < 2; ++hsel)
            {
                const int dbase = hsel ? d1 : d0;
                #pragma unroll
                for (int g0 = 0; g0 < NO; g0 += 32)
                {
                    float v[32];
                    #pragma unroll
                    for (int i = 0; i < 32; ++i)
                    {
                        int no = g0 + i;
                        v[i] = (no < NO) ? acc[no < NO ? no : 0][2 * e + hsel] * inv : 0.0f;
                    }
                    if constexpr (NO >= 32)
                    {
                        #pragma unroll
                        for (int st = 1; st < 32; st <<= 1)
                            #pragma unroll
                            for (int i = 0; i < 32; ++i)
                                if (!(i & st)) bfly(v[i], v[i + st]);
                        uint32_t hv[16];
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) hv[i] = pack_h2(v[2 * i] * r32, v[2 * i + 1] * r32);
                        uint4* dst = reinterpret_cast<uint4*>(out + orow * HD + dbase + g0);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) dst[i] = make_uint4(hv[4 * i], hv[4 * i + 1], hv[4 * i + 2], hv[4 * i + 3]);
                    }
                }
            }
            if constexpr (NO < 32)
            {
                // hd 128: the thread's group (32 dims) is split as d0..d0+15 (hsel 0) and
                // d1..d1+15 (hsel 1), contiguous: d1 = d0 + 16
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
                uint4* dst = reinterpret_cast<uint4*>(out + orow * HD + d0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = make_uint4(hv[4 * i], hv[4 * i + 1], hv[4 * i + 2], hv[4 * i + 3]);
            }
        }
    }
}

// Merge key splits: one warp per output row; lane holds HD/32 consecutive dims (whole groups need
// 32 / (HD/32) lanes, rotated with shuffles)
template <int HD>
__global__ void __launch_bounds__(256)
qattn_prefill_merge_kernel
(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    half* __restrict__ out,
    int rows,          // bsz * q_len * n_q
    int splits
)
{
    constexpr int VD = HD / 32;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float M = NEG_INF;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, part_ml[((size_t) s * rows + row) * 2]);
    const float Mu = (M == NEG_INF) ? 0.0f : M;
    float L = 0.0f;
    float a[VD];
    #pragma unroll
    for (int i = 0; i < VD; ++i) a[i] = 0.0f;
    for (int s = 0; s < splits; ++s)
    {
        const size_t pr = (size_t) s * rows + row;
        float2 ml = *reinterpret_cast<const float2*>(part_ml + pr * 2);
        float f = exp2f(ml.x - Mu);
        L += ml.y * f;
        const float* po = part_o + pr * HD + lane * VD;
        #pragma unroll
        for (int i = 0; i < VD; i += 4)
        {
            float4 o = *reinterpret_cast<const float4*>(po + i);
            a[i] += o.x * f; a[i + 1] += o.y * f; a[i + 2] += o.z * f; a[i + 3] += o.w * f;
        }
    }
    // partial dims are in the kernel's natural order (d0/d1 runs), i.e. rotated-domain dims
    const float inv = L > 0.0f ? 1.0f / (L * 128.0f) : 0.0f;
    #pragma unroll
    for (int i = 0; i < VD; ++i) a[i] *= inv;
    // group = 32 dims = 32 / VD lanes x VD values: in-register stages, then across lanes
    #pragma unroll
    for (int st = 1; st < VD; st <<= 1)
        #pragma unroll
        for (int i = 0; i < VD; ++i)
            if (!(i & st)) bfly(a[i], a[i + st]);
    #pragma unroll
    for (int lm = 1; lm < 32 / VD; lm <<= 1)
        #pragma unroll
        for (int i = 0; i < VD; ++i) a[i] = bfly_x(a[i], lm, lane);
    constexpr float r32 = 0.17677669529663688110f;
    half* o = out + (size_t) row * HD + lane * VD;
    #pragma unroll
    for (int i = 0; i < VD; i += 2)
        *reinterpret_cast<half2*>(o + i) = __floats2half2_rn(a[i] * r32, a[i + 1] * r32);
}

// ---------------------------------------------------------------------------------------------

static int pf_env_int(const char* name, int def)
{
    const char* s = getenv(name);
    return s && *s ? atoi(s) : def;
}

bool qattn_prefill_supported(int head_dim, int n_q, int n_kv)
{
    if (head_dim != 128 && head_dim != 256) return false;
    if (n_kv <= 0 || n_q % n_kv) return false;
    return true;
}

template <int HD, int BM, int BN, int NST, bool QHILO, bool PV16>
static void* pf_ptr() { return (void*) qattn_prefill_kernel<HD, BM, BN, NST, QHILO, PV16>; }

template <int HD, int BM, int BN, int NST, bool QHILO, bool PV16>
static int pf_smem() { return PfGeom<HD, BM, BN, NST, QHILO>::SMEM; }

// mode bits: 1 = single int8 q (else hi/lo), 2 = f16-accumulate PV (numerics experiments);
// 4 = the v2 kernel (qattn_prefill_v2.cu, bit-identical results) where it has an instance;
// 8 = the v3 kernel (qattn_prefill_v3.cu, 128 rows per CTA; bit-identical with hi/lo q, and with bit 1
// it runs the int8-q numerics option, per row or with bit 16 per (row, 32-group))
static void pf_select(int hd, int mode, void** kp, int* smem)
{
    #define PF_CASE(HD_, M_, Q_, P_) if (hd == HD_ && mode == M_) { *kp = pf_ptr<HD_, 64, 32, 3, Q_, P_>(); *smem = pf_smem<HD_, 64, 32, 3, Q_, P_>(); return; }
    PF_CASE(256, 0, true, false) PF_CASE(256, 1, false, false) PF_CASE(256, 2, true, true) PF_CASE(256, 3, false, true)
    PF_CASE(128, 0, true, false) PF_CASE(128, 1, false, false) PF_CASE(128, 2, true, true) PF_CASE(128, 3, false, true)
    #undef PF_CASE
    *kp = nullptr;
    *smem = 0;
}

int qattn_prefill_splits(int bsz, int q_len, int n_q, int max_k, int device)
{
    int forced = pf_env_int("EXL3_QATTN_PF_SPLITS", 0);
    if (forced > 0) return forced;
    int sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    int programs = ((q_len + 63) / 64) * n_q * bsz;
    if (max_k < 8192 || programs <= 0) return 1;
    // minimize ceil-waves per unit of work (1 CTA/SM), small penalty per extra split
    float best = 1e30f;
    int bs = 1;
    for (int s = 1; s <= 4; ++s)
    {
        float waves = (float) ((programs * s + sms - 1) / sms) / s + 0.02f * (s - 1);
        if (waves < best) { best = waves; bs = s; }
    }
    return bs;
}

void qattn_prefill
(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& out,
    float sm_scale,
    int splits,
    int mode,
    const c10::optional<at::Tensor>& part_o,
    const c10::optional<at::Tensor>& part_ml
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK(q.dim() == 4 && q.is_contiguous() && out.is_contiguous(), "qattn_prefill: q/out must be contiguous [bsz, q_len, n_q, hd]");
    int bsz = q.size(0);
    int q_len = q.size(1);
    int n_q = q.size(2);
    int hd = q.size(3);
    int n_kv = (int) (k_scales.size(2) * 32 / hd);
    TORCH_CHECK(cache_k.size(2) * 4 == (int64_t) n_kv * hd && cache_v.size(2) * 4 == (int64_t) n_kv * hd,
                "qattn_prefill: cache must be 8-bit");
    TORCH_CHECK(qattn_prefill_supported(hd, n_q, n_kv), "qattn_prefill: unsupported shape");
    if (splits < 1) splits = 1;
    if (splits > 1)
    {
        TORCH_CHECK(part_o && part_ml, "qattn_prefill: splits > 1 needs partial buffers");
        TORCH_CHECK(part_o.value().numel() >= (int64_t) splits * bsz * q_len * n_q * hd, "qattn_prefill: part_o too small");
        TORCH_CHECK(part_ml.value().numel() >= (int64_t) splits * bsz * q_len * n_q * 2, "qattn_prefill: part_ml too small");
    }

    void* kp = nullptr;
    int smem = 0;
    int threads = 128;
    int bm = 64;
    const int qm3 = (mode & 1) ? ((mode & 16) ? 2 : 1) : 0;
    // v3 (exact): only where the key range is split; at one split its 128-row grid quantizes worse than
    // v2's 64-row grid (short contexts, 22 §2). The int8-q options always run v3.
    const bool v3 = (mode & 8) && !(mode & 2) && (splits > 1 || qm3) &&
                    qattn_prefill3_select(hd, qm3, &kp, &smem, &threads, &bm);
    if (!v3 && !((mode & 4) && (mode & 3) == 0 && qattn_prefill2_select(hd, &kp, &smem, &threads)))
    {
        threads = 128;
        bm = 64;
        pf_select(hd, mode & 3, &kp, &smem);
    }
    TORCH_CHECK(kp, "qattn_prefill: no kernel instance");
    cuda_check(cudaFuncSetAttribute(kp, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));

    const half* q_ptr = (const half*) q.data_ptr();
    const uint8_t* kc_ptr = (const uint8_t*) cache_k.data_ptr();
    const uint8_t* vc_ptr = (const uint8_t*) cache_v.data_ptr();
    const half* ks_ptr = (const half*) k_scales.data_ptr();
    const half* vs_ptr = (const half*) v_scales.data_ptr();
    const int* bt_ptr = (const int*) block_table.data_ptr();
    const int* sl_ptr = (const int*) cache_seqlens.data_ptr();
    half* out_ptr = (half*) out.data_ptr();
    float* po_ptr = splits > 1 ? (float*) part_o.value().data_ptr() : nullptr;
    float* pml_ptr = splits > 1 ? (float*) part_ml.value().data_ptr() : nullptr;
    int pages_per_seq = block_table.size(1);
    float scale_log2 = sm_scale * 1.4426950408889634f;

    void* args[] =
    {
        &q_ptr, &kc_ptr, &vc_ptr, &ks_ptr, &vs_ptr, &bt_ptr, &sl_ptr, &out_ptr, &po_ptr, &pml_ptr,
        &pages_per_seq, &q_len, &n_q, &n_kv, &splits, &scale_log2
    };
    dim3 grid((q_len + bm - 1) / bm, n_q, bsz * splits);
    cuda_check(cudaLaunchKernel(kp, grid, dim3(threads), args, smem, stream));

    if (splits > 1)
    {
        int rows = bsz * q_len * n_q;
        void* km = hd == 128 ? (void*) qattn_prefill_merge_kernel<128> : (void*) qattn_prefill_merge_kernel<256>;
        void* margs[] = { &po_ptr, &pml_ptr, &out_ptr, &rows, &splits };
        cuda_check(cudaLaunchKernel(km, dim3((rows + 7) / 8), dim3(256), margs, 0, stream));
    }
    cuda_check(cudaPeekAtLastError());
}

}  // namespace qattn

bool qattn_prefill_supported(int head_dim, int n_q, int n_kv)
{
    return qattn::qattn_prefill_supported(head_dim, n_q, n_kv);
}

int qattn_prefill_splits(int bsz, int q_len, int n_q, int max_k, int device)
{
    return qattn::qattn_prefill_splits(bsz, q_len, n_q, max_k, device);
}

void qattn_prefill
(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& out,
    float sm_scale,
    int splits,
    int mode,
    const c10::optional<at::Tensor>& part_o,
    const c10::optional<at::Tensor>& part_ml
)
{
    qattn::qattn_prefill(q, cache_k, cache_v, k_scales, v_scales, block_table, cache_seqlens, out,
                         sm_scale, splits, mode, part_o, part_ml);
}
