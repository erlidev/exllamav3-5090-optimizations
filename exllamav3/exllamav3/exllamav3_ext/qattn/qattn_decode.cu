// Flash-decoding attention straight from the 8-bit quantized paged KV cache (q_len <= 16 rows of
// GQA-grouped queries per kv head). Written for sm_120 (RTX 5090), runs on sm_80+.
//
// One CTA per (kv split, kv head, batch). The split range comes from the live sequence length on
// the device, so the launch geometry is fixed (graph friendly) and every launched split gets an
// equal share of the real keys. K/V/scale tiles stream through a cp.async ring; nothing is
// dequantized to memory.
//
// Orientation "keys on M, query rows on N" (rows = G sibling heads x q_len, 8 per n-tile), so a
// warp holds 8 query rows and every K/V byte a warp touches serves all of them:
// - QK^T: S^T = K Q^T with mma m16n8k32 u8 x s8 -> s32. A = raw K bytes straight from smem
//   (ldmatrix, no conversion), B = q rotated by H32 and held as 16-bit fixed point per row, split
//   into hi/lo int8 halves (two IMMA, exact int32 sums; q keeps ~15 bits of precision, fp16 has
//   11). Per 32-value group: score += k_scale * (256 * hi + lo - 127.5 * sum(q)).
// - PV: O^T = V^T P^T with mma m16n8k16 f16 x f16 -> f32. P^T comes from the score fragment via
//   movmatrix.trans; V^T fragments are built in registers from 16-byte smem loads with a
//   permuted output-dim order (each thread owns HD/8 consecutive dims), dequantized exactly like
//   the Triton path: fp16((raw - 127.5) * s) (the 1/128 folds into the final normalization).
// A second kernel merges the splits, applies the inverse H32 rotation and writes fp16 output.

#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../graph.cuh"
#include "qattn_common.cuh"
#include "qattn.cuh"

namespace qattn {

// K tile: 16-byte chunk c of key row `key` sits at chunk c ^ (key & 7) (conflict-free ldmatrix
// over 8 consecutive keys)
__device__ __forceinline__ int kswz(int key, int c) { return c ^ (key & 7); }

// V tile: the PV loads read keys {2l, 2l+1, 2l+8, 2l+9} x the thread's own chunks; these
// swizzles spread every quarter-warp over 8 distinct 16-byte bank groups
template <int HD>
__device__ __forceinline__ int vswz(int key, int c)
{
    if constexpr (HD == 128) return c ^ (((key >> 1) & 3) << 1);
    else if constexpr (HD == 256) return c ^ (((key >> 1) & 1) | (((key >> 2) & 1) << 2));
    else return c ^ ((key >> 1) & 3);
}

template <int HD, int KG, int T>
struct DecGeom
{
    static constexpr int G32 = HD / 32;           // scale groups per row
    static constexpr int CH = HD / 16;            // 16-byte chunks per row
    static constexpr int CPT = HD / 128;          // V chunks per thread per key (HD >= 128)
    static constexpr int BK = 16 * KG * T;        // keys per stage
    static constexpr int SB = HD / 16;            // scale bytes per key
    static constexpr int K_OFF = 0;
    static constexpr int V_OFF = BK * HD;
    static constexpr int KS_OFF = 2 * BK * HD;
    static constexpr int VS_OFF = KS_OFF + BK * SB;
    static constexpr int STAGE = VS_OFF + BK * SB;
};

__device__ __forceinline__ void split_range(int total, int cap, int min_keys, int bk, int split,
                                            int& nsplit, int& k0, int& k1)
{
    int ns = min(cap, max(1, (total + min_keys - 1) / min_keys));
    int per = ((total + ns - 1) / ns + bk - 1) / bk * bk;
    nsplit = (total + per - 1) / per;
    k0 = split * per;
    k1 = min(k0 + per, total);
}

template <int HD, int RG, int KG, int T, int NST>
__global__ void __launch_bounds__(RG * KG * 32)
qattn_decode_split_kernel
(
    const half* __restrict__ q,             // [bsz, q_len, n_q, HD]
    const uint8_t* __restrict__ kc,         // [pages, 256, n_kv * HD] raw bytes
    const uint8_t* __restrict__ vc,
    const half* __restrict__ ksc,           // [pages, 256, n_kv * HD / 32]
    const half* __restrict__ vsc,
    const int* __restrict__ block_table,    // [bsz, pages_per_seq]
    const int* __restrict__ seqlens,        // [bsz], keys before this step's q_len new ones
    float* __restrict__ part_o,             // [bsz, n_kv, cap, RG * 8, HD]
    float* __restrict__ part_ml,            // [bsz, n_kv, cap, RG * 8, 2]
    int pages_per_seq,
    int q_len,
    int n_q,
    int n_kv,
    int cap,
    int min_keys,
    float scale_log2,
    int causal
)
{
    using Gm = DecGeom<HD, KG, T>;
    constexpr int NW = RG * KG;
    constexpr int NT = NW * 32;
    constexpr int G32 = Gm::G32;
    constexpr int BK = Gm::BK;
    constexpr int RP = RG * 8;
    constexpr int MD = HD / 16;      // PV m-tiles (16 output dims each)

    extern __shared__ __align__(128) uint8_t smem[];

    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int rg = warp % RG;
    const int kg = warp / RG;
    const int G = n_q / n_kv;
    const int R = G * q_len;

    const int total = seqlens[b] + q_len;
    int nsplit, k0, k1;
    split_range(total, cap, min_keys, BK, split, nsplit, k0, k1);
    if (split >= nsplit) return;
    const int nst = (k1 - k0 + BK - 1) / BK;

    const int* bt = block_table + (size_t) b * pages_per_seq;
    const size_t row_b = (size_t) n_kv * HD;         // bytes per token row
    const size_t srow = (size_t) n_kv * G32;         // halves per token scale row

    auto issue = [&] (int st)
    {
        uint8_t* sb = smem + (st % NST) * Gm::STAGE;
        const int kbase = k0 + st * BK;
        const int page = kbase / PAGE;
        const int phys = bt[min(page, pages_per_seq - 1)];
        const size_t tok0 = (size_t) phys * PAGE + (kbase % PAGE);
        #pragma unroll
        for (int i = tid; i < BK * Gm::CH; i += NT)
        {
            int key = i / Gm::CH;
            int c = i % Gm::CH;
            bool valid = kbase + key < k1;
            size_t go = (tok0 + key) * row_b + (size_t) kvh * HD + c * 16;
            cp_async16_zfill(sb + Gm::K_OFF + key * HD + kswz(key, c) * 16, kc + go, valid);
            cp_async16_zfill(sb + Gm::V_OFF + key * HD + vswz<HD>(key, c) * 16, vc + go, valid);
        }
        if constexpr (Gm::SB >= 16)
        {
            constexpr int SC = Gm::SB / 16;
            for (int i = tid; i < BK * SC; i += NT)
            {
                int key = i / SC;
                int c = i % SC;
                bool valid = kbase + key < k1;
                size_t go = (tok0 + key) * srow + (size_t) kvh * G32 + c * 8;
                cp_async16_zfill(sb + Gm::KS_OFF + key * Gm::SB + c * 16, ksc + go, valid);
                cp_async16_zfill(sb + Gm::VS_OFF + key * Gm::SB + c * 16, vsc + go, valid);
            }
        }
        else
        {
            for (int i = tid; i < BK; i += NT)
            {
                bool valid = kbase + i < k1;
                size_t go = (tok0 + i) * srow + (size_t) kvh * G32;
                cp_async8_zfill(sb + Gm::KS_OFF + i * Gm::SB, ksc + go, valid);
                cp_async8_zfill(sb + Gm::VS_OFF + i * Gm::SB, vsc + go, valid);
            }
        }
    };

    // Prologue: start streaming before the query prep
    #pragma unroll
    for (int s = 0; s < NST - 1; ++s)
    {
        if (s < nst) issue(s);
        cp_async_commit();
    }

    // Query prep: this thread holds row rq = rg * 8 + gid at dims 32g + 4lid + {0..3} (b0) and
    // 32g + 16 + 4lid + {0..3} (b1) of every group, i.e. its B fragments
    uint32_t bhi[G32][2], blo[G32][2];
    int corr[G32][2];
    float rs[2];
    {
        const int rq = rg * 8 + gid;
        const bool rv = rq < R;
        const int hl = rq / q_len;
        const int jq = rq - hl * q_len;
        float x[G32][8];
        if (rv)
        {
            const half* qr = q + (((size_t) b * q_len + jq) * n_q + kvh * G + hl) * HD;
            #pragma unroll
            for (int g = 0; g < G32; ++g)
            {
                uint2 u0 = *reinterpret_cast<const uint2*>(qr + 32 * g + 4 * lid);
                uint2 u1 = *reinterpret_cast<const uint2*>(qr + 32 * g + 16 + 4 * lid);
                float2 f;
                f = __half22float2(u32_as_h2(u0.x)); x[g][0] = f.x; x[g][1] = f.y;
                f = __half22float2(u32_as_h2(u0.y)); x[g][2] = f.x; x[g][3] = f.y;
                f = __half22float2(u32_as_h2(u1.x)); x[g][4] = f.x; x[g][5] = f.y;
                f = __half22float2(u32_as_h2(u1.y)); x[g][6] = f.x; x[g][7] = f.y;
            }
        }
        else
        {
            #pragma unroll
            for (int g = 0; g < G32; ++g)
                #pragma unroll
                for (int i = 0; i < 8; ++i) x[g][i] = 0.0f;
        }

        // H32 / sqrt(32) per group: index bits 0-1 = i, bit 4 = half (in registers), bits 2-3 = lid
        constexpr float r32 = 0.17677669529663688110f;
        float amax = 0.0f;
        #pragma unroll
        for (int g = 0; g < G32; ++g)
        {
            float* v = x[g];
            bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
            bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
            bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                v[i] = bfly_x(v[i], 1, lane);
                v[i] = bfly_x(v[i], 2, lane);
                v[i] *= r32;
                amax = fmaxf(amax, fabsf(v[i]));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

        // 16-bit fixed point per row, |Q| <= 32639 so the hi byte (Q + 128) >> 8 fits int8
        constexpr float QMAX = 32639.0f;
        const float qinv = amax > 0.0f ? QMAX / amax : 0.0f;
        const float qs = amax / QMAX;
        #pragma unroll
        for (int g = 0; g < G32; ++g)
        {
            int qsum = 0;
            uint32_t hw[2] = {0, 0}, lw[2] = {0, 0};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int Q = __float2int_rn(x[g][i] * qinv);
                Q = max(-32639, min(32639, Q));
                qsum += Q;
                int h = (Q + 128) >> 8;
                int l = Q - (h << 8);
                hw[i >> 2] |= ((uint32_t) (h & 0xff)) << (8 * (i & 3));
                lw[i >> 2] |= ((uint32_t) (l & 0xff)) << (8 * (i & 3));
            }
            bhi[g][0] = hw[0]; bhi[g][1] = hw[1];
            blo[g][0] = lw[0]; blo[g][1] = lw[1];
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            // sum q (raw - 127.5) = sum q raw - 127.5 sum q; the half-unit rounding is < 1e-8 relative
            int cg = -((255 * qsum) >> 1);
            corr[g][0] = __shfl_sync(0xffffffffu, cg, (2 * lid) * 4);
            corr[g][1] = __shfl_sync(0xffffffffu, cg, (2 * lid + 1) * 4);
        }
        // Score scale per accumulator row (2lid, 2lid+1): q scale * sm_scale * log2(e) / 128
        rs[0] = __shfl_sync(0xffffffffu, qs, (2 * lid) * 4) * scale_log2 * (1.0f / 128.0f);
        rs[1] = __shfl_sync(0xffffffffu, qs, (2 * lid + 1) * 4) * scale_log2 * (1.0f / 128.0f);
    }

    // Accumulator rows of this thread: 2lid + e (e = 0, 1) of the warp's 8-row block
    bool rvalid[2];
    int qpos[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e)
    {
        int r = rg * 8 + 2 * lid + e;
        rvalid[e] = r < R;
        int jq = r % q_len;
        qpos[e] = causal ? (total - q_len + jq) : 0x7fffffff;
    }

    float m[2] = {NEG_INF, NEG_INF};
    float l[2] = {0.0f, 0.0f};
    float acc[MD][4];
    #pragma unroll
    for (int i = 0; i < MD; ++i)
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    // Thread's V dims: rows gid -> dims gid * HD/8 + mt, rows gid + 8 -> + HD/16
    constexpr int VW = HD / 32;                         // words per key per thread
    const int grpA = (gid * (HD / 8)) / 32;
    const int grpB = (gid * (HD / 8) + HD / 16) / 32;

    for (int st = 0; st < nst; ++st)
    {
        cp_async_wait<NST - 2>();
        __syncthreads();
        if (st + NST - 1 < nst) issue(st + NST - 1);
        cp_async_commit();

        const uint8_t* sb = smem + (st % NST) * Gm::STAGE;
        const uint8_t* sk = sb + Gm::K_OFF;
        const uint8_t* sv = sb + Gm::V_OFF;
        const half* sks = reinterpret_cast<const half*>(sb + Gm::KS_OFF);
        const half* svs = reinterpret_cast<const half*>(sb + Gm::VS_OFF);
        const int kst = k0 + st * BK;

        float sc[T][4];
        #pragma unroll
        for (int t = 0; t < T; ++t)
        {
            const int kb = kg * 16 * T + t * 16;
            // key scales for accumulator keys kb + gid, kb + gid + 8 (G32 halves per key)
            uint32_t kw[2][G32 / 2];
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const half* p = sks + (kb + gid + 8 * h) * G32;
                if constexpr (G32 == 8)
                {
                    uint4 u = *reinterpret_cast<const uint4*>(p);
                    kw[h][0] = u.x; kw[h][1] = u.y; kw[h][2] = u.z; kw[h][3] = u.w;
                }
                else
                {
                    uint2 u = *reinterpret_cast<const uint2*>(p);
                    kw[h][0] = u.x; kw[h][1] = u.y;
                }
            }
            float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int lkey = kb + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int lch = lane >> 4;
            #pragma unroll
            for (int g = 0; g < G32; ++g)
            {
                uint32_t a[4];
                ldsm_x4(a, sk + lkey * HD + kswz(lkey, 2 * g + lch) * 16);
                int ch[4] = {0, 0, 0, 0};
                int cl[4] = {corr[g][0], corr[g][1], corr[g][0], corr[g][1]};
                int dh[4], dl[4];
                mma_u8s8(dh, a, bhi[g][0], bhi[g][1], ch);
                mma_u8s8(dl, a, blo[g][0], blo[g][1], cl);
                float2 k01 = __half22float2(u32_as_h2(kw[0][g >> 1]));
                float2 k89 = __half22float2(u32_as_h2(kw[1][g >> 1]));
                float f0 = (g & 1) ? k01.y : k01.x;
                float f1 = (g & 1) ? k89.y : k89.x;
                s4[0] = fmaf((float) (dh[0] * 256 + dl[0]), f0, s4[0]);
                s4[1] = fmaf((float) (dh[1] * 256 + dl[1]), f0, s4[1]);
                s4[2] = fmaf((float) (dh[2] * 256 + dl[2]), f1, s4[2]);
                s4[3] = fmaf((float) (dh[3] * 256 + dl[3]), f1, s4[3]);
            }
            const int key0 = kst + kb + gid;
            const int key1 = key0 + 8;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                int e = i & 1;
                int key = (i < 2) ? key0 : key1;
                bool ok = rvalid[e] && key < k1 && key <= qpos[e];
                sc[t][i] = ok ? s4[i] * rs[e] : NEG_INF;
            }
        }

        // Online softmax over the warp's T tiles; rows are shared by the 8 lanes with equal lid
        float alpha[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            float mx = NEG_INF;
            #pragma unroll
            for (int t = 0; t < T; ++t) mx = fmaxf(mx, fmaxf(sc[t][e], sc[t][e + 2]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            float mn = fmaxf(m[e], mx);
            float mu = (mn == NEG_INF) ? 0.0f : mn;
            alpha[e] = exp2f(m[e] - mu);
            float ls = 0.0f;
            #pragma unroll
            for (int t = 0; t < T; ++t)
            {
                sc[t][e] = exp2f(sc[t][e] - mu);
                sc[t][e + 2] = exp2f(sc[t][e + 2] - mu);
                ls += sc[t][e] + sc[t][e + 2];
            }
            l[e] = l[e] * alpha[e] + ls;
            m[e] = mn;
        }
        #pragma unroll
        for (int i = 0; i < MD; ++i)
        {
            acc[i][0] *= alpha[0];
            acc[i][1] *= alpha[1];
            acc[i][2] *= alpha[0];
            acc[i][3] *= alpha[1];
        }

        // PV
        #pragma unroll
        for (int t = 0; t < T; ++t)
        {
            const int kb = kg * 16 * T + t * 16;
            const uint32_t pb0 = movmatrix_trans(pack_h2(sc[t][0], sc[t][1]));
            const uint32_t pb1 = movmatrix_trans(pack_h2(sc[t][2], sc[t][3]));

            uint32_t vw[4][VW];
            half2 sA[2], sB[2], hA[2], hB[2];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                const int key = kb + 2 * lid + (kk & 1) + (kk >> 1) * 8;
                #pragma unroll
                for (int s = 0; s < Gm::CPT; ++s)
                {
                    uint4 u = *reinterpret_cast<const uint4*>(sv + key * HD + vswz<HD>(key, gid * Gm::CPT + s) * 16);
                    vw[kk][4 * s + 0] = u.x; vw[kk][4 * s + 1] = u.y;
                    vw[kk][4 * s + 2] = u.z; vw[kk][4 * s + 3] = u.w;
                }
            }
            #pragma unroll
            for (int pr = 0; pr < 2; ++pr)
            {
                const int key = kb + 2 * lid + pr * 8;
                half a0 = svs[key * G32 + grpA], a1 = svs[(key + 1) * G32 + grpA];
                half b0 = svs[key * G32 + grpB], b1 = svs[(key + 1) * G32 + grpB];
                sA[pr] = __halves2half2(a0, a1);
                sB[pr] = __halves2half2(b0, b1);
                hA[pr] = __hmul2(sA[pr], __float2half2_rn(0.5f));
                hB[pr] = __hmul2(sB[pr], __float2half2_rn(0.5f));
            }
            #pragma unroll
            for (int w4 = 0; w4 < HD / 64; ++w4)
            {
                // A rows (gid): word w4 of keys (2l, 2l+1) and (2l+8, 2l+9); B rows: word HD/64 + w4
                uint32_t pa[2][2], pbb[2][2];
                #pragma unroll
                for (int pr = 0; pr < 2; ++pr)
                {
                    uint32_t wa0 = vw[2 * pr][w4], wa1 = vw[2 * pr + 1][w4];
                    uint32_t wb0 = vw[2 * pr][HD / 64 + w4], wb1 = vw[2 * pr + 1][HD / 64 + w4];
                    pa[pr][0] = prmt(wa0, wa1, 0x5140u);
                    pa[pr][1] = prmt(wa0, wa1, 0x7362u);
                    pbb[pr][0] = prmt(wb0, wb1, 0x5140u);
                    pbb[pr][1] = prmt(wb0, wb1, 0x7362u);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int md = 4 * w4 + j;
                    uint32_t af[4];
                    #pragma unroll
                    for (int pr = 0; pr < 2; ++pr)
                    {
                        uint32_t xa = pa[pr][j >> 1], xb = pbb[pr][j >> 1];
                        half2 ca = (j & 1) ? bytes_hi_to_c(xa) : bytes_lo_to_c(xa);
                        half2 cb = (j & 1) ? bytes_hi_to_c(xb) : bytes_lo_to_c(xb);
                        af[pr * 2 + 0] = h2_as_u32(__hfma2(ca, sA[pr], hA[pr]));
                        af[pr * 2 + 1] = h2_as_u32(__hfma2(cb, sB[pr], hB[pr]));
                    }
                    // af = {A[gid][keys 2l..] , A[gid+8][2l..], A[gid][2l+8..], A[gid+8][2l+8..]}
                    mma_f16_f32(acc[md], af[0], af[1], af[2], af[3], pb0, pb1);
                }
            }
        }
    }

    cp_async_wait<0>();

    #pragma unroll
    for (int e = 0; e < 2; ++e)
    {
        l[e] += __shfl_xor_sync(0xffffffffu, l[e], 4);
        l[e] += __shfl_xor_sync(0xffffffffu, l[e], 8);
        l[e] += __shfl_xor_sync(0xffffffffu, l[e], 16);
    }

    const size_t pbase = (((size_t) b * n_kv + kvh) * cap + split) * RP;
    const int dA0 = gid * (HD / 8);
    const int dB0 = dA0 + HD / 16;

    if constexpr (KG == 1)
    {
        #pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            const int r = rg * 8 + 2 * lid + e;
            float* po = part_o + (pbase + r) * HD;
            #pragma unroll
            for (int w4 = 0; w4 < MD / 4; ++w4)
            {
                *reinterpret_cast<float4*>(po + dA0 + 4 * w4) =
                    make_float4(acc[4 * w4][e], acc[4 * w4 + 1][e], acc[4 * w4 + 2][e], acc[4 * w4 + 3][e]);
                *reinterpret_cast<float4*>(po + dB0 + 4 * w4) =
                    make_float4(acc[4 * w4][e + 2], acc[4 * w4 + 1][e + 2], acc[4 * w4 + 2][e + 2], acc[4 * w4 + 3][e + 2]);
            }
            if (gid == 0)
                *reinterpret_cast<float2*>(part_ml + (pbase + r) * 2) = make_float2(m[e], l[e]);
        }
    }
    else
    {
        // Merge the KG key groups through smem (stage buffers are free now)
        __syncthreads();
        float* s_m = reinterpret_cast<float*>(smem);            // [KG][RP]
        float* s_l = s_m + KG * RP;                              // [KG][RP]
        float* s_o = s_l + KG * RP;                              // [KG][RP][HD]
        if (gid == 0)
        {
            s_m[kg * RP + rg * 8 + 2 * lid] = m[0];
            s_m[kg * RP + rg * 8 + 2 * lid + 1] = m[1];
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            const int r = rg * 8 + 2 * lid + e;
            float mt = NEG_INF;
            #pragma unroll
            for (int k = 0; k < KG; ++k) mt = fmaxf(mt, s_m[k * RP + r]);
            float f = (m[e] == NEG_INF) ? 0.0f : exp2f(m[e] - mt);
            float* so = s_o + (kg * RP + r) * HD;
            #pragma unroll
            for (int w4 = 0; w4 < MD / 4; ++w4)
            {
                *reinterpret_cast<float4*>(so + dA0 + 4 * w4) =
                    make_float4(acc[4 * w4][e] * f, acc[4 * w4 + 1][e] * f, acc[4 * w4 + 2][e] * f, acc[4 * w4 + 3][e] * f);
                *reinterpret_cast<float4*>(so + dB0 + 4 * w4) =
                    make_float4(acc[4 * w4][e + 2] * f, acc[4 * w4 + 1][e + 2] * f, acc[4 * w4 + 2][e + 2] * f, acc[4 * w4 + 3][e + 2] * f);
            }
            if (gid == 0) s_l[kg * RP + r] = l[e] * f;
        }
        __syncthreads();
        for (int i = tid; i < RP * HD / 4; i += NT)
        {
            float4 o = reinterpret_cast<const float4*>(s_o)[i];
            #pragma unroll
            for (int k = 1; k < KG; ++k)
            {
                float4 p = reinterpret_cast<const float4*>(s_o + k * RP * HD)[i];
                o.x += p.x; o.y += p.y; o.z += p.z; o.w += p.w;
            }
            reinterpret_cast<float4*>(part_o + pbase * HD)[i] = o;
        }
        if (tid < RP)
        {
            float mt = NEG_INF, lt = 0.0f;
            #pragma unroll
            for (int k = 0; k < KG; ++k) mt = fmaxf(mt, s_m[k * RP + tid]);
            #pragma unroll
            for (int k = 0; k < KG; ++k) lt += s_l[k * RP + tid];
            *reinterpret_cast<float2*>(part_ml + (pbase + tid) * 2) = make_float2(mt, lt);
        }
    }
}

// Merge splits for one (row, kv head, batch): 8 warps walk the splits, then normalize, undo the
// H32 rotation (in fp32) and store fp16
template <int HD>
__global__ void __launch_bounds__(256)
qattn_decode_combine_kernel
(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    half* __restrict__ out,
    const int* __restrict__ seqlens,
    int q_len,
    int n_q,
    int n_kv,
    int cap,
    int min_keys,
    int bk,
    int rp
)
{
    constexpr int VD = HD / 32;
    __shared__ float s_m[8], s_l[8];
    __shared__ __align__(16) float s_o[8][HD];

    const int r = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int G = n_q / n_kv;

    const int total = seqlens[b] + q_len;
    int nsplit, k0, k1;
    split_range(total, cap, min_keys, bk, 0, nsplit, k0, k1);

    const size_t base = ((size_t) b * n_kv + kvh) * cap * rp + r;
    float mw = NEG_INF, lw = 0.0f;
    float a[VD];
    #pragma unroll
    for (int i = 0; i < VD; ++i) a[i] = 0.0f;

    #pragma unroll 2
    for (int s = warp; s < nsplit; s += 8)
    {
        const size_t row = base + (size_t) s * rp;
        float2 ml = *reinterpret_cast<const float2*>(part_ml + row * 2);
        float o[VD];
        #pragma unroll
        for (int i = 0; i < VD; i += 4)
            *reinterpret_cast<float4*>(o + i) = *reinterpret_cast<const float4*>(part_o + row * HD + lane * VD + i);
        float mn = fmaxf(mw, ml.x);
        float mu = (mn == NEG_INF) ? 0.0f : mn;
        float fo = exp2f(mw - mu);
        float fn = exp2f(ml.x - mu);
        lw = lw * fo + ml.y * fn;
        #pragma unroll
        for (int i = 0; i < VD; ++i) a[i] = a[i] * fo + o[i] * fn;
        mw = mn;
    }
    if (lane == 0) { s_m[warp] = mw; s_l[warp] = lw; }
    #pragma unroll
    for (int i = 0; i < VD; i += 4)
        *reinterpret_cast<float4*>(&s_o[warp][lane * VD + i]) = *reinterpret_cast<float4*>(a + i);
    __syncthreads();

    float M = NEG_INF;
    #pragma unroll
    for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w]);
    float Mu = (M == NEG_INF) ? 0.0f : M;
    float f[8];
    float L = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { f[w] = exp2f(s_m[w] - Mu); L += s_l[w] * f[w]; }
    // V was accumulated as (raw - 127.5) * s: the 1/128 joins the normalization
    const float inv = L > 0.0f ? 1.0f / (L * 128.0f) : 0.0f;

    const int hl = r / q_len;
    const int jq = r - hl * q_len;
    half* orow = out + (((size_t) b * q_len + jq) * n_q + kvh * G + hl) * HD;
    constexpr float r32 = 0.17677669529663688110f;
    #pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 256)
    {
        const int d = d0 + tid;
        if (d0 + warp * 32 < HD)
        {
            float o = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) o += s_o[w][d] * f[w];
            o *= inv;
            // inverse H32 (symmetric, involutory) over the 32 lanes = one group
            o = bfly_x(o, 1, lane);
            o = bfly_x(o, 2, lane);
            o = bfly_x(o, 4, lane);
            o = bfly_x(o, 8, lane);
            o = bfly_x(o, 16, lane);
            orow[d] = __float2half_rn(o * r32);
        }
    }
}

// Exact reference (numerics studies only, EXL3_QATTN_DEC_REF=1): fp32 rotation of q, fp32 dequant
// of K/V, fp32 scores, P and PV, one CTA per (row, kv head, batch), thread = output dim. Slow.
template <int HD>
__global__ void __launch_bounds__(HD)
qattn_decode_ref_kernel
(
    const half* __restrict__ q,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc,
    const half* __restrict__ ksc,
    const half* __restrict__ vsc,
    const int* __restrict__ block_table,
    const int* __restrict__ seqlens,
    half* __restrict__ out,
    int pages_per_seq,
    int q_len,
    int n_q,
    int n_kv,
    float sm_scale,
    int causal
)
{
    constexpr int TILE = 256;
    constexpr int G32 = HD / 32;
    __shared__ float s_q[HD], s_qr[HD], s_p[TILE], s_red[HD / 32];
    const int r = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
    const int d = threadIdx.x, lane = d & 31, warp = d >> 5;
    const int G = n_q / n_kv;
    const int hl = r / q_len, jq = r % q_len;
    const int total = seqlens[b] + q_len;
    const int nk = causal ? total - q_len + jq + 1 : total;
    const half* qr = q + (((size_t) b * q_len + jq) * n_q + kvh * G + hl) * HD;
    const int* bt = block_table + (size_t) b * pages_per_seq;
    const size_t row_b = (size_t) n_kv * HD, srow = (size_t) n_kv * G32;
    constexpr float r32 = 0.17677669529663688110f;

    s_q[d] = __half2float(qr[d]);
    __syncthreads();
    {
        int g0 = d & ~31, i = d & 31;
        float a = 0.0f;
        for (int j = 0; j < 32; ++j) a += ((__popc(i & j) & 1) ? -s_q[g0 + j] : s_q[g0 + j]);
        s_qr[d] = a * r32;
    }
    __syncthreads();

    auto block_max = [&] (float v) {
        for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) s_red[warp] = v;
        __syncthreads();
        float m = s_red[0];
        for (int w = 1; w < HD / 32; ++w) m = fmaxf(m, s_red[w]);
        __syncthreads();
        return m;
    };
    auto block_sum = [&] (float v) {
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_red[warp] = v;
        __syncthreads();
        float m = 0.0f;
        for (int w = 0; w < HD / 32; ++w) m += s_red[w];
        __syncthreads();
        return m;
    };

    float m = NEG_INF, l = 0.0f, acc = 0.0f;
    for (int t0 = 0; t0 < nk; t0 += TILE)
    {
        int tn = min(TILE, nk - t0);
        float lmax = NEG_INF;
        for (int j = d; j < TILE; j += HD)
        {
            float sc = NEG_INF;
            if (j < tn)
            {
                int key = t0 + j;
                size_t tok = (size_t) bt[key / PAGE] * PAGE + key % PAGE;
                const uint8_t* kr = kc + tok * row_b + (size_t) kvh * HD;
                const half* ks = ksc + tok * srow + (size_t) kvh * G32;
                float a = 0.0f;
                for (int g = 0; g < G32; ++g)
                {
                    float s = __half2float(ks[g]) * (1.0f / 128.0f);
                    float ag = 0.0f;
                    for (int i = 0; i < 32; ++i) ag += s_qr[32 * g + i] * ((float) kr[32 * g + i] - 127.5f);
                    a += ag * s;
                }
                sc = a * sm_scale;
            }
            s_p[j] = sc;
            lmax = fmaxf(lmax, sc);
        }
        float tmax = block_max(lmax);
        float mn = fmaxf(m, tmax);
        float alpha = (m == NEG_INF) ? 0.0f : expf(m - mn);
        float ls = 0.0f;
        for (int j = d; j < TILE; j += HD)
        {
            float p = (j < tn) ? expf(s_p[j] - mn) : 0.0f;
            s_p[j] = p;
            ls += p;
        }
        float tsum = block_sum(ls);
        l = l * alpha + tsum;
        acc *= alpha;
        int g = d / 32;
        for (int j = 0; j < tn; ++j)
        {
            int key = t0 + j;
            size_t tok = (size_t) bt[key / PAGE] * PAGE + key % PAGE;
            float v = ((float) vc[tok * row_b + (size_t) kvh * HD + d] - 127.5f) *
                      (__half2float(vsc[tok * srow + (size_t) kvh * G32 + g]) * (1.0f / 128.0f));
            acc += s_p[j] * v;
        }
        m = mn;
        __syncthreads();
    }
    s_q[d] = l > 0.0f ? acc / l : 0.0f;
    __syncthreads();
    int g0 = d & ~31, i = d & 31;
    float a = 0.0f;
    for (int j = 0; j < 32; ++j) a += ((__popc(i & j) & 1) ? -s_q[g0 + j] : s_q[g0 + j]);
    out[(((size_t) b * q_len + jq) * n_q + kvh * G + hl) * HD + d] = __float2half_rn(a * r32);
}

// ---------------------------------------------------------------------------------------------
// Host side

struct DecCfg
{
    int rg, kg, t, nst;
};

// Measured on the 5090 (hd 256, 4 kv heads, 16 layers of cache streaming from DRAM): one 8-row
// block (S = 1) streams best as 2 key-group warps x 16 keys, 2 stages (34 KB, 2 CTAs/SM: 1.66 TB/s
// at 128k); several row blocks (MTP verify) as one warp per row block, 16-key stages, 3 deep
// (1.58 TB/s at 128k vs 0.32 for the Triton kernel, which re-reads K/V per 2 heads)
static DecCfg pick_dec_cfg(int hd, int rows)
{
    DecCfg c;
    c.rg = (rows + 7) / 8;
    if (c.rg == 1) { c.kg = 2; c.t = 1; c.nst = 2; }
    else           { c.kg = 1; c.t = 1; c.nst = 3; }
    // EXL3_QATTN_DEC_CFG=kg,t,nst (experiments; must name a compiled instance)
    if (const char* e = getenv("EXL3_QATTN_DEC_CFG"))
        if (*e) sscanf(e, "%d,%d,%d", &c.kg, &c.t, &c.nst);
    return c;
}

template <int HD, int RG, int KG, int T, int NST>
static void* dec_kernel_ptr() { return (void*) qattn_decode_split_kernel<HD, RG, KG, T, NST>; }

typedef void* (*dec_ptr_fn)();

template <int HD>
static void* dec_lookup(const DecCfg& c)
{
    #define QD_CASE(RG_, KG_, T_, NST_) if (c.rg == RG_ && c.kg == KG_ && c.t == T_ && c.nst == NST_) return dec_kernel_ptr<HD, RG_, KG_, T_, NST_>();
    QD_CASE(1, 2, 1, 2) QD_CASE(1, 4, 1, 2) QD_CASE(1, 1, 1, 3)
    QD_CASE(2, 1, 1, 3) QD_CASE(2, 2, 1, 2)
    QD_CASE(3, 1, 1, 3) QD_CASE(3, 2, 1, 2)
    QD_CASE(4, 1, 1, 3) QD_CASE(4, 2, 1, 2)
    QD_CASE(5, 1, 1, 3)
    QD_CASE(6, 1, 1, 3)
    QD_CASE(7, 1, 1, 3)
    QD_CASE(8, 1, 1, 3)
    #undef QD_CASE
    return nullptr;
}

static int dec_smem(int hd, const DecCfg& c)
{
    int bk = 16 * c.kg * c.t;
    int stage = 2 * bk * hd + 2 * bk * (hd / 16);
    int smem = c.nst * stage;
    int merge = c.kg > 1 ? c.kg * c.rg * 8 * (hd + 2) * 4 : 0;
    return smem > merge ? smem : merge;
}

static int env_int(const char* name, int def)
{
    const char* s = getenv(name);
    return s && *s ? atoi(s) : def;
}

bool qattn_decode_supported(int head_dim, int n_q, int n_kv, int q_len)
{
    if (head_dim != 128 && head_dim != 256) return false;
    if (n_kv <= 0 || n_q % n_kv) return false;
    int rows = (n_q / n_kv) * q_len;
    return rows >= 1 && rows <= 64;
}

// Grid height (splits per kv head) and partial-buffer sizes (floats) for a slot
std::vector<int64_t> qattn_decode_geometry(int bsz, int q_len, int n_q, int n_kv, int head_dim, int device)
{
    TORCH_CHECK(qattn_decode_supported(head_dim, n_q, n_kv, q_len), "qattn_decode: unsupported shape");
    DecCfg c = pick_dec_cfg(head_dim, (n_q / n_kv) * q_len);
    int sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    void* kp = head_dim == 128 ? dec_lookup<128>(c) : dec_lookup<256>(c);
    int smem = dec_smem(head_dim, c);
    cudaFuncSetAttribute(kp, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int occ = 1;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kp, 32 * c.rg * c.kg, smem);
    occ = occ < 1 ? 1 : occ;
    int target = env_int("EXL3_QATTN_DEC_CTAS", occ * sms);
    int ctas_per_split = n_kv * bsz;
    int cap = (target + ctas_per_split - 1) / ctas_per_split;
    cap = cap < 1 ? 1 : (cap > 256 ? 256 : cap);
    int rp = c.rg * 8;
    int64_t n_o = (int64_t) bsz * n_kv * cap * rp * head_dim;
    int64_t n_ml = (int64_t) bsz * n_kv * cap * rp * 2;
    return {cap, n_o, n_ml};
}

void qattn_decode_gr
(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& part_o,
    const at::Tensor& part_ml,
    const at::Tensor& out,
    float sm_scale,
    bool causal,
    int cap,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK_DTYPE(k_scales, kHalf);
    TORCH_CHECK_DTYPE(v_scales, kHalf);
    TORCH_CHECK_DTYPE(part_o, kFloat);
    TORCH_CHECK_DTYPE(part_ml, kFloat);
    TORCH_CHECK(q.dim() == 4, "q must be [bsz, q_len, n_q, hd]");
    int bsz = q.size(0);
    int q_len = q.size(1);
    int n_q = q.size(2);
    int hd = q.size(3);
    int n_kv = (int) (k_scales.size(2) * 32 / hd);
    TORCH_CHECK(cache_k.size(2) * 4 == (int64_t) n_kv * hd, "qattn_decode: cache must be 8-bit");
    TORCH_CHECK(cache_v.size(2) * 4 == (int64_t) n_kv * hd, "qattn_decode: cache must be 8-bit");
    TORCH_CHECK(qattn_decode_supported(hd, n_q, n_kv, q_len), "qattn_decode: unsupported shape");
    TORCH_CHECK(q.is_contiguous() && out.is_contiguous(), "qattn_decode: q/out must be contiguous");

    DecCfg c = pick_dec_cfg(hd, (n_q / n_kv) * q_len);
    int bk = 16 * c.kg * c.t;
    int rp = c.rg * 8;
    TORCH_CHECK(part_o.numel() >= (int64_t) bsz * n_kv * cap * rp * hd, "qattn_decode: part_o too small");
    TORCH_CHECK(part_ml.numel() >= (int64_t) bsz * n_kv * cap * rp * 2, "qattn_decode: part_ml too small");

    void* kp = hd == 128 ? dec_lookup<128>(c) : dec_lookup<256>(c);
    TORCH_CHECK(kp, "qattn_decode: no kernel instance");
    int smem = dec_smem(hd, c);
    cudaFuncSetAttribute(kp, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);

    const half* q_ptr = (const half*) q.data_ptr();
    const uint8_t* kc_ptr = (const uint8_t*) cache_k.data_ptr();
    const uint8_t* vc_ptr = (const uint8_t*) cache_v.data_ptr();
    const half* ks_ptr = (const half*) k_scales.data_ptr();
    const half* vs_ptr = (const half*) v_scales.data_ptr();
    const int* bt_ptr = (const int*) block_table.data_ptr();
    const int* sl_ptr = (const int*) cache_seqlens.data_ptr();
    float* po_ptr = (float*) part_o.data_ptr();
    float* pml_ptr = (float*) part_ml.data_ptr();
    half* out_ptr = (half*) out.data_ptr();
    int pages_per_seq = block_table.size(1);
    int min_keys = env_int("EXL3_QATTN_DEC_MINKEYS", 128);
    float scale_log2 = sm_scale * 1.4426950408889634f;
    int causal_i = causal ? 1 : 0;

    int rows = (n_q / n_kv) * q_len;
    if (env_int("EXL3_QATTN_DEC_REF", 0))
    {
        void* kr = hd == 128 ? (void*) qattn_decode_ref_kernel<128> : (void*) qattn_decode_ref_kernel<256>;
        void* rargs[] =
        {
            &q_ptr, &kc_ptr, &vc_ptr, &ks_ptr, &vs_ptr, &bt_ptr, &sl_ptr, &out_ptr,
            &pages_per_seq, &q_len, &n_q, &n_kv, &sm_scale, &causal_i
        };
        cuda_check(cudaLaunchKernel(kr, dim3(rows, n_kv, bsz), dim3(hd), rargs, 0, stream));
        if (graph)
        {
            // same site sequence as split + combine: block table, seqlens, pages, seqlens
            graph->record_param(kr, GP_attn_block_table, 5);
            graph->record_param(kr, GP_attn_seqlens, 6);
            graph->record_param(kr, GP_attn_num_pages, 8, 4);
            graph->record_param(kr, GP_attn_seqlens, 6);
            graph->record_param(kr, GP_end, 0);
        }
        cuda_check(cudaPeekAtLastError());
        return;
    }

    void* args[] =
    {
        &q_ptr, &kc_ptr, &vc_ptr, &ks_ptr, &vs_ptr, &bt_ptr, &sl_ptr, &po_ptr, &pml_ptr,
        &pages_per_seq, &q_len, &n_q, &n_kv, &cap, &min_keys, &scale_log2, &causal_i
    };
    dim3 grid(cap, n_kv, bsz);
    cuda_check(cudaLaunchKernel(kp, grid, dim3(32 * c.rg * c.kg), args, smem, stream));
    if (graph)
    {
        graph->record_param(kp, GP_attn_block_table, 5);
        graph->record_param(kp, GP_attn_seqlens, 6);
        graph->record_param(kp, GP_attn_num_pages, 9, 4);
        graph->record_param(kp, GP_end, 0);
    }

    void* kc = hd == 128 ? (void*) qattn_decode_combine_kernel<128> : (void*) qattn_decode_combine_kernel<256>;
    void* cargs[] =
    {
        &po_ptr, &pml_ptr, &out_ptr, &sl_ptr, &q_len, &n_q, &n_kv, &cap, &min_keys, &bk, &rp
    };
    cuda_check(cudaLaunchKernel(kc, dim3(rows, n_kv, bsz), dim3(256), cargs, 0, stream));
    if (graph)
    {
        graph->record_param(kc, GP_attn_seqlens, 3);
        graph->record_param(kc, GP_end, 0);
    }
    cuda_check(cudaPeekAtLastError());
}

}  // namespace qattn

void qattn_decode
(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& part_o,
    const at::Tensor& part_ml,
    const at::Tensor& out,
    float sm_scale,
    bool causal,
    int cap
)
{
    qattn::qattn_decode_gr(q, cache_k, cache_v, k_scales, v_scales, block_table, cache_seqlens,
                           part_o, part_ml, out, sm_scale, causal, cap, nullptr);
}

std::vector<int64_t> qattn_decode_geometry(int bsz, int q_len, int n_q, int n_kv, int head_dim, int device)
{
    return qattn::qattn_decode_geometry(bsz, q_len, n_q, n_kv, head_dim, device);
}

bool qattn_decode_supported(int head_dim, int n_q, int n_kv, int q_len)
{
    return qattn::qattn_decode_supported(head_dim, n_q, n_kv, q_len);
}
