#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "compat.cuh"
#include "graph.cuh"
#include "gdn.cuh"

using bfloat16 = __nv_bfloat16;

/*
Recurrent-state replay for speculative decoding (GDN, KDA and Mamba2 layers sharing GDNLayerState).

The legacy verify (save_history) writes the full fp32 state after every verified token into history slots,
and the rollback copies the state of the accepted position back to slot 0. With replay:

- record (verify): the state is read once and carried in registers across the window's tokens; nothing is
  written back. The per-token inputs of the update (raw post-conv k and v, the log decay g and beta) are
  copied into a small per-slot replay buffer (~21 KB per token per layer for Qwen3.5-style GDN).
- replay (commit, from GDNState.rewind once the accepted length is known): the recorded inputs of the
  accepted tokens are applied to the slot's state in place, in one batched launch over all layers.

Both run the exact arithmetic of the legacy kernels in gdn.cu (same expressions, same per-column
summation order, same SUBK partial-sum split; the column split across CTAs does not enter the per-column
math), so the replayed state is bit-identical to the state the history path stores for that position,
and the verify outputs are bit-identical to the history kernel's.

Replay buffer: uint8 [num_slots, rows, row_bytes], one row per verified token:
    [qkv_dim bf16 (only the k and v sections are written)] [g_dim fp32] [num_v_heads bf16 beta], each
    section padded to 16 bytes. g_dim = num_v_heads, or num_v_heads * k_head_dim for KDA's per-channel decay.
*/

struct GdnReplayRow
{
    int g_off;
    int beta_off;
    int row_bytes;
};

__host__ __device__ __forceinline__ int gdn_replay_a16(int x) { return (x + 15) & ~15; }

__host__ __device__ __forceinline__ GdnReplayRow gdn_replay_row(int qkv_dim, int g_dim, int nv)
{
    GdnReplayRow r;
    r.g_off = gdn_replay_a16(qkv_dim * 2);
    r.beta_off = r.g_off + gdn_replay_a16(g_dim * 4);
    r.row_bytes = r.beta_off + gdn_replay_a16(nv * 2);
    return r;
}

int gdn_replay_row_bytes(int qkv_dim, int g_dim, int num_v_heads)
{
    return gdn_replay_row(qkv_dim, g_dim, num_v_heads).row_bytes;
}

#define SUBK GDN_SUBK

/*
128x128 heads (GDN / KDA), same arithmetic as cuda_recurrent_gated_delta_rule_kernel_128.
REPLAY = false: record. Inputs from mixed_qkv/g/beta (rows of this batch item), outputs to core_attn_out,
                inputs copied to rp, state read only.
REPLAY = true:  inputs from rp, state updated in place, no outputs.

The window is processed in chunks of up to RR_TCH tokens. Everything that does not depend on the state is
done for the whole chunk up front: the chunk's inputs are loaded together (one memory latency instead of
one per token), the q/k L2 norms of up to SUBK tokens are reduced in parallel (token c on thread row
bt = c % SUBK, the legacy reduction tree), and the outputs are reduced after the chunk. The serial part
per token is then the state dot product and update, with one barrier (sh_dot1 is double-buffered and each
token has its own sh_dot2 rows).
*/
#define RR_TCH 8

template <bool REPLAY, int V_SPLIT, bool CHANNELWISE>
__device__ __forceinline__ void gdn_rr_body_128
(
    const bfloat16* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const bfloat16* __restrict__ beta,
    float* __restrict__ state,                  // this slot's state [num_v_heads, 128, 128]
    bfloat16* __restrict__ core_attn_out,
    uint8_t* __restrict__ rp,                   // this slot's replay rows
    const int seqlen,
    const int num_k_heads,
    const int num_v_heads,
    const float scale
)
{
    constexpr int HEAD_DIM = 128;
    constexpr int V_CHUNK_DIM = HEAD_DIM / V_SPLIT;
    constexpr int BTS = HEAD_DIM / SUBK;
    constexpr size_t HEAD_STATE_SIZE = HEAD_DIM * HEAD_DIM;

    const int group = num_v_heads / num_k_heads;
    const int qkv_dim = 2 * num_k_heads * HEAD_DIM + num_v_heads * HEAD_DIM;
    const int g_dim = num_v_heads * (CHANNELWISE ? HEAD_DIM : 1);
    const GdnReplayRow L = gdn_replay_row(qkv_dim, g_dim, num_v_heads);

    int t = threadIdx.x;
    int bt = threadIdx.y;
    int lane = t % 32;
    int warp = t / 32;
    int head = blockIdx.y;
    int k_head = head / group;
    int v_chunk = blockIdx.z;
    int v_start = v_chunk * V_CHUNK_DIM;

    __shared__ float sh_red[SUBK][2][HEAD_DIM / 32];
    __shared__ float sh_k[RR_TCH][HEAD_DIM];
    __shared__ float sh_q[REPLAY ? 1 : RR_TCH][HEAD_DIM];
    __shared__ float sh_g[CHANNELWISE ? RR_TCH : 1][HEAD_DIM];
    __shared__ float sh_dot1[2][SUBK][HEAD_DIM];
    __shared__ float sh_dot2[REPLAY ? 1 : RR_TCH][SUBK][HEAD_DIM];

    const int q_off = k_head * HEAD_DIM;
    const int k_off = (num_k_heads + k_head) * HEAD_DIM;
    const int v_off = 2 * num_k_heads * HEAD_DIM + head * HEAD_DIM + v_start;

    // This thread's state column slice: rows bt * BTS .. + BTS, column v_start + t
    float* gl_rs = state + head * HEAD_STATE_SIZE + v_start + t + bt * BTS * HEAD_DIM;
    float st[BTS];
    if (t < V_CHUNK_DIM)
    {
        #pragma unroll
        for (int i = 0; i < BTS; ++i) st[i] = gl_rs[i * HEAD_DIM];
    }

    for (int s0 = 0; s0 < seqlen; s0 += RR_TCH)
    {
        const int n = min(RR_TCH, seqlen - s0);

        // Per-token scalars and this thread's v, for the whole chunk
        float vv[RR_TCH], g_h[RR_TCH], beta_h[RR_TCH];
        #pragma unroll
        for (int c = 0; c < RR_TCH; ++c)
        {
            if (c < n && t < V_CHUNK_DIM)
            {
                uint8_t* row = rp + (size_t) (s0 + c) * L.row_bytes;
                const bfloat16* in_qkv;
                const float* in_g;
                const bfloat16* in_beta;
                if constexpr (REPLAY)
                {
                    in_qkv = (const bfloat16*) row;
                    in_g = (const float*) (row + L.g_off);
                    in_beta = (const bfloat16*) (row + L.beta_off);
                }
                else
                {
                    in_qkv = mixed_qkv + (size_t) (s0 + c) * qkv_dim;
                    in_g = g + (size_t) (s0 + c) * g_dim;
                    in_beta = beta + (size_t) (s0 + c) * num_v_heads;
                }
                bfloat16 v_raw = in_qkv[v_off + t];
                bfloat16 b_raw = in_beta[head];
                vv[c] = __bfloat162float(v_raw);
                g_h[c] = CHANNELWISE ? 1.0f : __expf(in_g[head]);
                beta_h[c] = __bfloat162float(b_raw);
                if constexpr (!REPLAY)
                {
                    if (bt == 0)
                    {
                        ((bfloat16*) row)[v_off + t] = v_raw;
                        if (v_chunk == 0 && t == 0)
                        {
                            if constexpr (!CHANNELWISE) ((float*) (row + L.g_off))[head] = in_g[head];
                            ((bfloat16*) (row + L.beta_off))[head] = b_raw;
                        }
                    }
                }
            }
        }

        // q/k L2 norms (and KDA's per-channel decay), token c on thread row c % SUBK
        for (int c0 = 0; c0 < n; c0 += SUBK)
        {
            const int c = c0 + bt;
            const bool active = c < n;      // uniform per warp
            float q = 0.0f, k = 0.0f;
            if (active)
            {
                uint8_t* row = rp + (size_t) (s0 + c) * L.row_bytes;
                const bfloat16* in_qkv = REPLAY ? (const bfloat16*) row : mixed_qkv + (size_t) (s0 + c) * qkv_dim;
                bfloat16 k_raw = in_qkv[k_off + t];
                if constexpr (!REPLAY) q = __bfloat162float(in_qkv[q_off + t]);
                k = __bfloat162float(k_raw);
                if constexpr (CHANNELWISE)
                {
                    const float* in_g = REPLAY ? (const float*) (row + L.g_off) : g + (size_t) (s0 + c) * g_dim;
                    float g_c = in_g[head * HEAD_DIM + t];
                    sh_g[c][t] = __expf(g_c);
                    if constexpr (!REPLAY)
                        if (v_chunk == 0) ((float*) (row + L.g_off))[head * HEAD_DIM + t] = g_c;
                }
                if constexpr (!REPLAY)
                    if (v_chunk == 0 && head % group == 0) ((bfloat16*) row)[k_off + t] = k_raw;

                float sumq = q * q;
                float sumk = k * k;
                #pragma unroll
                for(int offset = 16; offset > 0; offset /= 2)
                {
                    sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                    sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
                }
                if (lane == 0)
                {
                    sh_red[bt][0][warp] = sumq;
                    sh_red[bt][1][warp] = sumk;
                }
            }
            __syncthreads();
            if (active)
            {
                float sumq = lane < HEAD_DIM / 32 ? sh_red[bt][0][lane] : 0.0f;
                float sumk = lane < HEAD_DIM / 32 ? sh_red[bt][1][lane] : 0.0f;
                #pragma unroll
                for(int offset = 16; offset > 0; offset /= 2)
                {
                    sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                    sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
                }
                q = q * rsqrtf(sumq + 1e-6f);
                k = k * rsqrtf(sumk + 1e-6f);
                sh_k[c][t] = k;
                if constexpr (!REPLAY) sh_q[c][t] = q;
            }
            __syncthreads();
        }

        // Serial part: state dot product and update, one barrier per token
        #pragma unroll
        for (int c = 0; c < RR_TCH; ++c)
        {
            if (c >= n) break;
            const float* sh_k_rd = sh_k[c] + bt * BTS;
            const float* sh_g_rd = sh_g[CHANNELWISE ? c : 0] + (CHANNELWISE ? bt * BTS : 0);
            float* dot1_buf = &sh_dot1[c & 1][0][0];

            if (t < V_CHUNK_DIM)
            {
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < BTS; ++i)
                {
                    if constexpr (CHANNELWISE)
                        sum = sum + sh_k_rd[i] * sh_g_rd[i] * st[i];
                    else
                        sum = sum + sh_k_rd[i] * st[i];
                }
                dot1_buf[bt * HEAD_DIM + t] = sum;
            }
            __syncthreads();

            if (t < V_CHUNK_DIM)
            {
                float dot1 = 0.0f;
                #pragma unroll
                for (int s = 0; s < SUBK; ++s) dot1 += dot1_buf[s * HEAD_DIM + t];
                float v = vv[c] - dot1 * g_h[c];
                float v_out = 0.0f;
                const float* sh_q_rd = sh_q[REPLAY ? 0 : c] + bt * BTS;

                #pragma unroll
                for (int i = 0; i < BTS; ++i)
                {
                    float state = st[i];
                    state = state * (CHANNELWISE ? sh_g_rd[i] : g_h[c]) + sh_k_rd[i] * v * beta_h[c];
                    st[i] = state;
                    if constexpr (!REPLAY)
                        v_out = v_out + sh_q_rd[i] * state;
                }
                if constexpr (!REPLAY)
                    sh_dot2[c][bt][t] = v_out;
            }
        }
        __syncthreads();

        // Outputs of the chunk, token c on thread row c % SUBK
        if constexpr (!REPLAY)
        {
            if (t < V_CHUNK_DIM)
            {
                for (int c = bt; c < n; c += SUBK)
                {
                    float v_out = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < SUBK; ++s) v_out += sh_dot2[c][s][t];
                    bfloat16* out = core_attn_out + (size_t) (s0 + c) * num_v_heads * HEAD_DIM + head * HEAD_DIM + v_start;
                    out[t] = __float2bfloat16_rz(v_out * scale);
                }
            }
            // sh_dot2 / sh_k / sh_q are rewritten by the next chunk
            if (s0 + RR_TCH < seqlen) __syncthreads();
        }
    }

    if constexpr (REPLAY)
    {
        if (t < V_CHUNK_DIM)
        {
            #pragma unroll
            for (int i = 0; i < BTS; ++i) gl_rs[i * HEAD_DIM] = st[i];
        }
    }
}

/*
Generic head dims (and Mamba2), mirrors cuda_recurrent_gated_delta_rule_kernel. The state slice of a thread is
k_head_dim / SUBK rows, held in a register array sized for MAX_HEAD_DIM (loops unrolled with a guard so the
array stays in registers; the summation order is the legacy kernel's)
*/
template <int MAX_HEAD_DIM, bool REPLAY, int V_SPLIT, bool MAMBA2>
__device__ __forceinline__ void gdn_rr_body
(
    const bfloat16* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const bfloat16* __restrict__ beta,
    float* __restrict__ state,                  // this slot's state [num_v_heads, k_head_dim, v_head_dim]
    bfloat16* __restrict__ core_attn_out,
    uint8_t* __restrict__ rp,
    const int seqlen,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale,
    const float* __restrict__ D
)
{
    constexpr int MAX_ST = MAX_HEAD_DIM / SUBK;
    constexpr int MAX_I = MAX_HEAD_DIM / 8 / SUBK;

    const int group = num_v_heads / num_k_heads;
    const int qkv_dim = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim;
    const int g_dim = num_v_heads;
    const GdnReplayRow L = gdn_replay_row(qkv_dim, g_dim, num_v_heads);

    int t = threadIdx.x;
    int bt = threadIdx.y;
    int bts = k_head_dim / SUBK;
    int n_i = k_head_dim / 8 / SUBK;
    int lane = t % 32;
    int warp = t / 32;
    int head = blockIdx.y;
    int k_head = head / group;
    int v_chunk = blockIdx.z;
    int v_chunk_dim = v_head_dim / V_SPLIT;
    int v_start = v_chunk * v_chunk_dim;

    __shared__ float sh_red[2][MAX_HEAD_DIM / 32];
    __shared__ float sh_k[MAX_HEAD_DIM];
    __shared__ float sh_q[MAX_HEAD_DIM];
    __shared__ float sh_dot1[SUBK][MAX_HEAD_DIM];
    __shared__ float sh_dot2[REPLAY ? 1 : SUBK][MAX_HEAD_DIM];

    int q_off, k_off, v_off;
    if constexpr (MAMBA2)
    {
        v_off = head * v_head_dim + v_start;
        k_off = num_v_heads * v_head_dim + k_head * k_head_dim;
        q_off = num_v_heads * v_head_dim + num_k_heads * k_head_dim + k_head * k_head_dim;
    }
    else
    {
        q_off = k_head * k_head_dim;
        k_off = (num_k_heads + k_head) * k_head_dim;
        v_off = (2 * num_k_heads * k_head_dim) + head * v_head_dim + v_start;
    }

    float* gl_rs = state + (size_t) head * (k_head_dim * v_head_dim) + v_start + t + bt * bts * v_head_dim;
    float st[MAX_ST];
    if (t < v_chunk_dim)
    {
        #pragma unroll
        for (int i = 0; i < MAX_I; ++i)
        {
            if (i < n_i)
            {
                #pragma unroll
                for (int j = 0; j < 8; ++j) st[i * 8 + j] = gl_rs[(i * 8 + j) * v_head_dim];
            }
        }
    }

    for (int s = 0; s < seqlen; ++s)
    {
        uint8_t* row = rp + (size_t) s * L.row_bytes;
        const bfloat16* in_qkv;
        const float* in_g;
        const bfloat16* in_beta;
        if constexpr (REPLAY)
        {
            in_qkv = (const bfloat16*) row;
            in_g = (const float*) (row + L.g_off);
            in_beta = (const bfloat16*) (row + L.beta_off);
        }
        else
        {
            in_qkv = mixed_qkv + (size_t) s * qkv_dim;
            in_g = g + (size_t) s * g_dim;
            in_beta = beta + (size_t) s * num_v_heads;
        }

        if constexpr (!REPLAY)
        {
            if (bt == 0)
            {
                bfloat16* r_qkv = (bfloat16*) row;
                if (t < k_head_dim && v_chunk == 0 && head % group == 0) r_qkv[k_off + t] = in_qkv[k_off + t];
                if (t < v_chunk_dim) r_qkv[v_off + t] = in_qkv[v_off + t];
                if (t == 0 && v_chunk == 0)
                {
                    ((float*) (row + L.g_off))[head] = in_g[head];
                    ((bfloat16*) (row + L.beta_off))[head] = in_beta[head];
                }
            }
        }

        float q, k;
        if (t < k_head_dim && bt == 0)
        {
            q = REPLAY ? 0.0f : __bfloat162float(in_qkv[q_off + t]);
            k = __bfloat162float(in_qkv[k_off + t]);

            if constexpr (MAMBA2)
            {
                sh_k[t] = k;
                sh_q[t] = q;
            }
            else
            {
                float sumq = q * q;
                float sumk = k * k;
                #pragma unroll
                for(int offset = 16; offset > 0; offset /= 2)
                {
                    sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                    sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
                }
                if (lane == 0)
                {
                    sh_red[0][warp] = sumq;
                    sh_red[1][warp] = sumk;
                }
            }
        }

        if constexpr (!MAMBA2)
        {
            __syncthreads();

            if (t < k_head_dim && bt == 0)
            {
                float sumq = lane < k_head_dim / 32 ? sh_red[0][lane] : 0.0f;
                float sumk = lane < k_head_dim / 32 ? sh_red[1][lane] : 0.0f;
                #pragma unroll
                for(int offset = 16; offset > 0; offset /= 2)
                {
                    sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                    sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
                }

                q = q * rsqrtf(sumq + 1e-6f);
                k = k * rsqrtf(sumk + 1e-6f);

                sh_k[t] = k;
                sh_q[t] = q;
            }
        }

        __syncthreads();

        const float* sh_k_rd = sh_k + bt * bts;
        const float* sh_q_rd = sh_q + bt * bts;

        if constexpr (!MAMBA2)
        {
            if (t < v_chunk_dim)
            {
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < MAX_I; ++i)
                {
                    if (i < n_i)
                    {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            sum = sum + sh_k_rd[i * 8 + j] * st[i * 8 + j];
                    }
                }
                sh_dot1[bt][t] = sum;
            }
            __syncthreads();
        }

        if (t < v_chunk_dim)
        {
            float g_h = __expf(in_g[head]);
            float beta_h = __bfloat162float(in_beta[head]);

            float v = __bfloat162float(in_qkv[v_off + t]);
            if constexpr (!MAMBA2)
            {
                float dot1 = 0.0f;
                #pragma unroll
                for (int s = 0; s < SUBK; ++s) dot1 += sh_dot1[s][t];
                v -= dot1 * g_h;
            }

            float v_out = 0.0f;
            #pragma unroll
            for (int i = 0; i < MAX_I; ++i)
            {
                if (i < n_i)
                {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                    {
                        float state = st[i * 8 + j];
                        state = state * g_h + sh_k_rd[i * 8 + j] * v * beta_h;
                        st[i * 8 + j] = state;
                        if constexpr (!REPLAY)
                            v_out = v_out + sh_q_rd[i * 8 + j] * state;
                    }
                }
            }
            if constexpr (!REPLAY)
                sh_dot2[bt][t] = v_out;
        }

        if constexpr (!REPLAY)
        {
            __syncthreads();

            if (t < v_chunk_dim && bt == 0)
            {
                float v_out = 0.0f;
                #pragma unroll
                for (int s = 0; s < SUBK; ++s) v_out += sh_dot2[s][t];

                bfloat16* out = core_attn_out + (size_t) s * num_v_heads * v_head_dim + head * v_head_dim + v_start;
                if constexpr (MAMBA2)
                    out[t] = __float2bfloat16_rz(v_out + D[head] * __bfloat162float(in_qkv[v_off + t]));
                else
                    out[t] = __float2bfloat16_rz(v_out * scale);
            }
        }
        else
        {
            // The Mamba2 replay has a single barrier per token, between the sh_k writes and the
            // update's reads; the next token's sh_k writes must not overtake them
            if constexpr (MAMBA2) __syncthreads();
        }
    }

    if constexpr (REPLAY)
    {
        if (t < v_chunk_dim)
        {
            #pragma unroll
            for (int i = 0; i < MAX_I; ++i)
            {
                if (i < n_i)
                {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) gl_rs[(i * 8 + j) * v_head_dim] = st[i * 8 + j];
                }
            }
        }
    }
}

// Record kernels: the legacy kernels' argument list (recurrent_state = param 3, slots = param 12) plus the
// replay buffer (param 15) and its row count per slot
template <int V_SPLIT, bool CHANNELWISE>
__global__ __launch_bounds__(128 * SUBK)
void gdn_record_kernel_128
(
    const bfloat16* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const bfloat16* __restrict__ beta,
    float* __restrict__ recurrent_state,
    bfloat16* __restrict__ core_attn_out,
    const int bsz,
    const int seqlen,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale,
    const int* __restrict__ slots,
    const int history_stride,
    const float* __restrict__ D,
    uint8_t* __restrict__ replay,
    const int replay_rows
)
{
    constexpr int HEAD_DIM = 128;
    const int qkv_dim = 2 * num_k_heads * HEAD_DIM + num_v_heads * HEAD_DIM;
    const int g_dim = num_v_heads * (CHANNELWISE ? HEAD_DIM : 1);
    const size_t state_size = (size_t) num_v_heads * HEAD_DIM * HEAD_DIM;
    const GdnReplayRow L = gdn_replay_row(qkv_dim, g_dim, num_v_heads);

    int bi = blockIdx.x;
    int state_slot = slots ? slots[bi] : bi;
    gdn_rr_body_128<false, V_SPLIT, CHANNELWISE>
    (
        mixed_qkv + (size_t) bi * seqlen * qkv_dim,
        g + (size_t) bi * seqlen * g_dim,
        beta + (size_t) bi * seqlen * num_v_heads,
        recurrent_state + (size_t) state_slot * history_stride * state_size,
        core_attn_out + (size_t) bi * seqlen * num_v_heads * HEAD_DIM,
        replay + (size_t) state_slot * replay_rows * L.row_bytes,
        seqlen, num_k_heads, num_v_heads, scale
    );
}

template <int MAX_HEAD_DIM, int V_SPLIT, bool MAMBA2>
__global__ __launch_bounds__(MAX_HEAD_DIM * SUBK)
void gdn_record_kernel
(
    const bfloat16* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const bfloat16* __restrict__ beta,
    float* __restrict__ recurrent_state,
    bfloat16* __restrict__ core_attn_out,
    const int bsz,
    const int seqlen,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale,
    const int* __restrict__ slots,
    const int history_stride,
    const float* __restrict__ D,
    uint8_t* __restrict__ replay,
    const int replay_rows
)
{
    const int qkv_dim = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim;
    const size_t state_size = (size_t) num_v_heads * k_head_dim * v_head_dim;
    const GdnReplayRow L = gdn_replay_row(qkv_dim, num_v_heads, num_v_heads);

    int bi = blockIdx.x;
    int state_slot = slots ? slots[bi] : bi;
    gdn_rr_body<MAX_HEAD_DIM, false, V_SPLIT, MAMBA2>
    (
        mixed_qkv + (size_t) bi * seqlen * qkv_dim,
        g + (size_t) bi * seqlen * num_v_heads,
        beta + (size_t) bi * seqlen * num_v_heads,
        recurrent_state + (size_t) state_slot * history_stride * state_size,
        core_attn_out + (size_t) bi * seqlen * num_v_heads * v_head_dim,
        replay + (size_t) state_slot * replay_rows * L.row_bytes,
        seqlen, num_k_heads, num_v_heads, k_head_dim, v_head_dim, scale, D
    );
}

void cuda_recurrent_record_gr
(
    const at::Tensor& mixed_qkv,
    const at::Tensor& g,
    const at::Tensor& beta,
    const float* D,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const int* slots_ptr,
    const at::Tensor& replay,
    int kind,
    Graph* graph
)
{
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    int bsz = mixed_qkv.size(0);
    int seqlen = mixed_qkv.size(1);
    bool channelwise = kind == GDN_REPLAY_KDA;
    bool mamba2 = kind == GDN_REPLAY_MAMBA2;
    int qkv_dim = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim;
    int g_dim = num_v_heads * (channelwise ? k_head_dim : 1);

    TORCH_CHECK_DTYPE(replay, kByte);
    TORCH_CHECK(replay.is_contiguous() && replay.dim() == 3, "replay must be a contiguous uint8 [num_slots, rows, row_bytes] tensor");
    TORCH_CHECK(replay.device() == mixed_qkv.device(), "replay must be on the same device as mixed_qkv");
    TORCH_CHECK(replay.size(0) >= recurrent_state.size(0), "replay buffer has fewer slots than the recurrent state");
    TORCH_CHECK(replay.size(1) >= seqlen, "replay buffer has fewer rows than the verify window");
    TORCH_CHECK(replay.size(2) == gdn_replay_row(qkv_dim, g_dim, num_v_heads).row_bytes, "replay buffer row size mismatch");
    TORCH_CHECK(slots_ptr || recurrent_state.size(0) >= bsz, "recurrent_state too small for batch without slots");

    int replay_rows = replay.size(1);
    int history_stride = recurrent_state.size(1);
    float scale = mamba2 ? 1.0f : 1.0f / sqrtf(k_head_dim);
    int v_split = (!mamba2 && bsz == 1 && k_head_dim <= 128 && v_head_dim == 128 && num_v_heads <= 64) ? 4 : 1;
    if (!mamba2 && k_head_dim == 128 && v_head_dim == 128)
    {
        // The 128x128 kernel holds its state slice in registers (~120 regs at 512 threads, one CTA per
        // SM): split the v columns across CTAs only while the grid still fits in a single wave
        int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        v_split = 1;
        for (int vs = 4; vs > 1; vs /= 2)
            if (bsz * num_v_heads * vs <= sms) { v_split = vs; break; }
    }

    dim3 blocks(bsz, num_v_heads, v_split);
    dim3 threads(MAX(k_head_dim, v_head_dim / v_split), SUBK);

    #define KERNEL_ARGS                         \
        (const bfloat16*) mixed_qkv.data_ptr(), \
        (const float*) g.data_ptr(),            \
        (const bfloat16*) beta.data_ptr(),      \
        (float*) recurrent_state.data_ptr(),    \
        (bfloat16*) core_attn_out.data_ptr(),   \
        bsz,                                    \
        seqlen,                                 \
        num_k_heads,                            \
        num_v_heads,                            \
        k_head_dim,                             \
        v_head_dim,                             \
        scale,                                  \
        slots_ptr,                              \
        history_stride,                         \
        D,                                      \
        (uint8_t*) replay.data_ptr(),           \
        replay_rows

    // recurrent_state is kernel param 3, slots param 12 and the replay buffer param 15, patched when
    // running in a graph
    #define LAUNCH_REC(...)                                                               \
    {                                                                                     \
        __VA_ARGS__<<<blocks, threads, 0, stream>>>(KERNEL_ARGS);                         \
        if (graph)                                                                        \
        {                                                                                 \
            graph->record_param((void*) &__VA_ARGS__, GP_gdn_rule_state, 3);              \
            graph->record_param((void*) &__VA_ARGS__, GP_gdn_rule_slots, 12);             \
            graph->record_param((void*) &__VA_ARGS__, GP_gdn_rule_replay, 15);            \
            graph->record_param((void*) &__VA_ARGS__, GP_end, 0);                         \
        }                                                                                 \
    }

    if (mamba2)
    {
        if (threads.x <= 128)      LAUNCH_REC(gdn_record_kernel<128, 1, true>)
        else if (threads.x <= 256) LAUNCH_REC(gdn_record_kernel<256, 1, true>)
        else TORCH_CHECK(false, "Max head dim exceeded");
    }
    else if (channelwise)
    {
        TORCH_CHECK(k_head_dim == 128 && v_head_dim == 128, "channelwise decay (KDA) requires 128x128 head dims");
        if (v_split == 4) LAUNCH_REC(gdn_record_kernel_128<4, true>)
        else if (v_split == 2) LAUNCH_REC(gdn_record_kernel_128<2, true>)
        else              LAUNCH_REC(gdn_record_kernel_128<1, true>)
    }
    else if (k_head_dim == 128 && v_head_dim == 128)
    {
        if (v_split == 4) LAUNCH_REC(gdn_record_kernel_128<4, false>)
        else if (v_split == 2) LAUNCH_REC(gdn_record_kernel_128<2, false>)
        else              LAUNCH_REC(gdn_record_kernel_128<1, false>)
    }
    else if (threads.x <= 128)
    {
        if (v_split == 4) LAUNCH_REC(gdn_record_kernel<128, 4, false>)
        else              LAUNCH_REC(gdn_record_kernel<128, 1, false>)
    }
    else if (threads.x <= 256)
                          LAUNCH_REC(gdn_record_kernel<256, 1, false>)
    else TORCH_CHECK(false, "Max head dim exceeded");

    #undef LAUNCH_REC
    #undef KERNEL_ARGS

    cuda_check(cudaPeekAtLastError());
}

// Batched replay (commit): one CTA row per (layer job, v-head), all of a slot's layers in one launch

#define REPLAY_MAX_JOBS 64

struct StateReplayJobBatch { StateReplayJob jobs[REPLAY_MAX_JOBS]; int num_jobs; };

template <bool CHANNELWISE>
__global__ __launch_bounds__(128 * SUBK)
void gdn_replay_kernel_128(StateReplayJobBatch batch, int num_k_heads, int num_v_heads)
{
    StateReplayJob j = batch.jobs[blockIdx.x];
    if (j.n <= 0) return;
    gdn_rr_body_128<true, 1, CHANNELWISE>
    (
        nullptr, nullptr, nullptr, (float*) j.state, nullptr, (uint8_t*) j.replay,
        j.n, num_k_heads, num_v_heads, 0.0f
    );
}

template <int MAX_HEAD_DIM, bool MAMBA2>
__global__ __launch_bounds__(MAX_HEAD_DIM * SUBK)
void gdn_replay_kernel(StateReplayJobBatch batch, int num_k_heads, int num_v_heads, int k_head_dim, int v_head_dim)
{
    StateReplayJob j = batch.jobs[blockIdx.x];
    if (j.n <= 0) return;
    gdn_rr_body<MAX_HEAD_DIM, true, 1, MAMBA2>
    (
        nullptr, nullptr, nullptr, (float*) j.state, nullptr, (uint8_t*) j.replay,
        j.n, num_k_heads, num_v_heads, k_head_dim, v_head_dim, 0.0f, nullptr
    );
}

void batched_state_replay
(
    std::vector<StateReplayJob> const& jobs,
    int device_index,
    int kind,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim
)
{
    if (jobs.empty()) return;
    c10::cuda::CUDAGuard device_guard((c10::DeviceIndex) device_index);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(num_k_heads > 0 && num_v_heads % num_k_heads == 0, "batched_state_replay: bad head counts");
    TORCH_CHECK(k_head_dim >= 32 && k_head_dim % (8 * SUBK) == 0, "batched_state_replay: k_head_dim must be a multiple of 32");
    TORCH_CHECK(MAX(k_head_dim, v_head_dim) <= 256, "batched_state_replay: max head dim exceeded");
    bool channelwise = kind == GDN_REPLAY_KDA;
    bool mamba2 = kind == GDN_REPLAY_MAMBA2;
    dim3 threads(MAX(k_head_dim, v_head_dim), SUBK);

    for (size_t base = 0; base < jobs.size(); base += REPLAY_MAX_JOBS)
    {
        int n = (int) MIN(jobs.size() - base, (size_t) REPLAY_MAX_JOBS);
        StateReplayJobBatch batch;
        batch.num_jobs = n;
        for (int i = 0; i < n; ++i) batch.jobs[i] = jobs[base + i];
        dim3 blocks(n, num_v_heads, 1);

        if (mamba2)
        {
            if (threads.x <= 128) gdn_replay_kernel<128, true><<<blocks, threads, 0, stream>>>(batch, num_k_heads, num_v_heads, k_head_dim, v_head_dim);
            else                  gdn_replay_kernel<256, true><<<blocks, threads, 0, stream>>>(batch, num_k_heads, num_v_heads, k_head_dim, v_head_dim);
        }
        else if (channelwise)
        {
            TORCH_CHECK(k_head_dim == 128 && v_head_dim == 128, "batched_state_replay: KDA requires 128x128 head dims");
            gdn_replay_kernel_128<true><<<blocks, threads, 0, stream>>>(batch, num_k_heads, num_v_heads);
        }
        else if (k_head_dim == 128 && v_head_dim == 128)
            gdn_replay_kernel_128<false><<<blocks, threads, 0, stream>>>(batch, num_k_heads, num_v_heads);
        else if (threads.x <= 128)
            gdn_replay_kernel<128, false><<<blocks, threads, 0, stream>>>(batch, num_k_heads, num_v_heads, k_head_dim, v_head_dim);
        else
            gdn_replay_kernel<256, false><<<blocks, threads, 0, stream>>>(batch, num_k_heads, num_v_heads, k_head_dim, v_head_dim);
        cuda_check(cudaPeekAtLastError());
    }
}
