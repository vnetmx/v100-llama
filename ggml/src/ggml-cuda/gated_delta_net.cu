#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    if constexpr (prologue && ggml_cuda_get_physical_warp_size() != 32) {
        // the prologue norms a row of 128 values per warp of 32 lanes, the host only launches it on such devices
        NO_DEVICE_CODE;
        return;
    }
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    // devices with warps of 64 lanes have no prologue variant (see ggml_cuda_gated_delta_net_prologue_supported)
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128 && warp_size == 32);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

// V100 fork (E020): chunked GDN prefill for Volta (the mma chunked path is Ampere+/BF16 only, Volta ran the serial loop).
// k1, parallel over (head, 32-token chunk, seq): gate cumsum c, A = beta e^(c_t-c_s) k_t.k_s (strict lower),
//   P = e^(c_t-c_s) q_t.k_s (lower), T = (I+A)^-1, Kt = T diag(beta e^c) K, Vt = T diag(beta) V, Qe = e^c Q, Ke = e^(cL-c) K.
// k2, chain over chunks, CTA = (head, 32 value columns, seq): D = Vt - Kt W, O = Qe W + P D, W = e^cL W + Ke^T D.
// Same recurrence, FP32 throughout, different summation order (not bit-exact vs the serial loop; standalone relRMS 4e-7).
// Standalone (Qwen GDN shape, 1024-2048 tokens): 1.47-1.48x the serial kernel. GGML_V100_GDN_CHUNK=0 disables,
// GGML_V100_GDN_CHUNK_MINT sets the minimum tokens per sequence (default 128).
namespace v100_gdn_chunk {
constexpr int S = 128, CT = 32, NT = 256, LD = S + 1, LA = CT + 1, CB = 32, LB = CB + 1;
constexpr int K1_SMEM = (3*CT*LD + 3*CT*LA + 4*CT)*4;
constexpr int K2_SMEM = (S*CB + 3*CT*LD + CT*LB + CT*LA)*4;
static_assert(K1_SMEM <= 96*1024 && K2_SMEM <= 96*1024, "Volta shared memory");

struct args {
    const float * q; const float * k; const float * v; const float * g; const float * b; const float * s_in;
    float * dst; float * s_out;
    float * Kt; float * Ke; float * Qe; float * Vt; float * P; float * eL;
    int64_t sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3;
    int H, neqk1, rq3, T, Tp, nch;
    float scale;
};

static __global__ void __launch_bounds__(NT) k1(const args a) {
    extern __shared__ float sm[];
    float * Ks = sm;            float * Qs = Ks + CT*LD;  float * Vs = Qs + CT*LD;
    float * As = Vs + CT*LD;    float * Tm = As + CT*LA;  float * Wv = Tm + CT*LA;
    float * cs = Wv + CT*LA;    float * bs = cs + CT;     float * ec = bs + CT;     float * es = ec + CT;
    const int h = blockIdx.x, ch = blockIdx.y, seq = blockIdx.z;
    const int t0 = ch*CT, n = min(CT, a.T - t0);
    const int kh = h % a.neqk1, sqi = seq / a.rq3, hs = seq*a.H + h;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * qb = a.q + (int64_t) sqi*a.sq3 + (int64_t) kh*a.sq1;
    const float * kb = a.k + (int64_t) sqi*a.sq3 + (int64_t) kh*a.sq1;
    const float * vb = a.v + (int64_t) seq*a.sv3 + (int64_t) h*a.sv1;
    const float * gb = a.g + (int64_t) seq*a.sb3 + (int64_t) h*a.sb1;
    const float * bb = a.b + (int64_t) seq*a.sb3 + (int64_t) h*a.sb1;
    for (int e = tid; e < CT*S; e += NT) {
        const int t = e / S, i = e % S;
        float kv = 0.0f, qv = 0.0f, vv = 0.0f;
        if (t < n) {
            kv = kb[(int64_t) (t0 + t)*a.sq2 + i];
            qv = qb[(int64_t) (t0 + t)*a.sq2 + i];
            vv = vb[(int64_t) (t0 + t)*a.sv2 + i];
        }
        Ks[t*LD + i] = kv; Qs[t*LD + i] = qv; Vs[t*LD + i] = vv;
    }
    if (warp == 0) {
        float c = 0.0f, bt = 0.0f;
        if (lane < n) { c = gb[(int64_t) (t0 + lane)*a.sb2]; bt = bb[(int64_t) (t0 + lane)*a.sb2]; }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const float x = __shfl_up_sync(0xFFFFFFFF, c, o); if (lane >= o) c += x; }
        const float cl = __shfl_sync(0xFFFFFFFF, c, 31);
        cs[lane] = c; bs[lane] = bt; ec[lane] = expf(c); es[lane] = expf(cl - c);
        if (lane == 31) a.eL[hs*a.nch + ch] = expf(c);
    }
    __syncthreads();
    float kk[4] = {0.0f, 0.0f, 0.0f, 0.0f}, qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float * ksr = Ks + lane*LD;
#pragma unroll 4
    for (int i = 0; i < S; ++i) {
        const float kl = ksr[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) { kk[j] += Ks[(warp + 8*j)*LD + i]*kl; qk[j] += Qs[(warp + 8*j)*LD + i]*kl; }
    }
    float * Pg = a.P + (int64_t) (hs*a.nch + ch)*CT*CT;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = warp + 8*j, sx = lane;
        const float e = sx <= t ? expf(cs[t] - cs[sx]) : 0.0f;
        As[t*LA + sx] = sx < t ? bs[t]*e*kk[j] : 0.0f;
        Pg[t*CT + sx] = e*qk[j];
    }
    __syncthreads();
    if (warp == 0) { // column lane of T = (I + A)^-1
        float x[CT];
#pragma unroll
        for (int t = 0; t < CT; ++t) {
            float acc = t == lane ? 1.0f : 0.0f;
#pragma unroll
            for (int sx = 0; sx < t; ++sx) acc -= As[t*LA + sx]*x[sx];
            x[t] = acc;
        }
#pragma unroll
        for (int t = 0; t < CT; ++t) Tm[t*LA + lane] = x[t];
    }
    __syncthreads();
    float * Wk = As; // A is no longer needed
    for (int e = tid; e < CT*CT; e += NT) {
        const int t = e / CT, sx = e % CT;
        const float w = Tm[t*LA + sx]*bs[sx];
        Wk[t*LA + sx] = w*ec[sx]; Wv[t*LA + sx] = w;
    }
    __syncthreads();
    float ak[4][4], av[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) { ak[r][c] = 0.0f; av[r][c] = 0.0f; }
#pragma unroll 4
    for (int sx = 0; sx < CT; ++sx) {
        float wk[4], wv[4], kx[4], vx[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) { wk[r] = Wk[(4*warp + r)*LA + sx]; wv[r] = Wv[(4*warp + r)*LA + sx]; }
#pragma unroll
        for (int c = 0; c < 4; ++c) { kx[c] = Ks[sx*LD + lane + 32*c]; vx[c] = Vs[sx*LD + lane + 32*c]; }
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) { ak[r][c] += wk[r]*kx[c]; av[r][c] += wv[r]*vx[c]; }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int t = 4*warp + r;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int i = lane + 32*c;
            const int64_t off = ((int64_t) hs*a.Tp + t0 + t)*S + i;
            a.Kt[off] = ak[r][c]; a.Vt[off] = av[r][c]; a.Qe[off] = ec[t]*Qs[t*LD + i]; a.Ke[off] = es[t]*Ks[t*LD + i];
        }
    }
}

static __global__ void __launch_bounds__(NT, 1) k2(const args a) {
    extern __shared__ float sm[];
    float * Ws = sm; float * Ka = Ws + S*CB; float * Qa = Ka + CT*LD; float * Kb = Qa + CT*LD;
    float * Ds = Kb + CT*LD; float * Ps = Ds + CT*LB;
    const int h = blockIdx.x, col0 = blockIdx.y*CB, seq = blockIdx.z, hs = seq*a.H + h, tid = threadIdx.x;
    const int tr = tid >> 4, tc = tid & 15; // rows 2tr..2tr+1, cols 2tc..2tc+1
    const int ui = tid >> 3, uc = tid & 7;  // state update: rows 4ui..4ui+3, cols 4uc..4uc+3
    const float * si = a.s_in + (int64_t) hs*S*S;
    for (int e = tid; e < S*CB; e += NT) { const int c = e / S, i = e % S; Ws[i*CB + c] = si[(int64_t) (col0 + c)*S + i]; }
    float * db = a.dst + ((int64_t) seq*a.T*a.H + h)*S + col0;
    for (int ch = 0; ch < a.nch; ++ch) {
        const int t0 = ch*CT;
        __syncthreads();
        const int64_t base = ((int64_t) hs*a.Tp + t0)*S;
        for (int e = tid; e < CT*S; e += NT) {
            const int t = e / S, i = e % S;
            Ka[t*LD + i] = a.Kt[base + e]; Qa[t*LD + i] = a.Qe[base + e]; Kb[t*LD + i] = a.Ke[base + e];
        }
        const float * Pg = a.P + (int64_t) (hs*a.nch + ch)*CT*CT;
        for (int e = tid; e < CT*CT; e += NT) Ps[(e / CT)*LA + e % CT] = Pg[e];
        __syncthreads();
        float kw[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}}, qw[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        const float * ka0 = Ka + (2*tr)*LD; const float * ka1 = ka0 + LD;
        const float * qa0 = Qa + (2*tr)*LD; const float * qa1 = qa0 + LD;
#pragma unroll 8
        for (int i = 0; i < S; ++i) {
            const float2 w = *(const float2 *) (Ws + i*CB + 2*tc);
            const float a0 = ka0[i], a1 = ka1[i], b0 = qa0[i], b1 = qa1[i];
            kw[0][0] += a0*w.x; kw[0][1] += a0*w.y; kw[1][0] += a1*w.x; kw[1][1] += a1*w.y;
            qw[0][0] += b0*w.x; qw[0][1] += b0*w.y; qw[1][0] += b1*w.x; qw[1][1] += b1*w.y;
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int t = 2*tr + r, c = 2*tc + cc;
                Ds[t*LB + c] = a.Vt[base + (int64_t) t*S + col0 + c] - kw[r][cc];
            }
        __syncthreads();
        for (int sx = 0; sx <= 2*tr + 1; ++sx) { // P is zero above the diagonal
            const float d0 = Ds[sx*LB + 2*tc], d1 = Ds[sx*LB + 2*tc + 1];
            const float p0 = Ps[(2*tr)*LA + sx], p1 = Ps[(2*tr + 1)*LA + sx];
            qw[0][0] += p0*d0; qw[0][1] += p0*d1; qw[1][0] += p1*d0; qw[1][1] += p1*d1;
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int t = 2*tr + r;
            if (t0 + t < a.T) {
                float * op = db + (int64_t) (t0 + t)*a.H*S + 2*tc;
                op[0] = qw[r][0]*a.scale; op[1] = qw[r][1]*a.scale;
            }
        }
        const float eLc = a.eL[hs*a.nch + ch];
        float u[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) u[r][c] = 0.0f;
#pragma unroll 4
        for (int sx = 0; sx < CT; ++sx) {
            float kbv[4], d[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) { kbv[r] = Kb[sx*LD + 4*ui + r]; d[r] = Ds[sx*LB + 4*uc + r]; }
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) u[r][c] += kbv[r]*d[c];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) { float * wp = Ws + (4*ui + r)*CB + 4*uc + c; *wp = eLc*(*wp) + u[r][c]; }
    }
    __syncthreads();
    float * so = a.s_out + (int64_t) hs*S*S;
    for (int e = tid; e < S*CB; e += NT) { const int c = e / S, i = e % S; so[(int64_t) (col0 + c)*S + i] = Ws[i*CB + c]; }
}
} // namespace v100_gdn_chunk

static void ggml_cuda_v100_gdn_chunk(ggml_backend_cuda_context & ctx, v100_gdn_chunk::args a, const int n_seqs, cudaStream_t stream) {
    using namespace v100_gdn_chunk;
    a.nch = (a.T + CT - 1)/CT;
    a.Tp  = a.nch*CT;
    const int64_t hs  = (int64_t) a.H*n_seqs;
    const int64_t per = hs*a.Tp*S;
    const int64_t np  = hs*a.nch*CT*CT;
    ggml_cuda_pool_alloc<float> buf(ctx.pool(), 4*per + np + hs*a.nch);
    float * p = buf.get();
    a.Kt = p; a.Ke = p + per; a.Qe = p + 2*per; a.Vt = p + 3*per; a.P = p + 4*per; a.eL = a.P + np;
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {false};
    if (!attr_set[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, K1_SMEM));
        CUDA_CHECK(cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, K2_SMEM));
        attr_set[ctx.device] = true;
    }
    k1<<<dim3(a.H, a.nch, n_seqs), NT, K1_SMEM, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    k2<<<dim3(a.H, S/CB, n_seqs), NT, K2_SMEM, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1 || ggml_cuda_info().devices[device].warp_size != 32) {
        return false;
    }
    // V100 fork (U4c): the fused prologue helps decode/MTP verify but costs ~2% on prefill ubatches (ABU4c, 2026-12-24).
    // Only fuse up to GGML_V100_GDN_PROLOGUE_MAXT tokens per sequence (default 32, same cap as the conv-state fusion).
    {
        static const int64_t max_t = getenv("GGML_V100_GDN_PROLOGUE_MAXT") ? atoll(getenv("GGML_V100_GDN_PROLOGUE_MAXT")) : 32;
        if (v->ne[2] > max_t) {
            return false;
        }
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const float * q_d = pro ? pro->q     : (const float *) src_q->data;
    const float * k_d = pro ? pro->k     : (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(float);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(float);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    // V100 fork (E020): chunked prefill on Volta for the plain case (no KDA, no snapshot slots, no replay)
    {
        static const bool    v100_chunk = getenv("GGML_V100_GDN_CHUNK") == nullptr || atoi(getenv("GGML_V100_GDN_CHUNK")) != 0;
        static const int64_t v100_mint  = getenv("GGML_V100_GDN_CHUNK_MINT") ? atoll(getenv("GGML_V100_GDN_CHUNK_MINT")) : 128;
        if (v100_chunk && !kda && !keep_rs && !src_pend && S_v == 128 && n_tokens >= v100_mint &&
                ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA) {
            v100_gdn_chunk::args a = {};
            a.q = q_d; a.k = k_d; a.v = v_d; a.g = g_d; a.b = b_d; a.s_in = s_d; a.dst = dst_d; a.s_out = state_d;
            a.sq1 = sq1; a.sq2 = sq2; a.sq3 = sq3; a.sv1 = sv1; a.sv2 = sv2; a.sv3 = sv3; a.sb1 = sb1; a.sb2 = sb2; a.sb3 = sb3;
            a.H = (int) H; a.neqk1 = (int) neqk1; a.rq3 = (int) rq3; a.T = (int) n_tokens; a.scale = scale;
            ggml_cuda_v100_gdn_chunk(ctx, a, (int) n_seqs, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
