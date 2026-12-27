// V100 fork (E015): Volta prefill flash attention for D=256 on raw mma.m8n8k4, Q in registers.
//
// E014 (wmma) lost to the generic mma kernel because a wmma 16x16 fragment is read twice from shared memory on Volta and
// each Q*K multiply needed two fresh fragment loads (about 2 FMA per byte of shared memory). This kernel keeps the
// operands that are unique per quad-pair in registers or reads each of them once:
//   - Q*K^T: A = Q (row-major, one 256-wide Q row per lane, 128 registers, loaded once per block),
//            B = K (col-major, 8 B per lane): about 4 FMA per byte.
//   - P*V:   A = P (row-major, f16 in shared memory), B = V (row-major, 8 B per lane), 64 rows x 32 dims per warp:
//            about 5 FMA per byte.
//   - 64 query rows per block (2 Q heads of one GQA group x 32 tokens), 8 warps, 64 K/V rows per tile,
//     separate K and V tiles: V(i) is loaded during Q*K(i), K(i+1) during P*V(i), 2 x 16 B per thread at a time.
//   - softmax across the 4 warps that share a row through two small shared-memory exchanges, 3 barriers per tile.
// Fragment layouts follow the PTX ISA, "Matrix Fragments for mma.m8n8k4 with .f16 floating point type".
// Scope as E014. GGML_V100_FA_PF=0 disables it, GGML_V100_FA_PF_MINQ sets the minimum number of query tokens (default 32),
// GGML_V100_FA_PF_MINKV the minimum K/V length (default 8192: the Gemma sliding-window layers, a few thousand K/V rows,
// were 0.5-1.9% slower end to end with this kernel, journal E015).

#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-v100-pf.cuh"

static constexpr int P2_D   = 256;
static constexpr int P2_BM  = 64;  // query rows per block: 2 heads x 32 tokens
static constexpr int P2_BT  = 32;  // tokens per block
static constexpr int P2_BN  = 64;  // K/V rows per tile
static constexpr int P2_NT  = 256; // 8 warps
static constexpr int P2_LDK = P2_D  + 8; // halves; 8 rows of one quad-pair land on distinct banks
static constexpr int P2_LDP = P2_BN + 4; // halves; 136 B rows give the minimum 2 wavefronts for the A loads
#if __has_include("v100-tune.h")
#include "v100-tune.h"
#endif
#ifndef GGML_V100_PF_CH
#define GGML_V100_PF_CH 4
#endif
#ifndef GGML_V100_PF_QR
#define GGML_V100_PF_QR 32
#endif
static constexpr int P2_CH  = GGML_V100_PF_CH; // 16-byte chunks per thread per load phase (1, 2 or 4)
static constexpr int P2_QR  = GGML_V100_PF_QR; // k4 steps of Q held in registers (dims [0, 4*P2_QR)); the rest is read from Qs
static constexpr int P2_QS  = P2_D/4 - P2_QR;
static constexpr int P2_LDQ = 4*P2_QS + 4; // halves; 2-bank row stride, minimum wavefronts for the A loads

static constexpr int P2_OFF_K  = 0;
static constexpr int P2_OFF_V  = P2_OFF_K  + P2_BN*P2_LDK*2;
static constexpr int P2_OFF_P  = P2_OFF_V  + P2_BN*P2_LDK*2;
static constexpr int P2_OFF_RM = P2_OFF_P  + P2_BM*P2_LDP*2;
static constexpr int P2_OFF_RS = P2_OFF_RM + 4*P2_BM*4;
static constexpr int P2_OFF_A  = P2_OFF_RS + 4*P2_BM*4;
static constexpr int P2_OFF_L  = P2_OFF_A  + P2_BM*4;
static constexpr int P2_OFF_M  = P2_OFF_L  + P2_BM*4;
static constexpr int P2_OFF_Q  = P2_OFF_M  + P2_BM*4;
static constexpr int P2_SMEM   = P2_OFF_Q  + P2_BM*P2_LDQ*2;
static_assert(P2_SMEM <= 96*1024, "Volta shared memory limit");

#if defined(VOLTA_MMA_AVAILABLE) && !defined(TURING_MMA_AVAILABLE)
static __device__ __forceinline__ uint32_t p2_h2u(const half2 h) {
    return (uint32_t) __half_as_ushort(__low2half(h)) | ((uint32_t) __half_as_ushort(__high2half(h)) << 16);
}

static __device__ __forceinline__ float2 p2_u2f2(const uint32_t u) {
    return make_float2(__half2float(__ushort_as_half((unsigned short) (u & 0xFFFF))),
                       __half2float(__ushort_as_half((unsigned short) (u >> 16))));
}

// D += A*B, A row-major 8x4, B col-major 4x8 per quad-pair
static __device__ __forceinline__ void p2_mma_rc(float * d, const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// D += A*B, A row-major 8x4, B row-major 4x8 per quad-pair
static __device__ __forceinline__ void p2_mma_rr(float * d, const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// chunks [c0, c0 + P2_CH) of a 64 x 256 f16 tile: 2048 chunks of 16 B, consecutive threads read consecutive 16 B of a row
static __device__ __forceinline__ void p2_load(uint4 * r, const half * __restrict__ src, const int64_t stride, const int k0, const int c0) {
#pragma unroll
    for (int c = 0; c < P2_CH; ++c) {
        const int idx = (c0 + c)*P2_NT + threadIdx.x;
        r[c] = *(const uint4 *) (src + int64_t(k0 + idx/32)*stride + (idx % 32)*8);
    }
}

static __device__ __forceinline__ void p2_store(const uint4 * r, half * tile, const int c0) {
#pragma unroll
    for (int c = 0; c < P2_CH; ++c) {
        const int idx = (c0 + c)*P2_NT + threadIdx.x;
        *(uint4 *) (tile + (idx/32)*P2_LDK + (idx % 32)*8) = r[c];
    }
}
#endif // defined(VOLTA_MMA_AVAILABLE) && !defined(TURING_MMA_AVAILABLE)

__launch_bounds__(P2_NT, 1)
static __global__ void flash_attn_v100_pf2_d256(
        const float * __restrict__ Q, const half * __restrict__ K, const half * __restrict__ V, const half * __restrict__ mask,
        float * __restrict__ dst, float * __restrict__ parts, float2 * __restrict__ meta,
        const float scale, const int ne01, const int ne02, const int gqa_ratio, const int n_kv_tiles, const int tiles_per_split,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sm1, const int64_t sm3, const int * __restrict__ kvmax) {
#if defined(VOLTA_MMA_AVAILABLE) && !defined(TURING_MMA_AVAILABLE)
    extern __shared__ __align__(128) char smem[];
    half  * Ks      = (half  *) (smem + P2_OFF_K);
    half  * Vs      = (half  *) (smem + P2_OFF_V);
    half  * Ps      = (half  *) (smem + P2_OFF_P);
    float * red_max = (float *) (smem + P2_OFF_RM);
    float * red_sum = (float *) (smem + P2_OFF_RS);
    float * alpha_s = (float *) (smem + P2_OFF_A);
    float * l_s     = (float *) (smem + P2_OFF_L);
    float * m_s     = (float *) (smem + P2_OFF_M);
    half  * Qs      = (half  *) (smem + P2_OFF_Q);

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int q    = (lane >> 2) & 3; // quad-pair
    const int t    = lane & 3;
    const int g    = lane >> 4;       // low/high group of the quad-pair
    const int rh   = warp / 4;        // Q*K: head (32-row half of the block)
    const int kq   = warp % 4;        // Q*K: 16-key quarter of the tile

    const int nsplit = gridDim.y;
    const int split  = blockIdx.y;
    const int nhp    = ne02/2;
    const int hp     = blockIdx.z % nhp;
    const int seq    = blockIdx.z / nhp;
    const int h0     = 2*hp;
    const int kvh    = h0 / gqa_ratio;
    const int tok0   = blockIdx.x*P2_BT;

    const half * Kb = K + seq*sk3 + kvh*sk2;
    const half * Vb = V + seq*sv3 + kvh*sv2;

    // the two block rows of this thread's score fragments (C layout: row = (lane&1) + (i&2) + 4g within the quad-pair)
    const int rA = 32*rh + 8*q + 4*g + (lane & 1);
    const int rB = rA + 2;
    const half * mrowA = mask + seq*sm3 + int64_t(min(tok0 + rA % P2_BT, ne01 - 1))*sm1;
    const half * mrowB = mask + seq*sm3 + int64_t(min(tok0 + rB % P2_BT, ne01 - 1))*sm1;
    const int kmask = 16*kq + (lane & 2); // first key of this thread's pairs: + 8j + {0, 4}

    // Q row of this lane as row-major A fragments (row = t + 4g within the quad-pair), f32 -> f16:
    // the first 4*P2_QR dims in registers, the rest in Qs (written by the kq == 0 warps, visible after the loop-top barrier)
    const int qrow_blk = 32*rh + 8*q + t + 4*g;
    uint32_t qa[2*P2_QR];
    {
        const int tok = tok0 + 8*q + t + 4*g;
        const float * qrow = Q + seq*sq3 + (h0 + rh)*sq2 + int64_t(min(tok, ne01 - 1))*sq1;
#pragma unroll
        for (int s = 0; s < P2_D/4; ++s) {
            if (s >= P2_QR && kq != 0) {
                break;
            }
            float4 v = *(const float4 *) (qrow + 4*s);
            if (tok >= ne01) {
                v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const uint32_t lo = p2_h2u(__floats2half2_rn(v.x, v.y));
            const uint32_t hi = p2_h2u(__floats2half2_rn(v.z, v.w));
            if (s < P2_QR) {
                qa[2*s + 0] = lo;
                qa[2*s + 1] = hi;
            } else {
                *(uint2 *) (Qs + qrow_blk*P2_LDQ + 4*(s - P2_QR)) = make_uint2(lo, hi);
            }
        }
    }

    float acc_o[2][4][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_o[rb][n][i] = 0.0f;
            }
        }
    }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    const int it0 = split*tiles_per_split;
    int it1 = min(it0 + tiles_per_split, n_kv_tiles);
    if (kvmax != nullptr) {
        it1 = min(it1, kvmax[seq*gridDim.x + blockIdx.x]); // E021: last K/V tile with an unmasked key
    }

    uint4 pf[P2_CH];
    if (it0 < it1) {
#pragma unroll
        for (int c0 = 0; c0 < 8; c0 += P2_CH) {
            p2_load(pf, Kb, sk1, it0*P2_BN, c0);
            p2_store(pf, Ks, c0);
        }
    }

    for (int it = it0; it < it1; ++it) {
        const int  k0       = it*P2_BN;
        const bool has_next = it + 1 < it1;
        __syncthreads(); // K(it) is in Ks; P*V(it-1) is done with Vs and Ps

        // S = Q*K^T for 32 rows x 16 keys, V(it) streamed into Vs meanwhile
        float acc_s[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_s[j][i] = 0.0f;
            }
        }
#pragma unroll
        for (int s = 0; s < P2_D/4; ++s) {
            if (s % (P2_D/4/(8/P2_CH)) == 0) {
                const int ph = s / (P2_D/4/(8/P2_CH));
                if (ph > 0) {
                    p2_store(pf, Vs, (ph - 1)*P2_CH);
                }
                p2_load(pf, Vb, sv1, k0, ph*P2_CH);
            }
            uint32_t a0, a1;
            if (s < P2_QR) {
                a0 = qa[2*s + 0];
                a1 = qa[2*s + 1];
            } else {
                const uint2 a = *(const uint2 *) (Qs + qrow_blk*P2_LDQ + 4*(s - P2_QR));
                a0 = a.x;
                a1 = a.y;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint2 b = *(const uint2 *) (Ks + (16*kq + 8*j + t + 4*g)*P2_LDK + 4*s); // col-major B: key t + 4g
                p2_mma_rc(acc_s[j], a0, a1, b.x, b.y);
            }
        }
        // mask pairs of this thread's scores: [row A/B][j][+0/+4], read here rather than prefetched to save registers
        uint32_t mk[8];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                mk[0*4 + 2*j + h] = *(const uint32_t *) (mrowA + k0 + kmask + 8*j + 4*h);
                mk[1*4 + 2*j + h] = *(const uint32_t *) (mrowB + k0 + kmask + 8*j + 4*h);
            }
        }
        p2_store(pf, Vs, 8 - P2_CH);

        // softmax: scale + mask, row max over this warp's 16 keys, then over the 4 warps of the row
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int    rs = (i >> 1) & 1;
                const float2 mv = p2_u2f2(mk[rs*4 + 2*j + (i >> 2)]);
                acc_s[j][i + 0] = acc_s[j][i + 0]*scale + mv.x;
                acc_s[j][i + 1] = acc_s[j][i + 1]*scale + mv.y;
                const float mx = fmaxf(acc_s[j][i + 0], acc_s[j][i + 1]);
                if (rs) {
                    mxB = fmaxf(mxB, mx);
                } else {
                    mxA = fmaxf(mxA, mx);
                }
            }
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xFFFFFFFF, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xFFFFFFFF, mxB, 2));
        if ((lane & 2) == 0) {
            red_max[kq*P2_BM + rA] = mxA;
            red_max[kq*P2_BM + rB] = mxB;
        }
        __syncthreads();

        float mnA = mA, mnB = mB;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            mnA = fmaxf(mnA, red_max[w*P2_BM + rA]);
            mnB = fmaxf(mnB, red_max[w*P2_BM + rB]);
        }
        const bool  noneA  = mnA == -INFINITY;
        const bool  noneB  = mnB == -INFINITY;
        const float alphaA = noneA ? 1.0f : expf(mA - mnA);
        const float alphaB = noneB ? 1.0f : expf(mB - mnB);
        float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int   rs   = (i >> 1) & 1;
                const float mn   = rs ? mnB : mnA;
                const bool  none = rs ? noneB : noneA;
                const float p0   = none ? 0.0f : expf(acc_s[j][i + 0] - mn);
                const float p1   = none ? 0.0f : expf(acc_s[j][i + 1] - mn);
                if (rs) {
                    sumB += p0 + p1;
                } else {
                    sumA += p0 + p1;
                }
                const int key = 16*kq + 8*j + (i & 4) + (lane & 2); // C layout: col = (i&4) + (lane&2) + (i&1)
                *(half2 *) (Ps + (rs ? rB : rA)*P2_LDP + key) = __floats2half2_rn(p0, p1);
            }
        }
        sumA += __shfl_xor_sync(0xFFFFFFFF, sumA, 2);
        sumB += __shfl_xor_sync(0xFFFFFFFF, sumB, 2);
        if ((lane & 2) == 0) {
            red_sum[kq*P2_BM + rA] = sumA;
            red_sum[kq*P2_BM + rB] = sumB;
            if (kq == 0) {
                alpha_s[rA] = alphaA;
                alpha_s[rB] = alphaB;
            }
        }
        mA = mnA;
        mB = mnB;
        __syncthreads(); // P, alpha, partial sums and V(it) are visible

        if (kq == 0 && (lane & 2) == 0) {
            lA = lA*alphaA + red_sum[0*P2_BM + rA] + red_sum[1*P2_BM + rA] + red_sum[2*P2_BM + rA] + red_sum[3*P2_BM + rA];
            lB = lB*alphaB + red_sum[0*P2_BM + rB] + red_sum[1*P2_BM + rB] + red_sum[2*P2_BM + rB] + red_sum[3*P2_BM + rB];
        }

        // O = O*alpha + P*V for all 64 rows x dims [32*warp, 32*warp + 32), K(it+1) streamed into Ks meanwhile
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const float a0 = alpha_s[32*rb + 8*q + 4*g + (lane & 1)];
            const float a1 = alpha_s[32*rb + 8*q + 4*g + (lane & 1) + 2];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_o[rb][n][i] *= (i & 2) ? a1 : a0;
                }
            }
        }
#pragma unroll
        for (int s = 0; s < P2_BN/4; ++s) {
            if (s % (P2_BN/4/(8/P2_CH)) == 0 && has_next) {
                const int ph = s / (P2_BN/4/(8/P2_CH));
                if (ph > 0) {
                    p2_store(pf, Ks, (ph - 1)*P2_CH);
                }
                p2_load(pf, Kb, sk1, k0 + P2_BN, ph*P2_CH);
            }
            uint2 a[2];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                a[rb] = *(const uint2 *) (Ps + (32*rb + 8*q + t + 4*g)*P2_LDP + 4*s); // row-major A: row t + 4g
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint2 b = *(const uint2 *) (Vs + (4*s + t)*P2_LDK + 32*warp + 8*n + 4*g); // row-major B: key t
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    p2_mma_rr(acc_o[rb][n], a[rb].x, a[rb].y, b.x, b.y);
                }
            }
        }
        if (has_next) {
            p2_store(pf, Ks, 8 - P2_CH);
        }
    }

    if (kq == 0 && (lane & 2) == 0) {
        l_s[rA] = lA; l_s[rB] = lB;
        m_s[rA] = mA; m_s[rB] = mB;
    }
    __syncthreads();

#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int r   = 32*rb + 8*q + 4*g + (lane & 1) + (i & 2);
            const int tok = tok0 + r % P2_BT;
            if (tok >= ne01) {
                continue;
            }
            const int64_t row = (int64_t(seq)*ne01 + tok)*ne02 + h0 + r/P2_BT;
            const float   l   = l_s[r];
            const float   inv = l > 0.0f ? 1.0f/l : 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int d = 32*warp + 8*n + (i & 4) + (lane & 2); // C layout: col = (i&4) + (lane&2) + (i&1)
                float2 o = make_float2(acc_o[rb][n][i + 0], acc_o[rb][n][i + 1]);
                if (nsplit == 1) {
                    o.x *= inv; o.y *= inv;
                    *(float2 *) (dst + row*P2_D + d) = o;
                } else {
                    *(float2 *) (parts + (row*nsplit + split)*P2_D + d) = o;
                }
            }
        }
    }
    if (nsplit > 1 && tid < P2_BM) {
        const int tok = tok0 + tid % P2_BT;
        if (tok < ne01) {
            const int64_t row = (int64_t(seq)*ne01 + tok)*ne02 + h0 + tid/P2_BT;
            meta[row*nsplit + split] = make_float2(m_s[tid], l_s[tid]);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, dst, parts, meta, scale, ne01, ne02, gqa_ratio, n_kv_tiles, tiles_per_split,
        sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sm1, sm3, kvmax);
    NO_DEVICE_CODE;
#endif // defined(VOLTA_MMA_AVAILABLE) && !defined(TURING_MMA_AVAILABLE)
}

// V100 fork (E021): for each 32-token query block, 1 + the index of the last 64-key tile that has any key not masked
// to -inf (0 if none). pf2 stops its tile loop there. Scans from the top, so the causal tail costs a few tiles.
static __global__ void p2_kv_max(const half * __restrict__ mask, int * __restrict__ kvmax, const int ne01, const int n_kv_tiles,
        const int64_t sm1, const int64_t sm3) {
    const int bx = blockIdx.x, seq = blockIdx.y;
    const half * m = mask + seq*sm3;
    int last = 0;
    for (int it = n_kv_tiles - 1; it >= 0; --it) {
        int any = 0;
        for (int e = threadIdx.x; e < P2_BT*P2_BN; e += blockDim.x) {
            const int r = e / P2_BN, c = e % P2_BN;
            const int tok = min(bx*P2_BT + r, ne01 - 1);
            any |= __half2float(m[int64_t(tok)*sm1 + it*P2_BN + c]) != -INFINITY;
        }
        if (__syncthreads_or(any)) {
            last = it + 1;
            break;
        }
    }
    if (threadIdx.x == 0) {
        kvmax[seq*gridDim.x + bx] = last;
    }
}

// converts K or V to f16 into the extra buffer reserved by ggml_cuda_flash_attn_ext_get_alloc_size, same as launch_fattn
static const half * p2_to_f16(const ggml_tensor * T, const uintptr_t extra, int64_t & s1, int64_t & s2, int64_t & s3, cudaStream_t stream) {
    if (T->type == GGML_TYPE_F16) {
        s1 = T->nb[1]/sizeof(half); s2 = T->nb[2]/sizeof(half); s3 = T->nb[3]/sizeof(half);
        return (const half *) T->data;
    }
    GGML_ASSERT(extra != 0);
    half * T_f16 = (half *) extra;
    const size_t ts = ggml_type_size(T->type);
    if (ggml_is_contiguously_allocated(T)) {
        const size_t bs = ggml_blck_size(T->type);
        ggml_get_to_fp16_cuda(T->type)(T->data, T_f16, ggml_nelements(T), stream);
        s1 = T->nb[1]*bs/ts; s2 = T->nb[2]*bs/ts; s3 = T->nb[3]*bs/ts;
    } else {
        GGML_ASSERT(T->nb[0] == ts);
        ggml_get_to_fp16_nc_cuda(T->type)(T->data, T_f16, T->ne[0], T->ne[1], T->ne[2], T->ne[3],
            T->nb[1]/ts, T->nb[2]/ts, T->nb[3]/ts, stream);
        s1 = T->ne[0]; s2 = T->ne[1]*s1; s3 = T->ne[2]*s2;
    }
    return T_f16;
}

bool ggml_cuda_v100_fattn_pf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_V100_FA_PF") == nullptr || atoi(getenv("GGML_V100_FA_PF")) != 0;
    static const int  min_q   = getenv("GGML_V100_FA_PF_MINQ") ? atoi(getenv("GGML_V100_FA_PF_MINQ")) : 32;
    static const int  min_kv  = getenv("GGML_V100_FA_PF_MINKV") ? atoi(getenv("GGML_V100_FA_PF_MINKV")) : 8192;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!enabled || cc != GGML_CUDA_CC_VOLTA || Q->ne[0] != P2_D || K->ne[0] != P2_D || V->ne[0] != P2_D || Q->ne[1] < min_q || K->ne[1] < min_kv) {
        return false;
    }
    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
            dst->src[4] || dst->src[5] || ggml_flash_attn_ext_has_indexed_bias(dst)) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    if (max_bias != 0.0f || logit_softcap != 0.0f || V_is_K_view || K->ne[1] % P2_BN != 0 || V->ne[1] != K->ne[1] ||
            Q->ne[2] % K->ne[2] != 0 || (Q->ne[2]/K->ne[2]) % 2 != 0 || K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || Q->nb[3] % 16 != 0 ||
            (uintptr_t) Q->data % 16 != 0 || mask->nb[1] % 4 != 0 || (uintptr_t) mask->data % 4 != 0 ||
            K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }
    if ((K->type != GGML_TYPE_F16 && !ggml_get_to_fp16_cuda(K->type)) || (V->type != GGML_TYPE_F16 && !ggml_get_to_fp16_cuda(V->type))) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const ggml_cuda_flash_attn_ext_f16_extra_data extra = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);
    int64_t sk1, sk2, sk3, sv1, sv2, sv3;
    const half * K_h = p2_to_f16(K, extra.K, sk1, sk2, sk3, stream);
    const half * V_h = p2_to_f16(V, extra.V, sv1, sv2, sv3, stream);
    GGML_ASSERT(sk1 % 8 == 0 && sv1 % 8 == 0 && (uintptr_t) K_h % 16 == 0 && (uintptr_t) V_h % 16 == 0);

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int nsm        = ggml_cuda_info().devices[id].nsm;
    const int ne01       = Q->ne[1];
    const int ne02       = Q->ne[2];
    const int ne03       = Q->ne[3];
    const int ntiles     = ((ne01 + P2_BT - 1)/P2_BT) * (ne02/2) * ne03;
    const int n_kv_tiles = K->ne[1] / P2_BN;

    // split the K/V range until the blocks fill the SMs (one block per SM), as launch_fattn does for parallel_blocks
    int nsplit = 1;
    int eff_best = 0;
    int nwaves_best = 0;
    for (int p = 1; p <= std::min(n_kv_tiles, 64); ++p) {
        const int nblocks = ntiles*p;
        const int nwaves  = (nblocks + nsm - 1)/nsm;
        const int eff     = 100*nblocks/(nwaves*nsm);
        if (eff_best >= 95 && nwaves > nwaves_best) {
            break;
        }
        if (eff > eff_best) {
            eff_best    = eff;
            nwaves_best = nwaves;
            nsplit      = p;
        }
    }
    const int tiles_per_split = (n_kv_tiles + nsplit - 1)/nsplit;
    nsplit = (n_kv_tiles + tiles_per_split - 1)/tiles_per_split;

    static bool smem_set[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(flash_attn_v100_pf2_d256, cudaFuncAttributeMaxDynamicSharedMemorySize, P2_SMEM));
        smem_set[id] = true;
    }

    ggml_cuda_pool_alloc<float>  parts(ctx.pool());
    ggml_cuda_pool_alloc<float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc(size_t(nsplit)*ggml_nelements(dst));
        meta.alloc(size_t(nsplit)*ggml_nelements(dst)/P2_D);
    }

    static const bool v100_trim = getenv("GGML_V100_FA_PF_TRIM") == nullptr || atoi(getenv("GGML_V100_FA_PF_TRIM")) != 0;
    const int64_t m_sm1 = mask->nb[1]/sizeof(half);
    const int64_t m_sm3 = mask->ne[3] == 1 ? 0 : mask->nb[3]/sizeof(half);
    const int nbx = (ne01 + P2_BT - 1)/P2_BT;
    ggml_cuda_pool_alloc<int> kvmax(ctx.pool());
    if (v100_trim) {
        kvmax.alloc(size_t(nbx)*ne03);
        p2_kv_max<<<dim3(nbx, ne03), 256, 0, stream>>>((const half *) mask->data, kvmax.ptr, ne01, n_kv_tiles, m_sm1, m_sm3);
        CUDA_CHECK(cudaGetLastError());
    }
    const dim3 grid((ne01 + P2_BT - 1)/P2_BT, nsplit, (ne02/2)*ne03);
    flash_attn_v100_pf2_d256<<<grid, P2_NT, P2_SMEM, stream>>>(
        (const float *) Q->data, K_h, V_h, (const half *) mask->data,
        (float *) dst->data, parts.ptr, meta.ptr,
        scale, ne01, ne02, ne02/K->ne[2], n_kv_tiles, tiles_per_split,
        Q->nb[1]/sizeof(float), Q->nb[2]/sizeof(float), Q->nb[3]/sizeof(float),
        sk1, sk2, sk3, sv1, sv2, sv3,
        m_sm1, m_sm3, v100_trim ? kvmax.ptr : nullptr);
    CUDA_CHECK(cudaGetLastError());

    if (nsplit > 1) {
        flash_attn_combine_results<P2_D><<<dim3(ne01, ne02, ne03), P2_D, nsplit*sizeof(float2), stream>>>(
            parts.ptr, meta.ptr, (float *) dst->data, nsplit);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}
