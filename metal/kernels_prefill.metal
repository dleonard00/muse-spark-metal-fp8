#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_prefill.metal — Metal 4.1 NAX GEMM, FlashPrefill & Batched MoE
// ============================================================================

struct GemmNaxParams {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t _pad;
};

struct FlashPrefillParams {
    uint32_t B;               // query tokens in this chunk
    uint32_t HQ;              // 64 per rank
    uint32_t HK;              // 8 per rank
    uint32_t D;               // 64
    uint32_t pos_offset;      // cached prefix length before this chunk
    uint32_t window_size;     // 2048 for SWA
    uint32_t kv_capacity;     // physical KV stride per head
    uint32_t is_sliding;      // 1 = SWA window + ring modulo
    uint32_t kv_mode;         // 0 = BF16, 1 = FP8, 2 = Q4
    uint32_t gate_row_stride; // 2*(HQ+HK)*D when in-place in qkvg, or HQ*D
    uint32_t gate_col_offset; // (HQ+2*HK)*D when in-place in qkvg, or 0
    float attn_scale;         // 1 / sqrt(64) = 0.125
    float rms_eps;            // 1e-5
    uint32_t _pad;
};

struct MoeBucketParams {
    uint32_t total_routes; // B * top_k
    uint32_t num_experts;  // 256
};

struct MoePrefillParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t num_experts;
    uint32_t group_size; // FP8 only: 0=per-row, >0=group size
};

// ----------------------------------------------------------------------------
// 1a. gemm_bf16_nax: Metal 4.1 NAX BF16 x BF16 -> BF16 (FP32 accum via coop tensor)
// C[M, N] = A[M, K] @ B[N, K]^T; handles arbitrary non-multiple-of-64 M, N, K!
// Dispatch: grid = (ceil(N/64), ceil(M/64), 1), tg = (simd_width * 4, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_bf16_nax(
    device bfloat* A         [[buffer(0)]],
    device bfloat* B         [[buffer(1)]],
    device bfloat* C         [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    // FP32 cooperative accumulator -> exact BF16 store (handles arbitrary non-multiple-of-64 edges)
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 1b. gemm_bf16_to_f32_nax: Metal 4.1 NAX BF16 x BF16 -> FP32 (arbitrary M, N, K)
// Dispatch: grid = (ceil(N/64), ceil(M/64), 1), tg = (simd_width * 4, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_bf16_to_f32_nax(
    device bfloat* A         [[buffer(0)]],
    device bfloat* B         [[buffer(1)]],
    device float* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}

// ----------------------------------------------------------------------------
// 2. flash_prefill_gqa_gate (Metal 4.1 NAX Tensor-Core FlashAttention-2!):
// BQ=32 queries/TG, BK=32 KV/tile, D=64, causal + SWA-2048 ring + all 3 KV modes
// + fused rms_norm_sigmoid_gate! Uses NAX matmul2d for both Q@K^T and P@V!
// Dispatch: grid = (ceil(B/32), HQ, 1), tg = (128, 1, 1) [4 SIMD groups]
// ----------------------------------------------------------------------------
kernel void flash_prefill_gqa_gate(
    device const bfloat* Q         [[buffer(0)]],
    device const uchar* k_cache    [[buffer(1)]],
    device const uchar* v_cache    [[buffer(2)]],
    device const half2* k_scales   [[buffer(3)]],
    device const half2* v_scales   [[buffer(4)]],
    device const bfloat* gate_buf  [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FlashPrefillParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 32u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint q_cnt = min(32u, p.B - q_base);

    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base + 1u) > p.window_size)
                     ? (p.pos_offset + q_base + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 32,
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[32][64];
    threadgroup bfloat smKV[32][64];
    threadgroup float  smS[32][32];
    threadgroup bfloat smP[32][32];
    threadgroup float  smO[32][64];
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],  extents<int32_t, 64, 32>());
    auto tK  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 64, 32>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(&smS[0][0],  extents<int32_t, 32, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smP[0][0],  extents<int32_t, 32, 32>());
    auto tO  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smO[0][0],  extents<int32_t, 64, 32>());

    // Load smQ[32][64] & zero-init smO[32][64], sm_m, sm_l
    uint qr = tid >> 2;          // 0..31
    uint qc = (tid & 3u) << 4;   // 0, 16, 32, 48
    if (qr < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    for (uint j = 0u; j < 16u; ++j) smO[qr][qc + j] = 0.0f;
    if (tid < 32u) {
        sm_m[tid] = -1e38f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 32u) {
        uint tile_cnt = min(32u, p_max - kp);

        // 1. Load K tile [32][64] into smKV (4 SGs x 8 passes = 32 tokens)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint t = pass * 4u + sg;
            if (t < tile_cnt) {
                uint k_pos = kp + t;
                uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float k0, k1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                smKV[t][lane]       = (bfloat)k0;
                smKV[t][lane + 32u] = (bfloat)k1;
            } else {
                smKV[t][lane]       = (bfloat)0.0f;
                smKV[t][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. NAX S[32, 32] = Q[32, 64] @ K[32, 64]^T
        op_qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax (4 SGs x 8 rows = 32 rows; 32 lanes = 32 K columns!) + rescale smO
        uint k_pos = kp + lane;
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint q_pos = p.pos_offset + q_base + r;
                bool valid_k = (lane < tile_cnt) && (k_pos <= q_pos) &&
                               ((p.is_sliding == 0u) || (q_pos < k_pos + p.window_size));
                float s = valid_k ? (smS[r][lane] * qscale) : -1e38f;
                float row_max = simd_max(s);
                float m_old = sm_m[r];
                float m_new = max(m_old, row_max);
                float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float p_val = (valid_k && m_new > -1e30f) ? exp2(s - m_new) : 0.0f;
                float row_l = simd_sum(p_val);

                smP[r][lane] = (bfloat)p_val;
                smO[r][lane]       *= alpha;
                smO[r][lane + 32u] *= alpha;
                if (lane == 0u) {
                    sm_l[r] = sm_l[r] * alpha + row_l;
                    sm_m[r] = m_new;
                }
            } else {
                smP[r][lane] = (bfloat)0.0f;
            }
        }

        // 4. Load V tile [32][64] into smKV (overwrites K safely after barrier)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint t = pass * 4u + sg;
            if (t < tile_cnt) {
                uint k_pos_t = kp + t;
                uint slot = (p.is_sliding != 0u) ? (k_pos_t % p.kv_capacity) : k_pos_t;
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float v0, v1;
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                smKV[t][lane]       = (bfloat)v0;
                smKV[t][lane + 32u] = (bfloat)v1;
            } else {
                smKV[t][lane]       = (bfloat)0.0f;
                smKV[t][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. NAX O[32, 64] += P[32, 32] @ V[32, 64]
        op_pv.run(tP, tV, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: normalize by l_i + fused rms_norm_sigmoid_gate (4 SGs x 8 rows)
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            float o0 = smO[r][lane] * inv_l;
            float o1 = smO[r][lane + 32u] * inv_l;

            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}

// ----------------------------------------------------------------------------
// 3a. moe_build_expert_buckets:
// Builds CSR expert buckets (expert_offsets [E+1], sorted_routes [B*top_k])
// completely on GPU for zero-OOM batched prefill MoE (supports E <= 256).
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_build_expert_buckets(
    device const uint32_t* inds     [[buffer(0)]],
    device uint32_t* expert_offsets [[buffer(1)]],
    device uint32_t* sorted_routes  [[buffer(2)]],
    constant MoeBucketParams& p     [[buffer(3)]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_totals[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_routes; i += 256u) {
        uint e = inds[i];
        if (e < p.num_experts) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2-level SIMD exclusive prefix sum over 256 experts
    uint c = (tid < p.num_experts) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
    uint excl = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);
    if (lane == 0u) {
        sg_totals[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_prefix = 0u;
    for (uint s = 0u; s < sg; ++s) {
        sg_prefix += sg_totals[s];
    }
    uint off = sg_prefix + excl;

    if (tid < p.num_experts) {
        expert_offsets[tid] = off;
        atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
    }
    if (tid == 0u) {
        uint total = 0u;
        for (uint s = 0u; s < 8u; ++s) total += sg_totals[s];
        expert_offsets[p.num_experts] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_routes; i += 256u) {
        uint e = inds[i];
        if (e < p.num_experts) {
            uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_routes[dst] = i;
        }
    }
}

// ----------------------------------------------------------------------------
// Helper: Dequantize 16 NVFP4 nibbles (uint2) * E4M3 scale -> 16 bfloats (bit-exact!)
// Phase 16 Lever P16-L1a: FP4_PAIR_H[256] + fp8_e4m3_to_half -> 2x FP16 ALU rate, 0.0e0 bit-exact!
// ----------------------------------------------------------------------------
inline void dequant_nvfp4_16_to_bf16(uint2 w2, uchar sc_byte, threadgroup bfloat* dst) {
    half sc = fp8_e4m3_to_half(sc_byte);
    uchar4 lo = as_type<uchar4>(w2.x);
    uchar4 hi = as_type<uchar4>(w2.y);
    bfloat4 b0 = bfloat4(half4(FP4_PAIR_H[lo.x], FP4_PAIR_H[lo.y]) * sc);
    bfloat4 b1 = bfloat4(half4(FP4_PAIR_H[lo.z], FP4_PAIR_H[lo.w]) * sc);
    bfloat4 b2 = bfloat4(half4(FP4_PAIR_H[hi.x], FP4_PAIR_H[hi.y]) * sc);
    bfloat4 b3 = bfloat4(half4(FP4_PAIR_H[hi.z], FP4_PAIR_H[hi.w]) * sc);
    *(threadgroup ulong2*)(dst)      = ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
    *(threadgroup ulong2*)(dst + 8u) = ulong2(as_type<ulong>(b2), as_type<ulong>(b3));
}

// ----------------------------------------------------------------------------
// 3b. moe_prefill_gate_up_swiglu_nvfp4 (Metal 4.1 NAX Tensor-Core Tiled MoE!)
// BM=32 x BN=64 x BK=64 in 12 KiB TG memory (2+ TGs/core!), 16-byte uint4 weight bursts.
// 128 threads = 128 pairs of NVFP4 groups -> bit-exact BF16 dequant -> NAX matmul2d!
// Dispatch: grid = (ceil(N/64), num_experts, 1), tg = (128, 1, 1) [4 SIMD groups]
// ----------------------------------------------------------------------------
kernel void moe_prefill_gate_up_swiglu_nvfp4(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_w          [[buffer(3)]],
    device const uchar* gate_scales     [[buffer(4)]],
    device const float* gate_scale2     [[buffer(5)]],
    device const uchar* up_w            [[buffer(6)]],
    device const uchar* up_scales       [[buffer(7)]],
    device const float* up_scale2       [[buffer(8)]],
    device bfloat* mid                  [[buffer(9)]],
    constant MoePrefillParams& p        [[buffer(10)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][64];
    threadgroup bfloat smW[64][64];
    threadgroup uint sm_rts[32];
    threadgroup uint sm_toks[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    uint64_t k_bytes  = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    uint64_t exp_w_base = (uint64_t)e * (uint64_t)p.N * k_bytes;
    uint64_t exp_s_base = (uint64_t)e * (uint64_t)p.N * k_groups;

    float gs2 = gate_scale2[e];
    float us2 = up_scale2[e];

    // Weight load mapping: 128 threads -> 64 rows x 2 halves of 32 elems (1x uint4 burst!)
    uint w_r = tid >> 1;          // 0..63
    uint w_h = tid & 1u;          // 0..1 (col offset = w_h * 32)
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint64_t row_w_off = exp_w_base + (uint64_t)row_g * k_bytes;
    uint64_t row_s_off = exp_s_base + (uint64_t)row_g * k_groups;

    // Activation load mapping: 128 threads -> 32 rows x 4 chunks of 8 bfloats (x2 halves = 64)
    uint a_r = tid >> 2;          // 0..31
    uint a_c = (tid & 3u) << 3;   // 0, 8, 16, 24

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint tok_r = (a_r < cnt) ? sm_toks[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            // 1. Gather smA[32][64] (2x 16-byte loads/thread)
            uint64_t x_row_off = (uint64_t)tok_r * (uint64_t)p.K + (uint64_t)k;
            if (a_r < cnt && (k + 64u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c]       = *(device const ulong2*)(X + x_row_off + a_c);
                *(threadgroup ulong2*)&smA[a_r][a_c + 32u] = *(device const ulong2*)(X + x_row_off + a_c + 32u);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j]       = (a_r < cnt && (k + a_c + j) < p.K)       ? X[x_row_off + a_c + j]       : (bfloat)0.0f;
                    smA[a_r][a_c + 32u + j] = (a_r < cnt && (k + a_c + 32u + j) < p.K) ? X[x_row_off + a_c + 32u + j] : (bfloat)0.0f;
                }
            }

            // 2. Dequantize gate [64][64] NVFP4 -> smW (1x 16-byte uint4 load/thread)
            uint w_col = w_h << 5;
            uint k_col = k + w_col;
            if (valid_w_row && (k_col + 32u) <= p.K) {
                uint64_t w_pos = row_w_off + (uint64_t)(k_col >> 1);
                uint64_t s_pos = row_s_off + (uint64_t)(k_col >> 4);
                uint4 gw4 = *(device const uint4*)(gate_w + w_pos);
                dequant_nvfp4_16_to_bf16(gw4.xy, gate_scales[s_pos],      &smW[w_r][w_col]);
                dequant_nvfp4_16_to_bf16(gw4.zw, gate_scales[s_pos + 1u], &smW[w_r][w_col + 16u]);
            } else {
                for (uint g = 0u; g < 2u; ++g) {
                    uint kc = k_col + (g << 4);
                    if (valid_w_row && (kc + 16u) <= p.K) {
                        dequant_nvfp4_16_to_bf16(*(device const uint2*)(gate_w + row_w_off + (kc >> 1)), gate_scales[row_s_off + (kc >> 4)], &smW[w_r][w_col + (g << 4)]);
                    } else {
                        *(threadgroup ulong2*)&smW[w_r][w_col + (g << 4)]      = ulong2(0ull);
                        *(threadgroup ulong2*)&smW[w_r][w_col + (g << 4) + 8u] = ulong2(0ull);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cG);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Dequantize up [64][64] NVFP4 -> smW
            if (valid_w_row && (k_col + 32u) <= p.K) {
                uint64_t w_pos = row_w_off + (uint64_t)(k_col >> 1);
                uint64_t s_pos = row_s_off + (uint64_t)(k_col >> 4);
                uint4 uw4 = *(device const uint4*)(up_w + w_pos);
                dequant_nvfp4_16_to_bf16(uw4.xy, up_scales[s_pos],      &smW[w_r][w_col]);
                dequant_nvfp4_16_to_bf16(uw4.zw, up_scales[s_pos + 1u], &smW[w_r][w_col + 16u]);
            } else {
                for (uint g = 0u; g < 2u; ++g) {
                    uint kc = k_col + (g << 4);
                    if (valid_w_row && (kc + 16u) <= p.K) {
                        dequant_nvfp4_16_to_bf16(*(device const uint2*)(up_w + row_w_off + (kc >> 1)), up_scales[row_s_off + (kc >> 4)], &smW[w_r][w_col + (g << 4)]);
                    } else {
                        *(threadgroup ulong2*)&smW[w_r][w_col + (g << 4)]      = ulong2(0ull);
                        *(threadgroup ulong2*)&smW[w_r][w_col + (g << 4) + 8u] = ulong2(0ull);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Epilogue: apply scale2 + exact precise_swiglu -> scatter to mid[rt, col]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * gs2);
                    float u_bf = (float)(bfloat)(cU[i] * us2);
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 3c. moe_prefill_down_nvfp4 (Metal 4.1 NAX Tensor-Core Tiled MoE!)
// BM=32 x BN=64 x BK=64 in 12 KiB TG memory -> 16-byte uint4 weight bursts!
// Dispatch: grid = (ceil(N/64), num_experts, 1), tg = (128, 1, 1) [4 SIMD groups]
// ----------------------------------------------------------------------------
kernel void moe_prefill_down_nvfp4(
    device const bfloat* mid            [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* down_w          [[buffer(3)]],
    device const uchar* down_scales     [[buffer(4)]],
    device const float* down_scale2     [[buffer(5)]],
    device bfloat* out                  [[buffer(6)]],
    constant MoePrefillParams& p        [[buffer(7)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][64];
    threadgroup bfloat smW[64][64];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    uint64_t k_bytes  = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    uint64_t exp_w_base = (uint64_t)e * (uint64_t)p.N * k_bytes;
    uint64_t exp_s_base = (uint64_t)e * (uint64_t)p.N * k_groups;
    float ds2 = down_scale2[e];

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint64_t row_w_off = exp_w_base + (uint64_t)row_g * k_bytes;
    uint64_t row_s_off = exp_s_base + (uint64_t)row_g * k_groups;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint64_t m_row_off = (uint64_t)rt_r * (uint64_t)p.K + (uint64_t)k;
            if (a_r < cnt && (k + 64u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c]       = *(device const ulong2*)(mid + m_row_off + a_c);
                *(threadgroup ulong2*)&smA[a_r][a_c + 32u] = *(device const ulong2*)(mid + m_row_off + a_c + 32u);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j]       = (a_r < cnt && (k + a_c + j) < p.K)       ? mid[m_row_off + a_c + j]       : (bfloat)0.0f;
                    smA[a_r][a_c + 32u + j] = (a_r < cnt && (k + a_c + 32u + j) < p.K) ? mid[m_row_off + a_c + 32u + j] : (bfloat)0.0f;
                }
            }

            uint w_col = w_h << 5;
            uint k_col = k + w_col;
            if (valid_w_row && (k_col + 32u) <= p.K) {
                uint64_t w_pos = row_w_off + (uint64_t)(k_col >> 1);
                uint64_t s_pos = row_s_off + (uint64_t)(k_col >> 4);
                uint4 dw4 = *(device const uint4*)(down_w + w_pos);
                dequant_nvfp4_16_to_bf16(dw4.xy, down_scales[s_pos],      &smW[w_r][w_col]);
                dequant_nvfp4_16_to_bf16(dw4.zw, down_scales[s_pos + 1u], &smW[w_r][w_col + 16u]);
            } else {
                for (uint g = 0u; g < 2u; ++g) {
                    uint kc = k_col + (g << 4);
                    if (valid_w_row && (kc + 16u) <= p.K) {
                        dequant_nvfp4_16_to_bf16(*(device const uint2*)(down_w + row_w_off + (kc >> 1)), down_scales[row_s_off + (kc >> 4)], &smW[w_r][w_col + (g << 4)]);
                    } else {
                        *(threadgroup ulong2*)&smW[w_r][w_col + (g << 4)]      = ulong2(0ull);
                        *(threadgroup ulong2*)&smW[w_r][w_col + (g << 4) + 8u] = ulong2(0ull);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(cT[i] * ds2);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 3d. moe_prefill_gate_up_swiglu_bf16 & moe_prefill_down_bf16 (L0 & L61, NAX Tiled!)
// Dispatch: grid = (ceil(N/64), num_experts, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_prefill_gate_up_swiglu_bf16(
    device const bfloat* X             [[buffer(0)]],
    device const uint32_t* expert_offs [[buffer(1)]],
    device const uint32_t* sorted_rts  [[buffer(2)]],
    device const bfloat* gate_w        [[buffer(3)]],
    device const bfloat* up_w          [[buffer(4)]],
    device bfloat* mid                 [[buffer(5)]],
    constant MoePrefillParams& p       [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 32,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    threadgroup uint sm_rts[32];
    threadgroup uint sm_toks[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 32, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 32, 64>());

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint64_t row_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row_g) * (uint64_t)p.K;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint tok_r = (a_r < cnt) ? sm_toks[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] =
                    *(device const ulong2*)(X + (uint64_t)tok_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K)
                                            ? X[(uint64_t)tok_r * (uint64_t)p.K + k + a_c + j]
                                            : (bfloat)0.0f;
                }
            }

            uint k_col = k + (w_h << 4);
            if (valid_w_row && (k_col + 16u) <= p.K) {
                *(threadgroup ulong2*)&smG[w_r][w_h << 4]        = *(device const ulong2*)(gate_w + row_off + k_col);
                *(threadgroup ulong2*)&smG[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(gate_w + row_off + k_col + 8u);
                *(threadgroup ulong2*)&smU[w_r][w_h << 4]        = *(device const ulong2*)(up_w   + row_off + k_col);
                *(threadgroup ulong2*)&smU[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(up_w   + row_off + k_col + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    bool ok = valid_w_row && (k_col + j) < p.K;
                    smG[w_r][(w_h << 4) + j] = ok ? gate_w[row_off + k_col + j] : (bfloat)0.0f;
                    smU[w_r][(w_h << 4) + j] = ok ? up_w[row_off + k_col + j]   : (bfloat)0.0f;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)cG[i];
                    float u_bf = (float)(bfloat)cU[i];
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_prefill_down_bf16(
    device const bfloat* mid           [[buffer(0)]],
    device const uint32_t* expert_offs [[buffer(1)]],
    device const uint32_t* sorted_rts  [[buffer(2)]],
    device const bfloat* down_w        [[buffer(3)]],
    device bfloat* out                 [[buffer(4)]],
    constant MoePrefillParams& p       [[buffer(5)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 32,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smW[64][32];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint64_t row_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row_g) * (uint64_t)p.K;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] =
                    *(device const ulong2*)(mid + (uint64_t)rt_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K)
                                            ? mid[(uint64_t)rt_r * (uint64_t)p.K + k + a_c + j]
                                            : (bfloat)0.0f;
                }
            }

            uint k_col = k + (w_h << 4);
            if (valid_w_row && (k_col + 16u) <= p.K) {
                *(threadgroup ulong2*)&smW[w_r][w_h << 4]        = *(device const ulong2*)(down_w + row_off + k_col);
                *(threadgroup ulong2*)&smW[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(down_w + row_off + k_col + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smW[w_r][(w_h << 4) + j] = (valid_w_row && (k_col + j) < p.K) ? down_w[row_off + k_col + j] : (bfloat)0.0f;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)cT[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 3e. moe_prefill_gate_up_swiglu_fp8 & moe_prefill_down_fp8 (L0 & L61 under --mode fp8)
// Dispatch: grid = (ceil(N/4), num_experts, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_prefill_gate_up_swiglu_fp8(
    device const bfloat* X             [[buffer(0)]],
    device const uint32_t* expert_offs [[buffer(1)]],
    device const uint32_t* sorted_rts  [[buffer(2)]],
    device const uchar* gate_w         [[buffer(3)]],
    device const float* gate_scales    [[buffer(4)]],
    device const uchar* up_w           [[buffer(5)]],
    device const float* up_scales      [[buffer(6)]],
    device bfloat* mid                 [[buffer(7)]],
    constant MoePrefillParams& p       [[buffer(8)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint64_t row_idx = (uint64_t)e * (uint64_t)p.N + (uint64_t)row;
    uint gs = p.group_size & 0x7FFFFFFFu;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const uchar* gw = gate_w + row_idx * (uint64_t)p.K;
    device const uchar* uw = up_w + row_idx * (uint64_t)p.K;
    device const float* g_sc = gate_scales + row_idx * (uint64_t)num_groups;
    device const float* u_sc = up_scales + row_idx * (uint64_t)num_groups;
    uint k_vec = p.K & ~15u;

    for (uint base = start; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        uint rts[8];
        uint toks[8];
        float g_acc[8];
        float u_acc[8];
        for (uint r = 0u; r < cnt; ++r) {
            rts[r] = sorted_rts[base + r];
            toks[r] = rts[r] / p.top_k;
            g_acc[r] = 0.0f;
            u_acc[r] = 0.0f;
        }

        for (uint k = lane * 16u; k < k_vec; k += 512u) {
            uint4 g4 = *(device const uint4*)(gw + k);
            uint4 u4 = *(device const uint4*)(uw + k);
            float g_mul = (gs > 0u) ? g_sc[k / gs] : 1.0f;
            float u_mul = (gs > 0u) ? u_sc[k / gs] : 1.0f;

            float gwv[16], uwv[16];
            uint gwords[4] = { g4.x, g4.y, g4.z, g4.w };
            uint uwords[4] = { u4.x, u4.y, u4.z, u4.w };
            for (int w = 0; w < 4; ++w) {
                gwv[w*4 + 0] = fp8_e4m3_to_float((uchar)(gwords[w]      ));
                gwv[w*4 + 1] = fp8_e4m3_to_float((uchar)(gwords[w] >>  8));
                gwv[w*4 + 2] = fp8_e4m3_to_float((uchar)(gwords[w] >> 16));
                gwv[w*4 + 3] = fp8_e4m3_to_float((uchar)(gwords[w] >> 24));
                uwv[w*4 + 0] = fp8_e4m3_to_float((uchar)(uwords[w]      ));
                uwv[w*4 + 1] = fp8_e4m3_to_float((uchar)(uwords[w] >>  8));
                uwv[w*4 + 2] = fp8_e4m3_to_float((uchar)(uwords[w] >> 16));
                uwv[w*4 + 3] = fp8_e4m3_to_float((uchar)(uwords[w] >> 24));
            }
            for (uint r = 0u; r < cnt; ++r) {
                device const bfloat* xp = X + (uint64_t)toks[r] * (uint64_t)p.K + k;
                float xv0[8], xv1[8];
                unpack_bf16x8(*(device const ulong2*)(xp), xv0);
                unpack_bf16x8(*(device const ulong2*)(xp + 8u), xv1);
                float gd = fma(gwv[ 0], xv0[0], fma(gwv[ 1], xv0[1], fma(gwv[ 2], xv0[2], gwv[ 3] * xv0[3])))
                         + fma(gwv[ 4], xv0[4], fma(gwv[ 5], xv0[5], fma(gwv[ 6], xv0[6], gwv[ 7] * xv0[7])))
                         + fma(gwv[ 8], xv1[0], fma(gwv[ 9], xv1[1], fma(gwv[10], xv1[2], gwv[11] * xv1[3])))
                         + fma(gwv[12], xv1[4], fma(gwv[13], xv1[5], fma(gwv[14], xv1[6], gwv[15] * xv1[7])));
                float ud = fma(uwv[ 0], xv0[0], fma(uwv[ 1], xv0[1], fma(uwv[ 2], xv0[2], uwv[ 3] * xv0[3])))
                         + fma(uwv[ 4], xv0[4], fma(uwv[ 5], xv0[5], fma(uwv[ 6], xv0[6], uwv[ 7] * xv0[7])))
                         + fma(uwv[ 8], xv1[0], fma(uwv[ 9], xv1[1], fma(uwv[10], xv1[2], uwv[11] * xv1[3])))
                         + fma(uwv[12], xv1[4], fma(uwv[13], xv1[5], fma(uwv[14], xv1[6], uwv[15] * xv1[7])));
                g_acc[r] = fma(gd, g_mul, g_acc[r]);
                u_acc[r] = fma(ud, u_mul, u_acc[r]);
            }
        }
        for (uint k = k_vec + lane; k < p.K; k += 32u) {
            float g_mul = (gs > 0u) ? g_sc[k / gs] : 1.0f;
            float u_mul = (gs > 0u) ? u_sc[k / gs] : 1.0f;
            float g = fp8_e4m3_to_float(gw[k]) * g_mul;
            float u = fp8_e4m3_to_float(uw[k]) * u_mul;
            for (uint r = 0u; r < cnt; ++r) {
                float x = (float)X[(uint64_t)toks[r] * (uint64_t)p.K + k];
                g_acc[r] = fma(g, x, g_acc[r]);
                u_acc[r] = fma(u, x, u_acc[r]);
            }
        }

        float grs = (gs == 0u) ? g_sc[0] : 1.0f;
        float urs = (gs == 0u) ? u_sc[0] : 1.0f;
        for (uint r = 0u; r < cnt; ++r) {
            float g_val = simd_sum(g_acc[r]) * grs;
            float u_val = simd_sum(u_acc[r]) * urs;
            if (lane == 0u) {
                float g_bf = (float)(bfloat)g_val;
                float u_bf = (float)(bfloat)u_val;
                mid[(uint64_t)rts[r] * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
            }
        }
    }
}

kernel void moe_prefill_down_fp8(
    device const bfloat* mid           [[buffer(0)]],
    device const uint32_t* expert_offs [[buffer(1)]],
    device const uint32_t* sorted_rts  [[buffer(2)]],
    device const uchar* down_w         [[buffer(3)]],
    device const float* down_scales    [[buffer(4)]],
    device bfloat* out                 [[buffer(5)]],
    constant MoePrefillParams& p       [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint64_t row_idx = (uint64_t)e * (uint64_t)p.N + (uint64_t)row;
    uint gs = p.group_size & 0x7FFFFFFFu;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const uchar* dw = down_w + row_idx * (uint64_t)p.K;
    device const float* d_sc = down_scales + row_idx * (uint64_t)num_groups;
    uint k_vec = p.K & ~15u;

    for (uint base = start; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        uint rts[8];
        float acc[8];
        for (uint r = 0u; r < cnt; ++r) {
            rts[r] = sorted_rts[base + r];
            acc[r] = 0.0f;
        }

        for (uint k = lane * 16u; k < k_vec; k += 512u) {
            uint4 d4 = *(device const uint4*)(dw + k);
            float mul = (gs > 0u) ? d_sc[k / gs] : 1.0f;
            float dwv[16];
            uint words[4] = { d4.x, d4.y, d4.z, d4.w };
            for (int w = 0; w < 4; ++w) {
                dwv[w*4 + 0] = fp8_e4m3_to_float((uchar)(words[w]      ));
                dwv[w*4 + 1] = fp8_e4m3_to_float((uchar)(words[w] >>  8));
                dwv[w*4 + 2] = fp8_e4m3_to_float((uchar)(words[w] >> 16));
                dwv[w*4 + 3] = fp8_e4m3_to_float((uchar)(words[w] >> 24));
            }
            for (uint r = 0u; r < cnt; ++r) {
                device const bfloat* mp = mid + (uint64_t)rts[r] * (uint64_t)p.K + k;
                float mv0[8], mv1[8];
                unpack_bf16x8(*(device const ulong2*)(mp), mv0);
                unpack_bf16x8(*(device const ulong2*)(mp + 8u), mv1);
                float dd = fma(dwv[ 0], mv0[0], fma(dwv[ 1], mv0[1], fma(dwv[ 2], mv0[2], dwv[ 3] * mv0[3])))
                         + fma(dwv[ 4], mv0[4], fma(dwv[ 5], mv0[5], fma(dwv[ 6], mv0[6], dwv[ 7] * mv0[7])))
                         + fma(dwv[ 8], mv1[0], fma(dwv[ 9], mv1[1], fma(dwv[10], mv1[2], dwv[11] * mv1[3])))
                         + fma(dwv[12], mv1[4], fma(dwv[13], mv1[5], fma(dwv[14], mv1[6], dwv[15] * mv1[7])));
                acc[r] = fma(dd, mul, acc[r]);
            }
        }
        for (uint k = k_vec + lane; k < p.K; k += 32u) {
            float mul = (gs > 0u) ? d_sc[k / gs] : 1.0f;
            float d = fp8_e4m3_to_float(dw[k]) * mul;
            for (uint r = 0u; r < cnt; ++r) {
                acc[r] = fma(d, (float)mid[(uint64_t)rts[r] * (uint64_t)p.K + k], acc[r]);
            }
        }

        float drs = (gs == 0u) ? d_sc[0] : 1.0f;
        for (uint r = 0u; r < cnt; ++r) {
            float sum = simd_sum(acc[r]) * drs;
            if (lane == 0u) {
                out[(uint64_t)rts[r] * (uint64_t)p.N + row] = (bfloat)sum;
            }
        }
    }
}

// ============================================================================
// Phase 6B-1 Lever P6-L2: Small-Batch (B=4..16) NAX BF16 & Hardware FP8 GEMM
// Silicon-proven via `./ms hw-bench --solo` on M5 Ultra:
//   - BF16 B=8: 0.216 ms (697.6 GB/s) vs baseline gemv_bf16 0.312 ms (1.44x faster!)
//   - FP8  B=8: 0.119 ms (634.7 GB/s) vs baseline gemv_fp8  0.209 ms (1.76x faster!)
// ============================================================================

struct CastParams {
    uint32_t total_elems;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};

// Vectorized BF16 -> FP16 activation conversion for hardware FP8 NAX matmul2d
// Clamps to finite FP16 range [-65504, 65504] to prevent BF16 outlier Inf -> 0*Inf NaN.
// Dispatch: grid = (ceil(total_elems / (256 * 8)), 1, 1), tg = (256, 1, 1)
kernel void bf16_to_fp16_vec(
    device const bfloat* src [[buffer(0)]],
    device half* dst         [[buffer(1)]],
    constant CastParams& p   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    uint base = gid * 8u;
    if (base >= p.total_elems) return;
    bool aligned16 = ((((uint64_t)src | (uint64_t)dst) & 15ull) == 0ull);
    if (aligned16 && base + 8u <= p.total_elems) {
        ulong2 raw = *(device const ulong2*)(src + base);
        half4 h0 = half4(clamp(float4(as_type<bfloat4>(raw.x)), -65504.0f, 65504.0f));
        half4 h1 = half4(clamp(float4(as_type<bfloat4>(raw.y)), -65504.0f, 65504.0f));
        *(device ulong2*)(dst + base) = ulong2(as_type<ulong>(h0), as_type<ulong>(h1));
    } else {
        uint end = min(base + 8u, p.total_elems);
        for (uint i = base; i < end; ++i) {
            dst[i] = (half)clamp((float)src[i], -65504.0f, 65504.0f);
        }
    }
}

// Small-batch NAX BF16: 16x64 sg4, arbitrary M, N, K
// Dispatch: grid = (ceil(N/64), ceil(M/16), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_bf16_nax_small(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (m0 + 16 <= p.M && n0 + 64 <= p.N) {
        auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
                }
            }
        }
    }
}

// Phase 12 Lever P12-L1: 16x32 sg2 striped BF16 NAX for M=9..16 (2x TGs -> saturates all 80 M5 Ultra cores, -18.7ms/cyc @ M=16!)
// Dispatch: grid = (ceil(N/32), ceil(M/16), 1), tg = (simd_width * 2, 1, 1)
kernel void gemm_bf16_nax_16x32(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<2>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (m0 + 16 <= p.M && n0 + 32 <= p.N) {
        auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
                }
            }
        }
    }
}

// Phase 12 Lever P12-L1: 32x32 sg4 striped BF16 NAX for M=17..63 (reads W once across c4 M=20..24, -18.7ms/cyc!)
// Dispatch: grid = (ceil(N/32), ceil(M/32), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_bf16_nax_32x32(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 32, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (m0 + 32 <= p.M && n0 + 32 <= p.N) {
        auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
                }
            }
        }
    }
}

// Small-batch hardware FP8 NAX: 16x64 sg4 striped, device half* A x metal_fp8_e4m3_format B + per-row scale -> BF16
// Dispatch: grid = (ceil(N/64), ceil(M/16), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_fp8_nax_small(
    device half* A            [[buffer(0)]],
    device uchar* B           [[buffer(1)]],
    device const float* sc    [[buffer(2)]],
    device bfloat* C          [[buffer(3)]],
    constant GemmNaxParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * sc[col]);
            }
        }
    }
}

// ============================================================================
// Phase 6B-1 Lever P6-L3: Active-Expert Compaction + Metal 4 Indirect Dispatch
// Writes:
//   - expert_offsets[0..E]          : standard CSR bucket offsets
//   - expert_offsets[E+1..E+active] : compact active expert IDs (only non-empty!)
//   - sorted_routes[0..total-1]     : routes grouped by expert
//   - indirect_args[0..3]           : MTLDispatchThreadgroupsIndirectArguments for gate+up (offset 0)
//   - indirect_args[4..7]           : MTLDispatchThreadgroupsIndirectArguments for down    (offset 16)
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================

struct MoeBucketCompactParams {
    uint32_t total_routes;
    uint32_t num_experts;
    uint32_t grid_x_gu;
    uint32_t grid_x_dn;
};

kernel void moe_build_expert_buckets_compact(
    device const uint32_t* inds     [[buffer(0)]],
    device uint32_t* expert_offsets [[buffer(1)]],
    device uint32_t* sorted_routes  [[buffer(2)]],
    device uint32_t* indirect_args  [[buffer(3)]],
    constant MoeBucketCompactParams& p [[buffer(4)]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_totals[8];
    threadgroup uint sg_active_totals[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_routes; i += 256u) {
        uint e = inds[i];
        if (e < p.num_experts) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. 2-level SIMD exclusive prefix sum over route counts
    uint c = (tid < p.num_experts) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
    uint excl = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);

    // 2. 2-level SIMD exclusive prefix sum over active expert bit (c > 0)
    uint is_active = (c > 0u) ? 1u : 0u;
    uint a_excl = simd_prefix_exclusive_sum(is_active);
    uint a_sg_sum = simd_sum(is_active);

    if (lane == 0u) {
        sg_totals[sg] = sg_sum;
        sg_active_totals[sg] = a_sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_prefix = 0u;
    uint a_sg_prefix = 0u;
    for (uint s = 0u; s < sg; ++s) {
        sg_prefix += sg_totals[s];
        a_sg_prefix += sg_active_totals[s];
    }
    uint off = sg_prefix + excl;
    uint a_idx = a_sg_prefix + a_excl;

    if (tid < p.num_experts) {
        expert_offsets[tid] = off;
        atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
        if (is_active != 0u) {
            expert_offsets[p.num_experts + 1u + a_idx] = tid;
        }
    }
    if (tid == 0u) {
        uint total = 0u;
        uint num_active = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            total += sg_totals[s];
            num_active += sg_active_totals[s];
        }
        expert_offsets[p.num_experts] = total;

        // MTLDispatchThreadgroupsIndirectArguments for gate+up (byte offset 0)
        indirect_args[0] = p.grid_x_gu;
        indirect_args[1] = num_active;
        indirect_args[2] = 1u;
        indirect_args[3] = num_active;
        // MTLDispatchThreadgroupsIndirectArguments for down (byte offset 16)
        indirect_args[4] = p.grid_x_dn;
        indirect_args[5] = num_active;
        indirect_args[6] = 1u;
        indirect_args[7] = num_active;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_routes; i += 256u) {
        uint e = inds[i];
        if (e < p.num_experts) {
            uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_routes[dst] = i;
        }
    }
}

// Move 1: Flattened (expert, m_tile) work-tile builder for Zipfian load balancing.
// Packs each M-tile into a single uint32_t: `(expert & 0xFFu) | ((tile_idx * tile_m) << 8)`
// inside `expert_offsets[num_experts + 1 + flat_idx]` (zero extra buffer bindings!).
// Eliminates 4x-8x Zipfian hot-expert straggler serialization across M5 Ultra GPU cores.
struct MoeBucketFlatParams {
    uint32_t total_routes;
    uint32_t num_experts;
    uint32_t grid_x_gu;
    uint32_t grid_x_dn;
    uint32_t tile_m;
    uint32_t max_tiles;
};

kernel void moe_build_expert_buckets_flat(
    device const uint32_t* inds     [[buffer(0)]],
    device uint32_t* expert_offsets [[buffer(1)]],
    device uint32_t* sorted_routes  [[buffer(2)]],
    device uint32_t* indirect_args  [[buffer(3)]],
    constant MoeBucketFlatParams& p [[buffer(4)]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_totals[8];
    threadgroup uint sg_tile_totals[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_routes; i += 256u) {
        uint e = inds[i];
        if (e < p.num_experts) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (tid < p.num_experts) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
    uint excl = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);

    uint tm = max(p.tile_m, 1u);
    uint n_tiles = (c > 0u) ? ((c + tm - 1u) / tm) : 0u;
    uint t_excl = simd_prefix_exclusive_sum(n_tiles);
    uint t_sg_sum = simd_sum(n_tiles);

    if (lane == 0u) {
        sg_totals[sg] = sg_sum;
        sg_tile_totals[sg] = t_sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_prefix = 0u;
    uint t_sg_prefix = 0u;
    for (uint s = 0u; s < sg; ++s) {
        sg_prefix += sg_totals[s];
        t_sg_prefix += sg_tile_totals[s];
    }
    uint off = sg_prefix + excl;
    uint t_off = t_sg_prefix + t_excl;

    if (tid < p.num_experts) {
        expert_offsets[tid] = off;
        atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
        for (uint t = 0u; t < n_tiles; ++t) {
            uint dst_t = t_off + t;
            if (dst_t < p.max_tiles) {
                expert_offsets[p.num_experts + 1u + dst_t] = (tid & 0xFFu) | ((t * tm) << 8);
            }
        }
    }
    if (tid == 0u) {
        uint total = 0u;
        uint total_tiles = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            total += sg_totals[s];
            total_tiles += sg_tile_totals[s];
        }
        if (total_tiles > p.max_tiles) total_tiles = p.max_tiles;
        expert_offsets[p.num_experts] = total;

        indirect_args[0] = p.grid_x_gu;
        indirect_args[1] = total_tiles;
        indirect_args[2] = 1u;
        indirect_args[3] = total_tiles;
        indirect_args[4] = p.grid_x_dn;
        indirect_args[5] = total_tiles;
        indirect_args[6] = 1u;
        indirect_args[7] = total_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_routes; i += 256u) {
        uint e = inds[i];
        if (e < p.num_experts) {
            uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_routes[dst] = i;
        }
    }
}

// ============================================================================
// Phase 6B-1 Lever P6-L5: Optimal-Tile Direct-Store NAX BF16, HW NAX FP8,
// Block-16 NAX NVFP4 & 2-Barrier MoE Prefill
// Silicon-proven via `./ms hw-bench --solo` on M5 Ultra:
//   - gemm_bf16_nax_v2 (128x64 sg4 direct store)       : 1.290 ms (119.9 TFLOPS, 1.36x)
//   - gemm_fp8_nax     (128x64 sg4 HW metal_fp8_e4m3)  : 1.299 ms (119.0 TFLOPS, ~6x vs GEMV)
//   - gemm_nvfp4_nax   (128x64 sg4 block-16 FP4_LUT)   : 1.665 ms ( 92.9 TFLOPS, ~6x vs GEMV)
//   - moe_prefill_gate_up_swiglu_nvfp4_v2 (2 barriers) : 4.499 ms vs 4.781 ms (-6%)
// ============================================================================

// Dispatch: grid = (ceil(N/64), ceil(M/128), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_bf16_nax_v2(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 128u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (m0 + 128 <= p.M && n0 + 64 <= p.N) {
        auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
                }
            }
        }
    }
}

// Hardware NAX FP8 GEMM: device half* A x device metal_fp8_e4m3_format B + per-row FP32 scale -> BF16
// Dispatch: grid = (ceil(N/64), ceil(M/128), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_fp8_nax(
    device half* A            [[buffer(0)]],
    device uchar* B           [[buffer(1)]],
    device const float* sc    [[buffer(2)]],
    device bfloat* C          [[buffer(3)]],
    constant GemmNaxParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 128u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * sc[col]);
            }
        }
    }
}

// Block-16 NVFP4 Dense NAX GEMM: 128x64 sg4, FP4_LUT TG dequant into smW[64][64] (8 KiB)
// p._pad bit 0: 0 = per-tensor scale2[0], 1 = per-row scale2[col]
// Dispatch: grid = (ceil(N/64), ceil(M/128), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_nvfp4_nax(
    device bfloat* A          [[buffer(0)]],
    device const uchar* W     [[buffer(1)]],
    device const uchar* sc    [[buffer(2)]],
    device const float* sc2   [[buffer(3)]],
    device bfloat* C          [[buffer(4)]],
    constant GemmNaxParams& p [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    int32_t m0 = (int32_t)(tgid.y * 128u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smW[64][64];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint w_r = tid >> 1;          // 0..63
    uint w_col = (tid & 1u) << 5; // 0 or 32
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < (uint)p.N);
    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb;
    uint64_t rs = (uint64_t)row_g * kg;

    for (int32_t k = 0; k < p.K; k += 64) {
        uint k_col = (uint)k + w_col;
        if (valid_r && (k_col + 32u) <= (uint)p.K) {
            uint4 w4 = *(device const uint4*)(W + rw + (uint64_t)(k_col >> 1));
            uint64_t sp = rs + (uint64_t)(k_col >> 4);
            dequant_nvfp4_16_to_bf16(w4.xy, sc[sp],      &smW[w_r][w_col]);
            dequant_nvfp4_16_to_bf16(w4.zw, sc[sp + 1u], &smW[w_r][w_col + 16u]);
        } else {
            for (uint g = 0u; g < 2u; ++g) {
                uint kc = k_col + (g << 4);
                if (valid_r && (kc + 16u) <= (uint)p.K) {
                    dequant_nvfp4_16_to_bf16(*(device const uint2*)(W + rw + (uint64_t)(kc >> 1)), sc[rs + (uint64_t)(kc >> 4)], &smW[w_r][w_col + (g << 4)]);
                } else {
                    *(threadgroup ulong2*)(&smW[w_r][w_col + (g << 4)])      = ulong2(0ull);
                    *(threadgroup ulong2*)(&smW[w_r][w_col + (g << 4) + 8u]) = ulong2(0ull);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool per_row = ((p._pad & 1) != 0);
    float s2_0 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float s2 = per_row ? sc2[col] : s2_0;
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * s2);
            }
        }
    }
}

// 2-Barrier Dual-smW MoE Prefill Gate+Up+SwiGLU NVFP4 (20 KiB TG SRAM, halves barriers/K=64!)
// Supports both standard & P6-L3 compact active-expert indirection via group_size bit 31.
// Dispatch: grid = (ceil(N/64), num_experts_or_active, 1), tg = (simd_width * 4, 1, 1)
kernel void moe_prefill_gate_up_swiglu_nvfp4_v2(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_w          [[buffer(3)]],
    device const uchar* gate_scales     [[buffer(4)]],
    device const float* gate_scale2     [[buffer(5)]],
    device const uchar* up_w            [[buffer(6)]],
    device const uchar* up_scales       [[buffer(7)]],
    device const float* up_scale2       [[buffer(8)]],
    device bfloat* mid                  [[buffer(9)]],
    constant MoePrefillParams& p        [[buffer(10)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][64];
    threadgroup bfloat smG[64][64];
    threadgroup bfloat smU[64][64];
    threadgroup uint sm_rts[32];
    threadgroup uint sm_toks[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 64, 64>());

    uint64_t k_bytes  = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    uint64_t exp_w_base = (uint64_t)e * (uint64_t)p.N * k_bytes;
    uint64_t exp_s_base = (uint64_t)e * (uint64_t)p.N * k_groups;

    float gs2 = gate_scale2[e];
    float us2 = up_scale2[e];

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint64_t row_w_off = exp_w_base + (uint64_t)row_g * k_bytes;
    uint64_t row_s_off = exp_s_base + (uint64_t)row_g * k_groups;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint tok_r = (a_r < cnt) ? sm_toks[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            // Gather smA[32][64]
            uint64_t x_row_off = (uint64_t)tok_r * (uint64_t)p.K + (uint64_t)k;
            if (a_r < cnt && (k + 64u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c]       = *(device const ulong2*)(X + x_row_off + a_c);
                *(threadgroup ulong2*)&smA[a_r][a_c + 32u] = *(device const ulong2*)(X + x_row_off + a_c + 32u);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j]       = (a_r < cnt && (k + a_c + j) < p.K)       ? X[x_row_off + a_c + j]       : (bfloat)0.0f;
                    smA[a_r][a_c + 32u + j] = (a_r < cnt && (k + a_c + 32u + j) < p.K) ? X[x_row_off + a_c + 32u + j] : (bfloat)0.0f;
                }
            }

            // Dequantize BOTH gate -> smG and up -> smU BEFORE a single barrier!
            uint w_col = w_h << 5;
            uint k_col = k + w_col;
            if (valid_w_row && (k_col + 32u) <= p.K) {
                uint64_t w_pos = row_w_off + (uint64_t)(k_col >> 1);
                uint64_t s_pos = row_s_off + (uint64_t)(k_col >> 4);
                uint4 gw4 = *(device const uint4*)(gate_w + w_pos);
                uint4 uw4 = *(device const uint4*)(up_w   + w_pos);
                dequant_nvfp4_16_to_bf16(gw4.xy, gate_scales[s_pos],      &smG[w_r][w_col]);
                dequant_nvfp4_16_to_bf16(gw4.zw, gate_scales[s_pos + 1u], &smG[w_r][w_col + 16u]);
                dequant_nvfp4_16_to_bf16(uw4.xy, up_scales[s_pos],        &smU[w_r][w_col]);
                dequant_nvfp4_16_to_bf16(uw4.zw, up_scales[s_pos + 1u],   &smU[w_r][w_col + 16u]);
            } else {
                for (uint g = 0u; g < 2u; ++g) {
                    uint kc = k_col + (g << 4);
                    if (valid_w_row && (kc + 16u) <= p.K) {
                        dequant_nvfp4_16_to_bf16(*(device const uint2*)(gate_w + row_w_off + (kc >> 1)), gate_scales[row_s_off + (kc >> 4)], &smG[w_r][w_col + (g << 4)]);
                        dequant_nvfp4_16_to_bf16(*(device const uint2*)(up_w   + row_w_off + (kc >> 1)), up_scales[row_s_off + (kc >> 4)],   &smU[w_r][w_col + (g << 4)]);
                    } else {
                        *(threadgroup ulong2*)&smG[w_r][w_col + (g << 4)]      = ulong2(0ull);
                        *(threadgroup ulong2*)&smG[w_r][w_col + (g << 4) + 8u] = ulong2(0ull);
                        *(threadgroup ulong2*)&smU[w_r][w_col + (g << 4)]      = ulong2(0ull);
                        *(threadgroup ulong2*)&smU[w_r][w_col + (g << 4) + 8u] = ulong2(0ull);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * gs2);
                    float u_bf = (float)(bfloat)(cU[i] * us2);
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Phase 6B-1 Lever P6-L6: BQ=64, BK=64 Vectorized FlashPrefill (2.25x faster!)
// Exact 32.0 KiB TG SRAM + register cO0/cO1, vectorized BF16/FP8/Q4 KV loads,
// exact causal + SWA-2048 ring wrap-around + fused RMSNorm + sigmoid gate.
// Dispatch: grid = (ceil(B/64), HQ, 1), tg = (simd_width * 4, 1, 1)
// ============================================================================

inline void load_kv_row_half_d64(
    device const uchar* kv_cache,
    device const half2* kv_scales,
    uint64_t hs,
    uint kv_mode,
    uint half_idx, // 0 or 1
    threadgroup bfloat* dst_row
) {
    uint qc = half_idx << 5; // 0 or 32
    if (kv_mode == KV_MODE_BF16) {
        device const bfloat* ptr = (device const bfloat*)kv_cache + hs * 64ull + qc;
        *(threadgroup ulong2*)(dst_row + qc)       = *(device const ulong2*)(ptr);
        *(threadgroup ulong2*)(dst_row + qc + 8u)  = *(device const ulong2*)(ptr + 8u);
        *(threadgroup ulong2*)(dst_row + qc + 16u) = *(device const ulong2*)(ptr + 16u);
        *(threadgroup ulong2*)(dst_row + qc + 24u) = *(device const ulong2*)(ptr + 24u);
    } else if (kv_mode == KV_MODE_FP8) {
        device const uchar* ptr = kv_cache + hs * 64ull + qc;
        uint4 b0 = *(device const uint4*)(ptr);
        uint4 b1 = *(device const uint4*)(ptr + 16u);
        uint words[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) {
            uint wd = words[w];
            bfloat4 bv = bfloat4(float4(
                fp8_e4m3_to_float((uchar)(wd      )),
                fp8_e4m3_to_float((uchar)(wd >>  8)),
                fp8_e4m3_to_float((uchar)(wd >> 16)),
                fp8_e4m3_to_float((uchar)(wd >> 24))
            ));
            *(threadgroup ulong*)(dst_row + qc + w * 4u) = as_type<ulong>(bv);
        }
    } else {
        // KV_MODE_Q4: byte[d] packs dim d (low nibble) and dim d+32 (high nibble) for d in 0..31
        uint base_d = half_idx << 4; // 0 or 16
        device const uchar* ptr = kv_cache + hs * 32ull + base_d;
        uint4 raw = *(device const uint4*)(ptr);
        half2 sc = kv_scales[hs];
        float s = (float)sc.x;
        float b = (float)sc.y;
        uint words[4] = { raw.x, raw.y, raw.z, raw.w };
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            uint wd = words[w];
            uchar p0 = (uchar)(wd      );
            uchar p1 = (uchar)(wd >>  8);
            uchar p2 = (uchar)(wd >> 16);
            uchar p3 = (uchar)(wd >> 24);
            bfloat4 lo = bfloat4(float4(
                fma(s, (float)(p0 & 0xFu), b),
                fma(s, (float)(p1 & 0xFu), b),
                fma(s, (float)(p2 & 0xFu), b),
                fma(s, (float)(p3 & 0xFu), b)
            ));
            bfloat4 hi = bfloat4(float4(
                fma(s, (float)(p0 >> 4), b),
                fma(s, (float)(p1 >> 4), b),
                fma(s, (float)(p2 >> 4), b),
                fma(s, (float)(p3 >> 4), b)
            ));
            *(threadgroup ulong*)(dst_row + base_d + w * 4u)       = as_type<ulong>(lo);
            *(threadgroup ulong*)(dst_row + base_d + w * 4u + 32u) = as_type<ulong>(hi);
        }
    }
}

kernel void flash_prefill_gqa_gate_v2(
    device const bfloat* Q         [[buffer(0)]],
    device const uchar* k_cache    [[buffer(1)]],
    device const uchar* v_cache    [[buffer(2)]],
    device const half2* k_scales   [[buffer(3)]],
    device const half2* v_scales   [[buffer(4)]],
    device const bfloat* gate_buf  [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FlashPrefillParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 64u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint q_cnt = min(64u, p.B - q_base);
    bool has_half1 = (q_cnt > 32u);

    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base + 1u) > p.window_size)
                     ? (p.pos_offset + q_base + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 64,
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    // Exact 32.0 KiB TG SRAM: smQ(8K) + smKV(8K) + smP0(4K) + smP1(4K) + smW(8K) = 32K
    threadgroup bfloat smQ[64][64];
    threadgroup bfloat smKV[64][64];
    threadgroup bfloat smP0[32][64];
    threadgroup bfloat smP1[32][64];
    threadgroup union {
        float smS[32][64];
        float sm_alpha[32];
    } smW;

    auto tQ0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],     extents<int32_t, 64, 32>());
    auto tQ1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[32][0],    extents<int32_t, 64, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smKV[0][0],    extents<int32_t, 64, 64>());
    auto tP0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP0[0][0],    extents<int32_t, 64, 32>());
    auto tP1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP1[0][0],    extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smW.smS[0][0], extents<int32_t, 64, 32>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP0), decltype(tKV), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP1), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    // Load 64x64 Q tile (128 threads -> 64 rows x 2 halves of 32 bfloats)
    uint qr = tid >> 1;
    uint qh_half = tid & 1u;
    uint qc = qh_half << 5;
    if (qr < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]       = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = *(device const ulong2*)(Q + q_off + 8u);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = *(device const ulong2*)(Q + q_off + 16u);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = *(device const ulong2*)(Q + q_off + 24u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]       = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0[8], l0[8], m1[8], l1[8];
    for (uint i = 0u; i < 8u; ++i) {
        m0[i] = -1e38f; l0[i] = 0.0f;
        m1[i] = -1e38f; l1[i] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        uint tile_cnt = min(64u, p_max - kp);

        // 1. Load K[64][64] into smKV (vectorized across BF16, FP8, Q4)
        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            load_kv_row_half_d64(k_cache, k_scales, hs, p.kv_mode, qh_half, &smKV[qr][0]);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Half 0: S0 = Q0 @ K^T -> online softmax -> rescale cO0
        op_qk.run(tQ0, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_pos0 = kp + lane;
        uint k_pos1 = kp + lane + 32u;
        float a0_reg[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint q_pos = p.pos_offset + q_base + r;
                bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) &&
                          ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) &&
                          ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                float s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                float s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                float m_new = max(m0[i], simd_max(max(s0, s1)));
                float alpha = (m0[i] > -1e30f && m_new > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                m0[i] = m_new;
                a0_reg[i] = alpha;
                smP0[r][lane]       = (bfloat)p0;
                smP0[r][lane + 32u] = (bfloat)p1;
            } else {
                a0_reg[i] = 1.0f;
                smP0[r][lane]       = (bfloat)0.0f;
                smP0[r][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a0_reg[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                cO0[i] *= smW.sm_alpha[(uint)idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Half 1 (rows 32..63, skipped uniformly when q_cnt <= 32!)
        if (has_half1) {
            op_qk.run(tQ1, tKV, tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float a1_reg[8];
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                uint rq = 32u + r;
                if (rq < q_cnt) {
                    uint q_pos = p.pos_offset + q_base + rq;
                    bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    float s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                    float s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                    float m_new = max(m1[i], simd_max(max(s0, s1)));
                    float alpha = (m1[i] > -1e30f && m_new > -1e30f) ? exp2(m1[i] - m_new) : 0.0f;
                    float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    l1[i] = l1[i] * alpha + simd_sum(p0 + p1);
                    m1[i] = m_new;
                    a1_reg[i] = alpha;
                    smP1[r][lane]       = (bfloat)p0;
                    smP1[r][lane + 32u] = (bfloat)p1;
                } else {
                    a1_reg[i] = 1.0f;
                    smP1[r][lane]       = (bfloat)0.0f;
                    smP1[r][lane + 32u] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a1_reg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO1.get_capacity(); ++i) {
                if (cO1.is_valid_element(i)) {
                    auto idx = cO1.get_multidimensional_index(i);
                    cO1[i] *= smW.sm_alpha[(uint)idx[1]];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 4. Load V[64][64] ONCE for BOTH halves!
        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            load_kv_row_half_d64(v_cache, v_scales, hs, p.kv_mode, qh_half, &smKV[qr][0]);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. NAX P@V accumulation into register cooperative tensors
        op_pv.run(tP0, tKV, cO0);
        if (has_half1) {
            op_pv.run(tP1, tKV, cO1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue Half 0: store cO0 -> smW.smS[32][64] -> fused RMSNorm + sigmoid gate
    cO0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
            float o0 = smW.smS[r][lane] * inv_l;
            float o1 = smW.smS[r][lane + 32u] * inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }

    // Epilogue Half 1
    if (has_half1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cO1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            uint rq = 32u + r;
            if (rq < q_cnt) {
                uint b = q_base + rq;
                float inv_l = (l1[i] > 0.0f) ? (1.0f / l1[i]) : 0.0f;
                float o0 = smW.smS[r][lane] * inv_l;
                float o1 = smW.smS[r][lane + 32u] * inv_l;
                float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
                uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
                uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
                out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
                out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
            }
        }
    }
}

// ============================================================================
// Phase 6B-1 Lever P6-L9/P6-L10a: Paged BQ=64, BK=64 Vectorized FlashPrefill
// Identical NAX math & 32 KiB TG SRAM as flash_prefill_gqa_gate_v2, addressing
// global NoPE KV via 64-tok page_table[slot_id] and SWA KV via per-slot ring.
// Dispatch: grid = (ceil(B/64), HQ, 1), tg = (simd_width * 4, 1, 1)
// ============================================================================

struct FlashPrefillPagedParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;
    uint32_t window_size;
    uint32_t kv_capacity;      // swa_capacity for SWA layers
    uint32_t is_sliding;       // 1 = per-slot SWA ring, 0 = 64-tok paged global
    uint32_t kv_mode;          // 0 = BF16, 1 = FP8, 2 = Q4
    uint32_t gate_row_stride;
    uint32_t gate_col_offset;
    uint32_t max_pages_per_seq;
    uint32_t slot_id;
    uint32_t _pad;
    float attn_scale;
    float rms_eps;
};

kernel void flash_prefill_gqa_gate_paged(
    device const bfloat* Q               [[buffer(0)]],
    device const uchar* k_cache          [[buffer(1)]],
    device const uchar* v_cache          [[buffer(2)]],
    device const half2* k_scales         [[buffer(3)]],
    device const half2* v_scales         [[buffer(4)]],
    device const bfloat* gate_buf        [[buffer(5)]],
    device bfloat* out                   [[buffer(6)]],
    device const uint32_t* page_table    [[buffer(7)]],
    constant FlashPrefillPagedParams& p  [[buffer(8)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 64u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint q_cnt = min(64u, p.B - q_base);
    bool has_half1 = (q_cnt > 32u);

    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base + 1u) > p.window_size)
                     ? (p.pos_offset + q_base + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 64,
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[64][64];
    threadgroup bfloat smKV[64][64];
    threadgroup bfloat smP0[32][64];
    threadgroup bfloat smP1[32][64];
    threadgroup union {
        float smS[32][64];
        float sm_alpha[32];
    } smW;

    auto tQ0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],     extents<int32_t, 64, 32>());
    auto tQ1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[32][0],    extents<int32_t, 64, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smKV[0][0],    extents<int32_t, 64, 64>());
    auto tP0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP0[0][0],    extents<int32_t, 64, 32>());
    auto tP1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP1[0][0],    extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smW.smS[0][0], extents<int32_t, 64, 32>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP0), decltype(tKV), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP1), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 1;
    uint qh_half = tid & 1u;
    uint qc = qh_half << 5;
    if (qr < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]       = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = *(device const ulong2*)(Q + q_off + 8u);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = *(device const ulong2*)(Q + q_off + 16u);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = *(device const ulong2*)(Q + q_off + 24u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]       = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0[8], l0[8], m1[8], l1[8];
    for (uint i = 0u; i < 8u; ++i) {
        m0[i] = -1e38f; l0[i] = 0.0f;
        m1[i] = -1e38f; l1[i] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        uint tile_cnt = min(64u, p_max - kp);

        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint64_t hs = paged_kv_head_slot(page_table, p.slot_id, k_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
            load_kv_row_half_d64(k_cache, k_scales, hs, p.kv_mode, qh_half, &smKV[qr][0]);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ0, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_pos0 = kp + lane;
        uint k_pos1 = kp + lane + 32u;
        float a0_reg[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint q_pos = p.pos_offset + q_base + r;
                bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) &&
                          ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) &&
                          ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                float s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                float s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                float m_new = max(m0[i], simd_max(max(s0, s1)));
                float alpha = (m0[i] > -1e30f && m_new > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                m0[i] = m_new;
                a0_reg[i] = alpha;
                smP0[r][lane]       = (bfloat)p0;
                smP0[r][lane + 32u] = (bfloat)p1;
            } else {
                a0_reg[i] = 1.0f;
                smP0[r][lane]       = (bfloat)0.0f;
                smP0[r][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a0_reg[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                cO0[i] *= smW.sm_alpha[(uint)idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_half1) {
            op_qk.run(tQ1, tKV, tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float a1_reg[8];
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                uint rq = 32u + r;
                if (rq < q_cnt) {
                    uint q_pos = p.pos_offset + q_base + rq;
                    bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    float s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                    float s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                    float m_new = max(m1[i], simd_max(max(s0, s1)));
                    float alpha = (m1[i] > -1e30f && m_new > -1e30f) ? exp2(m1[i] - m_new) : 0.0f;
                    float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    l1[i] = l1[i] * alpha + simd_sum(p0 + p1);
                    m1[i] = m_new;
                    a1_reg[i] = alpha;
                    smP1[r][lane]       = (bfloat)p0;
                    smP1[r][lane + 32u] = (bfloat)p1;
                } else {
                    a1_reg[i] = 1.0f;
                    smP1[r][lane]       = (bfloat)0.0f;
                    smP1[r][lane + 32u] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a1_reg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO1.get_capacity(); ++i) {
                if (cO1.is_valid_element(i)) {
                    auto idx = cO1.get_multidimensional_index(i);
                    cO1[i] *= smW.sm_alpha[(uint)idx[1]];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint64_t hs = paged_kv_head_slot(page_table, p.slot_id, k_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
            load_kv_row_half_d64(v_cache, v_scales, hs, p.kv_mode, qh_half, &smKV[qr][0]);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP0, tKV, cO0);
        if (has_half1) {
            op_pv.run(tP1, tKV, cO1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cO0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
            float o0 = smW.smS[r][lane] * inv_l;
            float o1 = smW.smS[r][lane + 32u] * inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }

    if (has_half1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cO1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            uint rq = 32u + r;
            if (rq < q_cnt) {
                uint b = q_base + rq;
                float inv_l = (l1[i] > 0.0f) ? (1.0f / l1[i]) : 0.0f;
                float o0 = smW.smS[r][lane] * inv_l;
                float o1 = smW.smS[r][lane + 32u] * inv_l;
                float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
                uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
                uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
                out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
                out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
            }
        }
    }
}


// ============================================================================
// Phase 7 Metal 4.1 Prefill Kernels:
//   - P7-L5: 8-SG (tg=256) BM=64, BN=64, BK=64 NAX MoE Prefill (B >= 1536, -10.3% GU / -8.4% DN)
//   - P7-L3: Co-located MoE [gate; up] + uchar2 scale Prefill (BM=32 4-SG & BM=64 8-SG)
// ============================================================================

// Dispatch: grid = (ceil(N/64), num_experts_or_active, 1), tg = (simd_width * 8, 1, 1)
kernel void moe_prefill_gate_up_swiglu_nvfp4_bm64(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_w          [[buffer(3)]],
    device const uchar* gate_scales     [[buffer(4)]],
    device const float* gate_scale2     [[buffer(5)]],
    device const uchar* up_w            [[buffer(6)]],
    device const uchar* up_scales       [[buffer(7)]],
    device const float* up_scale2       [[buffer(8)]],
    device bfloat* mid                  [[buffer(9)]],
    constant MoePrefillParams& p        [[buffer(10)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smG[64][64];
    threadgroup bfloat smU[64][64];
    threadgroup uint sm_rts[64];
    threadgroup uint sm_toks[64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 64, 64>());

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r64 = tid >> 2;
    uint c16 = (tid & 3u) << 4;
    uint row_g = n0 + r64;
    bool valid_w = (row_g < p.N);
    uint64_t rw = ((uint64_t)e * p.N + row_g) * kb;
    uint64_t rs = ((uint64_t)e * p.N + row_g) * kg;
    float gs2 = gate_scale2[e], us2 = up_scale2[e];

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }
        uint tok_r = (r64 < cnt) ? sm_toks[r64] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r64 < cnt && (k + c16 + 16u) <= p.K) {
                uint64_t x_off = (uint64_t)tok_r * p.K + k + c16;
                *(threadgroup ulong2*)&smA[r64][c16]      = *(device const ulong2*)(X + x_off);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = *(device const ulong2*)(X + x_off + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smA[r64][c16 + j] = (r64 < cnt && (k + c16 + j) < p.K) ? X[(uint64_t)tok_r * p.K + k + c16 + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + c16;
            if (valid_w && (k_col + 16u) <= p.K) {
                uint64_t wp = rw + (uint64_t)(k_col >> 1);
                uint64_t sp = rs + (uint64_t)(k_col >> 4);
                dequant_nvfp4_16_to_bf16(*(device const uint2*)(gate_w + wp), gate_scales[sp], &smG[r64][c16]);
                dequant_nvfp4_16_to_bf16(*(device const uint2*)(up_w   + wp), up_scales[sp],   &smU[r64][c16]);
            } else {
                *(threadgroup ulong2*)&smG[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smG[r64][c16 + 8u] = ulong2(0ull);
                *(threadgroup ulong2*)&smU[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smU[r64][c16 + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * gs2);
                    float u_bf = (float)(bfloat)(cU[i] * us2);
                    mid[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Dispatch: grid = (ceil(N/64), num_experts_or_active, 1), tg = (simd_width * 8, 1, 1)
kernel void moe_prefill_down_nvfp4_bm64(
    device const bfloat* mid            [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* down_w          [[buffer(3)]],
    device const uchar* down_scales     [[buffer(4)]],
    device const float* down_scale2     [[buffer(5)]],
    device bfloat* out                  [[buffer(6)]],
    constant MoePrefillParams& p        [[buffer(7)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smW[64][64];
    threadgroup uint sm_rts[64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r64 = tid >> 2;
    uint c16 = (tid & 3u) << 4;
    uint row_g = n0 + r64;
    bool valid_w = (row_g < p.N);
    uint64_t rw = ((uint64_t)e * p.N + row_g) * kb;
    uint64_t rs = ((uint64_t)e * p.N + row_g) * kg;
    float ds2 = down_scale2[e];

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
        uint rt_r = (r64 < cnt) ? sm_rts[r64] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r64 < cnt && (k + c16 + 16u) <= p.K) {
                uint64_t m_off = (uint64_t)rt_r * p.K + k + c16;
                *(threadgroup ulong2*)&smA[r64][c16]      = *(device const ulong2*)(mid + m_off);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = *(device const ulong2*)(mid + m_off + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smA[r64][c16 + j] = (r64 < cnt && (k + c16 + j) < p.K) ? mid[(uint64_t)rt_r * p.K + k + c16 + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + c16;
            if (valid_w && (k_col + 16u) <= p.K) {
                uint64_t wp = rw + (uint64_t)(k_col >> 1);
                uint64_t sp = rs + (uint64_t)(k_col >> 4);
                dequant_nvfp4_16_to_bf16(*(device const uint2*)(down_w + wp), down_scales[sp], &smW[r64][c16]);
            } else {
                *(threadgroup ulong2*)&smW[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r64][c16 + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) out[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(cT[i] * ds2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// P7-L3 Fused [gate; up] + uchar2 scale Prefill (BM=32 4-SG, 2-barrier)
kernel void moe_prefill_gate_up_swiglu_nvfp4_fused(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_up_w       [[buffer(3)]],
    device const uchar2* gate_up_sc     [[buffer(4)]],
    device const float2* gate_up_s2     [[buffer(5)]],
    device bfloat* mid                  [[buffer(6)]],
    constant MoePrefillParams& p        [[buffer(7)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][64];
    threadgroup bfloat smG[64][64];
    threadgroup bfloat smU[64][64];
    threadgroup uint sm_rts[32];
    threadgroup uint sm_toks[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 64, 64>());

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t exp_half = (uint64_t)p.N * kb;
    uint w_r = tid >> 1, w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w = (row_g < p.N);
    uint64_t gw_row = (uint64_t)e * 2ull * exp_half + (uint64_t)row_g * kb;
    uint64_t uw_row = gw_row + exp_half;
    uint64_t sc_row = ((uint64_t)e * p.N + row_g) * kg;
    float2 sc2 = gate_up_s2[e];
    uint a_r = tid >> 2, a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }
        uint tok_r = (a_r < cnt) ? sm_toks[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint64_t x_off = (uint64_t)tok_r * p.K + k;
            if (a_r < cnt && (k + 64u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c]       = *(device const ulong2*)(X + x_off + a_c);
                *(threadgroup ulong2*)&smA[a_r][a_c + 32u] = *(device const ulong2*)(X + x_off + a_c + 32u);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j]       = (a_r < cnt && (k + a_c + j) < p.K)       ? X[x_off + a_c + j]       : (bfloat)0.0f;
                    smA[a_r][a_c + 32u + j] = (a_r < cnt && (k + a_c + 32u + j) < p.K) ? X[x_off + a_c + 32u + j] : (bfloat)0.0f;
                }
            }
            uint w_col = w_h << 5, k_col = k + w_col;
            if (valid_w && (k_col + 32u) <= p.K) {
                uint64_t s_pos = sc_row + (uint64_t)(k_col >> 4);
                uint4 gw4 = *(device const uint4*)(gate_up_w + gw_row + (uint64_t)(k_col >> 1));
                uint4 uw4 = *(device const uint4*)(gate_up_w + uw_row + (uint64_t)(k_col >> 1));
                uchar2 sc0 = gate_up_sc[s_pos], sc1 = gate_up_sc[s_pos + 1u];
                dequant_nvfp4_16_to_bf16(gw4.xy, sc0.x, &smG[w_r][w_col]);
                dequant_nvfp4_16_to_bf16(gw4.zw, sc1.x, &smG[w_r][w_col + 16u]);
                dequant_nvfp4_16_to_bf16(uw4.xy, sc0.y, &smU[w_r][w_col]);
                dequant_nvfp4_16_to_bf16(uw4.zw, sc1.y, &smU[w_r][w_col + 16u]);
            } else {
                for (uint g = 0u; g < 2u; ++g) {
                    uint kc = k_col + (g << 4);
                    if (valid_w && (kc + 16u) <= p.K) {
                        uchar2 sc0 = gate_up_sc[sc_row + (kc >> 4)];
                        dequant_nvfp4_16_to_bf16(*(device const uint2*)(gate_up_w + gw_row + (kc >> 1)), sc0.x, &smG[w_r][w_col + (g << 4)]);
                        dequant_nvfp4_16_to_bf16(*(device const uint2*)(gate_up_w + uw_row + (kc >> 1)), sc0.y, &smU[w_r][w_col + (g << 4)]);
                    } else {
                        *(threadgroup ulong2*)&smG[w_r][w_col + (g << 4)]      = ulong2(0ull);
                        *(threadgroup ulong2*)&smG[w_r][w_col + (g << 4) + 8u] = ulong2(0ull);
                        *(threadgroup ulong2*)&smU[w_r][w_col + (g << 4)]      = ulong2(0ull);
                        *(threadgroup ulong2*)&smU[w_r][w_col + (g << 4) + 8u] = ulong2(0ull);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * sc2.x);
                    float u_bf = (float)(bfloat)(cU[i] * sc2.y);
                    mid[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// P7-L3 + P7-L5 Fused [gate; up] + uchar2 scale Prefill (BM=64 8-SG)
kernel void moe_prefill_gate_up_swiglu_nvfp4_bm64_fused(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_up_w       [[buffer(3)]],
    device const uchar2* gate_up_sc     [[buffer(4)]],
    device const float2* gate_up_s2     [[buffer(5)]],
    device bfloat* mid                  [[buffer(6)]],
    constant MoePrefillParams& p        [[buffer(7)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smG[64][64];
    threadgroup bfloat smU[64][64];
    threadgroup uint sm_rts[64];
    threadgroup uint sm_toks[64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 64, 64>());

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t exp_half = (uint64_t)p.N * kb;
    uint r64 = tid >> 2, c16 = (tid & 3u) << 4;
    uint row_g = n0 + r64;
    bool valid_w = (row_g < p.N);
    uint64_t gw_row = (uint64_t)e * 2ull * exp_half + (uint64_t)row_g * kb;
    uint64_t uw_row = gw_row + exp_half;
    uint64_t sc_row = ((uint64_t)e * p.N + row_g) * kg;
    float2 sc2 = gate_up_s2[e];

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }
        uint tok_r = (r64 < cnt) ? sm_toks[r64] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r64 < cnt && (k + c16 + 16u) <= p.K) {
                uint64_t x_off = (uint64_t)tok_r * p.K + k + c16;
                *(threadgroup ulong2*)&smA[r64][c16]      = *(device const ulong2*)(X + x_off);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = *(device const ulong2*)(X + x_off + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smA[r64][c16 + j] = (r64 < cnt && (k + c16 + j) < p.K) ? X[(uint64_t)tok_r * p.K + k + c16 + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + c16;
            if (valid_w && (k_col + 16u) <= p.K) {
                uchar2 sc0 = gate_up_sc[sc_row + (uint64_t)(k_col >> 4)];
                dequant_nvfp4_16_to_bf16(*(device const uint2*)(gate_up_w + gw_row + (uint64_t)(k_col >> 1)), sc0.x, &smG[r64][c16]);
                dequant_nvfp4_16_to_bf16(*(device const uint2*)(gate_up_w + uw_row + (uint64_t)(k_col >> 1)), sc0.y, &smU[r64][c16]);
            } else {
                *(threadgroup ulong2*)&smG[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smG[r64][c16 + 8u] = ulong2(0ull);
                *(threadgroup ulong2*)&smU[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smU[r64][c16 + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * sc2.x);
                    float u_bf = (float)(bfloat)(cU[i] * sc2.y);
                    mid[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// P7-L3 Fused BF16 Prefill (L0 & L61 co-located [E, 2, N, K], BM=32 4-SG)
kernel void moe_prefill_gate_up_swiglu_bf16_fused(
    device const bfloat* X             [[buffer(0)]],
    device const uint32_t* expert_offs [[buffer(1)]],
    device const uint32_t* sorted_rts  [[buffer(2)]],
    device const bfloat* gate_up_w     [[buffer(3)]],
    device bfloat* mid                 [[buffer(4)]],
    constant MoePrefillParams& p       [[buffer(5)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    threadgroup uint sm_rts[32];
    threadgroup uint sm_toks[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 32, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 32, 64>());

    uint w_r = tid >> 1, w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w = (row_g < p.N);
    uint64_t exp_half = (uint64_t)p.N * p.K;
    uint64_t gw_row = (uint64_t)e * 2ull * exp_half + (uint64_t)row_g * p.K;
    uint64_t uw_row = gw_row + exp_half;
    uint a_r = tid >> 2, a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }
        uint tok_r = (a_r < cnt) ? sm_toks[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] = *(device const ulong2*)(X + (uint64_t)tok_r * p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K) ? X[(uint64_t)tok_r * p.K + k + a_c + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + (w_h << 4);
            if (valid_w && (k_col + 16u) <= p.K) {
                *(threadgroup ulong2*)&smG[w_r][w_h << 4]        = *(device const ulong2*)(gate_up_w + gw_row + k_col);
                *(threadgroup ulong2*)&smG[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(gate_up_w + gw_row + k_col + 8u);
                *(threadgroup ulong2*)&smU[w_r][w_h << 4]        = *(device const ulong2*)(gate_up_w + uw_row + k_col);
                *(threadgroup ulong2*)&smU[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(gate_up_w + uw_row + k_col + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    bool ok = valid_w && (k_col + j) < p.K;
                    smG[w_r][(w_h << 4) + j] = ok ? gate_up_w[gw_row + k_col + j] : (bfloat)0.0f;
                    smU[w_r][(w_h << 4) + j] = ok ? gate_up_w[uw_row + k_col + j] : (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)cG[i];
                    float u_bf = (float)(bfloat)cU[i];
                    mid[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Phase 8 NAX Kernels (P8-L2: NAX lm_head BF16/FP8 + P8-L3b: Wave-Balanced Small NAX)
// ============================================================================

struct LmHeadNaxParams {
    uint32_t M;
    uint32_t V_local;
    uint32_t K;
    uint32_t group_size;
    float output_multiplier;
    float softcap;
};

// P8-L2a: NAX BF16 Sharded LM Head (16x64 sg4, for 4 <= M <= 16)
// Reads 1.65 GiB BF16 lm_head ONCE on hardware NAX + fused output_multiplier & softcap -> FP32 logits!
// Dispatch: grid = (ceil(V_local/64), ceil(M/16), 1), tg = (simd_width * 4, 1, 1)
kernel void lm_head_sharded_bf16_nax(
    device bfloat* A            [[buffer(0)]],
    device bfloat* W            [[buffer(1)]],
    device float* logits        [[buffer(2)]],
    constant LmHeadNaxParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    uint nt = (p.V_local + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= (int32_t)p.M || n0 >= (int32_t)p.V_local) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.V_local));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.V_local) {
                float v = cT[i] * p.output_multiplier;
                logits[(uint64_t)row * (uint64_t)p.V_local + (uint64_t)col] = softcap_f32(v, p.softcap);
            }
        }
    }
}

// P8-L2b: NAX BF16 Sharded LM Head (32x64 sg4, for M > 16 — reads 1.65 GiB ONCE for up to M=32!)
// Dispatch: grid = (ceil(V_local/64), ceil(M/32), 1), tg = (simd_width * 4, 1, 1)
kernel void lm_head_sharded_bf16_nax32(
    device bfloat* A            [[buffer(0)]],
    device bfloat* W            [[buffer(1)]],
    device float* logits        [[buffer(2)]],
    constant LmHeadNaxParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    uint nt = (p.V_local + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= (int32_t)p.M || n0 >= (int32_t)p.V_local) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.V_local));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.V_local) {
                float v = cT[i] * p.output_multiplier;
                logits[(uint64_t)row * (uint64_t)p.V_local + (uint64_t)col] = softcap_f32(v, p.softcap);
            }
        }
    }
}

// P8-L2c: Hardware FP8 NAX Sharded LM Head (16x64 sg4, for 4 <= M <= 16)
// Dispatch: grid = (ceil(V_local/64), ceil(M/16), 1), tg = (simd_width * 4, 1, 1)
kernel void lm_head_sharded_fp8_nax(
    device half* A              [[buffer(0)]],
    device uchar* W             [[buffer(1)]],
    device const float* sc      [[buffer(2)]],
    device float* logits        [[buffer(3)]],
    constant LmHeadNaxParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    uint nt = (p.V_local + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= (int32_t)p.M || n0 >= (int32_t)p.V_local) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.V_local));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.V_local) {
                float v = (cT[i] * sc[col]) * p.output_multiplier;
                logits[(uint64_t)row * (uint64_t)p.V_local + (uint64_t)col] = softcap_f32(v, p.softcap);
            }
        }
    }
}

// P8-L2d: Hardware FP8 NAX Sharded LM Head (32x64 sg4, for M > 16)
// Dispatch: grid = (ceil(V_local/64), ceil(M/32), 1), tg = (simd_width * 4, 1, 1)
kernel void lm_head_sharded_fp8_nax32(
    device half* A              [[buffer(0)]],
    device uchar* W             [[buffer(1)]],
    device const float* sc      [[buffer(2)]],
    device float* logits        [[buffer(3)]],
    constant LmHeadNaxParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    uint nt = (p.V_local + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= (int32_t)p.M || n0 >= (int32_t)p.V_local) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.V_local));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.V_local) {
                float v = (cT[i] * sc[col]) * p.output_multiplier;
                logits[(uint64_t)row * (uint64_t)p.V_local + (uint64_t)col] = softcap_f32(v, p.softcap);
            }
        }
    }
}

// ============================================================================
// Phase 13 Kernels:
//   - P13-L1: router_gemm_f32_nax (64x32x32 exact FP32 NAX GEMM for prefill B > 32)
//   - P13-L2: flash_decode_nax_splitk (32x64x64 NAX Tensor-Core Split-K for linear, tree & batched c4!)
//   - P13-L3: gemm_bf16_nax_16x16, gemm_bf16_nax_32x16, gemm_fp8_nax_32x32 (striped)
// ============================================================================

struct RouterGemmParams {
    uint32_t B;
    uint32_t E;
    uint32_t K;
    uint32_t _pad;
};

// P13-L1b: Exact FP32 Router GEMM (64x32x32 NAX, promotes BF16 X -> FP32 in smX, native FP32 W)
// Dispatch: grid = (ceil(E/32), ceil(B/64), 1), tg = (simd_width * 4, 1, 1)
kernel void router_gemm_f32_nax(
    device const bfloat* X       [[buffer(0)]],
    device float* gate_w         [[buffer(1)]],
    device float* logits         [[buffer(2)]],
    constant RouterGemmParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint nt = (p.E + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= (int32_t)p.B || n0 >= (int32_t)p.E) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 32,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup float smX[64][32];
    auto tX = tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline>(&smX[0][0], extents<int32_t, 32, 64>());
    auto tW = tensor<device float, dextents<int32_t, 2>, tensor_inline>(gate_w, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.E));

    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW.slice(0, n0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    // 128 threads load 64x32 = 2048 elements -> 16 elements per thread (2 rows x 8 cols or 1 row x 16 cols)
    uint xr = tid >> 1;          // 0..63
    uint xc = (tid & 1u) << 4;   // 0 or 16
    uint row_g = (uint)m0 + xr;
    bool valid_r = (row_g < p.B);
    uint64_t x_row_off = (uint64_t)row_g * (uint64_t)p.K;

    for (uint k = 0u; k < p.K; k += 32u) {
        uint kc = k + xc;
        if (valid_r && (kc + 16u) <= p.K) {
            ulong2 r0 = *(device const ulong2*)(X + x_row_off + kc);
            ulong2 r1 = *(device const ulong2*)(X + x_row_off + kc + 8u);
            *(threadgroup float4*)&smX[xr][xc]       = float4(as_type<bfloat4>(r0.x));
            *(threadgroup float4*)&smX[xr][xc + 4u]  = float4(as_type<bfloat4>(r0.y));
            *(threadgroup float4*)&smX[xr][xc + 8u]  = float4(as_type<bfloat4>(r1.x));
            *(threadgroup float4*)&smX[xr][xc + 12u] = float4(as_type<bfloat4>(r1.y));
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                smX[xr][xc + j] = (valid_r && (kc + j) < p.K) ? (float)X[x_row_off + kc + j] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mW = tW.slice((int32_t)k, n0);
        op.run(tX, mW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.B && col < (int32_t)p.E) {
                logits[(uint64_t)row * (uint64_t)p.E + (uint64_t)col] = cT[i];
            }
        }
    }
}

// P13-L2: NAX Tensor-Core FlashDecode Split-K Stage 1
// Packs up to 8 tokens x 8 GQA heads = 64 queries sharing ONE KV head `kh` per TG!
// Supports single-slot linear (B=2..8), tree verify (B=2..16), AND batched multi-slot c4 (up to 32 groups)!
// Outputs partial_o (normalized) + partial_ml (natural-log scale) directly to existing flash_decode_reduce_gate!
// Dispatch: grid = (num_splits, HK, num_groups), tg = (simd_width * 4, 1, 1)
struct FlashDecodeNaxParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;
    uint32_t window_size;
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t kv_mode;
    uint32_t num_splits;
    uint32_t max_pages_per_seq;
    uint32_t batched_pos;
    uint32_t use_tree_mask;
    uint32_t num_groups;
    float attn_scale;
    uint32_t _pad;
    uint16_t tree_masks[16];
    uint8_t  pos_deltas[16];
    uint8_t  grp_slot[32];
    uint8_t  grp_tok_start[32];
    uint8_t  grp_tok_cnt[32];
};

kernel void flash_decode_nax_splitk(
    device const bfloat* Q              [[buffer(0)]],
    device const uchar* k_cache         [[buffer(1)]],
    device const uchar* v_cache         [[buffer(2)]],
    device const half2* k_scales        [[buffer(3)]],
    device const half2* v_scales        [[buffer(4)]],
    device float* partial_o             [[buffer(5)]],
    device float2* partial_ml           [[buffer(6)]],
    device const uint32_t* page_table   [[buffer(7)]],
    device const uint32_t* seq_pos      [[buffer(8)]],
    constant FlashDecodeNaxParams& p    [[buffer(9)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x;
    uint kh = tgid.y;
    uint gr = tgid.z;
    if (sp >= p.num_splits || kh >= p.HK || gr >= p.num_groups) return;

    uint gqa = p.HQ / p.HK; // 8 for Muse Spark
    uint slot_id = (uint)p.grp_slot[gr];
    uint tok0    = (uint)p.grp_tok_start[gr];
    uint tok_cnt = (uint)p.grp_tok_cnt[gr]; // 1..8
    uint q_cnt   = tok_cnt * gqa;           // 8..64
    bool has_half1 = (q_cnt > 32u);
    bool is_paged  = (p.max_pages_per_seq != 0u);

    // Compute per-token logical query positions & tree masks (at most 8 tokens in this group)
    uint tok_qpos[8];
    uint16_t tok_tmask[8];
    uint min_q_pos = 0xFFFFFFFFu;
    uint max_q_pos = 0u;
    for (uint t = 0u; t < tok_cnt; ++t) {
        uint b = tok0 + t;
        uint qp = (p.batched_pos != 0u)
                      ? seq_pos[b]
                      : ((p.use_tree_mask != 0u) ? (p.pos_offset + (uint)p.pos_deltas[b]) : (p.pos_offset + b));
        tok_qpos[t]  = qp;
        tok_tmask[t] = (p.use_tree_mask != 0u) ? p.tree_masks[b] : (uint16_t)0xFFFFu;
        min_q_pos = min(min_q_pos, qp);
        max_q_pos = max(max_q_pos, qp);
    }

    uint p_start = (p.is_sliding != 0u && min_q_pos + 1u > p.window_size) ? (min_q_pos + 1u - p.window_size) : 0u;
    uint p_end   = (p.use_tree_mask != 0u) ? (p.pos_offset + p.B) : (max_q_pos + 1u);
    uint total_len = (p_end > p_start) ? (p_end - p_start) : 0u;
    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);

    // Empty split fast exit -> write zero partial_o & -INF ml so Stage 2 skips cleanly
    if (sp_start >= sp_end) {
        for (uint r = sg; r < q_cnt; r += 4u) {
            uint b  = tok0 + (r / gqa);
            uint qh = kh * gqa + (r % gqa);
            uint64_t idx = ((uint64_t)b * p.num_splits + sp) * p.HQ + qh;
            partial_o[idx * 64ull + lane]       = 0.0f;
            partial_o[idx * 64ull + lane + 32u] = 0.0f;
            if (lane == 0u) partial_ml[idx] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    constexpr auto desc_qk = matmul2d_descriptor(32, 64, 64, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    // Exact 32.0 KiB TG SRAM (matching proven flash_prefill_gqa_gate_paged!)
    threadgroup bfloat smQ[64][64];
    threadgroup bfloat smKV[64][64];
    threadgroup bfloat smP0[32][64];
    threadgroup bfloat smP1[32][64];
    threadgroup union {
        float smS[32][64];
        float sm_alpha[32];
    } smW;

    auto tQ0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],     extents<int32_t, 64, 32>());
    auto tQ1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[32][0],    extents<int32_t, 64, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smKV[0][0],    extents<int32_t, 64, 64>());
    auto tP0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP0[0][0],    extents<int32_t, 64, 32>());
    auto tP1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP1[0][0],    extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smW.smS[0][0], extents<int32_t, 64, 32>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP0), decltype(tKV), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP1), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    // Load smQ[64][64]: row qr -> token b = tok0 + (qr / gqa), head qh = kh * gqa + (qr % gqa)
    uint qr = tid >> 1;
    uint qh_half = tid & 1u;
    uint qc = qh_half << 5;
    if (qr < q_cnt) {
        uint b  = tok0 + (qr / gqa);
        uint qh = kh * gqa + (qr % gqa);
        uint64_t q_off = ((uint64_t)b * p.HQ + qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]       = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = *(device const ulong2*)(Q + q_off + 8u);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = *(device const ulong2*)(Q + q_off + 16u);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = *(device const ulong2*)(Q + q_off + 24u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]       = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0[8], l0[8], m1[8], l1[8];
    for (uint i = 0u; i < 8u; ++i) {
        m0[i] = -1e38f; l0[i] = 0.0f;
        m1[i] = -1e38f; l1[i] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = sp_start; kp < sp_end; kp += 64u) {
        uint tile_cnt = min(64u, sp_end - kp);
        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint64_t hs = is_paged
                ? paged_kv_head_slot(page_table, slot_id, k_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
                : ((uint64_t)kh * p.kv_capacity + ((p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos));
            load_kv_row_half_d64(k_cache, k_scales, hs, p.kv_mode, qh_half, &smKV[qr][0]);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool all_valid = (tile_cnt == 64u) &&
                         ((kp + 64u) <= (min_q_pos + 1u)) &&
                         ((p.use_tree_mask == 0u) || ((kp + 64u) <= p.pos_offset)) &&
                         ((p.is_sliding == 0u) || (max_q_pos < kp + p.window_size));

        // Half 0 (rows 0..31)
        op_qk.run(tQ0, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_pos0 = kp + lane;
        uint k_pos1 = kp + lane + 32u;
        float a0_reg[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                float s0, s1;
                bool v0, v1;
                if (all_valid) {
                    v0 = true; v1 = true;
                    s0 = smW.smS[r][lane] * qscale;
                    s1 = smW.smS[r][lane + 32u] * qscale;
                } else {
                    uint bl = r / gqa;
                    uint q_pos = tok_qpos[bl];
                    v0 = (lane < tile_cnt);
                    v1 = ((lane + 32u) < tile_cnt);
                    if (p.is_sliding != 0u) {
                        v0 = v0 && (q_pos < k_pos0 + p.window_size);
                        v1 = v1 && (q_pos < k_pos1 + p.window_size);
                    }
                    if (p.use_tree_mask != 0u) {
                        uint16_t tm = tok_tmask[bl];
                        if (v0 && k_pos0 >= p.pos_offset) v0 = (((tm >> (k_pos0 - p.pos_offset)) & 1u) != 0u);
                        if (v1 && k_pos1 >= p.pos_offset) v1 = (((tm >> (k_pos1 - p.pos_offset)) & 1u) != 0u);
                    } else {
                        v0 = v0 && (k_pos0 <= q_pos);
                        v1 = v1 && (k_pos1 <= q_pos);
                    }
                    s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                    s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                }
                float m_new = max(m0[i], simd_max(max(s0, s1)));
                float alpha = (m0[i] > -1e30f && m_new > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                m0[i] = m_new;
                a0_reg[i] = alpha;
                smP0[r][lane]       = (bfloat)p0;
                smP0[r][lane + 32u] = (bfloat)p1;
            } else {
                a0_reg[i] = 1.0f;
                smP0[r][lane]       = (bfloat)0.0f;
                smP0[r][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a0_reg[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                cO0[i] *= smW.sm_alpha[(uint)idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Half 1 (rows 32..63)
        if (has_half1) {
            op_qk.run(tQ1, tKV, tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float a1_reg[8];
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                uint rq = 32u + r;
                if (rq < q_cnt) {
                    float s0, s1;
                    bool v0, v1;
                    if (all_valid) {
                        v0 = true; v1 = true;
                        s0 = smW.smS[r][lane] * qscale;
                        s1 = smW.smS[r][lane + 32u] * qscale;
                    } else {
                        uint bl = rq / gqa;
                        uint q_pos = tok_qpos[bl];
                        v0 = (lane < tile_cnt);
                        v1 = ((lane + 32u) < tile_cnt);
                        if (p.is_sliding != 0u) {
                            v0 = v0 && (q_pos < k_pos0 + p.window_size);
                            v1 = v1 && (q_pos < k_pos1 + p.window_size);
                        }
                        if (p.use_tree_mask != 0u) {
                            uint16_t tm = tok_tmask[bl];
                            if (v0 && k_pos0 >= p.pos_offset) v0 = (((tm >> (k_pos0 - p.pos_offset)) & 1u) != 0u);
                            if (v1 && k_pos1 >= p.pos_offset) v1 = (((tm >> (k_pos1 - p.pos_offset)) & 1u) != 0u);
                        } else {
                            v0 = v0 && (k_pos0 <= q_pos);
                            v1 = v1 && (k_pos1 <= q_pos);
                        }
                        s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                        s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                    }
                    float m_new = max(m1[i], simd_max(max(s0, s1)));
                    float alpha = (m1[i] > -1e30f && m_new > -1e30f) ? exp2(m1[i] - m_new) : 0.0f;
                    float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    l1[i] = l1[i] * alpha + simd_sum(p0 + p1);
                    m1[i] = m_new;
                    a1_reg[i] = alpha;
                    smP1[r][lane]       = (bfloat)p0;
                    smP1[r][lane + 32u] = (bfloat)p1;
                } else {
                    a1_reg[i] = 1.0f;
                    smP1[r][lane]       = (bfloat)0.0f;
                    smP1[r][lane + 32u] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a1_reg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO1.get_capacity(); ++i) {
                if (cO1.is_valid_element(i)) {
                    auto idx = cO1.get_multidimensional_index(i);
                    cO1[i] *= smW.sm_alpha[(uint)idx[1]];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Load V tile ONCE for both halves!
        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint64_t hs = is_paged
                ? paged_kv_head_slot(page_table, slot_id, k_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
                : ((uint64_t)kh * p.kv_capacity + ((p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos));
            load_kv_row_half_d64(v_cache, v_scales, hs, p.kv_mode, qh_half, &smKV[qr][0]);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP0, tKV, cO0);
        if (has_half1) op_pv.run(tP1, tKV, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write Stage 1 normalized partial_o & natural-log partial_ml for flash_decode_reduce_gate!
    cO0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b  = tok0 + (r / gqa);
            uint qh = kh * gqa + (r % gqa);
            uint64_t idx = ((uint64_t)b * p.num_splits + sp) * p.HQ + qh;
            float inv_l = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
            partial_o[idx * 64ull + lane]       = smW.smS[r][lane] * inv_l;
            partial_o[idx * 64ull + lane + 32u] = smW.smS[r][lane + 32u] * inv_l;
            if (lane == 0u) partial_ml[idx] = float2((l0[i] > 0.0f) ? (m0[i] * LN2) : -INFINITY, l0[i]);
        }
    }

    if (has_half1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cO1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            uint rq = 32u + r;
            if (rq < q_cnt) {
                uint b  = tok0 + (rq / gqa);
                uint qh = kh * gqa + (rq % gqa);
                uint64_t idx = ((uint64_t)b * p.num_splits + sp) * p.HQ + qh;
                float inv_l = (l1[i] > 0.0f) ? (1.0f / l1[i]) : 0.0f;
                partial_o[idx * 64ull + lane]       = smW.smS[r][lane] * inv_l;
                partial_o[idx * 64ull + lane + 32u] = smW.smS[r][lane + 32u] * inv_l;
                if (lane == 0u) partial_ml[idx] = float2((l1[i] > 0.0f) ? (m1[i] * LN2) : -INFINITY, l1[i]);
            }
        }
    }
}

// P13-L3: Medium-batch hardware FP8 NAX 32x32 sg4 striped (for DFlash2 c4 B=17..63!)
// Dispatch: grid = (ceil(N/32), ceil(M/32), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_fp8_nax_32x32(
    device half* A            [[buffer(0)]],
    device uchar* B           [[buffer(1)]],
    device const float* sc    [[buffer(2)]],
    device bfloat* C          [[buffer(3)]],
    constant GemmNaxParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * sc[col]);
        }
    }
}

// ============================================================================
// FP8-g32-MSE Metal 4.1 NAX Tensor-Core MoE Prefill Kernels (BM=32 & BM=64)
// Exact group_size=32 micro-block dequantization into TG BF16 + NAX matmul2d.
// Scales are stored biased by *65536.0 in IEEE FP16 (`half2`/`half`), so we
// multiply by (1.0f / 65536.0f) once in the FP32 epilogue!
// ============================================================================

inline void dequant_fp8_16_to_bf16(uint4 w4, float sc, threadgroup bfloat* dst) {
    bfloat4 b0 = bfloat4(float4(
        fp8_e4m3_to_float((uchar)(w4.x      )),
        fp8_e4m3_to_float((uchar)(w4.x >>  8)),
        fp8_e4m3_to_float((uchar)(w4.x >> 16)),
        fp8_e4m3_to_float((uchar)(w4.x >> 24))
    ) * sc);
    bfloat4 b1 = bfloat4(float4(
        fp8_e4m3_to_float((uchar)(w4.y      )),
        fp8_e4m3_to_float((uchar)(w4.y >>  8)),
        fp8_e4m3_to_float((uchar)(w4.y >> 16)),
        fp8_e4m3_to_float((uchar)(w4.y >> 24))
    ) * sc);
    bfloat4 b2 = bfloat4(float4(
        fp8_e4m3_to_float((uchar)(w4.z      )),
        fp8_e4m3_to_float((uchar)(w4.z >>  8)),
        fp8_e4m3_to_float((uchar)(w4.z >> 16)),
        fp8_e4m3_to_float((uchar)(w4.z >> 24))
    ) * sc);
    bfloat4 b3 = bfloat4(float4(
        fp8_e4m3_to_float((uchar)(w4.w      )),
        fp8_e4m3_to_float((uchar)(w4.w >>  8)),
        fp8_e4m3_to_float((uchar)(w4.w >> 16)),
        fp8_e4m3_to_float((uchar)(w4.w >> 24))
    ) * sc);
    *(threadgroup ulong2*)(dst)      = ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
    *(threadgroup ulong2*)(dst + 8u) = ulong2(as_type<ulong>(b2), as_type<ulong>(b3));
}

// 1. FP8-g32 Fused [gate; up] + half2 scale Prefill (BM=32, BN=64, BK=64, 4-SG)
// Dispatch: grid = (ceil(N/64), num_experts_or_active, 1), tg = (simd_width * 4, 1, 1)
kernel void moe_prefill_gate_up_swiglu_fp8_g32_fused(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_up_w       [[buffer(3)]],
    device const half2* gate_up_sc      [[buffer(4)]],
    device bfloat* mid                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][64];
    threadgroup bfloat smG[64][64];
    threadgroup bfloat smU[64][64];
    threadgroup uint sm_rts[32];
    threadgroup uint sm_toks[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 64, 64>());

    uint64_t kg = p.K >> 5;
    uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    uint w_r = tid >> 1, w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w = (row_g < p.N);
    uint64_t gw_row = (uint64_t)e * 2ull * exp_half + (uint64_t)row_g * (uint64_t)p.K;
    uint64_t uw_row = gw_row + exp_half;
    uint64_t sc_row = ((uint64_t)e * p.N + row_g) * kg;
    uint a_r = tid >> 2, a_c = (tid & 3u) << 3;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }
        uint tok_r = (a_r < cnt) ? sm_toks[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint64_t x_off = (uint64_t)tok_r * p.K + k;
            if (a_r < cnt && (k + 64u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c]       = *(device const ulong2*)(X + x_off + a_c);
                *(threadgroup ulong2*)&smA[a_r][a_c + 32u] = *(device const ulong2*)(X + x_off + a_c + 32u);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j]       = (a_r < cnt && (k + a_c + j) < p.K)       ? X[x_off + a_c + j]       : (bfloat)0.0f;
                    smA[a_r][a_c + 32u + j] = (a_r < cnt && (k + a_c + 32u + j) < p.K) ? X[x_off + a_c + 32u + j] : (bfloat)0.0f;
                }
            }
            // Each thread owns ONE exact 32-element micro-block (w_col in {0, 32})!
            uint w_col = w_h << 5, k_col = k + w_col;
            if (valid_w && (k_col + 32u) <= p.K) {
                half2 sc0 = gate_up_sc[sc_row + (uint64_t)(k_col >> 5)];
                float gsc = (float)sc0.x, usc = (float)sc0.y;
                uint4 gw0 = *(device const uint4*)(gate_up_w + gw_row + k_col);
                uint4 gw1 = *(device const uint4*)(gate_up_w + gw_row + k_col + 16u);
                uint4 uw0 = *(device const uint4*)(gate_up_w + uw_row + k_col);
                uint4 uw1 = *(device const uint4*)(gate_up_w + uw_row + k_col + 16u);
                dequant_fp8_16_to_bf16(gw0, gsc, &smG[w_r][w_col]);
                dequant_fp8_16_to_bf16(gw1, gsc, &smG[w_r][w_col + 16u]);
                dequant_fp8_16_to_bf16(uw0, usc, &smU[w_r][w_col]);
                dequant_fp8_16_to_bf16(uw1, usc, &smU[w_r][w_col + 16u]);
            } else {
                for (uint q = 0u; q < 32u; q += 8u) {
                    *(threadgroup ulong2*)&smG[w_r][w_col + q] = ulong2(0ull);
                    *(threadgroup ulong2*)&smU[w_r][w_col + q] = ulong2(0ull);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * INV_BIAS);
                    float u_bf = (float)(bfloat)(cU[i] * INV_BIAS);
                    mid[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2. FP8-g32 Fused [gate; up] + half2 scale Prefill (BM=64, BN=64, BK=64, 8-SG)
// Dispatch: grid = (ceil(N/64), num_experts_or_active, 1), tg = (simd_width * 8, 1, 1)
kernel void moe_prefill_gate_up_swiglu_fp8_g32_bm64_fused(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_up_w       [[buffer(3)]],
    device const half2* gate_up_sc      [[buffer(4)]],
    device bfloat* mid                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e, start, end;
    if ((p.group_size & 0x40000000u) != 0u) {
        uint packed = expert_offs[p.num_experts + 1u + tgid.y];
        e = packed & 0xFFu;
        if (e >= p.num_experts) return;
        start = expert_offs[e] + (packed >> 8);
        end = min(expert_offs[e + 1u], start + 64u);
    } else {
        e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
        if (e >= p.num_experts) return;
        start = expert_offs[e];
        end = expert_offs[e + 1u];
    }
    if (start >= end) return;
    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smG[64][64];
    threadgroup bfloat smU[64][64];
    threadgroup uint sm_rts[64];
    threadgroup uint sm_toks[64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 64, 64>());

    uint64_t kg = p.K >> 5;
    uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    uint r64 = tid >> 2, c16 = (tid & 3u) << 4;
    uint row_g = n0 + r64;
    bool valid_w = (row_g < p.N);
    uint64_t gw_row = (uint64_t)e * 2ull * exp_half + (uint64_t)row_g * (uint64_t)p.K;
    uint64_t uw_row = gw_row + exp_half;
    uint64_t sc_row = ((uint64_t)e * p.N + row_g) * kg;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }
        uint tok_r = (r64 < cnt) ? sm_toks[r64] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r64 < cnt && (k + c16 + 16u) <= p.K) {
                uint64_t x_off = (uint64_t)tok_r * p.K + k + c16;
                *(threadgroup ulong2*)&smA[r64][c16]      = *(device const ulong2*)(X + x_off);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = *(device const ulong2*)(X + x_off + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smA[r64][c16 + j] = (r64 < cnt && (k + c16 + j) < p.K) ? X[(uint64_t)tok_r * p.K + k + c16 + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + c16;
            if (valid_w && (k_col + 16u) <= p.K) {
                half2 sc0 = gate_up_sc[sc_row + (uint64_t)(k_col >> 5)];
                dequant_fp8_16_to_bf16(*(device const uint4*)(gate_up_w + gw_row + k_col), (float)sc0.x, &smG[r64][c16]);
                dequant_fp8_16_to_bf16(*(device const uint4*)(gate_up_w + uw_row + k_col), (float)sc0.y, &smU[r64][c16]);
            } else {
                *(threadgroup ulong2*)&smG[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smG[r64][c16 + 8u] = ulong2(0ull);
                *(threadgroup ulong2*)&smU[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smU[r64][c16 + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * INV_BIAS);
                    float u_bf = (float)(bfloat)(cU[i] * INV_BIAS);
                    mid[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3. FP8-g32 down_proj Prefill (BM=32, BN=64, BK=64, 4-SG)
// Dispatch: grid = (ceil(N/64), num_experts_or_active, 1), tg = (simd_width * 4, 1, 1)
kernel void moe_prefill_down_fp8_g32(
    device const bfloat* mid            [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* down_w          [[buffer(3)]],
    device const half* down_sc          [[buffer(4)]],
    device bfloat* out                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][64];
    threadgroup bfloat smW[64][64];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    uint64_t kg = p.K >> 5;
    uint w_r = tid >> 1, w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w = (row_g < p.N);
    uint64_t dw_row = ((uint64_t)e * p.N + row_g) * (uint64_t)p.K;
    uint64_t sc_row = ((uint64_t)e * p.N + row_g) * kg;
    uint a_r = tid >> 2, a_c = (tid & 3u) << 3;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
            if (cD.is_valid_element(i)) cD[i] = 0.0f;
        }
        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint64_t m_off = (uint64_t)rt_r * p.K + k;
            if (a_r < cnt && (k + 64u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c]       = *(device const ulong2*)(mid + m_off + a_c);
                *(threadgroup ulong2*)&smA[a_r][a_c + 32u] = *(device const ulong2*)(mid + m_off + a_c + 32u);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j]       = (a_r < cnt && (k + a_c + j) < p.K)       ? mid[m_off + a_c + j]       : (bfloat)0.0f;
                    smA[a_r][a_c + 32u + j] = (a_r < cnt && (k + a_c + 32u + j) < p.K) ? mid[m_off + a_c + 32u + j] : (bfloat)0.0f;
                }
            }
            uint w_col = w_h << 5, k_col = k + w_col;
            if (valid_w && (k_col + 32u) <= p.K) {
                float dsc = (float)down_sc[sc_row + (uint64_t)(k_col >> 5)];
                uint4 dw0 = *(device const uint4*)(down_w + dw_row + k_col);
                uint4 dw1 = *(device const uint4*)(down_w + dw_row + k_col + 16u);
                dequant_fp8_16_to_bf16(dw0, dsc, &smW[w_r][w_col]);
                dequant_fp8_16_to_bf16(dw1, dsc, &smW[w_r][w_col + 16u]);
            } else {
                for (uint q = 0u; q < 32u; q += 8u) {
                    *(threadgroup ulong2*)&smW[w_r][w_col + q] = ulong2(0ull);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
            if (cD.is_valid_element(i)) {
                auto idx = cD.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(cD[i] * INV_BIAS);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4. FP8-g32 down_proj Prefill (BM=64, BN=64, BK=64, 8-SG)
// Dispatch: grid = (ceil(N/64), num_experts_or_active, 1), tg = (simd_width * 8, 1, 1)
kernel void moe_prefill_down_fp8_g32_bm64(
    device const bfloat* mid            [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* down_w          [[buffer(3)]],
    device const half* down_sc          [[buffer(4)]],
    device bfloat* out                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e, start, end;
    if ((p.group_size & 0x40000000u) != 0u) {
        uint packed = expert_offs[p.num_experts + 1u + tgid.y];
        e = packed & 0xFFu;
        if (e >= p.num_experts) return;
        start = expert_offs[e] + (packed >> 8);
        end = min(expert_offs[e + 1u], start + 64u);
    } else {
        e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
        if (e >= p.num_experts) return;
        start = expert_offs[e];
        end = expert_offs[e + 1u];
    }
    if (start >= end) return;
    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smW[64][64];
    threadgroup uint sm_rts[64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    uint64_t kg = p.K >> 5;
    uint r64 = tid >> 2, c16 = (tid & 3u) << 4;
    uint row_g = n0 + r64;
    bool valid_w = (row_g < p.N);
    uint64_t dw_row = ((uint64_t)e * p.N + row_g) * (uint64_t)p.K;
    uint64_t sc_row = ((uint64_t)e * p.N + row_g) * kg;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
            if (cD.is_valid_element(i)) cD[i] = 0.0f;
        }
        uint rt_r = (r64 < cnt) ? sm_rts[r64] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r64 < cnt && (k + c16 + 16u) <= p.K) {
                uint64_t m_off = (uint64_t)rt_r * p.K + k + c16;
                *(threadgroup ulong2*)&smA[r64][c16]      = *(device const ulong2*)(mid + m_off);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = *(device const ulong2*)(mid + m_off + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smA[r64][c16 + j] = (r64 < cnt && (k + c16 + j) < p.K) ? mid[(uint64_t)rt_r * p.K + k + c16 + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + c16;
            if (valid_w && (k_col + 16u) <= p.K) {
                float dsc = (float)down_sc[sc_row + (uint64_t)(k_col >> 5)];
                dequant_fp8_16_to_bf16(*(device const uint4*)(down_w + dw_row + k_col), dsc, &smW[r64][c16]);
            } else {
                *(threadgroup ulong2*)&smW[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r64][c16 + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
            if (cD.is_valid_element(i)) {
                auto idx = cD.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(cD[i] * INV_BIAS);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Track 2: Native Metal 4.1 Hardware FP16 x FP8 -> FP32 NAX MoE Prefill
// (--moe-prefill-nax: threadgroup half x device metal_fp8_e4m3_format, BK=32)
//   - Cuts TG SRAM from 21-36 KiB -> 2.38-4.63 KiB (<5 KiB), unlocking multi-TG
//     occupancy per M5 Ultra GPU core and eliminating software FP8->BF16 unpack.
//   - BM=32 uses single-buffered smA[32][32] (2.38-2.50 KiB, sg4, 128 threads).
//   - BM=64 uses execution_simdgroups<4> (4.63 KiB, 128 threads, 32-float coop
//     tensor) to avoid 8-SG cross-partition barrier stalls; gate_up runs 2-pass
//     (64f regs) to preserve 2x simdgroup occupancy per core while X stays in SLC.
//   - Zero/NaN/subnormal/overflow-safe bidirectional power-of-two per-row scaling:
//       asc = (amax_r > 0.0f && (amax_r > 8192.0f || amax_r < 0x1.0p-13f))
//             ? exp2(ceil(log2(amax_r)) - 13.0f) : 1.0f;
//     Implemented via exact IEEE-754 bit inspection & exponent construction so
//     -ffast-math cannot fold away NaN/Inf/zero/subnormal guards and bfloat -> half
//     conversion has 0 ULP mantissa loss even on unnormalized silu(gate)*up inputs.
// ============================================================================

inline void compute_pow2_row_scale(uint umax, thread float& asc, thread float& inv_asc) {
    // Bit-exact IEEE-754 equivalent of:
    //   (amax_r > 0.0f && isfinite(amax_r) && (amax_r > 8192.0f || amax_r < 0x1.0p-13f))
    //     ? exp2(ceil(log2(amax_r)) - 13.0f) : 1.0f
    // (0x39000000u == 0x1.0p-13f, 0x46000000u == 8192.0f, 0x7F800000u == +Inf)
    asc = 1.0f;
    inv_asc = 1.0f;
    if (umax != 0u && umax < 0x7F800000u && (umax < 0x39000000u || umax > 0x46000000u)) {
        int ceil_log2;
        if (umax >= 0x00800000u) {
            int exp_unbiased = (int)(umax >> 23) - 127;
            int has_mant = ((umax & 0x007FFFFFu) != 0u) ? 1 : 0;
            ceil_log2 = exp_unbiased + has_mant;
        } else {
            uint lz = clz(umax);
            int floor_log2 = -118 - (int)lz;
            int is_non_pow2 = ((umax & (umax - 1u)) != 0u) ? 1 : 0;
            ceil_log2 = floor_log2 + is_non_pow2;
        }
        int e = clamp(ceil_log2 - 13, -126, 126);
        asc     = as_type<float>((uint)(e + 127) << 23);
        inv_asc = as_type<float>((uint)(127 - e) << 23);
    }
}

inline void stage_bf16x8_to_fp16_row_pow2(
    float4 x0,
    float4 x1,
    uint tid,
    threadgroup half* dst_smA,
    threadgroup float* dst_asc
) {
    // 4 consecutive threads ((tid & ~3u) + 0..3, always in the same 32-lane simdgroup)
    // hold the 32 BF16 elements of row `a_r` for the current BK=32 tile.
    uint4 u0 = as_type<uint4>(x0) & 0x7FFFFFFFu;
    uint4 u1 = as_type<uint4>(x1) & 0x7FFFFFFFu;
    uint4 um = max(u0, u1);
    uint umax = max(max(um.x, um.y), max(um.z, um.w));
    umax = max(umax, simd_shuffle_xor(umax, 1u));
    umax = max(umax, simd_shuffle_xor(umax, 2u));

    float asc, inv_asc;
    compute_pow2_row_scale(umax, asc, inv_asc);

    *(threadgroup half4*)(dst_smA)      = half4(x0 * inv_asc);
    *(threadgroup half4*)(dst_smA + 4u) = half4(x1 * inv_asc);
    if ((tid & 3u) == 0u) {
        *dst_asc = asc;
    }
}

inline void stage_bf16x16_to_fp16_row_pow2(
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3,
    uint tid,
    threadgroup half* dst_smA,
    threadgroup float* dst_asc
) {
    // 2 consecutive threads ((tid & ~1u) + 0..1, always in the same 32-lane simdgroup)
    // hold the 32 BF16 elements of row `a_r` for the current BK=32 tile (BM=64, sg4).
    uint4 u0 = as_type<uint4>(x0) & 0x7FFFFFFFu;
    uint4 u1 = as_type<uint4>(x1) & 0x7FFFFFFFu;
    uint4 u2 = as_type<uint4>(x2) & 0x7FFFFFFFu;
    uint4 u3 = as_type<uint4>(x3) & 0x7FFFFFFFu;
    uint4 um = max(max(u0, u1), max(u2, u3));
    uint umax = max(max(um.x, um.y), max(um.z, um.w));
    umax = max(umax, simd_shuffle_xor(umax, 1u));

    float asc, inv_asc;
    compute_pow2_row_scale(umax, asc, inv_asc);

    *(threadgroup half4*)(dst_smA)       = half4(x0 * inv_asc);
    *(threadgroup half4*)(dst_smA + 4u)  = half4(x1 * inv_asc);
    *(threadgroup half4*)(dst_smA + 8u)  = half4(x2 * inv_asc);
    *(threadgroup half4*)(dst_smA + 12u) = half4(x3 * inv_asc);
    if ((tid & 1u) == 0u) {
        *dst_asc = asc;
    }
}

kernel void moe_prefill_gate_up_swiglu_fp8_g32_nax_fused(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device uchar* gate_up_w             [[buffer(3)]],
    device const half2* gate_up_sc      [[buffer(4)]],
    device bfloat* mid                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e, start, end;
    if ((p.group_size & 0x40000000u) != 0u) {
        uint packed = expert_offs[p.num_experts + 1u + tgid.y];
        e = packed & 0xFFu;
        if (e >= p.num_experts) return;
        start = expert_offs[e] + (packed >> 8);
        end = min(expert_offs[e + 1u], start + 32u);
    } else {
        e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
        if (e >= p.num_experts) return;
        start = expert_offs[e];
        end = expert_offs[e + 1u];
    }
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    // TG SRAM: 2,048 + 128 + 128 + 128 + 128 = 2,560 B (2.50 KiB < 5 KiB)
    threadgroup half  smA[32][32];
    threadgroup half  sm_gsc[64];
    threadgroup half  sm_usc[64];
    threadgroup float sm_asc[32];
    threadgroup uint  sm_rts[32];

    uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    device uchar* gw_exp = gate_up_w + (uint64_t)e * 2ull * exp_half;
    device uchar* uw_exp = gw_exp + exp_half;

    auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tG = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(gw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));
    auto tU = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(uw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    auto cRef = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG.slice(0, 0)), float>();
    uint r0 = (uint)cRef.get_multidimensional_index((uint16_t)0)[1];
    uint r1 = (uint)cRef.get_multidimensional_index((uint16_t)4)[1];
    uint c0 = (uint)cRef.get_multidimensional_index((uint16_t)0)[0];
    uint c1 = (uint)cRef.get_multidimensional_index((uint16_t)8)[0];

    uint64_t kg = (p.K + 31u) >> 5;
    bool valid_sc = (tid < 64u) && ((n0 + tid) < p.N);
    uint64_t sc_base = valid_sc ? (((uint64_t)e * (uint64_t)p.N + (uint64_t)(n0 + tid)) * kg) : 0ull;
    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG.slice(0, 0)), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16u; ++i) {
            cG[i] = 0.0f;
            cU[i] = 0.0f;
        }
        uint tok_r = (a_r < cnt) ? (sm_rts[a_r] / p.top_k) : 0u;
        device const bfloat* x_row = X + (uint64_t)tok_r * (uint64_t)p.K;

        for (uint k = 0u; k < p.K; k += 32u) {
            float4 x0, x1;
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                ulong2 raw = *(device const ulong2*)(x_row + k + a_c);
                x0 = float4(as_type<bfloat4>(raw.x));
                x1 = float4(as_type<bfloat4>(raw.y));
            } else {
                float tmp[8];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    tmp[j] = (a_r < cnt && (k + a_c + j) < p.K) ? (float)x_row[k + a_c + j] : 0.0f;
                }
                x0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                x1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
            }
            stage_bf16x8_to_fp16_row_pow2(x0, x1, tid, &smA[a_r][a_c], &sm_asc[a_r]);

            if (tid < 64u) {
                uint g = k >> 5;
                half2 sp = (valid_sc && g < kg) ? gate_up_sc[sc_base + g] : half2(0.0h);
                sm_gsc[tid] = sp.x;
                sm_usc[tid] = sp.y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float asc0 = sm_asc[r0], asc1 = sm_asc[r1];
            auto mG = tG.slice((int32_t)k, (int32_t)n0);
            auto mU = tU.slice((int32_t)k, (int32_t)n0);
            {
                auto cTmp = op.get_destination_cooperative_tensor<decltype(tA), decltype(mG), float>();
                op.run(tA, mG, cTmp);
                float4 gsc0 = float4(*(threadgroup const half4*)(sm_gsc + c0));
                float4 gsc1 = float4(*(threadgroup const half4*)(sm_gsc + c1));
                float4 gs00 = gsc0 * asc0, gs10 = gsc0 * asc1;
                float4 gs01 = gsc1 * asc0, gs11 = gsc1 * asc1;
                cG[ 0] = fma(cTmp[ 0], gs00.x, cG[ 0]); cG[ 1] = fma(cTmp[ 1], gs00.y, cG[ 1]);
                cG[ 2] = fma(cTmp[ 2], gs00.z, cG[ 2]); cG[ 3] = fma(cTmp[ 3], gs00.w, cG[ 3]);
                cG[ 4] = fma(cTmp[ 4], gs10.x, cG[ 4]); cG[ 5] = fma(cTmp[ 5], gs10.y, cG[ 5]);
                cG[ 6] = fma(cTmp[ 6], gs10.z, cG[ 6]); cG[ 7] = fma(cTmp[ 7], gs10.w, cG[ 7]);
                cG[ 8] = fma(cTmp[ 8], gs01.x, cG[ 8]); cG[ 9] = fma(cTmp[ 9], gs01.y, cG[ 9]);
                cG[10] = fma(cTmp[10], gs01.z, cG[10]); cG[11] = fma(cTmp[11], gs01.w, cG[11]);
                cG[12] = fma(cTmp[12], gs11.x, cG[12]); cG[13] = fma(cTmp[13], gs11.y, cG[13]);
                cG[14] = fma(cTmp[14], gs11.z, cG[14]); cG[15] = fma(cTmp[15], gs11.w, cG[15]);

                op.run(tA, mU, cTmp);
                float4 usc0 = float4(*(threadgroup const half4*)(sm_usc + c0));
                float4 usc1 = float4(*(threadgroup const half4*)(sm_usc + c1));
                float4 us00 = usc0 * asc0, us10 = usc0 * asc1;
                float4 us01 = usc1 * asc0, us11 = usc1 * asc1;
                cU[ 0] = fma(cTmp[ 0], us00.x, cU[ 0]); cU[ 1] = fma(cTmp[ 1], us00.y, cU[ 1]);
                cU[ 2] = fma(cTmp[ 2], us00.z, cU[ 2]); cU[ 3] = fma(cTmp[ 3], us00.w, cU[ 3]);
                cU[ 4] = fma(cTmp[ 4], us10.x, cU[ 4]); cU[ 5] = fma(cTmp[ 5], us10.y, cU[ 5]);
                cU[ 6] = fma(cTmp[ 6], us10.z, cU[ 6]); cU[ 7] = fma(cTmp[ 7], us10.w, cU[ 7]);
                cU[ 8] = fma(cTmp[ 8], us01.x, cU[ 8]); cU[ 9] = fma(cTmp[ 9], us01.y, cU[ 9]);
                cU[10] = fma(cTmp[10], us01.z, cU[10]); cU[11] = fma(cTmp[11], us01.w, cU[11]);
                cU[12] = fma(cTmp[12], us11.x, cU[12]); cU[13] = fma(cTmp[13], us11.y, cU[13]);
                cU[14] = fma(cTmp[14], us11.z, cU[14]); cU[15] = fma(cTmp[15], us11.w, cU[15]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16u; ++i) {
            uint r = ((i & 4u) == 0u) ? r0 : r1;
            uint col = n0 + (((i & 8u) == 0u) ? c0 : c1) + (i & 3u);
            if (r < cnt && col < p.N) {
                float g_bf = (float)(bfloat)(cG[i] * INV_BIAS);
                float u_bf = (float)(bfloat)(cU[i] * INV_BIAS);
                mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_prefill_gate_up_swiglu_fp8_g32_bm64_nax_fused(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device uchar* gate_up_w             [[buffer(3)]],
    device const half2* gate_up_sc      [[buffer(4)]],
    device bfloat* mid                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e, start, end;
    if ((p.group_size & 0x40000000u) != 0u) {
        uint packed = expert_offs[p.num_experts + 1u + tgid.y];
        e = packed & 0xFFu;
        if (e >= p.num_experts) return;
        start = expert_offs[e] + (packed >> 8);
        end = min(expert_offs[e + 1u], start + 64u);
    } else {
        e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
        if (e >= p.num_experts) return;
        start = expert_offs[e];
        end = expert_offs[e + 1u];
    }
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    // TG SRAM: 4,096 + 128 + 256 + 256 = 4,736 B (4.63 KiB < 5 KiB)
    threadgroup half  smA[64][32];
    threadgroup half  sm_sc[64];
    threadgroup float sm_asc[64];
    threadgroup uint  sm_rts[64];

    uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    device uchar* gw_exp = gate_up_w + (uint64_t)e * 2ull * exp_half;
    device uchar* uw_exp = gw_exp + exp_half;

    auto tA = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
    auto tG = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(gw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));
    auto tU = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(uw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    // Hoist per-lane 32-element cooperative fragment coordinates (BM=64, BN=64, sg4):
    //   [ 0..15]: (r0,c0), (r1,c0), (r0,c1), (r1,c1)
    //   [16..31]: (r2,c0), (r3,c0), (r2,c1), (r3,c1)
    auto cRef = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG.slice(0, 0)), float>();
    uint r0 = (uint)cRef.get_multidimensional_index((uint16_t)0)[1];
    uint r1 = (uint)cRef.get_multidimensional_index((uint16_t)4)[1];
    uint r2 = (uint)cRef.get_multidimensional_index((uint16_t)16)[1];
    uint r3 = (uint)cRef.get_multidimensional_index((uint16_t)20)[1];
    uint c0 = (uint)cRef.get_multidimensional_index((uint16_t)0)[0];
    uint c1 = (uint)cRef.get_multidimensional_index((uint16_t)8)[0];

    uint64_t kg = (p.K + 31u) >> 5;
    bool valid_sc = (tid < 64u) && ((n0 + tid) < p.N);
    uint64_t sc_base = valid_sc ? (((uint64_t)e * (uint64_t)p.N + (uint64_t)(n0 + tid)) * kg) : 0ull;
    uint a_r = tid >> 1;
    uint a_c = (tid & 1u) << 4;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tok_r = (a_r < cnt) ? (sm_rts[a_r] / p.top_k) : 0u;
        device const bfloat* x_row = X + (uint64_t)tok_r * (uint64_t)p.K;

        for (uint pass = 0u; pass < 2u; ++pass) {
            auto cAcc = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG.slice(0, 0)), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < 32u; ++i) {
                cAcc[i] = 0.0f;
            }

            for (uint k = 0u; k < p.K; k += 32u) {
                float4 x0, x1, x2, x3;
                if (a_r < cnt && (k + a_c + 16u) <= p.K) {
                    ulong2 raw0 = *(device const ulong2*)(x_row + k + a_c);
                    ulong2 raw1 = *(device const ulong2*)(x_row + k + a_c + 8u);
                    x0 = float4(as_type<bfloat4>(raw0.x));
                    x1 = float4(as_type<bfloat4>(raw0.y));
                    x2 = float4(as_type<bfloat4>(raw1.x));
                    x3 = float4(as_type<bfloat4>(raw1.y));
                } else {
                    float tmp[16];
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 16u; ++j) {
                        tmp[j] = (a_r < cnt && (k + a_c + j) < p.K) ? (float)x_row[k + a_c + j] : 0.0f;
                    }
                    x0 = float4(tmp[0],  tmp[1],  tmp[2],  tmp[3]);
                    x1 = float4(tmp[4],  tmp[5],  tmp[6],  tmp[7]);
                    x2 = float4(tmp[8],  tmp[9],  tmp[10], tmp[11]);
                    x3 = float4(tmp[12], tmp[13], tmp[14], tmp[15]);
                }
                stage_bf16x16_to_fp16_row_pow2(x0, x1, x2, x3, tid, &smA[a_r][a_c], &sm_asc[a_r]);

                if (tid < 64u) {
                    uint g = k >> 5;
                    half2 sp = (valid_sc && g < kg) ? gate_up_sc[sc_base + g] : half2(0.0h);
                    sm_sc[tid] = (pass == 0u) ? sp.x : sp.y;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto cTmp = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG.slice(0, 0)), float>();
                if (pass == 0u) {
                    auto mG = tG.slice((int32_t)k, (int32_t)n0);
                    op.run(tA, mG, cTmp);
                } else {
                    auto mU = tU.slice((int32_t)k, (int32_t)n0);
                    op.run(tA, mU, cTmp);
                }
                float asc0 = sm_asc[r0], asc1 = sm_asc[r1], asc2 = sm_asc[r2], asc3 = sm_asc[r3];
                float4 sc0 = float4(*(threadgroup const half4*)(sm_sc + c0));
                float4 sc1 = float4(*(threadgroup const half4*)(sm_sc + c1));
                float4 s00 = sc0 * asc0, s10 = sc0 * asc1, s01 = sc1 * asc0, s11 = sc1 * asc1;
                float4 s20 = sc0 * asc2, s30 = sc0 * asc3, s21 = sc1 * asc2, s31 = sc1 * asc3;
                cAcc[ 0] = fma(cTmp[ 0], s00.x, cAcc[ 0]); cAcc[ 1] = fma(cTmp[ 1], s00.y, cAcc[ 1]);
                cAcc[ 2] = fma(cTmp[ 2], s00.z, cAcc[ 2]); cAcc[ 3] = fma(cTmp[ 3], s00.w, cAcc[ 3]);
                cAcc[ 4] = fma(cTmp[ 4], s10.x, cAcc[ 4]); cAcc[ 5] = fma(cTmp[ 5], s10.y, cAcc[ 5]);
                cAcc[ 6] = fma(cTmp[ 6], s10.z, cAcc[ 6]); cAcc[ 7] = fma(cTmp[ 7], s10.w, cAcc[ 7]);
                cAcc[ 8] = fma(cTmp[ 8], s01.x, cAcc[ 8]); cAcc[ 9] = fma(cTmp[ 9], s01.y, cAcc[ 9]);
                cAcc[10] = fma(cTmp[10], s01.z, cAcc[10]); cAcc[11] = fma(cTmp[11], s01.w, cAcc[11]);
                cAcc[12] = fma(cTmp[12], s11.x, cAcc[12]); cAcc[13] = fma(cTmp[13], s11.y, cAcc[13]);
                cAcc[14] = fma(cTmp[14], s11.z, cAcc[14]); cAcc[15] = fma(cTmp[15], s11.w, cAcc[15]);
                cAcc[16] = fma(cTmp[16], s20.x, cAcc[16]); cAcc[17] = fma(cTmp[17], s20.y, cAcc[17]);
                cAcc[18] = fma(cTmp[18], s20.z, cAcc[18]); cAcc[19] = fma(cTmp[19], s20.w, cAcc[19]);
                cAcc[20] = fma(cTmp[20], s30.x, cAcc[20]); cAcc[21] = fma(cTmp[21], s30.y, cAcc[21]);
                cAcc[22] = fma(cTmp[22], s30.z, cAcc[22]); cAcc[23] = fma(cTmp[23], s30.w, cAcc[23]);
                cAcc[24] = fma(cTmp[24], s21.x, cAcc[24]); cAcc[25] = fma(cTmp[25], s21.y, cAcc[25]);
                cAcc[26] = fma(cTmp[26], s21.z, cAcc[26]); cAcc[27] = fma(cTmp[27], s21.w, cAcc[27]);
                cAcc[28] = fma(cTmp[28], s31.x, cAcc[28]); cAcc[29] = fma(cTmp[29], s31.y, cAcc[29]);
                cAcc[30] = fma(cTmp[30], s31.z, cAcc[30]); cAcc[31] = fma(cTmp[31], s31.w, cAcc[31]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < 32u; ++i) {
                uint half16 = i >> 4;
                uint r = (half16 == 0u) ? (((i & 4u) == 0u) ? r0 : r1) : (((i & 4u) == 0u) ? r2 : r3);
                uint col = n0 + (((i & 8u) == 0u) ? c0 : c1) + (i & 3u);
                if (r < cnt && col < p.N) {
                    uint64_t m_idx = (uint64_t)sm_rts[r] * (uint64_t)p.N + col;
                    float v_bf = (float)(bfloat)(cAcc[i] * INV_BIAS);
                    if (pass == 0u) {
                        mid[m_idx] = (bfloat)v_bf;
                    } else {
                        float g_bf = (float)mid[m_idx];
                        mid[m_idx] = (bfloat)(silu_f32(g_bf) * v_bf);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

kernel void moe_prefill_down_fp8_g32_nax(
    device const bfloat* mid            [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device uchar* down_w                [[buffer(3)]],
    device const half* down_sc          [[buffer(4)]],
    device bfloat* out                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e, start, end;
    if ((p.group_size & 0x40000000u) != 0u) {
        uint packed = expert_offs[p.num_experts + 1u + tgid.y];
        e = packed & 0xFFu;
        if (e >= p.num_experts) return;
        start = expert_offs[e] + (packed >> 8);
        end = min(expert_offs[e + 1u], start + 32u);
    } else {
        e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
        if (e >= p.num_experts) return;
        start = expert_offs[e];
        end = expert_offs[e + 1u];
    }
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    // TG SRAM: 2,048 + 128 + 128 + 128 = 2,432 B (2.38 KiB < 5 KiB)
    threadgroup half  smA[32][32];
    threadgroup half  sm_sc[64];
    threadgroup float sm_asc[32];
    threadgroup uint  sm_rts[32];

    device uchar* dw_exp = down_w + (uint64_t)e * (uint64_t)p.N * (uint64_t)p.K;

    auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tW = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(dw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    auto cRef = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW.slice(0, 0)), float>();
    uint r0 = (uint)cRef.get_multidimensional_index((uint16_t)0)[1];
    uint r1 = (uint)cRef.get_multidimensional_index((uint16_t)4)[1];
    uint c0 = (uint)cRef.get_multidimensional_index((uint16_t)0)[0];
    uint c1 = (uint)cRef.get_multidimensional_index((uint16_t)8)[0];

    uint64_t kg = (p.K + 31u) >> 5;
    bool valid_sc = (tid < 64u) && ((n0 + tid) < p.N);
    uint64_t sc_base = valid_sc ? (((uint64_t)e * (uint64_t)p.N + (uint64_t)(n0 + tid)) * kg) : 0ull;
    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16u; ++i) {
            cD[i] = 0.0f;
        }
        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;
        device const bfloat* m_row = mid + (uint64_t)rt_r * (uint64_t)p.K;

        for (uint k = 0u; k < p.K; k += 32u) {
            float4 x0, x1;
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                ulong2 raw = *(device const ulong2*)(m_row + k + a_c);
                x0 = float4(as_type<bfloat4>(raw.x));
                x1 = float4(as_type<bfloat4>(raw.y));
            } else {
                float tmp[8];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    tmp[j] = (a_r < cnt && (k + a_c + j) < p.K) ? (float)m_row[k + a_c + j] : 0.0f;
                }
                x0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                x1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
            }
            stage_bf16x8_to_fp16_row_pow2(x0, x1, tid, &smA[a_r][a_c], &sm_asc[a_r]);

            if (tid < 64u) {
                uint g = k >> 5;
                sm_sc[tid] = (valid_sc && g < kg) ? down_sc[sc_base + g] : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto mW = tW.slice((int32_t)k, (int32_t)n0);
            {
                auto cTmp = op.get_destination_cooperative_tensor<decltype(tA), decltype(mW), float>();
                op.run(tA, mW, cTmp);
                float asc0 = sm_asc[r0], asc1 = sm_asc[r1];
                float4 sc0 = float4(*(threadgroup const half4*)(sm_sc + c0));
                float4 sc1 = float4(*(threadgroup const half4*)(sm_sc + c1));
                float4 s00 = sc0 * asc0, s10 = sc0 * asc1;
                float4 s01 = sc1 * asc0, s11 = sc1 * asc1;
                cD[ 0] = fma(cTmp[ 0], s00.x, cD[ 0]); cD[ 1] = fma(cTmp[ 1], s00.y, cD[ 1]);
                cD[ 2] = fma(cTmp[ 2], s00.z, cD[ 2]); cD[ 3] = fma(cTmp[ 3], s00.w, cD[ 3]);
                cD[ 4] = fma(cTmp[ 4], s10.x, cD[ 4]); cD[ 5] = fma(cTmp[ 5], s10.y, cD[ 5]);
                cD[ 6] = fma(cTmp[ 6], s10.z, cD[ 6]); cD[ 7] = fma(cTmp[ 7], s10.w, cD[ 7]);
                cD[ 8] = fma(cTmp[ 8], s01.x, cD[ 8]); cD[ 9] = fma(cTmp[ 9], s01.y, cD[ 9]);
                cD[10] = fma(cTmp[10], s01.z, cD[10]); cD[11] = fma(cTmp[11], s01.w, cD[11]);
                cD[12] = fma(cTmp[12], s11.x, cD[12]); cD[13] = fma(cTmp[13], s11.y, cD[13]);
                cD[14] = fma(cTmp[14], s11.z, cD[14]); cD[15] = fma(cTmp[15], s11.w, cD[15]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16u; ++i) {
            uint r = ((i & 4u) == 0u) ? r0 : r1;
            uint col = n0 + (((i & 8u) == 0u) ? c0 : c1) + (i & 3u);
            if (r < cnt && col < p.N) {
                out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(cD[i] * INV_BIAS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_prefill_down_fp8_g32_bm64_nax(
    device const bfloat* mid            [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device uchar* down_w                [[buffer(3)]],
    device const half* down_sc          [[buffer(4)]],
    device bfloat* out                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e, start, end;
    if ((p.group_size & 0x40000000u) != 0u) {
        uint packed = expert_offs[p.num_experts + 1u + tgid.y];
        e = packed & 0xFFu;
        if (e >= p.num_experts) return;
        start = expert_offs[e] + (packed >> 8);
        end = min(expert_offs[e + 1u], start + 64u);
    } else {
        e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
        if (e >= p.num_experts) return;
        start = expert_offs[e];
        end = expert_offs[e + 1u];
    }
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    // TG SRAM: 4,096 + 128 + 256 + 256 = 4,736 B (4.63 KiB < 5 KiB)
    threadgroup half  smA[64][32];
    threadgroup half  sm_sc[64];
    threadgroup float sm_asc[64];
    threadgroup uint  sm_rts[64];

    device uchar* dw_exp = down_w + (uint64_t)e * (uint64_t)p.N * (uint64_t)p.K;

    auto tA = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
    auto tW = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(dw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    auto cRef = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW.slice(0, 0)), float>();
    uint r0 = (uint)cRef.get_multidimensional_index((uint16_t)0)[1];
    uint r1 = (uint)cRef.get_multidimensional_index((uint16_t)4)[1];
    uint r2 = (uint)cRef.get_multidimensional_index((uint16_t)16)[1];
    uint r3 = (uint)cRef.get_multidimensional_index((uint16_t)20)[1];
    uint c0 = (uint)cRef.get_multidimensional_index((uint16_t)0)[0];
    uint c1 = (uint)cRef.get_multidimensional_index((uint16_t)8)[0];

    uint64_t kg = (p.K + 31u) >> 5;
    bool valid_sc = (tid < 64u) && ((n0 + tid) < p.N);
    uint64_t sc_base = valid_sc ? (((uint64_t)e * (uint64_t)p.N + (uint64_t)(n0 + tid)) * kg) : 0ull;
    uint a_r = tid >> 1;
    uint a_c = (tid & 1u) << 4;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 32u; ++i) {
            cD[i] = 0.0f;
        }
        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;
        device const bfloat* m_row = mid + (uint64_t)rt_r * (uint64_t)p.K;

        for (uint k = 0u; k < p.K; k += 32u) {
            float4 x0, x1, x2, x3;
            if (a_r < cnt && (k + a_c + 16u) <= p.K) {
                ulong2 raw0 = *(device const ulong2*)(m_row + k + a_c);
                ulong2 raw1 = *(device const ulong2*)(m_row + k + a_c + 8u);
                x0 = float4(as_type<bfloat4>(raw0.x));
                x1 = float4(as_type<bfloat4>(raw0.y));
                x2 = float4(as_type<bfloat4>(raw1.x));
                x3 = float4(as_type<bfloat4>(raw1.y));
            } else {
                float tmp[16];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    tmp[j] = (a_r < cnt && (k + a_c + j) < p.K) ? (float)m_row[k + a_c + j] : 0.0f;
                }
                x0 = float4(tmp[0],  tmp[1],  tmp[2],  tmp[3]);
                x1 = float4(tmp[4],  tmp[5],  tmp[6],  tmp[7]);
                x2 = float4(tmp[8],  tmp[9],  tmp[10], tmp[11]);
                x3 = float4(tmp[12], tmp[13], tmp[14], tmp[15]);
            }
            stage_bf16x16_to_fp16_row_pow2(x0, x1, x2, x3, tid, &smA[a_r][a_c], &sm_asc[a_r]);

            if (tid < 64u) {
                uint g = k >> 5;
                sm_sc[tid] = (valid_sc && g < kg) ? down_sc[sc_base + g] : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto mW = tW.slice((int32_t)k, (int32_t)n0);
            {
                auto cTmp = op.get_destination_cooperative_tensor<decltype(tA), decltype(mW), float>();
                op.run(tA, mW, cTmp);
                float asc0 = sm_asc[r0], asc1 = sm_asc[r1], asc2 = sm_asc[r2], asc3 = sm_asc[r3];
                float4 sc0 = float4(*(threadgroup const half4*)(sm_sc + c0));
                float4 sc1 = float4(*(threadgroup const half4*)(sm_sc + c1));
                float4 s00 = sc0 * asc0, s10 = sc0 * asc1, s01 = sc1 * asc0, s11 = sc1 * asc1;
                float4 s20 = sc0 * asc2, s30 = sc0 * asc3, s21 = sc1 * asc2, s31 = sc1 * asc3;
                cD[ 0] = fma(cTmp[ 0], s00.x, cD[ 0]); cD[ 1] = fma(cTmp[ 1], s00.y, cD[ 1]);
                cD[ 2] = fma(cTmp[ 2], s00.z, cD[ 2]); cD[ 3] = fma(cTmp[ 3], s00.w, cD[ 3]);
                cD[ 4] = fma(cTmp[ 4], s10.x, cD[ 4]); cD[ 5] = fma(cTmp[ 5], s10.y, cD[ 5]);
                cD[ 6] = fma(cTmp[ 6], s10.z, cD[ 6]); cD[ 7] = fma(cTmp[ 7], s10.w, cD[ 7]);
                cD[ 8] = fma(cTmp[ 8], s01.x, cD[ 8]); cD[ 9] = fma(cTmp[ 9], s01.y, cD[ 9]);
                cD[10] = fma(cTmp[10], s01.z, cD[10]); cD[11] = fma(cTmp[11], s01.w, cD[11]);
                cD[12] = fma(cTmp[12], s11.x, cD[12]); cD[13] = fma(cTmp[13], s11.y, cD[13]);
                cD[14] = fma(cTmp[14], s11.z, cD[14]); cD[15] = fma(cTmp[15], s11.w, cD[15]);
                cD[16] = fma(cTmp[16], s20.x, cD[16]); cD[17] = fma(cTmp[17], s20.y, cD[17]);
                cD[18] = fma(cTmp[18], s20.z, cD[18]); cD[19] = fma(cTmp[19], s20.w, cD[19]);
                cD[20] = fma(cTmp[20], s30.x, cD[20]); cD[21] = fma(cTmp[21], s30.y, cD[21]);
                cD[22] = fma(cTmp[22], s30.z, cD[22]); cD[23] = fma(cTmp[23], s30.w, cD[23]);
                cD[24] = fma(cTmp[24], s21.x, cD[24]); cD[25] = fma(cTmp[25], s21.y, cD[25]);
                cD[26] = fma(cTmp[26], s21.z, cD[26]); cD[27] = fma(cTmp[27], s21.w, cD[27]);
                cD[28] = fma(cTmp[28], s31.x, cD[28]); cD[29] = fma(cTmp[29], s31.y, cD[29]);
                cD[30] = fma(cTmp[30], s31.z, cD[30]); cD[31] = fma(cTmp[31], s31.w, cD[31]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 32u; ++i) {
            uint half16 = i >> 4;
            uint r = (half16 == 0u) ? (((i & 4u) == 0u) ? r0 : r1) : (((i & 4u) == 0u) ? r2 : r3);
            uint col = n0 + (((i & 8u) == 0u) ? c0 : c1) + (i & 3u);
            if (r < cnt && col < p.N) {
                out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(cD[i] * INV_BIAS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Move 1: 1-Pass execution_simdgroups<8> (256-thread) BM=64 Native FP16xFP8->FP32
// NAX MoE Prefill with Flat-Tile Zipfian Work-Stealing (< 5 KiB TG SRAM)
//   - 256 threads => 16 floats/lane (cG[16] + cU[16] + cTmp[16] = 48 floats/lane):
//     1-pass fused gate+up+SwiGLU in registers (reads X ONCE, writes mid ONCE,
//     eliminating Track 2's 2-pass X reload & mid DRAM round-trip!).
//   - TG SRAM: 4,096 + 128 + 128 + 256 + 256 = 4,864 B (4.75 KiB < 5 KiB).
//   - Supports both MOE_FLAT_TILES_FLAG (0x40000000u) and MOE_COMPACT_FLAG (0x80000000u).
// ============================================================================
kernel void moe_prefill_gate_up_swiglu_fp8_g32_bm64_nax_sg8_fused(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device uchar* gate_up_w             [[buffer(3)]],
    device const half2* gate_up_sc      [[buffer(4)]],
    device bfloat* mid                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e, start, end;
    if ((p.group_size & 0x40000000u) != 0u) {
        uint packed = expert_offs[p.num_experts + 1u + tgid.y];
        e = packed & 0xFFu;
        if (e >= p.num_experts) return;
        start = expert_offs[e] + (packed >> 8);
        end = min(expert_offs[e + 1u], start + 64u);
    } else {
        e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
        if (e >= p.num_experts) return;
        start = expert_offs[e];
        end = expert_offs[e + 1u];
    }
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;

    // TG SRAM: 4,096 + 128 + 128 + 256 + 256 = 4,864 B (4.75 KiB < 5 KiB)
    threadgroup half  smA[64][32];
    threadgroup half  sm_gsc[64];
    threadgroup half  sm_usc[64];
    threadgroup float sm_asc[64];
    threadgroup uint  sm_rts[64];

    uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    device uchar* gw_exp = gate_up_w + (uint64_t)e * 2ull * exp_half;
    device uchar* uw_exp = gw_exp + exp_half;

    auto tA = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
    auto tG = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(gw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));
    auto tU = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(uw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    // Hoist per-lane 16-element cooperative fragment coordinates (4 float4 groups along N)
    auto cRef = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG.slice(0, 0)), float>();
    uint rq0 = (uint)cRef.get_multidimensional_index((uint16_t) 0)[1];
    uint rq1 = (uint)cRef.get_multidimensional_index((uint16_t) 4)[1];
    uint rq2 = (uint)cRef.get_multidimensional_index((uint16_t) 8)[1];
    uint rq3 = (uint)cRef.get_multidimensional_index((uint16_t)12)[1];
    uint cq0 = (uint)cRef.get_multidimensional_index((uint16_t) 0)[0];
    uint cq1 = (uint)cRef.get_multidimensional_index((uint16_t) 4)[0];
    uint cq2 = (uint)cRef.get_multidimensional_index((uint16_t) 8)[0];
    uint cq3 = (uint)cRef.get_multidimensional_index((uint16_t)12)[0];

    uint64_t kg = (p.K + 31u) >> 5;
    bool valid_sc = (tid < 64u) && ((n0 + tid) < p.N);
    uint64_t sc_base = valid_sc ? (((uint64_t)e * (uint64_t)p.N + (uint64_t)(n0 + tid)) * kg) : 0ull;
    // 256 threads -> 4 threads/row x 64 rows, 8 BF16 elements/thread
    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG.slice(0, 0)), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16u; ++i) {
            cG[i] = 0.0f;
            cU[i] = 0.0f;
        }
        uint tok_r = (a_r < cnt) ? (sm_rts[a_r] / p.top_k) : 0u;
        device const bfloat* x_row = X + (uint64_t)tok_r * (uint64_t)p.K;

        for (uint k = 0u; k < p.K; k += 32u) {
            float4 x0, x1;
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                ulong2 raw = *(device const ulong2*)(x_row + k + a_c);
                x0 = float4(as_type<bfloat4>(raw.x));
                x1 = float4(as_type<bfloat4>(raw.y));
            } else {
                float tmp[8];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    tmp[j] = (a_r < cnt && (k + a_c + j) < p.K) ? (float)x_row[k + a_c + j] : 0.0f;
                }
                x0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                x1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
            }
            stage_bf16x8_to_fp16_row_pow2(x0, x1, tid, &smA[a_r][a_c], &sm_asc[a_r]);

            if (tid < 64u) {
                uint g = k >> 5;
                half2 sp = (valid_sc && g < kg) ? gate_up_sc[sc_base + g] : half2(0.0h);
                sm_gsc[tid] = sp.x;
                sm_usc[tid] = sp.y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float a0 = sm_asc[rq0], a1 = sm_asc[rq1], a2 = sm_asc[rq2], a3 = sm_asc[rq3];
            auto mG = tG.slice((int32_t)k, (int32_t)n0);
            auto mU = tU.slice((int32_t)k, (int32_t)n0);
            {
                auto cTmp = op.get_destination_cooperative_tensor<decltype(tA), decltype(mG), float>();
                op.run(tA, mG, cTmp);
                float4 g0 = float4(*(threadgroup const half4*)(sm_gsc + cq0)) * a0;
                float4 g1 = float4(*(threadgroup const half4*)(sm_gsc + cq1)) * a1;
                float4 g2 = float4(*(threadgroup const half4*)(sm_gsc + cq2)) * a2;
                float4 g3 = float4(*(threadgroup const half4*)(sm_gsc + cq3)) * a3;
                cG[ 0] = fma(cTmp[ 0], g0.x, cG[ 0]); cG[ 1] = fma(cTmp[ 1], g0.y, cG[ 1]);
                cG[ 2] = fma(cTmp[ 2], g0.z, cG[ 2]); cG[ 3] = fma(cTmp[ 3], g0.w, cG[ 3]);
                cG[ 4] = fma(cTmp[ 4], g1.x, cG[ 4]); cG[ 5] = fma(cTmp[ 5], g1.y, cG[ 5]);
                cG[ 6] = fma(cTmp[ 6], g1.z, cG[ 6]); cG[ 7] = fma(cTmp[ 7], g1.w, cG[ 7]);
                cG[ 8] = fma(cTmp[ 8], g2.x, cG[ 8]); cG[ 9] = fma(cTmp[ 9], g2.y, cG[ 9]);
                cG[10] = fma(cTmp[10], g2.z, cG[10]); cG[11] = fma(cTmp[11], g2.w, cG[11]);
                cG[12] = fma(cTmp[12], g3.x, cG[12]); cG[13] = fma(cTmp[13], g3.y, cG[13]);
                cG[14] = fma(cTmp[14], g3.z, cG[14]); cG[15] = fma(cTmp[15], g3.w, cG[15]);

                op.run(tA, mU, cTmp);
                float4 u0 = float4(*(threadgroup const half4*)(sm_usc + cq0)) * a0;
                float4 u1 = float4(*(threadgroup const half4*)(sm_usc + cq1)) * a1;
                float4 u2 = float4(*(threadgroup const half4*)(sm_usc + cq2)) * a2;
                float4 u3 = float4(*(threadgroup const half4*)(sm_usc + cq3)) * a3;
                cU[ 0] = fma(cTmp[ 0], u0.x, cU[ 0]); cU[ 1] = fma(cTmp[ 1], u0.y, cU[ 1]);
                cU[ 2] = fma(cTmp[ 2], u0.z, cU[ 2]); cU[ 3] = fma(cTmp[ 3], u0.w, cU[ 3]);
                cU[ 4] = fma(cTmp[ 4], u1.x, cU[ 4]); cU[ 5] = fma(cTmp[ 5], u1.y, cU[ 5]);
                cU[ 6] = fma(cTmp[ 6], u1.z, cU[ 6]); cU[ 7] = fma(cTmp[ 7], u1.w, cU[ 7]);
                cU[ 8] = fma(cTmp[ 8], u2.x, cU[ 8]); cU[ 9] = fma(cTmp[ 9], u2.y, cU[ 9]);
                cU[10] = fma(cTmp[10], u2.z, cU[10]); cU[11] = fma(cTmp[11], u2.w, cU[11]);
                cU[12] = fma(cTmp[12], u3.x, cU[12]); cU[13] = fma(cTmp[13], u3.y, cU[13]);
                cU[14] = fma(cTmp[14], u3.z, cU[14]); cU[15] = fma(cTmp[15], u3.w, cU[15]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16u; ++i) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint r = (uint)idx[1];
            if (r < cnt && col < p.N) {
                float g_bf = (float)(bfloat)(cG[i] * INV_BIAS);
                float u_bf = (float)(bfloat)(cU[i] * INV_BIAS);
                mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_prefill_down_fp8_g32_bm64_nax_sg8(
    device const bfloat* mid            [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device uchar* down_w                [[buffer(3)]],
    device const half* down_sc          [[buffer(4)]],
    device bfloat* out                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e, start, end;
    if ((p.group_size & 0x40000000u) != 0u) {
        uint packed = expert_offs[p.num_experts + 1u + tgid.y];
        e = packed & 0xFFu;
        if (e >= p.num_experts) return;
        start = expert_offs[e] + (packed >> 8);
        end = min(expert_offs[e + 1u], start + 64u);
    } else {
        e = ((p.group_size & 0x80000000u) != 0u) ? expert_offs[p.num_experts + 1u + tgid.y] : tgid.y;
        if (e >= p.num_experts) return;
        start = expert_offs[e];
        end = expert_offs[e + 1u];
    }
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;

    // TG SRAM: 4,096 + 128 + 256 + 256 = 4,736 B (4.63 KiB < 5 KiB)
    threadgroup half  smA[64][32];
    threadgroup half  sm_sc[64];
    threadgroup float sm_asc[64];
    threadgroup uint  sm_rts[64];

    device uchar* dw_exp = down_w + (uint64_t)e * (uint64_t)p.N * (uint64_t)p.K;

    auto tA = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
    auto tW = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(dw_exp, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    auto cRef = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW.slice(0, 0)), float>();
    uint rq0 = (uint)cRef.get_multidimensional_index((uint16_t) 0)[1];
    uint rq1 = (uint)cRef.get_multidimensional_index((uint16_t) 4)[1];
    uint rq2 = (uint)cRef.get_multidimensional_index((uint16_t) 8)[1];
    uint rq3 = (uint)cRef.get_multidimensional_index((uint16_t)12)[1];
    uint cq0 = (uint)cRef.get_multidimensional_index((uint16_t) 0)[0];
    uint cq1 = (uint)cRef.get_multidimensional_index((uint16_t) 4)[0];
    uint cq2 = (uint)cRef.get_multidimensional_index((uint16_t) 8)[0];
    uint cq3 = (uint)cRef.get_multidimensional_index((uint16_t)12)[0];

    uint64_t kg = (p.K + 31u) >> 5;
    bool valid_sc = (tid < 64u) && ((n0 + tid) < p.N);
    uint64_t sc_base = valid_sc ? (((uint64_t)e * (uint64_t)p.N + (uint64_t)(n0 + tid)) * kg) : 0ull;
    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;
    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16u; ++i) {
            cD[i] = 0.0f;
        }
        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;
        device const bfloat* m_row = mid + (uint64_t)rt_r * (uint64_t)p.K;

        for (uint k = 0u; k < p.K; k += 32u) {
            float4 x0, x1;
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                ulong2 raw = *(device const ulong2*)(m_row + k + a_c);
                x0 = float4(as_type<bfloat4>(raw.x));
                x1 = float4(as_type<bfloat4>(raw.y));
            } else {
                float tmp[8];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    tmp[j] = (a_r < cnt && (k + a_c + j) < p.K) ? (float)m_row[k + a_c + j] : 0.0f;
                }
                x0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                x1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
            }
            stage_bf16x8_to_fp16_row_pow2(x0, x1, tid, &smA[a_r][a_c], &sm_asc[a_r]);

            if (tid < 64u) {
                uint g = k >> 5;
                sm_sc[tid] = (valid_sc && g < kg) ? down_sc[sc_base + g] : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto mW = tW.slice((int32_t)k, (int32_t)n0);
            {
                auto cTmp = op.get_destination_cooperative_tensor<decltype(tA), decltype(mW), float>();
                op.run(tA, mW, cTmp);
                float a0 = sm_asc[rq0], a1 = sm_asc[rq1], a2 = sm_asc[rq2], a3 = sm_asc[rq3];
                float4 s0 = float4(*(threadgroup const half4*)(sm_sc + cq0)) * a0;
                float4 s1 = float4(*(threadgroup const half4*)(sm_sc + cq1)) * a1;
                float4 s2 = float4(*(threadgroup const half4*)(sm_sc + cq2)) * a2;
                float4 s3 = float4(*(threadgroup const half4*)(sm_sc + cq3)) * a3;
                cD[ 0] = fma(cTmp[ 0], s0.x, cD[ 0]); cD[ 1] = fma(cTmp[ 1], s0.y, cD[ 1]);
                cD[ 2] = fma(cTmp[ 2], s0.z, cD[ 2]); cD[ 3] = fma(cTmp[ 3], s0.w, cD[ 3]);
                cD[ 4] = fma(cTmp[ 4], s1.x, cD[ 4]); cD[ 5] = fma(cTmp[ 5], s1.y, cD[ 5]);
                cD[ 6] = fma(cTmp[ 6], s1.z, cD[ 6]); cD[ 7] = fma(cTmp[ 7], s1.w, cD[ 7]);
                cD[ 8] = fma(cTmp[ 8], s2.x, cD[ 8]); cD[ 9] = fma(cTmp[ 9], s2.y, cD[ 9]);
                cD[10] = fma(cTmp[10], s2.z, cD[10]); cD[11] = fma(cTmp[11], s2.w, cD[11]);
                cD[12] = fma(cTmp[12], s3.x, cD[12]); cD[13] = fma(cTmp[13], s3.y, cD[13]);
                cD[14] = fma(cTmp[14], s3.z, cD[14]); cD[15] = fma(cTmp[15], s3.w, cD[15]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16u; ++i) {
            auto idx = cD.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint r = (uint)idx[1];
            if (r < cnt && col < p.N) {
                out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(cD[i] * INV_BIAS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// === Ported Phase 14-16 Kernels (SK2 BF16, 4KiB NVFP4 NAX, FlashPrefill v3) ===
// P16-L2: High-occupancy 2-SG striped NVFP4 NAX 16x32x64 Sharded LM Head (4 KiB smW, 1.17x vs 16x64!)
// Dispatch: grid = (ceil(V_local/32), ceil(M/16), 1), tg = (simd_width * 2, 1, 1)
kernel void lm_head_sharded_nvfp4_nax16(
    device bfloat* A            [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* sc      [[buffer(2)]],
    device const float* sc2     [[buffer(3)]],
    device float* logits        [[buffer(4)]],
    constant LmHeadNaxParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint nt = (p.V_local + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= (int32_t)p.M || n0 >= (int32_t)p.V_local) return;

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;

    threadgroup bfloat smW[32][64];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 32>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint w_r = tid >> 1;
    uint w_col = (tid & 1u) << 5;
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < p.V_local);
    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb;
    uint64_t rs = (uint64_t)row_g * kg;

    for (uint k = 0u; k < p.K; k += 64u) {
        uint k_col = k + w_col;
        if (valid_r && (k_col + 32u) <= p.K) {
            uint4 w4 = *(device const uint4*)(W + rw + (uint64_t)(k_col >> 1));
            uint64_t sp = rs + (uint64_t)(k_col >> 4);
            dequant_nvfp4_16_to_bf16(w4.xy, sc[sp],      &smW[w_r][w_col]);
            dequant_nvfp4_16_to_bf16(w4.zw, sc[sp + 1u], &smW[w_r][w_col + 16u]);
        } else {
            for (uint g = 0u; g < 2u; ++g) {
                uint kc = k_col + (g << 4);
                if (valid_r && (kc + 16u) <= p.K) {
                    dequant_nvfp4_16_to_bf16(*(device const uint2*)(W + rw + (uint64_t)(kc >> 1)), sc[rs + (uint64_t)(kc >> 4)], &smW[w_r][w_col + (g << 4)]);
                } else {
                    *(threadgroup ulong2*)(&smW[w_r][w_col + (g << 4)])      = ulong2(0ull);
                    *(threadgroup ulong2*)(&smW[w_r][w_col + (g << 4) + 8u]) = ulong2(0ull);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool per_row = ((p.group_size & 1u) != 0u);
    float s2_0 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.V_local) {
                float s2 = per_row ? sc2[col] : s2_0;
                float v = (cT[i] * s2) * p.output_multiplier;
                logits[(uint64_t)row * (uint64_t)p.V_local + (uint64_t)col] = softcap_f32(v, p.softcap);
            }
        }
    }
}

// P14-L2: Medium-batch striped NVFP4 NAX 32x64x64 sg4 (for TP=1 NVFP4 DFlash2 c4 B=9..63!)
// p._pad bit 0: 0 = per-tensor scale2[0], 1 = per-row scale2[col]
// Dispatch: grid = (ceil(N/64), ceil(M/32), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_nvfp4_nax_32x64(
    device bfloat* A          [[buffer(0)]],
    device const uchar* W     [[buffer(1)]],
    device const uchar* sc    [[buffer(2)]],
    device const float* sc2   [[buffer(3)]],
    device bfloat* C          [[buffer(4)]],
    constant GemmNaxParams& p [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smW[64][64];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint w_r = tid >> 1;
    uint w_col = (tid & 1u) << 5;
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < (uint)p.N);
    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb;
    uint64_t rs = (uint64_t)row_g * kg;

    for (int32_t k = 0; k < p.K; k += 64) {
        uint k_col = (uint)k + w_col;
        if (valid_r && (k_col + 32u) <= (uint)p.K) {
            uint4 w4 = *(device const uint4*)(W + rw + (uint64_t)(k_col >> 1));
            uint64_t sp = rs + (uint64_t)(k_col >> 4);
            dequant_nvfp4_16_to_bf16(w4.xy, sc[sp],      &smW[w_r][w_col]);
            dequant_nvfp4_16_to_bf16(w4.zw, sc[sp + 1u], &smW[w_r][w_col + 16u]);
        } else {
            for (uint g = 0u; g < 2u; ++g) {
                uint kc = k_col + (g << 4);
                if (valid_r && (kc + 16u) <= (uint)p.K) {
                    dequant_nvfp4_16_to_bf16(*(device const uint2*)(W + rw + (uint64_t)(kc >> 1)), sc[rs + (uint64_t)(kc >> 4)], &smW[w_r][w_col + (g << 4)]);
                } else {
                    *(threadgroup ulong2*)(&smW[w_r][w_col + (g << 4)])      = ulong2(0ull);
                    *(threadgroup ulong2*)(&smW[w_r][w_col + (g << 4) + 8u]) = ulong2(0ull);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool per_row = ((p._pad & 1) != 0);
    float s2_0 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float s2 = per_row ? sc2[col] : s2_0;
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * s2);
            }
        }
    }
}

// P16-L2: High-occupancy 4-SG striped NVFP4 NAX 32x32x64 Sharded LM Head (4 KiB smW, 1.13x vs 32x64!)
// Dispatch: grid = (ceil(V_local/32), ceil(M/32), 1), tg = (simd_width * 4, 1, 1)
kernel void lm_head_sharded_nvfp4_nax32(
    device bfloat* A            [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* sc      [[buffer(2)]],
    device const float* sc2     [[buffer(3)]],
    device float* logits        [[buffer(4)]],
    constant LmHeadNaxParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint nt = (p.V_local + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= (int32_t)p.M || n0 >= (int32_t)p.V_local) return;

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smW[32][64];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 32>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint w_r = tid >> 2;
    uint w_col = (tid & 3u) << 4;
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < p.V_local);
    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb;
    uint64_t rs = (uint64_t)row_g * kg;

    for (uint k = 0u; k < p.K; k += 64u) {
        uint k_col = k + w_col;
        if (valid_r && (k_col + 16u) <= p.K) {
            dequant_nvfp4_16_to_bf16(*(device const uint2*)(W + rw + (uint64_t)(k_col >> 1)), sc[rs + (uint64_t)(k_col >> 4)], &smW[w_r][w_col]);
        } else {
            *(threadgroup ulong2*)(&smW[w_r][w_col])      = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 8u]) = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // p.group_size bit 0: per-row scale2[col] vs per-tensor sc2[0]
    bool per_row = ((p.group_size & 1u) != 0u);
    float s2_0 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.V_local) {
                float s2 = per_row ? sc2[col] : s2_0;
                float v = (cT[i] * s2) * p.output_multiplier;
                logits[(uint64_t)row * (uint64_t)p.V_local + (uint64_t)col] = softcap_f32(v, p.softcap);
            }
        }
    }
}

// P16-L2: High-occupancy 4-SG striped NVFP4 NAX 32x32x64 (4 KiB smW, 1.10x vs 32x64 at c4 M=17..32!)
// Dispatch: grid = (ceil(N/32), ceil(M/32), 1), tg = (simd_width * 4, 1, 1)
kernel void gemm_nvfp4_nax_32x32(
    device bfloat* A          [[buffer(0)]],
    device const uchar* W     [[buffer(1)]],
    device const uchar* sc    [[buffer(2)]],
    device const float* sc2   [[buffer(3)]],
    device bfloat* C          [[buffer(4)]],
    constant GemmNaxParams& p [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint nt = ((uint)p.N + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smW[32][64];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 32>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint w_r = tid >> 2;
    uint w_col = (tid & 3u) << 4;
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < (uint)p.N);
    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb;
    uint64_t rs = (uint64_t)row_g * kg;

    for (int32_t k = 0; k < p.K; k += 64) {
        uint k_col = (uint)k + w_col;
        if (valid_r && (k_col + 16u) <= (uint)p.K) {
            dequant_nvfp4_16_to_bf16(*(device const uint2*)(W + rw + (uint64_t)(k_col >> 1)), sc[rs + (uint64_t)(k_col >> 4)], &smW[w_r][w_col]);
        } else {
            *(threadgroup ulong2*)(&smW[w_r][w_col])      = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 8u]) = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool per_row = ((p._pad & 1) != 0);
    float s2_0 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float s2 = per_row ? sc2[col] : s2_0;
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * s2);
            }
        }
    }
}

// P14-L4: Split-K=2 Striped BF16 NAX 16x32 sg2 (doubles TG wave count on N=4096/5120 -> 256/320 TGs!)
// Writes exact FP32 partial sums to P[2, M, N] (<= 640 KiB in L2!), reduced by reduce_sk2_f32_to_bf16!
// Dispatch: grid = (ceil(N/32), ceil(M/16), 2), tg = (simd_width * 2, 1, 1)
kernel void gemm_bf16_nax_16x32_sk2(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* P           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= p.M || n0 >= p.N) return;

    int32_t half_k = p.K >> 1;
    int32_t k0 = (tgid.z == 0u) ? 0 : half_k;

    constexpr auto desc = matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<2>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (int64_t)k0, dextents<int32_t, 2>(half_k, p.M), array<int32_t, 2>{1, p.K});
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B + (int64_t)k0, dextents<int32_t, 2>(half_k, p.N), array<int32_t, 2>{1, p.K});
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    uint64_t slice_off = (uint64_t)tgid.z * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                P[slice_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
            }
        }
    }
}

// P14-L4: Split-K=2 Striped BF16 NAX 32x32 sg4 (doubles TG wave count on N=4096/5120 in c4 M=17..32!)
// Dispatch: grid = (ceil(N/32), ceil(M/32), 2), tg = (simd_width * 4, 1, 1)
kernel void gemm_bf16_nax_32x32_sk2(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* P           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= p.M || n0 >= p.N) return;

    int32_t half_k = p.K >> 1;
    int32_t k0 = (tgid.z == 0u) ? 0 : half_k;

    constexpr auto desc = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (int64_t)k0, dextents<int32_t, 2>(half_k, p.M), array<int32_t, 2>{1, p.K});
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B + (int64_t)k0, dextents<int32_t, 2>(half_k, p.N), array<int32_t, 2>{1, p.K});
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    uint64_t slice_off = (uint64_t)tgid.z * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                P[slice_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
            }
        }
    }
}

// P14-L4: Vectorized Split-K=2 FP32 partial reducer -> BF16 C[M, N]
// Dispatch: grid = (ceil((M*N)/1024), 1, 1), tg = (256, 1, 1)
kernel void reduce_sk2_f32_to_bf16(
    device const float* P     [[buffer(0)]],
    device bfloat* C          [[buffer(1)]],
    constant GemmNaxParams& p [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint total = (uint)p.M * (uint)p.N;
    uint idx = gid * 4u;
    if (idx + 4u <= total) {
        float4 a = *(device const float4*)(P + idx);
        float4 b = *(device const float4*)(P + total + idx);
        *(device ulong*)(C + idx) = as_type<ulong>(bfloat4(a + b));
    } else {
        for (uint j = 0u; j < 4u && (idx + j) < total; ++j) {
            C[idx + j] = (bfloat)(P[idx + j] + P[total + idx + j]);
        }
    }
}

// Wave 3A: Split-K=4 Striped BF16 NAX 16x64 sg4 (saturates all 80 M5 Ultra cores on M=9..16 across ALL 4 dense projections!)
// Dispatch: grid = (ceil(N/64), ceil(M/16), 4), tg = (simd_width * 4, 1, 1)
kernel void gemm_bf16_nax_16x64_sk4(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* P           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    int32_t qk = p.K >> 2;
    int32_t k0 = (int32_t)tgid.z * qk;

    constexpr auto desc = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (int64_t)k0, dextents<int32_t, 2>(qk, p.M), array<int32_t, 2>{1, p.K});
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B + (int64_t)k0, dextents<int32_t, 2>(qk, p.N), array<int32_t, 2>{1, p.K});
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    uint64_t slice_off = (uint64_t)tgid.z * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                P[slice_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
            }
        }
    }
}

// Wave 3A: Split-K=4 Striped BF16 NAX 32x64 sg4 (saturates all 80 M5 Ultra cores on c4 M=17..32 across ALL 4 dense projections!)
// Dispatch: grid = (ceil(N/64), ceil(M/32), 4), tg = (simd_width * 4, 1, 1)
kernel void gemm_bf16_nax_32x64_sk4(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* P           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    int32_t qk = p.K >> 2;
    int32_t k0 = (int32_t)tgid.z * qk;

    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (int64_t)k0, dextents<int32_t, 2>(qk, p.M), array<int32_t, 2>{1, p.K});
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B + (int64_t)k0, dextents<int32_t, 2>(qk, p.N), array<int32_t, 2>{1, p.K});
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    uint64_t slice_off = (uint64_t)tgid.z * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                P[slice_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
            }
        }
    }
}

// Wave 3A: Vectorized Split-K=4 FP32 partial reducer -> BF16 C[M, N]
// Dispatch: grid = (ceil((M*N)/1024), 1, 1), tg = (256, 1, 1)
kernel void reduce_sk4_f32_to_bf16(
    device const float* P     [[buffer(0)]],
    device bfloat* C          [[buffer(1)]],
    constant GemmNaxParams& p [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint total = (uint)p.M * (uint)p.N;
    uint idx = gid * 4u;
    if (idx + 4u <= total) {
        float4 a = *(device const float4*)(P + idx);
        float4 b = *(device const float4*)(P + total + idx);
        float4 c = *(device const float4*)(P + 2u * total + idx);
        float4 d = *(device const float4*)(P + 3u * total + idx);
        *(device ulong*)(C + idx) = as_type<ulong>(bfloat4((a + b) + (c + d)));
    } else {
        for (uint j = 0u; j < 4u && (idx + j) < total; ++j) {
            C[idx + j] = (bfloat)((P[idx + j] + P[total + idx + j]) + (P[2u * total + idx + j] + P[3u * total + idx + j]));
        }
    }
}


// P15-L1c: 5-Barrier BQ=32, BK=64 FlashPrefill v3 (24.1 KiB TG SRAM, 1x cO reg pressure, unmasked interior fast path!)
// Cuts threadgroup barriers per KV tile from 11 -> 5 (-55%), halves live accumulator registers, and skips causal/SWA
// masks on interior tiles.
// Dispatch: grid = (ceil(B/32), HQ, 1), tg = (128, 1, 1)
kernel void flash_prefill_gqa_gate_v3(
    device const bfloat* Q         [[buffer(0)]],
    device const uchar* k_cache    [[buffer(1)]],
    device const uchar* v_cache    [[buffer(2)]],
    device const half2* k_scales   [[buffer(3)]],
    device const half2* v_scales   [[buffer(4)]],
    device const bfloat* gate_buf  [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FlashPrefillParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 32u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint q_cnt = min(32u, p.B - q_base);

    uint q_base64 = q_base & ~63u;
    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base64 + 1u) > p.window_size)
                     ? (p.pos_offset + q_base64 + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;
    uint q_pos_min = p.pos_offset + q_base;
    uint q_pos_max = p.pos_offset + q_base + q_cnt - 1u;

    constexpr auto desc_qk = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[32][64];
    threadgroup bfloat smKV[64][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  smS[32][64];
    threadgroup float  sm_alpha[32];

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],  extents<int32_t, 64, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smKV[0][0], extents<int32_t, 64, 64>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0],  extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smS[0][0],  extents<int32_t, 64, 32>());

    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    // Load Q[32][64] (128 threads -> 32 rows x 4 chunks of 16 bfloats)
    uint q32_r = tid >> 2;
    uint q32_c = (tid & 3u) << 4;
    if (q32_r < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + q32_r) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + q32_c;
        *(threadgroup ulong2*)&smQ[q32_r][q32_c]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[q32_r][q32_c + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[q32_r][q32_c]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[q32_r][q32_c + 8u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_r = tid >> 1;
    uint kv_h = tid & 1u;
    uint kv_c = kv_h << 5;

    float m0[8], l0[8];
    for (uint i = 0u; i < 8u; ++i) { m0[i] = -1e38f; l0[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        uint tile_cnt = min(64u, p_max - kp);

        // 1. Load K[64][64]
        if (kv_r < tile_cnt) {
            uint k_pos = kp + kv_r;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            load_kv_row_half_d64(k_cache, k_scales, hs, p.kv_mode, kv_h, &smKV[kv_r][0]);
        } else {
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S = Q @ K^T
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax -> smP + sm_alpha (unmasked interior fast path!)
        bool full_interior = (tile_cnt == 64u) && (kp + 63u <= q_pos_min) &&
                             ((p.is_sliding == 0u) || (q_pos_max < kp + p.window_size));
        if (full_interior) {
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                if (r < q_cnt) {
                    float s0 = smS[r][lane] * qscale;
                    float s1 = smS[r][lane + 32u] * qscale;
                    float m_new = max(m0[i], simd_max(max(s0, s1)));
                    float alpha = (m0[i] > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                    float p0 = exp2(s0 - m_new);
                    float p1 = exp2(s1 - m_new);
                    l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                    m0[i] = m_new;
                    if (lane == 0u) sm_alpha[r] = alpha;
                    smP[r][lane]       = (bfloat)p0;
                    smP[r][lane + 32u] = (bfloat)p1;
                } else {
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                    smP[r][lane]       = (bfloat)0.0f;
                    smP[r][lane + 32u] = (bfloat)0.0f;
                }
            }
        } else {
            uint k_pos0 = kp + lane;
            uint k_pos1 = kp + lane + 32u;
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                if (r < q_cnt) {
                    uint q_pos = p.pos_offset + q_base + r;
                    bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    float s0 = v0 ? (smS[r][lane] * qscale) : -1e38f;
                    float s1 = v1 ? (smS[r][lane + 32u] * qscale) : -1e38f;
                    float m_new = max(m0[i], simd_max(max(s0, s1)));
                    float alpha = (m0[i] > -1e30f && m_new > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                    float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                    m0[i] = m_new;
                    if (lane == 0u) sm_alpha[r] = alpha;
                    smP[r][lane]       = (bfloat)p0;
                    smP[r][lane + 32u] = (bfloat)p1;
                } else {
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                    smP[r][lane]       = (bfloat)0.0f;
                    smP[r][lane + 32u] = (bfloat)0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Load V[64][64] AND rescale cO concurrently before ONE barrier!
        if (kp > p_min) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
        }
        if (kv_r < tile_cnt) {
            uint k_pos = kp + kv_r;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            load_kv_row_half_d64(v_cache, v_scales, hs, p.kv_mode, kv_h, &smKV[kv_r][0]);
        } else {
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. NAX P @ V
        op_pv.run(tP, tKV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cO.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
            float o0 = smS[r][lane] * inv_l;
            float o1 = smS[r][lane + 32u] * inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
}

// P15-L1d: Paged 5-Barrier BQ=32, BK=64 FlashPrefill v3 (serves both paged global NoPE & SWA rings!)
// Dispatch: grid = (ceil(B/32), HQ, 1), tg = (128, 1, 1)
kernel void flash_prefill_gqa_gate_paged_v3(
    device const bfloat* Q               [[buffer(0)]],
    device const uchar* k_cache          [[buffer(1)]],
    device const uchar* v_cache          [[buffer(2)]],
    device const half2* k_scales         [[buffer(3)]],
    device const half2* v_scales         [[buffer(4)]],
    device const bfloat* gate_buf        [[buffer(5)]],
    device bfloat* out                   [[buffer(6)]],
    device const uint32_t* page_table    [[buffer(7)]],
    constant FlashPrefillPagedParams& p  [[buffer(8)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 32u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint q_cnt = min(32u, p.B - q_base);

    uint q_base64 = q_base & ~63u;
    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base64 + 1u) > p.window_size)
                     ? (p.pos_offset + q_base64 + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;
    uint q_pos_min = p.pos_offset + q_base;
    uint q_pos_max = p.pos_offset + q_base + q_cnt - 1u;

    constexpr auto desc_qk = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[32][64];
    threadgroup bfloat smKV[64][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  smS[32][64];
    threadgroup float  sm_alpha[32];

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],  extents<int32_t, 64, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smKV[0][0], extents<int32_t, 64, 64>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0],  extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smS[0][0],  extents<int32_t, 64, 32>());

    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    uint q32_r = tid >> 2;
    uint q32_c = (tid & 3u) << 4;
    if (q32_r < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + q32_r) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + q32_c;
        *(threadgroup ulong2*)&smQ[q32_r][q32_c]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[q32_r][q32_c + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[q32_r][q32_c]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[q32_r][q32_c + 8u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_r = tid >> 1;
    uint kv_h = tid & 1u;
    uint kv_c = kv_h << 5;

    float m0[8], l0[8];
    for (uint i = 0u; i < 8u; ++i) { m0[i] = -1e38f; l0[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        uint tile_cnt = min(64u, p_max - kp);

        if (kv_r < tile_cnt) {
            uint k_pos = kp + kv_r;
            uint64_t hs = paged_kv_head_slot(page_table, p.slot_id, k_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
            load_kv_row_half_d64(k_cache, k_scales, hs, p.kv_mode, kv_h, &smKV[kv_r][0]);
        } else {
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_interior = (tile_cnt == 64u) && (kp + 63u <= q_pos_min) &&
                             ((p.is_sliding == 0u) || (q_pos_max < kp + p.window_size));
        if (full_interior) {
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                if (r < q_cnt) {
                    float s0 = smS[r][lane] * qscale;
                    float s1 = smS[r][lane + 32u] * qscale;
                    float m_new = max(m0[i], simd_max(max(s0, s1)));
                    float alpha = (m0[i] > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                    float p0 = exp2(s0 - m_new);
                    float p1 = exp2(s1 - m_new);
                    l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                    m0[i] = m_new;
                    if (lane == 0u) sm_alpha[r] = alpha;
                    smP[r][lane]       = (bfloat)p0;
                    smP[r][lane + 32u] = (bfloat)p1;
                } else {
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                    smP[r][lane]       = (bfloat)0.0f;
                    smP[r][lane + 32u] = (bfloat)0.0f;
                }
            }
        } else {
            uint k_pos0 = kp + lane;
            uint k_pos1 = kp + lane + 32u;
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                if (r < q_cnt) {
                    uint q_pos = p.pos_offset + q_base + r;
                    bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    float s0 = v0 ? (smS[r][lane] * qscale) : -1e38f;
                    float s1 = v1 ? (smS[r][lane + 32u] * qscale) : -1e38f;
                    float m_new = max(m0[i], simd_max(max(s0, s1)));
                    float alpha = (m0[i] > -1e30f && m_new > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                    float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                    m0[i] = m_new;
                    if (lane == 0u) sm_alpha[r] = alpha;
                    smP[r][lane]       = (bfloat)p0;
                    smP[r][lane + 32u] = (bfloat)p1;
                } else {
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                    smP[r][lane]       = (bfloat)0.0f;
                    smP[r][lane + 32u] = (bfloat)0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kp > p_min) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
        }
        if (kv_r < tile_cnt) {
            uint k_pos = kp + kv_r;
            uint64_t hs = paged_kv_head_slot(page_table, p.slot_id, k_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
            load_kv_row_half_d64(v_cache, v_scales, hs, p.kv_mode, kv_h, &smKV[kv_r][0]);
        } else {
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP, tKV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cO.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
            float o0 = smS[r][lane] * inv_l;
            float o1 = smS[r][lane + 32u] * inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
}

// P15-L2a: 2-SG High-Occupancy Striped NVFP4 NAX 16x32x64 (ONLY 4 KiB smW[32][64] -> 8 TGs/core!)
// Replaces ALU-bound SIMT gemv_nvfp4_mb (438 GB/s @ M=8) with 123.7 TFLOPS NAX tensor core!
// Dispatch: grid = (ceil(N/32), ceil(M/16), 1), tg = (64, 1, 1) [2 SIMD groups]
kernel void gemm_nvfp4_nax_16x32(
    device bfloat* A          [[buffer(0)]],
    device const uchar* W     [[buffer(1)]],
    device const uchar* sc    [[buffer(2)]],
    device const float* sc2   [[buffer(3)]],
    device bfloat* C          [[buffer(4)]],
    constant GemmNaxParams& p [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint nt = ((uint)p.N + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<2>> op;

    threadgroup bfloat smW[32][64]; // 4 KiB!
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 32>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint w_r = tid >> 1;          // 0..31
    uint w_col = (tid & 1u) << 5; // 0 or 32
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < (uint)p.N);
    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb;
    uint64_t rs = (uint64_t)row_g * kg;

    for (int32_t k = 0; k < p.K; k += 64) {
        uint k_col = (uint)k + w_col;
        if (valid_r && (k_col + 32u) <= (uint)p.K) {
            uint4 w4 = *(device const uint4*)(W + rw + (uint64_t)(k_col >> 1));
            uint64_t sp = rs + (uint64_t)(k_col >> 4);
            dequant_nvfp4_16_to_bf16(w4.xy, sc[sp],      &smW[w_r][w_col]);
            dequant_nvfp4_16_to_bf16(w4.zw, sc[sp + 1u], &smW[w_r][w_col + 16u]);
        } else {
            for (uint g = 0u; g < 2u; ++g) {
                uint kc = k_col + (g << 4);
                if (valid_r && (kc + 16u) <= (uint)p.K) {
                    dequant_nvfp4_16_to_bf16(*(device const uint2*)(W + rw + (uint64_t)(kc >> 1)), sc[rs + (uint64_t)(kc >> 4)], &smW[w_r][w_col + (g << 4)]);
                } else {
                    *(threadgroup ulong2*)(&smW[w_r][w_col + (g << 4)])      = ulong2(0ull);
                    *(threadgroup ulong2*)(&smW[w_r][w_col + (g << 4) + 8u]) = ulong2(0ull);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool per_row = ((p._pad & 1) != 0);
    float s2_0 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float s2 = per_row ? sc2[col] : s2_0;
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * s2);
            }
        }
    }
}


// ============================================================================
// Move 37 Round 2 M5 Ultra Prefill Super-Kernels
// Credits:
//   - Direct-Gather BM=128 BK=128 padded Ws[64*136] 8-SG NAX MoE architecture
//     adapted from @LazyLocalLLM (opt-v8b, https://github.com/LazyLocalLLM/glm53-m5-ultra)
//     building on @u1tra_instinct (drowzeys) and @ashxhart (TensorFold).
// ============================================================================

inline short2 r2_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

inline void r2_dequant_fp8_32_bf4(uint4 v0, uint4 v1, float sc, threadgroup bfloat4* d) {
    d[0] = bfloat4(fp8_unpack4_f4(v0.x) * sc);
    d[1] = bfloat4(fp8_unpack4_f4(v0.y) * sc);
    d[2] = bfloat4(fp8_unpack4_f4(v0.z) * sc);
    d[3] = bfloat4(fp8_unpack4_f4(v0.w) * sc);
    d[4] = bfloat4(fp8_unpack4_f4(v1.x) * sc);
    d[5] = bfloat4(fp8_unpack4_f4(v1.y) * sc);
    d[6] = bfloat4(fp8_unpack4_f4(v1.z) * sc);
    d[7] = bfloat4(fp8_unpack4_f4(v1.w) * sc);
}

template <typename P>
inline void r2_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r2_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// 1. Direct-Gather BM=128 BN=64(32G+32U) BK=128 Ws[64*136] 8-SG FP8-g32-MSE MoE Gate+Up+SiLU
//    - Uses moe_build_expert_buckets_flat with tile_m=128, grid_x_gu=N/32, grid_x_dn=N/64.
//    - Writes mid_sorted[m0 + r, col] in contiguous sorted order for moe_prefill_down_fp8_g32_seg128!
//    - Zero smA TG SRAM (17.0 KiB total), 0 bank conflicts, 2x fewer expert DRAM reloads & barriers.
//    Dispatch: grid indirect = (N/32, total_tiles, 1), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_prefill_gate_up_swiglu_fp8_g32_seg128(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_up_w       [[buffer(3)]],
    device const half2* gate_up_sc      [[buffer(4)]],
    device bfloat* mid_sorted           [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    const uint packed = expert_offs[p.num_experts + 1u + tgid.y];
    const uint e = packed & 0xFFu;
    if (e >= p.num_experts) return;
    const uint m0 = expert_offs[e] + (packed >> 8);
    const uint end = expert_offs[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(128u, end - m0);
    const uint n_tile = stripe_tile_id(tgid.x, p.N >> 5);
    const uint n0 = n_tile * 32u;
    if (n0 >= p.N) return;

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, padded stride 136 = zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            const uint tok = sorted_rts[m0 + (uint)r] / p.top_k;
            a_off[m][i] = (uint64_t)tok * p.K + (uint64_t)home.x;
        }
    }

    const uint rw    = tid >> 2;          // 0..63
    const uint ch    = tid & 3u;          // 0..3 (32-elem FP8 group)
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u); // 0..31
    const uint row_g = n0 + n_loc;
    const uint64_t kg = (uint64_t)(p.K >> 5);
    const uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    device const uchar* wbase = gate_up_w + (uint64_t)e * 2ull * exp_half + (is_up ? exp_half : 0ull) + (uint64_t)row_g * (uint64_t)p.K + (uint64_t)(ch << 5);
    device const half2* sbase = gate_up_sc + ((uint64_t)e * p.N + row_g) * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v0 = *(device const uint4*)(wbase + kb);
        const uint4 v1 = *(device const uint4*)(wbase + kb + 16u);
        const half2 sc2 = sbase[kb >> 5];
        const float sc = is_up ? (float)sc2.y : (float)sc2.x;
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r2_dequant_fp8_32_bf4(v0, v1, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = X + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r0 = home.y + i * 8;
            if (r0 < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float gv = (float)(bfloat)(c0_acc[i * 4 + j] * INV_BIAS);
                    const float uv = (float)(bfloat)(c0_acc[8 + i * 4 + j] * INV_BIAS);
                    o4[j] = (bfloat)(silu_f32(gv) * uv);
                }
                *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r0)) * p.N + col_base) = o4;
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r1 = 16 + home.y + i * 8;
                if (r1 < live) {
                    bfloat4 o4;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const float gv = (float)(bfloat)(c1_acc[i * 4 + j] * INV_BIAS);
                        const float uv = (float)(bfloat)(c1_acc[8 + i * 4 + j] * INV_BIAS);
                        o4[j] = (bfloat)(silu_f32(gv) * uv);
                    }
                    *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r1)) * p.N + col_base) = o4;
                }
            }
        }
    }
}

// 2. BM=128 BN=64 BK=128 Ws[64*136] 8-SG FP8-g32-MSE MoE Down (contiguous sorted read + direct scatter!)
//    Dispatch: grid indirect = (N/64, total_tiles, 1), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_prefill_down_fp8_g32_seg128(
    device const bfloat* mid_sorted     [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* down_w          [[buffer(3)]],
    device const half* down_sc          [[buffer(4)]],
    device bfloat* out                  [[buffer(5)]],
    constant MoePrefillParams& p        [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    const uint packed = expert_offs[p.num_experts + 1u + tgid.y];
    const uint e = packed & 0xFFu;
    if (e >= p.num_experts) return;
    const uint m0 = expert_offs[e] + (packed >> 8);
    const uint end = expert_offs[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(128u, end - m0);
    const uint n_tile = stripe_tile_id(tgid.x, p.N >> 6);
    const uint h0 = n_tile * 64u;
    if (h0 >= p.N) return;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(m0 + (uint)r0) * p.K + home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(m0 + (uint)r1) * p.K + home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(m0 + (uint)r2) * p.K + home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(m0 + (uint)r3) * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint64_t wrow = (uint64_t)e * p.N + h0 + rw;
    const uint64_t kg = (uint64_t)(p.K >> 5);
    device const uchar* wbase = down_w + wrow * (uint64_t)p.K + (uint64_t)(ch << 5);
    device const half* sbase = down_sc + wrow * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v0 = *(device const uint4*)(wbase + kb);
        const uint4 v1 = *(device const uint4*)(wbase + kb + 16u);
        const float sc = (float)sbase[kb >> 5];
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r2_dequant_fp8_32_bf4(v0, v1, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, xr2 + kb + koff, xr3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_s = sorted_rts[m0 + (uint)(tm + rr)];
                device bfloat* yrow = out + (uint64_t)dst_s * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4(
                    (bfloat)(c0_acc[i*4+0] * INV_BIAS), (bfloat)(c0_acc[i*4+1] * INV_BIAS),
                    (bfloat)(c0_acc[i*4+2] * INV_BIAS), (bfloat)(c0_acc[i*4+3] * INV_BIAS));
                *(device bfloat4*)(yrow + col1) = bfloat4(
                    (bfloat)(c0_acc[8+i*4+0] * INV_BIAS), (bfloat)(c0_acc[8+i*4+1] * INV_BIAS),
                    (bfloat)(c0_acc[8+i*4+2] * INV_BIAS), (bfloat)(c0_acc[8+i*4+3] * INV_BIAS));
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint dst_s = sorted_rts[m0 + (uint)(tm + rr)];
                    device bfloat* yrow = out + (uint64_t)dst_s * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4(
                        (bfloat)(c1_acc[i*4+0] * INV_BIAS), (bfloat)(c1_acc[i*4+1] * INV_BIAS),
                        (bfloat)(c1_acc[i*4+2] * INV_BIAS), (bfloat)(c1_acc[i*4+3] * INV_BIAS));
                    *(device bfloat4*)(yrow + col1) = bfloat4(
                        (bfloat)(c1_acc[8+i*4+0] * INV_BIAS), (bfloat)(c1_acc[8+i*4+1] * INV_BIAS),
                        (bfloat)(c1_acc[8+i*4+2] * INV_BIAS), (bfloat)(c1_acc[8+i*4+3] * INV_BIAS));
                }
            }
        }
    }
}

// 3. N-Outer, M-Inner Swizzled 64x128 4-SG BF16 NAX Dense Prefill (up to ~115 TFLOPS on M5 Ultra!)
//    Dispatch: grid = (ceil(M/64), ceil(N/128), 1), tg = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_nax_swiz_64x128(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    const uint num_ny = ((uint)p.N + 127u) >> 7;
    const int32_t m0 = (int32_t)(tgid.x * 64u);
    const int32_t n0 = (int32_t)(stripe_tile_id(tgid.y, num_ny) * 128u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (m0 + 64 <= p.M && n0 + 128 <= p.N) {
        auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const int32_t col = n0 + (int32_t)idx[0];
                const int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
                }
            }
        }
    }
}

// 4. BQ=64, BK=64, 8-SG Direct-KV NAX FlashPrefill v4 (BF16 KV, 0 smKV copies, 3 barriers/tile!)
//    Dispatch: grid = (ceil(B/64), HQ, 1), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_prefill_gqa_gate_v4(
    device const bfloat* Q         [[buffer(0)]],
    device const uchar* k_cache    [[buffer(1)]],
    device const uchar* v_cache    [[buffer(2)]],
    device const half2* k_scales   [[buffer(3)]],
    device const half2* v_scales   [[buffer(4)]],
    device const bfloat* gate_buf  [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FlashPrefillParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    (void)k_scales; (void)v_scales;
    const uint q_base = tgid.x * 64u;
    const uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    const uint gqa = p.HQ / p.HK;
    const uint kh = qh / gqa;
    const uint q_cnt = min(64u, p.B - q_base);
    const uint q_pos_min = p.pos_offset + q_base;
    const uint q_pos_max = q_pos_min + q_cnt - 1u;
    const uint p_min_raw = (p.is_sliding != 0u && (q_pos_min + 1u) > p.window_size)
                         ? (q_pos_min + 1u - p.window_size) : 0u;
    const uint p_min = p_min_raw & ~63u;
    const uint p_max = q_pos_min + q_cnt;

    threadgroup bfloat smQ[64][64];
    threadgroup float  smS[64][64];
    threadgroup bfloat* smP_base = (threadgroup bfloat*)(&smS[0][0]);
    threadgroup float  sm_m[64];
    threadgroup float  sm_l[64];
    threadgroup float  sm_alpha[64];
    threadgroup uint   sm_any_rescale;

    const uint qr = tid >> 2;
    const uint qc = (tid & 3u) << 4;
    if (qr < q_cnt) {
        const uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    if (tid < 64u) {
        sm_m[tid] = -1e38f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smQ[0][0], extents<int32_t, 64, 64>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smP_base, extents<int32_t, 64, 64>());
    device bfloat* k_head = (device bfloat*)k_cache + (uint64_t)kh * (uint64_t)p.kv_capacity * 64ull;
    device bfloat* v_head = (device bfloat*)v_cache + (uint64_t)kh * (uint64_t)p.kv_capacity * 64ull;

    auto tK_dummy = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_head, dextents<int32_t, 2>(64, 64));
    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK_dummy), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        const uint tile_cnt = min(64u, p_max - kp);
        const uint slot = (p.is_sliding != 0u) ? (kp % p.kv_capacity) : kp;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_head + (uint64_t)slot * 64ull, dextents<int32_t, 2>(64, (int32_t)tile_cnt));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_head + (uint64_t)slot * 64ull, dextents<int32_t, 2>(64, (int32_t)tile_cnt));

        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op_qk.run(tQ, tK, cS);
        if (kp > p_min) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * qscale;
            }
        }
        if (tid == 0u) sm_any_rescale = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_interior = (tile_cnt == 64u) && (kp + 63u <= q_pos_min) &&
                                   ((p.is_sliding == 0u) || (q_pos_max < kp + p.window_size));
        bfloat rp0[8], rp1[8];
        uint local_changed = 0u;
        if (full_interior) {
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg + ri * 8u;
                if (r < q_cnt) {
                    const float s0 = smS[r][lane];
                    const float s1 = smS[r][lane + 32u];
                    const float m_old = sm_m[r];
                    const float m_new = max(m_old, simd_max(max(s0, s1)));
                    const float alpha = (m_old > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                    if (alpha != 1.0f) local_changed = 1u;
                    const float p0 = exp2(s0 - m_new);
                    const float p1 = exp2(s1 - m_new);
                    const float p_sum = simd_sum(p0 + p1);
                    rp0[ri] = (bfloat)p0;
                    rp1[ri] = (bfloat)p1;
                    if (lane == 0u) {
                        sm_alpha[r] = alpha;
                        sm_l[r] = sm_l[r] * alpha + p_sum;
                        sm_m[r] = m_new;
                    }
                } else {
                    rp0[ri] = (bfloat)0.0f;
                    rp1[ri] = (bfloat)0.0f;
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                }
            }
        } else {
            const uint k_pos0 = kp + lane;
            const uint k_pos1 = kp + lane + 32u;
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg + ri * 8u;
                if (r < q_cnt) {
                    const uint q_pos = q_pos_min + r;
                    const bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    const bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    const float s0 = v0 ? smS[r][lane] : -1e38f;
                    const float s1 = v1 ? smS[r][lane + 32u] : -1e38f;
                    const float m_old = sm_m[r];
                    const float m_new = max(m_old, simd_max(max(s0, s1)));
                    const float alpha = (m_old > -1e30f && m_new > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                    if (alpha != 1.0f) local_changed = 1u;
                    const float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    const float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    const float p_sum = simd_sum(p0 + p1);
                    rp0[ri] = (bfloat)p0;
                    rp1[ri] = (bfloat)p1;
                    if (lane == 0u) {
                        sm_alpha[r] = alpha;
                        sm_l[r] = sm_l[r] * alpha + p_sum;
                        sm_m[r] = m_new;
                    }
                } else {
                    rp0[ri] = (bfloat)0.0f;
                    rp1[ri] = (bfloat)0.0f;
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                }
            }
        }
        if (lane == 0u && local_changed != 0u) sm_any_rescale = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            const uint r = sg + ri * 8u;
            smP_base[r * 64u + lane]       = rp0[ri];
            smP_base[r * 64u + lane + 32u] = rp1[ri];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kp > p_min && sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tV, cO);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            smS[(uint)idx[1]][(uint)idx[0]] = cO[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        const uint r = sg + ri * 8u;
        if (r < q_cnt) {
            const uint b = q_base + r;
            const float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            const float o0 = smS[r][lane] * inv_l;
            const float o1 = smS[r][lane + 32u] * inv_l;
            const float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            const uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            const uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
}

// 5. Paged BQ=64, BK=64, 8-SG Direct-Page-Tensor NAX FlashPrefill v4 (BF16 KV, 0 smKV copies!)
//    Every 64-tok page [phys_page, HK, 64, 64] (global) & SWA 64-aligned slice is a direct NAX tensor!
//    Dispatch: grid = (ceil(B/64), HQ, 1), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_prefill_gqa_gate_paged_v4(
    device const bfloat* Q             [[buffer(0)]],
    device const uchar* k_cache        [[buffer(1)]],
    device const uchar* v_cache        [[buffer(2)]],
    device const half2* k_scales       [[buffer(3)]],
    device const half2* v_scales       [[buffer(4)]],
    device const bfloat* gate_buf      [[buffer(5)]],
    device bfloat* out                 [[buffer(6)]],
    device const uint32_t* page_table  [[buffer(7)]],
    constant FlashPrefillPagedParams& p [[buffer(8)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    (void)k_scales; (void)v_scales;
    const uint q_base = tgid.x * 64u;
    const uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    const uint gqa = p.HQ / p.HK;
    const uint kh = qh / gqa;
    const uint q_cnt = min(64u, p.B - q_base);
    const uint q_pos_min = p.pos_offset + q_base;
    const uint q_pos_max = q_pos_min + q_cnt - 1u;
    const uint p_min_raw = (p.is_sliding != 0u && (q_pos_min + 1u) > p.window_size)
                         ? (q_pos_min + 1u - p.window_size) : 0u;
    const uint p_min = p_min_raw & ~63u;
    const uint p_max = q_pos_min + q_cnt;

    threadgroup bfloat smQ[64][64];
    threadgroup float  smS[64][64];
    threadgroup bfloat* smP_base = (threadgroup bfloat*)(&smS[0][0]);
    threadgroup float  sm_m[64];
    threadgroup float  sm_l[64];
    threadgroup float  sm_alpha[64];
    threadgroup uint   sm_any_rescale;

    const uint qr = tid >> 2;
    const uint qc = (tid & 3u) << 4;
    if (qr < q_cnt) {
        const uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    if (tid < 64u) {
        sm_m[tid] = -1e38f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smQ[0][0], extents<int32_t, 64, 64>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smP_base, extents<int32_t, 64, 64>());
    device bfloat* k_bf = (device bfloat*)k_cache;
    device bfloat* v_bf = (device bfloat*)v_cache;
    const uint64_t pt_base = (uint64_t)p.slot_id * (uint64_t)p.max_pages_per_seq;
    const uint64_t swa_head_base = ((uint64_t)p.slot_id * (uint64_t)p.HK + (uint64_t)kh) * (uint64_t)p.kv_capacity * 64ull;

    auto tK_dummy = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_bf, dextents<int32_t, 2>(64, 64));
    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK_dummy), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        const uint tile_cnt = min(64u, p_max - kp);
        uint64_t kv_off;
        if (p.is_sliding != 0u) {
            kv_off = swa_head_base + (uint64_t)(kp % p.kv_capacity) * 64ull;
        } else {
            const uint phys_page = page_table[pt_base + (kp >> 6)];
            kv_off = ((uint64_t)phys_page * (uint64_t)p.HK + (uint64_t)kh) * 4096ull;
        }
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_bf + kv_off, dextents<int32_t, 2>(64, (int32_t)tile_cnt));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_bf + kv_off, dextents<int32_t, 2>(64, (int32_t)tile_cnt));

        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op_qk.run(tQ, tK, cS);
        if (kp > p_min) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * qscale;
            }
        }
        if (tid == 0u) sm_any_rescale = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_interior = (tile_cnt == 64u) && (kp + 63u <= q_pos_min) &&
                                   ((p.is_sliding == 0u) || (q_pos_max < kp + p.window_size));
        bfloat rp0[8], rp1[8];
        uint local_changed = 0u;
        if (full_interior) {
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg + ri * 8u;
                if (r < q_cnt) {
                    const float s0 = smS[r][lane];
                    const float s1 = smS[r][lane + 32u];
                    const float m_old = sm_m[r];
                    const float m_new = max(m_old, simd_max(max(s0, s1)));
                    const float alpha = (m_old > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                    if (alpha != 1.0f) local_changed = 1u;
                    const float p0 = exp2(s0 - m_new);
                    const float p1 = exp2(s1 - m_new);
                    const float p_sum = simd_sum(p0 + p1);
                    rp0[ri] = (bfloat)p0;
                    rp1[ri] = (bfloat)p1;
                    if (lane == 0u) {
                        sm_alpha[r] = alpha;
                        sm_l[r] = sm_l[r] * alpha + p_sum;
                        sm_m[r] = m_new;
                    }
                } else {
                    rp0[ri] = (bfloat)0.0f;
                    rp1[ri] = (bfloat)0.0f;
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                }
            }
        } else {
            const uint k_pos0 = kp + lane;
            const uint k_pos1 = kp + lane + 32u;
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg + ri * 8u;
                if (r < q_cnt) {
                    const uint q_pos = q_pos_min + r;
                    const bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    const bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    const float s0 = v0 ? smS[r][lane] : -1e38f;
                    const float s1 = v1 ? smS[r][lane + 32u] : -1e38f;
                    const float m_old = sm_m[r];
                    const float m_new = max(m_old, simd_max(max(s0, s1)));
                    const float alpha = (m_old > -1e30f && m_new > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                    if (alpha != 1.0f) local_changed = 1u;
                    const float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    const float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    const float p_sum = simd_sum(p0 + p1);
                    rp0[ri] = (bfloat)p0;
                    rp1[ri] = (bfloat)p1;
                    if (lane == 0u) {
                        sm_alpha[r] = alpha;
                        sm_l[r] = sm_l[r] * alpha + p_sum;
                        sm_m[r] = m_new;
                    }
                } else {
                    rp0[ri] = (bfloat)0.0f;
                    rp1[ri] = (bfloat)0.0f;
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                }
            }
        }
        if (lane == 0u && local_changed != 0u) sm_any_rescale = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            const uint r = sg + ri * 8u;
            smP_base[r * 64u + lane]       = rp0[ri];
            smP_base[r * 64u + lane + 32u] = rp1[ri];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kp > p_min && sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tV, cO);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            smS[(uint)idx[1]][(uint)idx[0]] = cO[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        const uint r = sg + ri * 8u;
        if (r < q_cnt) {
            const uint b = q_base + r;
            const float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            const float o0 = smS[r][lane] * inv_l;
            const float o1 = smS[r][lane + 32u] * inv_l;
            const float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            const uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            const uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
}


// ============================================================================
// Move 37 R2 Wave 2: Direct-Gather BM=128 BK=64 Ws[64*72] 8-SG BF16 MoE Prefill
// Eliminates Zipfian tail serialization & 4x weight reloads on L0 & L61 BF16 MoE!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_prefill_gate_up_swiglu_bf16_seg128(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const bfloat* gate_up_w      [[buffer(3)]],
    device bfloat* mid_sorted           [[buffer(4)]],
    constant MoePrefillParams& p        [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    const uint packed = expert_offs[p.num_experts + 1u + tgid.y];
    const uint e = packed & 0xFFu;
    if (e >= p.num_experts) return;
    const uint m0 = expert_offs[e] + (packed >> 8);
    const uint end = expert_offs[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(128u, end - m0);
    const uint n_tile = stripe_tile_id(tgid.x, p.N >> 5);
    const uint n0 = n_tile * 32u;
    if (n0 >= p.N) return;

    threadgroup bfloat Ws[64 * 72]; // 9.0 KiB, padded stride 72 = zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            const uint tok = sorted_rts[m0 + (uint)r] / p.top_k;
            a_off[m][i] = (uint64_t)tok * p.K + (uint64_t)home.x;
        }
    }

    const uint rw    = tid >> 2;          // 0..63
    const uint ch    = tid & 3u;          // 0..3 (16 BF16 elems per thread = 64 total)
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u); // 0..31
    const uint row_g = n0 + n_loc;
    const uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    device const bfloat* wbase = gate_up_w + (uint64_t)e * 2ull * exp_half + (is_up ? exp_half : 0ull) + (uint64_t)row_g * (uint64_t)p.K + (uint64_t)(ch << 4);
    threadgroup ulong2* wdst = (threadgroup ulong2*)(Ws + rw * 72u + (ch << 4));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const ulong2 v0 = *(device const ulong2*)(wbase + kb);
        const ulong2 v1 = *(device const ulong2*)(wbase + kb + 8u);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        wdst[0] = v0;
        wdst[1] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = X + kb;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r2_load_b_tg(pb, Ws, 72, tn, kk, home);
                r2_load_a_dev(pa, xg + kk + a_off[0][0], xg + kk + a_off[0][1]);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r2_load_a_dev(pa, xg + kk + a_off[1][0], xg + kk + a_off[1][1]);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r0 = home.y + i * 8;
            if (r0 < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float gv = (float)(bfloat)(c0_acc[i * 4 + j]);
                    const float uv = (float)(bfloat)(c0_acc[8 + i * 4 + j]);
                    o4[j] = (bfloat)(silu_f32(gv) * uv);
                }
                *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r0)) * p.N + col_base) = o4;
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r1 = 16 + home.y + i * 8;
                if (r1 < live) {
                    bfloat4 o4;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const float gv = (float)(bfloat)(c1_acc[i * 4 + j]);
                        const float uv = (float)(bfloat)(c1_acc[8 + i * 4 + j]);
                        o4[j] = (bfloat)(silu_f32(gv) * uv);
                    }
                    *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r1)) * p.N + col_base) = o4;
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_prefill_down_bf16_seg128(
    device const bfloat* mid_sorted     [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const bfloat* down_w         [[buffer(3)]],
    device bfloat* out                  [[buffer(4)]],
    constant MoePrefillParams& p        [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    const uint packed = expert_offs[p.num_experts + 1u + tgid.y];
    const uint e = packed & 0xFFu;
    if (e >= p.num_experts) return;
    const uint m0 = expert_offs[e] + (packed >> 8);
    const uint end = expert_offs[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(128u, end - m0);
    const uint n_tile = stripe_tile_id(tgid.x, p.N >> 6);
    const uint h0 = n_tile * 64u;
    if (h0 >= p.N) return;

    threadgroup bfloat Ws[64 * 72];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(m0 + (uint)r0) * p.K + home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(m0 + (uint)r1) * p.K + home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(m0 + (uint)r2) * p.K + home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(m0 + (uint)r3) * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint64_t wrow = (uint64_t)e * p.N + h0 + rw;
    device const bfloat* wbase = down_w + wrow * (uint64_t)p.K + (uint64_t)(ch << 4);
    threadgroup ulong2* wdst = (threadgroup ulong2*)(Ws + rw * 72u + (ch << 4));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const ulong2 v0 = *(device const ulong2*)(wbase + kb);
        const ulong2 v1 = *(device const ulong2*)(wbase + kb + 8u);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        wdst[0] = v0;
        wdst[1] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r2_load_b_tg(pb, Ws, 72, tn, kk, home);
                r2_load_a_dev(pa, xr0 + kb + kk, xr1 + kb + kk);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r2_load_a_dev(pa, xr2 + kb + kk, xr3 + kb + kk);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_s = sorted_rts[m0 + (uint)(tm + rr)];
                device bfloat* yrow = out + (uint64_t)dst_s * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4(
                    (bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1],
                    (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4(
                    (bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1],
                    (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint dst_s = sorted_rts[m0 + (uint)(tm + rr)];
                    device bfloat* yrow = out + (uint64_t)dst_s * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4(
                        (bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1],
                        (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4(
                        (bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1],
                        (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

