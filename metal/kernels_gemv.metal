#include "common.metal"

// ============================================================================
// kernels_gemv.metal — High-BW Decode GEMV (B=1..8+), MoE & Sharded LM Head
// ============================================================================

struct GemvParams {
    uint32_t M;          // batch size B
    uint32_t N;          // output rows
    uint32_t K;          // input cols
    uint32_t group_size; // FP8: 0 = per-row scale, >0 = group-wise scale (e.g. 64); NVFP4: flags (bit0 = per-row scale2)
};

struct MoeParams {
    uint32_t M;          // batch size B
    uint32_t N;          // output cols (per rank: gate/up=2048, down=4096)
    uint32_t K;          // input cols  (per rank: gate/up=4096, down=2048)
    uint32_t top_k;      // 8
    uint32_t group_size; // FP8 only: 0 = per-row, >0 = group size
    uint32_t _pad;
};

struct LmHeadParams {
    uint32_t M;                 // batch size B
    uint32_t V_local;           // local vocab rows (101024)
    uint32_t K;                 // hidden_size (8192)
    uint32_t group_size;        // FP8: 0=per-row, >0=group; NVFP4: bit0=per-row scale2
    float output_multiplier;    // 0.17677669529663687
    float softcap;              // 20.0 (<=0 disables softcap)
};

struct TopKParams {
    uint32_t M;            // batch size B
    uint32_t V_local;      // local vocab size (101024)
    uint32_t vocab_offset; // rank * V_local
    uint32_t k_out;        // <= 64 (default 64)
};

struct TopKEntry {
    float logit;
    uint32_t token_id;
};

struct LocalTopKOutput {
    float max_logit;
    float sum_exp;
    uint32_t count;
    uint32_t _pad;
    TopKEntry entries[64];
};

// ----------------------------------------------------------------------------
// 1. gemv_bf16: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 x BF16 -> BF16, FP32 accum)
// Dispatch: grid = (ceil(N/4), ceil(M/8), 1), tg = (128, 1, 1) [4 SIMD groups]
// ----------------------------------------------------------------------------
kernel void gemv_bf16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    float acc[8];
    for (uint b = 0u; b < b_cnt; ++b) acc[b] = 0.0f;

    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    uint k_vec = p.K & ~7u;

    // 32 lanes * 8 BF16 (16 bytes ulong2) = 256 elements per step
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        ulong2 wraw = *(device const ulong2*)(w_row + k);
        float wv[8];
        unpack_bf16x8(wraw, wv);

        for (uint b = 0u; b < b_cnt; ++b) {
            ulong2 xraw = *(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)p.K + k);
            float xv[8];
            unpack_bf16x8(xraw, xv);
            float s0 = fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], wv[3] * xv[3])));
            float s1 = fma(wv[4], xv[4], fma(wv[5], xv[5], fma(wv[6], xv[6], wv[7] * xv[7])));
            acc[b] += s0 + s1;
        }
    }

    // Tail for K not divisible by 8
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float w = (float)w_row[k];
        for (uint b = 0u; b < b_cnt; ++b) {
            float x = (float)X[(uint64_t)(b0 + b) * (uint64_t)p.K + k];
            acc[b] = fma(w, x, acc[b]);
        }
    }

    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)sum;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. gemv_fp8: Y[M, N] = X[M, K] @ dequant(W_fp8[N, K], scales)^T
// scales: [N] float if group_size==0, else [N, K/group_size] float
// Dispatch: grid = (ceil(N/4), ceil(M/8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemv_fp8(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device bfloat* Y           [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    float acc[8];
    for (uint b = 0u; b < b_cnt; ++b) acc[b] = 0.0f;

    device const uchar* w_row = W + (uint64_t)row * (uint64_t)p.K;
    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const float* s_row = (gs > 0u) ? (scales + (uint64_t)row * (uint64_t)num_groups) : (scales + row);

    uint k_vec = p.K & ~15u;
    // 32 lanes * 16 FP8 bytes (16-byte uint4 load) = 512 elements per step
    for (uint k = lane * 16u; k < k_vec; k += 512u) {
        uint4 wpacked = *(device const uint4*)(w_row + k);
        uchar wb[16];
        wb[ 0] = (uchar)(wpacked.x      ); wb[ 1] = (uchar)(wpacked.x >>  8);
        wb[ 2] = (uchar)(wpacked.x >> 16); wb[ 3] = (uchar)(wpacked.x >> 24);
        wb[ 4] = (uchar)(wpacked.y      ); wb[ 5] = (uchar)(wpacked.y >>  8);
        wb[ 6] = (uchar)(wpacked.y >> 16); wb[ 7] = (uchar)(wpacked.y >> 24);
        wb[ 8] = (uchar)(wpacked.z      ); wb[ 9] = (uchar)(wpacked.z >>  8);
        wb[10] = (uchar)(wpacked.z >> 16); wb[11] = (uchar)(wpacked.z >> 24);
        wb[12] = (uchar)(wpacked.w      ); wb[13] = (uchar)(wpacked.w >>  8);
        wb[14] = (uchar)(wpacked.w >> 16); wb[15] = (uchar)(wpacked.w >> 24);

        float gscale = (gs > 0u) ? s_row[k / gs] : 1.0f;
        float wv[16];
        for (int i = 0; i < 16; ++i) {
            wv[i] = fp8_e4m3_to_float(wb[i]) * gscale;
        }

        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * (uint64_t)p.K + k;
            float xv0[8], xv1[8];
            unpack_bf16x8(*(device const ulong2*)(xp), xv0);
            unpack_bf16x8(*(device const ulong2*)(xp + 8u), xv1);
            float s0 = fma(wv[ 0], xv0[0], fma(wv[ 1], xv0[1], fma(wv[ 2], xv0[2], wv[ 3] * xv0[3])));
            float s1 = fma(wv[ 4], xv0[4], fma(wv[ 5], xv0[5], fma(wv[ 6], xv0[6], wv[ 7] * xv0[7])));
            float s2 = fma(wv[ 8], xv1[0], fma(wv[ 9], xv1[1], fma(wv[10], xv1[2], wv[11] * xv1[3])));
            float s3 = fma(wv[12], xv1[4], fma(wv[13], xv1[5], fma(wv[14], xv1[6], wv[15] * xv1[7])));
            acc[b] += (s0 + s1) + (s2 + s3);
        }
    }

    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float gscale = (gs > 0u) ? s_row[k / gs] : 1.0f;
        float w = fp8_e4m3_to_float(w_row[k]) * gscale;
        for (uint b = 0u; b < b_cnt; ++b) {
            float x = (float)X[(uint64_t)(b0 + b) * (uint64_t)p.K + k];
            acc[b] = fma(w, x, acc[b]);
        }
    }

    float row_scale = (gs == 0u) ? s_row[0] : 1.0f;
    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]) * row_scale;
        if (lane == 0u) {
            Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)sum;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. gemv_nvfp4: Y[M, N] = X[M, K] @ dequant_nvfp4(W, scales, scale2)^T
// W: [N, K/2] uchar, scales: [N, K/16] uchar E4M3, scale2: [1] or [N] float
// Dispatch: grid = (ceil(N/4), ceil(M/8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemv_nvfp4(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device bfloat* Y           [[buffer(4)]],
    constant GemvParams& p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    float acc[8];
    for (uint b = 0u; b < b_cnt; ++b) acc[b] = 0.0f;

    uint k_bytes = p.K >> 1;
    uint k_groups = p.K >> 4;
    device const uchar* w_row = W + (uint64_t)row * (uint64_t)k_bytes;
    device const uchar* s_row = scales + (uint64_t)row * (uint64_t)k_groups;

    // Fast path: 32 elements (2 NVFP4 groups = 16-byte uint4 burst) per lane => 1024 elements/step
    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        uint4 w4 = *(device const uint4*)(w_row + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(s_row[g0]);
        float sc1 = fp8_e4m3_to_float(s_row[g0 + 1u]);

        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * (uint64_t)p.K + k;
            float xv0[8], xv1[8], xv2[8], xv3[8];
            unpack_bf16x8(*(device const ulong2*)(xp), xv0);
            unpack_bf16x8(*(device const ulong2*)(xp + 8u), xv1);
            unpack_bf16x8(*(device const ulong2*)(xp + 16u), xv2);
            unpack_bf16x8(*(device const ulong2*)(xp + 24u), xv3);
            float d0 = nvfp4_dot8_u32(w4.x, xv0) + nvfp4_dot8_u32(w4.y, xv1);
            float d1 = nvfp4_dot8_u32(w4.z, xv2) + nvfp4_dot8_u32(w4.w, xv3);
            acc[b] = fma(d0, sc0, fma(d1, sc1, acc[b]));
        }
    }

    // Remainder groups of 16 (512 elements/step)
    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        uint2 w2 = *(device const uint2*)(w_row + (k >> 1));
        float sc = fp8_e4m3_to_float(s_row[k >> 4]);
        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * (uint64_t)p.K + k;
            float xv0[8], xv1[8];
            unpack_bf16x8(*(device const ulong2*)(xp), xv0);
            unpack_bf16x8(*(device const ulong2*)(xp + 8u), xv1);
            float d = nvfp4_dot8_u32(w2.x, xv0) + nvfp4_dot8_u32(w2.y, xv1);
            acc[b] = fma(d, sc, acc[b]);
        }
    }

    float s2 = (p.group_size & 1u) ? scale2[row] : scale2[0];
    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]) * s2;
        if (lane == 0u) {
            Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)sum;
        }
    }
}

// ----------------------------------------------------------------------------
// 4. moe_gate_up_swiglu_nvfp4:
// Fused gate_proj + up_proj + precise_swiglu for B tokens x top_k routed experts
// X: [M, K] BF16, inds: [M, top_k] u32
// gate_w/up_w: [E, N, K/2] uchar, scales: [E, N, K/16] uchar, scale2: [E] float
// mid: [M, top_k, N] BF16
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_gate_up_swiglu_nvfp4(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* gate_w       [[buffer(2)]],
    device const uchar* gate_scales  [[buffer(3)]],
    device const float* gate_scale2  [[buffer(4)]],
    device const uchar* up_w         [[buffer(5)]],
    device const uchar* up_scales    [[buffer(6)]],
    device const float* up_scale2    [[buffer(7)]],
    device bfloat* mid               [[buffer(8)]],
    constant MoeParams& p            [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint route = tgid.y;
    uint total_routes = p.M * p.top_k;
    if (route >= total_routes) return;

    uint tok = route / p.top_k;
    uint e = inds[route];

    uint64_t k_bytes = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    uint64_t w_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_bytes;
    uint64_t s_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_groups;

    device const uchar* gw = gate_w + w_off;
    device const uchar* gs = gate_scales + s_off;
    device const uchar* uw = up_w + w_off;
    device const uchar* us = up_scales + s_off;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        device const bfloat* xp = x_tok + k;
        uint g0 = k >> 4;
        uint4 gw4 = *(device const uint4*)(gw + (k >> 1));
        uint4 uw4 = *(device const uint4*)(uw + (k >> 1));
        float gsc0 = fp8_e4m3_to_float(gs[g0]);
        float gsc1 = fp8_e4m3_to_float(gs[g0 + 1u]);
        float usc0 = fp8_e4m3_to_float(us[g0]);
        float usc1 = fp8_e4m3_to_float(us[g0 + 1u]);

        ulong2 xr0 = *(device const ulong2*)(xp);
        ulong2 xr1 = *(device const ulong2*)(xp + 8u);
        g_acc = fma(nvfp4_dot8_bf16(gw4.x, xr0) + nvfp4_dot8_bf16(gw4.y, xr1), gsc0, g_acc);
        u_acc = fma(nvfp4_dot8_bf16(uw4.x, xr0) + nvfp4_dot8_bf16(uw4.y, xr1), usc0, u_acc);

        ulong2 xr2 = *(device const ulong2*)(xp + 16u);
        ulong2 xr3 = *(device const ulong2*)(xp + 24u);
        g_acc = fma(nvfp4_dot8_bf16(gw4.z, xr2) + nvfp4_dot8_bf16(gw4.w, xr3), gsc1, g_acc);
        u_acc = fma(nvfp4_dot8_bf16(uw4.z, xr2) + nvfp4_dot8_bf16(uw4.w, xr3), usc1, u_acc);
    }

    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        device const bfloat* xp = x_tok + k;
        ulong2 xr0 = *(device const ulong2*)(xp);
        ulong2 xr1 = *(device const ulong2*)(xp + 8u);
        uint g0 = k >> 4;
        uint2 gw2 = *(device const uint2*)(gw + (k >> 1));
        g_acc = fma(nvfp4_dot8_bf16(gw2.x, xr0) + nvfp4_dot8_bf16(gw2.y, xr1), fp8_e4m3_to_float(gs[g0]), g_acc);

        uint2 uw2 = *(device const uint2*)(uw + (k >> 1));
        u_acc = fma(nvfp4_dot8_bf16(uw2.x, xr0) + nvfp4_dot8_bf16(uw2.y, xr1), fp8_e4m3_to_float(us[g0]), u_acc);
    }

    float g_val = simd_sum(g_acc) * gate_scale2[e];
    float u_val = simd_sum(u_acc) * up_scale2[e];
    if (lane == 0u) {
        // Match precise_swiglu(up_bf16, gate_bf16): silu(f32(bf16(g))) * f32(bf16(u))
        float g_bf = (float)(bfloat)g_val;
        float u_bf = (float)(bfloat)u_val;
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
    }
}

// ----------------------------------------------------------------------------
// 5. moe_down_nvfp4:
// Deterministic zero-atomic down projection: mid[M, top_k, K] -> out[M, top_k, N]
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_down_nvfp4(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* down_w       [[buffer(2)]],
    device const uchar* down_scales  [[buffer(3)]],
    device const float* down_scale2  [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MoeParams& p            [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t k_bytes = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    device const uchar* dw = down_w + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_bytes;
    device const uchar* ds = down_scales + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_groups;
    device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;

    float acc = 0.0f;
    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        device const bfloat* mp = m_row + k;
        uint4 dw4 = *(device const uint4*)(dw + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(ds[g0]);
        float sc1 = fp8_e4m3_to_float(ds[g0 + 1u]);
        ulong2 mr0 = *(device const ulong2*)(mp);
        ulong2 mr1 = *(device const ulong2*)(mp + 8u);
        acc = fma(nvfp4_dot8_bf16(dw4.x, mr0) + nvfp4_dot8_bf16(dw4.y, mr1), sc0, acc);
        ulong2 mr2 = *(device const ulong2*)(mp + 16u);
        ulong2 mr3 = *(device const ulong2*)(mp + 24u);
        acc = fma(nvfp4_dot8_bf16(dw4.z, mr2) + nvfp4_dot8_bf16(dw4.w, mr3), sc1, acc);
    }

    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        device const bfloat* mp = m_row + k;
        ulong2 mr0 = *(device const ulong2*)(mp);
        ulong2 mr1 = *(device const ulong2*)(mp + 8u);
        uint2 dw2 = *(device const uint2*)(dw + (k >> 1));
        float sc = fp8_e4m3_to_float(ds[k >> 4]);
        acc = fma(nvfp4_dot8_bf16(dw2.x, mr0) + nvfp4_dot8_bf16(dw2.y, mr1), sc, acc);
    }

    float sum = simd_sum(acc) * down_scale2[e];
    if (lane == 0u) {
        out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
    }
}

// ----------------------------------------------------------------------------
// 6. moe_gate_up_swiglu_bf16 (Layer 0 & Layer 61 full-precision BF16 experts)
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_gate_up_swiglu_bf16(
    device const bfloat* X       [[buffer(0)]],
    device const uint32_t* inds  [[buffer(1)]],
    device const bfloat* gate_w  [[buffer(2)]],
    device const bfloat* up_w    [[buffer(3)]],
    device bfloat* mid           [[buffer(4)]],
    constant MoeParams& p        [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];

    uint64_t off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * (uint64_t)p.K;
    device const bfloat* gw = gate_w + off;
    device const bfloat* uw = up_w + off;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    uint k_vec = p.K & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        float xv[8], gwv[8], uwv[8];
        unpack_bf16x8(*(device const ulong2*)(x_tok + k), xv);
        unpack_bf16x8(*(device const ulong2*)(gw + k), gwv);
        unpack_bf16x8(*(device const ulong2*)(uw + k), uwv);

        g_acc += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
               + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
        u_acc += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
               + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float x = (float)x_tok[k];
        g_acc = fma((float)gw[k], x, g_acc);
        u_acc = fma((float)uw[k], x, u_acc);
    }

    float g_val = simd_sum(g_acc);
    float u_val = simd_sum(u_acc);
    if (lane == 0u) {
        float g_bf = (float)(bfloat)g_val;
        float u_bf = (float)(bfloat)u_val;
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
    }
}

// ----------------------------------------------------------------------------
// 7. moe_down_bf16 (Layer 0 & Layer 61 full-precision BF16 experts)
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_down_bf16(
    device const bfloat* mid     [[buffer(0)]],
    device const uint32_t* inds  [[buffer(1)]],
    device const bfloat* down_w  [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant MoeParams& p        [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint e = inds[route];
    device const bfloat* dw = down_w + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * (uint64_t)p.K;
    device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;

    float acc = 0.0f;
    uint k_vec = p.K & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        float mv[8], dwv[8];
        unpack_bf16x8(*(device const ulong2*)(m_row + k), mv);
        unpack_bf16x8(*(device const ulong2*)(dw + k), dwv);
        acc += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
             + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        acc = fma((float)dw[k], (float)m_row[k], acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
    }
}

// ----------------------------------------------------------------------------
// 8. moe_gate_up_swiglu_fp8 (Layer 0 & Layer 61 under --mode fp8)
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_gate_up_swiglu_fp8(
    device const bfloat* X          [[buffer(0)]],
    device const uint32_t* inds     [[buffer(1)]],
    device const uchar* gate_w      [[buffer(2)]],
    device const float* gate_scales [[buffer(3)]],
    device const uchar* up_w        [[buffer(4)]],
    device const float* up_scales   [[buffer(5)]],
    device bfloat* mid              [[buffer(6)]],
    constant MoeParams& p           [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];

    uint64_t row_idx = (uint64_t)e * (uint64_t)p.N + (uint64_t)row;
    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;

    device const uchar* gw = gate_w + row_idx * (uint64_t)p.K;
    device const uchar* uw = up_w + row_idx * (uint64_t)p.K;
    device const float* g_sc = gate_scales + row_idx * (uint64_t)num_groups;
    device const float* u_sc = up_scales + row_idx * (uint64_t)num_groups;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    uint k_vec = p.K & ~15u;
    for (uint k = lane * 16u; k < k_vec; k += 512u) {
        device const bfloat* xp = x_tok + k;
        float xv0[8], xv1[8];
        unpack_bf16x8(*(device const ulong2*)(xp), xv0);
        unpack_bf16x8(*(device const ulong2*)(xp + 8u), xv1);

        uint4 g4 = *(device const uint4*)(gw + k);
        uint4 u4 = *(device const uint4*)(uw + k);
        float g_mul = (gs > 0u) ? g_sc[k / gs] : 1.0f;
        float u_mul = (gs > 0u) ? u_sc[k / gs] : 1.0f;

        float gd = 0.0f, ud = 0.0f;
        uint gw_words[4] = { g4.x, g4.y, g4.z, g4.w };
        uint uw_words[4] = { u4.x, u4.y, u4.z, u4.w };
        for (int w = 0; w < 2; ++w) {
            uint gw0 = gw_words[w];
            uint uw0 = uw_words[w];
            gd = fma(fp8_e4m3_to_float((uchar)(gw0      )), xv0[w*4 + 0], gd);
            gd = fma(fp8_e4m3_to_float((uchar)(gw0 >>  8)), xv0[w*4 + 1], gd);
            gd = fma(fp8_e4m3_to_float((uchar)(gw0 >> 16)), xv0[w*4 + 2], gd);
            gd = fma(fp8_e4m3_to_float((uchar)(gw0 >> 24)), xv0[w*4 + 3], gd);
            ud = fma(fp8_e4m3_to_float((uchar)(uw0      )), xv0[w*4 + 0], ud);
            ud = fma(fp8_e4m3_to_float((uchar)(uw0 >>  8)), xv0[w*4 + 1], ud);
            ud = fma(fp8_e4m3_to_float((uchar)(uw0 >> 16)), xv0[w*4 + 2], ud);
            ud = fma(fp8_e4m3_to_float((uchar)(uw0 >> 24)), xv0[w*4 + 3], ud);
        }
        for (int w = 0; w < 2; ++w) {
            uint gw1 = gw_words[w + 2];
            uint uw1 = uw_words[w + 2];
            gd = fma(fp8_e4m3_to_float((uchar)(gw1      )), xv1[w*4 + 0], gd);
            gd = fma(fp8_e4m3_to_float((uchar)(gw1 >>  8)), xv1[w*4 + 1], gd);
            gd = fma(fp8_e4m3_to_float((uchar)(gw1 >> 16)), xv1[w*4 + 2], gd);
            gd = fma(fp8_e4m3_to_float((uchar)(gw1 >> 24)), xv1[w*4 + 3], gd);
            ud = fma(fp8_e4m3_to_float((uchar)(uw1      )), xv1[w*4 + 0], ud);
            ud = fma(fp8_e4m3_to_float((uchar)(uw1 >>  8)), xv1[w*4 + 1], ud);
            ud = fma(fp8_e4m3_to_float((uchar)(uw1 >> 16)), xv1[w*4 + 2], ud);
            ud = fma(fp8_e4m3_to_float((uchar)(uw1 >> 24)), xv1[w*4 + 3], ud);
        }
        g_acc = fma(gd, g_mul, g_acc);
        u_acc = fma(ud, u_mul, u_acc);
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float x = (float)x_tok[k];
        float g_mul = (gs > 0u) ? g_sc[k / gs] : 1.0f;
        float u_mul = (gs > 0u) ? u_sc[k / gs] : 1.0f;
        g_acc = fma(fp8_e4m3_to_float(gw[k]) * g_mul, x, g_acc);
        u_acc = fma(fp8_e4m3_to_float(uw[k]) * u_mul, x, u_acc);
    }

    float g_val = simd_sum(g_acc) * ((gs == 0u) ? g_sc[0] : 1.0f);
    float u_val = simd_sum(u_acc) * ((gs == 0u) ? u_sc[0] : 1.0f);
    if (lane == 0u) {
        float g_bf = (float)(bfloat)g_val;
        float u_bf = (float)(bfloat)u_val;
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
    }
}

// ----------------------------------------------------------------------------
// 9. moe_down_fp8 (Layer 0 & Layer 61 under --mode fp8)
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_down_fp8(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* inds     [[buffer(1)]],
    device const uchar* down_w      [[buffer(2)]],
    device const float* down_scales [[buffer(3)]],
    device bfloat* out              [[buffer(4)]],
    constant MoeParams& p           [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t row_idx = (uint64_t)e * (uint64_t)p.N + (uint64_t)row;
    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;

    device const uchar* dw = down_w + row_idx * (uint64_t)p.K;
    device const float* d_sc = down_scales + row_idx * (uint64_t)num_groups;
    device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;

    float acc = 0.0f;
    uint k_vec = p.K & ~15u;
    for (uint k = lane * 16u; k < k_vec; k += 512u) {
        device const bfloat* mp = m_row + k;
        float mv0[8], mv1[8];
        unpack_bf16x8(*(device const ulong2*)(mp), mv0);
        unpack_bf16x8(*(device const ulong2*)(mp + 8u), mv1);
        uint4 d4 = *(device const uint4*)(dw + k);
        float mul = (gs > 0u) ? d_sc[k / gs] : 1.0f;

        uint words[4] = { d4.x, d4.y, d4.z, d4.w };
        float dd = 0.0f;
        for (int w = 0; w < 2; ++w) {
            uint wd = words[w];
            dd = fma(fp8_e4m3_to_float((uchar)(wd      )), mv0[w*4 + 0], dd);
            dd = fma(fp8_e4m3_to_float((uchar)(wd >>  8)), mv0[w*4 + 1], dd);
            dd = fma(fp8_e4m3_to_float((uchar)(wd >> 16)), mv0[w*4 + 2], dd);
            dd = fma(fp8_e4m3_to_float((uchar)(wd >> 24)), mv0[w*4 + 3], dd);
        }
        for (int w = 0; w < 2; ++w) {
            uint wd = words[w + 2];
            dd = fma(fp8_e4m3_to_float((uchar)(wd      )), mv1[w*4 + 0], dd);
            dd = fma(fp8_e4m3_to_float((uchar)(wd >>  8)), mv1[w*4 + 1], dd);
            dd = fma(fp8_e4m3_to_float((uchar)(wd >> 16)), mv1[w*4 + 2], dd);
            dd = fma(fp8_e4m3_to_float((uchar)(wd >> 24)), mv1[w*4 + 3], dd);
        }
        acc = fma(dd, mul, acc);
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float mul = (gs > 0u) ? d_sc[k / gs] : 1.0f;
        acc = fma(fp8_e4m3_to_float(dw[k]) * mul, (float)m_row[k], acc);
    }

    float sum = simd_sum(acc) * ((gs == 0u) ? d_sc[0] : 1.0f);
    if (lane == 0u) {
        out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
    }
}

// ----------------------------------------------------------------------------
// 10. lm_head_sharded_bf16: [M, V_local] FP32 logits w/ multiplier + softcap
// Dispatch: grid = (ceil(V_local/4), ceil(M/8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void lm_head_sharded_bf16(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* logits      [[buffer(2)]],
    constant LmHeadParams& p  [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.V_local + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.V_local) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    float acc[8];
    for (uint b = 0u; b < b_cnt; ++b) acc[b] = 0.0f;

    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    uint k_vec = p.K & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        float wv[8];
        unpack_bf16x8(*(device const ulong2*)(w_row + k), wv);
        for (uint b = 0u; b < b_cnt; ++b) {
            float xv[8];
            unpack_bf16x8(*(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)p.K + k), xv);
            acc[b] += fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], wv[3] * xv[3])))
                    + fma(wv[4], xv[4], fma(wv[5], xv[5], fma(wv[6], xv[6], wv[7] * xv[7])));
        }
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float w = (float)w_row[k];
        for (uint b = 0u; b < b_cnt; ++b) {
            acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * (uint64_t)p.K + k], acc[b]);
        }
    }

    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]);
        if (lane == 0u) {
            float v = sum * p.output_multiplier;
            logits[(uint64_t)(b0 + b) * (uint64_t)p.V_local + row] = softcap_f32(v, p.softcap);
        }
    }
}

// ----------------------------------------------------------------------------
// 11. lm_head_sharded_fp8: [M, V_local] FP32 logits w/ multiplier + softcap
// Dispatch: grid = (ceil(V_local/4), ceil(M/8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void lm_head_sharded_fp8(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* logits       [[buffer(3)]],
    constant LmHeadParams& p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.V_local + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.V_local) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    float acc[8];
    for (uint b = 0u; b < b_cnt; ++b) acc[b] = 0.0f;

    device const uchar* w_row = W + (uint64_t)row * (uint64_t)p.K;
    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const float* s_row = (gs > 0u) ? (scales + (uint64_t)row * (uint64_t)num_groups) : (scales + row);

    uint k_vec = p.K & ~15u;
    for (uint k = lane * 16u; k < k_vec; k += 512u) {
        uint4 wp = *(device const uint4*)(w_row + k);
        float gscale = (gs > 0u) ? s_row[k / gs] : 1.0f;
        float wv[16];
        wv[ 0] = fp8_e4m3_to_float((uchar)(wp.x      )) * gscale;
        wv[ 1] = fp8_e4m3_to_float((uchar)(wp.x >>  8)) * gscale;
        wv[ 2] = fp8_e4m3_to_float((uchar)(wp.x >> 16)) * gscale;
        wv[ 3] = fp8_e4m3_to_float((uchar)(wp.x >> 24)) * gscale;
        wv[ 4] = fp8_e4m3_to_float((uchar)(wp.y      )) * gscale;
        wv[ 5] = fp8_e4m3_to_float((uchar)(wp.y >>  8)) * gscale;
        wv[ 6] = fp8_e4m3_to_float((uchar)(wp.y >> 16)) * gscale;
        wv[ 7] = fp8_e4m3_to_float((uchar)(wp.y >> 24)) * gscale;
        wv[ 8] = fp8_e4m3_to_float((uchar)(wp.z      )) * gscale;
        wv[ 9] = fp8_e4m3_to_float((uchar)(wp.z >>  8)) * gscale;
        wv[10] = fp8_e4m3_to_float((uchar)(wp.z >> 16)) * gscale;
        wv[11] = fp8_e4m3_to_float((uchar)(wp.z >> 24)) * gscale;
        wv[12] = fp8_e4m3_to_float((uchar)(wp.w      )) * gscale;
        wv[13] = fp8_e4m3_to_float((uchar)(wp.w >>  8)) * gscale;
        wv[14] = fp8_e4m3_to_float((uchar)(wp.w >> 16)) * gscale;
        wv[15] = fp8_e4m3_to_float((uchar)(wp.w >> 24)) * gscale;

        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * (uint64_t)p.K + k;
            float xv0[8], xv1[8];
            unpack_bf16x8(*(device const ulong2*)(xp), xv0);
            unpack_bf16x8(*(device const ulong2*)(xp + 8u), xv1);
            acc[b] += fma(wv[ 0], xv0[0], fma(wv[ 1], xv0[1], fma(wv[ 2], xv0[2], wv[ 3] * xv0[3])))
                    + fma(wv[ 4], xv0[4], fma(wv[ 5], xv0[5], fma(wv[ 6], xv0[6], wv[ 7] * xv0[7])))
                    + fma(wv[ 8], xv1[0], fma(wv[ 9], xv1[1], fma(wv[10], xv1[2], wv[11] * xv1[3])))
                    + fma(wv[12], xv1[4], fma(wv[13], xv1[5], fma(wv[14], xv1[6], wv[15] * xv1[7])));
        }
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float gscale = (gs > 0u) ? s_row[k / gs] : 1.0f;
        float w = fp8_e4m3_to_float(w_row[k]) * gscale;
        for (uint b = 0u; b < b_cnt; ++b) {
            acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * (uint64_t)p.K + k], acc[b]);
        }
    }

    float row_scale = (gs == 0u) ? s_row[0] : 1.0f;
    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]) * row_scale;
        if (lane == 0u) {
            float v = sum * p.output_multiplier;
            logits[(uint64_t)(b0 + b) * (uint64_t)p.V_local + row] = softcap_f32(v, p.softcap);
        }
    }
}

// ----------------------------------------------------------------------------
// 12. lm_head_sharded_nvfp4: [M, V_local] FP32 logits w/ multiplier + softcap
// Dispatch: grid = (ceil(V_local/4), ceil(M/8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void lm_head_sharded_nvfp4(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device float* logits       [[buffer(4)]],
    constant LmHeadParams& p   [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.V_local + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.V_local) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    float acc[8];
    for (uint b = 0u; b < b_cnt; ++b) acc[b] = 0.0f;

    device const uchar* w_row = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* s_row = scales + (uint64_t)row * (uint64_t)(p.K >> 4);

    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        uint4 w4 = *(device const uint4*)(w_row + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(s_row[g0]);
        float sc1 = fp8_e4m3_to_float(s_row[g0 + 1u]);
        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * (uint64_t)p.K + k;
            float xv0[8], xv1[8], xv2[8], xv3[8];
            unpack_bf16x8(*(device const ulong2*)(xp), xv0);
            unpack_bf16x8(*(device const ulong2*)(xp + 8u), xv1);
            unpack_bf16x8(*(device const ulong2*)(xp + 16u), xv2);
            unpack_bf16x8(*(device const ulong2*)(xp + 24u), xv3);
            float d0 = nvfp4_dot8_u32(w4.x, xv0) + nvfp4_dot8_u32(w4.y, xv1);
            float d1 = nvfp4_dot8_u32(w4.z, xv2) + nvfp4_dot8_u32(w4.w, xv3);
            acc[b] = fma(d0, sc0, fma(d1, sc1, acc[b]));
        }
    }
    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        uint2 w2 = *(device const uint2*)(w_row + (k >> 1));
        float sc = fp8_e4m3_to_float(s_row[k >> 4]);
        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * (uint64_t)p.K + k;
            float xv0[8], xv1[8];
            unpack_bf16x8(*(device const ulong2*)(xp), xv0);
            unpack_bf16x8(*(device const ulong2*)(xp + 8u), xv1);
            acc[b] = fma(nvfp4_dot8_u32(w2.x, xv0) + nvfp4_dot8_u32(w2.y, xv1), sc, acc[b]);
        }
    }

    float s2 = (p.group_size & 1u) ? scale2[row] : scale2[0];
    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]) * s2;
        if (lane == 0u) {
            float v = sum * p.output_multiplier;
            logits[(uint64_t)(b0 + b) * (uint64_t)p.V_local + row] = softcap_f32(v, p.softcap);
        }
    }
}

// ----------------------------------------------------------------------------
// 13. topk_reduce_local:
// Exact local top-K (K <= 64) + exact max_logit + exact sum_exp per token.
// Output fits in 528 bytes/token (< 1 KB RDMA exchange between Rank 0 & Rank 1).
// Dispatch: grid = (M, 1, 1), tg = (1024, 1, 1) [32 SIMD groups]
// ----------------------------------------------------------------------------
kernel void topk_reduce_local(
    device const float* logits   [[buffer(0)]],
    device LocalTopKOutput* out  [[buffer(1)]],
    constant TopKParams& p       [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.M) return;

    device const float* row = logits + (uint64_t)tgid * (uint64_t)p.V_local;
    bool skip_softmax = (p.k_out & 0x80000000u) != 0u;
    uint K_out = min(p.k_out & 0x7FFFFFFFu, min(64u, p.V_local));

    threadgroup float sm_val[32];
    threadgroup uint  sm_id[32];
    threadgroup float sm_sum[32];

    // Single pass: online (max_logit, sum_exp) + per-thread exact top-4 + 5th-max cutoff
    float my_max = -INFINITY;
    float my_sum = 0.0f;
    float top_v[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    uint  top_i[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    float cutoff5 = -INFINITY;

    if (skip_softmax) {
        uint v_vec = p.V_local & ~3u;
        for (uint v = tid * 4u; v < v_vec; v += 4096u) {
            float4 xv = *(device const float4*)(row + v);
            float vals[4] = { xv.x, xv.y, xv.z, xv.w };
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                float x = vals[c];
                uint gid = p.vocab_offset + v + c;
                if (x > my_max) my_max = x;
                bool better3 = (x > top_v[3]) || (x == top_v[3] && gid < top_i[3]);
                if (better3) {
                    cutoff5 = max(cutoff5, top_v[3]);
                    top_v[3] = x;
                    top_i[3] = gid;
                    for (int j = 2; j >= 0; --j) {
                        bool swap_j = (top_v[j + 1] > top_v[j]) ||
                                      (top_v[j + 1] == top_v[j] && top_i[j + 1] < top_i[j]);
                        if (swap_j) {
                            float tv = top_v[j]; uint ti = top_i[j];
                            top_v[j] = top_v[j + 1]; top_i[j] = top_i[j + 1];
                            top_v[j + 1] = tv; top_i[j + 1] = ti;
                        }
                    }
                } else {
                    cutoff5 = max(cutoff5, x);
                }
            }
        }
        for (uint v = v_vec + tid; v < p.V_local; v += 1024u) {
            float x = row[v];
            uint gid = p.vocab_offset + v;
            if (x > my_max) my_max = x;
            bool better3 = (x > top_v[3]) || (x == top_v[3] && gid < top_i[3]);
            if (better3) {
                cutoff5 = max(cutoff5, top_v[3]);
                top_v[3] = x;
                top_i[3] = gid;
                for (int j = 2; j >= 0; --j) {
                    bool swap_j = (top_v[j + 1] > top_v[j]) ||
                                  (top_v[j + 1] == top_v[j] && top_i[j + 1] < top_i[j]);
                    if (swap_j) {
                        float tv = top_v[j]; uint ti = top_i[j];
                        top_v[j] = top_v[j + 1]; top_i[j] = top_i[j + 1];
                        top_v[j + 1] = tv; top_i[j + 1] = ti;
                    }
                }
            } else {
                cutoff5 = max(cutoff5, x);
            }
        }
    } else {
        for (uint v = tid; v < p.V_local; v += 1024u) {
            float x = row[v];
            uint gid = p.vocab_offset + v;

            // Online softmax stats
            if (x > my_max) {
                my_sum = (my_max > -INFINITY) ? (my_sum * metal::precise::exp(my_max - x) + 1.0f) : 1.0f;
                my_max = x;
            } else {
                my_sum += metal::precise::exp(x - my_max);
            }

            // Maintain sorted per-thread top-4 (tie-break: lower global token_id wins)
            bool better3 = (x > top_v[3]) || (x == top_v[3] && gid < top_i[3]);
            if (better3) {
                cutoff5 = max(cutoff5, top_v[3]);
                top_v[3] = x;
                top_i[3] = gid;
                for (int j = 2; j >= 0; --j) {
                    bool swap_j = (top_v[j + 1] > top_v[j]) ||
                                  (top_v[j + 1] == top_v[j] && top_i[j + 1] < top_i[j]);
                    if (swap_j) {
                        float tv = top_v[j]; uint ti = top_i[j];
                        top_v[j] = top_v[j + 1]; top_i[j] = top_i[j + 1];
                        top_v[j + 1] = tv; top_i[j + 1] = ti;
                    }
                }
            } else {
                cutoff5 = max(cutoff5, x);
            }
        }
    }

    // Reduce global max_logit across 1024 threads
    float sg_m = simd_max(my_max);
    float sg_c5 = simd_max(cutoff5);
    if (lane == 0u) {
        sm_val[sg] = sg_m;
        sm_sum[sg] = sg_c5;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_max = simd_max(sm_val[lane]);
    float g_cutoff5 = simd_max(sm_sum[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Rescale each thread's online sum_exp to g_max and sum across TG
    float adj_sum = (my_max > -INFINITY) ? (my_sum * metal::precise::exp(my_max - g_max)) : 0.0f;
    float g_sum = block_sum<1024>(adj_sum, sm_sum, lane, sg);

    // Extract top K_out from the 4096 per-thread candidates via K_out rounds of exact TG argmax
    float last_picked_val = -INFINITY;
    for (uint k = 0u; k < K_out; ++k) {
        float bv = top_v[0];
        uint  bi = top_i[0];
        float smax = simd_max(bv);
        uint  smin_id = simd_min((bv == smax) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) {
            sm_val[sg] = smax;
            sm_id[sg] = smin_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tmax = simd_max(sm_val[lane]);
        uint  tmin_id = simd_min((sm_val[lane] == tmax) ? sm_id[lane] : 0xFFFFFFFFu);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        last_picked_val = tmax;
        if (tid == 0u) {
            out[tgid].entries[k].logit = tmax;
            out[tgid].entries[k].token_id = tmin_id;
        }
        // Pop winner from owning thread
        if (top_i[0] == tmin_id && top_v[0] == tmax) {
            top_v[0] = top_v[1]; top_i[0] = top_i[1];
            top_v[1] = top_v[2]; top_i[1] = top_i[2];
            top_v[2] = top_v[3]; top_i[2] = top_i[3];
            top_v[3] = -INFINITY; top_i[3] = 0xFFFFFFFFu;
        }
    }

    // Exact mathematical fallback if >4 true top-K items landed in the same stride-1024 lane
    if (last_picked_val < g_cutoff5) {
        float prev_v = INFINITY;
        uint  prev_id = 0u;
        for (uint k = 0u; k < K_out; ++k) {
            float bv = -INFINITY;
            uint  bi = 0xFFFFFFFFu;
            for (uint v = tid; v < p.V_local; v += 1024u) {
                float x = row[v];
                uint gid = p.vocab_offset + v;
                bool below_prev = (k == 0u) || (x < prev_v) || (x == prev_v && gid > prev_id);
                if (below_prev && ((x > bv) || (x == bv && gid < bi))) {
                    bv = x;
                    bi = gid;
                }
            }
            float smax = simd_max(bv);
            uint  smin_id = simd_min((bv == smax) ? bi : 0xFFFFFFFFu);
            if (lane == 0u) {
                sm_val[sg] = smax;
                sm_id[sg] = smin_id;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tmax = simd_max(sm_val[lane]);
            uint  tmin_id = simd_min((sm_val[lane] == tmax) ? sm_id[lane] : 0xFFFFFFFFu);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prev_v = tmax;
            prev_id = tmin_id;
            if (tid == 0u) {
                out[tgid].entries[k].logit = tmax;
                out[tgid].entries[k].token_id = tmin_id;
            }
        }
    }

    if (tid == 0u) {
        out[tgid].max_logit = g_max;
        out[tgid].sum_exp = g_sum;
        out[tgid].count = K_out;
        out[tgid]._pad = 0u;
    }
}

// ============================================================================
// Deduplicated Speculative Block-Verify MoE Kernels (2 <= B <= 8)
// Reads each unique active expert ONCE from DRAM across all tokens routed to it!
// Uses exact same streaming uint4 + nvfp4_dot8_bf16 inner loop as B=1 (zero NAX pad).
// Dispatch: grid = (ceil(N/4), num_experts, 1), tg = (128, 1, 1)
// ============================================================================

struct MoeVerifyParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t num_experts;
    uint32_t group_size;
};

kernel void moe_verify_gate_up_swiglu_nvfp4(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uchar* gate_w       [[buffer(3)]],
    device const uchar* gate_scales  [[buffer(4)]],
    device const float* gate_scale2  [[buffer(5)]],
    device const uchar* up_w         [[buffer(6)]],
    device const uchar* up_scales    [[buffer(7)]],
    device const float* up_scale2    [[buffer(8)]],
    device bfloat* mid               [[buffer(9)]],
    constant MoeVerifyParams& p      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e];
    uint end   = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint64_t k_bytes  = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    uint64_t w_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_bytes;
    uint64_t s_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_groups;
    device const uchar* gw = gate_w + w_off;
    device const uchar* gs = gate_scales + s_off;
    device const uchar* uw = up_w + w_off;
    device const uchar* us = up_scales + s_off;
    float gs2 = gate_scale2[e];
    float us2 = up_scale2[e];
    uint k_main = p.K & ~1023u;

    // Process up to 4 routed tokens per weight read (8 float accs => preserves full M5 Ultra occupancy!)
    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4];
        uint toks[4];
        float g_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float u_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint i = 0u; i < cnt; ++i) {
            uint r = sorted_r[base + i];
            routes[i] = r;
            toks[i] = r / p.top_k;
        }

        for (uint k = lane * 32u; k < k_main; k += 1024u) {
            uint g0 = k >> 4;
            uint4 gw4 = *(device const uint4*)(gw + (k >> 1));
            uint4 uw4 = *(device const uint4*)(uw + (k >> 1));
            float gsc0 = fp8_e4m3_to_float(gs[g0]);
            float gsc1 = fp8_e4m3_to_float(gs[g0 + 1u]);
            float usc0 = fp8_e4m3_to_float(us[g0]);
            float usc1 = fp8_e4m3_to_float(us[g0 + 1u]);

            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* xp = X + (uint64_t)toks[i] * (uint64_t)p.K + k;
                ulong2 xr0 = *(device const ulong2*)(xp);
                ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                g_acc[i] = fma(nvfp4_dot8_bf16(gw4.x, xr0) + nvfp4_dot8_bf16(gw4.y, xr1), gsc0, g_acc[i]);
                u_acc[i] = fma(nvfp4_dot8_bf16(uw4.x, xr0) + nvfp4_dot8_bf16(uw4.y, xr1), usc0, u_acc[i]);
                ulong2 xr2 = *(device const ulong2*)(xp + 16u);
                ulong2 xr3 = *(device const ulong2*)(xp + 24u);
                g_acc[i] = fma(nvfp4_dot8_bf16(gw4.z, xr2) + nvfp4_dot8_bf16(gw4.w, xr3), gsc1, g_acc[i]);
                u_acc[i] = fma(nvfp4_dot8_bf16(uw4.z, xr2) + nvfp4_dot8_bf16(uw4.w, xr3), usc1, u_acc[i]);
            }
        }
        for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
            uint g0 = k >> 4;
            uint2 gw2 = *(device const uint2*)(gw + (k >> 1));
            uint2 uw2 = *(device const uint2*)(uw + (k >> 1));
            float gsc = fp8_e4m3_to_float(gs[g0]);
            float usc = fp8_e4m3_to_float(us[g0]);
            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* xp = X + (uint64_t)toks[i] * (uint64_t)p.K + k;
                ulong2 xr0 = *(device const ulong2*)(xp);
                ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                g_acc[i] = fma(nvfp4_dot8_bf16(gw2.x, xr0) + nvfp4_dot8_bf16(gw2.y, xr1), gsc, g_acc[i]);
                u_acc[i] = fma(nvfp4_dot8_bf16(uw2.x, xr0) + nvfp4_dot8_bf16(uw2.y, xr1), usc, u_acc[i]);
            }
        }

        for (uint i = 0u; i < cnt; ++i) {
            float g_val = simd_sum(g_acc[i]) * gs2;
            float u_val = simd_sum(u_acc[i]) * us2;
            if (lane == 0u) {
                float g_bf = (float)(bfloat)g_val;
                float u_bf = (float)(bfloat)u_val;
                mid[(uint64_t)routes[i] * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
            }
        }
    }
}

kernel void moe_verify_down_nvfp4(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uchar* down_w       [[buffer(3)]],
    device const uchar* down_scales  [[buffer(4)]],
    device const float* down_scale2  [[buffer(5)]],
    device bfloat* out               [[buffer(6)]],
    constant MoeVerifyParams& p      [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e];
    uint end   = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint64_t k_bytes  = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    device const uchar* dw = down_w + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_bytes;
    device const uchar* ds = down_scales + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_groups;
    float ds2 = down_scale2[e];
    uint k_main = p.K & ~1023u;

    for (uint base = start; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        uint routes[8];
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint i = 0u; i < cnt; ++i) routes[i] = sorted_r[base + i];

        for (uint k = lane * 32u; k < k_main; k += 1024u) {
            uint4 dw4 = *(device const uint4*)(dw + (k >> 1));
            uint g0 = k >> 4;
            float sc0 = fp8_e4m3_to_float(ds[g0]);
            float sc1 = fp8_e4m3_to_float(ds[g0 + 1u]);
            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* mp = mid + (uint64_t)routes[i] * (uint64_t)p.K + k;
                ulong2 mr0 = *(device const ulong2*)(mp);
                ulong2 mr1 = *(device const ulong2*)(mp + 8u);
                acc[i] = fma(nvfp4_dot8_bf16(dw4.x, mr0) + nvfp4_dot8_bf16(dw4.y, mr1), sc0, acc[i]);
                ulong2 mr2 = *(device const ulong2*)(mp + 16u);
                ulong2 mr3 = *(device const ulong2*)(mp + 24u);
                acc[i] = fma(nvfp4_dot8_bf16(dw4.z, mr2) + nvfp4_dot8_bf16(dw4.w, mr3), sc1, acc[i]);
            }
        }
        for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
            uint2 dw2 = *(device const uint2*)(dw + (k >> 1));
            float sc = fp8_e4m3_to_float(ds[k >> 4]);
            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* mp = mid + (uint64_t)routes[i] * (uint64_t)p.K + k;
                ulong2 mr0 = *(device const ulong2*)(mp);
                ulong2 mr1 = *(device const ulong2*)(mp + 8u);
                acc[i] = fma(nvfp4_dot8_bf16(dw2.x, mr0) + nvfp4_dot8_bf16(dw2.y, mr1), sc, acc[i]);
            }
        }

        for (uint i = 0u; i < cnt; ++i) {
            float sum = simd_sum(acc[i]) * ds2;
            if (lane == 0u) {
                out[(uint64_t)routes[i] * (uint64_t)p.N + row] = (bfloat)sum;
            }
        }
    }
}

template<uint CNT>
inline void moe_verify_gu_bf16_tile(
    device const bfloat* X,
    device const uint32_t* sorted_r,
    device const bfloat* gw,
    device const bfloat* uw,
    device bfloat* mid,
    uint base,
    uint row,
    uint k_vec,
    uint K,
    uint N,
    uint top_k,
    uint lane
) {
    uint routes[CNT];
    uint toks[CNT];
    float g_acc[CNT];
    float u_acc[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        uint r = sorted_r[base + i];
        routes[i] = r;
        toks[i] = r / top_k;
        g_acc[i] = 0.0f;
        u_acc[i] = 0.0f;
    }
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        ulong2 gr = *(device const ulong2*)(gw + k);
        ulong2 ur = *(device const ulong2*)(uw + k);
        float4 gw0 = float4(as_type<bfloat4>(gr.x)), gw1 = float4(as_type<bfloat4>(gr.y));
        float4 uw0 = float4(as_type<bfloat4>(ur.x)), uw1 = float4(as_type<bfloat4>(ur.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < CNT; ++i) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * (uint64_t)K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            g_acc[i] += dot(gw0, x0) + dot(gw1, x1);
            u_acc[i] += dot(uw0, x0) + dot(uw1, x1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float g_val = simd_sum(g_acc[i]);
        float u_val = simd_sum(u_acc[i]);
        if (lane == 0u) {
            float g_bf = (float)(bfloat)g_val;
            float u_bf = (float)(bfloat)u_val;
            mid[(uint64_t)routes[i] * (uint64_t)N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
        }
    }
}

kernel void moe_verify_gate_up_swiglu_bf16(
    device const bfloat* X          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const bfloat* gate_w     [[buffer(3)]],
    device const bfloat* up_w       [[buffer(4)]],
    device bfloat* mid              [[buffer(5)]],
    constant MoeVerifyParams& p     [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e];
    uint end   = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint64_t off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * (uint64_t)p.K;
    device const bfloat* gw = gate_w + off;
    device const bfloat* uw = up_w + off;
    uint k_vec = p.K & ~7u;

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        switch (cnt) {
            case 1u: moe_verify_gu_bf16_tile<1u>(X, sorted_r, gw, uw, mid, base, row, k_vec, p.K, p.N, p.top_k, lane); break;
            case 2u: moe_verify_gu_bf16_tile<2u>(X, sorted_r, gw, uw, mid, base, row, k_vec, p.K, p.N, p.top_k, lane); break;
            case 3u: moe_verify_gu_bf16_tile<3u>(X, sorted_r, gw, uw, mid, base, row, k_vec, p.K, p.N, p.top_k, lane); break;
            default: moe_verify_gu_bf16_tile<4u>(X, sorted_r, gw, uw, mid, base, row, k_vec, p.K, p.N, p.top_k, lane); break;
        }
    }
}

template<uint CNT>
inline void moe_verify_dn_bf16_tile(
    device const bfloat* mid,
    device const uint32_t* sorted_r,
    device const bfloat* dw,
    device bfloat* out,
    uint base,
    uint row,
    uint k_vec,
    uint K,
    uint N,
    uint lane
) {
    uint routes[CNT];
    float acc[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_r[base + i];
        acc[i] = 0.0f;
    }
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        ulong2 dr = *(device const ulong2*)(dw + k);
        float4 dw0 = float4(as_type<bfloat4>(dr.x)), dw1 = float4(as_type<bfloat4>(dr.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < CNT; ++i) {
            ulong2 mr = *(device const ulong2*)(mid + (uint64_t)routes[i] * (uint64_t)K + k);
            acc[i] += dot(dw0, float4(as_type<bfloat4>(mr.x))) + dot(dw1, float4(as_type<bfloat4>(mr.y)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float sum = simd_sum(acc[i]);
        if (lane == 0u) {
            out[(uint64_t)routes[i] * (uint64_t)N + row] = (bfloat)sum;
        }
    }
}

kernel void moe_verify_down_bf16(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const bfloat* down_w     [[buffer(3)]],
    device bfloat* out              [[buffer(4)]],
    constant MoeVerifyParams& p     [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e];
    uint end   = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    device const bfloat* dw = down_w + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * (uint64_t)p.K;
    uint k_vec = p.K & ~7u;

    for (uint base = start; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        switch (cnt) {
            case 1u: moe_verify_dn_bf16_tile<1u>(mid, sorted_r, dw, out, base, row, k_vec, p.K, p.N, lane); break;
            case 2u: moe_verify_dn_bf16_tile<2u>(mid, sorted_r, dw, out, base, row, k_vec, p.K, p.N, lane); break;
            case 3u: moe_verify_dn_bf16_tile<3u>(mid, sorted_r, dw, out, base, row, k_vec, p.K, p.N, lane); break;
            case 4u: moe_verify_dn_bf16_tile<4u>(mid, sorted_r, dw, out, base, row, k_vec, p.K, p.N, lane); break;
            case 5u: moe_verify_dn_bf16_tile<5u>(mid, sorted_r, dw, out, base, row, k_vec, p.K, p.N, lane); break;
            case 6u: moe_verify_dn_bf16_tile<6u>(mid, sorted_r, dw, out, base, row, k_vec, p.K, p.N, lane); break;
            case 7u: moe_verify_dn_bf16_tile<7u>(mid, sorted_r, dw, out, base, row, k_vec, p.K, p.N, lane); break;
            default: moe_verify_dn_bf16_tile<8u>(mid, sorted_r, dw, out, base, row, k_vec, p.K, p.N, lane); break;
        }
    }
}

// ============================================================================
// Phase 6B-1 Lever P6-L1: Dedicated B=1 High-BW GEMV & Sharded LM Head
// Silicon-proven via `./ms hw-bench --solo` on M5 Ultra:
//   - BF16: BN=16 (4 SGs x 4 rows/SG), cooperative smX[1024], bfloat4 dot -> 1000.5 GB/s (101.0%)
//   - FP8 : BN=16 (4 SGs x 4 rows/SG), cooperative smX[1024], bfloat4 dot
//   - NVFP4: BN=4 (4 SGs x 1 row/SG), lean 1-acc, FP4_LUT + nvfp4_dot8_bf16 -> 931.6 GB/s (94.0%)
// ============================================================================

inline float fp8_dot16_f4(uint4 wp, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 w0 = fp8_unpack4_f4(wp.x);
    float4 w1 = fp8_unpack4_f4(wp.y);
    float4 w2 = fp8_unpack4_f4(wp.z);
    float4 w3 = fp8_unpack4_f4(wp.w);
    return (dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3));
}

// Dispatch: grid = (ceil(N/16), 1, 1), tg = (128, 1, 1)
kernel void gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    if (p.N == 0u) return;
    uint num_tiles = (p.N + 15u) >> 4;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint rb = tile * 16u + sg * 4u;

    uint r0 = min(rb + 0u, p.N - 1u);
    uint r1 = min(rb + 1u, p.N - 1u);
    uint r2 = min(rb + 2u, p.N - 1u);
    uint r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * (uint64_t)p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * (uint64_t)p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * (uint64_t)p.K;

    threadgroup bfloat smX[1024];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    uint k_done = 0u;
    if ((p.K & 7u) == 0u) {
        uint k_main = p.K & ~1023u;
        for (uint k0 = 0u; k0 < k_main; k0 += 1024u) {
            *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = lane * 8u; kk < 1024u; kk += 256u) {
                ulong2 xr = *(threadgroup const ulong2*)(smX + kk);
                float4 x0 = float4(as_type<bfloat4>(xr.x));
                float4 x1 = float4(as_type<bfloat4>(xr.y));
                ulong2 wr0 = *(device const ulong2*)(w0 + k0 + kk);
                ulong2 wr1 = *(device const ulong2*)(w1 + k0 + kk);
                ulong2 wr2 = *(device const ulong2*)(w2 + k0 + kk);
                ulong2 wr3 = *(device const ulong2*)(w3 + k0 + kk);
                a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
                a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
                a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
                a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k = k_main + lane * 8u; k < p.K; k += 256u) {
            ulong2 xr = *(device const ulong2*)(X + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            ulong2 wr0 = *(device const ulong2*)(w0 + k);
            ulong2 wr1 = *(device const ulong2*)(w1 + k);
            ulong2 wr2 = *(device const ulong2*)(w2 + k);
            ulong2 wr3 = *(device const ulong2*)(w3 + k);
            a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
            a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
            a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
            a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
        }
        k_done = p.K;
    }
    for (uint k = k_done + lane; k < p.K; k += 32u) {
        float xv = (float)X[k];
        a0 = fma((float)w0[k], xv, a0);
        a1 = fma((float)w1[k], xv, a1);
        a2 = fma((float)w2[k], xv, a2);
        a3 = fma((float)w3[k], xv, a3);
    }

    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        if (rb + 0u < p.N) Y[rb + 0u] = (bfloat)s0;
        if (rb + 1u < p.N) Y[rb + 1u] = (bfloat)s1;
        if (rb + 2u < p.N) Y[rb + 2u] = (bfloat)s2;
        if (rb + 3u < p.N) Y[rb + 3u] = (bfloat)s3;
    }
}

// Dispatch: grid = (ceil(N/16), 1, 1), tg = (128, 1, 1)
kernel void gemv_fp8_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device bfloat* Y           [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (p.N == 0u) return;
    uint num_tiles = (p.N + 15u) >> 4;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint rb = tile * 16u + sg * 4u;

    uint r0 = min(rb + 0u, p.N - 1u);
    uint r1 = min(rb + 1u, p.N - 1u);
    uint r2 = min(rb + 2u, p.N - 1u);
    uint r3 = min(rb + 3u, p.N - 1u);

    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const uchar* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const uchar* w1 = W + (uint64_t)r1 * (uint64_t)p.K;
    device const uchar* w2 = W + (uint64_t)r2 * (uint64_t)p.K;
    device const uchar* w3 = W + (uint64_t)r3 * (uint64_t)p.K;
    device const float* sc0 = (gs > 0u) ? (scales + (uint64_t)r0 * (uint64_t)num_groups) : (scales + r0);
    device const float* sc1 = (gs > 0u) ? (scales + (uint64_t)r1 * (uint64_t)num_groups) : (scales + r1);
    device const float* sc2 = (gs > 0u) ? (scales + (uint64_t)r2 * (uint64_t)num_groups) : (scales + r2);
    device const float* sc3 = (gs > 0u) ? (scales + (uint64_t)r3 * (uint64_t)num_groups) : (scales + r3);

    threadgroup bfloat smX[1024];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    uint k_done = 0u;
    if ((p.K & 15u) == 0u) {
        uint k_main = p.K & ~1023u;
        for (uint k0 = 0u; k0 < k_main; k0 += 1024u) {
            *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = lane * 16u; kk < 1024u; kk += 512u) {
                ulong2 xr0 = *(threadgroup const ulong2*)(smX + kk);
                ulong2 xr1 = *(threadgroup const ulong2*)(smX + kk + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x));
                float4 x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x));
                float4 x3 = float4(as_type<bfloat4>(xr1.y));
                uint k = k0 + kk;
                uint4 wp0 = *(device const uint4*)(w0 + k);
                uint4 wp1 = *(device const uint4*)(w1 + k);
                uint4 wp2 = *(device const uint4*)(w2 + k);
                uint4 wp3 = *(device const uint4*)(w3 + k);
                if (gs > 0u) {
                    uint g = k / gs;
                    a0 = fma(fp8_dot16_f4(wp0, x0, x1, x2, x3), sc0[g], a0);
                    a1 = fma(fp8_dot16_f4(wp1, x0, x1, x2, x3), sc1[g], a1);
                    a2 = fma(fp8_dot16_f4(wp2, x0, x1, x2, x3), sc2[g], a2);
                    a3 = fma(fp8_dot16_f4(wp3, x0, x1, x2, x3), sc3[g], a3);
                } else {
                    a0 += fp8_dot16_f4(wp0, x0, x1, x2, x3);
                    a1 += fp8_dot16_f4(wp1, x0, x1, x2, x3);
                    a2 += fp8_dot16_f4(wp2, x0, x1, x2, x3);
                    a3 += fp8_dot16_f4(wp3, x0, x1, x2, x3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
            ulong2 xr0 = *(device const ulong2*)(X + k);
            ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x));
            float4 x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x));
            float4 x3 = float4(as_type<bfloat4>(xr1.y));
            uint4 wp0 = *(device const uint4*)(w0 + k);
            uint4 wp1 = *(device const uint4*)(w1 + k);
            uint4 wp2 = *(device const uint4*)(w2 + k);
            uint4 wp3 = *(device const uint4*)(w3 + k);
            if (gs > 0u) {
                uint g = k / gs;
                a0 = fma(fp8_dot16_f4(wp0, x0, x1, x2, x3), sc0[g], a0);
                a1 = fma(fp8_dot16_f4(wp1, x0, x1, x2, x3), sc1[g], a1);
                a2 = fma(fp8_dot16_f4(wp2, x0, x1, x2, x3), sc2[g], a2);
                a3 = fma(fp8_dot16_f4(wp3, x0, x1, x2, x3), sc3[g], a3);
            } else {
                a0 += fp8_dot16_f4(wp0, x0, x1, x2, x3);
                a1 += fp8_dot16_f4(wp1, x0, x1, x2, x3);
                a2 += fp8_dot16_f4(wp2, x0, x1, x2, x3);
                a3 += fp8_dot16_f4(wp3, x0, x1, x2, x3);
            }
        }
        k_done = p.K;
    }
    for (uint k = k_done + lane; k < p.K; k += 32u) {
        float xv = (float)X[k];
        if (gs > 0u) {
            uint g = k / gs;
            a0 = fma(fp8_e4m3_to_float(w0[k]) * sc0[g], xv, a0);
            a1 = fma(fp8_e4m3_to_float(w1[k]) * sc1[g], xv, a1);
            a2 = fma(fp8_e4m3_to_float(w2[k]) * sc2[g], xv, a2);
            a3 = fma(fp8_e4m3_to_float(w3[k]) * sc3[g], xv, a3);
        } else {
            a0 = fma(fp8_e4m3_to_float(w0[k]), xv, a0);
            a1 = fma(fp8_e4m3_to_float(w1[k]), xv, a1);
            a2 = fma(fp8_e4m3_to_float(w2[k]), xv, a2);
            a3 = fma(fp8_e4m3_to_float(w3[k]), xv, a3);
        }
    }

    float s0 = simd_sum(a0) * ((gs == 0u) ? sc0[0] : 1.0f);
    float s1 = simd_sum(a1) * ((gs == 0u) ? sc1[0] : 1.0f);
    float s2 = simd_sum(a2) * ((gs == 0u) ? sc2[0] : 1.0f);
    float s3 = simd_sum(a3) * ((gs == 0u) ? sc3[0] : 1.0f);
    if (lane == 0u) {
        if (rb + 0u < p.N) Y[rb + 0u] = (bfloat)s0;
        if (rb + 1u < p.N) Y[rb + 1u] = (bfloat)s1;
        if (rb + 2u < p.N) Y[rb + 2u] = (bfloat)s2;
        if (rb + 3u < p.N) Y[rb + 3u] = (bfloat)s3;
    }
}

// Dispatch: grid = (ceil(N/4), 1, 1), tg = (128, 1, 1)
kernel void gemv_nvfp4_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device bfloat* Y           [[buffer(4)]],
    constant GemvParams& p     [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (row >= p.N) return;

    device const uchar* w_row = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* s_row = scales + (uint64_t)row * (uint64_t)(p.K >> 4);

    float acc = 0.0f;
    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        uint4 w4 = *(device const uint4*)(w_row + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(s_row[g0]);
        float sc1 = fp8_e4m3_to_float(s_row[g0 + 1u]);
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        acc = fma(nvfp4_dot8_bf16(w4.x, xr0) + nvfp4_dot8_bf16(w4.y, xr1), sc0, acc);
        ulong2 xr2 = *(device const ulong2*)(X + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(X + k + 24u);
        acc = fma(nvfp4_dot8_bf16(w4.z, xr2) + nvfp4_dot8_bf16(w4.w, xr3), sc1, acc);
    }
    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        uint2 w2 = *(device const uint2*)(w_row + (k >> 1));
        float sc = fp8_e4m3_to_float(s_row[k >> 4]);
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        acc = fma(nvfp4_dot8_bf16(w2.x, xr0) + nvfp4_dot8_bf16(w2.y, xr1), sc, acc);
    }

    float s2 = (p.group_size & 1u) ? scale2[row] : scale2[0];
    float sum = simd_sum(acc) * s2;
    if (lane == 0u) Y[row] = (bfloat)sum;
}

// Dispatch: grid = (ceil(V_local/16), 1, 1), tg = (128, 1, 1)
kernel void lm_head_sharded_bf16_b1(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* logits      [[buffer(2)]],
    constant LmHeadParams& p  [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (p.V_local == 0u) return;
    uint num_tiles = (p.V_local + 15u) >> 4;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint rb = tile * 16u + sg * 4u;

    uint r0 = min(rb + 0u, p.V_local - 1u);
    uint r1 = min(rb + 1u, p.V_local - 1u);
    uint r2 = min(rb + 2u, p.V_local - 1u);
    uint r3 = min(rb + 3u, p.V_local - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * (uint64_t)p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * (uint64_t)p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * (uint64_t)p.K;

    threadgroup bfloat smX[1024];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    uint k_done = 0u;
    if ((p.K & 7u) == 0u) {
        uint k_main = p.K & ~1023u;
        for (uint k0 = 0u; k0 < k_main; k0 += 1024u) {
            *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = lane * 8u; kk < 1024u; kk += 256u) {
                ulong2 xr = *(threadgroup const ulong2*)(smX + kk);
                float4 x0 = float4(as_type<bfloat4>(xr.x));
                float4 x1 = float4(as_type<bfloat4>(xr.y));
                ulong2 wr0 = *(device const ulong2*)(w0 + k0 + kk);
                ulong2 wr1 = *(device const ulong2*)(w1 + k0 + kk);
                ulong2 wr2 = *(device const ulong2*)(w2 + k0 + kk);
                ulong2 wr3 = *(device const ulong2*)(w3 + k0 + kk);
                a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
                a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
                a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
                a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k = k_main + lane * 8u; k < p.K; k += 256u) {
            ulong2 xr = *(device const ulong2*)(X + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            ulong2 wr0 = *(device const ulong2*)(w0 + k);
            ulong2 wr1 = *(device const ulong2*)(w1 + k);
            ulong2 wr2 = *(device const ulong2*)(w2 + k);
            ulong2 wr3 = *(device const ulong2*)(w3 + k);
            a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
            a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
            a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
            a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
        }
        k_done = p.K;
    }
    for (uint k = k_done + lane; k < p.K; k += 32u) {
        float xv = (float)X[k];
        a0 = fma((float)w0[k], xv, a0);
        a1 = fma((float)w1[k], xv, a1);
        a2 = fma((float)w2[k], xv, a2);
        a3 = fma((float)w3[k], xv, a3);
    }

    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        if (rb + 0u < p.V_local) logits[rb + 0u] = softcap_f32(s0 * p.output_multiplier, p.softcap);
        if (rb + 1u < p.V_local) logits[rb + 1u] = softcap_f32(s1 * p.output_multiplier, p.softcap);
        if (rb + 2u < p.V_local) logits[rb + 2u] = softcap_f32(s2 * p.output_multiplier, p.softcap);
        if (rb + 3u < p.V_local) logits[rb + 3u] = softcap_f32(s3 * p.output_multiplier, p.softcap);
    }
}

// Dispatch: grid = (ceil(V_local/16), 1, 1), tg = (128, 1, 1)
kernel void lm_head_sharded_fp8_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* logits       [[buffer(3)]],
    constant LmHeadParams& p   [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (p.V_local == 0u) return;
    uint num_tiles = (p.V_local + 15u) >> 4;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint rb = tile * 16u + sg * 4u;

    uint r0 = min(rb + 0u, p.V_local - 1u);
    uint r1 = min(rb + 1u, p.V_local - 1u);
    uint r2 = min(rb + 2u, p.V_local - 1u);
    uint r3 = min(rb + 3u, p.V_local - 1u);

    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const uchar* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const uchar* w1 = W + (uint64_t)r1 * (uint64_t)p.K;
    device const uchar* w2 = W + (uint64_t)r2 * (uint64_t)p.K;
    device const uchar* w3 = W + (uint64_t)r3 * (uint64_t)p.K;
    device const float* sc0 = (gs > 0u) ? (scales + (uint64_t)r0 * (uint64_t)num_groups) : (scales + r0);
    device const float* sc1 = (gs > 0u) ? (scales + (uint64_t)r1 * (uint64_t)num_groups) : (scales + r1);
    device const float* sc2 = (gs > 0u) ? (scales + (uint64_t)r2 * (uint64_t)num_groups) : (scales + r2);
    device const float* sc3 = (gs > 0u) ? (scales + (uint64_t)r3 * (uint64_t)num_groups) : (scales + r3);

    threadgroup bfloat smX[1024];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    uint k_done = 0u;
    if ((p.K & 15u) == 0u) {
        uint k_main = p.K & ~1023u;
        for (uint k0 = 0u; k0 < k_main; k0 += 1024u) {
            *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = lane * 16u; kk < 1024u; kk += 512u) {
                ulong2 xr0 = *(threadgroup const ulong2*)(smX + kk);
                ulong2 xr1 = *(threadgroup const ulong2*)(smX + kk + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x));
                float4 x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x));
                float4 x3 = float4(as_type<bfloat4>(xr1.y));
                uint k = k0 + kk;
                uint4 wp0 = *(device const uint4*)(w0 + k);
                uint4 wp1 = *(device const uint4*)(w1 + k);
                uint4 wp2 = *(device const uint4*)(w2 + k);
                uint4 wp3 = *(device const uint4*)(w3 + k);
                if (gs > 0u) {
                    uint g = k / gs;
                    a0 = fma(fp8_dot16_f4(wp0, x0, x1, x2, x3), sc0[g], a0);
                    a1 = fma(fp8_dot16_f4(wp1, x0, x1, x2, x3), sc1[g], a1);
                    a2 = fma(fp8_dot16_f4(wp2, x0, x1, x2, x3), sc2[g], a2);
                    a3 = fma(fp8_dot16_f4(wp3, x0, x1, x2, x3), sc3[g], a3);
                } else {
                    a0 += fp8_dot16_f4(wp0, x0, x1, x2, x3);
                    a1 += fp8_dot16_f4(wp1, x0, x1, x2, x3);
                    a2 += fp8_dot16_f4(wp2, x0, x1, x2, x3);
                    a3 += fp8_dot16_f4(wp3, x0, x1, x2, x3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
            ulong2 xr0 = *(device const ulong2*)(X + k);
            ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x));
            float4 x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x));
            float4 x3 = float4(as_type<bfloat4>(xr1.y));
            uint4 wp0 = *(device const uint4*)(w0 + k);
            uint4 wp1 = *(device const uint4*)(w1 + k);
            uint4 wp2 = *(device const uint4*)(w2 + k);
            uint4 wp3 = *(device const uint4*)(w3 + k);
            if (gs > 0u) {
                uint g = k / gs;
                a0 = fma(fp8_dot16_f4(wp0, x0, x1, x2, x3), sc0[g], a0);
                a1 = fma(fp8_dot16_f4(wp1, x0, x1, x2, x3), sc1[g], a1);
                a2 = fma(fp8_dot16_f4(wp2, x0, x1, x2, x3), sc2[g], a2);
                a3 = fma(fp8_dot16_f4(wp3, x0, x1, x2, x3), sc3[g], a3);
            } else {
                a0 += fp8_dot16_f4(wp0, x0, x1, x2, x3);
                a1 += fp8_dot16_f4(wp1, x0, x1, x2, x3);
                a2 += fp8_dot16_f4(wp2, x0, x1, x2, x3);
                a3 += fp8_dot16_f4(wp3, x0, x1, x2, x3);
            }
        }
        k_done = p.K;
    }
    for (uint k = k_done + lane; k < p.K; k += 32u) {
        float xv = (float)X[k];
        if (gs > 0u) {
            uint g = k / gs;
            a0 = fma(fp8_e4m3_to_float(w0[k]) * sc0[g], xv, a0);
            a1 = fma(fp8_e4m3_to_float(w1[k]) * sc1[g], xv, a1);
            a2 = fma(fp8_e4m3_to_float(w2[k]) * sc2[g], xv, a2);
            a3 = fma(fp8_e4m3_to_float(w3[k]) * sc3[g], xv, a3);
        } else {
            a0 = fma(fp8_e4m3_to_float(w0[k]), xv, a0);
            a1 = fma(fp8_e4m3_to_float(w1[k]), xv, a1);
            a2 = fma(fp8_e4m3_to_float(w2[k]), xv, a2);
            a3 = fma(fp8_e4m3_to_float(w3[k]), xv, a3);
        }
    }

    float s0 = simd_sum(a0) * ((gs == 0u) ? sc0[0] : 1.0f);
    float s1 = simd_sum(a1) * ((gs == 0u) ? sc1[0] : 1.0f);
    float s2 = simd_sum(a2) * ((gs == 0u) ? sc2[0] : 1.0f);
    float s3 = simd_sum(a3) * ((gs == 0u) ? sc3[0] : 1.0f);
    if (lane == 0u) {
        if (rb + 0u < p.V_local) logits[rb + 0u] = softcap_f32(s0 * p.output_multiplier, p.softcap);
        if (rb + 1u < p.V_local) logits[rb + 1u] = softcap_f32(s1 * p.output_multiplier, p.softcap);
        if (rb + 2u < p.V_local) logits[rb + 2u] = softcap_f32(s2 * p.output_multiplier, p.softcap);
        if (rb + 3u < p.V_local) logits[rb + 3u] = softcap_f32(s3 * p.output_multiplier, p.softcap);
    }
}

// Dispatch: grid = (ceil(V_local/4), 1, 1), tg = (128, 1, 1)
kernel void lm_head_sharded_nvfp4_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device float* logits       [[buffer(4)]],
    constant LmHeadParams& p   [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.V_local + 3u) >> 2;
    uint row = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (row >= p.V_local) return;

    device const uchar* w_row = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* s_row = scales + (uint64_t)row * (uint64_t)(p.K >> 4);

    float acc = 0.0f;
    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        uint4 w4 = *(device const uint4*)(w_row + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(s_row[g0]);
        float sc1 = fp8_e4m3_to_float(s_row[g0 + 1u]);
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        acc = fma(nvfp4_dot8_bf16(w4.x, xr0) + nvfp4_dot8_bf16(w4.y, xr1), sc0, acc);
        ulong2 xr2 = *(device const ulong2*)(X + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(X + k + 24u);
        acc = fma(nvfp4_dot8_bf16(w4.z, xr2) + nvfp4_dot8_bf16(w4.w, xr3), sc1, acc);
    }
    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        uint2 w2 = *(device const uint2*)(w_row + (k >> 1));
        float sc = fp8_e4m3_to_float(s_row[k >> 4]);
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        acc = fma(nvfp4_dot8_bf16(w2.x, xr0) + nvfp4_dot8_bf16(w2.y, xr1), sc, acc);
    }

    float s2 = (p.group_size & 1u) ? scale2[row] : scale2[0];
    float sum = simd_sum(acc) * s2;
    if (lane == 0u) {
        logits[row] = softcap_f32(sum * p.output_multiplier, p.softcap);
    }
}

// ============================================================================
// Phase 6B-1 Lever P6-L2: TG-X-Cached Lean NVFP4 MoE Decode + Vectorized B=2..8 GEMV
// ============================================================================

inline float nvfp4_dot8_f4(uint packed32, float4 x0, float4 x1) {
    float4 w0 = float4(
        FP4_LUT[ packed32        & 0xFu],
        FP4_LUT[(packed32 >>  4) & 0xFu],
        FP4_LUT[(packed32 >>  8) & 0xFu],
        FP4_LUT[(packed32 >> 12) & 0xFu]
    );
    float4 w1 = float4(
        FP4_LUT[(packed32 >> 16) & 0xFu],
        FP4_LUT[(packed32 >> 20) & 0xFu],
        FP4_LUT[(packed32 >> 24) & 0xFu],
        FP4_LUT[(packed32 >> 28) & 0xFu]
    );
    return dot(w0, x0) + dot(w1, x1);
}

// Zero-barrier shared-X-unpack NVFP4 MoE Gate+Up+SwiGLU decode (unpacks BF16->FP32 ONCE for gate & up!)
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
kernel void moe_gate_up_swiglu_nvfp4_v2(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* gate_w       [[buffer(2)]],
    device const uchar* gate_scales  [[buffer(3)]],
    device const float* gate_scale2  [[buffer(4)]],
    device const uchar* up_w         [[buffer(5)]],
    device const uchar* up_scales    [[buffer(6)]],
    device const float* up_scale2    [[buffer(7)]],
    device bfloat* mid               [[buffer(8)]],
    constant MoeParams& p            [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];

    uint64_t k_bytes = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    uint64_t w_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_bytes;
    uint64_t s_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_groups;

    device const uchar* gw = gate_w + w_off;
    device const uchar* gs = gate_scales + s_off;
    device const uchar* uw = up_w + w_off;
    device const uchar* us = up_scales + s_off;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        device const bfloat* xp = x_tok + k;
        uint g0 = k >> 4;
        uint4 gw4 = *(device const uint4*)(gw + (k >> 1));
        uint4 uw4 = *(device const uint4*)(uw + (k >> 1));
        float gsc0 = fp8_e4m3_to_float(gs[g0]);
        float gsc1 = fp8_e4m3_to_float(gs[g0 + 1u]);
        float usc0 = fp8_e4m3_to_float(us[g0]);
        float usc1 = fp8_e4m3_to_float(us[g0 + 1u]);

        ulong2 xr0 = *(device const ulong2*)(xp);
        ulong2 xr1 = *(device const ulong2*)(xp + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x));
        float4 x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x));
        float4 x3 = float4(as_type<bfloat4>(xr1.y));
        g_acc = fma(nvfp4_dot8_f4(gw4.x, x0, x1) + nvfp4_dot8_f4(gw4.y, x2, x3), gsc0, g_acc);
        u_acc = fma(nvfp4_dot8_f4(uw4.x, x0, x1) + nvfp4_dot8_f4(uw4.y, x2, x3), usc0, u_acc);

        ulong2 xr2 = *(device const ulong2*)(xp + 16u);
        ulong2 xr3 = *(device const ulong2*)(xp + 24u);
        float4 x4 = float4(as_type<bfloat4>(xr2.x));
        float4 x5 = float4(as_type<bfloat4>(xr2.y));
        float4 x6 = float4(as_type<bfloat4>(xr3.x));
        float4 x7 = float4(as_type<bfloat4>(xr3.y));
        g_acc = fma(nvfp4_dot8_f4(gw4.z, x4, x5) + nvfp4_dot8_f4(gw4.w, x6, x7), gsc1, g_acc);
        u_acc = fma(nvfp4_dot8_f4(uw4.z, x4, x5) + nvfp4_dot8_f4(uw4.w, x6, x7), usc1, u_acc);
    }

    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        device const bfloat* xp = x_tok + k;
        ulong2 xr0 = *(device const ulong2*)(xp);
        ulong2 xr1 = *(device const ulong2*)(xp + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x));
        float4 x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x));
        float4 x3 = float4(as_type<bfloat4>(xr1.y));
        uint g0 = k >> 4;
        uint2 gw2 = *(device const uint2*)(gw + (k >> 1));
        uint2 uw2 = *(device const uint2*)(uw + (k >> 1));
        g_acc = fma(nvfp4_dot8_f4(gw2.x, x0, x1) + nvfp4_dot8_f4(gw2.y, x2, x3), fp8_e4m3_to_float(gs[g0]), g_acc);
        u_acc = fma(nvfp4_dot8_f4(uw2.x, x0, x1) + nvfp4_dot8_f4(uw2.y, x2, x3), fp8_e4m3_to_float(us[g0]), u_acc);
    }

    float g_val = simd_sum(g_acc) * gate_scale2[e];
    float u_val = simd_sum(u_acc) * up_scale2[e];
    if (lane == 0u) {
        float g_bf = (float)(bfloat)g_val;
        float u_bf = (float)(bfloat)u_val;
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
    }
}

// Zero-barrier lean NVFP4 MoE Down decode (no TG SRAM / barrier stalls; K-prefetched loads)
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
kernel void moe_down_nvfp4_v2(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* down_w       [[buffer(2)]],
    device const uchar* down_scales  [[buffer(3)]],
    device const float* down_scale2  [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MoeParams& p            [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t k_bytes = (uint64_t)(p.K >> 1);
    uint64_t k_groups = (uint64_t)(p.K >> 4);
    device const uchar* dw = down_w + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_bytes;
    device const uchar* ds = down_scales + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * k_groups;
    device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;

    float acc = 0.0f;
    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        device const bfloat* mp = m_row + k;
        uint4 dw4 = *(device const uint4*)(dw + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(ds[g0]);
        float sc1 = fp8_e4m3_to_float(ds[g0 + 1u]);
        ulong2 mr0 = *(device const ulong2*)(mp);
        ulong2 mr1 = *(device const ulong2*)(mp + 8u);
        ulong2 mr2 = *(device const ulong2*)(mp + 16u);
        ulong2 mr3 = *(device const ulong2*)(mp + 24u);
        acc = fma(nvfp4_dot8_bf16(dw4.x, mr0) + nvfp4_dot8_bf16(dw4.y, mr1), sc0, acc);
        acc = fma(nvfp4_dot8_bf16(dw4.z, mr2) + nvfp4_dot8_bf16(dw4.w, mr3), sc1, acc);
    }

    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        device const bfloat* mp = m_row + k;
        ulong2 mr0 = *(device const ulong2*)(mp);
        ulong2 mr1 = *(device const ulong2*)(mp + 8u);
        uint2 dw2 = *(device const uint2*)(dw + (k >> 1));
        acc = fma(nvfp4_dot8_bf16(dw2.x, mr0) + nvfp4_dot8_bf16(dw2.y, mr1), fp8_e4m3_to_float(ds[k >> 4]), acc);
    }

    float sum = simd_sum(acc) * down_scale2[e];
    if (lane == 0u) {
        out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
    }
}

// Vectorized B=2..8 BF16 GEMV using native bfloat4 dot
// Dispatch: grid = (ceil(N/4), ceil(M/8), 1), tg = (128, 1, 1)
// Wave 3A-fix: Dedicated zero-spill M=8, 2-Rows-Per-SG, tg=64 (4 rows/TG) BF16 GEMV
// Zero dynamic arrays or fallback branches so Metal allocates pure registers (zero stack spill!).
// Cold-DRAM measured: qkvg 9216x8192 = 835.5 GB/s (+44.5%), pre/o 4096x8192 = 808.9 GB/s (+78.6%).
// Dispatch: grid = (ceil(N/4), 1, 1), tg = (64, 1, 1)
kernel void gemv_bf16_m8_2r(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row0 = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;
    uint row1 = has_r1 ? (row0 + 1u) : row0;

    uint64_t K64 = (uint64_t)p.K;
    uint64_t N64 = (uint64_t)p.N;
    device const bfloat* wA = W + (uint64_t)row0 * K64;
    device const bfloat* wB = W + (uint64_t)row1 * K64;
    device const bfloat* x0 = X + 0ull * K64;
    device const bfloat* x1 = X + 1ull * K64;
    device const bfloat* x2 = X + 2ull * K64;
    device const bfloat* x3 = X + 3ull * K64;
    device const bfloat* x4 = X + 4ull * K64;
    device const bfloat* x5 = X + 5ull * K64;
    device const bfloat* x6 = X + 6ull * K64;
    device const bfloat* x7 = X + 7ull * K64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wrA = *(device const ulong2*)(wA + k);
        ulong2 wrB = *(device const ulong2*)(wB + k);
        float4 wA0 = float4(as_type<bfloat4>(wrA.x)), wA1 = float4(as_type<bfloat4>(wrA.y));
        float4 wB0 = float4(as_type<bfloat4>(wrB.x)), wB1 = float4(as_type<bfloat4>(wrB.y));
        { ulong2 xr = *(device const ulong2*)(x0 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a0 += dot(wA0, xl) + dot(wA1, xh); c0 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x1 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a1 += dot(wA0, xl) + dot(wA1, xh); c1 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x2 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a2 += dot(wA0, xl) + dot(wA1, xh); c2 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x3 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a3 += dot(wA0, xl) + dot(wA1, xh); c3 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x4 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a4 += dot(wA0, xl) + dot(wA1, xh); c4 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x5 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a5 += dot(wA0, xl) + dot(wA1, xh); c5 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x6 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a6 += dot(wA0, xl) + dot(wA1, xh); c6 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x7 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a7 += dot(wA0, xl) + dot(wA1, xh); c7 += dot(wB0, xl) + dot(wB1, xh); }
    }
    float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
    float r4 = simd_sum(a4), r5 = simd_sum(a5), r6 = simd_sum(a6), r7 = simd_sum(a7);
    float s0 = simd_sum(c0), s1 = simd_sum(c1), s2 = simd_sum(c2), s3 = simd_sum(c3);
    float s4 = simd_sum(c4), s5 = simd_sum(c5), s6 = simd_sum(c6), s7 = simd_sum(c7);
    if (lane == 0u) {
        Y[0ull * N64 + row0] = (bfloat)r0; Y[1ull * N64 + row0] = (bfloat)r1;
        Y[2ull * N64 + row0] = (bfloat)r2; Y[3ull * N64 + row0] = (bfloat)r3;
        Y[4ull * N64 + row0] = (bfloat)r4; Y[5ull * N64 + row0] = (bfloat)r5;
        Y[6ull * N64 + row0] = (bfloat)r6; Y[7ull * N64 + row0] = (bfloat)r7;
        if (has_r1) {
            Y[0ull * N64 + row1] = (bfloat)s0; Y[1ull * N64 + row1] = (bfloat)s1;
            Y[2ull * N64 + row1] = (bfloat)s2; Y[3ull * N64 + row1] = (bfloat)s3;
            Y[4ull * N64 + row1] = (bfloat)s4; Y[5ull * N64 + row1] = (bfloat)s5;
            Y[6ull * N64 + row1] = (bfloat)s6; Y[7ull * N64 + row1] = (bfloat)s7;
        }
    }
}

// Phase 12 Lever P12-L1: Scalar-register hoisted B=2..8 BF16 GEMV
// Dispatch: grid = (ceil(N/4), ceil(M/8), 1), tg = (128, 1, 1)
kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    uint64_t K64 = (uint64_t)p.K;
    uint64_t N64 = (uint64_t)p.N;
    device const bfloat* w_row = W + (uint64_t)row * K64;

    if ((p.K & 7u) == 0u && b_cnt == 8u) {
        device const bfloat* x0 = X + (uint64_t)(b0 + 0u) * K64;
        device const bfloat* x1 = X + (uint64_t)(b0 + 1u) * K64;
        device const bfloat* x2 = X + (uint64_t)(b0 + 2u) * K64;
        device const bfloat* x3 = X + (uint64_t)(b0 + 3u) * K64;
        device const bfloat* x4 = X + (uint64_t)(b0 + 4u) * K64;
        device const bfloat* x5 = X + (uint64_t)(b0 + 5u) * K64;
        device const bfloat* x6 = X + (uint64_t)(b0 + 6u) * K64;
        device const bfloat* x7 = X + (uint64_t)(b0 + 7u) * K64;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            ulong2 wr = *(device const ulong2*)(w_row + k);
            float4 w0 = float4(as_type<bfloat4>(wr.x)), w1 = float4(as_type<bfloat4>(wr.y));
            { ulong2 xr = *(device const ulong2*)(x0 + k); a0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x1 + k); a1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x2 + k); a2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x3 + k); a3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x4 + k); a4 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x5 + k); a5 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x6 + k); a6 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x7 + k); a7 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
        }
        float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
        float r4 = simd_sum(a4), r5 = simd_sum(a5), r6 = simd_sum(a6), r7 = simd_sum(a7);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + 0u) * N64 + row] = (bfloat)r0; Y[(uint64_t)(b0 + 1u) * N64 + row] = (bfloat)r1;
            Y[(uint64_t)(b0 + 2u) * N64 + row] = (bfloat)r2; Y[(uint64_t)(b0 + 3u) * N64 + row] = (bfloat)r3;
            Y[(uint64_t)(b0 + 4u) * N64 + row] = (bfloat)r4; Y[(uint64_t)(b0 + 5u) * N64 + row] = (bfloat)r5;
            Y[(uint64_t)(b0 + 6u) * N64 + row] = (bfloat)r6; Y[(uint64_t)(b0 + 7u) * N64 + row] = (bfloat)r7;
        }
        return;
    }

    if ((p.K & 7u) == 0u && b_cnt <= 4u) {
        device const bfloat* x0 = X + (uint64_t)(b0 + 0u) * K64;
        device const bfloat* x1 = X + (uint64_t)(b0 + min(1u, b_cnt - 1u)) * K64;
        device const bfloat* x2 = X + (uint64_t)(b0 + min(2u, b_cnt - 1u)) * K64;
        device const bfloat* x3 = X + (uint64_t)(b0 + min(3u, b_cnt - 1u)) * K64;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            ulong2 wr = *(device const ulong2*)(w_row + k);
            float4 w0 = float4(as_type<bfloat4>(wr.x)), w1 = float4(as_type<bfloat4>(wr.y));
            { ulong2 xr = *(device const ulong2*)(x0 + k); a0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            if (b_cnt > 1u) { ulong2 xr = *(device const ulong2*)(x1 + k); a1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            if (b_cnt > 2u) { ulong2 xr = *(device const ulong2*)(x2 + k); a2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            if (b_cnt > 3u) { ulong2 xr = *(device const ulong2*)(x3 + k); a3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
        }
        float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + 0u) * N64 + row] = (bfloat)r0;
            if (b_cnt > 1u) Y[(uint64_t)(b0 + 1u) * N64 + row] = (bfloat)r1;
            if (b_cnt > 2u) Y[(uint64_t)(b0 + 2u) * N64 + row] = (bfloat)r2;
            if (b_cnt > 3u) Y[(uint64_t)(b0 + 3u) * N64 + row] = (bfloat)r3;
        }
        return;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    uint k_done = 0u;
    if ((p.K & 7u) == 0u) {
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            ulong2 wr = *(device const ulong2*)(w_row + k);
            float4 w0 = float4(as_type<bfloat4>(wr.x));
            float4 w1 = float4(as_type<bfloat4>(wr.y));
            for (uint b = 0u; b < b_cnt; ++b) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + b) * K64 + k);
                acc[b] += dot(w0, float4(as_type<bfloat4>(xr.x)))
                        + dot(w1, float4(as_type<bfloat4>(xr.y)));
            }
        }
        k_done = p.K;
    }
    for (uint k = k_done + lane; k < p.K; k += 32u) {
        float w = (float)w_row[k];
        for (uint b = 0u; b < b_cnt; ++b) {
            acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * K64 + k], acc[b]);
        }
    }

    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]);
        if (lane == 0u) Y[(uint64_t)(b0 + b) * N64 + row] = (bfloat)sum;
    }
}

template<uint BN>
inline void gemv_fp8_mb_tile(
    device const bfloat* X,
    device const uchar* w_row,
    device const float* s_row,
    device bfloat* Y,
    uint row,
    uint b0,
    uint K,
    uint N,
    uint gs,
    uint lane
) {
    float acc[BN];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) acc[b] = 0.0f;

    uint64_t K64 = (uint64_t)K;
    uint64_t N64 = (uint64_t)N;
    if ((K & 15u) == 0u) {
        for (uint k = lane * 16u; k < K; k += 512u) {
            uint4 wp = *(device const uint4*)(w_row + k);
            float gsc = (gs > 0u) ? s_row[k / gs] : 1.0f;
            float4 w0 = fp8_unpack4_f4(wp.x) * gsc;
            float4 w1 = fp8_unpack4_f4(wp.y) * gsc;
            float4 w2 = fp8_unpack4_f4(wp.z) * gsc;
            float4 w3 = fp8_unpack4_f4(wp.w) * gsc;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < BN; ++b) {
                device const bfloat* xp = X + (uint64_t)(b0 + b) * K64 + k;
                ulong2 xr0 = *(device const ulong2*)(xp);
                ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                acc[b] += (dot(w0, float4(as_type<bfloat4>(xr0.x))) + dot(w1, float4(as_type<bfloat4>(xr0.y))))
                        + (dot(w2, float4(as_type<bfloat4>(xr1.x))) + dot(w3, float4(as_type<bfloat4>(xr1.y))));
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            float gsc = (gs > 0u) ? s_row[k / gs] : 1.0f;
            float w = fp8_e4m3_to_float(w_row[k]) * gsc;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < BN; ++b) {
                acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * K64 + k], acc[b]);
            }
        }
    }
    float rsc = (gs == 0u) ? s_row[0] : 1.0f;
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) {
        float sum = simd_sum(acc[b]) * rsc;
        if (lane == 0u) Y[(uint64_t)(b0 + b) * N64 + row] = (bfloat)sum;
    }
}

// Vectorized B=2..8 FP8 GEMV using zero-spill template<BN> + fp8_unpack4_f4
// Dispatch: grid = (ceil(N/4), ceil(M/8), 1), tg = (128, 1, 1)
kernel void gemv_fp8_mb(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device bfloat* Y           [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    device const uchar* w_row = W + (uint64_t)row * (uint64_t)p.K;
    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const float* s_row = (gs > 0u) ? (scales + (uint64_t)row * (uint64_t)num_groups) : (scales + row);

    switch (b_cnt) {
        case 1u: gemv_fp8_mb_tile<1u>(X, w_row, s_row, Y, row, b0, p.K, p.N, gs, lane); break;
        case 2u: gemv_fp8_mb_tile<2u>(X, w_row, s_row, Y, row, b0, p.K, p.N, gs, lane); break;
        case 3u: gemv_fp8_mb_tile<3u>(X, w_row, s_row, Y, row, b0, p.K, p.N, gs, lane); break;
        case 4u: gemv_fp8_mb_tile<4u>(X, w_row, s_row, Y, row, b0, p.K, p.N, gs, lane); break;
        case 5u: gemv_fp8_mb_tile<5u>(X, w_row, s_row, Y, row, b0, p.K, p.N, gs, lane); break;
        case 6u: gemv_fp8_mb_tile<6u>(X, w_row, s_row, Y, row, b0, p.K, p.N, gs, lane); break;
        case 7u: gemv_fp8_mb_tile<7u>(X, w_row, s_row, Y, row, b0, p.K, p.N, gs, lane); break;
        default: gemv_fp8_mb_tile<8u>(X, w_row, s_row, Y, row, b0, p.K, p.N, gs, lane); break;
    }
}

inline void unpack_nvfp4_8_scaled_h(
    uint p32,
    half sc,
    thread float4& w0,
    thread float4& w1
) {
    uchar4 b = as_type<uchar4>(p32);
    w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]) * sc);
    w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]) * sc);
}

// Scalar-register hoisted B=2..8 NVFP4 GEMV: dequantizes each 8-weight chunk ONCE across all
// active rows in explicit scalar accumulators (zero array/stack spills, 8x fewer LUT lookups!).
// Dispatch: grid = (ceil(N/4), ceil(M/8), 1), tg = (128, 1, 1)
kernel void gemv_nvfp4_mb(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device bfloat* Y           [[buffer(4)]],
    constant GemvParams& p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    device const uchar* w_row = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* s_row = scales + (uint64_t)row * (uint64_t)(p.K >> 4);
    float s2 = (p.group_size & 1u) ? scale2[row] : scale2[0];
    uint64_t K64 = (uint64_t)p.K;

    if (b_cnt == 8u) {
        device const bfloat* x0 = X + (uint64_t)(b0 + 0u) * K64;
        device const bfloat* x1 = X + (uint64_t)(b0 + 1u) * K64;
        device const bfloat* x2 = X + (uint64_t)(b0 + 2u) * K64;
        device const bfloat* x3 = X + (uint64_t)(b0 + 3u) * K64;
        device const bfloat* x4 = X + (uint64_t)(b0 + 4u) * K64;
        device const bfloat* x5 = X + (uint64_t)(b0 + 5u) * K64;
        device const bfloat* x6 = X + (uint64_t)(b0 + 6u) * K64;
        device const bfloat* x7 = X + (uint64_t)(b0 + 7u) * K64;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint2 w2 = *(device const uint2*)(w_row + (k >> 1));
            half sc = fp8_e4m3_to_half(s_row[k >> 4]);
            float4 w0, w1;

            unpack_nvfp4_8_scaled_h(w2.x, sc, w0, w1);
            { ulong2 xr = *(device const ulong2*)(x0 + k); a0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x1 + k); a1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x2 + k); a2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x3 + k); a3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x4 + k); a4 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x5 + k); a5 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x6 + k); a6 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x7 + k); a7 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }

            unpack_nvfp4_8_scaled_h(w2.y, sc, w0, w1);
            uint k8 = k + 8u;
            { ulong2 xr = *(device const ulong2*)(x0 + k8); a0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x1 + k8); a1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x2 + k8); a2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x3 + k8); a3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x4 + k8); a4 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x5 + k8); a5 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x6 + k8); a6 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x7 + k8); a7 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
        }
        float r0 = simd_sum(a0) * s2, r1 = simd_sum(a1) * s2, r2 = simd_sum(a2) * s2, r3 = simd_sum(a3) * s2;
        float r4 = simd_sum(a4) * s2, r5 = simd_sum(a5) * s2, r6 = simd_sum(a6) * s2, r7 = simd_sum(a7) * s2;
        if (lane == 0u) {
            uint64_t N64 = (uint64_t)p.N;
            Y[(uint64_t)(b0 + 0u) * N64 + row] = (bfloat)r0;
            Y[(uint64_t)(b0 + 1u) * N64 + row] = (bfloat)r1;
            Y[(uint64_t)(b0 + 2u) * N64 + row] = (bfloat)r2;
            Y[(uint64_t)(b0 + 3u) * N64 + row] = (bfloat)r3;
            Y[(uint64_t)(b0 + 4u) * N64 + row] = (bfloat)r4;
            Y[(uint64_t)(b0 + 5u) * N64 + row] = (bfloat)r5;
            Y[(uint64_t)(b0 + 6u) * N64 + row] = (bfloat)r6;
            Y[(uint64_t)(b0 + 7u) * N64 + row] = (bfloat)r7;
        }
        return;
    }

    if (b_cnt == 4u) {
        device const bfloat* x0 = X + (uint64_t)(b0 + 0u) * K64;
        device const bfloat* x1 = X + (uint64_t)(b0 + 1u) * K64;
        device const bfloat* x2 = X + (uint64_t)(b0 + 2u) * K64;
        device const bfloat* x3 = X + (uint64_t)(b0 + 3u) * K64;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint2 w2 = *(device const uint2*)(w_row + (k >> 1));
            half sc = fp8_e4m3_to_half(s_row[k >> 4]);
            float4 w0, w1;

            unpack_nvfp4_8_scaled_h(w2.x, sc, w0, w1);
            { ulong2 xr = *(device const ulong2*)(x0 + k); a0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x1 + k); a1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x2 + k); a2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x3 + k); a3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }

            unpack_nvfp4_8_scaled_h(w2.y, sc, w0, w1);
            uint k8 = k + 8u;
            { ulong2 xr = *(device const ulong2*)(x0 + k8); a0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x1 + k8); a1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x2 + k8); a2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x3 + k8); a3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
        }
        float r0 = simd_sum(a0) * s2, r1 = simd_sum(a1) * s2, r2 = simd_sum(a2) * s2, r3 = simd_sum(a3) * s2;
        if (lane == 0u) {
            uint64_t N64 = (uint64_t)p.N;
            Y[(uint64_t)(b0 + 0u) * N64 + row] = (bfloat)r0;
            Y[(uint64_t)(b0 + 1u) * N64 + row] = (bfloat)r1;
            Y[(uint64_t)(b0 + 2u) * N64 + row] = (bfloat)r2;
            Y[(uint64_t)(b0 + 3u) * N64 + row] = (bfloat)r3;
        }
        return;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint2 w2 = *(device const uint2*)(w_row + (k >> 1));
        half sc = fp8_e4m3_to_half(s_row[k >> 4]);
        float4 w0, w1, w2v, w3v;
        unpack_nvfp4_8_scaled_h(w2.x, sc, w0, w1);
        unpack_nvfp4_8_scaled_h(w2.y, sc, w2v, w3v);
        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * K64 + k;
            ulong2 xr0 = *(device const ulong2*)(xp);
            ulong2 xr1 = *(device const ulong2*)(xp + 8u);
            acc[b] += (dot(w0, float4(as_type<bfloat4>(xr0.x))) + dot(w1, float4(as_type<bfloat4>(xr0.y))))
                    + (dot(w2v, float4(as_type<bfloat4>(xr1.x))) + dot(w3v, float4(as_type<bfloat4>(xr1.y))));
        }
    }
    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]) * s2;
        if (lane == 0u) Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)sum;
    }
}


// ============================================================================
// Phase 7 Metal 4.1 Kernels:
//   - P7-L1: Barrier-free tg=64 BN=8 BF16/FP8 B=1 GEMV & Sharded LM Head (902 GB/s)
//   - P7-L2: Multi-row grouped MoE Verify (tg=64 2Rx4T GU & 4Rx2T DN, -24.7% DN!)
//   - P7-L3: Co-located MoE [gate; up] + interleaved uchar2 scales + float2 scale2
// ============================================================================

// --- P7-L1: Barrier-free tg=64 (2 SGs x 4 rows/SG = 8 rows/TG) B=1 GEMV & LM Head ---

// Dispatch: grid = (ceil(N/8), 1, 1), tg = (64, 1, 1)
kernel void gemv_bf16_v3(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 8u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb;
    uint r1 = min(rb + 1u, p.N - 1u);
    uint r2 = min(rb + 2u, p.N - 1u);
    uint r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * (uint64_t)p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * (uint64_t)p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * (uint64_t)p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint k_vec = p.K & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float xv = (float)X[k];
        a0 = fma((float)w0[k], xv, a0);
        a1 = fma((float)w1[k], xv, a1);
        a2 = fma((float)w2[k], xv, a2);
        a3 = fma((float)w3[k], xv, a3);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        Y[r0] = (bfloat)s0;
        if (rb + 1u < p.N) Y[r1] = (bfloat)s1;
        if (rb + 2u < p.N) Y[r2] = (bfloat)s2;
        if (rb + 3u < p.N) Y[r3] = (bfloat)s3;
    }
}

// Dispatch: grid = (ceil(N/8), 1, 1), tg = (64, 1, 1)
kernel void gemv_fp8_v3(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device bfloat* Y           [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 8u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const uchar* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const uchar* w1 = W + (uint64_t)r1 * (uint64_t)p.K;
    device const uchar* w2 = W + (uint64_t)r2 * (uint64_t)p.K;
    device const uchar* w3 = W + (uint64_t)r3 * (uint64_t)p.K;
    device const float* sc0 = (gs > 0u) ? (scales + (uint64_t)r0 * num_groups) : (scales + r0);
    device const float* sc1 = (gs > 0u) ? (scales + (uint64_t)r1 * num_groups) : (scales + r1);
    device const float* sc2 = (gs > 0u) ? (scales + (uint64_t)r2 * num_groups) : (scales + r2);
    device const float* sc3 = (gs > 0u) ? (scales + (uint64_t)r3 * num_groups) : (scales + r3);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint k_vec = p.K & ~15u;
    for (uint k = lane * 16u; k < k_vec; k += 512u) {
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        uint4 wp0 = *(device const uint4*)(w0 + k);
        uint4 wp1 = *(device const uint4*)(w1 + k);
        uint4 wp2 = *(device const uint4*)(w2 + k);
        uint4 wp3 = *(device const uint4*)(w3 + k);
        if (gs > 0u) {
            uint g = k / gs;
            a0 = fma(fp8_dot16_f4(wp0, x0, x1, x2, x3), sc0[g], a0);
            a1 = fma(fp8_dot16_f4(wp1, x0, x1, x2, x3), sc1[g], a1);
            a2 = fma(fp8_dot16_f4(wp2, x0, x1, x2, x3), sc2[g], a2);
            a3 = fma(fp8_dot16_f4(wp3, x0, x1, x2, x3), sc3[g], a3);
        } else {
            a0 += fp8_dot16_f4(wp0, x0, x1, x2, x3);
            a1 += fp8_dot16_f4(wp1, x0, x1, x2, x3);
            a2 += fp8_dot16_f4(wp2, x0, x1, x2, x3);
            a3 += fp8_dot16_f4(wp3, x0, x1, x2, x3);
        }
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float xv = (float)X[k];
        if (gs > 0u) {
            uint g = k / gs;
            a0 = fma(fp8_e4m3_to_float(w0[k]) * sc0[g], xv, a0);
            a1 = fma(fp8_e4m3_to_float(w1[k]) * sc1[g], xv, a1);
            a2 = fma(fp8_e4m3_to_float(w2[k]) * sc2[g], xv, a2);
            a3 = fma(fp8_e4m3_to_float(w3[k]) * sc3[g], xv, a3);
        } else {
            a0 = fma(fp8_e4m3_to_float(w0[k]), xv, a0);
            a1 = fma(fp8_e4m3_to_float(w1[k]), xv, a1);
            a2 = fma(fp8_e4m3_to_float(w2[k]), xv, a2);
            a3 = fma(fp8_e4m3_to_float(w3[k]), xv, a3);
        }
    }
    float s0 = simd_sum(a0) * ((gs == 0u) ? sc0[0] : 1.0f);
    float s1 = simd_sum(a1) * ((gs == 0u) ? sc1[0] : 1.0f);
    float s2 = simd_sum(a2) * ((gs == 0u) ? sc2[0] : 1.0f);
    float s3 = simd_sum(a3) * ((gs == 0u) ? sc3[0] : 1.0f);
    if (lane == 0u) {
        Y[r0] = (bfloat)s0;
        if (rb + 1u < p.N) Y[r1] = (bfloat)s1;
        if (rb + 2u < p.N) Y[r2] = (bfloat)s2;
        if (rb + 3u < p.N) Y[r3] = (bfloat)s3;
    }
}

// Dispatch: grid = (ceil(V_local/8), 1, 1), tg = (64, 1, 1)
kernel void lm_head_sharded_bf16_v3(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device float* logits     [[buffer(2)]],
    constant LmHeadParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 8u + sg * 4u;
    if (rb >= p.V_local) return;

    uint r0 = rb, r1 = min(rb + 1u, p.V_local - 1u), r2 = min(rb + 2u, p.V_local - 1u), r3 = min(rb + 3u, p.V_local - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * (uint64_t)p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * (uint64_t)p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * (uint64_t)p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint k_vec = p.K & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float xv = (float)X[k];
        a0 = fma((float)w0[k], xv, a0);
        a1 = fma((float)w1[k], xv, a1);
        a2 = fma((float)w2[k], xv, a2);
        a3 = fma((float)w3[k], xv, a3);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        logits[r0] = softcap_f32(s0 * p.output_multiplier, p.softcap);
        if (rb + 1u < p.V_local) logits[r1] = softcap_f32(s1 * p.output_multiplier, p.softcap);
        if (rb + 2u < p.V_local) logits[r2] = softcap_f32(s2 * p.output_multiplier, p.softcap);
        if (rb + 3u < p.V_local) logits[r3] = softcap_f32(s3 * p.output_multiplier, p.softcap);
    }
}

// Dispatch: grid = (ceil(V_local/8), 1, 1), tg = (64, 1, 1)
kernel void lm_head_sharded_fp8_v3(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* logits       [[buffer(3)]],
    constant LmHeadParams& p   [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 8u + sg * 4u;
    if (rb >= p.V_local) return;

    uint r0 = rb, r1 = min(rb + 1u, p.V_local - 1u), r2 = min(rb + 2u, p.V_local - 1u), r3 = min(rb + 3u, p.V_local - 1u);
    uint gs = p.group_size;
    uint num_groups = (gs > 0u) ? ((p.K + gs - 1u) / gs) : 1u;
    device const uchar* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const uchar* w1 = W + (uint64_t)r1 * (uint64_t)p.K;
    device const uchar* w2 = W + (uint64_t)r2 * (uint64_t)p.K;
    device const uchar* w3 = W + (uint64_t)r3 * (uint64_t)p.K;
    device const float* sc0 = (gs > 0u) ? (scales + (uint64_t)r0 * num_groups) : (scales + r0);
    device const float* sc1 = (gs > 0u) ? (scales + (uint64_t)r1 * num_groups) : (scales + r1);
    device const float* sc2 = (gs > 0u) ? (scales + (uint64_t)r2 * num_groups) : (scales + r2);
    device const float* sc3 = (gs > 0u) ? (scales + (uint64_t)r3 * num_groups) : (scales + r3);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint k_vec = p.K & ~15u;
    for (uint k = lane * 16u; k < k_vec; k += 512u) {
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        uint4 wp0 = *(device const uint4*)(w0 + k);
        uint4 wp1 = *(device const uint4*)(w1 + k);
        uint4 wp2 = *(device const uint4*)(w2 + k);
        uint4 wp3 = *(device const uint4*)(w3 + k);
        if (gs > 0u) {
            uint g = k / gs;
            a0 = fma(fp8_dot16_f4(wp0, x0, x1, x2, x3), sc0[g], a0);
            a1 = fma(fp8_dot16_f4(wp1, x0, x1, x2, x3), sc1[g], a1);
            a2 = fma(fp8_dot16_f4(wp2, x0, x1, x2, x3), sc2[g], a2);
            a3 = fma(fp8_dot16_f4(wp3, x0, x1, x2, x3), sc3[g], a3);
        } else {
            a0 += fp8_dot16_f4(wp0, x0, x1, x2, x3);
            a1 += fp8_dot16_f4(wp1, x0, x1, x2, x3);
            a2 += fp8_dot16_f4(wp2, x0, x1, x2, x3);
            a3 += fp8_dot16_f4(wp3, x0, x1, x2, x3);
        }
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float xv = (float)X[k];
        if (gs > 0u) {
            uint g = k / gs;
            a0 = fma(fp8_e4m3_to_float(w0[k]) * sc0[g], xv, a0);
            a1 = fma(fp8_e4m3_to_float(w1[k]) * sc1[g], xv, a1);
            a2 = fma(fp8_e4m3_to_float(w2[k]) * sc2[g], xv, a2);
            a3 = fma(fp8_e4m3_to_float(w3[k]) * sc3[g], xv, a3);
        } else {
            a0 = fma(fp8_e4m3_to_float(w0[k]), xv, a0);
            a1 = fma(fp8_e4m3_to_float(w1[k]), xv, a1);
            a2 = fma(fp8_e4m3_to_float(w2[k]), xv, a2);
            a3 = fma(fp8_e4m3_to_float(w3[k]), xv, a3);
        }
    }
    float s0 = simd_sum(a0) * ((gs == 0u) ? sc0[0] : 1.0f);
    float s1 = simd_sum(a1) * ((gs == 0u) ? sc1[0] : 1.0f);
    float s2 = simd_sum(a2) * ((gs == 0u) ? sc2[0] : 1.0f);
    float s3 = simd_sum(a3) * ((gs == 0u) ? sc3[0] : 1.0f);
    if (lane == 0u) {
        logits[r0] = softcap_f32(s0 * p.output_multiplier, p.softcap);
        if (rb + 1u < p.V_local) logits[r1] = softcap_f32(s1 * p.output_multiplier, p.softcap);
        if (rb + 2u < p.V_local) logits[r2] = softcap_f32(s2 * p.output_multiplier, p.softcap);
        if (rb + 3u < p.V_local) logits[r3] = softcap_f32(s3 * p.output_multiplier, p.softcap);
    }
}

// --- P7-L2: Multi-Row Grouped MoE Verify (tg=64, FP4_LUT, 2Rx4T GU & 4Rx2T DN) ---

// Dispatch: grid = (ceil(N/4), num_experts_or_active, 1), tg = (64, 1, 1)
kernel void moe_verify_gate_up_swiglu_nvfp4_v3(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uchar* gate_w       [[buffer(3)]],
    device const uchar* gate_scales  [[buffer(4)]],
    device const float* gate_scale2  [[buffer(5)]],
    device const uchar* up_w         [[buffer(6)]],
    device const uchar* up_scales    [[buffer(7)]],
    device const float* up_scale2    [[buffer(8)]],
    device bfloat* mid               [[buffer(9)]],
    constant MoeVerifyParams& p      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t w0 = ((uint64_t)e * p.N + r0) * kb, w1 = ((uint64_t)e * p.N + r1) * kb;
    uint64_t s0 = ((uint64_t)e * p.N + r0) * kg, s1 = ((uint64_t)e * p.N + r1) * kg;
    float gs2 = gate_scale2[e], us2 = up_scale2[e];

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4], toks[4];
        float g0[4] = {0,0,0,0}, u0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
        for (uint i = 0u; i < cnt; ++i) { routes[i] = sorted_r[base + i]; toks[i] = routes[i] / p.top_k; }

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 4, off = k >> 1;
            uint2 gw0 = *(device const uint2*)(gate_w + w0 + off);
            uint2 uw0 = *(device const uint2*)(up_w   + w0 + off);
            uint2 gw1 = *(device const uint2*)(gate_w + w1 + off);
            uint2 uw1 = *(device const uint2*)(up_w   + w1 + off);
            float gsc0 = fp8_e4m3_to_float(gate_scales[s0 + g]), usc0 = fp8_e4m3_to_float(up_scales[s0 + g]);
            float gsc1 = fp8_e4m3_to_float(gate_scales[s1 + g]), usc1 = fp8_e4m3_to_float(up_scales[s1 + g]);
            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* xp = X + (uint64_t)toks[i] * p.K + k;
                ulong2 xr0 = *(device const ulong2*)(xp);
                ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                g0[i] = fma(nvfp4_dot8_f4(gw0.x, x0, x1) + nvfp4_dot8_f4(gw0.y, x2, x3), gsc0, g0[i]);
                u0[i] = fma(nvfp4_dot8_f4(uw0.x, x0, x1) + nvfp4_dot8_f4(uw0.y, x2, x3), usc0, u0[i]);
                g1[i] = fma(nvfp4_dot8_f4(gw1.x, x0, x1) + nvfp4_dot8_f4(gw1.y, x2, x3), gsc1, g1[i]);
                u1[i] = fma(nvfp4_dot8_f4(uw1.x, x0, x1) + nvfp4_dot8_f4(uw1.y, x2, x3), usc1, u1[i]);
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float gv0 = simd_sum(g0[i]) * gs2, uv0 = simd_sum(u0[i]) * us2;
            float gv1 = simd_sum(g1[i]) * gs2, uv1 = simd_sum(u1[i]) * us2;
            if (lane == 0u) {
                mid[(uint64_t)routes[i] * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
                if (rb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
            }
        }
    }
}

// Dispatch: grid = (ceil(N/8), num_experts_or_active, 1), tg = (64, 1, 1)
kernel void moe_verify_down_nvfp4_v3(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uchar* down_w       [[buffer(3)]],
    device const uchar* down_scales  [[buffer(4)]],
    device const float* down_scale2  [[buffer(5)]],
    device bfloat* out               [[buffer(6)]],
    constant MoeVerifyParams& p      [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    device const uchar* d0 = down_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = down_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* d2 = down_w + ((uint64_t)e * p.N + r2) * kb;
    device const uchar* d3 = down_w + ((uint64_t)e * p.N + r3) * kb;
    device const uchar* s0 = down_scales + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = down_scales + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* s2 = down_scales + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* s3 = down_scales + ((uint64_t)e * p.N + r3) * kg;
    float ds2 = down_scale2[e];

    for (uint base = start; base < end; base += 2u) {
        uint cnt = min(2u, end - base);
        uint rt0 = sorted_r[base];
        uint rt1 = (cnt > 1u) ? sorted_r[base + 1u] : rt0;
        device const bfloat* m0 = mid + (uint64_t)rt0 * p.K;
        device const bfloat* m1 = mid + (uint64_t)rt1 * p.K;
        float a00 = 0, a10 = 0, a20 = 0, a30 = 0;
        float a01 = 0, a11 = 0, a21 = 0, a31 = 0;

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 4, off = k >> 1;
            uint2 v0 = *(device const uint2*)(d0 + off);
            uint2 v1 = *(device const uint2*)(d1 + off);
            uint2 v2 = *(device const uint2*)(d2 + off);
            uint2 v3 = *(device const uint2*)(d3 + off);
            float sc0 = fp8_e4m3_to_float(s0[g]), sc1 = fp8_e4m3_to_float(s1[g]);
            float sc2 = fp8_e4m3_to_float(s2[g]), sc3 = fp8_e4m3_to_float(s3[g]);
            {
                ulong2 xr0 = *(device const ulong2*)(m0 + k);
                ulong2 xr1 = *(device const ulong2*)(m0 + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                a00 = fma(nvfp4_dot8_f4(v0.x, x0, x1) + nvfp4_dot8_f4(v0.y, x2, x3), sc0, a00);
                a10 = fma(nvfp4_dot8_f4(v1.x, x0, x1) + nvfp4_dot8_f4(v1.y, x2, x3), sc1, a10);
                a20 = fma(nvfp4_dot8_f4(v2.x, x0, x1) + nvfp4_dot8_f4(v2.y, x2, x3), sc2, a20);
                a30 = fma(nvfp4_dot8_f4(v3.x, x0, x1) + nvfp4_dot8_f4(v3.y, x2, x3), sc3, a30);
            }
            if (cnt > 1u) {
                ulong2 xr0 = *(device const ulong2*)(m1 + k);
                ulong2 xr1 = *(device const ulong2*)(m1 + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                a01 = fma(nvfp4_dot8_f4(v0.x, x0, x1) + nvfp4_dot8_f4(v0.y, x2, x3), sc0, a01);
                a11 = fma(nvfp4_dot8_f4(v1.x, x0, x1) + nvfp4_dot8_f4(v1.y, x2, x3), sc1, a11);
                a21 = fma(nvfp4_dot8_f4(v2.x, x0, x1) + nvfp4_dot8_f4(v2.y, x2, x3), sc2, a21);
                a31 = fma(nvfp4_dot8_f4(v3.x, x0, x1) + nvfp4_dot8_f4(v3.y, x2, x3), sc3, a31);
            }
        }
        float o00 = simd_sum(a00) * ds2, o10 = simd_sum(a10) * ds2, o20 = simd_sum(a20) * ds2, o30 = simd_sum(a30) * ds2;
        if (lane == 0u) {
            uint64_t b0 = (uint64_t)rt0 * p.N;
            out[b0 + r0] = (bfloat)o00;
            if (rb + 1u < p.N) out[b0 + r1] = (bfloat)o10;
            if (rb + 2u < p.N) out[b0 + r2] = (bfloat)o20;
            if (rb + 3u < p.N) out[b0 + r3] = (bfloat)o30;
        }
        if (cnt > 1u) {
            float o01 = simd_sum(a01) * ds2, o11 = simd_sum(a11) * ds2, o21 = simd_sum(a21) * ds2, o31 = simd_sum(a31) * ds2;
            if (lane == 0u) {
                uint64_t b1 = (uint64_t)rt1 * p.N;
                out[b1 + r0] = (bfloat)o01;
                if (rb + 1u < p.N) out[b1 + r1] = (bfloat)o11;
                if (rb + 2u < p.N) out[b1 + r2] = (bfloat)o21;
                if (rb + 3u < p.N) out[b1 + r3] = (bfloat)o31;
            }
        }
    }
}

// Dispatch: grid = (ceil(N/4), num_experts_or_active, 1), tg = (64, 1, 1)
kernel void moe_verify_gate_up_swiglu_bf16_v3(
    device const bfloat* X          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const bfloat* gate_w     [[buffer(3)]],
    device const bfloat* up_w       [[buffer(4)]],
    device bfloat* mid              [[buffer(5)]],
    constant MoeVerifyParams& p     [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint rb = tgid.x * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t off0 = ((uint64_t)e * p.N + r0) * p.K;
    uint64_t off1 = ((uint64_t)e * p.N + r1) * p.K;
    device const bfloat* gw0 = gate_w + off0;
    device const bfloat* uw0 = up_w   + off0;
    device const bfloat* gw1 = gate_w + off1;
    device const bfloat* uw1 = up_w   + off1;

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4], toks[4];
        float g0[4] = {0,0,0,0}, u0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
        for (uint i = 0u; i < cnt; ++i) { routes[i] = sorted_r[base + i]; toks[i] = routes[i] / p.top_k; }

        for (uint k = lane * 8u; k < p.K; k += 256u) {
            ulong2 g0r = *(device const ulong2*)(gw0 + k);
            ulong2 u0r = *(device const ulong2*)(uw0 + k);
            ulong2 g1r = *(device const ulong2*)(gw1 + k);
            ulong2 u1r = *(device const ulong2*)(uw1 + k);
            float4 gw0a = float4(as_type<bfloat4>(g0r.x)), gw0b = float4(as_type<bfloat4>(g0r.y));
            float4 uw0a = float4(as_type<bfloat4>(u0r.x)), uw0b = float4(as_type<bfloat4>(u0r.y));
            float4 gw1a = float4(as_type<bfloat4>(g1r.x)), gw1b = float4(as_type<bfloat4>(g1r.y));
            float4 uw1a = float4(as_type<bfloat4>(u1r.x)), uw1b = float4(as_type<bfloat4>(u1r.y));
            for (uint i = 0u; i < cnt; ++i) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * p.K + k);
                float4 xa = float4(as_type<bfloat4>(xr.x)), xb = float4(as_type<bfloat4>(xr.y));
                g0[i] += dot(gw0a, xa) + dot(gw0b, xb);
                u0[i] += dot(uw0a, xa) + dot(uw0b, xb);
                g1[i] += dot(gw1a, xa) + dot(gw1b, xb);
                u1[i] += dot(uw1a, xa) + dot(uw1b, xb);
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float gv0 = simd_sum(g0[i]), uv0 = simd_sum(u0[i]);
            float gv1 = simd_sum(g1[i]), uv1 = simd_sum(u1[i]);
            if (lane == 0u) {
                mid[(uint64_t)routes[i] * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
                if (rb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
            }
        }
    }
}

// Dispatch: grid = (ceil(N/8), num_experts_or_active, 1), tg = (64, 1, 1)
kernel void moe_verify_down_bf16_v3(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const bfloat* down_w     [[buffer(3)]],
    device bfloat* out              [[buffer(4)]],
    constant MoeVerifyParams& p     [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);

    device const bfloat* d0 = down_w + ((uint64_t)e * p.N + r0) * p.K;
    device const bfloat* d1 = down_w + ((uint64_t)e * p.N + r1) * p.K;
    device const bfloat* d2 = down_w + ((uint64_t)e * p.N + r2) * p.K;
    device const bfloat* d3 = down_w + ((uint64_t)e * p.N + r3) * p.K;

    for (uint base = start; base < end; base += 2u) {
        uint cnt = min(2u, end - base);
        uint rt0 = sorted_r[base];
        uint rt1 = (cnt > 1u) ? sorted_r[base + 1u] : rt0;
        device const bfloat* m0 = mid + (uint64_t)rt0 * p.K;
        device const bfloat* m1 = mid + (uint64_t)rt1 * p.K;
        float a00 = 0, a10 = 0, a20 = 0, a30 = 0;
        float a01 = 0, a11 = 0, a21 = 0, a31 = 0;

        for (uint k = lane * 8u; k < p.K; k += 256u) {
            ulong2 w0r = *(device const ulong2*)(d0 + k);
            ulong2 w1r = *(device const ulong2*)(d1 + k);
            ulong2 w2r = *(device const ulong2*)(d2 + k);
            ulong2 w3r = *(device const ulong2*)(d3 + k);
            float4 w0a = float4(as_type<bfloat4>(w0r.x)), w0b = float4(as_type<bfloat4>(w0r.y));
            float4 w1a = float4(as_type<bfloat4>(w1r.x)), w1b = float4(as_type<bfloat4>(w1r.y));
            float4 w2a = float4(as_type<bfloat4>(w2r.x)), w2b = float4(as_type<bfloat4>(w2r.y));
            float4 w3a = float4(as_type<bfloat4>(w3r.x)), w3b = float4(as_type<bfloat4>(w3r.y));
            {
                ulong2 xr = *(device const ulong2*)(m0 + k);
                float4 xa = float4(as_type<bfloat4>(xr.x)), xb = float4(as_type<bfloat4>(xr.y));
                a00 += dot(w0a, xa) + dot(w0b, xb);
                a10 += dot(w1a, xa) + dot(w1b, xb);
                a20 += dot(w2a, xa) + dot(w2b, xb);
                a30 += dot(w3a, xa) + dot(w3b, xb);
            }
            if (cnt > 1u) {
                ulong2 xr = *(device const ulong2*)(m1 + k);
                float4 xa = float4(as_type<bfloat4>(xr.x)), xb = float4(as_type<bfloat4>(xr.y));
                a01 += dot(w0a, xa) + dot(w0b, xb);
                a11 += dot(w1a, xa) + dot(w1b, xb);
                a21 += dot(w2a, xa) + dot(w2b, xb);
                a31 += dot(w3a, xa) + dot(w3b, xb);
            }
        }
        float o00 = simd_sum(a00), o10 = simd_sum(a10), o20 = simd_sum(a20), o30 = simd_sum(a30);
        if (lane == 0u) {
            uint64_t b0 = (uint64_t)rt0 * p.N;
            out[b0 + r0] = (bfloat)o00;
            if (rb + 1u < p.N) out[b0 + r1] = (bfloat)o10;
            if (rb + 2u < p.N) out[b0 + r2] = (bfloat)o20;
            if (rb + 3u < p.N) out[b0 + r3] = (bfloat)o30;
        }
        if (cnt > 1u) {
            float o01 = simd_sum(a01), o11 = simd_sum(a11), o21 = simd_sum(a21), o31 = simd_sum(a31);
            if (lane == 0u) {
                uint64_t b1 = (uint64_t)rt1 * p.N;
                out[b1 + r0] = (bfloat)o01;
                if (rb + 1u < p.N) out[b1 + r1] = (bfloat)o11;
                if (rb + 2u < p.N) out[b1 + r2] = (bfloat)o21;
                if (rb + 3u < p.N) out[b1 + r3] = (bfloat)o31;
            }
        }
    }
}

// --- P7-L3: Co-Located Expert [gate; up] + Interleaved uchar2 Scales + float2 Scale2 ---

// B=1 (or ungrouped) NVFP4 fused gate+up+SwiGLU: tg=128, 1R/SG, uint4 burst, FP4_LUT
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
kernel void moe_gate_up_swiglu_nvfp4_fused(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* gate_up_w    [[buffer(2)]], // [E, 2, N, K/2]
    device const uchar2* gate_up_sc  [[buffer(3)]], // [E, N, K/16] uchar2(gate, up)
    device const float2* gate_up_s2  [[buffer(4)]], // [E] float2(gate, up)
    device bfloat* mid               [[buffer(5)]],
    constant MoeParams& p            [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t exp_half = (uint64_t)p.N * kb;
    device const uchar* gw = gate_up_w + (uint64_t)e * 2ull * exp_half + (uint64_t)row * kb;
    device const uchar* uw = gw + exp_half;
    device const uchar2* sc = gate_up_sc + ((uint64_t)e * p.N + row) * kg;
    device const bfloat* x_tok = X + (uint64_t)tok * p.K;

    float g_acc = 0.0f, u_acc = 0.0f;
    uint k_main = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_main; k += 1024u) {
        uint g0 = k >> 4;
        uint4 gw4 = *(device const uint4*)(gw + (k >> 1));
        uint4 uw4 = *(device const uint4*)(uw + (k >> 1));
        uchar2 s0 = sc[g0], s1 = sc[g0 + 1u];
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        g_acc = fma(nvfp4_dot8_f4(gw4.x, x0, x1) + nvfp4_dot8_f4(gw4.y, x2, x3), fp8_e4m3_to_float(s0.x), g_acc);
        u_acc = fma(nvfp4_dot8_f4(uw4.x, x0, x1) + nvfp4_dot8_f4(uw4.y, x2, x3), fp8_e4m3_to_float(s0.y), u_acc);
        ulong2 xr2 = *(device const ulong2*)(x_tok + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(x_tok + k + 24u);
        float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
        float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));
        g_acc = fma(nvfp4_dot8_f4(gw4.z, x4, x5) + nvfp4_dot8_f4(gw4.w, x6, x7), fp8_e4m3_to_float(s1.x), g_acc);
        u_acc = fma(nvfp4_dot8_f4(uw4.z, x4, x5) + nvfp4_dot8_f4(uw4.w, x6, x7), fp8_e4m3_to_float(s1.y), u_acc);
    }
    for (uint k = k_main + lane * 16u; k < p.K; k += 512u) {
        uint2 gw2 = *(device const uint2*)(gw + (k >> 1));
        uint2 uw2 = *(device const uint2*)(uw + (k >> 1));
        uchar2 s0 = sc[k >> 4];
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        g_acc = fma(nvfp4_dot8_f4(gw2.x, x0, x1) + nvfp4_dot8_f4(gw2.y, x2, x3), fp8_e4m3_to_float(s0.x), g_acc);
        u_acc = fma(nvfp4_dot8_f4(uw2.x, x0, x1) + nvfp4_dot8_f4(uw2.y, x2, x3), fp8_e4m3_to_float(s0.y), u_acc);
    }
    float2 sc2 = gate_up_s2[e];
    float gv = simd_sum(g_acc) * sc2.x;
    float uv = simd_sum(u_acc) * sc2.y;
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + row] = (bfloat)(silu_f32((float)(bfloat)gv) * (float)(bfloat)uv);
    }
}

// Verify NVFP4 fused gate+up+SwiGLU: tg=64, 2R x 4T, FP4_LUT, co-located + uchar2 scales (silicon winner!)
// Dispatch: grid = (ceil(N/4), num_experts_or_active, 1), tg = (64, 1, 1)
kernel void moe_verify_gate_up_swiglu_nvfp4_fused(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uchar* gate_up_w    [[buffer(3)]],
    device const uchar2* gate_up_sc  [[buffer(4)]],
    device const float2* gate_up_s2  [[buffer(5)]],
    device bfloat* mid               [[buffer(6)]],
    constant MoeVerifyParams& p      [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t exp_half = (uint64_t)p.N * kb;
    uint64_t exp_w = (uint64_t)e * 2ull * exp_half;
    device const uchar* gw0p = gate_up_w + exp_w + (uint64_t)r0 * kb;
    device const uchar* uw0p = gw0p + exp_half;
    device const uchar* gw1p = gate_up_w + exp_w + (uint64_t)r1 * kb;
    device const uchar* uw1p = gw1p + exp_half;
    device const uchar2* sc0p = gate_up_sc + ((uint64_t)e * p.N + r0) * kg;
    device const uchar2* sc1p = gate_up_sc + ((uint64_t)e * p.N + r1) * kg;
    float2 sc2 = gate_up_s2[e];

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4], toks[4];
        float g0[4] = {0,0,0,0}, u0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
        for (uint i = 0u; i < cnt; ++i) { routes[i] = sorted_r[base + i]; toks[i] = routes[i] / p.top_k; }

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 4, off = k >> 1;
            uint2 gw0 = *(device const uint2*)(gw0p + off);
            uint2 uw0 = *(device const uint2*)(uw0p + off);
            uint2 gw1 = *(device const uint2*)(gw1p + off);
            uint2 uw1 = *(device const uint2*)(uw1p + off);
            uchar2 s0 = sc0p[g], s1 = sc1p[g];
            float gsc0 = fp8_e4m3_to_float(s0.x), usc0 = fp8_e4m3_to_float(s0.y);
            float gsc1 = fp8_e4m3_to_float(s1.x), usc1 = fp8_e4m3_to_float(s1.y);
            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* xp = X + (uint64_t)toks[i] * p.K + k;
                ulong2 xr0 = *(device const ulong2*)(xp);
                ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                g0[i] = fma(nvfp4_dot8_f4(gw0.x, x0, x1) + nvfp4_dot8_f4(gw0.y, x2, x3), gsc0, g0[i]);
                u0[i] = fma(nvfp4_dot8_f4(uw0.x, x0, x1) + nvfp4_dot8_f4(uw0.y, x2, x3), usc0, u0[i]);
                g1[i] = fma(nvfp4_dot8_f4(gw1.x, x0, x1) + nvfp4_dot8_f4(gw1.y, x2, x3), gsc1, g1[i]);
                u1[i] = fma(nvfp4_dot8_f4(uw1.x, x0, x1) + nvfp4_dot8_f4(uw1.y, x2, x3), usc1, u1[i]);
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float gv0 = simd_sum(g0[i]) * sc2.x, uv0 = simd_sum(u0[i]) * sc2.y;
            float gv1 = simd_sum(g1[i]) * sc2.x, uv1 = simd_sum(u1[i]) * sc2.y;
            if (lane == 0u) {
                mid[(uint64_t)routes[i] * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
                if (rb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
            }
        }
    }
}

// B=1 & Verify BF16 fused gate+up+SwiGLU (L0 & L61 co-located [E, 2, N, K])
kernel void moe_gate_up_swiglu_bf16_fused(
    device const bfloat* X          [[buffer(0)]],
    device const uint32_t* inds     [[buffer(1)]],
    device const bfloat* gate_up_w  [[buffer(2)]],
    device bfloat* mid              [[buffer(3)]],
    constant MoeParams& p           [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t exp_half = (uint64_t)p.N * p.K;
    device const bfloat* gw = gate_up_w + (uint64_t)e * 2ull * exp_half + (uint64_t)row * p.K;
    device const bfloat* uw = gw + exp_half;
    device const bfloat* x_tok = X + (uint64_t)tok * p.K;
    float g_acc = 0.0f, u_acc = 0.0f;
    uint k_vec = p.K & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        float xv[8], gwv[8], uwv[8];
        unpack_bf16x8(*(device const ulong2*)(x_tok + k), xv);
        unpack_bf16x8(*(device const ulong2*)(gw + k), gwv);
        unpack_bf16x8(*(device const ulong2*)(uw + k), uwv);
        g_acc += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
               + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
        u_acc += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
               + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float x = (float)x_tok[k];
        g_acc = fma((float)gw[k], x, g_acc);
        u_acc = fma((float)uw[k], x, u_acc);
    }
    float gv = simd_sum(g_acc), uv = simd_sum(u_acc);
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + row] = (bfloat)(silu_f32((float)(bfloat)gv) * (float)(bfloat)uv);
    }
}

kernel void moe_verify_gate_up_swiglu_bf16_fused(
    device const bfloat* X          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const bfloat* gate_up_w  [[buffer(3)]],
    device bfloat* mid              [[buffer(4)]],
    constant MoeVerifyParams& p     [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t exp_half = (uint64_t)p.N * p.K;
    uint64_t exp_w = (uint64_t)e * 2ull * exp_half;
    device const bfloat* gw0 = gate_up_w + exp_w + (uint64_t)r0 * p.K;
    device const bfloat* uw0 = gw0 + exp_half;
    device const bfloat* gw1 = gate_up_w + exp_w + (uint64_t)r1 * p.K;
    device const bfloat* uw1 = gw1 + exp_half;

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4], toks[4];
        float g0[4] = {0,0,0,0}, u0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
        for (uint i = 0u; i < cnt; ++i) { routes[i] = sorted_r[base + i]; toks[i] = routes[i] / p.top_k; }
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            ulong2 g0r = *(device const ulong2*)(gw0 + k), u0r = *(device const ulong2*)(uw0 + k);
            ulong2 g1r = *(device const ulong2*)(gw1 + k), u1r = *(device const ulong2*)(uw1 + k);
            float4 gw0a = float4(as_type<bfloat4>(g0r.x)), gw0b = float4(as_type<bfloat4>(g0r.y));
            float4 uw0a = float4(as_type<bfloat4>(u0r.x)), uw0b = float4(as_type<bfloat4>(u0r.y));
            float4 gw1a = float4(as_type<bfloat4>(g1r.x)), gw1b = float4(as_type<bfloat4>(g1r.y));
            float4 uw1a = float4(as_type<bfloat4>(u1r.x)), uw1b = float4(as_type<bfloat4>(u1r.y));
            for (uint i = 0u; i < cnt; ++i) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * p.K + k);
                float4 xa = float4(as_type<bfloat4>(xr.x)), xb = float4(as_type<bfloat4>(xr.y));
                g0[i] += dot(gw0a, xa) + dot(gw0b, xb);
                u0[i] += dot(uw0a, xa) + dot(uw0b, xb);
                g1[i] += dot(gw1a, xa) + dot(gw1b, xb);
                u1[i] += dot(uw1a, xa) + dot(uw1b, xb);
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float gv0 = simd_sum(g0[i]), uv0 = simd_sum(u0[i]);
            float gv1 = simd_sum(g1[i]), uv1 = simd_sum(u1[i]);
            if (lane == 0u) {
                mid[(uint64_t)routes[i] * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
                if (rb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
            }
        }
    }
}

// Phase 11 Lever P11-L2: UltraFusion Dual-Die GPU First-Touch Page Striper.
// Faults every physical 16 KiB VM page of a newly committed Metal slab from the GPU
// in striped threadgroup order BEFORE CPU pread touches it, preventing single-die NUMA
// page placement (312 GB/s CPU-touch vs 984.7 GB/s GPU-touch on M5 Ultra).
struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t num_pages;
    uint32_t num_tgs;
};

kernel void gpu_first_touch_pages(
    device uint64_t* dst             [[buffer(0)]],
    constant FirstTouchParams& p     [[buffer(1)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lid                         [[thread_index_in_threadgroup]]
) {
    uint tile = stripe_tile_id(tgid, p.num_tgs);
    uint64_t page_idx = (uint64_t)tile * 256ull + (uint64_t)lid;
    if (page_idx >= (uint64_t)p.num_pages) return;
    uint64_t off = page_idx * 2048ull; // 2048 * 8B = 16 KiB Apple Silicon VM page
    if (off < p.num_u64) {
        dst[off] = 0ull;
    }
}

// ============================================================================
// FP8-g32-MSE MoE Kernels (muse-spark-metal-fp8)
// Group size = 32, scales stored as IEEE FP16 * 65536.0 (`half2(g,u)` / `half`),
// bit-identical FMA lane order across B=1 and B=2..160 verify (`0` bit diffs!).
// ============================================================================

// B=1 (or ungrouped) FP8-g32 fused gate+up+SwiGLU: tg=128, 1R/SG, uint4 bursts, half2 scales
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
kernel void moe_gate_up_swiglu_fp8_g32_fused(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* gate_up_w    [[buffer(2)]], // [E, 2, N, K] F8_E4M3
    device const half2* gate_up_sc   [[buffer(3)]], // [E, N, K/32] half2(gate*65536, up*65536)
    device bfloat* mid               [[buffer(4)]],
    constant MoeParams& p            [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kg = p.K >> 5;
    uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    device const uchar* gw = gate_up_w + (uint64_t)e * 2ull * exp_half + (uint64_t)row * (uint64_t)p.K;
    device const uchar* uw = gw + exp_half;
    device const half2* sc = gate_up_sc + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * kg;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 5;
        uint4 gw4 = *(device const uint4*)(gw + k);
        uint4 uw4 = *(device const uint4*)(uw + k);
        half2 s = sc[g];
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        g_acc = fma(fp8_dot16_f4(gw4, x0, x1, x2, x3), (float)s.x, g_acc);
        u_acc = fma(fp8_dot16_f4(uw4, x0, x1, x2, x3), (float)s.y, u_acc);
    }

    constexpr float INV_BIAS = 1.0f / 65536.0f;
    float gv = simd_sum(g_acc) * INV_BIAS;
    float uv = simd_sum(u_acc) * INV_BIAS;
    if (lane == 0u) {
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32((float)(bfloat)gv) * (float)(bfloat)uv);
    }
}

// B=1 (or ungrouped) FP8-g32 down_proj: tg=64, 2 SGs x 4 rows/SG, uint4 bursts, half scales
// Dispatch: grid = (ceil(N/8), M * top_k, 1), tg = (64, 1, 1)
kernel void moe_down_fp8_g32(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* down_w       [[buffer(2)]], // [E, N, K] F8_E4M3
    device const half* down_sc       [[buffer(3)]], // [E, N, K/32] half(down*65536)
    device bfloat* out               [[buffer(4)]],
    constant MoeParams& p            [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint64_t kg = p.K >> 5;
    device const uchar* d0 = down_w + ((uint64_t)e * p.N + r0) * (uint64_t)p.K;
    device const uchar* d1 = down_w + ((uint64_t)e * p.N + r1) * (uint64_t)p.K;
    device const uchar* d2 = down_w + ((uint64_t)e * p.N + r2) * (uint64_t)p.K;
    device const uchar* d3 = down_w + ((uint64_t)e * p.N + r3) * (uint64_t)p.K;
    device const half* s0 = down_sc + ((uint64_t)e * p.N + r0) * kg;
    device const half* s1 = down_sc + ((uint64_t)e * p.N + r1) * kg;
    device const half* s2 = down_sc + ((uint64_t)e * p.N + r2) * kg;
    device const half* s3 = down_sc + ((uint64_t)e * p.N + r3) * kg;
    device const bfloat* mp = mid + (uint64_t)route * (uint64_t)p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 5;
        uint4 v0 = *(device const uint4*)(d0 + k);
        uint4 v1 = *(device const uint4*)(d1 + k);
        uint4 v2 = *(device const uint4*)(d2 + k);
        uint4 v3 = *(device const uint4*)(d3 + k);
        ulong2 xr0 = *(device const ulong2*)(mp + k);
        ulong2 xr1 = *(device const ulong2*)(mp + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        a0 = fma(fp8_dot16_f4(v0, x0, x1, x2, x3), (float)s0[g], a0);
        a1 = fma(fp8_dot16_f4(v1, x0, x1, x2, x3), (float)s1[g], a1);
        a2 = fma(fp8_dot16_f4(v2, x0, x1, x2, x3), (float)s2[g], a2);
        a3 = fma(fp8_dot16_f4(v3, x0, x1, x2, x3), (float)s3[g], a3);
    }

    constexpr float INV_BIAS = 1.0f / 65536.0f;
    float o0 = simd_sum(a0) * INV_BIAS;
    float o1 = simd_sum(a1) * INV_BIAS;
    float o2 = simd_sum(a2) * INV_BIAS;
    float o3 = simd_sum(a3) * INV_BIAS;
    if (lane == 0u) {
        uint64_t base = (uint64_t)route * (uint64_t)p.N;
        out[base + r0] = (bfloat)o0;
        if (rb + 1u < p.N) out[base + r1] = (bfloat)o1;
        if (rb + 2u < p.N) out[base + r2] = (bfloat)o2;
        if (rb + 3u < p.N) out[base + r3] = (bfloat)o3;
    }
}

// Verify FP8-g32 fused gate+up+SwiGLU: tg=64, 2R x 4T, uint4 bursts, half2 scales (0 bit diffs vs B=1!)
// Dispatch: grid = (ceil(N/4), num_experts_or_active, 1), tg = (64, 1, 1)
kernel void moe_verify_gate_up_swiglu_fp8_g32_v3_fused(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uchar* gate_up_w    [[buffer(3)]],
    device const half2* gate_up_sc   [[buffer(4)]],
    device bfloat* mid               [[buffer(5)]],
    constant MoeVerifyParams& p      [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kg = p.K >> 5;
    uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    uint64_t exp_w = (uint64_t)e * 2ull * exp_half;
    device const uchar* gw0p = gate_up_w + exp_w + (uint64_t)r0 * (uint64_t)p.K;
    device const uchar* uw0p = gw0p + exp_half;
    device const uchar* gw1p = gate_up_w + exp_w + (uint64_t)r1 * (uint64_t)p.K;
    device const uchar* uw1p = gw1p + exp_half;
    device const half2* sc0p = gate_up_sc + ((uint64_t)e * p.N + r0) * kg;
    device const half2* sc1p = gate_up_sc + ((uint64_t)e * p.N + r1) * kg;

    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4], toks[4];
        float g0[4] = {0,0,0,0}, u0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
        for (uint i = 0u; i < cnt; ++i) { routes[i] = sorted_r[base + i]; toks[i] = routes[i] / p.top_k; }

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 5;
            uint4 gw0 = *(device const uint4*)(gw0p + k);
            uint4 uw0 = *(device const uint4*)(uw0p + k);
            uint4 gw1 = *(device const uint4*)(gw1p + k);
            uint4 uw1 = *(device const uint4*)(uw1p + k);
            half2 s0 = sc0p[g], s1 = sc1p[g];
            float gsc0 = (float)s0.x, usc0 = (float)s0.y;
            float gsc1 = (float)s1.x, usc1 = (float)s1.y;
            if (cnt == 1u) {
                device const bfloat* xp = X + (uint64_t)toks[0] * (uint64_t)p.K + k;
                ulong2 xr0 = *(device const ulong2*)(xp);
                ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                g0[0] = fma(fp8_dot16_f4(gw0, x0, x1, x2, x3), gsc0, g0[0]);
                u0[0] = fma(fp8_dot16_f4(uw0, x0, x1, x2, x3), usc0, u0[0]);
                g1[0] = fma(fp8_dot16_f4(gw1, x0, x1, x2, x3), gsc1, g1[0]);
                u1[0] = fma(fp8_dot16_f4(uw1, x0, x1, x2, x3), usc1, u1[0]);
            } else {
                // Hoist FP8 -> float4 dequantization ONCE per row-pair across cnt=2..4 tokens (0 bit diffs vs B=1!)
                float4 gw0_0 = fp8_unpack4_f4(gw0.x), gw0_1 = fp8_unpack4_f4(gw0.y);
                float4 gw0_2 = fp8_unpack4_f4(gw0.z), gw0_3 = fp8_unpack4_f4(gw0.w);
                float4 uw0_0 = fp8_unpack4_f4(uw0.x), uw0_1 = fp8_unpack4_f4(uw0.y);
                float4 uw0_2 = fp8_unpack4_f4(uw0.z), uw0_3 = fp8_unpack4_f4(uw0.w);
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* xp = X + (uint64_t)toks[i] * (uint64_t)p.K + k;
                    ulong2 xr0 = *(device const ulong2*)(xp);
                    ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                    float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                    float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                    g0[i] = fma((dot(gw0_0, x0) + dot(gw0_1, x1)) + (dot(gw0_2, x2) + dot(gw0_3, x3)), gsc0, g0[i]);
                    u0[i] = fma((dot(uw0_0, x0) + dot(uw0_1, x1)) + (dot(uw0_2, x2) + dot(uw0_3, x3)), usc0, u0[i]);
                }
                float4 gw1_0 = fp8_unpack4_f4(gw1.x), gw1_1 = fp8_unpack4_f4(gw1.y);
                float4 gw1_2 = fp8_unpack4_f4(gw1.z), gw1_3 = fp8_unpack4_f4(gw1.w);
                float4 uw1_0 = fp8_unpack4_f4(uw1.x), uw1_1 = fp8_unpack4_f4(uw1.y);
                float4 uw1_2 = fp8_unpack4_f4(uw1.z), uw1_3 = fp8_unpack4_f4(uw1.w);
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* xp = X + (uint64_t)toks[i] * (uint64_t)p.K + k;
                    ulong2 xr0 = *(device const ulong2*)(xp);
                    ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                    float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                    float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                    g1[i] = fma((dot(gw1_0, x0) + dot(gw1_1, x1)) + (dot(gw1_2, x2) + dot(gw1_3, x3)), gsc1, g1[i]);
                    u1[i] = fma((dot(uw1_0, x0) + dot(uw1_1, x1)) + (dot(uw1_2, x2) + dot(uw1_3, x3)), usc1, u1[i]);
                }
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float gv0 = simd_sum(g0[i]) * INV_BIAS, uv0 = simd_sum(u0[i]) * INV_BIAS;
            float gv1 = simd_sum(g1[i]) * INV_BIAS, uv1 = simd_sum(u1[i]) * INV_BIAS;
            if (lane == 0u) {
                mid[(uint64_t)routes[i] * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
                if (rb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
            }
        }
    }
}

// Verify FP8-g32 down_proj: tg=64, 4R x 2T, uint4 bursts, half scales (0 bit diffs vs B=1!)
// Dispatch: grid = (ceil(N/8), num_experts_or_active, 1), tg = (64, 1, 1)
kernel void moe_verify_down_fp8_g32_v3(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uchar* down_w       [[buffer(3)]],
    device const half* down_sc       [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MoeVerifyParams& p      [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = ((p.group_size & 0x80000000u) != 0u) ? offsets[p.num_experts + 1u + tgid.y] : tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);

    uint64_t kg = p.K >> 5;
    device const uchar* d0 = down_w + ((uint64_t)e * p.N + r0) * (uint64_t)p.K;
    device const uchar* d1 = down_w + ((uint64_t)e * p.N + r1) * (uint64_t)p.K;
    device const uchar* d2 = down_w + ((uint64_t)e * p.N + r2) * (uint64_t)p.K;
    device const uchar* d3 = down_w + ((uint64_t)e * p.N + r3) * (uint64_t)p.K;
    device const half* s0 = down_sc + ((uint64_t)e * p.N + r0) * kg;
    device const half* s1 = down_sc + ((uint64_t)e * p.N + r1) * kg;
    device const half* s2 = down_sc + ((uint64_t)e * p.N + r2) * kg;
    device const half* s3 = down_sc + ((uint64_t)e * p.N + r3) * kg;

    constexpr float INV_BIAS = 1.0f / 65536.0f;

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint rts[4];
        for (uint i = 0u; i < cnt; ++i) rts[i] = sorted_r[base + i];
        float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0}, a2[4] = {0,0,0,0}, a3[4] = {0,0,0,0};

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 5;
            uint4 v0 = *(device const uint4*)(d0 + k);
            uint4 v1 = *(device const uint4*)(d1 + k);
            uint4 v2 = *(device const uint4*)(d2 + k);
            uint4 v3 = *(device const uint4*)(d3 + k);
            float sc0 = (float)s0[g], sc1 = (float)s1[g];
            float sc2 = (float)s2[g], sc3 = (float)s3[g];
            if (cnt == 1u) {
                device const bfloat* mp = mid + (uint64_t)rts[0] * (uint64_t)p.K + k;
                ulong2 xr0 = *(device const ulong2*)(mp);
                ulong2 xr1 = *(device const ulong2*)(mp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                a0[0] = fma(fp8_dot16_f4(v0, x0, x1, x2, x3), sc0, a0[0]);
                a1[0] = fma(fp8_dot16_f4(v1, x0, x1, x2, x3), sc1, a1[0]);
                a2[0] = fma(fp8_dot16_f4(v2, x0, x1, x2, x3), sc2, a2[0]);
                a3[0] = fma(fp8_dot16_f4(v3, x0, x1, x2, x3), sc3, a3[0]);
            } else {
                // Hoist FP8 -> float4 dequantization ONCE per row across cnt=2..4 tokens (4T reuse, 0 bit diffs vs B=1!)
                float4 w0_0 = fp8_unpack4_f4(v0.x), w0_1 = fp8_unpack4_f4(v0.y);
                float4 w0_2 = fp8_unpack4_f4(v0.z), w0_3 = fp8_unpack4_f4(v0.w);
                float4 w1_0 = fp8_unpack4_f4(v1.x), w1_1 = fp8_unpack4_f4(v1.y);
                float4 w1_2 = fp8_unpack4_f4(v1.z), w1_3 = fp8_unpack4_f4(v1.w);
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* mp = mid + (uint64_t)rts[i] * (uint64_t)p.K + k;
                    ulong2 xr0 = *(device const ulong2*)(mp);
                    ulong2 xr1 = *(device const ulong2*)(mp + 8u);
                    float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                    float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                    a0[i] = fma((dot(w0_0, x0) + dot(w0_1, x1)) + (dot(w0_2, x2) + dot(w0_3, x3)), sc0, a0[i]);
                    a1[i] = fma((dot(w1_0, x0) + dot(w1_1, x1)) + (dot(w1_2, x2) + dot(w1_3, x3)), sc1, a1[i]);
                }
                float4 w2_0 = fp8_unpack4_f4(v2.x), w2_1 = fp8_unpack4_f4(v2.y);
                float4 w2_2 = fp8_unpack4_f4(v2.z), w2_3 = fp8_unpack4_f4(v2.w);
                float4 w3_0 = fp8_unpack4_f4(v3.x), w3_1 = fp8_unpack4_f4(v3.y);
                float4 w3_2 = fp8_unpack4_f4(v3.z), w3_3 = fp8_unpack4_f4(v3.w);
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* mp = mid + (uint64_t)rts[i] * (uint64_t)p.K + k;
                    ulong2 xr0 = *(device const ulong2*)(mp);
                    ulong2 xr1 = *(device const ulong2*)(mp + 8u);
                    float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                    float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                    a2[i] = fma((dot(w2_0, x0) + dot(w2_1, x1)) + (dot(w2_2, x2) + dot(w2_3, x3)), sc2, a2[i]);
                    a3[i] = fma((dot(w3_0, x0) + dot(w3_1, x1)) + (dot(w3_2, x2) + dot(w3_3, x3)), sc3, a3[i]);
                }
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float o0 = simd_sum(a0[i]) * INV_BIAS, o1 = simd_sum(a1[i]) * INV_BIAS;
            float o2 = simd_sum(a2[i]) * INV_BIAS, o3 = simd_sum(a3[i]) * INV_BIAS;
            if (lane == 0u) {
                uint64_t bi = (uint64_t)rts[i] * p.N;
                out[bi + r0] = (bfloat)o0;
                if (rb + 1u < p.N) out[bi + r1] = (bfloat)o1;
                if (rb + 2u < p.N) out[bi + r2] = (bfloat)o2;
                if (rb + 3u < p.N) out[bi + r3] = (bfloat)o3;
            }
        }
    }
}

// ============================================================================
// Track 3 (`--moe-decode-v4`): Silicon-Proven Cold-Slab FP8-g32 B=1 Winners
// Verified via `./ms hw-bench --solo --fp8-decode` on 2 x 6.375 GiB PRNG cold slabs:
//   - Cooperative `threadgroup float sm_fp8_lut[256]` (1 KiB SRAM) + 100% contiguous
//     `k = lane * 16u; k += 512u` bursts on `tg=128` (4,096 TGs):
//     * B=1 gate_up: tg=128, 1R/SG (2 weight streams/SG) -> 991.3 GB/s med (+4.09%)
//     * B=1 down   : tg=128, 2R/SG (2 weight streams/SG) -> 941.0 GB/s med (+9.00%)
//   - Verify (B >= 2) keeps `v3` ALU (already at 1000-1014 GB/s ceiling with 0 TG SRAM /
//     0 barriers; `sm_fp8_lut[256]` lost -0.5% to -4.2% on high-entropy PRNG weights due
//     to 32-lane random-gather TG SRAM bank conflicts across 40k-60k TGs).
//   - 100% IEEE-754 bit-identical (`0` bit diffs) between B=1 (v4) and Verify (v3)!
// ============================================================================

inline float4 fp8_unpack4_lut(uint packed, const threadgroup float* lut) {
    return float4(
        lut[ packed        & 0xFFu],
        lut[(packed >>  8) & 0xFFu],
        lut[(packed >> 16) & 0xFFu],
        lut[ packed >> 24         ]
    );
}

inline float fp8_dot16_lut(uint4 wp, float4 x0, float4 x1, float4 x2, float4 x3, const threadgroup float* lut) {
    float4 w0 = fp8_unpack4_lut(wp.x, lut);
    float4 w1 = fp8_unpack4_lut(wp.y, lut);
    float4 w2 = fp8_unpack4_lut(wp.z, lut);
    float4 w3 = fp8_unpack4_lut(wp.w, lut);
    return (dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3));
}

inline void init_sm_fp8_lut_tg128(threadgroup float* lut, uint tid) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        uint idx = tid + j * 128u;
        lut[idx] = fp8_e4m3_to_float((uchar)idx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// B=1 (or ungrouped) FP8-g32 v4 fused gate+up+SwiGLU: tg=128, 1R/SG (BN=4), sm_fp8_lut[256]
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
kernel void moe_gate_up_swiglu_fp8_g32_v4_fused(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* gate_up_w    [[buffer(2)]],
    device const half2* gate_up_sc   [[buffer(3)]],
    device bfloat* mid               [[buffer(4)]],
    constant MoeParams& p            [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile_base = stripe_tile_id(tgid.x, num_tiles) * 4u;
    uint route = tgid.y;
    if (tile_base >= p.N || route >= p.M * p.top_k) return;

    threadgroup float sm_fp8_lut[256];
    init_sm_fp8_lut_tg128(sm_fp8_lut, tid);

    uint row = tile_base + sg;
    if (row >= p.N) return;

    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kg = p.K >> 5;
    uint64_t exp_half = (uint64_t)p.N * (uint64_t)p.K;
    device const uchar* gw = gate_up_w + (uint64_t)e * 2ull * exp_half + (uint64_t)row * (uint64_t)p.K;
    device const uchar* uw = gw + exp_half;
    device const half2* sc = gate_up_sc + ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * kg;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 5;
        uint4 gw4 = *(device const uint4*)(gw + k);
        uint4 uw4 = *(device const uint4*)(uw + k);
        half2 s = sc[g];
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        g_acc = fma(fp8_dot16_lut(gw4, x0, x1, x2, x3, sm_fp8_lut), (float)s.x, g_acc);
        u_acc = fma(fp8_dot16_lut(uw4, x0, x1, x2, x3, sm_fp8_lut), (float)s.y, u_acc);
    }

    constexpr float INV_BIAS = 1.0f / 65536.0f;
    float gv = simd_sum(g_acc) * INV_BIAS;
    float uv = simd_sum(u_acc) * INV_BIAS;
    if (lane == 0u) {
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32((float)(bfloat)gv) * (float)(bfloat)uv);
    }
}

// B=1 (or ungrouped) FP8-g32 v4 down_proj: tg=128, 4 SGs x 2 rows/SG (BN=8), sm_fp8_lut[256]
// Dispatch: grid = (ceil(N/8), M * top_k, 1), tg = (128, 1, 1)
kernel void moe_down_fp8_g32_v4(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* down_w       [[buffer(2)]],
    device const half* down_sc       [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MoeParams& p            [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint tile_base = stripe_tile_id(tgid.x, num_tiles) * 8u;
    uint route = tgid.y;
    if (tile_base >= p.N || route >= p.M * p.top_k) return;

    threadgroup float sm_fp8_lut[256];
    init_sm_fp8_lut_tg128(sm_fp8_lut, tid);

    uint rb = tile_base + sg * 2u;
    if (rb >= p.N) return;

    uint e = inds[route];
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kg = p.K >> 5;
    device const uchar* d0 = down_w + ((uint64_t)e * p.N + r0) * (uint64_t)p.K;
    device const uchar* d1 = down_w + ((uint64_t)e * p.N + r1) * (uint64_t)p.K;
    device const half* s0 = down_sc + ((uint64_t)e * p.N + r0) * kg;
    device const half* s1 = down_sc + ((uint64_t)e * p.N + r1) * kg;
    device const bfloat* mp = mid + (uint64_t)route * (uint64_t)p.K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 5;
        uint4 v0 = *(device const uint4*)(d0 + k);
        uint4 v1 = *(device const uint4*)(d1 + k);
        ulong2 xr0 = *(device const ulong2*)(mp + k);
        ulong2 xr1 = *(device const ulong2*)(mp + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        a0 = fma(fp8_dot16_lut(v0, x0, x1, x2, x3, sm_fp8_lut), (float)s0[g], a0);
        a1 = fma(fp8_dot16_lut(v1, x0, x1, x2, x3, sm_fp8_lut), (float)s1[g], a1);
    }

    constexpr float INV_BIAS = 1.0f / 65536.0f;
    float o0 = simd_sum(a0) * INV_BIAS;
    float o1 = simd_sum(a1) * INV_BIAS;
    if (lane == 0u) {
        uint64_t base = (uint64_t)route * (uint64_t)p.N;
        out[base + r0] = (bfloat)o0;
        if (rb + 1u < p.N) out[base + r1] = (bfloat)o1;
    }
}

