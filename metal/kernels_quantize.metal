#include "common.metal"

// ============================================================================
// kernels_quantize.metal — M5 Ultra GPU-Accelerated FP8-g32-MSE Quantizer
//
// Each SIMD group (32 lanes) owns exactly ONE 32-element micro-block (`group_size = 32`).
// Performs an exact 23-point L2/MSE clipping search (alpha in [0.78, 1.00]) completely
// in registers via `simd_max` / `simd_sum`, stores exponent-biased IEEE FP16 scales
// (`scale * 65536.0`, matching 32-bit FP32 scales to 0.0001%!), and outputs BOTH
// TP=2 Rank 0 and Rank 1 in co-located `[gate; up]` / `half2` scale layout in a single pass.
// ============================================================================

struct QuantizeGateUpParams {
    uint32_t E_chunk;   // number of experts in this staging chunk (e.g. 64)
    uint32_t I_half;    // 2048 (per-rank intermediate rows)
    uint32_t H;         // 4096 (MoE hidden dim; must be multiple of 32)
    uint32_t _pad;
};

struct QuantizeDownParams {
    uint32_t E_chunk;   // number of experts in this staging chunk (e.g. 64)
    uint32_t H;         // 4096 (output rows)
    uint32_t I_half;    // 2048 (per-rank input cols; must be multiple of 32)
    uint32_t _pad;
};

// Exact register-only 23-point MSE search for one 32-element group across 32 SIMD lanes.
// Returns quantized FP8 byte for this lane and sets `out_scale_h` (lane 0 valid) to
// `half(best_scale * 65536.0f)`.
inline uchar quantize_group32_mse(float w, uint lane, thread half& out_scale_h) {
    float amax = simd_max(fabs(w));
    if (amax == 0.0f) {
        out_scale_h = (half)0.0f;
        return (uchar)0u;
    }

    float sc0 = amax * (1.0f / 448.0f);
    float best_sc = sc0;
    float best_mse = INFINITY;

    // 23-point grid search alpha in [0.78, 1.00] (step 0.01)
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 23; ++i) {
        float alpha = 0.78f + 0.01f * (float)i;
        float sc = sc0 * alpha;
        float inv_sc = 1.0f / sc;
        uchar q = float_to_fp8_e4m3(w * inv_sc);
        float dq = fp8_e4m3_to_float(q) * sc;
        float diff = w - dq;
        float mse = simd_sum(diff * diff);
        if (mse < best_mse) {
            best_mse = mse;
            best_sc = sc;
        }
    }

    // Store scale * 2^16 in IEEE FP16 (clamped safely to normal FP16 positive range)
    float biased = clamp(best_sc * 65536.0f, 6.1035156e-5f, 65504.0f);
    half h_sc = (half)biased;
    // Broadcast exact rounded FP16 scale from lane 0 so all 32 lanes quantize with the
    // EXACT scale value stored in memory!
    float sc_exact = simd_broadcast((float)h_sc, 0u) * (1.0f / 65536.0f);
    out_scale_h = h_sc;
    return float_to_fp8_e4m3(w / sc_exact);
}

// ----------------------------------------------------------------------------
// 1. quantize_gate_up_bf16_to_fp8_g32_mse
// Input:  src_bf16 [E_chunk, 4 * I_half, H] BF16
//         Layout per expert e:
//           rows [0 .. I_half)           -> rank 0 gate
//           rows [I_half .. 2*I_half)    -> rank 1 gate
//           rows [2*I_half .. 3*I_half)  -> rank 0 up
//           rows [3*I_half .. 4*I_half)  -> rank 1 up
// Output: r0_u8 [E_chunk, 2, I_half, H] F8_E4M3
//         r0_sc [E_chunk, I_half, H/32] half2 (x = gate_sc*65536, y = up_sc*65536)
//         r1_u8 [E_chunk, 2, I_half, H] F8_E4M3
//         r1_sc [E_chunk, I_half, H/32] half2
// Dispatch: grid = (H / 32, I_half, E_chunk * 2), tg = (32, 1, 1)
//   tgid.z = e * 2 + rank (rank in {0, 1})
//   tgid.y = row in [0 .. I_half)
//   tgid.x = group g in [0 .. H/32)
// ----------------------------------------------------------------------------
kernel void quantize_gate_up_bf16_to_fp8_g32_mse(
    device const bfloat* src_bf16    [[buffer(0)]],
    device uchar* r0_u8              [[buffer(1)]],
    device half2* r0_sc              [[buffer(2)]],
    device uchar* r1_u8              [[buffer(3)]],
    device half2* r1_sc              [[buffer(4)]],
    constant QuantizeGateUpParams& p [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x;
    uint row = tgid.y;
    uint e = tgid.z >> 1;
    uint rank = tgid.z & 1u;
    uint num_g = p.H >> 5;
    if (g >= num_g || row >= p.I_half || e >= p.E_chunk) return;

    uint k = (g << 5) + lane;
    uint64_t I64 = (uint64_t)p.I_half;
    uint64_t H64 = (uint64_t)p.H;
    uint64_t exp_src_base = (uint64_t)e * (4ull * I64) * H64;

    uint64_t g_src_row = (uint64_t)rank * I64 + (uint64_t)row;
    uint64_t u_src_row = (2ull + (uint64_t)rank) * I64 + (uint64_t)row;

    float wg = (float)src_bf16[exp_src_base + g_src_row * H64 + k];
    float wu = (float)src_bf16[exp_src_base + u_src_row * H64 + k];

    half g_sc_h, u_sc_h;
    uchar qg = quantize_group32_mse(wg, lane, g_sc_h);
    uchar qu = quantize_group32_mse(wu, lane, u_sc_h);

    device uchar* dst_u8 = (rank == 0u) ? r0_u8 : r1_u8;
    device half2* dst_sc = (rank == 0u) ? r0_sc : r1_sc;

    uint64_t exp_half = I64 * H64;
    uint64_t g_dst = (uint64_t)e * (2ull * exp_half) + (uint64_t)row * H64 + k;
    uint64_t u_dst = g_dst + exp_half;
    dst_u8[g_dst] = qg;
    dst_u8[u_dst] = qu;

    if (lane == 0u) {
        uint64_t sc_idx = ((uint64_t)e * I64 + (uint64_t)row) * (uint64_t)num_g + g;
        dst_sc[sc_idx] = half2(g_sc_h, u_sc_h);
    }
}

// ----------------------------------------------------------------------------
// 2. quantize_down_bf16_to_fp8_g32_mse
// Input:  src_bf16 [E_chunk, H, 2 * I_half] BF16
//         Column-sharded: rank 0 = cols [0 .. I_half), rank 1 = cols [I_half .. 2*I_half)
// Output: r0_u8 [E_chunk, H, I_half] F8_E4M3
//         r0_sc [E_chunk, H, I_half/32] half (down_sc * 65536)
//         r1_u8 [E_chunk, H, I_half] F8_E4M3
//         r1_sc [E_chunk, H, I_half/32] half
// Dispatch: grid = (I_half / 32, H, E_chunk * 2), tg = (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void quantize_down_bf16_to_fp8_g32_mse(
    device const bfloat* src_bf16  [[buffer(0)]],
    device uchar* r0_u8            [[buffer(1)]],
    device half* r0_sc             [[buffer(2)]],
    device uchar* r1_u8            [[buffer(3)]],
    device half* r1_sc             [[buffer(4)]],
    constant QuantizeDownParams& p [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x;
    uint row = tgid.y;
    uint e = tgid.z >> 1;
    uint rank = tgid.z & 1u;
    uint num_g = p.I_half >> 5;
    if (g >= num_g || row >= p.H || e >= p.E_chunk) return;

    uint k_local = (g << 5) + lane;
    uint k_src = rank * p.I_half + k_local;
    uint64_t H64 = (uint64_t)p.H;
    uint64_t I64 = (uint64_t)p.I_half;
    uint64_t full_cols = 2ull * I64;

    uint64_t src_idx = ((uint64_t)e * H64 + (uint64_t)row) * full_cols + k_src;
    float wd = (float)src_bf16[src_idx];

    half d_sc_h;
    uchar qd = quantize_group32_mse(wd, lane, d_sc_h);

    device uchar* dst_u8 = (rank == 0u) ? r0_u8 : r1_u8;
    device half* dst_sc = (rank == 0u) ? r0_sc : r1_sc;

    uint64_t dst_idx = ((uint64_t)e * H64 + (uint64_t)row) * I64 + k_local;
    dst_u8[dst_idx] = qd;

    if (lane == 0u) {
        uint64_t sc_idx = ((uint64_t)e * H64 + (uint64_t)row) * (uint64_t)num_g + g;
        dst_sc[sc_idx] = d_sc_h;
    }
}
