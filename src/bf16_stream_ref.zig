const std = @import("std");
const metal = @import("metal.zig");
const constants = @import("constants.zig");
const arena_mod = @import("arena.zig");
const st = @import("safetensors.zig");
const weights = @import("weights.zig");
const kernels_mod = @import("kernels.zig");
const tokenizer_mod = @import("tokenizer.zig");
const tiger = @import("tiger.zig");

const Allocator = std.mem.Allocator;
const GpuArena = arena_mod.GpuArena;
const GpuSlice = arena_mod.GpuSlice;

const CFile = opaque {};
const Timespec = extern struct { tv_sec: i64, tv_nsec: i64 };
extern "c" fn clock_gettime(clk_id: i32, tp: *Timespec) i32;
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*CFile;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fseek(stream: *CFile, offset: c_long, whence: c_int) c_int;
extern "c" fn ftell(stream: *CFile) c_long;
extern "c" fn fclose(stream: *CFile) c_int;

const CLOCK_MONOTONIC: i32 = 6;
const SEEK_SET: c_int = 0;
const SEEK_END: c_int = 2;

fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

fn readEntireFile(allocator: Allocator, path: []const u8) ![]u8 {
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
    defer allocator.free(path_z);
    const f = fopen(path_z.ptr, "rb") orelse return error.FileNotFound;
    defer _ = fclose(f);
    if (fseek(f, 0, SEEK_END) != 0) return error.FileReadFailed;
    const sz_l = ftell(f);
    if (sz_l < 0) return error.FileReadFailed;
    if (fseek(f, 0, SEEK_SET) != 0) return error.FileReadFailed;
    const sz: usize = @intCast(sz_l);
    const buf = try allocator.alloc(u8, sz);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < sz) {
        const n = fread(buf.ptr + off, 1, sz - off, f);
        if (n == 0) return error.FileReadFailed;
        off += n;
    }
    return buf;
}

fn writeAllFile(f: *CFile, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = fwrite(bytes.ptr + off, 1, bytes.len - off, f);
        if (n == 0) return error.FileWriteFailed;
        off += n;
    }
}

const MslgHeader = extern struct {
    magic: [4]u8 = .{ 'M', 'S', 'L', 'G' },
    version: u32 = 1,
    num_tokens: u32,
    num_eval: u32,
    vocab_size: u32 = constants.VOCAB_SIZE,
};

pub const Bf16StreamConfig = struct {
    bf16_dir: []const u8 = constants.DEFAULT_BF16_DIR,
    tokenizer_dir: []const u8 = constants.DEFAULT_MODEL_DIR,
    corpus_path: []const u8,
    out_path: []const u8,
    metallib_path: [:0]const u8,
    num_eval: usize = 64,
    num_layers: usize = constants.NUM_LAYERS,
    num_threads: usize = 16,
};

// Reusable full-width TP=1 BF16 layer weight slices (~24.55 GiB inside one reusable 26 GiB arena)
const FullBf16Layer = struct {
    input_layernorm: GpuSlice,
    pre_feedforward_layernorm: GpuSlice,
    post_feedforward_layernorm: GpuSlice,
    pre_expert_norm: GpuSlice,
    post_expert_norm: GpuSlice,
    add_attn_alpha: GpuSlice,
    add_attn_beta: GpuSlice,
    add_ffn_alpha: GpuSlice,
    add_ffn_beta: GpuSlice,
    qkvg_proj: GpuSlice, // [18432, 8192] BF16 (Q & K RoPE-interleaved)
    o_proj: GpuSlice, // [8192, 8192] BF16
    router_weight: GpuSlice, // [256, 8192] F32
    router_bias: GpuSlice, // [256] F32
    pre_expert_proj: GpuSlice, // [4096, 8192] BF16
    post_expert_proj: GpuSlice, // [8192, 4096] BF16
    experts_gate_up: GpuSlice, // [256, 8192, 4096] BF16 (already [E, 2, 4096, 4096] fused!)
    experts_down: GpuSlice, // [256, 4096, 4096] BF16
};

fn loadZeroCenteredNorm(store: *const st.SafetensorsStore, name: []const u8, dst: GpuSlice, scratch: []u8) !void {
    const info = try store.getRequired(name);
    try store.readTensorFull(info, scratch[0..dst.size]);
    const src_u16: []const u16 = @ptrCast(@alignCast(scratch[0..dst.size]));
    const dst_u16 = dst.asSlice(u16);
    for (0..dst_u16.len) |i| dst_u16[i] = weights.normGainBf16(src_u16[i]);
}

fn loadResidualGate(store: *const st.SafetensorsStore, name: []const u8, alpha_dst: GpuSlice, beta_dst: GpuSlice, scratch: []u8) !void {
    const info = try store.getRequired(name);
    try store.readTensorFull(info, scratch[0..info.nbytes()]);
    const src_u16: []const u16 = @ptrCast(@alignCast(scratch[0..info.nbytes()]));
    const a_out = alpha_dst.asSlice(f32);
    const b_out = beta_dst.asSlice(f32);
    for (0..info.numel()) |i| {
        const c = weights.residualGateCoefficients(src_u16[i]);
        a_out[i] = c.alpha;
        b_out[i] = c.beta;
    }
}

fn loadFullQkvg(store: *const st.SafetensorsStore, layer: usize, dst: GpuSlice, scratch: []u8) !void {
    const H = constants.HIDDEN_SIZE;
    const row_bytes = H * 2;
    const head_dim = constants.HEAD_DIM;
    var name_buf: [128]u8 = undefined;
    const q_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{layer}) catch unreachable);
    const k_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{layer}) catch unreachable);
    const v_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{layer}) catch unreachable);
    const g_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.gate_proj.weight", .{layer}) catch unreachable);

    const out = dst.asBytes();
    const heads_per_chunk = @max(@as(usize, 1), scratch.len / (head_dim * row_bytes));
    const chunk_rows = heads_per_chunk * head_dim;

    // Q [8192, 8192] interleaved -> dst rows [0..8192)
    var done: usize = 0;
    while (done < constants.Q_DIM) {
        const batch = @min(chunk_rows, constants.Q_DIM - done);
        const nb = batch * row_bytes;
        try store.readRows(q_info, done, batch, scratch[0..nb]);
        weights.interleaveRopeRows(scratch[0..nb], out[done * row_bytes .. (done + batch) * row_bytes], batch, row_bytes, head_dim);
        done += batch;
    }
    // K [1024, 8192] interleaved -> dst rows [8192..9216)
    done = 0;
    const k_dst_row = constants.Q_DIM;
    while (done < constants.KV_DIM) {
        const batch = @min(chunk_rows, constants.KV_DIM - done);
        const nb = batch * row_bytes;
        try store.readRows(k_info, done, batch, scratch[0..nb]);
        weights.interleaveRopeRows(scratch[0..nb], out[(k_dst_row + done) * row_bytes .. (k_dst_row + done + batch) * row_bytes], batch, row_bytes, head_dim);
        done += batch;
    }
    // V [1024, 8192] direct -> dst rows [9216..10240)
    const v_dst_off = (constants.Q_DIM + constants.KV_DIM) * row_bytes;
    try store.readTensorFull(v_info, out[v_dst_off .. v_dst_off + constants.KV_DIM * row_bytes]);
    // Gate [8192, 8192] direct -> dst rows [10240..18432)
    const g_dst_off = (constants.Q_DIM + 2 * constants.KV_DIM) * row_bytes;
    try store.readTensorFull(g_info, out[g_dst_off .. g_dst_off + constants.Q_DIM * row_bytes]);
}

// Multi-threaded fast loader for a single full BF16 layer (~24.55 GiB)
const LayerLoadJob = struct {
    kind: enum { dense, gu_chunk, dn_chunk },
    start_e: usize = 0,
    end_e: usize = 0,
};

const LayerLoadShared = struct {
    store: *const st.SafetensorsStore,
    layer_idx: usize,
    lw: *const FullBf16Layer,
    gu_info: st.TensorInfo,
    dn_info: st.TensorInfo,
    jobs: []const LayerLoadJob,
    next: std.atomic.Value(usize),
    has_err: std.atomic.Value(bool),
};

fn layerLoadWorker(shared: *LayerLoadShared) void {
    const alloc = std.heap.c_allocator;
    const bounce = alloc.alloc(u8, 16 * 1024 * 1024) catch {
        shared.has_err.store(true, .release);
        return;
    };
    defer alloc.free(bounce);
    const scratch = alloc.alloc(u8, 16 * 1024 * 1024) catch {
        shared.has_err.store(true, .release);
        return;
    };
    defer alloc.free(scratch);
    st.setThreadBounceBuf(bounce);
    defer st.setThreadBounceBuf(null);

    const store = shared.store;
    const lw = shared.lw;
    const l = shared.layer_idx;
    const gu_exp_bytes: u64 = 2 * constants.MOE_INTERMEDIATE_SIZE * constants.MOE_HIDDEN_SIZE * 2; // 64 MiB
    const dn_exp_bytes: u64 = constants.MOE_HIDDEN_SIZE * constants.MOE_INTERMEDIATE_SIZE * 2; // 32 MiB

    while (!shared.has_err.load(.acquire)) {
        const idx = shared.next.fetchAdd(1, .acq_rel);
        if (idx >= shared.jobs.len) break;
        const job = shared.jobs[idx];

        const res: anyerror!void = switch (job.kind) {
            .dense => blk: {
                var nb: [128]u8 = undefined;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{l}) catch unreachable, lw.input_layernorm, scratch) catch |e| break :blk e;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{l}) catch unreachable, lw.pre_feedforward_layernorm, scratch) catch |e| break :blk e;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{l}) catch unreachable, lw.post_feedforward_layernorm, scratch) catch |e| break :blk e;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.pre_expert_norm.weight", .{l}) catch unreachable, lw.pre_expert_norm, scratch) catch |e| break :blk e;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.experts.post_expert_norm.weight", .{l}) catch unreachable, lw.post_expert_norm, scratch) catch |e| break :blk e;

                loadResidualGate(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_residual_gate.gate", .{l}) catch unreachable, lw.add_attn_alpha, lw.add_attn_beta, scratch) catch |e| break :blk e;
                loadResidualGate(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_feedforward_residual_gate.gate", .{l}) catch unreachable, lw.add_ffn_alpha, lw.add_ffn_beta, scratch) catch |e| break :blk e;

                loadFullQkvg(store, l, lw.qkvg_proj, scratch) catch |e| break :blk e;
                const o_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                store.readTensorFull(o_info, lw.o_proj.asBytes()) catch |e| break :blk e;

                const rw_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{l}) catch unreachable) catch |e| break :blk e;
                store.readTensorFull(rw_info, lw.router_weight.asBytes()) catch |e| break :blk e;
                const rb_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", .{l}) catch unreachable) catch |e| break :blk e;
                store.readTensorFull(rb_info, lw.router_bias.asBytes()) catch |e| break :blk e;

                const pre_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.pre_expert_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                store.readTensorFull(pre_info, lw.pre_expert_proj.asBytes()) catch |e| break :blk e;
                const post_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.post_expert_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                store.readTensorFull(post_info, lw.post_expert_proj.asBytes()) catch |e| break :blk e;
            },
            .gu_chunk => blk: {
                const off: u64 = @as(u64, job.start_e) * gu_exp_bytes;
                const len: usize = @intCast(@as(u64, job.end_e - job.start_e) * gu_exp_bytes);
                const dst_off: usize = @intCast(off);
                store.readTensorRange(shared.gu_info, off, lw.experts_gate_up.asBytes()[dst_off .. dst_off + len]) catch |e| break :blk e;
            },
            .dn_chunk => blk: {
                const off: u64 = @as(u64, job.start_e) * dn_exp_bytes;
                const len: usize = @intCast(@as(u64, job.end_e - job.start_e) * dn_exp_bytes);
                const dst_off: usize = @intCast(off);
                store.readTensorRange(shared.dn_info, off, lw.experts_down.asBytes()[dst_off .. dst_off + len]) catch |e| break :blk e;
            },
        };
        if (res) |_| {} else |_| {
            shared.has_err.store(true, .release);
            return;
        }
    }
}

fn loadFullBf16Layer(
    allocator: Allocator,
    store: *const st.SafetensorsStore,
    layer_idx: usize,
    lw: *const FullBf16Layer,
    num_threads: usize,
) !void {
    var nb: [128]u8 = undefined;
    const gu_info = try store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer_idx}) catch unreachable);
    const dn_info = try store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer_idx}) catch unreachable);

    // 1 dense job + 16 gate_up chunks (16 experts = 1 GiB each) + 16 down chunks (16 experts = 512 MiB each)
    var jobs: [33]LayerLoadJob = undefined;
    jobs[0] = .{ .kind = .dense };
    for (0..16) |c| {
        jobs[1 + c] = .{ .kind = .gu_chunk, .start_e = c * 16, .end_e = (c + 1) * 16 };
        jobs[17 + c] = .{ .kind = .dn_chunk, .start_e = c * 16, .end_e = (c + 1) * 16 };
    }

    var shared = LayerLoadShared{
        .store = store,
        .layer_idx = layer_idx,
        .lw = lw,
        .gu_info = gu_info,
        .dn_info = dn_info,
        .jobs = &jobs,
        .next = std.atomic.Value(usize).init(0),
        .has_err = std.atomic.Value(bool).init(false),
    };

    const n_th = @max(@as(usize, 1), @min(num_threads, 16));
    const threads = try allocator.alloc(std.Thread, n_th);
    defer allocator.free(threads);
    for (0..n_th) |t| {
        threads[t] = try std.Thread.spawn(.{}, layerLoadWorker, .{&shared});
    }
    for (threads) |th| th.join();
    if (shared.has_err.load(.acquire)) return error.LayerLoadFailed;
}

/// Generates true 100% unquantized 816B BF16 reference logits (`MSLG` v1 format)
/// by streaming 1 full-width TP=1 BF16 layer (`24.55 GiB`) at a time through Metal 4.1
/// on a single Mac Studio (`bottom`), using ~28 GiB total RAM!
pub fn runLogitsStreamBf16(allocator: Allocator, cfg: Bf16StreamConfig) !void {
    const t_all0 = nowNs();

    // 1. Tokenize corpus identically to `runLogits`
    const corpus_bytes = try readEntireFile(allocator, cfg.corpus_path);
    defer allocator.free(corpus_bytes);

    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.tokenizer_dir});
    defer allocator.free(tok_path);
    var tok = try tokenizer_mod.Tokenizer.initFromFile(allocator, tok_path);
    defer tok.deinit();
    const tokens = try tok.encode(corpus_bytes, allocator);
    defer allocator.free(tokens);
    tiger.assertAlways(tokens.len > 0, "corpus produced 0 tokens");

    const T: usize = tokens.len;
    const T_u32: u32 = @intCast(T);
    const n_eval = @min(cfg.num_eval, T);
    const eval_pos = try allocator.alloc(usize, n_eval);
    defer allocator.free(eval_pos);
    const eval_pos_u32 = try allocator.alloc(u32, n_eval);
    defer allocator.free(eval_pos_u32);
    for (0..n_eval) |i| {
        const p = if (n_eval == 1) T - 1 else (i * (T - 1)) / (n_eval - 1);
        eval_pos[i] = p;
        eval_pos_u32[i] = @intCast(p);
    }

    std.debug.print(
        "[logits-stream-bf16] Corpus: {d} tokens, {d} eval positions, {d} full BF16 layers (TP=1 on bottom)\n",
        .{ T, n_eval, cfg.num_layers },
    );

    // 2. Open full BF16 safetensors store
    var store = try st.SafetensorsStore.openDir(allocator, cfg.bf16_dir);
    defer store.deinit();

    // 3. Initialize Metal 4.1 context + KernelSet
    var ctx = try metal.Context.init(cfg.metallib_path);
    defer ctx.deinit();
    var ks = try kernels_mod.KernelSet.init(&ctx);
    defer ks.deinit();

    const H = constants.HIDDEN_SIZE; // 8192
    const MH = constants.MOE_HIDDEN_SIZE; // 4096
    const MI = constants.MOE_INTERMEDIATE_SIZE; // 4096 (full TP=1!)
    const QKVG = constants.QKVG_DIM; // 18432 (full TP=1!)
    const QDIM = constants.Q_DIM; // 8192 (full TP=1!)
    const HK = constants.NUM_KV_HEADS; // 16 (full TP=1!)
    const HQ = constants.NUM_Q_HEADS; // 128 (full TP=1!)
    const E = constants.NUM_EXPERTS; // 256
    const KTOP = constants.TOP_K; // 8

    // 4. Allocate ONE reusable 1-layer BF16 weight arena (~24.55 GiB in 2 x 16 GiB slabs)
    //    AND ONE activation arena (~1.5 GiB)
    var w_plan = arena_mod.BudgetPlan.init(18 * 1024 * 1024 * 1024);
    w_plan.reserveDefault(H * 2); // input_layernorm
    w_plan.reserveDefault(H * 2); // pre_ffn
    w_plan.reserveDefault(H * 2); // post_ffn
    w_plan.reserveDefault(MH * 2); // pre_exp_norm
    w_plan.reserveDefault(MH * 2); // post_exp_norm
    w_plan.reserveDefault(H * 4); // attn_alpha
    w_plan.reserveDefault(H * 4); // attn_beta
    w_plan.reserveDefault(H * 4); // ffn_alpha
    w_plan.reserveDefault(H * 4); // ffn_beta
    w_plan.reserveDefault(QKVG * H * 2); // qkvg_proj (302 MiB)
    w_plan.reserveDefault(H * QDIM * 2); // o_proj (134 MiB)
    w_plan.reserveDefault(E * H * 4); // router_weight (8 MiB)
    w_plan.reserveDefault(E * 4); // router_bias
    w_plan.reserveDefault(MH * H * 2); // pre_expert_proj (67 MiB)
    w_plan.reserveDefault(H * MH * 2); // post_expert_proj (67 MiB)
    w_plan.reserveDefault(E * 2 * MI * MH * 2); // experts_gate_up (16 GiB)
    w_plan.reserveDefault(E * MH * MI * 2); // experts_down (8 GiB)

    var w_arena = try GpuArena.initFromPlan(&ctx, &w_plan);
    defer w_arena.deinit(&ctx);

    const lw = FullBf16Layer{
        .input_layernorm = w_arena.allocDefault(H * 2),
        .pre_feedforward_layernorm = w_arena.allocDefault(H * 2),
        .post_feedforward_layernorm = w_arena.allocDefault(H * 2),
        .pre_expert_norm = w_arena.allocDefault(MH * 2),
        .post_expert_norm = w_arena.allocDefault(MH * 2),
        .add_attn_alpha = w_arena.allocDefault(H * 4),
        .add_attn_beta = w_arena.allocDefault(H * 4),
        .add_ffn_alpha = w_arena.allocDefault(H * 4),
        .add_ffn_beta = w_arena.allocDefault(H * 4),
        .qkvg_proj = w_arena.allocDefault(QKVG * H * 2),
        .o_proj = w_arena.allocDefault(H * QDIM * 2),
        .router_weight = w_arena.allocDefault(E * H * 4),
        .router_bias = w_arena.allocDefault(E * 4),
        .pre_expert_proj = w_arena.allocDefault(MH * H * 2),
        .post_expert_proj = w_arena.allocDefault(H * MH * 2),
        .experts_gate_up = w_arena.allocDefault(E * 2 * MI * MH * 2),
        .experts_down = w_arena.allocDefault(E * MH * MI * 2),
    };

    // Process tokens in chunks of B_CHUNK = 1024 for attention & MoE to keep activation scratch ~600 MiB!
    const B_CHUNK: usize = @min(T, 1024);
    var a_plan = arena_mod.BudgetPlan.init(16 * 1024 * 1024 * 1024);
    a_plan.reserveDefault(T * H * 4); // h_a [T, 8192] F32
    a_plan.reserveDefault(T * H * 4); // h_b [T, 8192] F32
    a_plan.reserveDefault(B_CHUNK * H * 2); // norm_buf
    a_plan.reserveDefault(B_CHUNK * QKVG * 2); // qkvg_buf
    a_plan.reserveDefault(B_CHUNK * QDIM * 2); // q_buf
    a_plan.reserveDefault(B_CHUNK * QDIM * 2); // attn_out
    a_plan.reserveDefault(B_CHUNK * H * 2); // branch_buf
    a_plan.reserveDefault(HK * T * constants.HEAD_DIM * 2); // kv_k (full T)
    a_plan.reserveDefault(HK * T * constants.HEAD_DIM * 2); // kv_v (full T)
    a_plan.reserveDefault(B_CHUNK * E * 4); // router_logits
    a_plan.reserveDefault(B_CHUNK * KTOP * 4); // expert_inds
    a_plan.reserveDefault(B_CHUNK * KTOP * 4); // expert_weights
    a_plan.reserveDefault((E + 1 + E) * 4); // expert_offsets
    a_plan.reserveDefault(B_CHUNK * KTOP * 4); // sorted_routes
    a_plan.reserveDefault(B_CHUNK * MH * 2); // moe_pre_raw
    a_plan.reserveDefault(B_CHUNK * MH * 2); // moe_pre_norm
    a_plan.reserveDefault(B_CHUNK * KTOP * MI * 2); // moe_mid [B_CHUNK, 8, 4096] BF16 (64 MiB)
    a_plan.reserveDefault(B_CHUNK * KTOP * MH * 2); // moe_down [B_CHUNK, 8, 4096] BF16 (64 MiB)
    a_plan.reserveDefault(B_CHUNK * MH * 2); // moe_combined
    a_plan.reserveDefault(n_eval * H * 2); // eval_hidden [n_eval, 8192] BF16
    a_plan.reserveDefault(n_eval * constants.VOCAB_SIZE * 4); // eval_logits [n_eval, 202048] F32
    a_plan.reserveDefault(64); // dummy_zero

    var a_arena = try GpuArena.initFromPlan(&ctx, &a_plan);
    defer a_arena.deinit(&ctx);

    var h_cur = a_arena.allocDefault(T * H * 4);
    var h_alt = a_arena.allocDefault(T * H * 4);
    const norm_buf = a_arena.allocDefault(B_CHUNK * H * 2);
    const qkvg_buf = a_arena.allocDefault(B_CHUNK * QKVG * 2);
    const q_buf = a_arena.allocDefault(B_CHUNK * QDIM * 2);
    const attn_out = a_arena.allocDefault(B_CHUNK * QDIM * 2);
    const branch_buf = a_arena.allocDefault(B_CHUNK * H * 2);
    const kv_k = a_arena.allocDefault(HK * T * constants.HEAD_DIM * 2);
    const kv_v = a_arena.allocDefault(HK * T * constants.HEAD_DIM * 2);
    const router_logits = a_arena.allocDefault(B_CHUNK * E * 4);
    const expert_inds = a_arena.allocDefault(B_CHUNK * KTOP * 4);
    const expert_weights = a_arena.allocDefault(B_CHUNK * KTOP * 4);
    const expert_offsets = a_arena.allocDefault((E + 1 + E) * 4);
    const sorted_routes = a_arena.allocDefault(B_CHUNK * KTOP * 4);
    const moe_pre_raw = a_arena.allocDefault(B_CHUNK * MH * 2);
    const moe_pre_norm = a_arena.allocDefault(B_CHUNK * MH * 2);
    const moe_mid = a_arena.allocDefault(B_CHUNK * KTOP * MI * 2);
    const moe_down = a_arena.allocDefault(B_CHUNK * KTOP * MH * 2);
    const moe_combined = a_arena.allocDefault(B_CHUNK * MH * 2);
    const eval_hidden = a_arena.allocDefault(n_eval * H * 2);
    const eval_logits = a_arena.allocDefault(n_eval * constants.VOCAB_SIZE * 4);
    const dummy_zero = a_arena.allocDefault(64);
    @memset(dummy_zero.asBytes(), 0);

    try w_arena.commit(&ctx);
    try a_arena.commit(&ctx);

    // 5. Initial Embedding: run the EXACT `embed_tokens_norm` GPU kernel using `lw.experts_down` (8 GiB)
    //    as temporary storage for `embed_tokens` (3.31 GiB)!
    {
        const emb_info = try store.getRequired("model.language_model.embed_tokens.weight");
        const emb_bytes = emb_info.nbytes();
        tiger.assertAlways(emb_bytes <= lw.experts_down.size, "embed_tokens fits in experts_down scratch");
        try store.readTensorFull(emb_info, lw.experts_down.asBytes()[0..emb_bytes]);

        tiger.assertAlways(T * 4 <= router_logits.size, "token_ids fits in router_logits scratch");
        @memcpy(router_logits.asSlice(u32)[0..T], tokens);

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchEmbedTokensNorm(
            &ctx,
            router_logits.gpu_addr,
            lw.experts_down.gpu_addr,
            dummy_zero.gpu_addr,
            h_cur.gpu_addr,
            norm_buf.gpu_addr,
            .{ .B = T_u32, .D = @intCast(H), .do_pre_norm = 0 },
        );
        ctx.encEnd();
        try ctx.submitAndWaitFast();
    }

    // 6. Stream all 62 full-width TP=1 BF16 layers!
    const gate_col_off: u32 = @intCast((HQ + 2 * HK) * constants.HEAD_DIM); // 10240
    for (0..cfg.num_layers) |l| {
        const t_l0 = nowNs();
        try loadFullBf16Layer(allocator, &store, l, &lw, cfg.num_threads);
        const t_load = nowNs();

        const is_full = constants.isFullAttentionLayer(l);
        const is_sliding_u32: u32 = if (is_full) 0 else 1;
        const use_rope_u32: u32 = is_sliding_u32;

        // Run all T tokens through Layer `l` in chunks of B_CHUNK
        var pos: usize = 0;
        while (pos < T) {
            const B = @min(B_CHUNK, T - pos);
            const B_u32: u32 = @intCast(B);
            const pos_u32: u32 = @intCast(pos);
            const h_byte_off: u64 = @as(u64, pos) * H * 4;

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();

            // Pre-Attention RMSNorm: h_cur[pos..pos+B] F32 -> norm_buf BF16
            ks.dispatchRmsNormF32ToBf16(&ctx, h_cur.gpu_addr + h_byte_off, lw.input_layernorm.gpu_addr, norm_buf.gpu_addr, B_u32, @intCast(H), constants.RMS_NORM_EPS);
            ctx.barrier();

            // QKVG projection: [B, 8192] x [18432, 8192]^T -> [B, 18432]
            ks.dispatchGemmBf16NaxV2(&ctx, norm_buf.gpu_addr, lw.qkvg_proj.gpu_addr, qkvg_buf.gpu_addr, B_u32, @intCast(QKVG), @intCast(H));
            ctx.barrier();

            // QK-Norm + RoPE + KV store (full HQ=128, HK=16, kv_capacity=T, BF16 KV!)
            ks.dispatchQkNormRopeKvStore(
                &ctx,
                qkvg_buf.gpu_addr,
                q_buf.gpu_addr,
                kv_k.gpu_addr,
                kv_v.gpu_addr,
                dummy_zero.gpu_addr,
                dummy_zero.gpu_addr,
                .{
                    .B = B_u32,
                    .HQ = @intCast(HQ),
                    .HK = @intCast(HK),
                    .pos_offset = pos_u32,
                    .kv_capacity = T_u32,
                    .use_rope = use_rope_u32,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = 0, // BF16 lossless
                },
            );
            ctx.barrier();

            // FlashPrefill GQA + Gate (full HQ=128, HK=16)
            ks.dispatchFlashPrefillGqaGateV2(
                &ctx,
                q_buf.gpu_addr,
                kv_k.gpu_addr,
                kv_v.gpu_addr,
                dummy_zero.gpu_addr,
                dummy_zero.gpu_addr,
                qkvg_buf.gpu_addr,
                attn_out.gpu_addr,
                .{
                    .B = B_u32,
                    .HQ = @intCast(HQ),
                    .HK = @intCast(HK),
                    .pos_offset = pos_u32,
                    .kv_capacity = T_u32,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = 0,
                    .gate_row_stride = @intCast(QKVG),
                    .gate_col_offset = gate_col_off,
                },
            );
            ctx.barrier();

            // O projection: [B, 8192] x [8192, 8192]^T -> branch_buf [B, 8192]
            ks.dispatchGemmBf16NaxV2(&ctx, attn_out.gpu_addr, lw.o_proj.gpu_addr, branch_buf.gpu_addr, B_u32, @intCast(H), @intCast(QDIM));
            ctx.barrier();

            // Post-Attention Residual Gate + Pre-FFN RMSNorm -> h_alt, norm_buf
            ks.dispatchNormAddNorm(
                &ctx,
                branch_buf.gpu_addr,
                h_cur.gpu_addr + h_byte_off,
                lw.add_attn_alpha.gpu_addr,
                lw.add_attn_beta.gpu_addr,
                dummy_zero.gpu_addr,
                lw.pre_feedforward_layernorm.gpu_addr,
                h_alt.gpu_addr + h_byte_off,
                norm_buf.gpu_addr,
                .{ .B = B_u32, .D = @intCast(H), .flags = 2 },
            );
            ctx.barrier();

            // Router + Pre-Expert Projection
            ks.dispatchRouterGemvF32(&ctx, norm_buf.gpu_addr, lw.router_weight.gpu_addr, router_logits.gpu_addr, B_u32, @intCast(E), @intCast(H));
            ks.dispatchGemmBf16NaxV2(&ctx, norm_buf.gpu_addr, lw.pre_expert_proj.gpu_addr, moe_pre_raw.gpu_addr, B_u32, @intCast(MH), @intCast(H));
            ctx.barrier();

            // Expert Routing + Pre-Expert Norm
            ks.dispatchExpertRouting(&ctx, router_logits.gpu_addr, lw.router_bias.gpu_addr, expert_inds.gpu_addr, expert_weights.gpu_addr, .{ .B = B_u32 });
            ks.dispatchRmsNormBf16(&ctx, moe_pre_raw.gpu_addr, lw.pre_expert_norm.gpu_addr, moe_pre_norm.gpu_addr, B_u32, @intCast(MH), constants.RMS_NORM_EPS);
            ctx.barrier();

            // Full-Width TP=1 BF16 MoE (256 experts, N=4096, K=4096!)
            ks.dispatchMoeBuildBuckets(&ctx, expert_inds.gpu_addr, expert_offsets.gpu_addr, sorted_routes.gpu_addr, B_u32 * @as(u32, KTOP), @intCast(E));
            ctx.barrier();

            const gu_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = @intCast(MI), .K = @intCast(MH) };
            const dn_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = @intCast(MH), .K = @intCast(MI) };
            ks.dispatchMoePrefillGateUpSwigluBf16Fused(&ctx, moe_pre_norm.gpu_addr, expert_offsets.gpu_addr, sorted_routes.gpu_addr, lw.experts_gate_up.gpu_addr, moe_mid.gpu_addr, null, gu_p);
            ctx.barrier();
            ks.dispatchMoePrefillDownBf16(&ctx, moe_mid.gpu_addr, expert_offsets.gpu_addr, sorted_routes.gpu_addr, lw.experts_down.gpu_addr, moe_down.gpu_addr, dn_p);
            ctx.barrier();

            // Post-Expert Norm + Weighted Combine + Post-Expert Projection
            ks.dispatchPostExpertNormCombine(&ctx, moe_down.gpu_addr, expert_weights.gpu_addr, lw.post_expert_norm.gpu_addr, moe_combined.gpu_addr, .{ .B = B_u32 });
            ctx.barrier();
            ks.dispatchGemmBf16NaxV2(&ctx, moe_combined.gpu_addr, lw.post_expert_proj.gpu_addr, branch_buf.gpu_addr, B_u32, @intCast(H), @intCast(MH));
            ctx.barrier();

            // Post-FFN Norm + Residual Gate -> write back into h_cur[pos..pos+B]!
            ks.dispatchNormAddNorm(
                &ctx,
                branch_buf.gpu_addr,
                h_alt.gpu_addr + h_byte_off,
                lw.add_ffn_alpha.gpu_addr,
                lw.add_ffn_beta.gpu_addr,
                lw.post_feedforward_layernorm.gpu_addr,
                dummy_zero.gpu_addr,
                h_cur.gpu_addr + h_byte_off,
                norm_buf.gpu_addr,
                .{ .B = B_u32, .D = @intCast(H), .flags = 1 },
            );

            ctx.encEnd();
            try ctx.submitAndWaitFast();
            pos += B;
        }

        const t_end = nowNs();
        std.debug.print(
            "[logits-stream-bf16] Layer {d:0>2}/{d:0>2} DONE: load={d:.2}s compute={d:.2}s | elapsed={d:.1}s\n",
            .{
                l,
                cfg.num_layers - 1,
                @as(f64, @floatFromInt(t_load - t_l0)) / 1e9,
                @as(f64, @floatFromInt(t_end - t_load)) / 1e9,
                @as(f64, @floatFromInt(t_end - t_all0)) / 1e9,
            },
        );
    }

    // 7. Final RMSNorm + Full BF16 LM Head on the `n_eval` selected positions
    {
        const norm_info = try store.getRequired("model.language_model.norm.weight");
        try store.readTensorFull(norm_info, lw.input_layernorm.asBytes());

        // Gather `eval_pos` rows of h_cur (F32) into h_alt[0..n_eval]
        const h_all = h_cur.asConstSlice(f32);
        const h_sel = h_alt.asSlice(f32);
        for (eval_pos, 0..) |p, idx| {
            @memcpy(h_sel[idx * H .. (idx + 1) * H], h_all[p * H .. (p + 1) * H]);
        }

        // Load full lm_head [202048, 8192] BF16 (3.31 GiB) into `lw.experts_down` (8 GiB reusable buffer!)
        const lm_info = try store.getRequired("lm_head.weight");
        tiger.assertAlways(lm_info.nbytes() <= lw.experts_down.size, "lm_head fits in experts_down scratch");
        try store.readTensorFull(lm_info, lw.experts_down.asBytes()[0..lm_info.nbytes()]);

        ks.rotateArgTable();
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchRmsNormF32ToBf16(&ctx, h_alt.gpu_addr, lw.input_layernorm.gpu_addr, eval_hidden.gpu_addr, @intCast(n_eval), @intCast(H), constants.RMS_NORM_EPS);
        ctx.barrier();
        const lm_p = kernels_mod.LmHeadParams{
            .M = @intCast(n_eval),
            .V_local = @intCast(constants.VOCAB_SIZE),
            .K = @intCast(H),
            .group_size = 0,
            .output_multiplier = constants.OUTPUT_MULTIPLIER,
            .softcap = constants.FINAL_LOGIT_SOFTCAP,
        };
        ks.dispatchLmHeadBf16Nax(&ctx, eval_hidden.gpu_addr, lw.experts_down.gpu_addr, eval_logits.gpu_addr, lm_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();
    }

    // 8. Write MSLG v1 output file
    const out_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{cfg.out_path}, 0);
    defer allocator.free(out_z);
    const f = fopen(out_z.ptr, "wb") orelse return error.FileOpenFailed;
    defer _ = fclose(f);

    const hdr = MslgHeader{
        .num_tokens = T_u32,
        .num_eval = @intCast(n_eval),
    };
    try writeAllFile(f, std.mem.asBytes(&hdr));
    try writeAllFile(f, std.mem.sliceAsBytes(tokens));
    try writeAllFile(f, std.mem.sliceAsBytes(eval_pos_u32));
    try writeAllFile(f, std.mem.sliceAsBytes(eval_logits.asConstSlice(f32)[0 .. n_eval * constants.VOCAB_SIZE]));

    std.debug.print(
        "[logits-stream-bf16] Wrote {d} positions ({d} total tokens, vocab={d}) to {s} in {d:.1}s!\n",
        .{ n_eval, T, constants.VOCAB_SIZE, cfg.out_path, @as(f64, @floatFromInt(nowNs() - t_all0)) / 1e9 },
    );
}
