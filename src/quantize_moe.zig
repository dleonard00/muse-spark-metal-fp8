const std = @import("std");
const metal = @import("metal.zig");
const constants = @import("constants.zig");
const st = @import("safetensors.zig");
const weights = @import("weights.zig");
const tiger = @import("tiger.zig");

const Allocator = std.mem.Allocator;

// POSIX / Darwin C ABI for F_NOCACHE direct disk I/O + raw TCP streaming over TB5
extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn pwrite(fd: c_int, buf: *const anyopaque, nbyte: usize, offset: i64) isize;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
extern "c" fn mkdir(path: [*:0]const u8, mode: u16) c_int;
extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn __error() *c_int;
extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
extern "c" fn connect(fd: c_int, addr: *const SockAddrIn, addrlen: u32) c_int;
extern "c" fn send(fd: c_int, buf: *const anyopaque, len: usize, flags: c_int) isize;
extern "c" fn recv(fd: c_int, buf: *anyopaque, len: usize, flags: c_int) isize;
extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;

const Timespec = extern struct { tv_sec: i64, tv_nsec: i64 };
extern "c" fn clock_gettime(clk_id: i32, tp: *Timespec) i32;
const CLOCK_MONOTONIC: i32 = 6;

const O_RDONLY: c_int = 0;
const O_WRONLY: c_int = 1;
const O_CREAT: c_int = 0x0200;
const O_TRUNC: c_int = 0x0400;
const F_NOCACHE: c_int = 48;
const SEEK_END: c_int = 2;
const EINTR: c_int = 4;
const AF_INET: c_int = 2;
const SOCK_STREAM: c_int = 1;
const SOL_SOCKET: c_int = 0xFFFF;
const IPPROTO_TCP: c_int = 6;
const TCP_NODELAY: c_int = 1;
const SO_SNDBUF: c_int = 0x1001;

const SockAddrIn = extern struct {
    sin_len: u8 = @sizeOf(SockAddrIn),
    sin_family: u8 = AF_INET,
    sin_port: u16 = 0,
    sin_addr: u32 = 0,
    sin_zero: [8]u8 = @splat(0),
};

// ============================================================================
// Exact FP8-g32-MSE Per-Layer Safetensors Layout (6,845,105,152 B / layer / rank)
// ============================================================================

pub const HEADER_TOTAL_BYTES: usize = 512;
pub const HEADER_JSON_BYTES: usize = HEADER_TOTAL_BYTES - 8; // 504

pub const E_NUM: usize = constants.NUM_EXPERTS; // 256
pub const I_HALF: usize = constants.MOE_INTERMEDIATE_SIZE / 2; // 2048
pub const H_MOE: usize = constants.MOE_HIDDEN_SIZE; // 4096
pub const G_SIZE: usize = constants.FP8_G32_GROUP_SIZE; // 32

pub const GU_U8_BYTES: u64 = @as(u64, E_NUM) * 2 * I_HALF * H_MOE; // 4,294,967,296
pub const GU_SC_BYTES: u64 = @as(u64, E_NUM) * I_HALF * (H_MOE / G_SIZE) * 4; // 268,435,456 (half2 = 4B)
pub const DN_U8_BYTES: u64 = @as(u64, E_NUM) * H_MOE * I_HALF; // 2,147,483,648
pub const DN_SC_BYTES: u64 = @as(u64, E_NUM) * H_MOE * (I_HALF / G_SIZE) * 2; // 134,217,728 (half = 2B)

pub const GU_U8_OFF: u64 = 0;
pub const GU_SC_OFF: u64 = GU_U8_OFF + GU_U8_BYTES;
pub const DN_U8_OFF: u64 = GU_SC_OFF + GU_SC_BYTES;
pub const DN_SC_OFF: u64 = DN_U8_OFF + DN_U8_BYTES;
pub const PAYLOAD_TOTAL_BYTES: u64 = DN_SC_OFF + DN_SC_BYTES; // 6,845,104,128
pub const LAYER_FILE_BYTES: u64 = HEADER_TOTAL_BYTES + PAYLOAD_TOTAL_BYTES; // 6,845,104,640

const MAX_PWRITE_CHUNK: usize = 256 * 1024 * 1024;
const E_CHUNK: usize = 64; // 4 chunks per 256-expert layer -> ~6.13 GiB GPU staging total!

pub const QuantizeGateUpParams = extern struct {
    E_chunk: u32,
    I_half: u32,
    H: u32,
    _pad: u32 = 0,
};

pub const QuantizeDownParams = extern struct {
    E_chunk: u32,
    H: u32,
    I_half: u32,
    _pad: u32 = 0,
};

fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

pub fn buildLayerHeader() [HEADER_TOTAL_BYTES]u8 {
    var out: [HEADER_TOTAL_BYTES]u8 = @splat(' ');
    std.mem.writeInt(u64, out[0..8], HEADER_JSON_BYTES, .little);
    const json = std.fmt.bufPrint(
        out[8..],
        "{{\"__metadata__\":{{\"format\":\"fp8_g32_mse\",\"group_size\":\"32\",\"scale_bias\":\"65536\"}}," ++
            "\"gate_up_u8\":{{\"dtype\":\"F8_E4M3\",\"shape\":[256,2,2048,4096],\"data_offsets\":[{d},{d}]}}," ++
            "\"gate_up_scale\":{{\"dtype\":\"F16\",\"shape\":[256,2048,128,2],\"data_offsets\":[{d},{d}]}}," ++
            "\"down_u8\":{{\"dtype\":\"F8_E4M3\",\"shape\":[256,4096,2048],\"data_offsets\":[{d},{d}]}}," ++
            "\"down_scale\":{{\"dtype\":\"F16\",\"shape\":[256,4096,64],\"data_offsets\":[{d},{d}]}}}}",
        .{
            GU_U8_OFF, GU_SC_OFF,
            GU_SC_OFF, DN_U8_OFF,
            DN_U8_OFF, DN_SC_OFF,
            DN_SC_OFF, PAYLOAD_TOTAL_BYTES,
        },
    ) catch unreachable;
    tiger.assertAlways(json.len <= HEADER_JSON_BYTES, "FP8-g32 safetensors header exceeds 504 bytes");
    return out;
}

fn pwriteAll(fd: c_int, data: []const u8, file_offset: u64) !void {
    var done: usize = 0;
    while (done < data.len) {
        const want = @min(data.len - done, MAX_PWRITE_CHUNK);
        const off: i64 = @intCast(file_offset + done);
        const rc = pwrite(fd, data.ptr + done, want, off);
        if (rc < 0) {
            if (__error().* == EINTR) continue;
            return error.IoWriteFailed;
        }
        if (rc == 0) return error.IoWriteFailed;
        done += @intCast(rc);
    }
}

fn sendAll(fd: c_int, data: []const u8) !void {
    var done: usize = 0;
    while (done < data.len) {
        const want = @min(data.len - done, 64 * 1024 * 1024);
        const rc = send(fd, data.ptr + done, want, 0);
        if (rc < 0) {
            if (__error().* == EINTR) continue;
            return error.NetworkSendFailed;
        }
        if (rc == 0) return error.NetworkClosed;
        done += @intCast(rc);
    }
}

fn recvAll(fd: c_int, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const rc = recv(fd, dst.ptr + done, dst.len - done, 0);
        if (rc < 0) {
            if (__error().* == EINTR) continue;
            return error.NetworkRecvFailed;
        }
        if (rc == 0) return error.NetworkClosed;
        done += @intCast(rc);
    }
}

fn connectTcp(ip_z: [*:0]const u8, port: u16) !c_int {
    const fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = close(fd);

    const one: c_int = 1;
    _ = setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, @sizeOf(c_int));
    const sndbuf: c_int = 16 * 1024 * 1024;
    _ = setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, @sizeOf(c_int));

    var sa = SockAddrIn{
        .sin_port = std.mem.nativeToBig(u16, port),
    };
    if (inet_pton(AF_INET, ip_z, &sa.sin_addr) != 1) return error.InvalidIpAddress;
    if (connect(fd, &sa, @sizeOf(SockAddrIn)) != 0) return error.ConnectFailed;
    return fd;
}

fn sendChunkPacket(fd: c_int, file_offset: u64, payload: []const u8) !void {
    var hdr: [16]u8 = undefined;
    std.mem.writeInt(u64, hdr[0..8], file_offset, .little);
    std.mem.writeInt(u64, hdr[8..16], payload.len, .little);
    try sendAll(fd, &hdr);
    if (payload.len > 0) {
        try sendAll(fd, payload);
    }
}

fn sendEofPacket(fd: c_int) !void {
    var hdr: [16]u8 = undefined;
    std.mem.writeInt(u64, hdr[0..8], 0xFFFF_FFFF_FFFF_FFFF, .little);
    std.mem.writeInt(u64, hdr[8..16], 0, .little);
    try sendAll(fd, &hdr);
    var ack: [4]u8 = undefined;
    try recvAll(fd, &ack);
    if (!std.mem.eql(u8, &ack, "OKAY")) return error.RemoteAckFailed;
}

fn fileHasExactSize(path_z: [*:0]const u8, expected: u64) bool {
    const fd = open(path_z, O_RDONLY);
    if (fd < 0) return false;
    defer _ = close(fd);
    const sz = lseek(fd, 0, SEEK_END);
    return sz >= 0 and @as(u64, @intCast(sz)) == expected;
}

const RemoteSender = struct {
    fd: c_int = -1,
    active: bool = false,

    fn beginLayer(ip_z: [*:0]const u8, port: u16, layer: usize) !RemoteSender {
        const fd = try connectTcp(ip_z, port);
        errdefer _ = close(fd);

        var init_hdr: [16]u8 = undefined;
        @memcpy(init_hdr[0..4], "FP8L");
        std.mem.writeInt(u32, init_hdr[4..8], @intCast(layer), .little);
        std.mem.writeInt(u64, init_hdr[8..16], LAYER_FILE_BYTES, .little);
        try sendAll(fd, &init_hdr);

        var resp: [4]u8 = undefined;
        try recvAll(fd, &resp);
        if (std.mem.eql(u8, &resp, "SKIP")) {
            _ = close(fd);
            return .{ .fd = -1, .active = false };
        }
        if (!std.mem.eql(u8, &resp, "SEND")) {
            return error.RemoteHandshakeFailed;
        }
        return .{ .fd = fd, .active = true };
    }

    fn finish(self: *RemoteSender) !void {
        if (!self.active) return;
        defer {
            _ = close(self.fd);
            self.fd = -1;
            self.active = false;
        }
        try sendEofPacket(self.fd);
    }

    fn abort(self: *RemoteSender) void {
        if (self.fd >= 0) {
            _ = close(self.fd);
            self.fd = -1;
        }
        self.active = false;
    }
};

// Parallel local disk write + remote TB5 TCP stream for one quantized chunk!
const StreamJob = struct {
    remote_fd: c_int,
    u8_off: u64,
    u8_data: []const u8,
    sc_off: u64,
    sc_data: []const u8,
    err: ?anyerror = null,

    fn run(self: *StreamJob) void {
        sendChunkPacket(self.remote_fd, self.u8_off, self.u8_data) catch |e| {
            self.err = e;
            return;
        };
        sendChunkPacket(self.remote_fd, self.sc_off, self.sc_data) catch |e| {
            self.err = e;
            return;
        };
    }
};

pub const QuantizeConfig = struct {
    bf16_dir: []const u8 = constants.DEFAULT_BF16_DIR,
    out_dir: []const u8 = constants.DEFAULT_FP8_OVERLAY_DIR,
    metallib_path: [:0]const u8,
    remote_ip: ?[:0]const u8 = null,
    remote_port: u16 = 52669,
    start_layer: usize = 1,
    end_layer: usize = 60,
    resume_existing: bool = true,
};

/// Quantizes `layers.{start_layer..end_layer}` routed MoE experts from unquantized BF16
/// directly to pre-sharded TP=2 `FP8-g32-MSE` (`layer-XX.safetensors`) on the M5 Ultra GPU,
/// writing Rank 0 locally with `F_NOCACHE` and streaming Rank 1 concurrently over TB5 TCP.
pub fn runQuantizeFp8Moe(allocator: Allocator, cfg: QuantizeConfig) !void {
    tiger.assertAlways(cfg.start_layer >= 1 and cfg.end_layer <= 60 and cfg.start_layer <= cfg.end_layer, "quantize-fp8-moe layer range must be within 1..60");

    // Ensure output directory exists
    const out_dir_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{cfg.out_dir}, 0);
    defer allocator.free(out_dir_z);
    _ = mkdir(out_dir_z.ptr, 0o755);

    std.debug.print("[quantize-fp8-moe] Opening BF16 checkpoint: {s}\n", .{cfg.bf16_dir});
    var store = try st.SafetensorsStore.openDir(allocator, cfg.bf16_dir);
    defer store.deinit();
    std.debug.print("[quantize-fp8-moe] Indexed {d} tensors across {d} shards.\n", .{ store.tensorCount(), store.shardCount() });

    // Initialize Metal 4.1 context + quantize pipelines
    var ctx = try metal.Context.init(cfg.metallib_path);
    defer ctx.deinit();

    const p_gu = try ctx.pipeline("quantize_gate_up_bf16_to_fp8_g32_mse");
    defer p_gu.deinit();
    const p_dn = try ctx.pipeline("quantize_down_bf16_to_fp8_g32_mse");
    defer p_dn.deinit();
    const at = try ctx.argTable(8);
    defer at.deinit();

    // Allocate reusable staging buffers (~6.13 GiB total, resident once!)
    const src_gu_bytes: usize = E_CHUNK * 4 * I_HALF * H_MOE * 2; // 4 GiB (also covers down_proj = 2 GiB!)
    const r_gu_u8_bytes: usize = E_CHUNK * 2 * I_HALF * H_MOE; // 1 GiB (also covers down_u8 = 512 MiB!)
    const r_gu_sc_bytes: usize = E_CHUNK * I_HALF * (H_MOE / G_SIZE) * 4; // 64 MiB (also covers down_sc = 32 MiB!)

    const src_buf = try ctx.allocBuf(src_gu_bytes);
    defer ctx.freeBuf(src_buf);
    const r0_u8_buf = try ctx.allocBuf(r_gu_u8_bytes);
    defer ctx.freeBuf(r0_u8_buf);
    const r0_sc_buf = try ctx.allocBuf(r_gu_sc_bytes);
    defer ctx.freeBuf(r0_sc_buf);
    const r1_u8_buf = try ctx.allocBuf(r_gu_u8_bytes);
    defer ctx.freeBuf(r1_u8_buf);
    const r1_sc_buf = try ctx.allocBuf(r_gu_sc_bytes);
    defer ctx.freeBuf(r1_sc_buf);
    try ctx.commitResidency();

    // 64 MiB CPU bounce buffer for F_NOCACHE pread -> Metal buffer copy
    const bounce = try allocator.alloc(u8, 64 * 1024 * 1024);
    defer allocator.free(bounce);
    st.setThreadBounceBuf(bounce);
    defer st.setThreadBounceBuf(null);

    const header_bytes = buildLayerHeader();
    const t_all0 = nowNs();
    var processed_layers: usize = 0;

    for (cfg.start_layer..cfg.end_layer + 1) |layer| {
        const final_path = try std.fmt.allocPrintSentinel(allocator, "{s}/layer-{d:0>2}.safetensors", .{ cfg.out_dir, layer }, 0);
        defer allocator.free(final_path);
        const tmp_path = try std.fmt.allocPrintSentinel(allocator, "{s}/layer-{d:0>2}.safetensors.tmp", .{ cfg.out_dir, layer }, 0);
        defer allocator.free(tmp_path);

        const local_done = cfg.resume_existing and fileHasExactSize(final_path.ptr, LAYER_FILE_BYTES);

        var remote = RemoteSender{};
        if (cfg.remote_ip) |rip| {
            remote = try RemoteSender.beginLayer(rip.ptr, cfg.remote_port, layer);
        }
        errdefer remote.abort();

        if (local_done and !remote.active) {
            std.debug.print("[quantize-fp8-moe] Layer {d:0>2}: already complete (local + remote), skipping.\n", .{layer});
            continue;
        }

        const t_l0 = nowNs();

        // Open local output file if needed
        var local_fd: c_int = -1;
        if (!local_done) {
            local_fd = open(tmp_path.ptr, O_WRONLY | O_CREAT | O_TRUNC, @as(c_uint, 0o644));
            if (local_fd < 0) return error.FileOpenFailed;
            _ = fcntl(local_fd, F_NOCACHE, @as(c_int, 1));
            try pwriteAll(local_fd, &header_bytes, 0);
        }
        errdefer if (local_fd >= 0) {
            _ = close(local_fd);
            _ = unlink(tmp_path.ptr);
        };

        if (remote.active) {
            try sendChunkPacket(remote.fd, 0, &header_bytes);
        }

        var name_buf: [128]u8 = undefined;
        const gu_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer}) catch unreachable);
        const dn_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer}) catch unreachable);
        tiger.assertEq(st.DType, gu_info.dtype, .BF16, "BF16 gate_up_proj dtype");
        tiger.assertEq(st.DType, dn_info.dtype, .BF16, "BF16 down_proj dtype");

        var read_ns: u64 = 0;
        var gpu_ns: u64 = 0;
        var io_ns: u64 = 0;

        // --- Pass 1: gate_up_proj (4 chunks of 64 experts) ---
        const num_chunks = E_NUM / E_CHUNK;
        for (0..num_chunks) |c| {
            const t_r0 = nowNs();
            const src_off: u64 = @as(u64, c) * src_gu_bytes;
            try store.readTensorRange(gu_info, src_off, src_buf.contents()[0..src_gu_bytes]);
            read_ns += nowNs() - t_r0;

            const t_g0 = nowNs();
            const gp = QuantizeGateUpParams{
                .E_chunk = E_CHUNK,
                .I_half = I_HALF,
                .H = H_MOE,
            };
            try ctx.cmdBegin();
            const pa = ctx.pushConstants(QuantizeGateUpParams, &gp);
            try ctx.encBegin();
            ctx.setPipeline(p_gu);
            at.setAddr(0, src_buf.gpuAddr());
            at.setAddr(1, r0_u8_buf.gpuAddr());
            at.setAddr(2, r0_sc_buf.gpuAddr());
            at.setAddr(3, r1_u8_buf.gpuAddr());
            at.setAddr(4, r1_sc_buf.gpuAddr());
            at.setAddr(5, pa);
            ctx.setArgTable(at);
            ctx.dispatchTg(@intCast(H_MOE / G_SIZE), @intCast(I_HALF), @intCast(E_CHUNK * 2), 32, 1, 1);
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            gpu_ns += nowNs() - t_g0;

            const t_w0 = nowNs();
            const u8_file_off = HEADER_TOTAL_BYTES + GU_U8_OFF + @as(u64, c) * r_gu_u8_bytes;
            const sc_file_off = HEADER_TOTAL_BYTES + GU_SC_OFF + @as(u64, c) * r_gu_sc_bytes;

            var sjob = StreamJob{
                .remote_fd = remote.fd,
                .u8_off = u8_file_off,
                .u8_data = r1_u8_buf.contents()[0..r_gu_u8_bytes],
                .sc_off = sc_file_off,
                .sc_data = r1_sc_buf.contents()[0..r_gu_sc_bytes],
            };
            var net_thread: ?std.Thread = null;
            if (remote.active) {
                net_thread = try std.Thread.spawn(.{}, StreamJob.run, .{&sjob});
            }
            if (local_fd >= 0) {
                try pwriteAll(local_fd, r0_u8_buf.contents()[0..r_gu_u8_bytes], u8_file_off);
                try pwriteAll(local_fd, r0_sc_buf.contents()[0..r_gu_sc_bytes], sc_file_off);
            }
            if (net_thread) |th| {
                th.join();
                if (sjob.err) |e| return e;
            }
            io_ns += nowNs() - t_w0;
        }

        // --- Pass 2: down_proj (4 chunks of 64 experts) ---
        const src_dn_bytes: usize = E_CHUNK * H_MOE * (2 * I_HALF) * 2; // 2 GiB
        const r_dn_u8_bytes: usize = E_CHUNK * H_MOE * I_HALF; // 512 MiB
        const r_dn_sc_bytes: usize = E_CHUNK * H_MOE * (I_HALF / G_SIZE) * 2; // 32 MiB

        for (0..num_chunks) |c| {
            const t_r0 = nowNs();
            const src_off: u64 = @as(u64, c) * src_dn_bytes;
            try store.readTensorRange(dn_info, src_off, src_buf.contents()[0..src_dn_bytes]);
            read_ns += nowNs() - t_r0;

            const t_g0 = nowNs();
            const dp = QuantizeDownParams{
                .E_chunk = E_CHUNK,
                .H = H_MOE,
                .I_half = I_HALF,
            };
            try ctx.cmdBegin();
            const pa = ctx.pushConstants(QuantizeDownParams, &dp);
            try ctx.encBegin();
            ctx.setPipeline(p_dn);
            at.setAddr(0, src_buf.gpuAddr());
            at.setAddr(1, r0_u8_buf.gpuAddr());
            at.setAddr(2, r0_sc_buf.gpuAddr());
            at.setAddr(3, r1_u8_buf.gpuAddr());
            at.setAddr(4, r1_sc_buf.gpuAddr());
            at.setAddr(5, pa);
            ctx.setArgTable(at);
            ctx.dispatchTg(@intCast(I_HALF / G_SIZE), @intCast(H_MOE), @intCast(E_CHUNK * 2), 32, 1, 1);
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            gpu_ns += nowNs() - t_g0;

            const t_w0 = nowNs();
            const u8_file_off = HEADER_TOTAL_BYTES + DN_U8_OFF + @as(u64, c) * r_dn_u8_bytes;
            const sc_file_off = HEADER_TOTAL_BYTES + DN_SC_OFF + @as(u64, c) * r_dn_sc_bytes;

            var sjob = StreamJob{
                .remote_fd = remote.fd,
                .u8_off = u8_file_off,
                .u8_data = r1_u8_buf.contents()[0..r_dn_u8_bytes],
                .sc_off = sc_file_off,
                .sc_data = r1_sc_buf.contents()[0..r_dn_sc_bytes],
            };
            var net_thread: ?std.Thread = null;
            if (remote.active) {
                net_thread = try std.Thread.spawn(.{}, StreamJob.run, .{&sjob});
            }
            if (local_fd >= 0) {
                try pwriteAll(local_fd, r0_u8_buf.contents()[0..r_dn_u8_bytes], u8_file_off);
                try pwriteAll(local_fd, r0_sc_buf.contents()[0..r_dn_sc_bytes], sc_file_off);
            }
            if (net_thread) |th| {
                th.join();
                if (sjob.err) |e| return e;
            }
            io_ns += nowNs() - t_w0;
        }

        if (local_fd >= 0) {
            _ = close(local_fd);
            local_fd = -1;
            if (!fileHasExactSize(tmp_path.ptr, LAYER_FILE_BYTES)) return error.OutputSizeMismatch;
            if (rename(tmp_path.ptr, final_path.ptr) != 0) return error.RenameFailed;
        }
        try remote.finish();

        processed_layers += 1;
        const l_sec = @as(f64, @floatFromInt(nowNs() - t_l0)) / 1e9;
        const tot_sec = @as(f64, @floatFromInt(nowNs() - t_all0)) / 1e9;
        std.debug.print(
            "[quantize-fp8-moe] Layer {d:0>2}/{d:0>2} DONE in {d:.2}s (read={d:.2}s gpu={d:.3}s write+net={d:.2}s) | elapsed={d:.1}s\n",
            .{
                layer,
                cfg.end_layer,
                l_sec,
                @as(f64, @floatFromInt(read_ns)) / 1e9,
                @as(f64, @floatFromInt(gpu_ns)) / 1e9,
                @as(f64, @floatFromInt(io_ns)) / 1e9,
                tot_sec,
            },
        );
    }

    const total_sec = @as(f64, @floatFromInt(nowNs() - t_all0)) / 1e9;
    std.debug.print("[quantize-fp8-moe] Finished {d} layer(s) in {d:.1}s.\n", .{ processed_layers, total_sec });
}

// ============================================================================
// Unit & GPU Tests
// ============================================================================

test "FP8-g32 safetensors header layout is exact 512B and parseable" {
    const hdr = buildLayerHeader();
    try std.testing.expectEqual(@as(u64, HEADER_JSON_BYTES), std.mem.readInt(u64, hdr[0..8], .little));
    try std.testing.expectEqual(@as(u64, 6_845_104_640), LAYER_FILE_BYTES);
    // Verify JSON begins with '{' and contains all 4 tensor keys
    try std.testing.expectEqual(@as(u8, '{'), hdr[8]);
    try std.testing.expect(std.mem.indexOf(u8, hdr[8..], "\"gate_up_u8\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr[8..], "\"gate_up_scale\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr[8..], "\"down_u8\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr[8..], "\"down_scale\"") != null);
}

test "GPU FP8-g32-MSE quantizer accuracy, zero-block safety, and TP=2 split parity" {
    const mlib = "zig-out/bin/muse_spark_fp8.metallib";
    var ctx = metal.Context.init(mlib) catch return; // skip gracefully if metallib not built yet
    defer ctx.deinit();

    const p_gu = try ctx.pipeline("quantize_gate_up_bf16_to_fp8_g32_mse");
    defer p_gu.deinit();
    const p_dn = try ctx.pipeline("quantize_down_bf16_to_fp8_g32_mse");
    defer p_dn.deinit();
    const at = try ctx.argTable(8);
    defer at.deinit();

    const Ec: usize = 2;
    const Ih: usize = 64;
    const H: usize = 128;

    // 1. Test gate_up quantization
    {
        const src = try ctx.allocBuf(Ec * 4 * Ih * H * 2);
        defer ctx.freeBuf(src);
        const r0_u8 = try ctx.allocBuf(Ec * 2 * Ih * H);
        defer ctx.freeBuf(r0_u8);
        const r0_sc = try ctx.allocBuf(Ec * Ih * (H / 32) * 4);
        defer ctx.freeBuf(r0_sc);
        const r1_u8 = try ctx.allocBuf(Ec * 2 * Ih * H);
        defer ctx.freeBuf(r1_u8);
        const r1_sc = try ctx.allocBuf(Ec * Ih * (H / 32) * 4);
        defer ctx.freeBuf(r1_sc);
        try ctx.commitResidency();

        var rng = std.Random.DefaultPrng.init(0x5A17_F832);
        const rand = rng.random();
        const src_u16 = src.slice(u16);
        for (src_u16, 0..) |*v, idx| {
            // Realistic MoE BF16 weight magnitude (~0.015 std) + occasional outlier
            const u = (rand.float(f32) - 0.5) * 0.06;
            const outlier: f32 = if ((idx % 127) == 0) 0.08 else 0.0;
            v.* = weights.f32ToBf16(u + outlier);
        }
        // Force expert 0, row 0, group 0 (first 32 elements) to exact zero to test zero-group safety
        for (0..32) |k| src_u16[k] = 0;

        const gp = QuantizeGateUpParams{ .E_chunk = Ec, .I_half = Ih, .H = H };
        try ctx.cmdBegin();
        const pa = ctx.pushConstants(QuantizeGateUpParams, &gp);
        try ctx.encBegin();
        ctx.setPipeline(p_gu);
        at.setAddr(0, src.gpuAddr());
        at.setAddr(1, r0_u8.gpuAddr());
        at.setAddr(2, r0_sc.gpuAddr());
        at.setAddr(3, r1_u8.gpuAddr());
        at.setAddr(4, r1_sc.gpuAddr());
        at.setAddr(5, pa);
        ctx.setArgTable(at);
        ctx.dispatchTg(@intCast(H / 32), @intCast(Ih), @intCast(Ec * 2), 32, 1, 1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        // Verify zero-group safety
        const r0_bytes = r0_u8.slice(u8);
        const r0_sc_f16 = r0_sc.slice(f16);
        try std.testing.expectEqual(@as(f16, 0.0), r0_sc_f16[0]);
        for (0..32) |k| try std.testing.expectEqual(@as(u8, 0), r0_bytes[k]);

        // Verify reconstruction RMSE & zero NaN bytes for both ranks (gate & up)
        var sum_err2: f64 = 0.0;
        var sum_ref2: f64 = 0.0;
        const r1_bytes = r1_u8.slice(u8);
        const r1_sc_f16 = r1_sc.slice(f16);
        for (0..Ec) |e| {
            for (0..2) |rank| {
                const dst_u8 = if (rank == 0) r0_bytes else r1_bytes;
                const dst_sc = if (rank == 0) r0_sc_f16 else r1_sc_f16;
                for (0..Ih) |row| {
                    for (0..H) |k| {
                        const g = k / 32;
                        const sc_idx = ((e * Ih + row) * (H / 32) + g) * 2;
                        const g_sc = @as(f32, @floatCast(dst_sc[sc_idx])) * constants.FP8_G32_INV_SCALE_BIAS;
                        const u_sc = @as(f32, @floatCast(dst_sc[sc_idx + 1])) * constants.FP8_G32_INV_SCALE_BIAS;

                        const exp_half = Ih * H;
                        const g_dst = e * 2 * exp_half + row * H + k;
                        const u_dst = g_dst + exp_half;
                        const qg = dst_u8[g_dst];
                        const qu = dst_u8[u_dst];
                        try std.testing.expect((qg & 0x7F) != 0x7F);
                        try std.testing.expect((qu & 0x7F) != 0x7F);

                        const exp_src = e * 4 * Ih * H;
                        const wg = weights.bf16ToF32(src_u16[exp_src + (rank * Ih + row) * H + k]);
                        const wu = weights.bf16ToF32(src_u16[exp_src + ((2 + rank) * Ih + row) * H + k]);
                        const dqg = weights.fp8E4M3ToF32(qg) * g_sc;
                        const dqu = weights.fp8E4M3ToF32(qu) * u_sc;

                        const eg = @as(f64, wg - dqg);
                        const eu = @as(f64, wu - dqu);
                        sum_err2 += eg * eg + eu * eu;
                        sum_ref2 += @as(f64, wg) * @as(f64, wg) + @as(f64, wu) * @as(f64, wu);
                    }
                }
            }
        }
        const rel_rmse = @sqrt(sum_err2 / sum_ref2);
        try std.testing.expect(rel_rmse < 0.025);
    }

    // 2. Test down_proj quantization
    {
        const src = try ctx.allocBuf(Ec * H * (2 * Ih) * 2);
        defer ctx.freeBuf(src);
        const r0_u8 = try ctx.allocBuf(Ec * H * Ih);
        defer ctx.freeBuf(r0_u8);
        const r0_sc = try ctx.allocBuf(Ec * H * (Ih / 32) * 2);
        defer ctx.freeBuf(r0_sc);
        const r1_u8 = try ctx.allocBuf(Ec * H * Ih);
        defer ctx.freeBuf(r1_u8);
        const r1_sc = try ctx.allocBuf(Ec * H * (Ih / 32) * 2);
        defer ctx.freeBuf(r1_sc);
        try ctx.commitResidency();

        var rng = std.Random.DefaultPrng.init(0xD042_8811);
        const rand = rng.random();
        const src_u16 = src.slice(u16);
        for (src_u16) |*v| {
            v.* = weights.f32ToBf16((rand.float(f32) - 0.5) * 0.05);
        }

        const dp = QuantizeDownParams{ .E_chunk = Ec, .H = H, .I_half = Ih };
        try ctx.cmdBegin();
        const pa = ctx.pushConstants(QuantizeDownParams, &dp);
        try ctx.encBegin();
        ctx.setPipeline(p_dn);
        at.setAddr(0, src.gpuAddr());
        at.setAddr(1, r0_u8.gpuAddr());
        at.setAddr(2, r0_sc.gpuAddr());
        at.setAddr(3, r1_u8.gpuAddr());
        at.setAddr(4, r1_sc.gpuAddr());
        at.setAddr(5, pa);
        ctx.setArgTable(at);
        ctx.dispatchTg(@intCast(Ih / 32), @intCast(H), @intCast(Ec * 2), 32, 1, 1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var sum_err2: f64 = 0.0;
        var sum_ref2: f64 = 0.0;
        const r0_bytes = r0_u8.slice(u8);
        const r1_bytes = r1_u8.slice(u8);
        const r0_sc_f16 = r0_sc.slice(f16);
        const r1_sc_f16 = r1_sc.slice(f16);
        for (0..Ec) |e| {
            for (0..2) |rank| {
                const dst_u8 = if (rank == 0) r0_bytes else r1_bytes;
                const dst_sc = if (rank == 0) r0_sc_f16 else r1_sc_f16;
                for (0..H) |row| {
                    for (0..Ih) |k_loc| {
                        const g = k_loc / 32;
                        const sc_idx = (e * H + row) * (Ih / 32) + g;
                        const sc = @as(f32, @floatCast(dst_sc[sc_idx])) * constants.FP8_G32_INV_SCALE_BIAS;
                        const qd = dst_u8[(e * H + row) * Ih + k_loc];
                        try std.testing.expect((qd & 0x7F) != 0x7F);
                        const wd = weights.bf16ToF32(src_u16[(e * H + row) * (2 * Ih) + rank * Ih + k_loc]);
                        const dq = weights.fp8E4M3ToF32(qd) * sc;
                        const err = @as(f64, wd - dq);
                        sum_err2 += err * err;
                        sum_ref2 += @as(f64, wd) * @as(f64, wd);
                    }
                }
            }
        }
        const rel_rmse = @sqrt(sum_err2 / sum_ref2);
        try std.testing.expect(rel_rmse < 0.025);
    }
}
