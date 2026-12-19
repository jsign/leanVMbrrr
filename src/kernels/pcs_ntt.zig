//! The sweeps of the PCS's additive NTT over K, on rows of 64-bit lanes: two or three layers
//! fused over a block, each row group held in registers, with a first sweep that may read a
//! separate source and write the block. Also the transposed butterfly the induction runs, the
//! 8x8 word transpose of a lane-major first pass, and streaming stores.
//!
//! A radix-8 sweep pairs the eight slabs of a block as `radix8_schedule` says, a radix-4 sweep
//! the four slabs of a block as `radix4_schedule` says. The twiddles are breadth-first: one for
//! the first layer, two for the second, four for the third. A zero twiddle, which block 0 of
//! every layer has, makes its butterflies `v' = v + u`, with no product.
//!
//! Upstream: `crates/experimental_prover/pcs/src/ntt/kernels.rs` (`radix8_schedule`,
//! `radix4_schedule`, `butterfly_interleaved_fused_3layer`, `butterfly_interleaved_fused_2layer`,
//! `fused_rows`, `avx2::fused_lanes`, `avx2::butterfly_regs`, `avx2::transpose_butterfly_lanes`),
//! `crates/experimental_prover/pcs/src/ntt/stage.rs` (`fill_tile`) and
//! `crates/experimental_prover/primitives/src/stream.rs` (`Stream::copy`).

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const ntt = @import("ntt.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const K = reference.K;
const V2 = instructions.V2;
const V4 = instructions.V4;
const tier = instructions.tier;
const carryless_multiply = instructions.carryless_multiply;

pub const BlockShape = ntt.BlockShape;

/// One sweep over a block of slabs: the block it writes, and the source it reads, as long as
/// the block, or null to read the block itself.
pub const Sweep = struct {
    block: []u64,
    source: ?[]const u64,
    shape: BlockShape,
};

const Step = struct { top: u8, bottom: u8, twiddle: u8 };

/// Upstream: `radix8_schedule`.
const radix8_schedule = [_]Step{
    .{ .top = 0, .bottom = 4, .twiddle = 0 }, .{ .top = 1, .bottom = 5, .twiddle = 0 },
    .{ .top = 2, .bottom = 6, .twiddle = 0 }, .{ .top = 3, .bottom = 7, .twiddle = 0 },
    .{ .top = 0, .bottom = 2, .twiddle = 1 }, .{ .top = 1, .bottom = 3, .twiddle = 1 },
    .{ .top = 4, .bottom = 6, .twiddle = 2 }, .{ .top = 5, .bottom = 7, .twiddle = 2 },
    .{ .top = 0, .bottom = 1, .twiddle = 3 }, .{ .top = 2, .bottom = 3, .twiddle = 4 },
    .{ .top = 4, .bottom = 5, .twiddle = 5 }, .{ .top = 6, .bottom = 7, .twiddle = 6 },
};

/// Upstream: `radix4_schedule`.
const radix4_schedule = [_]Step{
    .{ .top = 0, .bottom = 2, .twiddle = 0 }, .{ .top = 1, .bottom = 3, .twiddle = 0 },
    .{ .top = 0, .bottom = 1, .twiddle = 1 }, .{ .top = 2, .bottom = 3, .twiddle = 2 },
};

/// Four-lane vectors of every row a register sweep keeps in flight. With 128-bit PCLMULQDQ
/// only, keeping one vector per row leaves eight YMM registers free for the radix-8 reduction
/// temps and avoids stack spills inside the twelve butterflies. Upstream: `avx2::LANE_VECTORS`.
const has_vpclmulqdq = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .vpclmulqdq);
const lane_vectors = if (has_vpclmulqdq) 2 else 1;
const chunk_lanes = 4 * lane_vectors;

comptime {
    assert(radix8_schedule.len == 12);
    assert(radix4_schedule.len == 4);
}

/// `u ^ v * twiddle` in each of the four lanes: four 128-bit products, lanes 0 and 2 then lanes
/// 1 and 3, and one reduction. `twiddle` is in the low qword. Upstream: `butterfly_ymm`.
inline fn multiply_xor(u: V4, v: V4, twiddle: V2) V4 {
    const v_low = @shuffle(u64, v, undefined, [2]i32{ 0, 1 });
    const v_high = @shuffle(u64, v, undefined, [2]i32{ 2, 3 });
    const even_high = carryless_multiply(v_high, twiddle, 0x00);
    const even_low = carryless_multiply(v_low, twiddle, 0x00);
    const odd_high = carryless_multiply(v_high, twiddle, 0x01);
    const odd_low = carryless_multiply(v_low, twiddle, 0x01);
    const even = std.simd.join(even_low, even_high);
    const odd = std.simd.join(odd_low, odd_high);
    return u ^ field.reduce_halves(even, odd);
}

fn RowVectors(comptime rows: u32) type {
    return [rows][lane_vectors]V4;
}

/// The butterflies of `schedule` on the vectors in flight. Upstream: `avx2::butterfly_regs`.
inline fn butterflies(
    comptime rows: u32,
    comptime schedule: []const Step,
    comptime any_zero: bool,
    v: *RowVectors(rows),
    twiddles: *const [rows - 1]V2,
    zero: *const [rows - 1]bool,
) void {
    inline for (schedule) |step| {
        inline for (0..lane_vectors) |k| {
            const u = v[step.top][k];
            const w = v[step.bottom][k];
            const u_new = if (any_zero and zero[step.twiddle])
                u
            else
                multiply_xor(u, w, twiddles[step.twiddle]);
            v[step.top][k] = u_new;
            v[step.bottom][k] = w ^ u_new;
        }
    }
}

/// One row group's butterflies, `chunk_lanes` lanes of every row at a time, loaded from
/// `sources` and stored to `rows`. The lanes past the rows' end load as zeros and are not
/// stored. Upstream: `avx2::fused_lanes`.
inline fn fused_lanes(
    comptime rows_count: u32,
    comptime schedule: []const Step,
    comptime any_zero: bool,
    rows: *const [rows_count][*]u64,
    sources: *const [rows_count][*]const u64,
    lane_count_words: u64,
    twiddles: *const [rows_count - 1]V2,
    zero: *const [rows_count - 1]bool,
) void {
    @setRuntimeSafety(false);
    const lane_count: usize = @intCast(lane_count_words);
    var lane: usize = 0;
    while (lane + chunk_lanes <= lane_count) : (lane += chunk_lanes) {
        var v: RowVectors(rows_count) = undefined;
        inline for (0..rows_count) |i| {
            inline for (0..lane_vectors) |k| v[i][k] = sources[i][lane + 4 * k ..][0..4].*;
        }
        butterflies(rows_count, schedule, any_zero, &v, twiddles, zero);
        inline for (0..rows_count) |i| {
            inline for (0..lane_vectors) |k| rows[i][lane + 4 * k ..][0..4].* = v[i][k];
        }
    }
    if (lane == lane_count) return;
    const tail = lane_count - lane;
    var padded: [rows_count][chunk_lanes]u64 = @splat(@splat(0));
    for (&padded, sources) |*words, source| @memcpy(words[0..tail], source[lane..][0..tail]);
    var v: RowVectors(rows_count) = undefined;
    inline for (0..rows_count) |i| {
        inline for (0..lane_vectors) |k| v[i][k] = padded[i][4 * k ..][0..4].*;
    }
    butterflies(rows_count, schedule, any_zero, &v, twiddles, zero);
    inline for (0..rows_count) |i| {
        inline for (0..lane_vectors) |k| padded[i][4 * k ..][0..4].* = v[i][k];
    }
    for (&padded, rows) |*words, row| @memcpy(row[lane..][0..tail], words[0..tail]);
}

/// Runs `fused_lanes` over every row group of `sweep`, specialized on whether any twiddle is
/// zero so non-zero blocks have no branches inside their butterflies.
noinline fn fused_sweep_rows(
    comptime rows_count: u32,
    comptime schedule: []const Step,
    comptime any_zero: bool,
    sweep: *const Sweep,
    twiddle_vectors: *const [rows_count - 1]V2,
    zero: *const [rows_count - 1]bool,
) void {
    @setEvalBranchQuota(10_000);
    const lanes: usize = sweep.shape.lanes;
    const stride = @as(usize, sweep.shape.slab_rows) * lanes;
    const source = sweep.source orelse sweep.block;
    for (0..sweep.shape.slab_rows) |row| {
        var group: [rows_count][*]u64 = undefined;
        var from: [rows_count][*]const u64 = undefined;
        inline for (0..rows_count) |slab| {
            group[slab] = sweep.block[slab * stride + row * lanes ..].ptr;
            from[slab] = source[slab * stride + row * lanes ..].ptr;
        }
        fused_lanes(
            rows_count,
            schedule,
            any_zero,
            &group,
            &from,
            lanes,
            twiddle_vectors,
            zero,
        );
    }
}

/// A fused sweep over the row groups of a block, each held in registers.
/// Upstream: `avx2::fused_sweep` over `fused_rows`.
fn fused_sweep(
    comptime rows_count: u32,
    comptime schedule: []const Step,
    sweep: *const Sweep,
    twiddles: *const [rows_count - 1]u64,
) void {
    const lanes: usize = sweep.shape.lanes;
    const stride = @as(usize, sweep.shape.slab_rows) * lanes;
    assert(sweep.block.len == rows_count * stride);
    if (sweep.source) |source| assert(source.len == sweep.block.len);
    var twiddle_vectors: [rows_count - 1]V2 = undefined;
    var zero: [rows_count - 1]bool = undefined;
    var any_zero = false;
    inline for (0..rows_count - 1) |k| {
        twiddle_vectors[k] = .{ twiddles[k], 0 };
        zero[k] = twiddles[k] == 0;
        if (twiddles[k] == 0) any_zero = true;
    }
    if (any_zero) {
        fused_sweep_rows(rows_count, schedule, true, sweep, &twiddle_vectors, &zero);
    } else {
        fused_sweep_rows(rows_count, schedule, false, sweep, &twiddle_vectors, &zero);
    }
}

/// Three layers over a block of eight slabs. Upstream: `butterfly_interleaved_fused_3layer`.
pub fn radix8(sweep: *const Sweep, twiddles: *const [7]u64) void {
    assert(sweep.shape.lanes > 0);
    if (tier == .portable) return radix8_scalar(sweep, twiddles);
    fused_sweep(8, &radix8_schedule, sweep, twiddles);
}

/// Two layers over a block of four slabs. Upstream: `butterfly_interleaved_fused_2layer`.
pub fn radix4(sweep: *const Sweep, twiddles: *const [3]u64) void {
    assert(sweep.shape.lanes > 0);
    if (tier == .portable) return radix4_scalar(sweep, twiddles);
    fused_sweep(4, &radix4_schedule, sweep, twiddles);
}

/// The source copied, then three layers one after the other.
pub fn radix8_scalar(sweep: *const Sweep, twiddles: *const [7]u64) void {
    if (sweep.source) |source| @memcpy(sweep.block, source);
    ntt.fused_radix8_scalar(sweep.block, twiddles, sweep.shape);
}

/// The source copied, then the layer over the block, then over each half.
pub fn radix4_scalar(sweep: *const Sweep, twiddles: *const [3]u64) void {
    const stride = @as(usize, sweep.shape.slab_rows) * sweep.shape.lanes;
    assert(sweep.block.len == 4 * stride);
    if (sweep.source) |source| @memcpy(sweep.block, source);
    const whole: BlockShape = .{
        .slab_rows = 2 * sweep.shape.slab_rows,
        .lanes = sweep.shape.lanes,
    };
    ntt.butterfly_block_scalar(sweep.block, twiddles[0], whole);
    ntt.butterfly_block_scalar(sweep.block[0 .. 2 * stride], twiddles[1], sweep.shape);
    ntt.butterfly_block_scalar(sweep.block[2 * stride ..], twiddles[2], sweep.shape);
}

/// The transpose of a butterfly over a pair of rows: `s = u + v; u' = s; v' = s t + v`.
/// Upstream: `transpose_butterfly_lanes`.
pub fn transpose_butterfly(top: []u64, bottom: []u64, twiddle: u64) void {
    assert(top.len == bottom.len);
    if (tier == .portable) return transpose_butterfly_scalar(top, bottom, twiddle);
    const t: V2 = .{ twiddle, 0 };
    const vectors = top.len / 4;
    {
        @setRuntimeSafety(false);
        for (0..vectors) |i| {
            const u: V4 = top[4 * i ..][0..4].*;
            const v: V4 = bottom[4 * i ..][0..4].*;
            const s = u ^ v;
            top[4 * i ..][0..4].* = s;
            bottom[4 * i ..][0..4].* = multiply_xor(v, s, t);
        }
    }
    for (4 * vectors..top.len) |i| {
        const s = top[i] ^ bottom[i];
        top[i] = s;
        bottom[i] ^= (K{ .word = s }).multiply(.{ .word = twiddle }).word;
    }
}

pub fn transpose_butterfly_scalar(top: []u64, bottom: []u64, twiddle: u64) void {
    assert(top.len == bottom.len);
    for (top, bottom) |*u, *v| {
        const s = u.* ^ v.*;
        u.* = s;
        v.* ^= (K{ .word = s }).multiply(.{ .word = twiddle }).word;
    }
}

/// Eight lines of eight words, line `k` read from `bases[k] + offset` or zero where bit `k`
/// of `zeros` is set, transposed as four 4x4 YMM quadrants so only four YMM registers are live
/// at once. Word `k` of output row `s` is word `s` of line `k`. Upstream: `fill_tile`.
pub inline fn transpose_tile_quad(
    comptime has_zeros: bool,
    out: *[64]u64,
    bases: *const [8][*]const u64,
    offset: u64,
    zeros: u8,
) void {
    if (tier == .portable) {
        var lines: [8][*]const u64 = undefined;
        for (&lines, bases, 0..) |*line, base, k| {
            line.* = if (has_zeros and (zeros >> @intCast(k)) & 1 == 1)
                base
            else
                base + @as(usize, @intCast(offset));
        }
        return transpose_tile_scalar(out, &lines, if (has_zeros) zeros else 0);
    }
    @setRuntimeSafety(false);
    const off: usize = @intCast(offset);
    const zero: V4 = @splat(0);
    // Residue `s` is word `s` of every line: lines 0..4 in its first half, 4..8 in its second.
    inline for (0..2) |q| {
        inline for (0..2) |h| {
            var t: [4]V4 = undefined;
            inline for (0..4) |k| {
                const line = 4 * q + k;
                if (has_zeros and (zeros >> line) & 1 == 1) {
                    t[k] = zero;
                } else {
                    t[k] = bases[line][off + 4 * h ..][0..4].*;
                }
            }
            const a0 = @shuffle(u64, t[0], t[1], [4]i32{ 0, -1, 2, -3 });
            const a1 = @shuffle(u64, t[0], t[1], [4]i32{ 1, -2, 3, -4 });
            const a2 = @shuffle(u64, t[2], t[3], [4]i32{ 0, -1, 2, -3 });
            const a3 = @shuffle(u64, t[2], t[3], [4]i32{ 1, -2, 3, -4 });
            const columns = [4]V4{
                @shuffle(u64, a0, a2, [4]i32{ 0, 1, -1, -2 }),
                @shuffle(u64, a1, a3, [4]i32{ 0, 1, -1, -2 }),
                @shuffle(u64, a0, a2, [4]i32{ 2, 3, -3, -4 }),
                @shuffle(u64, a1, a3, [4]i32{ 2, 3, -3, -4 }),
            };
            inline for (0..4) |i| out[(4 * h + i) * 8 + 4 * q ..][0..4].* = columns[i];
        }
    }
}

/// Eight lines of eight words, line `k` read from `lines[k]` or zero where bit `k` of `zeros`
/// is set, transposed: word `k` of output row `s` is word `s` of line `k`.
/// Upstream: `fill_tile`.
pub fn transpose_tile(out: *[64]u64, lines: *const [8][*]const u64, zeros: u8) void {
    if (zeros == 0) {
        transpose_tile_quad(false, out, lines, 0, 0);
    } else {
        transpose_tile_quad(true, out, lines, 0, zeros);
    }
}

pub fn transpose_tile_scalar(out: *[64]u64, lines: *const [8][*]const u64, zeros: u8) void {
    assert(@intFromPtr(out) % 8 == 0);
    for (0..8) |s| {
        for (0..8) |k| {
            const zero = (zeros >> @intCast(k)) & 1 == 1;
            out[s * 8 + k] = if (zero) 0 else lines[k][s];
        }
    }
}

/// Bytes of a cache line, the unit a streaming store writes whole.
pub const line_bytes = 64;
/// Whether stores stream. The self-hosted backend of Debug builds has no assembler for them.
const streaming = tier == .avx2 and builtin.zig_backend == .stage2_llvm;

/// `src` over `dst` without fetching `dst` first: whole aligned lines stream, a ragged head or
/// tail is stored normally. Nothing may read the lines before `fence`. Upstream: `Stream::copy`.
pub fn stream_copy(dst: []u64, src: []const u64) void {
    assert(dst.len == src.len);
    if (!streaming) return @memcpy(dst, src);
    const address = @intFromPtr(dst.ptr);
    const head_bytes = std.mem.alignForward(usize, address, line_bytes) - address;
    const head_words = @min(head_bytes / 8, dst.len);
    @memcpy(dst[0..head_words], src[0..head_words]);
    const lines = (dst.len - head_words) / 8;
    {
        @setRuntimeSafety(false);
        for (0..lines) |i| {
            const at = head_words + 8 * i;
            stream_line(@ptrCast(@alignCast(dst[at..].ptr)), src[at..][0..8]);
        }
    }
    const done = head_words + 8 * lines;
    @memcpy(dst[done..], src[done..]);
}

/// One line of eight words, streamed to a line-aligned `dst`.
pub inline fn stream_line(dst: *align(line_bytes) [8]u64, src: *const [8]u64) void {
    if (!streaming) {
        dst.* = src.*;
        return;
    }
    const low: V4 = src[0..4].*;
    const high: V4 = src[4..8].*;
    asm volatile (
        \\vmovntdq %[low], (%[dst])
        \\vmovntdq %[high], 32(%[dst])
        :
        : [low] "x" (low),
          [high] "x" (high),
          [dst] "r" (dst),
        : .{ .memory = true });
}

/// Orders every streaming store before it ahead of every store after it.
pub fn stream_fence() void {
    if (!streaming) return;
    asm volatile ("sfence" ::: .{ .memory = true });
}

const test_words_max = 8 * 3 * 131;

test "kernels: the fused PCS sweeps match the layers one at a time, from a source too" {
    var random = generator.SplitMix64.init(0x7063735f6e7474);
    var source: [test_words_max]u64 = undefined;
    var want: [test_words_max]u64 = undefined;
    var got: [test_words_max]u64 = undefined;
    const lane_counts = [_]u32{ 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 24, 48, 131 };
    for (lane_counts) |lanes| {
        for ([_]u8{ 0, 0b1111111, 0b0001011, 0b1110100, 0b0000001 }) |zero_mask| {
            const shape: BlockShape = .{ .slab_rows = if (lanes > 100) 1 else 3, .lanes = lanes };
            var twiddles: [7]u64 = undefined;
            random.fill(&twiddles);
            for (&twiddles, 0..) |*twiddle, k| {
                if ((zero_mask >> @intCast(k)) & 1 == 1) twiddle.* = 0;
            }
            inline for (.{ 8, 4 }) |slabs| {
                const words = slabs * shape.slab_rows * lanes;
                for ([_]bool{ false, true }) |separate| {
                    random.fill(source[0..words]);
                    random.fill(want[0..words]);
                    @memcpy(got[0..words], want[0..words]);
                    const from: ?[]const u64 = if (separate) source[0..words] else null;
                    const block = want[0..words];
                    const scalar: Sweep = .{ .block = block, .source = from, .shape = shape };
                    const fast: Sweep = .{ .block = got[0..words], .source = from, .shape = shape };
                    if (slabs == 8) {
                        radix8_scalar(&scalar, &twiddles);
                        radix8(&fast, &twiddles);
                    } else {
                        radix4_scalar(&scalar, twiddles[0..3]);
                        radix4(&fast, twiddles[0..3]);
                    }
                    try std.testing.expectEqualSlices(u64, want[0..words], got[0..words]);
                }
            }
        }
    }
}

test "kernels: the transposed butterfly, the tile transpose and the streaming copy" {
    var random = generator.SplitMix64.init(0x7472616e73);
    var want: [2 * 37]u64 = undefined;
    var got: [2 * 37]u64 = undefined;
    for (0..37) |lanes| {
        random.fill(&want);
        got = want;
        const twiddle = random.next();
        transpose_butterfly_scalar(want[0..lanes], want[37..][0..lanes], twiddle);
        transpose_butterfly(got[0..lanes], got[37..][0..lanes], twiddle);
        try std.testing.expectEqualSlices(u64, &want, &got);
    }
    var lines_words: [8][8]u64 = undefined;
    for (&lines_words) |*line| random.fill(line);
    var lines: [8][*]const u64 = undefined;
    for (&lines, &lines_words) |*line, *words| line.* = words;
    for ([_]u8{ 0, 0xFF, 0x0F, 0x81 }) |zeros| {
        var tile_want: [64]u64 = undefined;
        var tile_got: [64]u64 = undefined;
        transpose_tile_scalar(&tile_want, &lines, zeros);
        transpose_tile(&tile_got, &lines, zeros);
        try std.testing.expectEqualSlices(u64, &tile_want, &tile_got);
    }
    var buffer: [300]u64 align(line_bytes) = undefined;
    var copy: [300]u64 = undefined;
    random.fill(&copy);
    for ([_]usize{ 0, 1, 3, 8 }) |offset| {
        for ([_]usize{ 0, 5, 8, 64, 130, 291 }) |length| {
            @memset(&buffer, 0);
            stream_copy(buffer[offset..][0..length], copy[0..length]);
            stream_fence();
            try std.testing.expectEqualSlices(u64, copy[0..length], buffer[offset..][0..length]);
        }
    }
}
