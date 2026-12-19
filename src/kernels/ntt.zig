//! The butterflies of the additive NTT over K: `u' = u + v*t` and `v' = v + u'`, with the twiddle
//! `t` shared by a block, on rows of 64-bit lanes. Each lane is an independent transform.
//!
//! A block is slabs of equal height, and a butterfly pairs row `r` of one slab with row `r` of
//! another. One layer pairs the two halves of a block. A radix-8 sweep fuses three layers over
//! the eight slabs of a block, in two forms:
//!
//! - `fused_radix8_rows` runs the twelve butterflies of a row group one after the other over
//!   whole rows, which stay in L1. This is what upstream compiles on a machine without
//!   VPCLMULQDQ.
//! - `fused_radix8_registers` holds two vectors of each of the eight rows in registers across
//!   the twelve butterflies, so every word is loaded and stored once. This is upstream's kernel
//!   for a machine with VPCLMULQDQ and no AVX-512, with the four 128-bit products of its
//!   `butterfly_ymm` in place of the two 256-bit ones.
//!
//! Upstream: `crates/experimental_prover/pcs/src/ntt/kernels.rs` (`butterfly_lanes`,
//! `butterfly_lanes_avx2`, `butterfly_ymm`, `butterfly_interleaved_block`, `fused_rows`,
//! `radix8_schedule`, `radix8_butterflies`, `avx2::fused_lanes`, `avx2::butterfly_regs`).

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const K = reference.K;
const V2 = instructions.V2;
const V4 = instructions.V4;
const tier = instructions.tier;
const carryless_multiply = instructions.carryless_multiply;

/// The two rows a butterfly pairs. They have the same length and do not overlap.
pub const RowPair = struct {
    top: []u64,
    bottom: []u64,
};

/// A block of slabs: `slab_rows` rows in each slab, `lanes` words in each row.
pub const BlockShape = struct {
    slab_rows: u32,
    lanes: u32,
};

/// The slabs of a radix-8 block and its twiddles: one for the first layer, two for the second
/// and four for the third, breadth-first.
pub const radix8_slabs = 8;
pub const radix8_twiddles = 7;

const Step = struct { top: u8, bottom: u8, twiddle: u8 };

/// The twelve butterflies of one radix-8 row group, in order. The first layer pairs rows 4
/// apart with one twiddle, the second rows 2 apart with one twiddle per half, and the third
/// adjacent rows with one twiddle per quarter.
///
/// Upstream: `radix8_schedule`.
const radix8_schedule = [12]Step{
    .{ .top = 0, .bottom = 4, .twiddle = 0 },
    .{ .top = 1, .bottom = 5, .twiddle = 0 },
    .{ .top = 2, .bottom = 6, .twiddle = 0 },
    .{ .top = 3, .bottom = 7, .twiddle = 0 },
    .{ .top = 0, .bottom = 2, .twiddle = 1 },
    .{ .top = 1, .bottom = 3, .twiddle = 1 },
    .{ .top = 4, .bottom = 6, .twiddle = 2 },
    .{ .top = 5, .bottom = 7, .twiddle = 2 },
    .{ .top = 0, .bottom = 1, .twiddle = 3 },
    .{ .top = 2, .bottom = 3, .twiddle = 4 },
    .{ .top = 4, .bottom = 5, .twiddle = 5 },
    .{ .top = 6, .bottom = 7, .twiddle = 6 },
};

/// Four-lane vectors of every row a register kernel keeps in flight. With 128-bit PCLMULQDQ
/// only, keeping one vector per row leaves eight YMM registers free for the radix-8 reduction
/// temps and avoids stack spills inside the twelve butterflies. Upstream: `avx2::LANE_VECTORS`.
const has_vpclmulqdq = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .vpclmulqdq);
const lane_vectors = if (has_vpclmulqdq) 2 else 1;
const chunk_lanes = 4 * lane_vectors;
const RowVectors = [radix8_slabs][lane_vectors]V4;

/// `u ^ v * twiddle` in each of the four lanes: four 128-bit products, those of lanes 0 and 2
/// then those of lanes 1 and 3, and one reduction by shifts, XORs and a lookup. `twiddle` is in
/// the low qword.
///
/// Upstream: `butterfly_ymm`, its arm without VPCLMULQDQ.
inline fn multiply_xor(u: V4, v: V4, twiddle: V2) V4 {
    const v_low = @shuffle(u64, v, undefined, [2]i32{ 0, 1 });
    const v_high = @shuffle(u64, v, undefined, [2]i32{ 2, 3 });
    // Bit 0 of the selector picks the qword of `v`.
    const even_high = carryless_multiply(v_high, twiddle, 0x00);
    const even_low = carryless_multiply(v_low, twiddle, 0x00);
    const odd_high = carryless_multiply(v_high, twiddle, 0x01);
    const odd_low = carryless_multiply(v_low, twiddle, 0x01);
    const even = std.simd.join(even_low, even_high);
    const odd = std.simd.join(odd_low, odd_high);
    return u ^ field.reduce_halves(even, odd);
}

/// The butterflies of one pair of rows, four lanes per register. A tail of fewer than four
/// lanes goes through a zero-padded vector, where the butterfly of zeros is zero.
///
/// The rows have the same length: the caller asserts it once.
///
/// Upstream: `butterfly_lanes` and `butterfly_lanes_avx2`.
fn butterfly_lanes(top: []u64, bottom: []u64, twiddle: u64) void {
    // Every layer's block 0 has twiddle zero: the butterfly is then `v' = v + u`, no product.
    if (twiddle == 0) {
        for (bottom, top) |*v, u| v.* ^= u;
        return;
    }
    const twiddle_vector: V2 = .{ twiddle, 0 };
    const vectors = top.len / 4;
    {
        @setRuntimeSafety(false);
        for (0..vectors) |i| {
            const u: V4 = top[4 * i ..][0..4].*;
            const v: V4 = bottom[4 * i ..][0..4].*;
            const u_new = multiply_xor(u, v, twiddle_vector);
            top[4 * i ..][0..4].* = u_new;
            bottom[4 * i ..][0..4].* = v ^ u_new;
        }
    }
    const tail = top.len - 4 * vectors;
    if (tail == 0) return;
    var u_padded: [4]u64 = @splat(0);
    var v_padded: [4]u64 = @splat(0);
    @memcpy(u_padded[0..tail], top[4 * vectors ..]);
    @memcpy(v_padded[0..tail], bottom[4 * vectors ..]);
    const v: V4 = v_padded;
    const u_new = multiply_xor(u_padded, v, twiddle_vector);
    u_padded = u_new;
    v_padded = v ^ u_new;
    @memcpy(top[4 * vectors ..], u_padded[0..tail]);
    @memcpy(bottom[4 * vectors ..], v_padded[0..tail]);
}

/// The butterflies of every lane of one pair of rows.
pub fn butterfly_rows(rows: RowPair, twiddle: u64) void {
    assert(rows.top.len == rows.bottom.len);
    if (tier == .portable) return butterfly_rows_scalar(rows, twiddle);
    butterfly_lanes(rows.top, rows.bottom, twiddle);
}

pub fn butterfly_rows_scalar(rows: RowPair, twiddle: u64) void {
    assert(rows.top.len == rows.bottom.len);
    const t: K = .{ .word = twiddle };
    for (rows.top, rows.bottom) |*top, *bottom| {
        const v: K = .{ .word = bottom.* };
        const u_new = (K{ .word = top.* }).add(v.multiply(t));
        top.* = u_new.word;
        bottom.* = v.add(u_new).word;
    }
}

/// One layer over one block: its two slabs, row by row.
///
/// Upstream: `butterfly_interleaved_block`.
pub fn butterfly_block(block: []u64, twiddle: u64, shape: BlockShape) void {
    const lanes: usize = shape.lanes;
    const stride = shape.slab_rows * lanes;
    assert(block.len == 2 * stride);
    if (tier == .portable) return butterfly_block_scalar(block, twiddle, shape);
    for (0..shape.slab_rows) |row| {
        const top = block[row * lanes ..][0..lanes];
        const bottom = block[stride + row * lanes ..][0..lanes];
        butterfly_lanes(top, bottom, twiddle);
    }
}

pub fn butterfly_block_scalar(block: []u64, twiddle: u64, shape: BlockShape) void {
    const lanes: usize = shape.lanes;
    const stride = shape.slab_rows * lanes;
    assert(block.len == 2 * stride);
    butterfly_rows_scalar(.{ .top = block[0..stride], .bottom = block[stride..] }, twiddle);
}

/// Three layers over one block, the twelve butterflies of each row group over whole rows.
///
/// Upstream: `butterfly_interleaved_fused_3layer` where it has no register kernel: `fused_rows`
/// and `radix8_butterflies`.
pub fn fused_radix8_rows(
    block: []u64,
    twiddles: *const [radix8_twiddles]u64,
    shape: BlockShape,
) void {
    const lanes: usize = shape.lanes;
    const stride = shape.slab_rows * lanes;
    assert(block.len == radix8_slabs * stride);
    if (tier == .portable) return fused_radix8_scalar(block, twiddles, shape);
    for (0..shape.slab_rows) |row| {
        var group: [radix8_slabs][]u64 = undefined;
        inline for (0..radix8_slabs) |slab| {
            group[slab] = block[slab * stride + row * lanes ..][0..lanes];
        }
        inline for (radix8_schedule) |step| {
            butterfly_lanes(group[step.top], group[step.bottom], twiddles[step.twiddle]);
        }
    }
}

/// The twelve butterflies on the vectors in flight.
///
/// Upstream: `radix8_schedule` over `avx2::butterfly_regs`.
inline fn radix8_registers(
    comptime any_zero: bool,
    v: *RowVectors,
    twiddles: *const [radix8_twiddles]V2,
    zero: *const [radix8_twiddles]bool,
) void {
    inline for (radix8_schedule) |step| {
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

/// The radix-8 butterflies of one row group, `chunk_lanes` lanes of every row at a time. A
/// vector is loaded and stored once, however many butterflies it goes through. The lanes past
/// the rows' end load as zeros and are not stored.
///
/// Upstream: `avx2::fused_lanes`.
inline fn fused_lanes(
    comptime any_zero: bool,
    rows: *const [radix8_slabs][*]u64,
    lane_count: u64,
    twiddles: *const [radix8_twiddles]V2,
    zero: *const [radix8_twiddles]bool,
) void {
    @setRuntimeSafety(false);
    const lanes: usize = @intCast(lane_count);
    var lane: usize = 0;
    while (lane + chunk_lanes <= lanes) : (lane += chunk_lanes) {
        var v: RowVectors = undefined;
        inline for (0..radix8_slabs) |i| {
            inline for (0..lane_vectors) |k| v[i][k] = rows[i][lane + 4 * k ..][0..4].*;
        }
        radix8_registers(any_zero, &v, twiddles, zero);
        inline for (0..radix8_slabs) |i| {
            inline for (0..lane_vectors) |k| rows[i][lane + 4 * k ..][0..4].* = v[i][k];
        }
    }
    if (lane == lanes) return;
    const tail = lanes - lane;
    var padded: [radix8_slabs][chunk_lanes]u64 = @splat(@splat(0));
    for (&padded, rows) |*words, row| @memcpy(words[0..tail], row[lane..][0..tail]);
    var v: RowVectors = undefined;
    inline for (0..radix8_slabs) |i| {
        inline for (0..lane_vectors) |k| v[i][k] = padded[i][4 * k ..][0..4].*;
    }
    radix8_registers(any_zero, &v, twiddles, zero);
    inline for (0..radix8_slabs) |i| {
        inline for (0..lane_vectors) |k| padded[i][4 * k ..][0..4].* = v[i][k];
    }
    for (&padded, rows) |*words, row| @memcpy(row[lane..][0..tail], words[0..tail]);
}

/// Three layers over one block, each row group held in registers.
///
/// Upstream: `butterfly_interleaved_fused_3layer` through `avx2::fused_sweep`.
pub fn fused_radix8_registers(
    block: []u64,
    twiddles: *const [radix8_twiddles]u64,
    shape: BlockShape,
) void {
    @setEvalBranchQuota(10_000);
    const lanes: usize = shape.lanes;
    const stride = shape.slab_rows * lanes;
    assert(block.len == radix8_slabs * stride);
    if (tier == .portable) return fused_radix8_scalar(block, twiddles, shape);
    var twiddle_vectors: [radix8_twiddles]V2 = undefined;
    var zero: [radix8_twiddles]bool = undefined;
    var any_zero = false;
    inline for (0..radix8_twiddles) |k| {
        twiddle_vectors[k] = .{ twiddles[k], 0 };
        zero[k] = twiddles[k] == 0;
        if (twiddles[k] == 0) any_zero = true;
    }
    if (any_zero) {
        for (0..shape.slab_rows) |row| {
            var group: [radix8_slabs][*]u64 = undefined;
            inline for (0..radix8_slabs) |slab| {
                group[slab] = block[slab * stride + row * lanes ..].ptr;
            }
            fused_lanes(true, &group, lanes, &twiddle_vectors, &zero);
        }
    } else {
        for (0..shape.slab_rows) |row| {
            var group: [radix8_slabs][*]u64 = undefined;
            inline for (0..radix8_slabs) |slab| {
                group[slab] = block[slab * stride + row * lanes ..].ptr;
            }
            fused_lanes(false, &group, lanes, &twiddle_vectors, &zero);
        }
    }
}

/// Three layers over one block, one layer after the other: the layer over the whole block,
/// then over its halves, then over its quarters.
pub fn fused_radix8_scalar(
    block: []u64,
    twiddles: *const [radix8_twiddles]u64,
    shape: BlockShape,
) void {
    const stride = @as(usize, shape.slab_rows) * shape.lanes;
    assert(block.len == radix8_slabs * stride);
    var twiddle: u32 = 0;
    inline for (.{ 1, 2, 4 }) |blocks| {
        const slab_rows = shape.slab_rows * (4 / blocks);
        const length = block.len / blocks;
        inline for (0..blocks) |index| {
            butterfly_block_scalar(
                block[index * length ..][0..length],
                twiddles[twiddle],
                .{ .slab_rows = slab_rows, .lanes = shape.lanes },
            );
            twiddle += 1;
        }
    }
    assert(twiddle == radix8_twiddles);
}

const test_words_max = radix8_slabs * 3 * 131;

test "kernels: one butterfly layer matches the reference" {
    var random = generator.SplitMix64.init(0x6c61796572);
    var want: [test_words_max]u64 = undefined;
    var got: [test_words_max]u64 = undefined;
    // Every tail of four lanes, with and without whole vectors before it.
    for (0..41) |lanes| {
        for ([_]u64{ random.next(), 0, 1, std.math.maxInt(u64) }) |twiddle| {
            const shape: BlockShape = .{ .slab_rows = 3, .lanes = @intCast(lanes) };
            const words = 2 * 3 * lanes;
            random.fill(want[0..words]);
            if (lanes > 4) want[3] = std.math.maxInt(u64);
            if (lanes > 4) want[3 * lanes + 3] = 0xF000_0000_0000_0000;
            @memcpy(got[0..words], want[0..words]);
            butterfly_block_scalar(want[0..words], twiddle, shape);
            butterfly_block(got[0..words], twiddle, shape);
            try std.testing.expectEqualSlices(u64, want[0..words], got[0..words]);

            random.fill(want[0..words]);
            @memcpy(got[0..words], want[0..words]);
            const half = words / 2;
            butterfly_rows_scalar(.{ .top = want[0..half], .bottom = want[half..words] }, twiddle);
            butterfly_rows(.{ .top = got[0..half], .bottom = got[half..words] }, twiddle);
            try std.testing.expectEqualSlices(u64, want[0..words], got[0..words]);
        }
    }
}

test "kernels: the fused radix-8 butterflies match three reference layers" {
    var random = generator.SplitMix64.init(0x726164697838);
    var want: [test_words_max]u64 = undefined;
    var rows: [test_words_max]u64 = undefined;
    var registers: [test_words_max]u64 = undefined;
    const lane_counts = [_]u32{ 1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 15, 16, 17, 23, 24, 128, 131 };
    for (lane_counts) |lanes| {
        // Bit `k` of the mask zeroes twiddle `k`, as block 0 of a layer has it.
        for ([_]u8{ 0, 0b1111111, 0b0001011, 0b1110100, 0b0100000, 0b0000001 }) |zero_mask| {
            const shape: BlockShape = .{ .slab_rows = if (lanes > 100) 1 else 3, .lanes = lanes };
            const words = radix8_slabs * shape.slab_rows * lanes;
            var twiddles: [radix8_twiddles]u64 = undefined;
            random.fill(&twiddles);
            for (&twiddles, 0..) |*twiddle, k| {
                if ((zero_mask >> @intCast(k)) & 1 == 1) twiddle.* = 0;
            }
            random.fill(want[0..words]);
            want[words - 1] = std.math.maxInt(u64);
            @memcpy(rows[0..words], want[0..words]);
            @memcpy(registers[0..words], want[0..words]);
            fused_radix8_scalar(want[0..words], &twiddles, shape);
            fused_radix8_rows(rows[0..words], &twiddles, shape);
            fused_radix8_registers(registers[0..words], &twiddles, shape);
            try std.testing.expectEqualSlices(u64, want[0..words], rows[0..words]);
            try std.testing.expectEqualSlices(u64, want[0..words], registers[0..words]);
        }
    }
}
