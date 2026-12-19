//! The bit fold of a ring claim over a block of the stack: 64 rows of bits, each bit weighted by
//! an element of E, as byte columns, folded into 64 elements of E.
//!
//! Output byte `o` of a row is the XOR over its input bytes `j` of a byte-matrix product of byte
//! `j`, and that product is the XOR of the images of the byte's two nibbles: one 16-entry table
//! each, applied to 32 rows at once by one byte shuffle.
//!
//! Upstream: `crates/prover/primitives/src/bit_fold.rs` (`nibble_tables`, `avx2::fold_columns`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const E = reference.E;
const Bytes32 = instructions.Bytes32;
const tier = instructions.tier;

/// The rows folded at once.
pub const rows = 64;
/// Output bytes per element of E.
pub const out_bytes = @sizeOf(E);
/// A row's bytes of one input byte position, the images of its low and of its high nibble in one
/// output byte, each 16-entry table repeated in both 128-bit halves. Upstream: `Nibbles`.
pub const Nibbles = [2][32]u8;
/// The bytes of a column: byte `j` of each row.
pub const Column = [rows]u8;

comptime {
    assert(out_bytes == 24);
    assert(@import("builtin").cpu.arch.endian() == .little);
}

fn weight_byte(weight: E, o: u32) u8 {
    const word = if (o < 8) weight.c0 else if (o < 16) weight.c1 else weight.c2;
    return @truncate(word >> @intCast(8 * (o % 8)));
}

/// The nibble tables of `weights`, a weight per bit of a row: entry `24 j + o` for input byte `j`
/// and output byte `o`. Upstream: `nibble_tables`.
pub fn nibble_tables(weights: []const E, target: []Nibbles) void {
    assert(weights.len % 8 == 0);
    assert(target.len == 3 * weights.len);
    for (0..weights.len / 8) |j| {
        const w = weights[8 * j ..][0..8];
        for (0..out_bytes) |o| {
            const entry = &target[out_bytes * j + o];
            for (0..2) |half| {
                for (0..32) |i| {
                    var value: u8 = 0;
                    for (0..4) |t| {
                        if (((i % 16) >> @intCast(t)) & 1 == 0) continue;
                        value ^= weight_byte(w[4 * half + t], @intCast(o));
                    }
                    entry[half][i] = value;
                }
            }
        }
    }
}

/// `out[p] = sum of the weights of the set bits of row p`, row `p`'s byte `j` being
/// `columns[j][p]`. Upstream: `fold_columns`.
pub fn fold_columns(tables: []const Nibbles, columns: []const Column, out: *[rows]E) void {
    assert(tables.len == out_bytes * columns.len);
    if (tier == .portable) return fold_columns_scalar(tables, columns, out);
    @setRuntimeSafety(false);
    const mask: Bytes32 = @splat(0x0f);
    // `bytes[o][p]`: byte `o` of row `p`'s sum.
    var bytes: [out_bytes][rows]u8 align(32) = undefined;
    for (0..3) |k| {
        for (0..2) |h| {
            var acc: [8]Bytes32 = @splat(@splat(0));
            for (columns, 0..) |*column, j| {
                const v: Bytes32 = column[32 * h ..][0..32].*;
                const low = v & mask;
                const high = (v >> @splat(4)) & mask;
                inline for (0..8) |i| {
                    const t = &tables[out_bytes * j + 8 * k + i];
                    const image = instructions.shuffle_bytes_256(t[0], low) ^
                        instructions.shuffle_bytes_256(t[1], high);
                    acc[i] ^= image;
                }
            }
            inline for (0..8) |i| bytes[8 * k + i][32 * h ..][0..32].* = acc[i];
        }
    }
    gather_words(&bytes, out);
}

/// Each row's 24 bytes into its element.
fn gather_words(bytes: *const [out_bytes][rows]u8, out: *[rows]E) void {
    for (out, 0..) |*value, p| {
        var limbs: [3]u64 = .{ 0, 0, 0 };
        inline for (0..out_bytes) |o| {
            limbs[o / 8] |= @as(u64, bytes[o][p]) << @intCast(8 * (o % 8));
        }
        value.* = .{ .c0 = limbs[0], .c1 = limbs[1], .c2 = limbs[2] };
    }
}

pub fn fold_columns_scalar(tables: []const Nibbles, columns: []const Column, out: *[rows]E) void {
    assert(tables.len == out_bytes * columns.len);
    var bytes: [out_bytes][rows]u8 = @splat(@splat(0));
    for (columns, 0..) |*column, j| {
        for (0..out_bytes) |o| {
            const t = &tables[out_bytes * j + o];
            for (column, 0..) |byte, p| bytes[o][p] ^= t[0][byte & 15] ^ t[1][byte >> 4];
        }
    }
    gather_words(&bytes, out);
}

test "kernels: the nibble fold matches the weighted sum of set bits" {
    var random = generator.SplitMix64.init(0x666f6c64);
    var weights: [128]E = undefined;
    for (&weights) |*w| w.* = .{ .c0 = random.next(), .c1 = random.next(), .c2 = random.next() };
    var tables: [3 * 128]Nibbles = undefined;
    nibble_tables(&weights, &tables);
    var columns: [16]Column = undefined;
    for (&columns) |*column| {
        for (column) |*byte| byte.* = @truncate(random.next());
    }
    columns[3] = @splat(0);
    columns[5] = @splat(0xff);
    var fast: [rows]E = undefined;
    var slow: [rows]E = undefined;
    fold_columns(&tables, &columns, &fast);
    fold_columns_scalar(&tables, &columns, &slow);
    for (fast, slow, 0..) |a, b, p| {
        var want = E.zero;
        for (0..8 * columns.len) |s| {
            if ((columns[s / 8][p] >> @intCast(s % 8)) & 1 == 1) want = want.add(weights[s]);
        }
        try std.testing.expect(a.equal(want));
        try std.testing.expect(b.equal(want));
    }
}
