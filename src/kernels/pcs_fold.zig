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
const V4 = instructions.V4;
const Bytes16 = instructions.Bytes16;
const Bytes32 = instructions.Bytes32;
const tier = instructions.tier;

/// The rows folded at once.
pub const rows = 64;
/// Output bytes per element of E.
pub const out_bytes = @sizeOf(E);
/// One input byte's images of its low and high nibbles in one output byte, 16 bytes each,
/// broadcast into both 128-bit lanes when loaded. Upstream: `Nibbles`.
pub const Nibbles = [2]Bytes16;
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

/// The nibble tables of `weights`, a weight per bit of a row, laid out by output limb so each
/// limb's sweep over the columns is sequential: entry `k * (8 * cols) + 8 * j + i` for limb `k`,
/// input byte `j`, and byte `i` of that limb. Upstream: `nibble_tables`.
pub fn nibble_tables(weights: []const E, target: []Nibbles) void {
    assert(weights.len % 8 == 0);
    assert(target.len == 3 * weights.len);
    const cols = weights.len / 8;
    for (0..cols) |j| {
        const w = weights[8 * j ..][0..8];
        for (0..3) |k| {
            for (0..8) |i| {
                const o: u32 = @intCast(8 * k + i);
                const entry = &target[k * (8 * cols) + 8 * j + i];
                for (0..2) |half| {
                    var table: [16]u8 = undefined;
                    for (0..16) |nibble| {
                        var value: u8 = 0;
                        for (0..4) |t| {
                            if ((nibble >> @intCast(t)) & 1 == 0) continue;
                            value ^= weight_byte(w[4 * half + t], o);
                        }
                        table[nibble] = value;
                    }
                    entry[half] = table;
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
    const limb_stride = 8 * columns.len;
    var words: [3][rows]u64 align(32) = undefined;
    inline for (0..3) |k| {
        const limb_tables = tables[k * limb_stride ..];
        inline for (0..2) |h| {
            var acc: [8]Bytes32 = @splat(@splat(0));
            for (columns, 0..) |*column, j| {
                const v: Bytes32 = column[32 * h ..][0..32].*;
                const low = v & mask;
                const high = (v >> @splat(4)) & mask;
                const col_tables = limb_tables[8 * j ..][0..8];
                inline for (0..8) |i| {
                    const low_table: Bytes32 = std.simd.join(col_tables[i][0], col_tables[i][0]);
                    const high_table: Bytes32 = std.simd.join(col_tables[i][1], col_tables[i][1]);
                    const image = instructions.shuffle_bytes_256(low_table, low) ^
                        instructions.shuffle_bytes_256(high_table, high);
                    acc[i] ^= image;
                }
            }
            const packed_words = byte_planes_to_words(acc);
            inline for (packed_words, 0..) |w, r| words[k][32 * h + 4 * r ..][0..4].* = w;
        }
    }
    for (out, 0..) |*value, p| {
        value.* = .{ .c0 = words[0][p], .c1 = words[1][p], .c2 = words[2][p] };
    }
}

inline fn unpack(comptime element_bits: u32, comptime high: bool, a: Bytes32, b: Bytes32) Bytes32 {
    const count = 256 / element_bits;
    const Element = @Int(.unsigned, element_bits);
    const Vector = @Vector(count, Element);
    const mask = comptime unpack_mask(count, high);
    const x: Vector = @bitCast(a);
    const z: Vector = @bitCast(b);
    return @bitCast(@shuffle(Element, x, z, mask));
}

fn unpack_mask(comptime count: u32, comptime high: bool) [count]i32 {
    @setEvalBranchQuota(100_000);
    const per_lane = count / 2;
    var result: [count]i32 = undefined;
    for (0..2) |lane| {
        for (0..per_lane / 2) |i| {
            const source: i32 = lane * per_lane + i + if (high) per_lane / 2 else 0;
            result[lane * per_lane + 2 * i] = source;
            result[lane * per_lane + 2 * i + 1] = -1 - source;
        }
    }
    return result;
}

/// Transposes eight byte planes of 32 rows into eight 4-word vectors in row order.
inline fn byte_planes_to_words(a: [8]Bytes32) [8]V4 {
    var u: [8]Bytes32 = undefined;
    inline for (0..8) |i| u[i] = unpack(8, i % 2 == 1, a[2 * (i / 2)], a[2 * (i / 2) + 1]);
    var v: [8]Bytes32 = undefined;
    inline for (0..8) |i| {
        const s = i / 4;
        const half = (i % 4) / 2;
        const pair = if (i % 2 == 0) .{ u[s], u[2 + s] } else .{ u[4 + s], u[6 + s] };
        v[i] = unpack(16, half == 1, pair[0], pair[1]);
    }
    var w: [8]Bytes32 = undefined;
    inline for (0..8) |i| {
        const j = i / 2;
        const s = j / 2;
        const h = j % 2;
        w[i] = unpack(32, i % 2 == 1, v[4 * s + 2 * h], v[4 * s + 2 * h + 1]);
    }
    var out: [8]V4 = undefined;
    inline for (0..8) |r| {
        const x: V4 = @bitCast(w[2 * (r % 4)]);
        const z: V4 = @bitCast(w[2 * (r % 4) + 1]);
        out[r] = if (r < 4)
            @shuffle(u64, x, z, [4]i32{ 0, 1, -1, -2 })
        else
            @shuffle(u64, x, z, [4]i32{ 2, 3, -3, -4 });
    }
    return out;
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
    const limb_stride = 8 * columns.len;
    var bytes: [out_bytes][rows]u8 = @splat(@splat(0));
    for (columns, 0..) |*column, j| {
        for (0..3) |k| {
            for (0..8) |i| {
                const o = 8 * k + i;
                const t = &tables[k * limb_stride + 8 * j + i];
                const low: [16]u8 = t[0];
                const high: [16]u8 = t[1];
                for (column, 0..) |byte, p| bytes[o][p] ^= low[byte & 15] ^ high[byte >> 4];
            }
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
