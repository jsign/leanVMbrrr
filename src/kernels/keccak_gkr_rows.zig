//! The table pass's rows by byte maps: the same rows as embedding each position's packs,
//! weighting them by the folded challenges with carry-less products and reducing.
//!
//! A position's value in a group, `reduce(sum over packs q of embed(pack q) * fold[q])`, is
//! GF(2)-linear in the group's 128 instance bits, so it is a sum of one map per (input byte,
//! output byte): byte `t` of the group's 16 bytes holds bits `8 (t % 2) ..` of pack `t / 2`, and
//! each of its bits maps to the reduced product of one unit embedding by that pack's weight. A
//! block is byte-transposed 32 positions at a time (register `t` holds byte `t` of the 32
//! positions' group), each output byte of the 32 positions is then the sum of 16 byte maps, two
//! `vpshufb` nibble lookups each, and the 16 output bytes are transposed back to the row's words.
//! A group is eight packs, where upstream's is sixteen (`keccak_gkr_skip.zig`).
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/table_maps.rs` (`RowMaps`, its AVX2 arm
//! without GFNI), `crates/experimental_prover/primitives/src/bits.rs`
//! (`transpose_bytes16x16_per_lane256`), and `kernels.rs` (`fold_groups_portable`), the twin.

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const bits_kernels = @import("keccak_gkr_bits.zig");
const power = @import("keccak_gkr_power.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V4 = instructions.V4;
const Bytes16 = instructions.Bytes16;
const Bytes32 = instructions.Bytes32;
const tier = instructions.tier;
const Field = power.Field;

const block_words = bits_kernels.block_words;
const bits = 1600;
const block_len = bits * block_words;
/// Bytes of a reduced value.
const value_bytes = 16;
/// Positions a register holds a byte of.
const register_positions = 32;

comptime {
    assert(bits % register_positions == 0);
}

/// The byte maps of a group of `group_packs` packs: `RowMaps`, a group being a skip's eight.
pub fn Maps(comptime group_packs: u32) type {
    return struct {
        /// The byte maps of the fold weights, as `vpshufb` tables: `maps[t][o]` sends byte `t` of
        /// a group to byte `o` of its value, its images of the low nibbles then of the high ones.
        maps: [group_bytes][value_bytes][2]Bytes16,

        const Self = @This();
        /// Packs of a group, and bytes of a group of a position.
        pub const group = group_packs;
        const group_bytes = 2 * group;
        /// Images of a group's bits: bit `i` of pack `q` is image `16 q + i`.
        const images_count = 16 * group;

        comptime {
            assert(group_bytes % 16 == 0);
            assert(group <= bits_kernels.packs);
        }

        /// From the fold weights `fold[k][q]`, word `k` of pack `q`'s weight in the power basis.
        /// The value of bit `i` of pack `q` alone is its unit embedding times the pack's weight,
        /// reduced. Upstream: `RowMaps::new`.
        pub fn init(target: *Self, field: *const Field, fold: *const [2][group]u64) void {
            var wide: [3 * images_count]u64 = @splat(0);
            for (0..group) |q| {
                for (bits_kernels.unit_embeddings, 0..) |e, i| {
                    for (fold, 0..) |weights, k| {
                        const x: [2]u64 = @bitCast(reference.multiply_wide(e, weights[q]));
                        wide[k * images_count + 16 * q + i] ^= x[0];
                        wide[(k + 1) * images_count + 16 * q + i] ^= x[1];
                    }
                }
            }
            var images: [2 * images_count]u64 = undefined;
            power.reduce_row(field, &images, &wide, images_count);
            // A nibble's table is the subset sums of its four bits' images: each entry adds the
            // image of its lowest bit to an entry already built.
            for (&target.maps, 0..) |*byte_maps, t| {
                const base = 16 * (t / 2) + 8 * (t % 2);
                for (byte_maps, 0..) |*map, o| {
                    for (0..2) |n| {
                        var table: [16]u8 = undefined;
                        table[0] = 0;
                        for (1..16) |value| {
                            const c: u32 = @ctz(value);
                            const image = images[(o / 8) * images_count + base + 4 * n + c];
                            const byte: u8 = @truncate(image >> @intCast(8 * (o % 8)));
                            table[value] = table[value & (value - 1)] ^ byte;
                        }
                        map[n] = table;
                    }
                }
            }
        }

        /// The rows of a block's first `count` groups: row `h`, word `k` of position `j` at
        /// `rows[h * 2 bits + k * bits + j]`. Upstream: `RowMaps::rows`.
        pub fn rows(maps: *const Self, block: *const [block_len]u64, out: []u64, count: u32) void {
            if (tier == .portable) return maps.rows_portable(block, out, count);
            @setRuntimeSafety(false);
            @setEvalBranchQuota(100_000);
            var y: [group_bytes]Bytes32 = undefined;
            for (0..bits / register_positions) |g| {
                for (0..count) |h| {
                    const at = block_words * register_positions * g + group_bytes / 8 * h;
                    transpose_group_bytes(group_bytes, block[at..], &y);
                    inline for (0..2) |k| {
                        const words = byte_planes_to_words(maps.accumulate(&y, k));
                        const target = out[h * 2 * bits + k * bits + register_positions * g ..];
                        inline for (words, 0..) |w, r| target[4 * r ..][0..4].* = w;
                    }
                }
            }
        }

        /// Output bytes `8 k .. 8 k + 8` of the 32 positions, word `k` of their values: the sums
        /// over input bytes `t` of `maps[t][o]` applied to `y[t]`. Eight outputs at a time keep
        /// the sums in registers.
        inline fn accumulate(
            maps: *const Self,
            y: *const [group_bytes]Bytes32,
            comptime k: u32,
        ) [8]Bytes32 {
            var acc: [8]Bytes32 = @splat(@splat(0));
            const mask: Bytes32 = @splat(0x0f);
            for (y, &maps.maps) |x, *byte_maps| {
                const low = x & mask;
                const high = (x >> @splat(4)) & mask;
                inline for (&acc, 0..) |*a, o| {
                    const map = &byte_maps[8 * k + o];
                    const low_table: Bytes32 = std.simd.join(map[0], map[0]);
                    const high_table: Bytes32 = std.simd.join(map[1], map[1]);
                    a.* ^= instructions.shuffle_bytes_256(low_table, low) ^
                        instructions.shuffle_bytes_256(high_table, high);
                }
            }
            return acc;
        }

        /// The rows from the definition: each group's embeddings weighted by the folded
        /// challenges with carry-less products, three words a position, then reduced. Upstream:
        /// `fold_groups_portable` and the carry-less arm of `Layer::table`.
        pub fn rows_reference(
            field: *const Field,
            fold: *const [2][group]u64,
            block: *const [block_len]u64,
            out: []u64,
            count: u32,
        ) void {
            var wide: [3 * bits]u64 = undefined;
            for (0..count) |h| {
                for (0..bits) |j| {
                    const words = block[j * block_words ..][0..block_words];
                    const e = bits_kernels.embed_portable(words);
                    var sum: [4]u64 = @splat(0);
                    for (e[group * h ..][0..group], 0..) |embedding, q| {
                        for (fold, 0..) |weights, k| {
                            const multiply = reference.carryless_multiply_portable;
                            const x: [2]u64 = @bitCast(multiply(embedding, weights[q]));
                            sum[k] ^= x[0];
                            sum[k + 1] ^= x[1];
                        }
                    }
                    for (0..3) |k| wide[k * bits + j] = sum[k];
                }
                const row = out[h * 2 * bits ..][0 .. 2 * bits];
                power.reduce_row_portable(field, row, &wide, bits);
            }
        }

        /// The twin of `rows`: each byte map applied a byte at a time.
        fn rows_portable(
            maps: *const Self,
            block: *const [block_len]u64,
            out: []u64,
            count: u32,
        ) void {
            for (0..count) |h| {
                for (0..bits) |j| {
                    const position = block[j * block_words ..][0..block_words];
                    const bytes: *const [64]u8 = @ptrCast(position);
                    var value: [value_bytes]u8 = @splat(0);
                    for (bytes[group_bytes * h ..][0..group_bytes], &maps.maps) |x, *byte_maps| {
                        for (&value, byte_maps) |*v, map| {
                            const low: [16]u8 = map[0];
                            const high: [16]u8 = map[1];
                            v.* ^= low[x & 0x0f] ^ high[x >> 4];
                        }
                    }
                    const words: [2]u64 = @bitCast(value);
                    out[h * 2 * bits + j] = words[0];
                    out[h * 2 * bits + bits + j] = words[1];
                }
            }
        }
    };
}

/// The table's rows: a group of eight packs, which the skip's three rounds bind.
pub const RowMaps = Maps(8);

/// The bytes of a group of 32 consecutive positions, eight words apart from `words`,
/// transposed: `y[t]` byte `n` is byte `t` of the group of position `n`.
inline fn transpose_group_bytes(
    comptime group_bytes: u32,
    words: []const u64,
    y: *[group_bytes]Bytes32,
) void {
    inline for (0..group_bytes / 16) |l| {
        var r: [16]Bytes32 = undefined;
        inline for (0..16) |n| {
            // Register `n`: bytes `16 l ..` of positions `n` and `16 + n`.
            const low: Bytes16 = @bitCast(words[block_words * n + 2 * l ..][0..2].*);
            const high: Bytes16 = @bitCast(words[block_words * (16 + n) + 2 * l ..][0..2].*);
            r[n] = std.simd.join(low, high);
        }
        transpose_bytes_16x16(&r);
        y[16 * l ..][0..16].* = r;
    }
}

/// The unpack network of the 16 by 16 byte transposes reads source rows in this order: the 4-bit
/// reversal.
const reversed4 = [16]u32{ 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15 };

/// A 16 by 16 byte transpose inside each 128-bit lane of 16 registers: `out[k]` byte `p` of a
/// lane is `in[p]` byte `k` of that lane. Four rounds of unpacks. Upstream:
/// `transpose_bytes16x16_per_lane256`.
inline fn transpose_bytes_16x16(r: *[16]Bytes32) void {
    var current: [16]Bytes32 = undefined;
    inline for (&current, reversed4) |*slot, source| slot.* = r[source];
    inline for (.{ 8, 16, 32, 64 }) |element_bits| {
        var next: [16]Bytes32 = undefined;
        inline for (0..8) |i| {
            next[2 * i] = unpack(element_bits, false, current[i], current[i + 8]);
            next[2 * i + 1] = unpack(element_bits, true, current[i], current[i + 8]);
        }
        current = next;
    }
    r.* = current;
}

/// The interleave of the low or the high halves of each 128-bit lane of `a` and `b`, element by
/// element: `vpunpckl*` and `vpunpckh*`.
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

/// Eight byte planes of 32 positions (plane `b` byte `n` is byte `b` of position `n`) as the
/// positions' words: register `r` holds positions `4 r .. 4 r + 4`. Upstream:
/// `byte_planes_to_words`, `interleave_planes`.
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

test "kernels: keccak gkr table rows by byte maps match the carry-less path" {
    try expect_rows(RowMaps);
    try expect_rows(Maps(16));
}

fn expect_rows(comptime M: type) !void {
    const gpa = std.testing.allocator;
    var random = generator.SplitMix64.init(0x7ab1e);
    const field = Field.init(.{ random.next(), random.next() });
    var fold: [2][M.group]u64 = undefined;
    for (&fold) |*weights| random.fill(weights);
    const block = try gpa.create([block_len]u64);
    defer gpa.destroy(block);
    random.fill(block);
    const maps = try gpa.create(M);
    defer gpa.destroy(maps);
    maps.init(&field, &fold);
    const groups = bits_kernels.packs / M.group;
    const want = try gpa.alloc(u64, 2 * groups * bits);
    defer gpa.free(want);
    const got = try gpa.alloc(u64, 2 * groups * bits);
    defer gpa.free(got);
    const twin = try gpa.alloc(u64, 2 * groups * bits);
    defer gpa.free(twin);
    M.rows_reference(&field, &fold, block, want, groups);
    for ([_]u32{ groups, 1 }) |count| {
        @memset(got, 0);
        @memset(twin, 0);
        maps.rows(block, got, count);
        maps.rows_portable(block, twin, count);
        const used = count * 2 * bits;
        try std.testing.expectEqualSlices(u64, want[0..used], got[0..used]);
        try std.testing.expectEqualSlices(u64, want[0..used], twin[0..used]);
    }
}
