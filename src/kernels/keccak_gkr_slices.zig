//! The inputs' opening's kernel: a slot of the committed block folded over the packs, at their
//! weights, keeping the sixteen instances of a pack and the 64 bits of a word apart.
//!
//! A chunk of 64 packs is 1024 consecutive words. Per instance of a pack, its 64 words,
//! transposed, are 64 rows of a bit per pack, and a row's weighted sum is eight lookups in the
//! subset sums of the 64 packs' low weights, which every chunk shares. A chunk's sums then meet
//! its high weight, a product each.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/open.rs` (`fold_packs`, `spare_slices`),
//! which fold over runs of blocks of the sliced witness the same way.

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const bits_kernels = @import("keccak_gkr_bits.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V2 = instructions.V2;
const E = reference.E;

/// Instances of a pack, packs of a chunk, and words of a chunk.
pub const pack = 16;
pub const chunk_packs = 64;
pub const chunk_words = pack * chunk_packs;
/// The subset sums of the chunk's 64 low weights, a table per byte of a row: entry `[k][v]`
/// sums the weights of the packs `8 k + b` for the set bits `b` of `v`.
pub const Tables = [8][256]u128;
/// Per instance and bit, an unreduced sum of products of E.
pub const Sums = [pack][64][2]V2;

/// The subset sums of `weights`.
pub fn tables_init(target: *Tables, weights: *const [chunk_packs]E) void {
    for (target, 0..) |*table, k| {
        table[0] = 0;
        for (1..256) |v| {
            const low: u32 = @ctz(v);
            const weight = weights[8 * k + low];
            table[v] = table[v & (v - 1)] ^ (@as(u128, weight.c1) << 64 | weight.c0);
        }
    }
}

/// Adds to `sums` one chunk of a slot, `words` its words (the instances past the column's end
/// zero), at the chunk's high weight `weight`.
pub fn add_chunk(tables: *const Tables, words: []const u64, weight: E, sums: *Sums) void {
    @setRuntimeSafety(false);
    const weight_pair: V2 = .{ weight.c0, weight.c1 };
    for (0..pack) |i| {
        var rows: [64]u64 = undefined;
        for (&rows, 0..) |*row, t| {
            const index = pack * t + i;
            row.* = if (index < words.len) words[index] else 0;
        }
        bits_kernels.transpose64(&rows);
        for (&sums[i], rows) |*sum, row| {
            const bytes: [8]u8 = @bitCast(row);
            var value: u128 = 0;
            inline for (bytes, tables) |byte, *table| value ^= table[byte];
            const product = field.product_e_unreduced(@bitCast(value), weight_pair);
            sum.* = .{ sum[0] ^ product[0], sum[1] ^ product[1] };
        }
    }
}

/// `add_chunk` bit by bit: the twin.
pub fn add_chunk_portable(
    weights: *const [chunk_packs]E,
    words: []const u64,
    weight: E,
    sums: *Sums,
) void {
    for (0..pack) |i| {
        for (0..64) |z| {
            var value = E.zero;
            for (weights, 0..) |packed_weight, y| {
                const index = pack * y + i;
                if (index >= words.len) continue;
                if ((words[index] >> @intCast(z)) & 1 == 1) value = value.add(packed_weight);
            }
            const pair: V2 = .{ value.c0, value.c1 };
            const product = field.product_e_unreduced(pair, .{ weight.c0, weight.c1 });
            const sum = &sums[i][z];
            sum.* = .{ sum[0] ^ product[0], sum[1] ^ product[1] };
        }
    }
}

test "kernels: keccak gkr opening slices match bit by bit" {
    const gpa = std.testing.allocator;
    var random = generator.SplitMix64.init(0x511ce);
    var weights: [chunk_packs]E = undefined;
    for (&weights) |*weight| weight.* = .{ .c0 = random.next(), .c1 = random.next() };
    const tables = try gpa.create(Tables);
    defer gpa.destroy(tables);
    tables_init(tables, &weights);
    var words: [chunk_words]u64 = undefined;
    random.fill(&words);
    const sums = try gpa.alloc(Sums, 2);
    defer gpa.free(sums);
    for ([_]u32{ chunk_words, 600 }) |length| {
        @memset(std.mem.sliceAsBytes(sums), 0);
        const weight: E = .{ .c0 = random.next(), .c1 = random.next() };
        add_chunk(tables, words[0..length], weight, &sums[0]);
        add_chunk_portable(&weights, words[0..length], weight, &sums[1]);
        for (0..pack) |i| {
            for (sums[0][i], sums[1][i]) |fast, slow| {
                try std.testing.expectEqual(field.reduce_e(slow), field.reduce_e(fast));
            }
        }
    }
}
