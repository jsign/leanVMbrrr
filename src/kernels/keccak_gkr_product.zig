//! The product pass's kernels: per block, the sums over positions of `weights[j]` times each bit
//! of the products of position `j`, by digit buckets.
//!
//! A block position's 32 products of 47 bits are its payload, 48 bits to a pack, 24 words. The
//! weighted sum over positions is an outer product of the weights' bits and the payloads' bits:
//! row `r` of it sums the payloads of the positions whose weight has bit `r` set. The positions
//! are grouped by each byte of their weight (`Groups`), so a digit's buckets are summed reading
//! each payload once, and the bits of a digit's value then pick which buckets make each row. The
//! rows, transposed, are a field element per payload bit, which the block's weight multiplies.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/prover.rs` (`Part`, `Groups`,
//! `Layer::pack_products_buckets`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const bits_kernels = @import("keccak_gkr_bits.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V2 = instructions.V2;
const V4 = instructions.V4;
const E = reference.E;

const packs = bits_kernels.packs;
const block_words = bits_kernels.block_words;
/// Bit positions of a state.
pub const bits = 1600;
/// Words of a block of one state.
pub const block_len = bits * block_words;
/// The bits of a block position's products, 48 to each pack. Upstream: `PAYLOAD_BITS`.
pub const payload_bits = 48 * packs;
/// Words, and registers, of a payload. Upstream: `PART_WORDS`.
pub const part_words = payload_bits / 64;
const part_vectors = part_words / 4;
/// Digits a weight splits into, and the values of one. Upstream: `DIGIT_BITS`, `DIGITS`.
pub const digit_bits = 8;
pub const digits = 128 / digit_bits;
pub const digit_values = 1 << digit_bits;

comptime {
    assert(part_words == 24);
    assert(part_words % 4 == 0);
    assert(packs % 4 == 0);
    assert(digit_bits == 8);
}

/// A block position's products, pack `q` at bits `48 q ..`. Upstream: `Part`.
pub const Part = [part_vectors]V4;
const part_zero: Part = @splat(@splat(0));

/// An unreduced sum of products of E: the coefficients of `y^0` and `y^1`, 128 bits each.
pub const Wide = [2]V2;
pub const wide_zero: Wide = @splat(@splat(0));

/// The positions grouped by each digit of their weight: those whose digit `d` is `v` are
/// `order[d][starts[d][v]..starts[d][v + 1]]`. Upstream: `Groups`.
pub const Groups = struct {
    order: [digits][bits]u16,
    starts: [digits][digit_values + 1]u16,
};

/// Digit `d` of a weight: byte `d` of its 128 bits, `c0` first. Upstream: `digit`.
pub fn digit(weight: E, d: u32) u8 {
    const word = if (d < 8) weight.c0 else weight.c1;
    return @truncate(word >> @intCast(8 * (d % 8)));
}

inline fn add(a: Part, b: Part) Part {
    var result: Part = undefined;
    inline for (&result, a, b) |*slot, x, y| slot.* = x ^ y;
    return result;
}

/// Four products to three words, into `part`. Upstream: `Part::pack`.
inline fn pack_products(products: *const [packs]u64, part: *Part) void {
    const words: *[part_words]u64 = @ptrCast(part);
    inline for (0..packs / 4) |i| {
        const p = products[4 * i ..][0..4];
        words[3 * i] = p[0] | p[1] << 48;
        words[3 * i + 1] = p[1] >> 16 | p[2] << 32;
        words[3 * i + 2] = p[2] >> 32 | p[3] << 16;
    }
}

/// Every position's payload: per row of five positions, which chi mixes cyclically, their
/// embeddings, then each position's products with the next two.
pub fn block_payloads(block: *const [block_len]u64, payloads: *[bits]Part) void {
    @setRuntimeSafety(false);
    for (0..5) |r| {
        for (0..64) |z| {
            var e: [5][packs]u32 align(32) = undefined;
            for (0..5) |x| {
                const j = 64 * (x + 5 * r) + z;
                e[x] = bits_kernels.embed(block[j * block_words ..][0..block_words]);
            }
            for (0..5) |x| {
                const j = 64 * (x + 5 * r) + z;
                const b = (x + 1) % 5;
                const c = (x + 2) % 5;
                const words_a = block[j * block_words ..][0..block_words];
                const words_c = block[(64 * (c + 5 * r) + z) * block_words ..][0..block_words];
                var linear_words: [block_words]u64 = undefined;
                for (&linear_words, words_a, words_c) |*word, a_word, c_word| {
                    word.* = a_word ^ c_word;
                }
                var p: [packs]u64 align(32) = undefined;
                bits_kernels.products_raw_into(&linear_words, &e[b], &e[c], &p);
                pack_products(&p, &payloads[j]);
            }
        }
    }
}

/// `sum over positions of weight[j] (x) payloads[j]` into `rows`: row `8 d + i` sums the payloads
/// whose weight has that bit set. Each bucket is summed in registers, so the payloads are only
/// read, then added into the sums of its value's low nibble and of its high one, which make the
/// rows of the digit's low bits and of its high bits. Upstream: `Groups::add_rows`.
pub fn add_rows(groups: *const Groups, payloads: *const [bits]Part, rows: *[128]Part) void {
    @setRuntimeSafety(false);
    for (0..digits) |d| {
        const order = &groups.order[d];
        const starts = &groups.starts[d];
        var low: [16]Part = @splat(part_zero);
        var high: [16]Part = undefined;
        for (0..16) |h| {
            var nibble = part_zero;
            for (0..16) |l| {
                const v = 16 * h + l;
                var acc = part_zero;
                for (order[starts[v]..starts[v + 1]]) |p| acc = add(acc, payloads[p]);
                nibble = add(nibble, acc);
                low[l] = add(low[l], acc);
            }
            high[h] = nibble;
        }
        nibble_rows(&low, rows[8 * d ..][0..4]);
        nibble_rows(&high, rows[8 * d + 4 ..][0..4]);
    }
}

/// Row `i` of a nibble: the sum of the sums whose value has bit `i`, which then folds away.
inline fn nibble_rows(sums: *[16]Part, rows: *[4]Part) void {
    inline for (0..4) |step| {
        const i = 3 - step;
        const half = 1 << i;
        var acc = part_zero;
        inline for (0..half) |k| {
            acc = add(acc, sums[half + k]);
            sums[k] = add(sums[k], sums[half + k]);
        }
        rows[i] = acc;
    }
}

/// The rows, transposed: bit `r` of the field element of payload bit `64 m + t` is bit `t` of word
/// `m` of row `r`. Each times `weight`, added to `sums`.
pub fn add_weighted(rows: *const [128]Part, weight: E, sums: *[payload_bits]Wide) void {
    @setRuntimeSafety(false);
    const rows_words: *const [128][part_words]u64 = @ptrCast(rows);
    const weight_pair: V2 = .{ weight.c0, weight.c1 };
    for (0..part_words) |m| {
        var columns: [2][64]u64 = undefined;
        inline for (0..2) |k| {
            for (&columns[k], 0..) |*word, b| word.* = rows_words[64 * k + b][m];
            bits_kernels.transpose64(&columns[k]);
        }
        for (sums[64 * m ..][0..64], columns[0], columns[1]) |*sum, low, high| {
            const product = field.product_e_unreduced(.{ low, high }, weight_pair);
            sum.* = .{ sum[0] ^ product[0], sum[1] ^ product[1] };
        }
    }
}

/// The sums of the padding block, every instance of which is the all-zero input: at each
/// position every pack's bits are all zero or all one, so its embedding is zero or `ones`, and a
/// position's products are one of eight, by the bits of the position and the two after it in its
/// row. The positions' weights are summed by those three bits, and every pack's sums are the same.
/// What `block_payloads`, `add_rows` and `add_weighted` give on such a block.
pub fn add_padding(
    block: *const [block_len]u64,
    weights: *const [bits]E,
    weight: E,
    sums: *[payload_bits]Wide,
) void {
    @setRuntimeSafety(false);
    var by_pattern: [8]u128 = @splat(0);
    for (0..5) |r| {
        for (0..64) |z| {
            var u: [5]u32 = undefined;
            for (&u, 0..) |*bit, x| {
                const words = block[(64 * (x + 5 * r) + z) * block_words ..][0..block_words];
                // A position of the padding block is all zeros or all ones.
                assert(words[0] == 0 or words[0] == std.math.maxInt(u64));
                for (words[1..]) |word| assert(word == words[0]);
                bit.* = @intCast(words[0] & 1);
            }
            for (0..5) |x| {
                const pattern = u[x] | u[(x + 1) % 5] << 1 | u[(x + 2) % 5] << 2;
                const w = weights[64 * (x + 5 * r) + z];
                by_pattern[pattern] ^= @as(u128, w.c1) << 64 | w.c0;
            }
        }
    }
    var totals: [48]u128 = @splat(0);
    for (by_pattern, 0..) |sum, pattern| {
        const embedding = [3]u64{
            if (pattern & 1 == 1) bits_kernels.ones else 0,
            if (pattern & 2 == 2) bits_kernels.ones else 0,
            if (pattern & 4 == 4) bits_kernels.ones else 0,
        };
        const multiply = reference.carryless_multiply_portable;
        const linear = multiply(bits_kernels.ones, embedding[0] ^ embedding[2]);
        const product: u64 = @truncate(linear ^ multiply(embedding[1], embedding[2]));
        for (&totals, 0..) |*total, c| {
            if ((product >> @intCast(c)) & 1 == 1) total.* ^= sum;
        }
    }
    const weight_pair: V2 = .{ weight.c0, weight.c1 };
    for (totals, 0..) |total, c| {
        const value: V2 = @bitCast(total);
        const product = field.product_e_unreduced(value, weight_pair);
        for (0..packs) |q| {
            const sum = &sums[48 * q + c];
            sum.* = .{ sum[0] ^ product[0], sum[1] ^ product[1] };
        }
    }
}

/// `add_weighted` of `add_rows` of `block_payloads`, bit by bit: the twin of the three.
pub fn block_sums_portable(
    block: *const [block_len]u64,
    weights: *const [bits]E,
    weight: E,
    sums: *[payload_bits]Wide,
) void {
    for (0..5) |r| {
        for (0..64) |z| {
            var e: [5][packs]u32 = undefined;
            for (0..5) |x| {
                const j = 64 * (x + 5 * r) + z;
                e[x] = bits_kernels.embed_portable(block[j * block_words ..][0..block_words]);
            }
            for (0..5) |x| {
                const j = 64 * (x + 5 * r) + z;
                const p = bits_kernels.products_portable(&e[x], &e[(x + 1) % 5], &e[(x + 2) % 5]);
                const scaled = weights[j].multiply(weight);
                for (p, 0..) |product, q| {
                    for (0..48) |c| {
                        if ((product >> @intCast(c)) & 1 == 0) continue;
                        const one: V2 = .{ 1, 0 };
                        const wide = field.product_e_unreduced(.{ scaled.c0, scaled.c1 }, one);
                        const sum = &sums[48 * q + c];
                        sum.* = .{ sum[0] ^ wide[0], sum[1] ^ wide[1] };
                    }
                }
            }
        }
    }
}

/// The buckets of `weights`: a counting sort of the positions by each digit. Upstream:
/// `Groups::new`.
pub fn groups_init(target: *Groups, weights: *const [bits]E) void {
    @setRuntimeSafety(false);
    for (&target.starts) |*starts| @memset(starts, 0);
    for (weights) |weight| {
        const bytes: [digits]u8 = @bitCast([2]u64{ weight.c0, weight.c1 });
        inline for (&target.starts, bytes) |*starts, v| starts[@as(u32, v) + 1] += 1;
    }
    var next: [digits][digit_values]u16 = undefined;
    for (&target.starts, &next) |*starts, *cursor| {
        for (0..digit_values) |v| starts[v + 1] += starts[v];
        cursor.* = starts[0..digit_values].*;
    }
    for (weights, 0..) |weight, p| {
        const bytes: [digits]u8 = @bitCast([2]u64{ weight.c0, weight.c1 });
        inline for (&target.order, &next, bytes) |*order, *cursor, v| {
            order[cursor[v]] = @intCast(p);
            cursor[v] += 1;
        }
    }
}

test "kernels: keccak gkr padding block's sums match the buckets'" {
    const gpa = std.testing.allocator;
    var random = generator.SplitMix64.init(0x9ad);
    const block = try gpa.create([block_len]u64);
    defer gpa.destroy(block);
    for (0..bits) |j| {
        const word: u64 = if (random.next() & 1 == 1) std.math.maxInt(u64) else 0;
        @memset(block[j * block_words ..][0..block_words], word);
    }
    const weights = try gpa.create([bits]E);
    defer gpa.destroy(weights);
    for (weights) |*weight| weight.* = .{ .c0 = random.next(), .c1 = random.next() };
    const groups = try gpa.create(Groups);
    defer gpa.destroy(groups);
    groups_init(groups, weights);
    const payloads = try gpa.create([bits]Part);
    defer gpa.destroy(payloads);
    var rows: [128]Part = undefined;
    const sums = try gpa.alloc(Wide, 2 * payload_bits);
    defer gpa.free(sums);
    @memset(sums, wide_zero);
    const weight: E = .{ .c0 = random.next(), .c1 = random.next() };
    block_payloads(block, payloads);
    add_rows(groups, payloads, &rows);
    add_weighted(&rows, weight, sums[0..payload_bits]);
    add_padding(block, weights, weight, sums[payload_bits..][0..payload_bits]);
    for (sums[0..payload_bits], sums[payload_bits..]) |fast, slow| {
        try std.testing.expectEqual(field.reduce_e(slow), field.reduce_e(fast));
    }
}

test "kernels: keccak gkr product sums by buckets match bit by bit" {
    const gpa = std.testing.allocator;
    var random = generator.SplitMix64.init(0xb0c);
    const block = try gpa.create([block_len]u64);
    defer gpa.destroy(block);
    random.fill(block);
    const weights = try gpa.create([bits]E);
    defer gpa.destroy(weights);
    for (weights) |*weight| weight.* = .{ .c0 = random.next(), .c1 = random.next() };
    weights[0] = .{ .c0 = std.math.maxInt(u64), .c1 = std.math.maxInt(u64) };
    weights[1] = E.zero;
    weights[2] = .{ .c0 = 0x0F0F_0F0F_0F0F_0F0F, .c1 = 0xF0F0_F0F0_F0F0_F0F0 };
    const groups = try gpa.create(Groups);
    defer gpa.destroy(groups);
    groups_init(groups, weights);
    const payloads = try gpa.create([bits]Part);
    defer gpa.destroy(payloads);
    var rows: [128]Part = undefined;
    const sums = try gpa.alloc(Wide, 2 * payload_bits);
    defer gpa.free(sums);
    @memset(sums, wide_zero);
    const weight: E = .{ .c0 = random.next(), .c1 = random.next() };
    block_payloads(block, payloads);
    add_rows(groups, payloads, &rows);
    add_weighted(&rows, weight, sums[0..payload_bits]);
    block_sums_portable(block, weights, weight, sums[payload_bits..][0..payload_bits]);
    for (sums[0..payload_bits], sums[payload_bits..]) |fast, slow| {
        const a = field.reduce_e(fast);
        const b = field.reduce_e(slow);
        try std.testing.expectEqual(b[0], a[0]);
        try std.testing.expectEqual(b[1], a[1]);
    }
}
