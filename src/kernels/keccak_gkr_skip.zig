//! The skip's kernel: over a block, the four bit-level rounds' sums at every mixed point, by
//! carry-less products two slices to a register.
//!
//! The summand at a point of `{0, 1, infinity}^4` with a coordinate at infinity keeps only
//! `sum over positions j of weights[j] * S[j + 1] * S[j + 2]`, `S` a group's packs extended to
//! the point. Over a row of five positions, which chi mixes cyclically, that is
//!
//!     e[2] (w[0] e[1] + w[1] e[3]) + e[4] (w[2] e[3] + w[3] e[0]) + w[4] (e[0] e[1])
//!
//! whose two cofactors are linear in the values, so they are multiplied out on the group's packs
//! and extended like them, three words each. A register holds one value at two slices `z` and
//! `z + 1`, a word each, so an extension is a sum of registers and a product two lanes'.
//!
//! The weights are polynomials in `s` of two words, so each sum is a polynomial of three words
//! (`get`), which the caller weighs by its group and evaluates at `s`.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/skip_clmul.rs` (`SkipBlock`, its AVX2 and
//! PCLMULQDQ arm without GFNI), `kernels.rs` (`extend_group`, `mixed_points`, `slot`,
//! `skip_row_portable`), and `clmul.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const bits_kernels = @import("keccak_gkr_bits.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V2 = instructions.V2;
const tier = instructions.tier;
const clmul = instructions.carryless_multiply;

const packs = bits_kernels.packs;
const block_words = bits_kernels.block_words;
const bits = 1600;
const block_len = bits * block_words;
/// Packs a group holds, and the rounds that bind them. Upstream's are sixteen and four: three
/// rounds take fewer products here, a group's mixed points being 19 of 27 where they are 65 of
/// 81, and the table its rows fold has twice the rows.
pub const group = 8;
pub const skip = 3;
/// Points of `{0, 1, infinity}^skip`, and those with a coordinate at infinity. Upstream:
/// `TERNARY`, `MIXED`.
pub const ternary_count = 27;
pub const mixed = ternary_count - group;
/// The groups of a block position, and their mixed points. Upstream: `2 * MIXED`.
pub const groups = packs / group;
pub const slots = groups * mixed;
/// Words of a cofactor, a weight of two words times an embedding. Upstream: `WORDS`.
const words = 3;

comptime {
    assert(std.math.pow(u32, 3, skip) == ternary_count);
    assert(1 << skip == group);
    assert(groups * group == packs);
    // A cofactor's top word times an embedding stays below a word's carry.
    assert(2 * (24 - 1) <= 64);
}

/// The slot of output `i` of group `g`'s extension. Upstream: `slot`.
pub fn slot(g: u32, i: u32) u32 {
    return mixed * g + i;
}

/// The ternary index of each output of `extend`: variable `k`'s point is its `k`-th digit, with
/// infinity as 2. The outputs are the binary points of the new vector, every vector's low mixed
/// points, then every vector's sum. Upstream: `mixed_points`, `HIGH`, `LOW_MIXED`.
pub const mixed_points: [mixed]u8 = blk: {
    const low_mixed = [4][2]u8{ .{ 2, 0 }, .{ 2, 1 }, .{ 0, 2 }, .{ 1, 2 } };
    var points: [mixed]u8 = undefined;
    for (&points, 0..) |*point, i| {
        const low: [2]u8, const top: u8 = if (i < 4)
            .{ .{ i & 1, i >> 1 }, 2 }
        else if (i < 16)
            .{ low_mixed[(i - 4) % 4], (i - 4) / 4 }
        else
            .{ .{ 2, 2 }, i - 16 };
        point.* = low[0] + 3 * low[1] + 9 * top;
    }
    break :blk points;
};

/// A block's sums, and what one row and slice pair stages.
pub const Skip = struct {
    /// Per slot and word offset, the sum of the products there: the even slices' and the odd
    /// ones' added.
    acc: [slots][words]V2,
    /// Per position of a row, each of its packs at the two slices.
    packs: [5][packs]V2,
    /// Per cofactor and word, its values on the group's packs.
    cofactors: [2][words][group]V2,
    /// Per output of the extension, the cofactors' factors `e[2]` and `e[4]`.
    factors: [mixed][2]V2,
};

/// The polynomials of three words at each slot: the sum of each slot's partial products.
pub fn get(skip_block: *const Skip, i: u32) [words]u64 {
    var out: [words + 1]u64 = @splat(0);
    for (skip_block.acc[i], 0..) |partial, k| {
        out[k] ^= partial[0];
        out[k + 1] ^= partial[1];
    }
    // The sums have degree below 192: a weight's 128 bits and a product's 47.
    return out[0..words].*;
}

/// Sum a block at the position weights `weights`, word `k` of position `j` at `weights[k][j]`.
pub fn run(skip_block: *Skip, block: *const [block_len]u64, weights: *const [2][bits]u64) void {
    @setRuntimeSafety(false);
    if (tier == .portable) return run_portable(skip_block, block, weights);
    skip_block.acc = @splat(@splat(@splat(0)));
    for (0..5) |r| {
        var z: u32 = 0;
        while (z < 64) : (z += 2) {
            var w: [5][2]V2 = undefined;
            inline for (0..5) |x| {
                const j = 64 * (x + 5 * r) + z;
                const even = bits_kernels.embed(block[j * block_words ..][0..block_words]);
                const odd = bits_kernels.embed(block[(j + 1) * block_words ..][0..block_words]);
                inline for (&skip_block.packs[x], even, odd) |*value, a, b| value.* = .{ a, b };
                inline for (0..2) |k| w[x][k] = weights[k][j..][0..2].*;
            }
            inline for (0..groups) |g| run_group(skip_block, g, &w);
        }
    }
}

/// A cofactor `wa * a + wb * b` on two slices' values, a register per word.
inline fn cofactor(a: V2, wa: *const [2]V2, b: V2, wb: *const [2]V2) [words]V2 {
    var low: [2]V2 = undefined;
    var high: [2]V2 = undefined;
    inline for (0..2) |k| {
        const even = clmul(a, wa[k], 0x00) ^ clmul(b, wb[k], 0x00);
        const odd = clmul(a, wa[k], 0x11) ^ clmul(b, wb[k], 0x11);
        low[k] = .{ even[0], odd[0] };
        high[k] = .{ even[1], odd[1] };
    }
    return .{ low[0], high[0] ^ low[1], high[1] };
}

/// Adds group `g` of the packs `run` staged, at the row's weights `w`.
fn run_group(skip_block: *Skip, comptime g: u32, w: *const [5][2]V2) void {
    @setRuntimeSafety(false);
    @setEvalBranchQuota(100_000);
    const e = &skip_block.packs;
    const base = group * g;
    for (0..group) |q| {
        const values = [2][words]V2{
            cofactor(e[1][base + q], &w[0], e[3][base + q], &w[1]),
            cofactor(e[3][base + q], &w[2], e[0][base + q], &w[3]),
        };
        inline for (0..2) |c| {
            inline for (0..words) |k| skip_block.cofactors[c][k][q] = values[c][k];
        }
    }
    // The values' walk keeps the cofactors' factors and sums the last term, of two words.
    const sources = [4]*const [group]V2{
        e[0][base..][0..group], e[1][base..][0..group],
        e[2][base..][0..group], e[4][base..][0..group],
    };
    var values_sink: ValuesSink = .{ .skip = skip_block, .g = g, .w = &w[4] };
    extend(4, sources, &values_sink);
    inline for (0..words) |k| {
        const cofactors = [2]*const [group]V2{
            &skip_block.cofactors[0][k],
            &skip_block.cofactors[1][k],
        };
        var sink: CofactorSink = .{ .skip = skip_block, .g = g, .k = k };
        extend(2, cofactors, &sink);
    }
}

const ValuesSink = struct {
    skip: *Skip,
    g: u32,
    w: *const [2]V2,

    inline fn put(sink: *ValuesSink, comptime i: u32, values: [4]V2) void {
        sink.skip.factors[i] = .{ values[2], values[3] };
        const even = clmul(values[0], values[1], 0x00);
        const odd = clmul(values[0], values[1], 0x11);
        const products: V2 = .{ even[0], odd[0] };
        const acc = &sink.skip.acc[slot(sink.g, i)];
        inline for (0..2) |k| {
            acc[k] ^= clmul(products, sink.w[k], 0x00) ^ clmul(products, sink.w[k], 0x11);
        }
    }
};

const CofactorSink = struct {
    skip: *Skip,
    g: u32,
    k: u32,

    inline fn put(sink: *CofactorSink, comptime i: u32, values: [2]V2) void {
        const factors = sink.skip.factors[i];
        const acc = &sink.skip.acc[slot(sink.g, i)][sink.k];
        acc.* ^= clmul(factors[0], values[0], 0x00) ^ clmul(factors[0], values[0], 0x11) ^
            clmul(factors[1], values[1], 0x00) ^ clmul(factors[1], values[1], 0x11);
    }
};

/// Extend `count` groups' values on the binary cube to the mixed points of `{0, 1, infinity}^3`:
/// along each variable, the value at infinity is the sum of the two others. The values are two
/// vectors of four, the high variable across the vectors and the low two within them. Across,
/// there are three vectors, one of them new. Within each of the three, the low variables have
/// five mixed points: four filling a vector, and the sum of all four. The outputs, which
/// `sink.put` takes, are the new vector's binary points, every vector's four low mixed points,
/// then every vector's sum. Upstream: `extend_group`, on two variables more.
inline fn extend(comptime count: u32, v: [count]*const [group]V2, sink: anytype) void {
    inline for (0..3) |k| {
        var w: [4][count]V2 = undefined;
        inline for (0..4) |l| {
            inline for (0..count) |f| {
                const x = v[f];
                w[l][f] = switch (k) {
                    0, 1 => x[4 * k + l],
                    else => x[l] ^ x[4 + l],
                };
            }
        }
        if (k == 2) {
            inline for (0..4) |l| sink.put(l, w[l]);
        }
        var low: [4][count]V2 = undefined;
        inline for (0..count) |f| {
            low[0][f] = w[0][f] ^ w[1][f];
            low[1][f] = w[2][f] ^ w[3][f];
            low[2][f] = w[0][f] ^ w[2][f];
            low[3][f] = w[1][f] ^ w[3][f];
        }
        inline for (0..4) |l| sink.put(4 + 4 * k + l, low[l]);
        var all: [count]V2 = undefined;
        inline for (0..count) |f| all[f] = low[0][f] ^ low[1][f];
        sink.put(16 + k, all);
    }
}

/// The extension of one group's values, as `extend` orders its outputs: the twin of `extend`.
fn extend_portable(v: *const [group]u64, out: *[mixed]u64) void {
    for (out, mixed_points) |*value, point| {
        var digits: [skip]u32 = undefined;
        for (&digits, 0..) |*digit, k| digit.* = (point / std.math.pow(u32, 3, @intCast(k))) % 3;
        var sum: u64 = 0;
        for (v, 0..) |x, q| {
            var inside = true;
            for (digits, 0..) |digit, k| {
                if (digit != 2 and digit != (q >> @intCast(k)) & 1) inside = false;
            }
            if (inside) sum ^= x;
        }
        value.* = sum;
    }
}

/// `run` position by position, each term of each row its own products: the twin of `run`.
/// Upstream: `skip_block_portable`, `skip_row_portable`.
pub fn run_portable(
    skip_block: *Skip,
    block: *const [block_len]u64,
    weights: *const [2][bits]u64,
) void {
    skip_block.acc = @splat(@splat(@splat(0)));
    for (0..5) |r| {
        for (0..64) |z| {
            var extended: [5][slots]u64 = undefined;
            for (0..5) |x| {
                const j = 64 * (x + 5 * r) + z;
                const e = bits_kernels.embed_portable(block[j * block_words ..][0..block_words]);
                for (0..groups) |g| {
                    var values: [group]u64 = undefined;
                    for (&values, e[group * g ..][0..group]) |*value, embedding| {
                        value.* = embedding;
                    }
                    var out: [mixed]u64 = undefined;
                    extend_portable(&values, &out);
                    for (out, 0..) |value, i| extended[x][slot(@intCast(g), @intCast(i))] = value;
                }
            }
            for (0..5) |x| {
                const j = 64 * (x + 5 * r) + z;
                for (0..slots) |p| {
                    const product: u64 = @truncate(reference.carryless_multiply_portable(
                        extended[(x + 1) % 5][p],
                        extended[(x + 2) % 5][p],
                    ));
                    for (0..2) |k| {
                        const term = reference.carryless_multiply_portable(product, weights[k][j]);
                        skip_block.acc[p][k] ^= @as(V2, @bitCast(term));
                    }
                }
            }
        }
    }
}

/// `total[i] += get(i) * weight` for the `mixed` slots of group `g`: five words each.
pub fn add_weighted(skip_block: *const Skip, g: u32, weight: [2]u64, total: *[mixed][5]u64) void {
    @setRuntimeSafety(false);
    for (total, 0..) |*sum, i| {
        const value = get(skip_block, slot(g, @intCast(i)));
        for (value, 0..) |a, k| {
            for (weight, 0..) |b, m| {
                const product: V2 = @bitCast(reference.multiply_wide(a, b));
                sum[k + m] ^= product[0];
                sum[k + m + 1] ^= product[1];
            }
        }
    }
}

test "kernels: keccak gkr skip sums match the position by position twin" {
    const gpa = std.testing.allocator;
    var random = generator.SplitMix64.init(32);
    const block = try gpa.create([block_len]u64);
    defer gpa.destroy(block);
    const weights = try gpa.create([2][bits]u64);
    defer gpa.destroy(weights);
    const fast = try gpa.create(Skip);
    defer gpa.destroy(fast);
    const slow = try gpa.create(Skip);
    defer gpa.destroy(slow);
    // Random weights, then all-ones ones, of full degree, each over random blocks.
    for (0..2) |dense| {
        for (&weights[0], &weights[1]) |*low, *high| {
            low.* = if (dense == 1) std.math.maxInt(u64) else random.next();
            high.* = if (dense == 1) std.math.maxInt(u64) else random.next();
        }
        for (0..2) |_| {
            random.fill(block);
            run(fast, block, weights);
            run_portable(slow, block, weights);
            for (0..slots) |i| {
                const want = get(slow, @intCast(i));
                try std.testing.expectEqualSlices(u64, &want, &get(fast, @intCast(i)));
            }
        }
    }
}

test "kernels: keccak gkr extension follows the ternary digits" {
    var seen: [ternary_count]bool = @splat(false);
    for (mixed_points) |point| {
        try std.testing.expect(!seen[point]);
        seen[point] = true;
        var has_infinity = false;
        var rest: u32 = point;
        for (0..skip) |_| {
            if (rest % 3 == 2) has_infinity = true;
            rest /= 3;
        }
        try std.testing.expect(has_infinity);
    }
    var random = generator.SplitMix64.init(31);
    var values: [group]V2 = undefined;
    for (&values) |*value| value.* = .{ random.next(), random.next() };
    var low: [group]u64 = undefined;
    for (&low, values) |*word, value| word.* = value[0];
    var want: [mixed]u64 = undefined;
    extend_portable(&low, &want);
    var sink: TestSink = .{ .out = undefined };
    extend(1, .{&values}, &sink);
    for (want, sink.out) |a, b| try std.testing.expectEqual(a, b[0]);
}

const TestSink = struct {
    out: [mixed]V2,

    inline fn put(sink: *TestSink, comptime i: u32, values: [1]V2) void {
        sink.out[i] = values[0];
    }
};
