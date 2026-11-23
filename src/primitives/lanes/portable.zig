//! Every lane operation as plain scalar code: a field lane is the scalar operation, a byte
//! operation its loop. This is the definition every vector backend is held to, bit for bit, and
//! the backend of a target without a vector carry-less multiplier.
//!
//! The field lanes take their width as a comptime parameter. The byte operations work on 64
//! bytes held as eight words, which is their shape and not a width.
//!
//! Upstream: `crates/stable_prover/primitives/src/field/lanes/portable.rs`. Its `mul_wide` is
//! `multiply_wide` of `src/field.zig`, and its one product of E is `E.multiply` there.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const root_field = @import("../../field.zig");
const field = @import("../field.zig");
const lanes = @import("../lanes.zig");
const assert = stdx.assert;
const K = root_field.K;
const E = root_field.E;
const EUnreduced = field.EUnreduced;
const Linear16 = lanes.Linear16;

/// The words that hold the 64 bytes a byte operation works on.
pub const byte_words = 8;
/// 64 bytes, or eight words. Upstream: `[u64; 8]`.
pub const Words = [byte_words]u64;

comptime {
    // A byte operation reads a word's bytes in memory order, low byte first.
    assert(@import("builtin").cpu.arch.endian() == .little);
    assert(@sizeOf(Words) == 64);
    assert(@sizeOf(KLanes(8)) == 8 * @sizeOf(K));
    assert(@sizeOf(ELanes(8)) == 8 * @sizeOf(E));
}

comptime {
    // The definition does not depend on its width: at each one, a lane is the scalar operation.
    @setEvalBranchQuota(100_000);
    const y: E = .{ .c0 = 0, .c1 = 1 };
    const g = K.generator;
    for ([_]u32{ 1, 2, 3 }) |count| {
        const elements = ELanes(count).splat(y);
        const scalars = KLanes(count).splat(g);
        const last = count - 1;
        assert(scalars.to_array()[last].word == g.word);
        assert(scalars.add(&scalars).to_array()[last].word == 0);
        assert(scalars.multiply(&scalars).to_array()[last].word == g.multiply(g).word);
        assert(elements.add(&ELanes(count).zero).to_array()[last].equal(y));
        assert(elements.multiply(&elements).to_array()[last].equal(y.multiply(y)));
        assert(elements.multiply_k(&scalars).to_array()[last].equal(y.multiply_k(g)));
        // An odd number of equal products sums to one of them, an even number to zero.
        const sum = elements.multiply_unreduced(&elements).add(&AccLanes(count).zero).sum();
        assert(sum.equal(if (count % 2 == 1) y.multiply(y) else E.zero));
        const words: [count]u64 = @splat(1 << 63);
        const wide = WideLanes(count).multiply(&words, &words);
        assert(wide.add(&wide).sum() == 0);
        assert(wide.sum() == if (count % 2 == 1) @as(u128, 1) << 126 else 0);
        assert(WideLanes(count).multiply_low(&words, &words)[last] == 0);
    }
}

/// `count` elements of K. Upstream: `F64x8`.
pub fn KLanes(comptime count: u32) type {
    return struct {
        values: [count]K,

        const Lanes = @This();
        pub const zero: Lanes = .{ .values = @splat(K.zero) };

        comptime {
            assert(count >= 1);
        }

        pub fn splat(value: K) Lanes {
            return .{ .values = @splat(value) };
        }

        pub fn from_array(values: *const [count]K) Lanes {
            return .{ .values = values.* };
        }

        pub fn to_array(a: *const Lanes) [count]K {
            return a.values;
        }

        /// The elements of `source`, which holds exactly `count`.
        pub fn load(source: []const K) Lanes {
            assert(source.len == count);
            return .{ .values = source[0..count].* };
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.values, a.values, b.values) |*slot, x, y| slot.* = x.add(y);
            return result;
        }

        /// The products `a[i] * b[i]`.
        pub fn multiply(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.values, a.values, b.values) |*slot, x, y| slot.* = x.multiply(y);
            return result;
        }
    };
}

/// `count` elements of E. Upstream: `F128x8`.
pub fn ELanes(comptime count: u32) type {
    return struct {
        values: [count]E,

        const Lanes = @This();
        pub const zero: Lanes = .{ .values = @splat(E.zero) };

        comptime {
            assert(count >= 1);
        }

        pub fn splat(value: E) Lanes {
            return .{ .values = @splat(value) };
        }

        pub fn from_array(values: *const [count]E) Lanes {
            return .{ .values = values.* };
        }

        /// The elements of K, embedded. Upstream: `From<F64x8> for F128x8`.
        pub fn from_k(k: *const KLanes(count)) Lanes {
            var result: Lanes = undefined;
            for (&result.values, k.values) |*slot, value| slot.* = E.from_k(value);
            return result;
        }

        pub fn to_array(a: *const Lanes) [count]E {
            return a.values;
        }

        /// The elements of `source`, which holds exactly `count`.
        pub fn load(source: []const E) Lanes {
            assert(source.len == count);
            return .{ .values = source[0..count].* };
        }

        /// Writes the elements over `target`, which holds exactly `count`.
        pub fn store(a: *const Lanes, target: []E) void {
            assert(target.len == count);
            target[0..count].* = a.values;
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.values, a.values, b.values) |*slot, x, y| slot.* = x.add(y);
            return result;
        }

        /// The products `a[i] * b[i]`.
        pub fn multiply(a: *const Lanes, b: *const Lanes) Lanes {
            return a.multiply_unreduced(b).reduce();
        }

        /// The products `a[i] * b[i]`, unreduced. Upstream: `mul_unreduced`.
        pub fn multiply_unreduced(a: *const Lanes, b: *const Lanes) AccLanes(count) {
            var result: AccLanes(count) = undefined;
            for (&result.values, a.values, b.values) |*slot, x, y| {
                slot.* = EUnreduced.multiply(x, y);
            }
            return result;
        }

        /// The mixed products `a[i] * k[i]`. Upstream: `mul_base`.
        pub fn multiply_k(a: *const Lanes, k: *const KLanes(count)) Lanes {
            return a.multiply_k_unreduced(k).reduce();
        }

        /// The mixed products `a[i] * k[i]`, unreduced. Upstream: `mul_base_unreduced`.
        pub fn multiply_k_unreduced(a: *const Lanes, k: *const KLanes(count)) AccLanes(count) {
            var result: AccLanes(count) = undefined;
            for (&result.values, a.values, k.values) |*slot, x, y| {
                slot.* = EUnreduced.multiply_k(x, y);
            }
            return result;
        }
    };
}

/// `count` unreduced sums of products of E. Upstream: `Acc8`.
pub fn AccLanes(comptime count: u32) type {
    return struct {
        values: [count]EUnreduced,

        const Lanes = @This();
        pub const zero: Lanes = .{ .values = @splat(EUnreduced.zero) };

        comptime {
            assert(count >= 1);
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.values, &a.values, &b.values) |*slot, *x, *y| slot.* = x.add(y);
            return result;
        }

        /// Every lane reduced.
        pub fn reduce(a: *const Lanes) ELanes(count) {
            var result: ELanes(count) = undefined;
            for (&result.values, &a.values) |*slot, *x| slot.* = x.reduce();
            return result;
        }

        /// The sum of the lanes, reduced once.
        pub fn sum(a: *const Lanes) E {
            var total = EUnreduced.zero;
            for (&a.values) |*x| total = total.add(x);
            return total.reduce();
        }
    };
}

/// `count` sums of 128-bit carry-less products of words, for polynomials no reduction may
/// touch. Upstream: `Wide8`.
pub fn WideLanes(comptime count: u32) type {
    return struct {
        values: [count]u128,

        const Lanes = @This();
        pub const zero: Lanes = .{ .values = @splat(0) };

        comptime {
            assert(count >= 1);
        }

        /// The carry-less products `a[i] * b[i]`. Upstream: `Wide8::mul`.
        pub fn multiply(a: *const [count]u64, b: *const [count]u64) Lanes {
            var result: Lanes = undefined;
            for (&result.values, a, b) |*slot, x, y| slot.* = root_field.multiply_wide(x, y);
            return result;
        }

        /// The low 64 bits of the carry-less products `a[i] * b[i]`, for products known to fit.
        /// Upstream: `clmul8_low`.
        pub fn multiply_low(a: *const [count]u64, b: *const [count]u64) [count]u64 {
            var result: [count]u64 = undefined;
            for (&result, a, b) |*slot, x, y| slot.* = @truncate(root_field.multiply_wide(x, y));
            return result;
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.values, a.values, b.values) |*slot, x, y| slot.* = x ^ y;
            return result;
        }

        /// The sum of the lanes.
        pub fn sum(a: *const Lanes) u128 {
            var total: u128 = 0;
            for (a.values) |x| total ^= x;
            return total;
        }
    };
}

/// A map of bytes that is linear over GF(2), as the images of the sixteen values of the low
/// nibble and of the high one.
pub const ByteMap = struct {
    nibbles: [2][16]u8,

    /// The map sending bit `c` to `images[c]`. Upstream: `ByteMap::new`.
    pub fn init(images: [8]u8) ByteMap {
        var nibbles: [2][16]u8 = @splat(@splat(0));
        for (images, 0..) |image, c| {
            for (0..16) |v| {
                if ((v >> @intCast(c % 4)) & 1 == 1) nibbles[c / 4][v] ^= image;
            }
        }
        assert(nibbles[0][0] == 0);
        assert(nibbles[1][0] == 0);
        assert(nibbles[0][1] == images[0]);
        assert(nibbles[1][8] == images[7]);
        return .{ .nibbles = nibbles };
    }
};

/// Every byte of `x` through `map`.
pub fn map_bytes(map: *const ByteMap, x: *const Words) Words {
    // A linear map sends zero to zero.
    assert(map.nibbles[0][0] == 0);
    assert(map.nibbles[1][0] == 0);
    var result: Words = undefined;
    for (std.mem.asBytes(&result), std.mem.asBytes(x)) |*slot, byte| {
        slot.* = map.nibbles[0][byte & 15] ^ map.nibbles[1][byte >> 4];
    }
    return result;
}

/// `map` of each 16-bit field of each lane: field `f` of lane `i` goes to lane `i` of output
/// `f`.
pub fn map_fields(map: *const Linear16, x: *const Words) [4]Words {
    // A linear map sends zero to zero.
    assert(map.bytes[0][0] == 0);
    assert(map.bytes[1][0] == 0);
    var result: [4]Words = undefined;
    for (&result, 0..) |*output, f| {
        for (output, x) |*slot, word| slot.* = map.apply(@truncate(word >> @intCast(16 * f)));
    }
    return result;
}

/// Eight rows of eight words, transposed.
pub fn transpose_words(rows: *const [byte_words]Words) [byte_words]Words {
    var result: [byte_words]Words = undefined;
    for (&result, 0..) |*output, c| {
        for (output, rows) |*slot, *row| slot.* = row[c];
    }
    assert(result[0][byte_words - 1] == rows[byte_words - 1][0]);
    assert(result[byte_words - 1][0] == rows[0][byte_words - 1]);
    return result;
}

/// The 8 by 64 bit matrix of `rows`, transposed: bit `k` of byte `n` of the result is bit `n`
/// of `rows[k]`. Each word's bytes are gathered by row, then each 8 by 8 block is transposed in
/// place, both by swaps of masked shifts.
pub fn transpose_bits(rows: *const Words) Words {
    comptime assert(byte_words == 8);
    // After this pass, byte `k` of word `c` is byte `c` of row `k`.
    var words = rows.*;
    const gathers = [_]struct { step: u32, mask: u64 }{
        .{ .step = 4, .mask = 0x0000_0000_ffff_ffff },
        .{ .step = 2, .mask = 0x0000_ffff_0000_ffff },
        .{ .step = 1, .mask = 0x00ff_00ff_00ff_00ff },
    };
    for (gathers) |gather| {
        for (0..byte_words) |i| {
            if (i & gather.step != 0) continue;
            const shift: u6 = @intCast(8 * gather.step);
            const swap = ((words[i] >> shift) ^ words[i + gather.step]) & gather.mask;
            words[i + gather.step] ^= swap;
            words[i] ^= swap << shift;
        }
    }
    // Bit `k` of byte `b` swaps with bit `b` of byte `k`.
    const blocks = [_]struct { shift: u6, mask: u64 }{
        .{ .shift = 7, .mask = 0x00aa_00aa_00aa_00aa },
        .{ .shift = 14, .mask = 0x0000_cccc_0000_cccc },
        .{ .shift = 28, .mask = 0x0000_0000_f0f0_f0f0 },
    };
    for (&words) |*word| {
        for (blocks) |block| {
            const swap = (word.* ^ (word.* >> block.shift)) & block.mask;
            word.* ^= swap ^ (swap << block.shift);
        }
    }
    // A transposition moves bits and loses none.
    assert(count_ones(&words) == count_ones(rows));
    assert(words[0] & 1 == rows[0] & 1);
    return words;
}

fn count_ones(words: *const Words) u32 {
    var total: u32 = 0;
    for (words) |word| total += @popCount(word);
    assert(total <= 64 * byte_words);
    return total;
}

/// Sixteen rows of 64 bytes, transposed: byte `b` of output `n` is byte `n` of `rows[b]`.
pub fn transpose_bytes(rows: *const [16]Words) [64]u128 {
    var result: [64]u128 = undefined;
    for (&result, 0..) |*output, n| {
        var bytes: [16]u8 = undefined;
        for (&bytes, rows) |*slot, *row| slot.* = std.mem.asBytes(row)[n];
        output.* = std.mem.readInt(u128, &bytes, .little);
    }
    assert(@as(u8, @truncate(result[0])) == @as(u8, @truncate(rows[0][0])));
    assert(@as(u8, @truncate(result[63] >> 120)) == @as(u8, @truncate(rows[15][7] >> 56)));
    return result;
}
