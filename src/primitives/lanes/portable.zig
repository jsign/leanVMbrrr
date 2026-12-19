//! Every lane operation as plain scalar code: a field lane is the scalar operation, the bit
//! transpose its masked swaps. This is the definition every vector backend is held to, bit for
//! bit, and the backend of a target without a vector carry-less multiplier.
//!
//! Upstream: `crates/prover/primitives/src/field/f192x8.rs` and `bits.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const root_field = @import("../../field.zig");
const field = @import("../field.zig");
const assert = stdx.assert;
const K = root_field.K;
const E = root_field.E;
const EUnreduced = field.EUnreduced;

/// The words that hold the 64 bytes a bit transpose works on.
pub const byte_words = 8;
/// 64 bytes, or eight words. Upstream: `[u64; 8]`.
pub const Words = [byte_words]u64;

comptime {
    assert(@import("builtin").cpu.arch.endian() == .little);
    assert(@sizeOf(Words) == 64);
    assert(@sizeOf(KLanes(8)) == 8 * @sizeOf(K));
    assert(@sizeOf(ELanes(8)) == 8 * @sizeOf(E));
}

comptime {
    // The definition does not depend on its width: at each one, a lane is the scalar operation.
    @setEvalBranchQuota(100_000);
    const y: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };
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

/// `count` elements of E. Upstream: `F192x8`.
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

        /// The elements of K, embedded. Upstream: `From<F64x8> for F192x8`.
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

        /// Multiplication by `y` in `K[y] / (y^3 + y + 1)`: one XOR per lane.
        pub fn mul_y(a: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.values, a.values) |*slot, x| {
                slot.* = .{ .c0 = x.c2, .c1 = x.c0 ^ x.c2, .c2 = x.c1 };
            }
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

        /// Deinterleaves `a` and `b` into `[even, odd]`. Upstream: `F192x8::even_odd`.
        pub fn even_odd(a: *const Lanes, b: *const Lanes) [2]Lanes {
            comptime assert(count % 2 == 0);
            const half = count / 2;
            var even: Lanes = undefined;
            var odd: Lanes = undefined;
            for (0..half) |i| {
                even.values[i] = a.values[2 * i];
                odd.values[i] = a.values[2 * i + 1];
                even.values[half + i] = b.values[2 * i];
                odd.values[half + i] = b.values[2 * i + 1];
            }
            return .{ even, odd };
        }
    };
}

/// `count` unreduced sums of products of E. Upstream: `Prod8`.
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

        /// Every lane reduced. Upstream: `reduce_lanes`.
        pub fn reduce(a: *const Lanes) ELanes(count) {
            var result: ELanes(count) = undefined;
            for (&result.values, &a.values) |*slot, *x| slot.* = x.reduce();
            return result;
        }

        /// The sum of the lanes, reduced once. Upstream: `reduce`.
        pub fn sum(a: *const Lanes) E {
            var total = EUnreduced.zero;
            for (&a.values) |*x| total = total.add(x);
            return total.reduce();
        }
    };
}

/// The 8 by 64 bit matrix of `rows`, transposed: bit `k` of byte `n` of the result is bit `n`
/// of `rows[k]`. Upstream: `bits::bit_transpose_64bytes`.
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
