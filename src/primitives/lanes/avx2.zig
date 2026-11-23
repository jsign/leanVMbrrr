//! The lanes in vector registers, for a machine with AVX2 and PCLMULQDQ but not VPCLMULQDQ: an
//! element keeps its memory layout, `[c0, c1]` in one 128-bit lane, two to a YMM register, so
//! loads, stores and sums are plain vector moves and XORs. A carry-less product is one PCLMULQDQ
//! on an XMM half, which is the scarce unit on Zen 2: an E product is Karatsuba's three, a mixed
//! product two, and a K product one. Every reduction runs on a whole YMM register, two E
//! elements or four K elements at a time. The register-level operations are the kernels of
//! `src/kernels/prover_lanes.zig`.
//!
//! A field lane of `count` elements takes this form when `count` is a multiple of four, and is
//! the portable backend's otherwise. The byte operations work on two YMM registers: nibble
//! lookups for the maps, unpacks for the word and byte transposes, and the portable backend's
//! masked swaps on both registers at once for the bit transpose.
//!
//! Every operation that issues PCLMULQDQ or PSHUFB is the portable one at comptime, where inline
//! assembly cannot run: the comptime checks of `lanes.zig` then hold the definition, and the
//! tests below hold this backend to it bit for bit.
//!
//! Upstream: `crates/stable_prover/primitives/src/field/lanes/x86.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const root_field = @import("../../field.zig");
const field = @import("../field.zig");
const instructions = @import("../../kernels/instructions.zig");
const kernel = @import("../../kernels/prover_lanes.zig");
const portable = @import("portable.zig");
const lanes = @import("../lanes.zig");
const assert = stdx.assert;
const K = root_field.K;
const E = root_field.E;
const EUnreduced = field.EUnreduced;
const Linear16 = lanes.Linear16;
const V2 = kernel.V2;
const V4 = kernel.V4;
const load_words = kernel.load_words;
const store_words = kernel.store_words;

pub const byte_words = portable.byte_words;
pub const Words = portable.Words;
pub const ByteMap = portable.ByteMap;

comptime {
    assert(@sizeOf(V4) == 32);
    assert(@sizeOf(KLanes(8)) == 8 * @sizeOf(K));
    assert(@sizeOf(ELanes(8)) == 8 * @sizeOf(E));
    assert(@sizeOf(AccLanes(8)) == 8 * @sizeOf(EUnreduced));
    assert(@sizeOf(WideLanes(8)) == 8 * @sizeOf(u128));
    assert(Words == kernel.Words);
}

comptime {
    // The register moves the lanes are built on, on known values: halves, joins and the
    // embedding of K keep every word where memory order puts it.
    const v: V4 = .{ 1, 2, 3, 4 };
    assert(kernel.low_half(v)[1] == 2);
    assert(kernel.high_half(v)[0] == 3);
    assert(kernel.join(.{ 5, 6 }, .{ 7, 8 })[2] == 7);
    assert(kernel.embed(v, false)[0] == 1);
    assert(kernel.embed(v, false)[1] == 0);
    assert(kernel.embed(v, true)[2] == 4);
    assert(kernel.embed(v, true)[3] == 0);
    // `x` times a polynomial carries bit 63 of a half's low word into its high word, and none
    // from one half to the other.
    const product = kernel.times_x(.{ 1 << 63, 0, 1 << 63, 1 });
    assert(product[0] == 0);
    assert(product[1] == 1);
    assert(product[3] == 3);
    // An unpack interleaves the low (high) quarters of each half, `a`'s first.
    const counting: [4]u64 = .{ 0x0706050403020100, 0, 0x1716151413121110, 0 };
    const bytes: kernel.Bytes32 = @bitCast(counting);
    const ones: kernel.Bytes32 = @splat(0xff);
    const interleaved: [32]u8 = kernel.unpack(u8, bytes, ones)[0];
    assert(interleaved[0] == 0x00);
    assert(interleaved[1] == 0xff);
    assert(interleaved[2] == 0x01);
    assert(interleaved[16] == 0x10);
    const words_high: [4]u64 = @bitCast(kernel.unpack(u64, bytes, ones)[1]);
    assert(words_high[0] == 0);
    assert(words_high[1] == ~@as(u64, 0));
    // Words in and out of registers keep their order.
    var words: [8]u64 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    assert(kernel.load_words(&words, 1)[0] == 4);
    kernel.store_words(&words, 0, .{ 9, 9, 9, 9 });
    assert(words[3] == 9);
    assert(words[4] == 4);
}

/// `count` elements of K, four to a register in memory order. Upstream: `F64x8`.
pub fn KLanes(comptime count: u32) type {
    if (count % 4 != 0) return portable.KLanes(count);
    return struct {
        words: [registers]V4,

        const Lanes = @This();
        const registers = count / 4;
        const Portable = portable.KLanes(count);
        pub const zero: Lanes = .{ .words = @splat(@splat(0)) };
        pub const from_array = load;

        comptime {
            // Four words to a register, in memory order, with no padding.
            assert(count % 4 == 0);
            assert(registers * 4 == count);
            assert(@sizeOf(Lanes) == count * @sizeOf(K));
            assert(@sizeOf(Lanes) == @sizeOf(Portable));
            assert(@alignOf(Lanes) >= @alignOf(K));
        }

        pub fn splat(value: K) Lanes {
            return .{ .words = @splat(@splat(value.word)) };
        }

        pub fn to_array(a: *const Lanes) [count]K {
            var result: [count]K = undefined;
            const words: *[count]u64 = @ptrCast(&result);
            for (a.words, 0..) |register, i| store_words(words, i, register);
            assert(result[0].word == a.words[0][0]);
            assert(result[count - 1].word == a.words[registers - 1][3]);
            return result;
        }

        /// The elements of `source`, which holds exactly `count`.
        pub fn load(source: []const K) Lanes {
            assert(source.len == count);
            const words: []const u64 = @ptrCast(source);
            assert(words.len == count);
            var result: Lanes = undefined;
            for (&result.words, 0..) |*register, i| register.* = load_words(words, i);
            return result;
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.words, a.words, b.words) |*slot, x, y| slot.* = x ^ y;
            return result;
        }

        /// The products `a[i] * b[i]`: the even elements' products of a register in one, the odd
        /// ones' in another, reduced together back into memory order.
        pub fn multiply(a: *const Lanes, b: *const Lanes) Lanes {
            if (@inComptime()) {
                return from_portable(Portable.multiply(&a.to_portable(), &b.to_portable()));
            }
            var result: Lanes = undefined;
            for (&result.words, a.words, b.words) |*slot, x, y| slot.* = kernel.product_k(x, y);
            return result;
        }

        fn to_portable(a: *const Lanes) Portable {
            const result = Portable.from_array(&a.to_array());
            assert(result.values[0].word == a.words[0][0]);
            return result;
        }

        fn from_portable(a: Portable) Lanes {
            const result = from_array(&a.to_array());
            assert(result.words[0][0] == a.values[0].word);
            return result;
        }
    };
}

/// `count` elements of E, two to a register in memory order. Upstream: `F128x8`.
pub fn ELanes(comptime count: u32) type {
    if (count % 4 != 0) return portable.ELanes(count);
    return struct {
        pairs: [registers]V4,

        const Lanes = @This();
        const registers = count / 2;
        const Portable = portable.ELanes(count);
        pub const zero: Lanes = .{ .pairs = @splat(@splat(0)) };
        pub const from_array = load;

        comptime {
            // Two elements to a register, each `[c0, c1]`, with no padding.
            assert(count % 4 == 0);
            assert(registers * 2 == count);
            assert(@sizeOf(Lanes) == count * @sizeOf(E));
            assert(@sizeOf(Lanes) == @sizeOf(Portable));
            assert(@sizeOf(E) == 2 * @sizeOf(u64));
        }

        pub fn splat(value: E) Lanes {
            return .{ .pairs = @splat(.{ value.c0, value.c1, value.c0, value.c1 }) };
        }

        /// The elements of K, embedded: each word with a zero above it.
        pub fn from_k(k: *const KLanes(count)) Lanes {
            var result: Lanes = undefined;
            for (&result.pairs, 0..) |*pair, p| pair.* = kernel.embed(k.words[p / 2], p % 2 == 1);
            return result;
        }

        pub fn to_array(a: *const Lanes) [count]E {
            var result: [count]E = undefined;
            a.store(&result);
            assert(result[0].c0 == a.pairs[0][0]);
            assert(result[count - 1].c1 == a.pairs[registers - 1][3]);
            return result;
        }

        /// The elements of `source`, which holds exactly `count`.
        pub fn load(source: []const E) Lanes {
            assert(source.len == count);
            const words: []const u64 = @ptrCast(source);
            assert(words.len == 2 * count);
            var result: Lanes = undefined;
            for (&result.pairs, 0..) |*register, i| register.* = load_words(words, i);
            return result;
        }

        /// Writes the elements over `target`, which holds exactly `count`.
        pub fn store(a: *const Lanes, target: []E) void {
            assert(target.len == count);
            const words: []u64 = @ptrCast(target);
            assert(words.len == 2 * count);
            for (a.pairs, 0..) |register, i| store_words(words, i, register);
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.pairs, a.pairs, b.pairs) |*slot, x, y| slot.* = x ^ y;
            return result;
        }

        /// The products `a[i] * b[i]`.
        pub fn multiply(a: *const Lanes, b: *const Lanes) Lanes {
            return a.multiply_unreduced(b).reduce();
        }

        /// The products `a[i] * b[i]`, unreduced. Upstream: `mul_unreduced`.
        pub fn multiply_unreduced(a: *const Lanes, b: *const Lanes) AccLanes(count) {
            const Result = AccLanes(count);
            if (@inComptime()) {
                return Result.from_portable(a.to_portable().multiply_unreduced(&b.to_portable()));
            }
            var result: Result = undefined;
            for (&result.pairs, a.pairs, b.pairs) |*slot, x, y| slot.* = kernel.karatsuba(x, y);
            return result;
        }

        /// The mixed products `a[i] * k[i]`. Upstream: `mul_base`.
        pub fn multiply_k(a: *const Lanes, k: *const KLanes(count)) Lanes {
            return a.multiply_k_unreduced(k).reduce();
        }

        /// The mixed products `a[i] * k[i]`, unreduced. Upstream: `mul_base_unreduced`.
        pub fn multiply_k_unreduced(a: *const Lanes, k: *const KLanes(count)) AccLanes(count) {
            const Result = AccLanes(count);
            if (@inComptime()) {
                const scalars = portable.KLanes(count).from_array(&k.to_array());
                return Result.from_portable(a.to_portable().multiply_k_unreduced(&scalars));
            }
            var result: Result = undefined;
            for (&result.pairs, a.pairs, 0..) |*slot, x, pair| {
                const words = k.words[pair / 2];
                const scalars = if (pair % 2 == 0)
                    kernel.low_half(words)
                else
                    kernel.high_half(words);
                slot.* = kernel.mixed(x, scalars);
            }
            return result;
        }

        fn to_portable(a: *const Lanes) Portable {
            const result = Portable.from_array(&a.to_array());
            assert(result.values[0].c0 == a.pairs[0][0]);
            return result;
        }

        fn from_portable(a: Portable) Lanes {
            const result = from_array(&a.to_array());
            assert(result.pairs[0][1] == a.values[0].c1);
            return result;
        }
    };
}

/// `count` unreduced sums of products of E: per register pair of elements, the 128-bit
/// coefficients of y^0 of both, then of y^1. Upstream: `Acc8`.
pub fn AccLanes(comptime count: u32) type {
    if (count % 4 != 0) return portable.AccLanes(count);
    return struct {
        pairs: [count / 2][2]V4,

        const Lanes = @This();
        const Portable = portable.AccLanes(count);
        pub const zero: Lanes = .{ .pairs = @splat(.{ @splat(0), @splat(0) }) };

        comptime {
            // Per pair of elements, the y^0 coefficients of both, then the y^1 ones: two 128-bit
            // polynomials an element, with no padding.
            assert(count % 4 == 0);
            assert(@sizeOf(Lanes) == count * @sizeOf(EUnreduced));
            assert(@sizeOf(Lanes) == @sizeOf(Portable));
            assert(@sizeOf(EUnreduced) == 2 * @sizeOf(u128));
            assert(@sizeOf([2]V4) == 2 * @sizeOf(EUnreduced));
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.pairs, a.pairs, b.pairs) |*slot, x, y| {
                slot.* = .{ x[0] ^ y[0], x[1] ^ y[1] };
            }
            return result;
        }

        /// Every lane reduced.
        pub fn reduce(a: *const Lanes) ELanes(count) {
            const Result = ELanes(count);
            if (@inComptime()) return Result.from_portable(a.to_portable().reduce());
            var result: Result = undefined;
            for (&result.pairs, a.pairs) |*slot, pair| slot.* = kernel.reduce_pair(pair);
            return result;
        }

        /// The sum of the lanes, reduced once.
        pub fn sum(a: *const Lanes) E {
            if (@inComptime()) return a.to_portable().sum();
            var total: [2]V4 = .{ @splat(0), @splat(0) };
            for (a.pairs) |pair| total = .{ total[0] ^ pair[0], total[1] ^ pair[1] };
            const reduced = kernel.reduce_sum(total);
            return .{ .c0 = reduced[0], .c1 = reduced[1] };
        }

        fn to_unreduced(a: *const Lanes) [count]EUnreduced {
            var result: [count]EUnreduced = undefined;
            for (a.pairs, 0..) |pair, p| {
                for (0..2) |half| {
                    var coefficients: [2]u128 = undefined;
                    for (&coefficients, pair) |*coefficient, register| {
                        const low: u128 = register[2 * half];
                        coefficient.* = low | @as(u128, register[2 * half + 1]) << 64;
                    }
                    result[2 * p + half] = .{ .coefficients = coefficients };
                }
            }
            assert(@as(u64, @truncate(result[0].coefficients[0])) == a.pairs[0][0][0]);
            assert(@as(u64, @truncate(result[1].coefficients[1] >> 64)) == a.pairs[0][1][3]);
            return result;
        }

        fn to_portable(a: *const Lanes) Portable {
            const result: Portable = .{ .values = a.to_unreduced() };
            assert(result.values.len == count);
            return result;
        }

        fn from_portable(a: Portable) Lanes {
            var result: Lanes = undefined;
            for (&result.pairs, 0..) |*pair, p| {
                for (pair, 0..) |*register, k| {
                    const low = a.values[2 * p].coefficients[k];
                    const high = a.values[2 * p + 1].coefficients[k];
                    register.* = .{
                        @truncate(low),  @truncate(low >> 64),
                        @truncate(high), @truncate(high >> 64),
                    };
                }
            }
            assert(result.pairs[0][0][0] == @as(u64, @truncate(a.values[0].coefficients[0])));
            assert(result.pairs[0][1][2] == @as(u64, @truncate(a.values[1].coefficients[1])));
            return result;
        }
    };
}

/// `count` sums of 128-bit carry-less products of words, two to a register in memory order, for
/// polynomials no reduction may touch. Upstream: `Wide8`.
pub fn WideLanes(comptime count: u32) type {
    if (count % 4 != 0) return portable.WideLanes(count);
    return struct {
        pairs: [count / 2]V4,

        const Lanes = @This();
        const Portable = portable.WideLanes(count);
        pub const zero: Lanes = .{ .pairs = @splat(@splat(0)) };

        comptime {
            // Two 128-bit products to a register, in memory order, with no padding.
            assert(count % 4 == 0);
            assert(@sizeOf(Lanes) == count * @sizeOf(u128));
            assert(@sizeOf(Lanes) == @sizeOf(Portable));
            assert(@sizeOf(V4) == 2 * @sizeOf(u128));
        }

        /// The carry-less products `a[i] * b[i]`. Upstream: `Wide8::mul`.
        pub fn multiply(a: *const [count]u64, b: *const [count]u64) Lanes {
            if (@inComptime()) return from_portable(Portable.multiply(a, b));
            var result: Lanes = undefined;
            for (&result.pairs, 0..) |*slot, p| {
                const x: V2 = a[2 * p ..][0..2].*;
                const y: V2 = b[2 * p ..][0..2].*;
                slot.* = kernel.product_wide(x, y);
            }
            return result;
        }

        /// The low 64 bits of the carry-less products `a[i] * b[i]`, for products known to fit.
        /// Upstream: `clmul8_low`.
        pub fn multiply_low(a: *const [count]u64, b: *const [count]u64) [count]u64 {
            if (@inComptime()) return Portable.multiply_low(a, b);
            var result: [count]u64 = undefined;
            for (0..count / 4) |q| {
                store_words(&result, q, kernel.product_low(load_words(a, q), load_words(b, q)));
            }
            return result;
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (&result.pairs, a.pairs, b.pairs) |*slot, x, y| slot.* = x ^ y;
            return result;
        }

        /// The sum of the lanes.
        pub fn sum(a: *const Lanes) u128 {
            var total: V4 = @splat(0);
            for (a.pairs) |pair| total ^= pair;
            const folded = kernel.low_half(total) ^ kernel.high_half(total);
            return @as(u128, folded[1]) << 64 | folded[0];
        }

        fn from_portable(a: Portable) Lanes {
            var result: Lanes = undefined;
            for (&result.pairs, 0..) |*pair, p| {
                const low = a.values[2 * p];
                const high = a.values[2 * p + 1];
                pair.* = .{
                    @truncate(low),  @truncate(low >> 64),
                    @truncate(high), @truncate(high >> 64),
                };
            }
            assert(result.pairs[0][0] == @as(u64, @truncate(a.values[0])));
            assert(result.pairs[0][3] == @as(u64, @truncate(a.values[1] >> 64)));
            return result;
        }
    };
}

/// Every byte of `x` through `map`: a lookup of each nibble.
pub fn map_bytes(map: *const ByteMap, x: *const Words) Words {
    // A linear map sends zero to zero.
    assert(map.nibbles[0][0] == 0);
    assert(map.nibbles[1][0] == 0);
    if (@inComptime()) return portable.map_bytes(map, x);
    return kernel.map_bytes(&map.nibbles, x);
}

/// `map` of each 16-bit field of each lane: field `f` of lane `i` goes to lane `i` of output
/// `f`. Upstream: `map_fields` of `x86.rs`.
pub fn map_fields(map: *const Linear16, x: *const Words) [4]Words {
    // A linear map sends zero to zero.
    assert(map.bytes[0][0] == 0);
    assert(map.nibbles[0][0][0] == 0);
    if (@inComptime()) return portable.map_fields(map, x);
    return kernel.map_fields(&map.nibbles, x);
}

/// Eight rows of eight words, transposed, as four 4 by 4 blocks of registers.
pub fn transpose_words(rows: *const [byte_words]Words) [byte_words]Words {
    const result = kernel.transpose_words(rows);
    assert(result[0][byte_words - 1] == rows[byte_words - 1][0]);
    assert(result[byte_words - 1][0] == rows[0][byte_words - 1]);
    return result;
}

/// The 8 by 64 bit matrix of `rows`, transposed: bit `k` of byte `n` of the result is bit `n`
/// of `rows[k]`.
pub fn transpose_bits(rows: *const Words) Words {
    const result = kernel.transpose_bits(rows);
    assert(result[0] & 1 == rows[0] & 1);
    assert(result[7] >> 63 == rows[7] >> 63);
    return result;
}

/// Sixteen rows of 64 bytes, transposed: byte `b` of output `n` is byte `n` of `rows[b]`.
/// Upstream: `transpose_bytes` of `x86.rs`.
pub fn transpose_bytes(rows: *const [16]Words) [64]u128 {
    const result = kernel.transpose_bytes(rows);
    assert(@as(u8, @truncate(result[0])) == @as(u8, @truncate(rows[0][0])));
    assert(@as(u8, @truncate(result[63] >> 120)) == @as(u8, @truncate(rows[15][7] >> 56)));
    return result;
}

fn random_words(state: *u64, target: []u64) void {
    assert(target.len > 0);
    for (target) |*word| {
        state.* +%= 0x9e37_79b9_7f4a_7c15;
        var z = state.*;
        z = (z ^ (z >> 30)) *% 0xbf58_476d_1ce4_e5b9;
        z = (z ^ (z >> 27)) *% 0x94d0_49bb_1331_11eb;
        word.* = z ^ (z >> 31);
    }
    // Corners of the reduction: every bit of the top nibble, and the whole word.
    target[0] = std.math.maxInt(u64);
    if (target.len > 3) target[3] = 0xF000_0000_0000_0000;
    assert(target[0] == std.math.maxInt(u64));
}

test "primitives: the AVX2 field lanes are the portable ones, bit for bit" {
    if (instructions.tier != .avx2) return error.SkipZigTest;
    var state: u64 = 0xa5a5;
    inline for (.{ 4, 8, 16 }) |count| {
        const P = struct {
            const k = portable.KLanes(count);
            const e = portable.ELanes(count);
        };
        for (0..300) |_| {
            var words: [6 * count]u64 = undefined;
            random_words(&state, &words);
            const a: *const [count]E = @ptrCast(words[0 .. 2 * count]);
            const b: *const [count]E = @ptrCast(words[2 * count .. 4 * count]);
            const k: *const [count]K = @ptrCast(words[4 * count .. 5 * count]);
            const l: *const [count]K = @ptrCast(words[5 * count .. 6 * count]);
            const va = ELanes(count).from_array(a);
            const vb = ELanes(count).from_array(b);
            const vk = KLanes(count).from_array(k);
            const vl = KLanes(count).from_array(l);
            const pa = P.e.from_array(a);
            const pb = P.e.from_array(b);
            const pk = P.k.from_array(k);
            const pl = P.k.from_array(l);
            try expect_k(&pk.multiply(&pl).to_array(), &vk.multiply(&vl).to_array());
            try expect_k(&pk.add(&pl).to_array(), &vk.add(&vl).to_array());
            try expect_e(&P.e.from_k(&pk).to_array(), &ELanes(count).from_k(&vk).to_array());
            try expect_e(&pa.multiply(&pb).to_array(), &va.multiply(&vb).to_array());
            try expect_e(&pa.multiply_k(&pk).to_array(), &va.multiply_k(&vk).to_array());
            const sum_p = pa.multiply_unreduced(&pb).add(&pb.multiply_k_unreduced(&pl));
            const sum_v = va.multiply_unreduced(&vb).add(&vb.multiply_k_unreduced(&vl));
            try expect_e(&sum_p.reduce().to_array(), &sum_v.reduce().to_array());
            try std.testing.expect(sum_p.sum().equal(sum_v.sum()));
            const p_words: *const [count]u64 = @ptrCast(k);
            const q_words: *const [count]u64 = @ptrCast(l);
            const wide_p = portable.WideLanes(count).multiply(p_words, q_words);
            const wide_v = WideLanes(count).multiply(p_words, q_words);
            try std.testing.expectEqual(wide_p.sum(), wide_v.sum());
            try std.testing.expectEqual(
                wide_p.add(&portable.WideLanes(count).multiply(q_words, q_words)).sum(),
                wide_v.add(&WideLanes(count).multiply(q_words, q_words)).sum(),
            );
            try std.testing.expectEqualSlices(
                u64,
                &portable.WideLanes(count).multiply_low(p_words, q_words),
                &WideLanes(count).multiply_low(p_words, q_words),
            );
        }
    }
}

fn expect_k(want: []const K, got: []const K) !void {
    assert(want.len == got.len);
    assert(want.len > 0);
    for (want, got) |x, y| try std.testing.expectEqual(x.word, y.word);
}

fn expect_e(want: []const E, got: []const E) !void {
    assert(want.len == got.len);
    assert(want.len > 0);
    for (want, got) |x, y| try std.testing.expect(x.equal(y));
}

test "primitives: the AVX2 byte operations are the portable ones, bit for bit" {
    if (instructions.tier != .avx2) return error.SkipZigTest;
    var state: u64 = 0xb17e;
    var linear: Linear16 = undefined;
    for (0..500) |_| {
        var x: Words = undefined;
        random_words(&state, &x);
        var images: [2]u64 = undefined;
        random_words(&state, &images);
        const byte_map = ByteMap.init(@bitCast(images[1]));
        try std.testing.expectEqualSlices(
            u64,
            &portable.map_bytes(&byte_map, &x),
            &map_bytes(&byte_map, &x),
        );
        var images16: [16]u32 = undefined;
        var image_words: [16]u64 = undefined;
        random_words(&state, &image_words);
        for (&images16, image_words) |*image, word| image.* = @truncate(word);
        linear.init(&images16);
        const want_fields = portable.map_fields(&linear, &x);
        const got_fields = map_fields(&linear, &x);
        for (want_fields, got_fields) |want, got| {
            try std.testing.expectEqualSlices(u64, &want, &got);
        }
        try std.testing.expectEqualSlices(u64, &portable.transpose_bits(&x), &transpose_bits(&x));
        var rows: [16]Words = undefined;
        for (&rows) |*row| random_words(&state, row);
        const want_words = portable.transpose_words(rows[0..8]);
        const got_words = transpose_words(rows[0..8]);
        for (want_words, got_words) |want, got| try std.testing.expectEqualSlices(u64, &want, &got);
        try std.testing.expectEqualSlices(
            u128,
            &portable.transpose_bytes(&rows),
            &transpose_bytes(&rows),
        );
    }
}
