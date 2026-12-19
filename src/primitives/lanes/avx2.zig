//! The lanes in vector registers, for a machine with AVX2 and PCLMULQDQ but not VPCLMULQDQ: an
//! `ELanes` holds its three limbs in SoA form (`c[0]`, `c[1]`, `c[2]`, four elements per YMM
//! register), so sums, splats, `from_k`, and `even_odd` are plain vector operations, Karatsuba
//! forms `a0^a1`, `a0^a2`, `a1^a2` in YMM XORs, and every reduction runs on a whole YMM register
//! with zero cross-lane shuffles. The register-level operations live in
//! `src/kernels/prover_lanes.zig`.
//!
//! A field lane of `count` elements takes this form when `count` is a multiple of four, and is
//! the portable backend's otherwise.
//!
//! Every operation that issues PCLMULQDQ or PSHUFB falls back to the portable one at comptime,
//! where inline assembly cannot run: the tests below hold this backend to it bit for bit.
//!
//! Upstream: `crates/prover/primitives/src/field/f192x8.rs` and `bits.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const root_field = @import("../../field.zig");
const field = @import("../field.zig");
const instructions = @import("../../kernels/instructions.zig");
const kernel = @import("../../kernels/prover_lanes.zig");
const portable = @import("portable.zig");
const assert = stdx.assert;
const K = root_field.K;
const E = root_field.E;
const EUnreduced = field.EUnreduced;
const V4 = kernel.V4;
const load_words = kernel.load_words;
const store_words = kernel.store_words;

pub const byte_words = portable.byte_words;
pub const Words = portable.Words;

comptime {
    assert(@sizeOf(V4) == 32);
    assert(@sizeOf(KLanes(8)) == 8 * @sizeOf(K));
    assert(@sizeOf(ELanes(8)) == 8 * @sizeOf(E));
    assert(@sizeOf(AccLanes(8)) == 8 * @sizeOf(EUnreduced));
    assert(Words == kernel.Words);
}

comptime {
    const v: V4 = .{ 1, 2, 3, 4 };
    assert(kernel.low_half(v)[1] == 2);
    assert(kernel.high_half(v)[0] == 3);
    assert(kernel.join(.{ 5, 6 }, .{ 7, 8 })[2] == 7);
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

        /// The products `a[i] * b[i]`.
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

/// `count` elements of E, stored in SoA form: `c[limb][q]` holds limb `limb` of elements
/// `4q..4q+4`. Upstream: `F192x8`.
pub fn ELanes(comptime count: u32) type {
    if (count % 4 != 0) return portable.ELanes(count);
    return struct {
        c: [3][registers]V4,

        const Lanes = @This();
        const registers = count / 4;
        const Portable = portable.ELanes(count);
        pub const zero: Lanes = .{ .c = @splat(@splat(@splat(0))) };
        pub const from_array = load;

        comptime {
            assert(count % 4 == 0);
            assert(registers * 4 == count);
            assert(@sizeOf(Lanes) == count * @sizeOf(E));
            assert(@sizeOf(Lanes) == @sizeOf(Portable));
            assert(@sizeOf(E) == 3 * @sizeOf(u64));
        }

        pub fn splat(value: E) Lanes {
            return .{ .c = .{
                @splat(@splat(value.c0)),
                @splat(@splat(value.c1)),
                @splat(@splat(value.c2)),
            } };
        }

        /// The elements of K, embedded: `c0 = k`, `c1 = c2 = 0`.
        pub fn from_k(k: *const KLanes(count)) Lanes {
            return .{ .c = .{ k.words, @splat(@splat(0)), @splat(@splat(0)) } };
        }

        pub fn to_array(a: *const Lanes) [count]E {
            var result: [count]E = undefined;
            a.store(&result);
            assert(result[0].c0 == a.c[0][0][0]);
            assert(result[count - 1].c2 == a.c[2][registers - 1][3]);
            return result;
        }

        /// The elements of `source`, which holds exactly `count`.
        pub fn load(source: []const E) Lanes {
            assert(source.len == count);
            var result: Lanes = undefined;
            for (0..registers) |q| {
                const s = source[4 * q ..][0..4];
                result.c[0][q] = .{ s[0].c0, s[1].c0, s[2].c0, s[3].c0 };
                result.c[1][q] = .{ s[0].c1, s[1].c1, s[2].c1, s[3].c1 };
                result.c[2][q] = .{ s[0].c2, s[1].c2, s[2].c2, s[3].c2 };
            }
            return result;
        }

        /// Writes the elements over `target`, which holds exactly `count`.
        pub fn store(a: *const Lanes, target: []E) void {
            assert(target.len == count);
            for (0..registers) |q| {
                const c0: [4]u64 = a.c[0][q];
                const c1: [4]u64 = a.c[1][q];
                const c2: [4]u64 = a.c[2][q];
                inline for (0..4) |j| {
                    target[4 * q + j] = .{ .c0 = c0[j], .c1 = c1[j], .c2 = c2[j] };
                }
            }
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            inline for (0..3) |l| {
                for (&result.c[l], a.c[l], b.c[l]) |*slot, x, y| slot.* = x ^ y;
            }
            return result;
        }

        /// Multiplication by `y` in `K[y] / (y^3 + y + 1)`: one XOR per register.
        pub fn mul_y(a: *const Lanes) Lanes {
            var result: Lanes = undefined;
            for (0..registers) |q| {
                result.c[0][q] = a.c[2][q];
                result.c[1][q] = a.c[0][q] ^ a.c[2][q];
                result.c[2][q] = a.c[1][q];
            }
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
            for (0..registers) |q| {
                const aq = [3]V4{ a.c[0][q], a.c[1][q], a.c[2][q] };
                const bq = [3]V4{ b.c[0][q], b.c[1][q], b.c[2][q] };
                const prod = kernel.karatsuba_quad(aq, bq);
                inline for (0..3) |l| {
                    result.d[l][2 * q] = prod[l][0];
                    result.d[l][2 * q + 1] = prod[l][1];
                }
            }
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
            for (0..registers) |q| {
                const aq = [3]V4{ a.c[0][q], a.c[1][q], a.c[2][q] };
                const prod = kernel.mixed_quad(aq, k.words[q]);
                inline for (0..3) |l| {
                    result.d[l][2 * q] = prod[l][0];
                    result.d[l][2 * q + 1] = prod[l][1];
                }
            }
            return result;
        }

        /// Deinterleaves `a` and `b` into `[even, odd]`. Upstream: `F192x8::even_odd`.
        pub fn even_odd(a: *const Lanes, b: *const Lanes) [2]Lanes {
            comptime assert(registers % 2 == 0 or registers == 1);
            var even: Lanes = undefined;
            var odd: Lanes = undefined;
            if (registers == 1) {
                inline for (0..3) |l| {
                    even.c[l][0] = @shuffle(u64, a.c[l][0], b.c[l][0], [4]i32{ 0, 2, -1, -3 });
                    odd.c[l][0] = @shuffle(u64, a.c[l][0], b.c[l][0], [4]i32{ 1, 3, -2, -4 });
                }
                return .{ even, odd };
            }
            const half = registers / 2;
            inline for (0..3) |l| {
                for (0..half) |q| {
                    const a0 = a.c[l][2 * q];
                    const a1 = a.c[l][2 * q + 1];
                    const b0 = b.c[l][2 * q];
                    const b1 = b.c[l][2 * q + 1];
                    even.c[l][q] = @shuffle(u64, a0, a1, [4]i32{ 0, 2, -1, -3 });
                    odd.c[l][q] = @shuffle(u64, a0, a1, [4]i32{ 1, 3, -2, -4 });
                    even.c[l][half + q] = @shuffle(u64, b0, b1, [4]i32{ 0, 2, -1, -3 });
                    odd.c[l][half + q] = @shuffle(u64, b0, b1, [4]i32{ 1, 3, -2, -4 });
                }
            }
            return .{ even, odd };
        }

        fn to_portable(a: *const Lanes) Portable {
            const result = Portable.from_array(&a.to_array());
            assert(result.values[0].c0 == a.c[0][0][0]);
            return result;
        }

        fn from_portable(a: Portable) Lanes {
            const result = from_array(&a.to_array());
            assert(result.c[1][0][0] == a.values[0].c1);
            return result;
        }
    };
}

/// `count` unreduced sums of products of E: for limb `l` and quad `q`, `d[l][2*q]` holds the
/// 128-bit polynomials of lanes `4q` and `4q+2`, and `d[l][2*q+1]` those of `4q+1` and `4q+3`.
/// Upstream: `Prod8`.
pub fn AccLanes(comptime count: u32) type {
    if (count % 4 != 0) return portable.AccLanes(count);
    return struct {
        d: [3][count / 2]V4,

        const Lanes = @This();
        const registers = count / 4;
        const Portable = portable.AccLanes(count);
        pub const zero: Lanes = .{ .d = @splat(@splat(@splat(0))) };

        comptime {
            assert(count % 4 == 0);
            assert(@sizeOf(Lanes) == count * @sizeOf(EUnreduced));
            assert(@sizeOf(Lanes) == @sizeOf(Portable));
            assert(@sizeOf(EUnreduced) == 3 * @sizeOf(u128));
        }

        pub fn add(a: *const Lanes, b: *const Lanes) Lanes {
            var result: Lanes = undefined;
            inline for (0..3) |l| {
                for (&result.d[l], a.d[l], b.d[l]) |*slot, x, y| slot.* = x ^ y;
            }
            return result;
        }

        /// Every lane reduced. Upstream: `reduce_lanes`.
        pub fn reduce(a: *const Lanes) ELanes(count) {
            const Result = ELanes(count);
            if (@inComptime()) return Result.from_portable(a.to_portable().reduce());
            var result: Result = undefined;
            inline for (0..3) |l| {
                for (0..registers) |q| {
                    result.c[l][q] = kernel.reduce_halves(a.d[l][2 * q], a.d[l][2 * q + 1]);
                }
            }
            return result;
        }

        /// The sum of the lanes, reduced once. Upstream: `reduce`.
        pub fn sum(a: *const Lanes) E {
            if (@inComptime()) return a.to_portable().sum();
            var total: [3]V4 = @splat(@splat(0));
            inline for (0..3) |l| {
                for (a.d[l]) |pair| total[l] ^= pair;
            }
            return kernel.reduce_sum(total);
        }

        fn to_unreduced(a: *const Lanes) [count]EUnreduced {
            var result: [count]EUnreduced = undefined;
            for (0..registers) |q| {
                inline for (0..4) |j| {
                    const reg = 2 * q + (j & 1);
                    const half = j >> 1;
                    var coeffs: [3]u128 = undefined;
                    inline for (0..3) |l| {
                        const lo: u128 = a.d[l][reg][2 * half];
                        const hi: u128 = a.d[l][reg][2 * half + 1];
                        coeffs[l] = lo | (hi << 64);
                    }
                    result[4 * q + j] = .{ .coefficients = coeffs };
                }
            }
            assert(@as(u64, @truncate(result[0].coefficients[0])) == a.d[0][0][0]);
            return result;
        }

        fn to_portable(a: *const Lanes) Portable {
            const result: Portable = .{ .values = a.to_unreduced() };
            assert(result.values.len == count);
            return result;
        }

        fn from_portable(a: Portable) Lanes {
            var result: Lanes = undefined;
            for (0..registers) |q| {
                inline for (0..3) |l| {
                    const e0 = a.values[4 * q].coefficients[l];
                    const e1 = a.values[4 * q + 1].coefficients[l];
                    const e2 = a.values[4 * q + 2].coefficients[l];
                    const e3 = a.values[4 * q + 3].coefficients[l];
                    result.d[l][2 * q] = .{
                        @truncate(e0), @truncate(e0 >> 64),
                        @truncate(e2), @truncate(e2 >> 64),
                    };
                    result.d[l][2 * q + 1] = .{
                        @truncate(e1), @truncate(e1 >> 64),
                        @truncate(e3), @truncate(e3 >> 64),
                    };
                }
            }
            assert(result.d[0][0][0] == @as(u64, @truncate(a.values[0].coefficients[0])));
            return result;
        }
    };
}

/// The 8 by 64 bit matrix of `rows`, transposed: bit `k` of byte `n` of the result is bit `n`
/// of `rows[k]`. Upstream: `bits::bit_transpose_64bytes`.
pub fn transpose_bits(rows: *const Words) Words {
    const result = kernel.transpose_bits(rows);
    assert(result[0] & 1 == rows[0] & 1);
    assert(result[7] >> 63 == rows[7] >> 63);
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
            var words: [8 * count]u64 = undefined;
            random_words(&state, &words);
            const a: *const [count]E = @ptrCast(words[0 .. 3 * count]);
            const b: *const [count]E = @ptrCast(words[3 * count .. 6 * count]);
            const k: *const [count]K = @ptrCast(words[6 * count .. 7 * count]);
            const l: *const [count]K = @ptrCast(words[7 * count .. 8 * count]);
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
            const eo_p = P.e.even_odd(&pa, &pb);
            const eo_v = ELanes(count).even_odd(&va, &vb);
            try expect_e(&eo_p[0].to_array(), &eo_v[0].to_array());
            try expect_e(&eo_p[1].to_array(), &eo_v[1].to_array());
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

test "primitives: the AVX2 bit transpose is the portable one, bit for bit" {
    if (instructions.tier != .avx2) return error.SkipZigTest;
    var state: u64 = 0xb17e;
    for (0..500) |_| {
        var x: Words = undefined;
        random_words(&state, &x);
        try std.testing.expectEqualSlices(u64, &portable.transpose_bits(&x), &transpose_bits(&x));
    }
}
