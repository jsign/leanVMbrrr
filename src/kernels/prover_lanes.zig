//! The register-level operations of the AVX2 field lanes (`src/primitives/lanes/avx2.zig`), for
//! a machine with AVX2 and PCLMULQDQ but not VPCLMULQDQ: an E8 holds its three limbs in SoA
//! form (`c0`, `c1`, `c2` each as two YMM registers), a carry-less product is one PCLMULQDQ on
//! an XMM half, and every reduction runs on a whole YMM register by shifts, XORs and one byte
//! lookup.
//!
//! The scalar twin of every operation is the portable lanes backend
//! (`src/primitives/lanes/portable.zig`), and the tests of `avx2.zig` hold these to it bit for
//! bit.
//!
//! Upstream: `crates/prover/primitives/src/field/gf2_64x3.rs` (`karatsuba`, `fold`,
//! `reduce_lanes256`, `reduce_halves256`), `f192x8.rs` and `bits.rs` (`bit_transpose_64bytes`).

const std = @import("std");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const reference = @import("../field.zig");

pub const V2 = @Vector(2, u64);
pub const V4 = @Vector(4, u64);
pub const Bytes32 = @Vector(32, u8);
/// 64 bytes, or eight words.
pub const Words = [8]u64;

/// The carry-less product of one qword of `a` and one of `b`: bit 0 of `selector` picks `a`'s,
/// bit 4 `b`'s.
pub inline fn clmul(a: V2, b: V2, comptime selector: u8) V2 {
    return instructions.carryless_multiply(a, b, selector);
}

pub inline fn low_half(v: V4) V2 {
    return @shuffle(u64, v, undefined, [2]i32{ 0, 1 });
}

pub inline fn high_half(v: V4) V2 {
    return @shuffle(u64, v, undefined, [2]i32{ 2, 3 });
}

pub inline fn join(low: V2, high: V2) V4 {
    return @shuffle(u64, low, high, [4]i32{ 0, 1, -1, -2 });
}

/// Qword `i` is the reduction of `high[i] * x^64 + low[i]`. Upstream: `reduce_lanes256`.
pub inline fn reduce_qwords(low: V4, high: V4) V4 {
    return field.reduce_lanes(low, high);
}

/// Qword `i` is the reduction of lane `i`'s 128-bit product, `even` holding lanes 0 and 2 and
/// `odd` holding lanes 1 and 3, one per 128-bit half. Upstream: `reduce_halves256`.
pub inline fn reduce_halves(even: V4, odd: V4) V4 {
    return field.reduce_halves(even, odd);
}

/// Words `4i..4i + 4` of `words`, which may sit at any word boundary.
pub inline fn load_words(words: []const u64, i: u64) V4 {
    return words[@intCast(4 * i)..][0..4].*;
}

pub inline fn store_words(words: []u64, i: u64, value: V4) void {
    words[@intCast(4 * i)..][0..4].* = value;
}

/// The K products of the four words of `x` and `y`: the even words' products in one register,
/// the odd ones' in another, reduced together back into memory order.
pub inline fn product_k(x: V4, y: V4) V4 {
    const x_low = low_half(x);
    const x_high = high_half(x);
    const y_low = low_half(y);
    const y_high = high_half(y);
    const even = join(clmul(x_low, y_low, 0x00), clmul(x_high, y_high, 0x00));
    const odd = join(clmul(x_low, y_low, 0x11), clmul(x_high, y_high, 0x11));
    return reduce_halves(even, odd);
}

/// Carry-less products of the even words (lanes 0 and 2) and odd words (lanes 1 and 3) of `x`
/// and `y`, returning `[even, odd]` in the layout `reduce_halves` expects.
inline fn wide_pair(x: V4, y: V4) [2]V4 {
    const x_low = low_half(x);
    const x_high = high_half(x);
    const y_low = low_half(y);
    const y_high = high_half(y);
    return .{
        join(clmul(x_low, y_low, 0x00), clmul(x_high, y_high, 0x00)),
        join(clmul(x_low, y_low, 0x11), clmul(x_high, y_high, 0x11)),
    };
}

/// The y-folded Karatsuba products of four E elements given as their three limb registers,
/// returning `[limb][even/odd]` where `even` holds lanes 0 and 2 and `odd` holds lanes 1 and 3.
///
/// Upstream: `gf2_64x3::x86_64::karatsuba` and `fold`.
pub inline fn karatsuba_quad(a: [3]V4, b: [3]V4) [3][2]V4 {
    const p0 = wide_pair(a[0], b[0]);
    const p1 = wide_pair(a[1], b[1]);
    const p2 = wide_pair(a[2], b[2]);
    const p01 = wide_pair(a[0] ^ a[1], b[0] ^ b[1]);
    const p02 = wide_pair(a[0] ^ a[2], b[0] ^ b[2]);
    const p12 = wide_pair(a[1] ^ a[2], b[1] ^ b[2]);
    var result: [3][2]V4 = undefined;
    inline for (0..2) |parity| {
        const q = p0[parity] ^ p12[parity];
        result[0][parity] = (q ^ p1[parity]) ^ p2[parity];
        result[1][parity] = q ^ p01[parity];
        result[2][parity] = (p0[parity] ^ p1[parity]) ^ p02[parity];
    }
    return result;
}

/// The mixed products of four E elements (given as three limb registers) by four K words `k`,
/// unreduced, in the same `[limb][even/odd]` layout as `karatsuba_quad`.
pub inline fn mixed_quad(a: [3]V4, k: V4) [3][2]V4 {
    return .{
        wide_pair(a[0], k),
        wide_pair(a[1], k),
        wide_pair(a[2], k),
    };
}

/// Reduces the sum of the two 128-bit halves of each limb accumulator to one E element.
pub inline fn reduce_sum(total: [3]V4) reference.E {
    return field.reduce_e(.{
        low_half(total[0]) ^ high_half(total[0]),
        low_half(total[1]) ^ high_half(total[1]),
        low_half(total[2]) ^ high_half(total[2]),
    });
}

/// The 8 by 64 bit matrix of `rows`, transposed: bit `k` of byte `n` of the result is bit `n`
/// of `rows[k]`. The portable backend's masked swaps, on both registers at once: the bytes are
/// first gathered by row, then each word's 8 by 8 block transposed in place.
///
/// Upstream: `bits::bit_transpose_64bytes`.
pub fn transpose_bits(rows: *const Words) Words {
    var a = load_words(rows, 0);
    var b = load_words(rows, 1);
    // Words `i` and `i + 4`, swapping their high and low 32-bit halves.
    const mask4: V4 = @splat(0x0000_0000_ffff_ffff);
    const swap4 = ((a >> @splat(32)) ^ b) & mask4;
    b ^= swap4;
    a ^= swap4 << @splat(32);
    // Words `i` and `i + 2` within each register.
    const mask2: V4 = @splat(0x0000_ffff_0000_ffff);
    inline for (.{ &a, &b }) |register| {
        const partner = @shuffle(u64, register.*, undefined, [4]i32{ 2, 3, 0, 1 });
        const swap = ((register.* >> @splat(16)) ^ partner) & mask2;
        const moved = @shuffle(u64, swap, undefined, [4]i32{ 2, 3, 0, 1 });
        const keep: @Vector(4, bool) = .{ true, true, false, false };
        register.* ^= @select(u64, keep, swap << @splat(16), moved);
    }
    // Words `i` and `i + 1`.
    const mask1: V4 = @splat(0x00ff_00ff_00ff_00ff);
    inline for (.{ &a, &b }) |register| {
        const partner = @shuffle(u64, register.*, undefined, [4]i32{ 1, 0, 3, 2 });
        const swap = ((register.* >> @splat(8)) ^ partner) & mask1;
        const moved = @shuffle(u64, swap, undefined, [4]i32{ 1, 0, 3, 2 });
        const keep: @Vector(4, bool) = .{ true, false, true, false };
        register.* ^= @select(u64, keep, swap << @splat(8), moved);
    }
    // Bit `k` of byte `b` swaps with bit `b` of byte `k`.
    const shifts = [3]u64{ 7, 14, 28 };
    const masks = [3]u64{ 0x00aa_00aa_00aa_00aa, 0x0000_cccc_0000_cccc, 0x0000_0000_f0f0_f0f0 };
    inline for (shifts, masks) |shift_bits, mask_bits| {
        const shift: V4 = @splat(shift_bits);
        const mask: V4 = @splat(mask_bits);
        inline for (.{ &a, &b }) |register| {
            const swap = (register.* ^ (register.* >> shift)) & mask;
            register.* ^= swap ^ (swap << shift);
        }
    }
    var result: Words = undefined;
    store_words(&result, 0, a);
    store_words(&result, 1, b);
    return result;
}
