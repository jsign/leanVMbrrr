//! The register-level operations of the AVX2 field lanes (`src/primitives/lanes/avx2.zig`), for
//! a machine with AVX2 and PCLMULQDQ but not VPCLMULQDQ: an E element is `[c0, c1]` in one
//! 128-bit lane, two to a YMM register, and a carry-less product one PCLMULQDQ on an XMM half.
//! Every reduction runs on a whole YMM register by shifts, XORs and one byte lookup. The byte
//! operations work on 64 bytes in two YMM registers.
//!
//! The scalar twin of every operation is the portable lanes backend
//! (`src/primitives/lanes/portable.zig`), and the tests of `avx2.zig` hold these to it bit for
//! bit.
//!
//! Upstream: `crates/stable_prover/primitives/src/field/lanes/x86.rs`, and for the products on
//! XMM halves `crates/experimental_prover/primitives/src/field/gf2_64x2.rs`
//! (`x86_64::karatsuba`, `reduce_halves256`, `reduce_lanes256`).

const std = @import("std");
const instructions = @import("instructions.zig");

pub const V2 = @Vector(2, u64);
pub const V4 = @Vector(4, u64);
pub const Bytes32 = @Vector(32, u8);
/// 64 bytes, or eight words.
pub const Words = [8]u64;

/// `g(spill)` per top nibble `n` of a high word, in each 128-bit half: `spill = n ^ n>>1 ^ n>>3`
/// are the bits that `g(high) = high * 0x1B` pushes past x^63. Upstream: `G_SPILL_256`.
const g_spill_table: Bytes32 = blk: {
    var table: [32]u8 = undefined;
    for (0..32) |i| {
        const n = i % 16;
        const spill = n ^ (n >> 1) ^ (n >> 3);
        table[i] = spill ^ (spill << 1) ^ (spill << 3) ^ (spill << 4);
    }
    break :blk table;
};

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

/// `x * p` for each 128-bit polynomial `p` of degree at most 126: a one-bit shift across the
/// qwords of each half. Upstream: `times_x256`.
pub inline fn times_x(p: V4) V4 {
    const carry = p >> @splat(63);
    const zero: V4 = @splat(0);
    return (p << @splat(1)) | @shuffle(u64, carry, zero, [4]i32{ -1, 0, -1, 2 });
}

/// Qword `i` is the reduction of `high[i] * x^64 + low[i]`: `low ^ g(high) ^ g(spill)`, with
/// `g(v) = z ^ z<<3` for `z = v ^ v<<1`, and `g(spill)` one byte lookup on the top nibble of
/// `high`. Upstream: `reduce_lanes256`.
pub inline fn reduce_qwords(low: V4, high: V4) V4 {
    const nibbles: Bytes32 = @bitCast(high >> @splat(60));
    const g_spill: V4 = @bitCast(instructions.shuffle_bytes_256(g_spill_table, nibbles));
    const z = high ^ (high << @splat(1));
    return (low ^ z) ^ (g_spill ^ (z << @splat(3)));
}

/// Two unreduced E elements, `d[k]` holding the 128-bit coefficients of y^k of both, one per
/// 128-bit half, reduced to `[c0, c1]` per half. Upstream: `reduce_pair`.
pub inline fn reduce_pair(d: [2]V4) V4 {
    const low = @shuffle(u64, d[0], d[1], [4]i32{ 0, -1, 2, -3 });
    const high = @shuffle(u64, d[0], d[1], [4]i32{ 1, -2, 3, -4 });
    return reduce_qwords(low, high);
}

/// The y-folded Karatsuba products of the two elements of `a` and of `b`, unreduced: with
/// `p0 = a0 b0`, `p1 = a1 b1`, `p01 = (a0 + a1)(b0 + b1)` and `y^2 = x y + 1`, the coefficients
/// are `d0 = p0 + p1` and `d1 = p01 + p0 + p1 + x p1`. Upstream: `karatsuba`.
pub inline fn karatsuba(a: V4, b: V4) [2]V4 {
    // `{ c0 ^ c1, 0 }` per half, as upstream's `pair(a.c0 ^ a.c1, 0)`.
    const a_sum = a ^ @shuffle(u64, a, undefined, [4]i32{ 1, 1, 3, 3 });
    const b_sum = b ^ @shuffle(u64, b, undefined, [4]i32{ 1, 1, 3, 3 });
    const a_low = low_half(a);
    const a_high = high_half(a);
    const b_low = low_half(b);
    const b_high = high_half(b);
    const p0 = join(clmul(a_low, b_low, 0x00), clmul(a_high, b_high, 0x00));
    const p1 = join(clmul(a_low, b_low, 0x11), clmul(a_high, b_high, 0x11));
    const p01 = join(
        clmul(low_half(a_sum), low_half(b_sum), 0x00),
        clmul(high_half(a_sum), high_half(b_sum), 0x00),
    );
    const d0 = p0 ^ p1;
    return .{ d0, p01 ^ d0 ^ times_x(p1) };
}

/// The mixed products of the two elements of `a` by `k[0]` and `k[1]`, unreduced: each
/// coefficient against its word.
pub inline fn mixed(a: V4, k: V2) [2]V4 {
    const a_low = low_half(a);
    const a_high = high_half(a);
    return .{
        join(clmul(a_low, k, 0x00), clmul(a_high, k, 0x10)),
        join(clmul(a_low, k, 0x01), clmul(a_high, k, 0x11)),
    };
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
    return reduce_pair(.{ even, odd });
}

/// The two words of `words`, half `high` of it, each embedded in E: a zero above each.
pub inline fn embed(words: V4, high: bool) V4 {
    const zeros: V4 = @splat(0);
    return if (high)
        @shuffle(u64, words, zeros, [4]i32{ 2, -1, 3, -1 })
    else
        @shuffle(u64, words, zeros, [4]i32{ 0, -1, 1, -1 });
}

/// The sum of the two elements of an unreduced pair, reduced, in the low half.
pub inline fn reduce_sum(total: [2]V4) V2 {
    const zeros: V4 = @splat(0);
    // Both halves into the low one, the only one read.
    const folded: [2]V4 = .{
        total[0] ^ @shuffle(u64, total[0], zeros, [4]i32{ 2, 3, -1, -1 }),
        total[1] ^ @shuffle(u64, total[1], zeros, [4]i32{ 2, 3, -1, -1 }),
    };
    return low_half(reduce_pair(folded));
}

/// The 128-bit carry-less products of the two words of `x` and of `y`, in memory order.
pub inline fn product_wide(x: V2, y: V2) V4 {
    return join(clmul(x, y, 0x00), clmul(x, y, 0x11));
}

/// The low 64 bits of the carry-less products of the four words of `x` and `y`.
pub inline fn product_low(x: V4, y: V4) V4 {
    const even = join(
        clmul(low_half(x), low_half(y), 0x00),
        clmul(high_half(x), high_half(y), 0x00),
    );
    const odd = join(
        clmul(low_half(x), low_half(y), 0x11),
        clmul(high_half(x), high_half(y), 0x11),
    );
    return @shuffle(u64, even, odd, [4]i32{ 0, -1, 2, -3 });
}

/// The 64 bytes of `x` in two registers.
pub inline fn registers_of(x: *const Words) [2]Bytes32 {
    return .{ @bitCast(load_words(x, 0)), @bitCast(load_words(x, 1)) };
}

pub inline fn words_of(registers: [2]Bytes32) Words {
    var result: Words = undefined;
    store_words(&result, 0, @bitCast(registers[0]));
    store_words(&result, 1, @bitCast(registers[1]));
    return result;
}

/// Each byte below 16 replaced by `table[byte]`, the table in each 128-bit half.
pub inline fn lookup(table: [16]u8, index: Bytes32) Bytes32 {
    const single: @Vector(16, u8) = table;
    const both: Bytes32 = @shuffle(u8, single, undefined, [32]i32{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    });
    return instructions.shuffle_bytes_256(both, index);
}

/// Every byte of `x` through `map`: a lookup of each nibble.
pub fn map_bytes(nibbles: *const [2][16]u8, x: *const Words) Words {
    const nibble: Bytes32 = @splat(0x0f);
    var result: [2]Bytes32 = undefined;
    for (&result, registers_of(x)) |*slot, register| {
        const low = register & nibble;
        const high = (register >> @splat(4)) & nibble;
        slot.* = lookup(nibbles[0], low) ^ lookup(nibbles[1], high);
    }
    return words_of(result);
}

/// `map` of each 16-bit field of each lane: field `f` of lane `i` goes to lane `i` of output
/// `f`. Per output byte `o`, every field's low and high byte are looked up by nibble in place,
/// and the high byte's image moved onto the low one's; the four bytes of each image are then
/// gathered by unpacking. Upstream: `map_fields` of `x86.rs`.
pub fn map_fields(nibbles: *const [4][4][16]u8, x: *const Words) [4]Words {
    const nibble: Bytes32 = @splat(0x0f);
    const low_bytes: V4 = @splat(0x00ff_00ff_00ff_00ff);
    var result: [4]Words = undefined;
    for (registers_of(x), 0..) |register, q| {
        const low = register & nibble;
        const high = (register >> @splat(4)) & nibble;
        var images: [4]V4 = undefined;
        for (&images, nibbles) |*image, *tables| {
            const from_low: V4 = @bitCast(lookup(tables[0], low) ^ lookup(tables[1], high));
            const from_high: V4 = @bitCast(lookup(tables[2], low) ^ lookup(tables[3], high));
            image.* = (from_low ^ (from_high >> @splat(8))) & low_bytes;
        }
        // Bytes 0 and 1, and 2 and 3, of each field's image, at the field.
        const s01: Bytes32 = @bitCast(images[0] | (images[1] << @splat(8)));
        const s23: Bytes32 = @bitCast(images[2] | (images[3] << @splat(8)));
        // Per half, the images of its first word's four fields, then of its second word's.
        const by_word = unpack(u16, s01, s23);
        // Fields 0 and 1 of both words, then fields 2 and 3.
        const by_field = unpack(u32, by_word[0], by_word[1]);
        const zero: Bytes32 = @splat(0);
        for (0..2) |pair| {
            const outputs = unpack(u32, by_field[pair], zero);
            store_words(&result[2 * pair], q, @bitCast(outputs[0]));
            store_words(&result[2 * pair + 1], q, @bitCast(outputs[1]));
        }
    }
    return result;
}

/// Eight rows of eight words, transposed, as four 4 by 4 blocks of registers.
pub fn transpose_words(rows: *const [8]Words) [8]Words {
    var result: [8]Words = undefined;
    for (0..2) |row_block| {
        for (0..2) |column_block| {
            var block: [4]V4 = undefined;
            for (&block, 0..) |*register, k| {
                register.* = load_words(&rows[4 * row_block + k], column_block);
            }
            const t0 = @shuffle(u64, block[0], block[1], [4]i32{ 0, -1, 2, -3 });
            const t1 = @shuffle(u64, block[0], block[1], [4]i32{ 1, -2, 3, -4 });
            const t2 = @shuffle(u64, block[2], block[3], [4]i32{ 0, -1, 2, -3 });
            const t3 = @shuffle(u64, block[2], block[3], [4]i32{ 1, -2, 3, -4 });
            const columns = [4]V4{
                @shuffle(u64, t0, t2, [4]i32{ 0, 1, -1, -2 }),
                @shuffle(u64, t1, t3, [4]i32{ 0, 1, -1, -2 }),
                @shuffle(u64, t0, t2, [4]i32{ 2, 3, -3, -4 }),
                @shuffle(u64, t1, t3, [4]i32{ 2, 3, -3, -4 }),
            };
            for (columns, 0..) |column, c| {
                store_words(&result[4 * column_block + c], row_block, column);
            }
        }
    }
    return result;
}

/// The 8 by 64 bit matrix of `rows`, transposed: bit `k` of byte `n` of the result is bit `n`
/// of `rows[k]`. The portable backend's masked swaps, on both registers at once: the bytes are
/// first gathered by row, then each word's 8 by 8 block transposed in place.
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

/// Sixteen rows of 64 bytes, transposed: byte `b` of output `n` is byte `n` of `rows[b]`. Within
/// each 128-bit half, four rounds of unpacks pair registers 8, 4, 2 and 1 apart; fed the rows in
/// bit-reversed order, they leave register `i` holding column `i` of the half's bytes.
/// Upstream: `transpose_bytes` of `x86.rs`.
pub fn transpose_bytes(rows: *const [16]Words) [64]u128 {
    var result: [64]u128 = undefined;
    for (0..2) |q| {
        var a: [16]Bytes32 = undefined;
        for (&a, 0..) |*register, b| {
            const row = @bitReverse(@as(u4, @intCast(b)));
            register.* = @bitCast(load_words(&rows[row], q));
        }
        inline for (.{ 8, 4, 2, 1 }) |stride| {
            const before = a;
            inline for (0..16) |i| {
                if (i & stride != 0) continue;
                const T = switch (stride) {
                    8 => u8,
                    4 => u16,
                    2 => u32,
                    else => u64,
                };
                const pair = unpack(T, before[i], before[i + stride]);
                a[i] = pair[0];
                a[i + stride] = pair[1];
            }
        }
        // Half `h` of register `i` is column `16 (2 q + h) + i`.
        for (a, 0..) |register, i| {
            const words: V4 = @bitCast(register);
            result[32 * q + i] = @as(u128, words[1]) << 64 | words[0];
            result[32 * q + 16 + i] = @as(u128, words[3]) << 64 | words[2];
        }
    }
    return result;
}

/// The low and the high unpack of `a` and `b`, within each 128-bit half, of elements of `T`:
/// the elements of the low (high) quarter of each half interleaved, `a`'s first.
pub inline fn unpack(comptime T: type, a: Bytes32, b: Bytes32) [2]Bytes32 {
    const count = 32 / @sizeOf(T);
    const x: @Vector(count, T) = @bitCast(a);
    const y: @Vector(count, T) = @bitCast(b);
    const half = count / 2;
    comptime var low: [count]i32 = undefined;
    comptime var high: [count]i32 = undefined;
    inline for (0..2) |h| {
        inline for (0..half / 2) |j| {
            const at: i32 = h * half + j;
            low[h * half + 2 * j] = at;
            low[h * half + 2 * j + 1] = -at - 1;
            high[h * half + 2 * j] = at + half / 2;
            high[h * half + 2 * j + 1] = -(at + half / 2) - 1;
        }
    }
    return .{ @bitCast(@shuffle(T, x, y, low)), @bitCast(@shuffle(T, x, y, high)) };
}
