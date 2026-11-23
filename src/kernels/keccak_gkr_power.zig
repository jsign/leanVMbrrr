//! The field in the power basis of a challenge `s`: an element is its 128 coefficients on
//! `1, s, ..., s^127`, and a product is a carry-less one reduced modulo the minimal polynomial
//! of `s`, by Barrett's reduction.
//!
//! The rounds after the bit-level ones stay in this basis: their tables come out of carry-less
//! sums already in it, and moving every entry to the standard basis would cost more than reducing
//! by a dense modulus does. A table row is laid out by word: word `k` of entry `j` at
//! `k * width + j`. The row kernels take two entries to a register, a lane each.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/power.rs` (`PowerField`, its x86 arm on
//! PCLMULQDQ alone).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V2 = instructions.V2;
const tier = instructions.tier;
const clmul = instructions.carryless_multiply;

/// An element in the power basis, two words.
pub const Element = [2]u64;
/// Entries to a register.
const step = 2;

/// What reducing modulo the minimal polynomial `x^128 + modulus` takes.
pub const Field = struct {
    /// `s^128` in the power basis: the modulus without its leading term.
    modulus: Element,
    /// `floor(x^256 / (x^128 + modulus))` without its leading term.
    barrett: Element,

    /// From `s^128` in the power basis. Upstream: `PowerField::new`.
    pub fn init(modulus: Element) Field {
        // Long division of `x^256` by `x^128 + modulus`.
        var dividend: [5]u64 = .{ 0, 0, 0, 0, 1 };
        var barrett: Element = .{ 0, 0 };
        var bit: u32 = 256;
        while (bit >= 128) : (bit -= 1) {
            if ((dividend[bit / 64] >> @intCast(bit % 64)) & 1 == 1) {
                const shift = bit - 128;
                if (shift < 128) barrett[shift / 64] |= @as(u64, 1) << @intCast(shift % 64);
                dividend[bit / 64] ^= @as(u64, 1) << @intCast(bit % 64);
                const words_shift = shift / 64;
                const bits_shift: u6 = @intCast(shift % 64);
                for (modulus, 0..) |m, i| {
                    dividend[words_shift + i] ^= m << bits_shift;
                    if (bits_shift > 0) {
                        const spill = m >> @intCast(64 - @as(u32, bits_shift));
                        dividend[words_shift + i + 1] ^= spill;
                    }
                }
            }
        }
        return .{ .modulus = modulus, .barrett = barrett };
    }
};

inline fn wide(a: u64, b: u64) [2]u64 {
    return @bitCast(reference.multiply_wide(a, b));
}

/// `acc += a * b` on polynomials.
inline fn add_mul(
    comptime A: u32,
    comptime B: u32,
    acc: []u64,
    a: *const [A]u64,
    b: *const [B]u64,
) void {
    inline for (0..A) |i| {
        inline for (0..B) |k| {
            const p = wide(a[i], b[k]);
            acc[i + k] ^= p[0];
            acc[i + k + 1] ^= p[1];
        }
    }
}

/// A polynomial of at most 256 coefficients, reduced. Upstream: `PowerField::reduce`.
pub fn reduce(field: *const Field, p: *const [4]u64) Element {
    const top: Element = .{ p[2], p[3] };
    var t: [4]u64 = @splat(0);
    add_mul(2, 2, &t, &top, &field.barrett);
    const q: Element = .{ top[0] ^ t[2], top[1] ^ t[3] };
    var r: [4]u64 = @splat(0);
    add_mul(2, 2, &r, &q, &field.modulus);
    return .{ p[0] ^ r[0], p[1] ^ r[1] };
}

/// `reduce` of three words, whose high half is its word 2 alone. Upstream: `reduce3`.
pub fn reduce3(field: *const Field, p: *const [3]u64) Element {
    const q = p[2] ^ wide(p[2], field.barrett[1])[1];
    var r: [3]u64 = @splat(0);
    add_mul(1, 2, &r, &.{q}, &field.modulus);
    return .{ p[0] ^ r[0], p[1] ^ r[1] };
}

/// The split constants of `c`: `c` and `c * x^64`, reduced. A product by `c` is then the other
/// factor's words times these, three words reduced once. Upstream: `split`.
pub fn split(field: *const Field, c: Element) [2]Element {
    return .{ c, reduce3(field, &.{ 0, c[0], c[1] }) };
}

/// `product += a * c`, for `c` given by its split constants.
inline fn add_split(product: *[3]u64, a: Element, constants: *const [2]Element) void {
    inline for (0..2) |k| add_mul(1, 2, product, &.{a[k]}, &constants[k]);
}

/// `a` times the element whose split constants are `constants`. Upstream: `mul_split`.
pub fn mul_split(field: *const Field, a: Element, constants: *const [2]Element) Element {
    var product: [3]u64 = @splat(0);
    add_split(&product, a, constants);
    return reduce3(field, &product);
}

/// Entry `j` of a row.
pub inline fn get(row: []const u64, width: u32, j: u32) Element {
    return .{ row[j], row[width + j] };
}

pub inline fn set(row: []u64, width: u32, j: u32, value: Element) void {
    row[j] = value[0];
    row[width + j] = value[1];
}

/// The split constants of a row's entries, a row each: constant `k` of entry `j` at
/// `out[2 k width ..]`, laid out by word. Upstream: `split_row`.
pub fn split_row(field: *const Field, row: []const u64, width: u32, out: []u64) void {
    for (0..width) |index| {
        const j: u32 = @intCast(index);
        const constants = split(field, get(row, width, j));
        inline for (0..2) |k| set(out[2 * k * width ..], width, j, constants[k]);
    }
}

/// A row `quad_sums` reads, and the runs of the shifted rows it reads: `T1[r + o] = t[s1 + o]`,
/// `T2[r + o] = t[s2 + o]` for run `r / run`'s `(s1, s2)`.
pub const Quad = struct {
    /// The split constants of `a`, as `split_row` writes them: four words an entry.
    a: []const u64,
    c: []const u64,
    rows: [4][]const u64,
    width: u32,
    run: u32,
    sources: []const [2]u32,
};

/// The sums over a quad of rows `t0..t3` that the two rounds folding it into one row take,
/// unreduced. With `F(t) = sum of B[j] * T2[j]`, where `B[j] = a[j] * T1[j] + c[j]` reduced, and
/// `Q` the same without `c`: `F(t0)`, `Q(t0 + t1)`, `F(t2)`, `Q(t2 + t3)`, `F(t1)`, `Q(t0 + t2)`,
/// `Q(t1 + t3)` and `Q(t0 + t1 + t2 + t3)`. Upstream: `quad_sums`.
pub fn quad_sums(field: *const Field, quad: *const Quad) [8][4]u64 {
    if (tier == .portable or quad.run % step != 0) return quad_sums_portable(field, quad);
    return quad_sums_avx2(field, quad);
}

/// The factors whose products `quad_sums` sums, in its order. Upstream: `quad_terms`.
inline fn quad_terms(comptime T: type, b: [4]T, y: [4]T, c: T) [8][2]T {
    const b02 = xor(T, b[0], b[2]);
    const b13 = xor(T, b[1], b[3]);
    const y02 = xor(T, y[0], y[2]);
    const y13 = xor(T, y[1], y[3]);
    return .{
        .{ xor(T, b[0], c), y[0] },
        .{ xor(T, b[0], b[1]), xor(T, y[0], y[1]) },
        .{ xor(T, b[2], c), y[2] },
        .{ xor(T, b[2], b[3]), xor(T, y[2], y[3]) },
        .{ xor(T, b[1], c), y[1] },
        .{ b02, y02 },
        .{ b13, y13 },
        .{ xor(T, b02, b13), xor(T, y02, y13) },
    };
}

inline fn xor(comptime T: type, a: T, b: T) T {
    var result: T = undefined;
    inline for (&result, a, b) |*slot, x, y| slot.* = x ^ y;
    return result;
}

pub fn quad_sums_portable(field: *const Field, quad: *const Quad) [8][4]u64 {
    var sums: [8][4]u64 = @splat(@splat(0));
    const width = quad.width;
    for (quad.sources, 0..) |source, index| {
        const r: u32 = @intCast(index * quad.run);
        for (0..quad.run) |offset| {
            const o: u32 = @intCast(offset);
            const constants = [2]Element{
                get(quad.a, width, r + o),
                get(quad.a[2 * width ..], width, r + o),
            };
            var b: [4]Element = undefined;
            var y: [4]Element = undefined;
            for (&b, &y, quad.rows) |*bi, *yi, row| {
                bi.* = mul_split(field, get(row, width, source[0] + o), &constants);
                yi.* = get(row, width, source[1] + o);
            }
            const terms = quad_terms(Element, b, y, get(quad.c, width, r + o));
            for (&sums, terms) |*sum, term| add_mul(2, 2, sum, &term[0], &term[1]);
        }
    }
    return sums;
}

inline fn load2(row: []const u64, width: u32, j: u32) [2]V2 {
    return .{ row[j..][0..2].*, row[width + j ..][0..2].* };
}

inline fn store2(row: []u64, width: u32, j: u32, value: [2]V2) void {
    row[j..][0..2].* = value[0];
    row[width + j ..][0..2].* = value[1];
}

inline fn high(x: V2) V2 {
    return .{ x[1], 0 };
}

inline fn unpack_low(a: V2, b: V2) V2 {
    return .{ a[0], b[0] };
}

/// The products of two entries' elements, as partial sums by word offset: `out[h][s]` holds the
/// 128-bit sum of `a[i] * b[k]` over `i + k = s`, of the even entry or the odd one. Karatsuba's
/// three products where the schoolbook takes four.
inline fn partial(a: [2]V2, b: [2]V2) [2][3]V2 {
    const a_sum = a[0] ^ a[1];
    const b_sum = b[0] ^ b[1];
    var out: [2][3]V2 = undefined;
    inline for (0..2) |h| {
        const selector = if (h == 0) 0x00 else 0x11;
        const p0 = clmul(a[0], b[0], selector);
        const p1 = clmul(a[1], b[1], selector);
        const m = clmul(a_sum, b_sum, selector);
        out[h] = .{ p0, m ^ p0 ^ p1, p1 };
    }
    return out;
}

/// Word `w` of a product from its partial sums by offset, in the low word of the register.
inline fn word(sums: [3]V2, comptime w: u32) V2 {
    const low = if (w < 3) sums[w] else V2{ 0, 0 };
    const above = if (w > 0) high(sums[w - 1]) else V2{ 0, 0 };
    return low ^ above;
}

/// `reduce3` of a polynomial given by its words in the low word of each register.
inline fn reduce3_lanes(field: *const Field, p: [3]V2) [2]V2 {
    const barrett: V2 = @splat(field.barrett[1]);
    const q = p[2] ^ high(clmul(p[2], barrett, 0x00));
    const r0 = clmul(q, @splat(field.modulus[0]), 0x00);
    const r1 = clmul(q, @splat(field.modulus[1]), 0x00);
    return .{ p[0] ^ r0, p[1] ^ r1 ^ high(r0) };
}

/// `sums += a * c` for two entries of `a` and the constants `split` of each, a lane each.
inline fn add_split_lanes(sums: *[2][3]V2, a: [2]V2, constants: *const [2][2]V2) void {
    inline for (0..2) |k| {
        inline for (0..2) |m| {
            sums[0][m] ^= clmul(a[k], constants[k][m], 0x00);
            sums[1][m] ^= clmul(a[k], constants[k][m], 0x11);
        }
    }
}

/// The even and the odd entries' reductions, interleaved back.
inline fn reduce_pair(field: *const Field, sums: *const [2][3]V2) [2]V2 {
    var halves: [2][2]V2 = undefined;
    inline for (0..2) |h| {
        halves[h] = reduce3_lanes(field, .{ word(sums[h], 0), word(sums[h], 1), word(sums[h], 2) });
    }
    return .{ unpack_low(halves[0][0], halves[1][0]), unpack_low(halves[0][1], halves[1][1]) };
}

fn quad_sums_avx2(field: *const Field, quad: *const Quad) [8][4]u64 {
    @setRuntimeSafety(false);
    const width = quad.width;
    var acc: [8][3]V2 = @splat(@splat(@splat(0)));
    for (quad.sources, 0..) |source, index| {
        const r: u32 = @intCast(index * quad.run);
        var o: u32 = 0;
        while (o < quad.run) : (o += step) {
            const constants = [2][2]V2{
                load2(quad.a, width, r + o),
                load2(quad.a[2 * width ..], width, r + o),
            };
            const c = load2(quad.c, width, r + o);
            var b: [4][2]V2 = undefined;
            var y: [4][2]V2 = undefined;
            inline for (0..4) |i| {
                var sums: [2][3]V2 = @splat(@splat(@splat(0)));
                add_split_lanes(&sums, load2(quad.rows[i], width, source[0] + o), &constants);
                b[i] = reduce_pair(field, &sums);
                y[i] = load2(quad.rows[i], width, source[1] + o);
            }
            const terms = quad_terms([2]V2, b, y, c);
            inline for (&acc, terms) |*sum, term| {
                const p = partial(term[0], term[1]);
                inline for (0..3) |s| sum[s] ^= p[0][s] ^ p[1][s];
            }
        }
    }
    var out: [8][4]u64 = @splat(@splat(0));
    for (&out, acc) |*sum, partials| {
        inline for (0..3) |s| {
            sum[s] ^= partials[s][0];
            sum[s + 1] ^= partials[s][1];
        }
    }
    return out;
}

/// A row `fold_row` adds, at the split constants of its weight.
pub const Other = struct { row: []const u64, constants: [2]Element };

/// `dst[j] = lo[j] + sum over others of weight * (lo[j] + row[j])`: the rows' sum at weights that
/// sum to one, `lo` at the weight left out. The products are summed before they are reduced,
/// once. Upstream: `fold_row`.
pub fn fold_row(
    field: *const Field,
    dst: []u64,
    lo: []const u64,
    others: []const Other,
    width: u32,
) void {
    if (tier == .portable or width % step != 0) {
        return fold_row_portable(field, dst, lo, others, width);
    }
    @setRuntimeSafety(false);
    var constants: [3][2][2]V2 = undefined;
    for (others, 0..) |other, i| {
        inline for (0..2) |k| {
            inline for (0..2) |m| constants[i][k][m] = @splat(other.constants[k][m]);
        }
    }
    var j: u32 = 0;
    while (j < width) : (j += step) {
        const l = load2(lo, width, j);
        var sums: [2][3]V2 = @splat(@splat(@splat(0)));
        for (others, 0..) |other, i| {
            const row = load2(other.row, width, j);
            add_split_lanes(&sums, .{ l[0] ^ row[0], l[1] ^ row[1] }, &constants[i]);
        }
        const folded = reduce_pair(field, &sums);
        store2(dst, width, j, .{ l[0] ^ folded[0], l[1] ^ folded[1] });
    }
}

pub fn fold_row_portable(
    field: *const Field,
    dst: []u64,
    lo: []const u64,
    others: []const Other,
    width: u32,
) void {
    for (0..width) |index| {
        const j: u32 = @intCast(index);
        const l = get(lo, width, j);
        var product: [3]u64 = @splat(0);
        for (others) |other| {
            const row = get(other.row, width, j);
            add_split(&product, .{ l[0] ^ row[0], l[1] ^ row[1] }, &other.constants);
        }
        const folded = reduce3(field, &product);
        set(dst, width, j, .{ l[0] ^ folded[0], l[1] ^ folded[1] });
    }
}

/// `dst[j] = wide[j]` reduced, for a row of three-word polynomials laid out by word. Upstream:
/// `reduce_row`.
pub fn reduce_row(field: *const Field, dst: []u64, wide_row: []const u64, width: u32) void {
    if (tier == .portable or width % step != 0) {
        return reduce_row_portable(field, dst, wide_row, width);
    }
    @setRuntimeSafety(false);
    var j: u32 = 0;
    while (j < width) : (j += step) {
        var w: [3]V2 = undefined;
        inline for (0..3) |k| w[k] = wide_row[k * width + j ..][0..2].*;
        const even = reduce3_lanes(field, w);
        const odd = reduce3_lanes(field, .{ high(w[0]), high(w[1]), high(w[2]) });
        store2(dst, width, j, .{ unpack_low(even[0], odd[0]), unpack_low(even[1], odd[1]) });
    }
}

pub fn reduce_row_portable(
    field: *const Field,
    dst: []u64,
    wide_row: []const u64,
    width: u32,
) void {
    for (0..width) |index| {
        const j: u32 = @intCast(index);
        const p = [3]u64{ wide_row[j], wide_row[width + j], wide_row[2 * width + j] };
        set(dst, width, j, reduce3(field, &p));
    }
}

test "kernels: keccak gkr power basis rows match their twins" {
    const gpa = std.testing.allocator;
    var random = generator.SplitMix64.init(41);
    const field = Field.init(.{ random.next(), random.next() });
    // A product reduced, then multiplied back by the split constants, is the same element.
    for (0..20) |_| {
        const a: Element = .{ random.next(), random.next() };
        const b: Element = .{ random.next(), random.next() };
        var product: [4]u64 = @splat(0);
        add_mul(2, 2, &product, &a, &b);
        const constants = split(&field, b);
        try std.testing.expectEqual(reduce(&field, &product), mul_split(&field, a, &constants));
    }
    const width = 64;
    const words = try gpa.alloc(u64, 16 * width);
    defer gpa.free(words);
    random.fill(words);
    const rows = [4][]const u64{
        words[0..], words[2 * width ..], words[4 * width ..], words[6 * width ..],
    };
    const sources = [_][2]u32{ .{ 8, 0 }, .{ 0, 24 } };
    var a: [4 * width]u64 = undefined;
    split_row(&field, words[8 * width ..][0 .. 2 * width], width, &a);
    const quad: Quad = .{
        .a = &a,
        .c = words[10 * width ..][0 .. 2 * width],
        .rows = rows,
        .width = width,
        .run = 32,
        .sources = &sources,
    };
    try std.testing.expectEqual(quad_sums_portable(&field, &quad), quad_sums(&field, &quad));
    var fast: [2 * width]u64 = undefined;
    var slow: [2 * width]u64 = undefined;
    const others = [_]Other{
        .{ .row = rows[1], .constants = split(&field, .{ random.next(), random.next() }) },
        .{ .row = rows[2], .constants = split(&field, .{ random.next(), random.next() }) },
        .{ .row = rows[3], .constants = split(&field, .{ random.next(), random.next() }) },
    };
    for ([_]u32{ 1, 3 }) |count| {
        fold_row(&field, &fast, rows[0], others[0..count], width);
        fold_row_portable(&field, &slow, rows[0], others[0..count], width);
        try std.testing.expectEqualSlices(u64, &slow, &fast);
    }
    reduce_row(&field, &fast, words[12 * width ..][0 .. 3 * width], width);
    reduce_row_portable(&field, &slow, words[12 * width ..][0 .. 3 * width], width);
    try std.testing.expectEqualSlices(u64, &slow, &fast);
}
