//! The field in the power basis of a challenge `s`: an element is its 192 coefficients on
//! `1, s, ..., s^191`, and a product is a carry-less one reduced modulo the minimal polynomial
//! of `s`, by Barrett's reduction.
//!
//! A table row is laid out by word: word `k` of entry `j` at `k * width + j`. The row kernels
//! take two entries to a register, a lane each.
//!
//! Upstream: `crates/prover/keccak_gkr/src/power.rs` (`PowerField`, its x86 arm on PCLMULQDQ).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V2 = instructions.V2;
const tier = instructions.tier;
const clmul = instructions.carryless_multiply;

/// An element in the power basis, three words.
pub const Element = [3]u64;
/// Entries to a register.
const step = 2;

/// What reducing modulo the minimal polynomial `x^192 + modulus` takes.
pub const Field = struct {
    /// `s^192` in the power basis: the modulus without its leading term.
    modulus: Element,
    /// `floor(x^384 / (x^192 + modulus))` without its leading term.
    barrett: Element,

    /// From `s^192` in the power basis. Upstream: `PowerField::new`.
    pub fn init(modulus: Element) Field {
        // Long division of `x^384` by `x^192 + modulus`.
        var dividend: [7]u64 = .{ 0, 0, 0, 0, 0, 0, 1 };
        var barrett: Element = .{ 0, 0, 0 };
        var bit: u32 = 384;
        while (bit >= 192) : (bit -= 1) {
            if ((dividend[bit / 64] >> @intCast(bit % 64)) & 1 == 1) {
                const shift = bit - 192;
                if (shift < 192) barrett[shift / 64] |= @as(u64, 1) << @intCast(shift % 64);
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

/// A polynomial of at most 384 coefficients, reduced. Upstream: `PowerField::reduce`.
pub fn reduce(field: *const Field, p: *const [6]u64) Element {
    const top: Element = .{ p[3], p[4], p[5] };
    var t: [6]u64 = @splat(0);
    add_mul(3, 3, &t, &top, &field.barrett);
    const q: Element = .{ top[0] ^ t[3], top[1] ^ t[4], top[2] ^ t[5] };
    var r: [6]u64 = @splat(0);
    add_mul(3, 3, &r, &q, &field.modulus);
    return .{ p[0] ^ r[0], p[1] ^ r[1], p[2] ^ r[2] };
}

/// `reduce` of four words, whose high half is its word 3 alone. Upstream: `reduce4`.
pub fn reduce4(field: *const Field, p: *const [4]u64) Element {
    const q = p[3] ^ wide(p[3], field.barrett[2])[1];
    var r: [4]u64 = @splat(0);
    add_mul(1, 3, &r, &.{q}, &field.modulus);
    return .{ p[0] ^ r[0], p[1] ^ r[1], p[2] ^ r[2] };
}

/// The split constants of `c`: `c`, `c * x^64` and `c * x^128`, reduced. Upstream: `split`.
pub fn split(field: *const Field, c: Element) [3]Element {
    const c1 = reduce4(field, &.{ 0, c[0], c[1], c[2] });
    return .{ c, c1, reduce4(field, &.{ 0, c1[0], c1[1], c1[2] }) };
}

/// `product += a * c`, for `c` given by its split constants.
inline fn add_split(product: *[4]u64, a: Element, constants: *const [3]Element) void {
    inline for (0..3) |k| add_mul(1, 3, product, &.{a[k]}, &constants[k]);
}

/// `a` times the element whose split constants are `constants`. Upstream: `mul_split`.
pub fn mul_split(field: *const Field, a: Element, constants: *const [3]Element) Element {
    var product: [4]u64 = @splat(0);
    add_split(&product, a, constants);
    return reduce4(field, &product);
}

/// Entry `j` of a row.
pub inline fn get(row: []const u64, width: u32, j: u32) Element {
    return .{ row[j], row[width + j], row[2 * width + j] };
}

pub inline fn set(row: []u64, width: u32, j: u32, value: Element) void {
    row[j] = value[0];
    row[width + j] = value[1];
    row[2 * width + j] = value[2];
}

/// The split constants of a row's entries, three rows: constant `k` of entry `j` at
/// `out[3 * k * width ..]`, laid out by word. Upstream: `split_row`.
pub fn split_row(field: *const Field, row: []const u64, width: u32, out: []u64) void {
    for (0..width) |index| {
        const j: u32 = @intCast(index);
        const constants = split(field, get(row, width, j));
        inline for (0..3) |k| set(out[3 * k * width ..], width, j, constants[k]);
    }
}

/// A row `quad_sums` reads, and the runs of the shifted rows it reads.
pub const Quad = struct {
    /// The split constants of `a`, as `split_row` writes them: nine words an entry.
    a: []const u64,
    c: []const u64,
    rows: [4][]const u64,
    width: u32,
    run: u32,
    sources: []const [2]u32,
};

/// The sums over a quad of rows `t0..t3`, unreduced. Upstream: `quad_sums`.
pub fn quad_sums(field: *const Field, quad: *const Quad) [8][6]u64 {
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

pub fn quad_sums_portable(field: *const Field, quad: *const Quad) [8][6]u64 {
    var sums: [8][6]u64 = @splat(@splat(0));
    const width = quad.width;
    for (quad.sources, 0..) |source, index| {
        const r: u32 = @intCast(index * quad.run);
        for (0..quad.run) |offset| {
            const o: u32 = @intCast(offset);
            const constants = [3]Element{
                get(quad.a, width, r + o),
                get(quad.a[3 * width ..], width, r + o),
                get(quad.a[6 * width ..], width, r + o),
            };
            var b: [4]Element = undefined;
            var y: [4]Element = undefined;
            for (&b, &y, quad.rows) |*bi, *yi, row| {
                bi.* = mul_split(field, get(row, width, source[0] + o), &constants);
                yi.* = get(row, width, source[1] + o);
            }
            const terms = quad_terms(Element, b, y, get(quad.c, width, r + o));
            for (&sums, terms) |*sum, term| add_mul(3, 3, sum, &term[0], &term[1]);
        }
    }
    return sums;
}

inline fn load3(row: []const u64, width: u32, j: u32) [3]V2 {
    return .{ row[j..][0..2].*, row[width + j ..][0..2].*, row[2 * width + j ..][0..2].* };
}

inline fn store3(row: []u64, width: u32, j: u32, value: [3]V2) void {
    row[j..][0..2].* = value[0];
    row[width + j ..][0..2].* = value[1];
    row[2 * width + j ..][0..2].* = value[2];
}

inline fn high(x: V2) V2 {
    return .{ x[1], 0 };
}

inline fn unpack_low(a: V2, b: V2) V2 {
    return .{ a[0], b[0] };
}

/// Word `w` of a product from its partial sums by offset, in the low word of the register.
inline fn word(sums: [3]V2, comptime w: u32) V2 {
    const low = if (w < 3) sums[w] else V2{ 0, 0 };
    const above = if (w > 0) high(sums[w - 1]) else V2{ 0, 0 };
    return low ^ above;
}

/// `reduce4` of a polynomial given by its words in the low word of each register.
inline fn reduce4_lanes(bm0: V2, m12: V2, p: [4]V2) [3]V2 {
    const q = p[3] ^ high(clmul(p[3], bm0, 0x00));
    const r0 = clmul(q, bm0, 0x10);
    const r1 = clmul(q, m12, 0x00);
    const r2 = clmul(q, m12, 0x10);
    return .{ p[0] ^ r0, p[1] ^ r1 ^ high(r0), p[2] ^ r2 ^ high(r1) };
}

/// `sums += a * c` for two entries of `a` and split constants read from `a_row` at `offset`.
inline fn add_split_at(
    sums: *[2][3]V2,
    x: [3]V2,
    a_row: []const u64,
    width: u32,
    offset: u32,
) void {
    inline for (0..3) |k| {
        const c = load3(a_row[3 * k * width ..], width, offset);
        inline for (0..3) |m| {
            sums[0][m] ^= clmul(x[k], c[m], 0x00);
            sums[1][m] ^= clmul(x[k], c[m], 0x11);
        }
    }
}

/// `sums += x * c` for two entries of `x` and a scalar element's split constants packed two to a
/// register (`c01 = {c[k][0], c[k][1]}`, `c2 = {c[k][2], 0}`).
inline fn add_split_scalar(sums: *[2][3]V2, x: [3]V2, c: *const [3]Element) void {
    inline for (0..3) |k| {
        const c01: V2 = .{ c[k][0], c[k][1] };
        const c2: V2 = .{ c[k][2], 0 };
        sums[0][0] ^= clmul(x[k], c01, 0x00);
        sums[1][0] ^= clmul(x[k], c01, 0x01);
        sums[0][1] ^= clmul(x[k], c01, 0x10);
        sums[1][1] ^= clmul(x[k], c01, 0x11);
        sums[0][2] ^= clmul(x[k], c2, 0x00);
        sums[1][2] ^= clmul(x[k], c2, 0x01);
    }
}

/// The even and the odd entries' reductions, interleaved back.
inline fn reduce_pair(bm0: V2, m12: V2, sums: *const [2][3]V2) [3]V2 {
    var halves: [2][3]V2 = undefined;
    inline for (0..2) |h| {
        halves[h] = reduce4_lanes(bm0, m12, .{
            word(sums[h], 0), word(sums[h], 1), word(sums[h], 2), word(sums[h], 3),
        });
    }
    return .{
        unpack_low(halves[0][0], halves[1][0]),
        unpack_low(halves[0][1], halves[1][1]),
        unpack_low(halves[0][2], halves[1][2]),
    };
}

/// Pairs per L1 tile in `quad_sums_avx2`: 32 pairs = 64 entries = one full Keccak lane run.
const tile_pairs = 32;

/// Accumulate the six raw Karatsuba partial products of two entries `(a, b)` into `acc`.
/// Recombination into the five word-offset sums is linear and deferred until after all tiles.
inline fn accum_karatsuba(acc: *[6]V2, a: [3]V2, b: [3]V2) void {
    const a01 = a[0] ^ a[1];
    const b01 = b[0] ^ b[1];
    const a02 = a[0] ^ a[2];
    const b02 = b[0] ^ b[2];
    const a12 = a[1] ^ a[2];
    const b12 = b[1] ^ b[2];
    acc[0] ^= clmul(a[0], b[0], 0x00) ^ clmul(a[0], b[0], 0x11);
    acc[1] ^= clmul(a[1], b[1], 0x00) ^ clmul(a[1], b[1], 0x11);
    acc[2] ^= clmul(a[2], b[2], 0x00) ^ clmul(a[2], b[2], 0x11);
    acc[3] ^= clmul(a01, b01, 0x00) ^ clmul(a01, b01, 0x11);
    acc[4] ^= clmul(a02, b02, 0x00) ^ clmul(a02, b02, 0x11);
    acc[5] ^= clmul(a12, b12, 0x00) ^ clmul(a12, b12, 0x11);
}

const TileRange = struct { r: u32, s1: u32, s2: u32, pairs: u32 };

/// Stage 1 of a tile: compute `b_tile[i][p] = a * row[i]` and copy `y_tile[i][p]` and `c_tile[p]`
/// into L1-resident tiles. Keeping `i` outer holds all reduction constants and sums in registers.
noinline fn fill_quad_tile(
    field: *const Field,
    quad: *const Quad,
    range: TileRange,
    b_tile: *[4][tile_pairs][3]V2,
    y_tile: *[4][tile_pairs][3]V2,
    c_tile: *[tile_pairs][3]V2,
) void {
    @setRuntimeSafety(false);
    const width = quad.width;
    const bm0: V2 = .{ field.barrett[2], field.modulus[0] };
    const m12: V2 = .{ field.modulus[1], field.modulus[2] };
    inline for (0..4) |i| {
        var p: u32 = 0;
        while (p < range.pairs) : (p += 1) {
            const o = step * p;
            var sums: [2][3]V2 = @splat(@splat(@splat(0)));
            add_split_at(
                &sums,
                load3(quad.rows[i], width, range.s1 + o),
                quad.a,
                width,
                range.r + o,
            );
            b_tile[i][p] = reduce_pair(bm0, m12, &sums);
            y_tile[i][p] = load3(quad.rows[i], width, range.s2 + o);
        }
    }
    var p: u32 = 0;
    while (p < range.pairs) : (p += 1) {
        c_tile[p] = load3(quad.c, width, range.r + step * p);
    }
}

/// Stage 2 of a tile: accumulate one quad term across `pairs`, keeping only its six Karatsuba
/// accumulators live in XMM registers so the loop runs without register spills.
noinline fn accum_quad_tile(
    b: *const [4][tile_pairs][3]V2,
    y: *const [4][tile_pairs][3]V2,
    c: *const [tile_pairs][3]V2,
    pairs: u32,
    acc: *[8][6]V2,
) void {
    @setRuntimeSafety(false);
    const T = [3]V2;
    inline for (0..8) |term| {
        var sum = acc[term];
        var p: u32 = 0;
        while (p < pairs) : (p += 1) {
            const tb: T, const ty: T = switch (term) {
                0 => .{ xor(T, b[0][p], c[p]), y[0][p] },
                1 => .{ xor(T, b[0][p], b[1][p]), xor(T, y[0][p], y[1][p]) },
                2 => .{ xor(T, b[2][p], c[p]), y[2][p] },
                3 => .{ xor(T, b[2][p], b[3][p]), xor(T, y[2][p], y[3][p]) },
                4 => .{ xor(T, b[1][p], c[p]), y[1][p] },
                5 => .{ xor(T, b[0][p], b[2][p]), xor(T, y[0][p], y[2][p]) },
                6 => .{ xor(T, b[1][p], b[3][p]), xor(T, y[1][p], y[3][p]) },
                7 => .{
                    xor(T, xor(T, b[0][p], b[2][p]), xor(T, b[1][p], b[3][p])),
                    xor(T, xor(T, y[0][p], y[2][p]), xor(T, y[1][p], y[3][p])),
                },
                else => unreachable,
            };
            accum_karatsuba(&sum, tb, ty);
        }
        acc[term] = sum;
    }
}

fn quad_sums_avx2(field: *const Field, quad: *const Quad) [8][6]u64 {
    @setRuntimeSafety(false);
    var acc: [8][6]V2 = @splat(@splat(@splat(0)));
    var b_tile: [4][tile_pairs][3]V2 = undefined;
    var y_tile: [4][tile_pairs][3]V2 = undefined;
    var c_tile: [tile_pairs][3]V2 = undefined;
    const tile_step: u32 = step * tile_pairs;
    for (quad.sources, 0..) |source, index| {
        const r: u32 = @intCast(index * quad.run);
        var o: u32 = 0;
        while (o < quad.run) : (o += tile_step) {
            const rem: u32 = quad.run - o;
            const pairs: u32 = if (rem >= tile_step) tile_pairs else rem / step;
            fill_quad_tile(field, quad, .{
                .r = r + o,
                .s1 = source[0] + o,
                .s2 = source[1] + o,
                .pairs = pairs,
            }, &b_tile, &y_tile, &c_tile);
            accum_quad_tile(&b_tile, &y_tile, &c_tile, pairs, &acc);
        }
    }
    var out: [8][6]u64 = @splat(@splat(0));
    for (&out, acc) |*sum, k| {
        const partials = [5]V2{
            k[0],
            k[3] ^ k[0] ^ k[1],
            k[4] ^ k[0] ^ k[1] ^ k[2],
            k[5] ^ k[1] ^ k[2],
            k[2],
        };
        inline for (0..5) |s| {
            sum[s] ^= partials[s][0];
            sum[s + 1] ^= partials[s][1];
        }
    }
    return out;
}

/// A row `fold_row` adds, at the split constants of its weight.
pub const Other = struct { row: []const u64, constants: [3]Element };

/// `dst[j] = lo[j] + sum over others of weight * (lo[j] + row[j])`. Upstream: `fold_row`.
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
    switch (others.len) {
        1 => fold_row_n(1, field, dst, lo, others[0..1], width),
        2 => fold_row_n(2, field, dst, lo, others[0..2], width),
        3 => fold_row_n(3, field, dst, lo, others[0..3], width),
        else => fold_row_portable(field, dst, lo, others, width),
    }
}

fn fold_row_n(
    comptime count: u32,
    field: *const Field,
    dst: []u64,
    lo: []const u64,
    others: *const [count]Other,
    width: u32,
) void {
    @setRuntimeSafety(false);
    const bm0: V2 = .{ field.barrett[2], field.modulus[0] };
    const m12: V2 = .{ field.modulus[1], field.modulus[2] };
    var j: u32 = 0;
    while (j < width) : (j += step) {
        const l = load3(lo, width, j);
        var sums: [2][3]V2 = @splat(@splat(@splat(0)));
        inline for (0..count) |i| {
            const row = load3(others[i].row, width, j);
            add_split_scalar(
                &sums,
                .{ l[0] ^ row[0], l[1] ^ row[1], l[2] ^ row[2] },
                &others[i].constants,
            );
        }
        const folded = reduce_pair(bm0, m12, &sums);
        store3(dst, width, j, .{ l[0] ^ folded[0], l[1] ^ folded[1], l[2] ^ folded[2] });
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
        var product: [4]u64 = @splat(0);
        for (others) |other| {
            const row = get(other.row, width, j);
            add_split(&product, .{ l[0] ^ row[0], l[1] ^ row[1], l[2] ^ row[2] }, &other.constants);
        }
        const folded = reduce4(field, &product);
        set(dst, width, j, .{ l[0] ^ folded[0], l[1] ^ folded[1], l[2] ^ folded[2] });
    }
}

/// `dst[j] = wide[j]` reduced, for a row of four-word polynomials laid out by word. Upstream:
/// `reduce_row`.
pub fn reduce_row(field: *const Field, dst: []u64, wide_row: []const u64, width: u32) void {
    if (tier == .portable or width % step != 0) {
        return reduce_row_portable(field, dst, wide_row, width);
    }
    @setRuntimeSafety(false);
    const bm0: V2 = .{ field.barrett[2], field.modulus[0] };
    const m12: V2 = .{ field.modulus[1], field.modulus[2] };
    var j: u32 = 0;
    while (j < width) : (j += step) {
        var w: [4]V2 = undefined;
        inline for (0..4) |k| w[k] = wide_row[k * width + j ..][0..2].*;
        const even = reduce4_lanes(bm0, m12, w);
        const odd = reduce4_lanes(bm0, m12, .{ high(w[0]), high(w[1]), high(w[2]), high(w[3]) });
        store3(dst, width, j, .{
            unpack_low(even[0], odd[0]),
            unpack_low(even[1], odd[1]),
            unpack_low(even[2], odd[2]),
        });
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
        const p = [4]u64{
            wide_row[j],
            wide_row[width + j],
            wide_row[2 * width + j],
            wide_row[3 * width + j],
        };
        set(dst, width, j, reduce4(field, &p));
    }
}

test "kernels: keccak gkr power basis rows match their twins" {
    const gpa = std.testing.allocator;
    var random = generator.SplitMix64.init(41);
    const field = Field.init(.{ random.next(), random.next(), random.next() });
    for (0..20) |_| {
        const a: Element = .{ random.next(), random.next(), random.next() };
        const b: Element = .{ random.next(), random.next(), random.next() };
        var product: [6]u64 = @splat(0);
        add_mul(3, 3, &product, &a, &b);
        const constants = split(&field, b);
        try std.testing.expectEqual(reduce(&field, &product), mul_split(&field, a, &constants));
    }
    const width = 64;
    const words = try gpa.alloc(u64, 24 * width);
    defer gpa.free(words);
    random.fill(words);
    const rows = [4][]const u64{
        words[0..], words[3 * width ..], words[6 * width ..], words[9 * width ..],
    };
    const sources = [_][2]u32{ .{ 8, 0 }, .{ 0, 24 } };
    var a: [9 * width]u64 = undefined;
    split_row(&field, words[12 * width ..][0 .. 3 * width], width, &a);
    const quad: Quad = .{
        .a = &a,
        .c = words[15 * width ..][0 .. 3 * width],
        .rows = rows,
        .width = width,
        .run = 32,
        .sources = &sources,
    };
    try std.testing.expectEqual(quad_sums_portable(&field, &quad), quad_sums(&field, &quad));
    var fast: [3 * width]u64 = undefined;
    var slow: [3 * width]u64 = undefined;
    const others = [_]Other{
        .{
            .row = rows[1],
            .constants = split(&field, .{ random.next(), random.next(), random.next() }),
        },
        .{
            .row = rows[2],
            .constants = split(&field, .{ random.next(), random.next(), random.next() }),
        },
        .{
            .row = rows[3],
            .constants = split(&field, .{ random.next(), random.next(), random.next() }),
        },
    };
    for ([_]u32{ 1, 3 }) |count| {
        fold_row(&field, &fast, rows[0], others[0..count], width);
        fold_row_portable(&field, &slow, rows[0], others[0..count], width);
        try std.testing.expectEqualSlices(u64, &slow, &fast);
    }
    reduce_row(&field, &fast, words[18 * width ..][0 .. 4 * width], width);
    reduce_row_portable(&field, &slow, words[18 * width ..][0 .. 4 * width], width);
    try std.testing.expectEqualSlices(u64, &slow, &fast);
}
