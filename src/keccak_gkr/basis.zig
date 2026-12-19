//! A field element as a binary polynomial in a challenge `s`, and back.
//!
//! In the power basis of `s`, a sum of bits weighted by powers of `s` is the bits themselves, and
//! multiplying it by a weight is a carry-less product. So the prover moves its weights into that
//! basis once a layer, accumulates unreduced polynomials in `s`, and evaluates each total at `s`
//! at the end. Both directions are linear maps of bytes, a `BitFold` each.
//!
//! Upstream: `crates/prover/keccak_gkr/src/basis.rs` (`PowerBasis`, `PolyEval`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const bit_fold = @import("../primitives/bit_fold.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const testing = @import("../primitives/testing.zig");
const assert = stdx.assert;
const E = field.E;
const BitFold = bit_fold.BitFold;

/// An element in the power basis: its coefficients on `1, s, ..., s^191`, three words.
pub const Element = [3]u64;
/// The longest polynomial `eval` reads, in words: a quad's sums are nine.
pub const eval_words_max = 9;
/// The tables `Basis` takes: one per byte of an element, then one per byte `eval` reads.
pub const tables_count = 24 + 8 * eval_words_max;

/// The two maps at one `s`.
pub const Basis = struct {
    /// An element's coordinates to the polynomial of degree below 192 whose value at `s` is the
    /// element. Upstream: `PowerBasis`.
    unit: BitFold,
    /// A polynomial's coefficients to its value at `s`. Upstream: `PolyEval`.
    powers: BitFold,

    /// `s` generates `E`, so its powers below 192 are a basis.
    pub fn init(target: *Basis, tables: []bit_fold.Table, s: E) void {
        assert(tables.len == tables_count);
        assert(!s.equal(E.zero));
        // Gauss-Jordan on the powers of `s` below 192, each tagged with its exponent: the reduced
        // rows are the unit vectors, tagged with their polynomials.
        var powers: [64 * eval_words_max]E = undefined;
        field.powers(s, &powers);
        var rows: [192]Row = undefined;
        for (&rows, 0..) |*row, i| {
            var tag: [3]u64 = .{ 0, 0, 0 };
            tag[i / 64] = @as(u64, 1) << @intCast(i % 64);
            row.* = .{ powers[i].c0, powers[i].c1, powers[i].c2, tag[0], tag[1], tag[2] };
        }
        for (0..192) |k| eliminate(&rows, @intCast(k));
        var unit: [192]E = undefined;
        for (&unit, rows) |*element, row| {
            element.* = .{ .c0 = row[3], .c1 = row[4], .c2 = row[5] };
        }
        target.unit.init(tables[0..24], &unit);
        target.powers.init(tables[24..], &powers);
    }

    /// The polynomial of degree below 192 whose value at `s` is `a`. Upstream: `to_poly`.
    pub fn to_poly(basis: *const Basis, a: E) Element {
        const bytes = a.to_bytes();
        const result = basis.unit.fold_row(&bytes);
        assert(basis.unit.tables.len == 24);
        assert(a.equal(E.zero) == result.equal(E.zero));
        return .{ result.c0, result.c1, result.c2 };
    }

    /// A polynomial of at most `eval_words_max` words at `s`. Upstream: `PolyEval::eval`.
    pub fn eval(basis: *const Basis, words: []const u64) E {
        assert(words.len >= 1);
        assert(words.len <= eval_words_max);
        const tables: BitFold = .{ .tables = basis.powers.tables[0 .. 8 * words.len] };
        return tables.fold_row(std.mem.sliceAsBytes(words));
    }

    /// An element in the power basis, back. Upstream: `to_field`.
    pub fn to_field(basis: *const Basis, a: Element) E {
        const result = basis.eval(&a);
        assert(basis.powers.tables.len == 8 * eval_words_max);
        assert(result.equal(E.zero) == (a[0] == 0 and a[1] == 0 and a[2] == 0));
        return result;
    }
};

/// A row of the elimination: an element's three words, then the three of the polynomial it is of.
const Row = @Vector(6, u64);

/// Clears bit `k` of every row's element but the pivot's, which becomes row `k`. Masked rather
/// than branched on: whether a row has the bit is a coin flip.
fn eliminate(rows: *[192]Row, k: u32) void {
    assert(k < 192);
    const shift: u6 = @intCast(k % 64);
    const limb = k / 64;
    var pivot = k;
    while (pivot < 192 and (row_word(rows[pivot], limb) >> shift) & 1 == 0) pivot += 1;
    // The challenge generates E.
    assert(pivot < 192);
    std.mem.swap(Row, &rows[k], &rows[pivot]);
    const reduced = rows[k];
    for (rows, 0..) |*row, r| {
        const bit = (row_word(row.*, limb) >> shift) & @intFromBool(r != k);
        row.* ^= reduced & @as(Row, @splat(0 -% bit));
    }
}

fn row_word(row: Row, index: u32) u64 {
    assert(index < 3);
    return switch (index) {
        0 => row[0],
        1 => row[1],
        2 => row[2],
        else => unreachable,
    };
}

/// `acc += a * b`, on binary polynomials. Upstream: `add_mul`.
pub fn add_mul(acc: []u64, a: []const u64, b: []const u64) void {
    assert(acc.len >= a.len + b.len);
    assert(a.len >= 1);
    for (a, 0..) |x, i| {
        for (b, 0..) |y, k| {
            const product = field.multiply_wide(x, y);
            acc[i + k] ^= @truncate(product);
            acc[i + k + 1] ^= @truncate(product >> 64);
        }
    }
}

// Upstream: `power_basis_round_trips_and_products_are_carryless`.
test "keccak gkr: the power basis round trips, and its products are carry-less" {
    var state: u64 = 11;
    const s = verifier_keccak.layer_point(testing.next_element(&state));
    var tables: [tables_count]bit_fold.Table = undefined;
    var basis: Basis = undefined;
    basis.init(&tables, s);
    for (0..50) |_| {
        const a = testing.next_element(&state);
        const b = testing.next_word(&state);
        const polynomial = basis.to_poly(a);
        try std.testing.expect(basis.to_field(polynomial).equal(a));
        var product: [4]u64 = @splat(0);
        add_mul(&product, &polynomial, &.{b});
        const expected = a.multiply(basis.eval(&.{b}));
        try std.testing.expect(basis.eval(&product).equal(expected));
    }
}
