//! Several field elements at a time: the prover's one SIMD layer, and the only code of the
//! primitives that may name an architecture.
//!
//! Lanes of field elements, lane `i` holding element `i`:
//! - `K8`: eight elements of K, with `add` and `multiply`.
//! - `E8`: eight elements of E, with `add`, `multiply`, the mixed product by eight elements of
//!   K (`multiply_k`), and the embedding of eight elements of K (`from_k`).
//! - `Acc8`: eight unreduced sums in E. `E8.multiply_unreduced` and `E8.multiply_k_unreduced`
//!   land products here, `add` adds them, and one reduction ends a sum of many: per lane
//!   (`reduce`) or of all eight (`sum`).
//! - `Wide8`: eight sums of 128-bit carry-less products of words, for polynomials no reduction
//!   may touch, and `clmul8_low`, the low halves of eight such products.
//!
//! Byte operations, on 64 bytes held as eight words:
//! - `map_bytes`: every byte through one map that is linear over GF(2) (`ByteMap`).
//! - `map_fields`: every 16-bit field through one linear map to 32 bits (`Linear16`).
//! - `transpose_words`, `transpose_bits`, `transpose_bytes`: 8 by 8 words, 8 by 64 bits, 16 by
//!   64 bytes.
//!
//! A backend defines every operation, and `backend` selects one at comptime. The portable one
//! (`lanes/portable.zig`, plain scalar code) is the definition: a vector backend is one more
//! case of `Backend`, held to the portable one bit for bit, and no caller changes. The width of
//! a field lane is a comptime parameter of its type (`KLanes`, `ELanes`, `AccLanes`,
//! `WideLanes`), and `width` is the one upstream's callers are written for. A lane's
//! representation belongs to its backend: callers go through `from_array`, `to_array`, `load`
//! and `store`.
//!
//! Upstream: `crates/stable_prover/primitives/src/field/lanes.rs`. Upstream calls `K8` `F64x8`
//! and `E8` `F128x8`, and writes `add` and `multiply` as `+` and `*`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const root_field = @import("../field.zig");
const field = @import("field.zig");
const portable = @import("lanes/portable.zig");
const avx2 = @import("lanes/avx2.zig");
const instructions = @import("../kernels/instructions.zig");
const testing = @import("testing.zig");
const assert = stdx.assert;
const K = root_field.K;
const E = root_field.E;
const EUnreduced = field.EUnreduced;

pub const Backend = enum { portable, avx2 };

/// The backend of this build: AVX2 with PCLMULQDQ where the target has them, as the kernels'
/// tier says.
pub const backend: Backend = switch (instructions.tier) {
    .avx2 => .avx2,
    .portable => .portable,
};

const implementation = switch (backend) {
    .portable => portable,
    .avx2 => avx2,
};

/// The elements of a group of lanes. Upstream: the `8` of `F64x8`.
pub const width = 8;

pub const KLanes = implementation.KLanes;
pub const ELanes = implementation.ELanes;
pub const AccLanes = implementation.AccLanes;
pub const WideLanes = implementation.WideLanes;

/// Upstream: `F64x8`.
pub const K8 = KLanes(width);
/// Upstream: `F128x8`.
pub const E8 = ELanes(width);
pub const Acc8 = AccLanes(width);
pub const Wide8 = WideLanes(width);
/// The low 64 bits of the eight carry-less products `a[i] * b[i]`.
pub const clmul8_low = Wide8.multiply_low;

/// 64 bytes as eight words, what a byte operation takes.
pub const Words = implementation.Words;
pub const ByteMap = implementation.ByteMap;
pub const map_bytes = implementation.map_bytes;
pub const map_fields = implementation.map_fields;
pub const transpose_words = implementation.transpose_words;
pub const transpose_bits = implementation.transpose_bits;
pub const transpose_bytes = implementation.transpose_bytes;

/// What every backend declares, for each of its types.
const interface_k = [_][]const u8{
    "zero", "splat", "from_array", "to_array", "load", "add", "multiply",
};
const interface_e = [_][]const u8{
    "zero",     "splat",              "from_array", "from_k",
    "to_array", "load",               "store",      "add",
    "multiply", "multiply_unreduced", "multiply_k", "multiply_k_unreduced",
};
const interface_acc = [_][]const u8{ "zero", "add", "reduce", "sum" };
const interface_wide = [_][]const u8{
    "zero", "multiply", "multiply_low", "add", "sum",
};
const interface_bytes = [_][]const u8{
    "Words",           "ByteMap",        "map_bytes",       "map_fields",
    "transpose_words", "transpose_bits", "transpose_bytes",
};

comptime {
    // A lane holds the same elements whatever its backend, in memory order.
    assert(std.math.isPowerOfTwo(width));
    assert(@sizeOf(K8) == width * @sizeOf(K));
    assert(@sizeOf(E8) == width * @sizeOf(E));
    assert(@sizeOf(Acc8) == width * @sizeOf(EUnreduced));
    assert(@sizeOf(Wide8) == width * @sizeOf(u128));
    assert(@sizeOf(Words) == 64);
    for (interface_k) |name| assert(@hasDecl(K8, name));
    for (interface_e) |name| assert(@hasDecl(E8, name));
    for (interface_acc) |name| assert(@hasDecl(Acc8, name));
    for (interface_wide) |name| assert(@hasDecl(Wide8, name));
    for (interface_bytes) |name| assert(@hasDecl(implementation, name));
}

comptime {
    // The design is checked before the program runs, on every lane: y^2 = x*y + 1, and g^2 is
    // the monomial x^2.
    @setEvalBranchQuota(100_000);
    const y: E = .{ .c0 = 0, .c1 = 1 };
    const y_squared: E = .{ .c0 = 1, .c1 = 2 };
    const squares = E8.splat(y).multiply(&E8.splat(y)).to_array();
    for (squares) |square| assert(square.equal(y_squared));
    // An even number of equal products cancels in the unreduced sum.
    assert(E8.splat(y).multiply_unreduced(&E8.splat(y)).sum().equal(E.zero));
    assert(E8.splat(y).multiply_k(&K8.splat(K.generator)).to_array()[width - 1].c1 == 2);
    const fours = K8.splat(K.generator).multiply(&K8.splat(K.generator)).to_array();
    for (fours) |four| assert(four.word == 4);
    // x^63 * x is x^64, which a wide product keeps and a low one drops.
    const high: [width]u64 = @splat(1 << 63);
    const twos: [width]u64 = @splat(2);
    var first: [width]u64 = @splat(0);
    first[0] = 1 << 63;
    assert(Wide8.multiply(&first, &twos).sum() == 1 << 64);
    assert(Wide8.multiply(&high, &twos).sum() == 0);
    assert(Wide8.multiply(&high, &twos).add(&Wide8.zero).sum() == 0);
    assert(clmul8_low(&high, &twos)[width - 1] == 0);
    assert(clmul8_low(&twos, &twos)[0] == 4);
}

/// A map from 16 bits to 32 that is linear over GF(2), as the images of the 256 values of its
/// low byte and of its high one, and as nibble tables for the AVX2 backend's byte shuffles.
pub const Linear16 = struct {
    bytes: [2][256]u32,
    /// Byte `o` of the images of the sixteen values of nibble `n` (the low byte's two nibbles,
    /// then the high byte's), at `[o][n]`.
    nibbles: [4][4][16]u8,

    /// The map sending bit `t` to `images[t]`. Upstream: `Linear16::new`.
    pub fn init(target: *Linear16, images: *const [16]u32) void {
        target.bytes = @splat(@splat(0));
        for (images, 0..) |image, t| {
            for (&target.bytes[t / 8], 0..) |*slot, v| {
                if ((v >> @intCast(t % 8)) & 1 == 1) slot.* ^= image;
            }
        }
        for (&target.nibbles, 0..) |*tables, o| {
            for (tables, 0..) |*table, n| {
                for (table, 0..) |*slot, value| {
                    const image = target.bytes[n / 2][value << @intCast(4 * (n % 2))];
                    slot.* = @truncate(image >> @intCast(8 * o));
                }
            }
        }
        assert(target.bytes[0][0] == 0);
        assert(target.bytes[1][0] == 0);
        assert(target.bytes[0][1] == images[0]);
        assert(target.bytes[1][128] == images[15]);
        assert(target.nibbles[0][0][1] == @as(u8, @truncate(images[0])));
    }

    /// The image of `x`.
    pub fn apply(map: *const Linear16, x: u16) u32 {
        return map.bytes[0][x & 0xff] ^ map.bytes[1][x >> 8];
    }
};

comptime {
    // The byte operations on maps and matrices whose images are known without a computation.
    @setEvalBranchQuota(100_000);
    const pattern: Words = .{ 0x0123_4567_89ab_cdef, 1, 2, 3, 4, 5, 6, ~@as(u64, 0) };
    const identity = ByteMap.init(.{ 1, 2, 4, 8, 16, 32, 64, 128 });
    const mapped = map_bytes(&identity, &pattern);
    for (mapped, pattern) |word, expected| assert(word == expected);

    var images: [16]u32 = undefined;
    for (&images, 0..) |*image, t| image.* = 1 << t;
    var identity16: Linear16 = undefined;
    identity16.init(&images);
    assert(identity16.apply(0xbeef) == 0xbeef);
    const fields = map_fields(&identity16, &pattern);
    assert(fields[0][0] == 0xcdef);
    assert(fields[3][0] == 0x0123);

    // A row of ones is bit 0 of every byte, and transposing twice is the identity on words.
    const ones_row: Words = .{ ~@as(u64, 0), 0, 0, 0, 0, 0, 0, 0 };
    for (transpose_bits(&ones_row)) |word| assert(word == 0x0101_0101_0101_0101);
    var rows: [8]Words = undefined;
    for (&rows, 0..) |*row, r| {
        for (row, 0..) |*word, c| word.* = 8 * r + c;
    }
    const transposed = transpose_words(&rows);
    assert(transposed[3][5] == 8 * 5 + 3);
    const back = transpose_words(&transposed);
    for (back, rows) |row, expected| assert(row[7] == expected[7]);
}

fn words8(reader: *testing.Reader) *const [width]u64 {
    const result = reader.words_slice(width);
    assert(result.len == width);
    return result[0..width];
}

fn elements8(reader: *testing.Reader) *const [width]E {
    const result = reader.elements(width);
    assert(result.len == width);
    return result[0..width];
}

fn expect_k8(reader: *testing.Reader, actual: *const K8) !void {
    const expected = words8(reader);
    const array = actual.to_array();
    assert(array.len == expected.len);
    for (expected, array) |word, element| try std.testing.expectEqual(word, element.word);
}

fn expect_e8(reader: *testing.Reader, actual: *const E8) !void {
    const expected = elements8(reader);
    const array = actual.to_array();
    assert(array.len == expected.len);
    try testing.expect_elements(expected, &array);
}

test "primitives: field lanes match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/lanes/field.bin");
    defer reader.close(gpa);

    const records = reader.count();
    try std.testing.expectEqual(16 + 240, records);
    for (0..records) |_| {
        const a = E8.from_array(elements8(&reader));
        const b = E8.load(reader.elements(width));
        const c = E8.from_array(elements8(&reader));
        const p = words8(&reader);
        const q = words8(&reader);
        const k = K8.load(@ptrCast(p));
        const l = K8.from_array(@ptrCast(q));
        const r = reader.element();
        const t: K = .{ .word = reader.word() };

        // Lanes of K.
        try expect_k8(&reader, &k.add(&l));
        try expect_k8(&reader, &k.multiply(&l));
        try expect_k8(&reader, &K8.splat(t).multiply(&k));

        // Lanes of E.
        try expect_e8(&reader, &a.add(&b));
        try expect_e8(&reader, &a.multiply(&b));
        try expect_e8(&reader, &a.multiply_k(&k));
        try expect_e8(&reader, &a.add(&b).multiply(&c));
        try expect_e8(&reader, &E8.splat(r).multiply(&a));

        // Unreduced sums of full and mixed products, reduced per lane or summed.
        const sum = a.multiply_unreduced(&b).add(&c.multiply_k_unreduced(&k))
            .add(&b.multiply_unreduced(&c));
        try expect_e8(&reader, &sum.reduce());
        try std.testing.expectEqual(reader.element(), sum.sum());
        try std.testing.expectEqual(sum.sum(), root_field.sum(&sum.reduce().to_array()));

        // Carry-less products of words: the low halves, each wide lane, and the sum of a sum.
        try std.testing.expectEqualSlices(u64, words8(&reader), &clmul8_low(p, q));
        for (0..width) |lane| {
            // With the other lanes of `p` zeroed, the sum is one lane of the product.
            var only: [width]u64 = @splat(0);
            only[lane] = p[lane];
            const product = Wide8.multiply(&only, q).sum();
            try std.testing.expectEqual(root_field.multiply_wide(p[lane], q[lane]), product);
            try std.testing.expectEqual(reader.word(), @as(u64, @truncate(product)));
            try std.testing.expectEqual(reader.word(), @as(u64, @truncate(product >> 64)));
        }
        const wide_sum = Wide8.multiply(p, q).add(&Wide8.multiply(q, q)).sum();
        try std.testing.expectEqual(reader.word(), @as(u64, @truncate(wide_sum)));
        try std.testing.expectEqual(reader.word(), @as(u64, @truncate(wide_sum >> 64)));
    }
    try reader.expect_end();
}

test "primitives: byte operations match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/lanes/bytes.bin");
    defer reader.close(gpa);

    const records = reader.count();
    try std.testing.expectEqual(4 + 60, records);
    var linear: Linear16 = undefined;
    for (0..records) |_| {
        const images8: [8]u8 = @bitCast(reader.word());
        const x = words8(&reader);
        var images16: [16]u32 = undefined;
        for (&images16) |*image| image.* = @intCast(reader.word());
        const rows8: *const [8]Words = @ptrCast(reader.words_slice(8 * 8));
        const rows16: *const [16]Words = @ptrCast(reader.words_slice(16 * 8));

        const byte_map = ByteMap.init(images8);
        try std.testing.expectEqualSlices(u64, words8(&reader), &map_bytes(&byte_map, x));

        linear.init(&images16);
        for (map_fields(&linear, x)) |output| {
            try std.testing.expectEqualSlices(u64, words8(&reader), &output);
        }
        for (x) |word| {
            try std.testing.expectEqual(reader.word(), linear.apply(@truncate(word)));
        }

        for (transpose_words(rows8)) |output| {
            try std.testing.expectEqualSlices(u64, words8(&reader), &output);
        }
        try std.testing.expectEqualSlices(u64, words8(&reader), &transpose_bits(x));
        for (transpose_bytes(rows16)) |output| {
            try std.testing.expectEqual(reader.word(), @as(u64, @truncate(output)));
            try std.testing.expectEqual(reader.word(), @as(u64, @truncate(output >> 64)));
        }
    }
    try reader.expect_end();
}

/// Upstream's `ext8`: random elements with the corner cases of the reduction mixed in.
fn test_elements(state: *u64) [width]E {
    var result: [width]E = undefined;
    for (&result) |*slot| slot.* = testing.next_element(state);
    result[2] = .{ .c0 = std.math.maxInt(u64), .c1 = std.math.maxInt(u64) };
    result[5] = E.zero;
    result[6] = .{ .c0 = 1 << 63, .c1 = 1 << 63 };
    assert(result[5].equal(E.zero));
    assert(result[2].c0 == result[2].c1);
    return result;
}

/// Upstream's `base8`.
fn test_elements_k(state: *u64) [width]K {
    var result: [width]K = undefined;
    for (&result) |*slot| slot.* = .{ .word = testing.next_word(state) };
    result[1] = .{ .word = std.math.maxInt(u64) };
    result[4] = .{ .word = 0xF000_0000_0000_0000 };
    assert(result[1].word == std.math.maxInt(u64));
    assert(result[4].word >> 60 == 0xF);
    return result;
}

// Upstream: `field_lanes_match_the_scalar_field` of `lanes.rs`. It is what holds a vector
// backend to the scalar field, lane by lane.
test "primitives: field lanes match the scalar field" {
    var state: u64 = 0x1A4E5;
    for (0..500) |_| {
        const a = test_elements(&state);
        const b = test_elements(&state);
        const c = test_elements(&state);
        const k = test_elements_k(&state);
        const l = test_elements_k(&state);
        const va = E8.from_array(&a);
        const vb = E8.from_array(&b);
        const vc = E8.from_array(&c);
        const vk = K8.from_array(&k);
        const vl = K8.from_array(&l);
        const r = testing.next_element(&state);
        const t: K = .{ .word = testing.next_word(&state) };

        // Moves.
        try testing.expect_elements(&a, &va.to_array());
        try testing.expect_elements(&@as([width]E, @splat(r)), &E8.splat(r).to_array());
        try testing.expect_elements(&@as([width]E, @splat(E.zero)), &E8.zero.to_array());
        try testing.expect_elements(
            &@as([width]E, @splat(E.zero)),
            &Acc8.zero.reduce().to_array(),
        );
        for (K8.splat(t).to_array()) |lane| try std.testing.expectEqual(t.word, lane.word);
        for (K8.zero.to_array()) |lane| try std.testing.expectEqual(0, lane.word);
        for (K8.load(&k).to_array(), k) |lane, expected| {
            try std.testing.expectEqual(expected.word, lane.word);
        }
        var stored: [width]E = @splat(E.zero);
        E8.load(&a).store(&stored);
        try testing.expect_elements(&a, &stored);

        const sum = va.multiply_unreduced(&vb).add(&vc.multiply_k_unreduced(&vk))
            .add(&vb.multiply_unreduced(&vc));
        var sum_expected = E.zero;
        for (0..width) |i| {
            // Lanes of K, then lanes of E.
            try std.testing.expectEqual(k[i].add(l[i]).word, vk.add(&vl).to_array()[i].word);
            try std.testing.expectEqual(
                k[i].multiply(l[i]).word,
                vk.multiply(&vl).to_array()[i].word,
            );
            try std.testing.expectEqual(a[i].add(b[i]), va.add(&vb).to_array()[i]);
            try std.testing.expectEqual(a[i].multiply(b[i]), va.multiply(&vb).to_array()[i]);
            try std.testing.expectEqual(a[i].multiply_k(k[i]), va.multiply_k(&vk).to_array()[i]);
            try std.testing.expectEqual(
                a[i].add(b[i]).multiply(c[i]),
                va.add(&vb).multiply(&vc).to_array()[i],
            );
            // Unreduced sums of full and mixed products, reduced per lane or summed.
            const lane_expected = a[i].multiply(b[i]).add(c[i].multiply_k(k[i]))
                .add(b[i].multiply(c[i]));
            try std.testing.expectEqual(lane_expected, sum.reduce().to_array()[i]);
            sum_expected = sum_expected.add(lane_expected);
        }
        try std.testing.expectEqual(sum_expected, sum.sum());
    }
}

// Upstream: `byte_operations_match_their_definitions` of `lanes.rs`: each operation against
// its definition, bit by bit.
test "primitives: byte operations match their definitions" {
    var state: u64 = 0xB17E5;
    var linear: Linear16 = undefined;
    for (0..200) |_| {
        const images8: [8]u8 = @bitCast(testing.next_word(&state));
        var x: Words = undefined;
        for (&x) |*word| word.* = testing.next_word(&state);
        const x_bytes = std.mem.asBytes(&x);
        const mapped = map_bytes(&ByteMap.init(images8), &x);
        for (std.mem.asBytes(&mapped), x_bytes) |actual, byte| {
            var expected: u8 = 0;
            for (images8, 0..) |image, c| {
                if ((byte >> @intCast(c)) & 1 == 1) expected ^= image;
            }
            try std.testing.expectEqual(expected, actual);
        }

        var images16: [16]u32 = undefined;
        for (&images16) |*image| image.* = @truncate(testing.next_word(&state));
        linear.init(&images16);
        const fields = map_fields(&linear, &x);
        for (fields, 0..) |output, f| {
            for (output, x) |actual, word| {
                var expected: u64 = 0;
                for (images16, 0..) |image, bit| {
                    if ((word >> @intCast(16 * f + bit)) & 1 == 1) expected ^= image;
                }
                try std.testing.expectEqual(expected, actual);
            }
        }

        const bits = transpose_bits(&x);
        const bits_bytes = std.mem.asBytes(&bits);
        for (0..64) |n| {
            for (0..8) |row| {
                const expected: u8 = @truncate((x[row] >> @intCast(n)) & 1);
                try std.testing.expectEqual(expected, (bits_bytes[n] >> @intCast(row)) & 1);
            }
        }

        var rows: [16]Words = undefined;
        for (&rows) |*row| {
            for (row) |*word| word.* = testing.next_word(&state);
        }
        const words = transpose_words(rows[0..8]);
        for (0..8) |c| {
            for (0..8) |row| try std.testing.expectEqual(rows[row][c], words[c][row]);
        }
        const bytes = transpose_bytes(&rows);
        for (0..64) |n| {
            for (0..16) |b| {
                const expected = std.mem.asBytes(&rows[b])[n];
                const actual: u8 = @truncate(bytes[n] >> @intCast(8 * b));
                try std.testing.expectEqual(expected, actual);
            }
        }
    }
}
