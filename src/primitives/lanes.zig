//! Several field elements at a time: the prover's one SIMD layer, and the only code of the
//! primitives that may name an architecture.
//!
//! Lanes of field elements, lane `i` holding element `i`:
//! - `K8`: eight elements of K, with `add` and `multiply`.
//! - `E8`: eight elements of E, with `add`, `multiply`, `even_odd`, the mixed product by eight
//!   elements of K (`multiply_k`), and the embedding of eight elements of K (`from_k`).
//! - `Acc8`: eight unreduced sums in E. `E8.multiply_unreduced` and `E8.multiply_k_unreduced`
//!   land products here, `add` adds them, and one reduction ends a sum of many: per lane
//!   (`reduce`) or of all eight (`sum`).
//! - `transpose_bits`: 8 by 64 bit matrix transpose on 64 bytes held as eight words.
//!
//! Upstream: `crates/prover/primitives/src/field/f192x8.rs` and `bits.rs`. Upstream calls `K8`
//! `F64x8` and `E8` `F192x8`.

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

/// Upstream: `F64x8`.
pub const K8 = KLanes(width);
/// Upstream: `F192x8`.
pub const E8 = ELanes(width);
/// Upstream: `Prod8`.
pub const Acc8 = AccLanes(width);

/// 64 bytes as eight words, what `transpose_bits` takes.
pub const Words = implementation.Words;
pub const transpose_bits = implementation.transpose_bits;

/// What every backend declares, for each of its types.
const interface_k = [_][]const u8{
    "zero", "splat", "from_array", "to_array", "load", "add", "multiply",
};
const interface_e = [_][]const u8{
    "zero",                 "splat",    "from_array",         "from_k",
    "to_array",             "load",     "store",              "add",
    "mul_y",                "multiply", "multiply_unreduced", "multiply_k",
    "multiply_k_unreduced", "even_odd",
};
const interface_acc = [_][]const u8{ "zero", "add", "reduce", "sum" };

comptime {
    // A lane holds the same elements whatever its backend.
    assert(std.math.isPowerOfTwo(width));
    assert(@sizeOf(K8) == width * @sizeOf(K));
    assert(@sizeOf(E8) == width * @sizeOf(E));
    assert(@sizeOf(Acc8) == width * @sizeOf(EUnreduced));
    assert(@sizeOf(Words) == 64);
    for (interface_k) |name| assert(@hasDecl(K8, name));
    for (interface_e) |name| assert(@hasDecl(E8, name));
    for (interface_acc) |name| assert(@hasDecl(Acc8, name));
    assert(@hasDecl(implementation, "transpose_bits"));
}

comptime {
    // The design is checked before the program runs, on every lane: y^3 = y + 1, and g^2 is
    // the monomial x^2.
    @setEvalBranchQuota(100_000);
    const y: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };
    const y2 = E8.splat(y).multiply(&E8.splat(y));
    const y3 = y2.multiply(&E8.splat(y)).to_array();
    for (y3) |cube| assert(cube.equal(.{ .c0 = 1, .c1 = 1, .c2 = 0 }));
    // An even number of equal products cancels in the unreduced sum.
    assert(E8.splat(y).multiply_unreduced(&E8.splat(y)).sum().equal(E.zero));
    assert(E8.splat(y).multiply_k(&K8.splat(K.generator)).to_array()[width - 1].c1 == 2);
    const fours = K8.splat(K.generator).multiply(&K8.splat(K.generator)).to_array();
    for (fours) |four| assert(four.word == 4);
    // A row of ones is bit 0 of every byte.
    const ones_row: Words = .{ ~@as(u64, 0), 0, 0, 0, 0, 0, 0, 0 };
    for (transpose_bits(&ones_row)) |word| assert(word == 0x0101_0101_0101_0101);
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

        try expect_k8(&reader, &k.add(&l));
        try expect_e8(&reader, &a.add(&b));
        try expect_e8(&reader, &a.multiply(&b));
        try expect_e8(&reader, &a.add(&b).multiply(&c));
        try expect_e8(&reader, &E8.splat(r).multiply(&a));
        try expect_e8(&reader, &a.multiply_k_unreduced(&k).reduce());

        const sum = a.multiply_unreduced(&b).add(&c.multiply_k_unreduced(&k))
            .add(&b.multiply_unreduced(&c));
        try expect_e8(&reader, &sum.reduce());
        try std.testing.expectEqual(reader.element(), sum.sum());
        try std.testing.expectEqual(sum.sum(), root_field.sum(&sum.reduce().to_array()));

        const split = E8.even_odd(&a, &b);
        try expect_e8(&reader, &split[0]);
        try expect_e8(&reader, &split[1]);

        const transposed = transpose_bits(p);
        try std.testing.expectEqualSlices(u8, reader.bytes(64), std.mem.asBytes(&transposed));
    }
    try reader.expect_end();
}

/// Random elements with the corner cases of the reduction mixed in.
fn test_elements(state: *u64) [width]E {
    var result: [width]E = undefined;
    for (&result) |*slot| slot.* = testing.next_element(state);
    result[2] = .{
        .c0 = std.math.maxInt(u64),
        .c1 = std.math.maxInt(u64),
        .c2 = std.math.maxInt(u64),
    };
    result[5] = E.zero;
    result[6] = .{ .c0 = 1 << 63, .c1 = 1 << 63, .c2 = 1 << 63 };
    assert(result[5].equal(E.zero));
    assert(result[2].c0 == result[2].c2);
    return result;
}

fn test_elements_k(state: *u64) [width]K {
    var result: [width]K = undefined;
    for (&result) |*slot| slot.* = .{ .word = testing.next_word(state) };
    result[1] = .{ .word = std.math.maxInt(u64) };
    result[4] = .{ .word = 0xF000_0000_0000_0000 };
    assert(result[1].word == std.math.maxInt(u64));
    assert(result[4].word >> 60 == 0xF);
    return result;
}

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
            const lane_expected = a[i].multiply(b[i]).add(c[i].multiply_k(k[i]))
                .add(b[i].multiply(c[i]));
            try std.testing.expectEqual(lane_expected, sum.reduce().to_array()[i]);
            sum_expected = sum_expected.add(lane_expected);
        }
        try std.testing.expectEqual(sum_expected, sum.sum());
    }
}

test "primitives: bit transpose matches its definition" {
    var state: u64 = 0xB17E5;
    for (0..200) |_| {
        var x: Words = undefined;
        for (&x) |*word| word.* = testing.next_word(&state);
        const bits = transpose_bits(&x);
        const bits_bytes = std.mem.asBytes(&bits);
        for (0..64) |n| {
            for (0..8) |row| {
                const expected: u8 = @truncate((x[row] >> @intCast(n)) & 1);
                try std.testing.expectEqual(expected, (bits_bytes[n] >> @intCast(row)) & 1);
            }
        }
    }
}
