//! The prover's primitives: what the fields need beyond the verifier's arithmetic and their one
//! SIMD layer (`field`, `lanes`), Keccak-256 and its batched forms (`hash`), the weighted bit
//! fold (`bit_fold`), multilinear helpers (`multilinear`), and small integer and slice
//! utilities.
//!
//! Upstream: `crates/prover/primitives/src/lib.rs`. Its `transcript` is
//! `src/prover/transcript.zig`, and its `test_rng` has no port: a test reads upstream's inputs
//! from its vector.

const std = @import("std");
const stdx = @import("../stdx.zig");
const root_field = @import("../field.zig");
const testing = @import("testing.zig");
const assert = stdx.assert;

pub const field = @import("field.zig");
pub const lanes = @import("lanes.zig");
pub const bit_fold = @import("bit_fold.zig");
pub const multilinear = @import("multilinear.zig");
pub const hash = @import("hash.zig");

pub const K = root_field.K;
pub const E = root_field.E;
pub const EUnreduced = field.EUnreduced;
pub const BitFold = bit_fold.BitFold;

/// `log2` of a power of two. Anything else is a programmer error.
/// Upstream: `log2_strict_usize`.
pub fn log2_strict(value: u64) u32 {
    assert(@popCount(value) == 1);
    const result: u32 = @ctz(value);
    assert(result < 64);
    assert(@as(u64, 1) << @intCast(result) == value);
    return result;
}

/// `ceil(log2(value))`, zero for a value of at most one. Upstream: `log2_ceil_usize`.
pub fn log2_ceil(value: u64) u32 {
    const result = stdx.log2_ceil(value);
    assert(result <= 64);
    if (value <= 1) assert(result == 0);
    return result;
}

/// The same bytes as a slice of another plain type: no padding, and every bit pattern a value.
/// The length of `source` in bytes must be a whole number of `Target`, and its alignment enough
/// for one. Upstream: `cast_slice`, over its `Plain` types.
pub fn cast_slice(comptime Target: type, source: anytype) []const Target {
    const Source = std.meta.Elem(@TypeOf(source));
    comptime assert(is_plain(Source));
    comptime assert(is_plain(Target));
    const bytes: []const u8 = std.mem.sliceAsBytes(source);
    assert(bytes.len % @sizeOf(Target) == 0);
    assert(@intFromPtr(bytes.ptr) % @alignOf(Target) == 0);
    const result: []const Target = @ptrCast(@alignCast(bytes));
    assert(result.len * @sizeOf(Target) == bytes.len);
    return result;
}

/// Upstream's `Plain`: the integers, K, E, and arrays of them, however deep.
fn is_plain(comptime T: type) bool {
    var Child: type = T;
    while (@typeInfo(Child) == .array) Child = @typeInfo(Child).array.child;
    return Child == u8 or Child == u64 or Child == u128 or Child == K or Child == E;
}

comptime {
    assert(is_plain([64]u8));
    assert(is_plain([8][64]u8));
    assert(!is_plain(bool));
    assert(log2_strict(1) == 0);
    assert(log2_strict(1 << 40) == 40);
    assert(log2_ceil(5) == 3);
}

test "primitives: the integer and slice utilities match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/utilities.bin");
    defer reader.close(gpa);

    const sizes = reader.words_slice(2 * reader.count());
    try std.testing.expect(sizes.len > 2 * 1024);
    for (0..sizes.len / 2) |index| {
        try std.testing.expectEqual(sizes[2 * index + 1], log2_ceil(sizes[2 * index]));
    }
    const powers = reader.words_slice(2 * reader.count());
    try std.testing.expectEqual(2 * 64, powers.len);
    for (0..powers.len / 2) |index| {
        try std.testing.expectEqual(powers[2 * index + 1], log2_strict(powers[2 * index]));
    }

    const elements = reader.elements(4);
    const words = reader.elements_k(12);
    const bytes = reader.bytes(96);
    try std.testing.expectEqualSlices(u64, @ptrCast(words), @ptrCast(cast_slice(K, elements)));
    try std.testing.expectEqualSlices(u8, bytes, cast_slice(u8, elements));
    try std.testing.expectEqualSlices(u8, bytes, cast_slice(u8, cast_slice(K, elements)));
    try reader.expect_end();
}

test "primitives: log2 of sizes" {
    try std.testing.expectEqual(0, log2_ceil(0));
    try std.testing.expectEqual(0, log2_ceil(1));
    try std.testing.expectEqual(1, log2_ceil(2));
    try std.testing.expectEqual(2, log2_ceil(3));
    try std.testing.expectEqual(10, log2_ceil(1024));
    try std.testing.expectEqual(11, log2_ceil(1025));
    try std.testing.expectEqual(63, log2_strict(1 << 63));
}

test "primitives: cast_slice reads the same bytes as another type" {
    const elements = [_]E{
        .{ .c0 = 1, .c1 = 2, .c2 = 3 },
        .{ .c0 = 4, .c1 = 5, .c2 = 6 },
    };
    const words = cast_slice(K, &elements);
    try std.testing.expectEqual(6, words.len);
    try std.testing.expectEqual(4, words[3].word);
    const bytes = cast_slice(u8, words);
    try std.testing.expectEqual(48, bytes.len);
    try std.testing.expectEqual(6, bytes[40]);
    try std.testing.expectEqual(2, cast_slice(E, bytes[0..48]).len);

    const columns = [_][8]u64{ @splat(0x0807_0605_0403_0201), @splat(0) };
    const column_bytes = cast_slice([64]u8, &columns);
    try std.testing.expectEqual(2, column_bytes.len);
    try std.testing.expectEqual(8, column_bytes[0][63]);
}

test {
    _ = field;
    _ = lanes;
    _ = bit_fold;
    _ = multilinear;
    _ = hash;
    _ = hash.positions;
    _ = @import("lanes/portable.zig");
    _ = @import("lanes/avx2.zig");
    _ = @import("testing.zig");
    _ = @import("../kernels/prover_field.zig");
    _ = @import("../kernels/prover_dot.zig");
    _ = @import("../kernels/prover_stream.zig");
    _ = @import("../kernels/pcs_field.zig");
    _ = @import("../kernels/pcs_fold.zig");
}
