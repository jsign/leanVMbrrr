//! The few helpers every file leans on.

const std = @import("std");

/// An assertion that stays on in every build mode.
///
/// A failed assertion is a programmer error, and the only correct way to handle corrupt code is
/// to crash. `std.debug.assert` becomes undefined behavior in the unsafe release modes, so we do
/// not use it.
pub inline fn assert(ok: bool) void {
    if (!ok) @panic("assertion failure");
}

/// `ceil(log2(value))`, with `log2_ceil(0) == log2_ceil(1) == 0`.
pub fn log2_ceil(value: u64) u32 {
    const result: u32 = 64 - @clz(value -| 1);
    assert(result <= 64);
    if (result < 64) assert(value <= @as(u64, 1) << @intCast(result));
    return result;
}

/// `log2(value)` for a power of two, or null.
pub fn log2_exact(value: u64) ?u32 {
    if (@popCount(value) != 1) return null;
    const result: u32 = @ctz(value);
    assert(result < 64);
    assert(@as(u64, 1) << @intCast(result) == value);
    return result;
}

/// `ceil(numerator / denominator)`.
pub fn div_ceil(numerator: u64, denominator: u64) u64 {
    assert(denominator > 0);
    const result = numerator / denominator + @intFromBool(numerator % denominator != 0);
    assert(result >= numerator / denominator);
    return result;
}

comptime {
    // Indexes are `u32` or `u64` everywhere, and `@intCast` at the slice they index never traps.
    assert(@bitSizeOf(usize) == 64);
    assert(log2_ceil(1024) == 10);
    assert(log2_ceil(1025) == 11);
    assert(div_ceil(7, 2) == 4);
}

test "stdx: log2 helpers" {
    try std.testing.expectEqual(0, log2_ceil(0));
    try std.testing.expectEqual(0, log2_ceil(1));
    try std.testing.expectEqual(1, log2_ceil(2));
    try std.testing.expectEqual(2, log2_ceil(3));
    try std.testing.expectEqual(64, log2_ceil(std.math.maxInt(u64)));
    try std.testing.expectEqual(null, log2_exact(0));
    try std.testing.expectEqual(null, log2_exact(6));
    try std.testing.expectEqual(63, log2_exact(1 << 63).?);
}

test "stdx: div_ceil" {
    try std.testing.expectEqual(0, div_ceil(0, 6));
    try std.testing.expectEqual(11, div_ceil(64, 6));
    try std.testing.expectEqual(2, div_ceil(12, 6));
}
