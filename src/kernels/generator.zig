//! The input generator and the output checksum that the kernel tests and `src/bench/kernels.zig`
//! share with `oracle/src/bin/bench_kernels.rs`. Both sides compute on the same inputs, so one
//! word says whether a kernel agrees with upstream's.

const std = @import("std");

/// SplitMix64, as `oracle/` implements it.
pub const SplitMix64 = struct {
    state: u64,

    pub fn init(seed: u64) SplitMix64 {
        return .{ .state = seed };
    }

    pub fn next(generator: *SplitMix64) u64 {
        generator.state +%= 0x9E37_79B9_7F4A_7C15;
        var z = generator.state;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    pub fn fill(generator: *SplitMix64, words: []u64) void {
        for (words) |*word| word.* = generator.next();
    }
};

/// A hash of `words` that depends on their order.
pub fn checksum(words: []const u64) u64 {
    var hash: u64 = 0;
    for (words) |word| {
        hash = (hash ^ word) *% 0x9E37_79B9_7F4A_7C15;
        hash ^= hash >> 29;
    }
    return hash;
}

test "kernels: the generator is SplitMix64" {
    // The first outputs of the reference implementation for seed 0 and for seed 1234567.
    var zero = SplitMix64.init(0);
    try std.testing.expectEqual(0xE220A8397B1DCDAF, zero.next());
    try std.testing.expectEqual(0x6E789E6AA1B965F4, zero.next());
    var seeded = SplitMix64.init(1234567);
    try std.testing.expectEqual(6457827717110365317, seeded.next());
    try std.testing.expectEqual(3203168211198807973, seeded.next());
    try std.testing.expectEqual(0, checksum(&.{}));
}
