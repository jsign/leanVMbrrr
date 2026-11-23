//! Keccak-f[1600] one bit position at a time, as the Keccak GKR proves it.
//!
//! Position `j = z + 64 * (x + 5 * y)` is bit `z` of lane `x + 5 * y`. A round is the linear map
//! theta, rho, pi, then chi, then iota.
//!
//! Upstream: `crates/keccak256/src/positions.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const testing = @import("testing.zig");
const assert = stdx.assert;

/// The bit positions of a state. Upstream: `BITS` of `crates/verifier/src/keccak.rs`.
pub const bits = 64 * keccak.state_lanes;

comptime {
    assert(bits == 1600);
    assert(keccak.state_lanes == 25);
}

/// The five positions of a row and slice, which chi mixes. Upstream: `row_positions`.
pub fn row_positions(row: u32, z: u32) [5]u32 {
    assert(row < 5);
    assert(z < 64);
    var result: [5]u32 = undefined;
    for (&result, 0..) |*slot, x| slot.* = 64 * (@as(u32, @intCast(x)) + 5 * row) + z;
    assert(result[4] < bits);
    return result;
}

/// Whether iota flips position `z` of lane 0 in round `round`, counted from 1.
/// Upstream: `iota_bit`.
pub fn iota_bit(round: u32, z: u32) bool {
    assert(round >= 1);
    assert(round <= keccak.rounds);
    assert(z < 64);
    return (keccak.round_constants[round - 1] >> @intCast(z)) & 1 == 1;
}

/// `pi(rho(theta(a)))` over any group whose sum is `xor`: one value of `T` per bit position.
/// Upstream: `linear`.
pub fn linear(comptime T: type, a: []const T, out: []T, comptime xor: fn (T, T) T) void {
    assert(a.len == bits);
    assert(out.len == bits);
    // The parity of each column, then what theta adds to each position of a column.
    var c: [5 * 64]T = undefined;
    for (0..5) |x| {
        for (0..64) |z| {
            var sum = a[64 * x + z];
            for (1..5) |y| sum = xor(sum, a[64 * (x + 5 * y) + z]);
            c[64 * x + z] = sum;
        }
    }
    var d: [5 * 64]T = undefined;
    for (0..5) |x| {
        for (0..64) |z| {
            d[64 * x + z] = xor(c[64 * ((x + 4) % 5) + z], c[64 * ((x + 1) % 5) + (z + 63) % 64]);
        }
    }
    for (0..keccak.state_lanes) |lane| {
        const rotation: u32 = keccak.rho_offsets[lane];
        const lane_to: u32 = keccak.pi_lanes[lane];
        for (0..64) |z| {
            const position_to = 64 * lane_to + (z + rotation) % 64;
            out[position_to] = xor(a[64 * lane + z], d[64 * (lane % 5) + z]);
        }
    }
}

fn test_xor_words(a: u64, b: u64) u64 {
    return a ^ b;
}

fn test_xor_bits(a: bool, b: bool) bool {
    return a != b;
}

/// The position `k` columns along from `j`, in the same row and slice.
/// Upstream: `along` of `crates/verifier/src/keccak.rs`.
fn test_along(j: u32, k: u32) u32 {
    assert(j < bits);
    assert(k < 5);
    const lane = j / 64;
    const result = 64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + j % 64;
    assert(result < bits);
    return result;
}

test "primitives: the positions of a row, iota's bits and the linear map match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/hash/positions.bin");
    defer reader.close(gpa);

    // `row_positions` of every row and slice.
    for (0..5) |row| {
        for (0..64) |z| {
            const got = row_positions(@intCast(row), @intCast(z));
            for (got) |position| try std.testing.expectEqual(reader.word(), position);
        }
    }
    // `iota_bit` of every round, one word per round, bit `z` for position `z`.
    for (1..keccak.rounds + 1) |round| {
        var flips: u64 = 0;
        for (0..64) |z| {
            if (iota_bit(@intCast(round), @intCast(z))) flips |= @as(u64, 1) << @intCast(z);
        }
        try std.testing.expectEqual(reader.word(), flips);
    }
    // `linear` over words, one per position.
    const cases = reader.count();
    try std.testing.expect(cases >= 8);
    var out: [bits]u64 = undefined;
    for (0..cases) |_| {
        const a = reader.words_slice(bits);
        const expected = reader.words_slice(bits);
        linear(u64, a, &out, test_xor_words);
        try std.testing.expectEqualSlices(u64, expected, &out);
    }
    try reader.expect_end();
}

// Upstream: `a_round_matches_the_permutation`.
test "primitives: twenty-four rounds over bit positions are the permutation" {
    var generator: u64 = 3;
    var lanes: [keccak.state_lanes]u64 = undefined;
    for (&lanes) |*lane| lane.* = testing.next_word(&generator);
    var state: [bits]bool = undefined;
    for (&state, 0..) |*bit, j| bit.* = (lanes[j / 64] >> @intCast(j % 64)) & 1 == 1;

    var u: [bits]bool = undefined;
    for (1..keccak.rounds + 1) |round| {
        linear(bool, &state, &u, test_xor_bits);
        for (&state, 0..) |*bit, index| {
            const j: u32 = @intCast(index);
            const chi = u[j] != (!u[test_along(j, 1)] and u[test_along(j, 2)]);
            bit.* = chi != (j < 64 and iota_bit(@intCast(round), j));
        }
    }

    keccak.keccak_f(&lanes);
    for (state, 0..) |bit, j| {
        try std.testing.expectEqual((lanes[j / 64] >> @intCast(j % 64)) & 1 == 1, bit);
    }
}
