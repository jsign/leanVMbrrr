//! Field-element encodings shared by the host and the guest: a count in the exponent, bytes
//! packed into cells, and the hash of a run of cells.
//!
//! Upstream: `crates/aggregation/src/cells.rs`, and `hash_to_scalars` of
//! `crates/fiat_shamir_prover/src/merkle.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const primitives_field = @import("../primitives/field.zig");
const assert = stdx.assert;
const E = field.E;
const Digest = keccak.Digest;

/// A count as the guest carries it: in the exponent, `g^n`. Upstream: `count`.
pub fn count(n: u64) E {
    const power = primitives_field.g_pow(n);
    assert(power.word != 0);
    if (n == 0) assert(power.word == 1);
    return .{ .c0 = power.word, .c1 = 0 };
}

/// Bytes, each in the exponent: how the guest bounds a value it rebuilds (`sp_from_bytes`).
/// Upstream: `exponent_bytes`.
pub fn exponent_bytes(bytes: []const u8, target: []E) void {
    assert(bytes.len == target.len);
    assert(bytes.len <= 64);
    for (bytes, target) |byte, *cell| cell.* = count(byte);
}

/// A 16-byte native value as one cell, little-endian. Upstream: `pack_16_bytes`.
pub fn pack_16_bytes(bytes: *const [16]u8) E {
    const result: E = .{
        .c0 = std.mem.readInt(u64, bytes[0..8], .little),
        .c1 = std.mem.readInt(u64, bytes[8..16], .little),
    };
    assert(std.mem.eql(u8, &result.to_bytes(), bytes));
    assert(@sizeOf(E) == 16);
    return result;
}

/// A digest as the two cells it travels in, low first. Upstream: `hash_to_scalars`.
pub fn hash_to_scalars(digest: *const Digest) [2]E {
    const result = digest.halves();
    assert(Digest.from_halves(result).equal(digest));
    assert(result.len == 2);
    return result;
}

/// The Keccak-256 of cells, each little-endian, which is the order the VM's hash instruction
/// reads a memory cell in: a plain hash over cells, what the guest's `keccak_cells` computes.
/// Upstream: `cell_bytes` hashed.
pub const CellHasher = struct {
    hasher: keccak.Hasher,
    /// The cells hashed so far.
    count: u64,

    pub fn init(target: *CellHasher) void {
        target.hasher.init();
        target.count = 0;
        assert(target.hasher.offset == 0);
    }

    pub fn update(cell_hasher: *CellHasher, values: []const E) void {
        // An `E` in memory is its two limbs, low first, each little-endian.
        comptime assert(@import("builtin").cpu.arch.endian() == .little);
        const bytes = std.mem.sliceAsBytes(values);
        assert(bytes.len == 16 * values.len);
        cell_hasher.hasher.update(bytes);
        cell_hasher.count += values.len;
    }

    pub fn finalize(cell_hasher: *const CellHasher) [2]E {
        // A hash over cells takes whole cells, each 16 bytes.
        assert(cell_hasher.hasher.offset == cell_hasher.count * 16 % keccak.rate_bytes);
        const digest = cell_hasher.hasher.finalize();
        return hash_to_scalars(&digest);
    }
};

test "aggregation: cells pack bytes little-endian, and counts are g-powers" {
    var bytes: [16]u8 = undefined;
    for (&bytes, 0..) |*byte, i| byte.* = @intCast(i + 1);
    const cell = pack_16_bytes(&bytes);
    try std.testing.expectEqual(0x0807060504030201, cell.c0);
    try std.testing.expectEqual(0x100f0e0d0c0b0a09, cell.c1);
    try std.testing.expectEqual(1, count(0).c0);
    try std.testing.expectEqual(2, count(1).c0);
    try std.testing.expectEqual(1 << 40, count(40).c0);
    var hasher: CellHasher = undefined;
    hasher.init();
    hasher.update(&.{cell});
    const digest = keccak.keccak256(&bytes);
    const halves = hasher.finalize();
    try std.testing.expect(halves[0].equal(digest.halves()[0]));
    try std.testing.expect(halves[1].equal(digest.halves()[1]));
}
