//! Field-element encodings shared by the host and the guest: a count in the exponent, bytes
//! packed into cells, and the hash of a run of cells or words.
//!
//! Upstream: `crates/aggregation/src/cells.rs`, and `hash_to_scalars` of
//! `crates/fiat_shamir_prover/src/merkle.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const primitives_field = @import("../primitives/field.zig");
const da = @import("../da/da.zig");
const assert = stdx.assert;
const E = field.E;
const Digest = keccak.Digest;

/// A count as the guest carries it: in the exponent, `g^n`. Upstream: `count`.
pub fn count(n: u64) E {
    const power = primitives_field.g_pow(n);
    assert(power.word != 0);
    if (n == 0) assert(power.word == 1);
    return .{ .c0 = power.word, .c1 = 0, .c2 = 0 };
}

/// A 16-byte native value as one cell, little-endian: a word whose top limb is zero.
/// Upstream: `pack_16_bytes`.
pub fn pack_16_bytes(bytes: *const [16]u8) E {
    const result: E = .{
        .c0 = std.mem.readInt(u64, bytes[0..8], .little),
        .c1 = std.mem.readInt(u64, bytes[8..16], .little),
        .c2 = 0,
    };
    assert(std.mem.eql(u8, result.to_bytes()[0..16], bytes));
    assert(result.c2 == 0);
    return result;
}

/// Up to eight bytes, little-endian, as a cell's low limb. Upstream: `low_limb`.
pub fn low_limb(bytes: []const u8) E {
    assert(bytes.len <= 8);
    var limb: [8]u8 = @splat(0);
    @memcpy(limb[0..bytes.len], bytes);
    const result: E = .{ .c0 = std.mem.readInt(u64, &limb, .little), .c1 = 0, .c2 = 0 };
    assert(result.c1 == 0 and result.c2 == 0);
    return result;
}

/// A LeanDA symbol as the guest reads it: a word whose top limb is zero. Upstream: `symbol`.
pub fn symbol(s: da.Symbol) E {
    const result: E = .{ .c0 = @truncate(s), .c1 = @intCast(s >> 64), .c2 = 0 };
    assert(result.c2 == 0);
    return result;
}

/// A digest as the two cells it travels in, low first. Upstream: `hash_to_scalars`.
pub fn hash_to_scalars(digest: *const Digest) [2]E {
    const result = digest.halves();
    assert(Digest.from_halves(result).equal(digest));
    assert(result.len == 2);
    return result;
}

/// The Keccak-256 of cells (16 bytes each, top limb zero) and deferred words (24 bytes each,
/// zero-padded to whole 16-byte cells). Upstream: `cell_bytes` and `word_bytes` hashed.
pub const CellHasher = struct {
    hasher: keccak.Hasher,
    /// Bytes hashed so far.
    bytes: u64,

    pub fn init(target: *CellHasher) void {
        target.hasher.init();
        target.bytes = 0;
        assert(target.hasher.offset == 0);
    }

    /// Hash each cell's two low limbs little-endian; every cell's top limb must be zero.
    pub fn update(cell_hasher: *CellHasher, values: []const E) void {
        for (values) |cell| {
            // A hashed cell's top limb is zero.
            assert(cell.c2 == 0);
            const encoded = cell.to_bytes();
            cell_hasher.hasher.update(encoded[0..16]);
        }
        cell_hasher.bytes += 16 * values.len;
        assert(cell_hasher.bytes % 16 == 0);
    }

    /// Hash full 192-bit words (24 bytes each, little-endian), zero-padded to a multiple of
    /// 16 bytes: how the statement hashes its deferred words (`pack_pair` in the guest).
    /// Upstream: `word_bytes`.
    pub fn update_words_padded(cell_hasher: *CellHasher, point: []const E, value: E) void {
        for (point) |word| {
            const encoded = word.to_bytes();
            cell_hasher.hasher.update(&encoded);
        }
        const value_encoded = value.to_bytes();
        cell_hasher.hasher.update(&value_encoded);
        const raw_bytes: u64 = 24 * (point.len + 1);
        const rem = raw_bytes % 16;
        if (rem != 0) {
            assert(rem == 8);
            const pad: [8]u8 = @splat(0);
            cell_hasher.hasher.update(&pad);
            cell_hasher.bytes += raw_bytes + 8;
        } else {
            cell_hasher.bytes += raw_bytes;
        }
        assert(cell_hasher.bytes % 16 == 0);
    }

    pub fn finalize(cell_hasher: *const CellHasher) [2]E {
        assert(cell_hasher.bytes % 16 == 0);
        assert(cell_hasher.hasher.offset == cell_hasher.bytes % keccak.rate_bytes);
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
    try std.testing.expectEqual(0, cell.c2);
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
