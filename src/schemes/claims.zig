//! The claims an aggregate proof attests, and their byte form: shared by the library, which
//! proves and verifies them, and the sidecar's client, which builds neither.
//!
//! The byte form is specified in `bins/leanvm-sidecar/README.md` (Claims), integers little
//! endian:
//!
//!     leanXMSS claims      count (u64), then per claim: pubkey (32 bytes), message (32 bytes)
//!     leanSPHINCS claims   count (u64), then per claim: pubkey (32 bytes), message (32 bytes)
//!     DA commitment        u8: 0, or 1 then the root (32 bytes)
//!
//! Decoding is canonical: it rejects any other flag and trailing bytes. Order is kept, sorted or
//! not.
//!
//! Upstream holds the claims in vectors. Here a claim in memory is its 64 bytes, so decoded
//! claims are views into the bytes they were decoded from, and nothing is allocated or copied.
//!
//! Upstream: `crates/claims/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const lean_xmss = @import("lean_xmss.zig");
const lean_sphincs = @import("lean_sphincs.zig");
const assert = stdx.assert;

/// One claim, in bytes: a public key and a message.
pub const claim_bytes = 64;
/// A DA commitment, in bytes.
pub const da_commitment_bytes = 32;
const count_bytes = @sizeOf(u64);

/// One leanXMSS claim: a pubkey, and the message it signed at whatever leaf index its signature
/// carries. Upstream: `LeanXmssClaim`.
pub const LeanXmssClaim = extern struct {
    public_key: lean_xmss.PublicKey,
    message: lean_xmss.Message,
};

/// One leanSPHINCS claim: a pubkey, and the message it signed. Upstream: `LeanSphincsClaim`.
pub const LeanSphincsClaim = extern struct {
    public_key: lean_sphincs.PublicKey,
    message: lean_sphincs.Message,
};

comptime {
    assert(lean_xmss.public_key_bytes == 32);
    assert(lean_sphincs.public_key_bytes == 32);
    assert(lean_xmss.message_bytes == 32);
    assert(lean_sphincs.message_bytes == 32);
    // A claim in memory is its encoding, at any address.
    assert(@sizeOf(LeanXmssClaim) == claim_bytes);
    assert(@sizeOf(LeanSphincsClaim) == claim_bytes);
    assert(@alignOf(LeanXmssClaim) == 1);
    assert(@alignOf(LeanSphincsClaim) == 1);
    assert(@offsetOf(LeanXmssClaim, "message") == lean_xmss.public_key_bytes);
    assert(@offsetOf(LeanSphincsClaim, "message") == lean_sphincs.public_key_bytes);
}

/// What an aggregate proof proves: every `(pubkey, message)` claim of two lists, one of leanXMSS
/// and one of leanSPHINCS, had a valid signature, and, optionally, a commitment is the root of a
/// well-formed matrix of blobs.
///
/// Each list is strictly sorted (so without duplicates), and may be empty. The lists and the
/// commitment are borrowed: from the caller, or from the bytes `from_bytes` decoded.
/// Upstream: `AggregateClaims`.
pub const AggregateClaims = struct {
    lean_xmss: []const LeanXmssClaim,
    lean_sphincs: []const LeanSphincsClaim,
    /// Null for no blobs.
    da_commitment: ?*const [da_commitment_bytes]u8,

    /// No claim and no blobs. Upstream: `AggregateClaims::default`.
    pub const empty: AggregateClaims = .{
        .lean_xmss = &.{},
        .lean_sphincs = &.{},
        .da_commitment = null,
    };

    /// The number of `(pubkey, message)` claims, not of distinct signers: a pubkey may sign
    /// several messages. Upstream: `num_signature_claims`.
    pub fn signature_claims_count(claims: *const AggregateClaims) u64 {
        const result: u64 = claims.lean_xmss.len + claims.lean_sphincs.len;
        assert(result >= claims.lean_xmss.len);
        assert(result >= claims.lean_sphincs.len);
        return result;
    }

    /// How many bytes `to_bytes` writes.
    pub fn encoded_bytes(claims: *const AggregateClaims) u64 {
        const tail: u64 = if (claims.da_commitment == null) 1 else 1 + da_commitment_bytes;
        const result = 2 * count_bytes + claims.signature_claims_count() * claim_bytes + tail;
        assert(result >= 2 * count_bytes + 1);
        assert((result - 2 * count_bytes - tail) % claim_bytes == 0);
        return result;
    }

    /// Encodes the claims into the front of `target`, which has room for `encoded_bytes`, and
    /// returns the bytes written, which `from_bytes` reads back. Upstream: `to_bytes`.
    pub fn to_bytes(claims: *const AggregateClaims, target: []u8) []const u8 {
        const total = claims.encoded_bytes();
        assert(target.len >= total);
        var rest = target[0..@intCast(total)];
        rest = encode_claims(rest, std.mem.sliceAsBytes(claims.lean_xmss));
        rest = encode_claims(rest, std.mem.sliceAsBytes(claims.lean_sphincs));
        if (claims.da_commitment) |root| {
            assert(rest.len == 1 + da_commitment_bytes);
            rest[0] = 1;
            rest[1..][0..da_commitment_bytes].* = root.*;
        } else {
            assert(rest.len == 1);
            rest[0] = 0;
        }
        return target[0..@intCast(total)];
    }

    /// Decodes claims, null if the bytes are not exactly one encoding. The claims point into
    /// `bytes`. Upstream: `from_bytes`.
    pub fn from_bytes(bytes: []const u8) ?AggregateClaims {
        var rest = bytes;
        const xmss_bytes = decode_claims(&rest) orelse return null;
        const sphincs_bytes = decode_claims(&rest) orelse return null;
        if (rest.len == 0) return null;
        const da_commitment: ?*const [da_commitment_bytes]u8 = switch (rest[0]) {
            0 => if (rest.len == 1) null else return null,
            1 => if (rest.len == 1 + da_commitment_bytes) rest[1..][0..32] else return null,
            else => return null,
        };
        const result: AggregateClaims = .{
            .lean_xmss = std.mem.bytesAsSlice(LeanXmssClaim, xmss_bytes),
            .lean_sphincs = std.mem.bytesAsSlice(LeanSphincsClaim, sphincs_bytes),
            .da_commitment = da_commitment,
        };
        assert(result.encoded_bytes() == bytes.len);
        return result;
    }

    pub fn equal(a: *const AggregateClaims, b: *const AggregateClaims) bool {
        const a_xmss = std.mem.sliceAsBytes(a.lean_xmss);
        const a_sphincs = std.mem.sliceAsBytes(a.lean_sphincs);
        if (!std.mem.eql(u8, a_xmss, std.mem.sliceAsBytes(b.lean_xmss))) return false;
        if (!std.mem.eql(u8, a_sphincs, std.mem.sliceAsBytes(b.lean_sphincs))) return false;
        if (a.da_commitment == null or b.da_commitment == null) {
            return a.da_commitment == null and b.da_commitment == null;
        }
        return std.mem.eql(u8, a.da_commitment.?, b.da_commitment.?);
    }
};

/// Writes a count and that many claims, `claims` being their bytes, to the front of `target`,
/// and returns what is left of it. Upstream: `encode_claims`.
fn encode_claims(target: []u8, claims: []const u8) []u8 {
    assert(claims.len % claim_bytes == 0);
    assert(target.len >= count_bytes + claims.len);
    std.mem.writeInt(u64, target[0..count_bytes], claims.len / claim_bytes, .little);
    @memcpy(target[count_bytes..][0..claims.len], claims);
    return target[count_bytes + claims.len ..];
}

/// Reads a count and that many claims off the front of `bytes`, and returns the claims' bytes.
/// A forged count reads nothing. Upstream: `decode_claims`.
fn decode_claims(bytes: *[]const u8) ?[]const u8 {
    if (bytes.len < count_bytes) return null;
    const count = std.mem.readInt(u64, bytes.*[0..count_bytes], .little);
    const rest = bytes.*[count_bytes..];
    if (count > rest.len / claim_bytes) return null;
    const claims = rest[0..@intCast(count * claim_bytes)];
    bytes.* = rest[claims.len..];
    assert(claims.len % claim_bytes == 0);
    assert(claims.len / claim_bytes == count);
    return claims;
}

/// Which covered claims an aggregation proves. Upstream: `OutputClaims`.
pub const OutputClaims = union(enum) {
    /// Every covered signature claim. The DA root is the blobs' if any, otherwise the first
    /// child's that has one, otherwise none.
    all,
    /// Exactly these, each covered by the inputs.
    only: *const AggregateClaims,
};

const testing = std.testing;

/// Fills `target` with bytes that differ from place to place and from one `salt` to another.
fn test_fill(target: []u8, salt: u8) void {
    assert(target.len > 0);
    for (target, 0..) |*byte, i| byte.* = @truncate(i * 131 + @as(u32, salt) * 29 + 7);
    assert(target[0] == @as(u8, @truncate(@as(u32, salt) * 29 + 7)));
}

// The layout of `bins/leanvm-sidecar/README.md` (Claims), field by field.
test "claims: the bytes are the sidecar's layout" {
    var xmss: [2]LeanXmssClaim = undefined;
    var sphincs: [1]LeanSphincsClaim = undefined;
    test_fill(std.mem.sliceAsBytes(&xmss), 1);
    test_fill(std.mem.sliceAsBytes(&sphincs), 2);
    var root: [da_commitment_bytes]u8 = undefined;
    test_fill(&root, 3);
    const claims: AggregateClaims = .{
        .lean_xmss = &xmss,
        .lean_sphincs = &sphincs,
        .da_commitment = &root,
    };
    try testing.expectEqual(3, claims.signature_claims_count());

    var buffer: [512]u8 = undefined;
    const bytes = claims.to_bytes(&buffer);
    try testing.expectEqual(8 + 2 * 64 + 8 + 64 + 1 + 32, bytes.len);
    try testing.expectEqual(bytes.len, claims.encoded_bytes());
    // The leanXMSS claims: a count, then per claim the pubkey and the message.
    try testing.expectEqualSlices(u8, &.{ 2, 0, 0, 0, 0, 0, 0, 0 }, bytes[0..8]);
    try testing.expectEqualSlices(u8, &xmss[0].public_key.to_bytes(), bytes[8..40]);
    try testing.expectEqualSlices(u8, &xmss[0].message, bytes[40..72]);
    try testing.expectEqualSlices(u8, &xmss[1].public_key.merkle_root, bytes[72..88]);
    try testing.expectEqualSlices(u8, &xmss[1].public_key.public_param, bytes[88..104]);
    try testing.expectEqualSlices(u8, &xmss[1].message, bytes[104..136]);
    // The leanSPHINCS claims, alike.
    try testing.expectEqualSlices(u8, &.{ 1, 0, 0, 0, 0, 0, 0, 0 }, bytes[136..144]);
    try testing.expectEqualSlices(u8, &sphincs[0].public_key.pk_seed, bytes[144..160]);
    try testing.expectEqualSlices(u8, &sphincs[0].public_key.root, bytes[160..176]);
    try testing.expectEqualSlices(u8, &sphincs[0].message, bytes[176..208]);
    // The DA commitment: 1, then the root.
    try testing.expectEqual(1, bytes[208]);
    try testing.expectEqualSlices(u8, &root, bytes[209..241]);

    // Without blobs the last byte is 0, and with no claim only the counts are left.
    const no_blobs: AggregateClaims = .{
        .lean_xmss = &xmss,
        .lean_sphincs = &sphincs,
        .da_commitment = null,
    };
    const no_blobs_bytes = no_blobs.to_bytes(&buffer);
    try testing.expectEqual(209, no_blobs_bytes.len);
    try testing.expectEqual(0, no_blobs_bytes[208]);
    const empty_bytes = AggregateClaims.empty.to_bytes(&buffer);
    try testing.expectEqualSlices(u8, &@as([17]u8, @splat(0)), empty_bytes);
    try testing.expectEqual(0, AggregateClaims.empty.signature_claims_count());
}

test "claims: every shape of claims round trips, in the order given" {
    var xmss: [3]LeanXmssClaim = undefined;
    var sphincs: [3]LeanSphincsClaim = undefined;
    test_fill(std.mem.sliceAsBytes(&xmss), 4);
    test_fill(std.mem.sliceAsBytes(&sphincs), 5);
    // Not sorted: decoding keeps the order.
    try testing.expect(xmss[0].public_key.order(&xmss[1].public_key) != .eq);
    var root: [da_commitment_bytes]u8 = undefined;
    test_fill(&root, 6);

    var buffer: [512]u8 = undefined;
    var buffer_again: [512]u8 = undefined;
    for (0..4) |xmss_count| {
        for (0..4) |sphincs_count| {
            for ([_]?*const [da_commitment_bytes]u8{ null, &root }) |da_commitment| {
                const claims: AggregateClaims = .{
                    .lean_xmss = xmss[0..xmss_count],
                    .lean_sphincs = sphincs[0..sphincs_count],
                    .da_commitment = da_commitment,
                };
                const bytes = claims.to_bytes(&buffer);
                const decoded = AggregateClaims.from_bytes(bytes) orelse {
                    return error.TestUnexpectedResult;
                };
                try testing.expect(decoded.equal(&claims));
                const claims_count = decoded.signature_claims_count();
                try testing.expectEqual(xmss_count + sphincs_count, claims_count);
                try testing.expectEqualSlices(u8, bytes, decoded.to_bytes(&buffer_again));
                // The decoded claims are views into the bytes.
                if (xmss_count > 0) {
                    const first: [*]const u8 = @ptrCast(&decoded.lean_xmss[0]);
                    try testing.expectEqual(bytes.ptr + 8, first);
                }
                const output: OutputClaims = .{ .only = &decoded };
                try testing.expect(output.only.equal(&claims));
            }
        }
    }
    const all: OutputClaims = .all;
    try testing.expect(all == .all);
}

test "claims: decoding is canonical" {
    var xmss: [2]LeanXmssClaim = undefined;
    var sphincs: [1]LeanSphincsClaim = undefined;
    test_fill(std.mem.sliceAsBytes(&xmss), 7);
    test_fill(std.mem.sliceAsBytes(&sphincs), 8);
    var root: [da_commitment_bytes]u8 = undefined;
    test_fill(&root, 9);
    var buffer: [512]u8 = undefined;
    var mutated: [512]u8 = undefined;

    for ([_]?*const [da_commitment_bytes]u8{ null, &root }) |da_commitment| {
        const claims: AggregateClaims = .{
            .lean_xmss = &xmss,
            .lean_sphincs = &sphincs,
            .da_commitment = da_commitment,
        };
        const bytes = claims.to_bytes(&buffer);
        try testing.expect(AggregateClaims.from_bytes(bytes) != null);

        // Trailing bytes are rejected, and so is every proper prefix.
        @memcpy(mutated[0..bytes.len], bytes);
        mutated[bytes.len] = 0;
        try testing.expect(AggregateClaims.from_bytes(mutated[0 .. bytes.len + 1]) == null);
        for (0..bytes.len) |length| {
            try testing.expect(AggregateClaims.from_bytes(bytes[0..length]) == null);
        }

        // Any other option tag is rejected, and so is a tag that belies what follows it.
        const tag_at = 8 + 2 * 64 + 8 + 64;
        for (2..256) |tag| {
            mutated[tag_at] = @intCast(tag);
            try testing.expect(AggregateClaims.from_bytes(mutated[0..bytes.len]) == null);
        }
        mutated[tag_at] = if (da_commitment == null) 1 else 0;
        try testing.expect(AggregateClaims.from_bytes(mutated[0..bytes.len]) == null);
        mutated[tag_at] = bytes[tag_at];
        try testing.expect(AggregateClaims.from_bytes(mutated[0..bytes.len]) != null);

        // A count that claims more than the bytes hold is rejected, whatever its size.
        for ([_]u64{ 3, 4, 1 << 32, (1 << 58) + 2, std.math.maxInt(u64) }) |count| {
            std.mem.writeInt(u64, mutated[0..8], count, .little);
            try testing.expect(AggregateClaims.from_bytes(mutated[0..bytes.len]) == null);
        }
        // A count that claims less leaves bytes over.
        std.mem.writeInt(u64, mutated[0..8], 1, .little);
        try testing.expect(AggregateClaims.from_bytes(mutated[0..bytes.len]) == null);
    }
    try testing.expect(AggregateClaims.from_bytes(&.{}) == null);
    try testing.expect(AggregateClaims.from_bytes(&@as([16]u8, @splat(0))) == null);
    try testing.expect(AggregateClaims.from_bytes(&@as([17]u8, @splat(0))) != null);
}
