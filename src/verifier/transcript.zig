//! Proof transport and Fiat-Shamir.
//!
//! The sponge itself is `src/sponge.zig`, which the prover shares.
//!
//! Upstream: `crates/verifier/src/transcript.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge_file = @import("../sponge.zig");
const merkle = @import("merkle.zig");
const multilinear = @import("multilinear.zig");
const wire = @import("wire.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const Digest = keccak.Digest;
const Sponge = sponge_file.Sponge;
const grinding_bits = sponge_file.grinding_bits;
const MerklePath = merkle.MerklePath;
const Error = verifier.Error;

/// The most coefficients a sumcheck round sends or derives: the bus GKR's two levels a step
/// are a product of four lines.
pub const round_coefficients_max = 5;

/// The scalar stream, and the Merkle openings: one phase per commitment opened, each query's
/// path in the order the verifier samples them.
///
/// A proof owns nothing. One that `from_bytes` decoded reads its stream out of the bytes it was
/// decoded from, which is why the stream is unaligned, and its openings out of the storage they
/// were unpruned into.
pub const Proof = struct {
    stream: []align(1) const E,
    merkle_openings: []const []const MerklePath,

    pub const Storage = wire.Storage;
    pub const to_bytes = wire.to_bytes;
    pub const from_bytes = wire.from_bytes;
    pub const bytes_max = wire.bytes_max;

    pub fn equal(a: *const Proof, b: *const Proof) bool {
        if (a.stream.len != b.stream.len) return false;
        if (a.merkle_openings.len != b.merkle_openings.len) return false;
        for (a.stream, b.stream) |scalar_a, scalar_b| {
            if (!scalar_a.equal(scalar_b)) return false;
        }
        for (a.merkle_openings, b.merkle_openings) |phase_a, phase_b| {
            if (phase_a.len != phase_b.len) return false;
            for (phase_a, phase_b) |*path_a, *path_b| {
                if (!path_a.equal(path_b)) return false;
            }
        }
        return true;
    }
};

pub const Transcript = struct {
    proof: *const Proof,
    sponge: Sponge,
    /// In elements of E.
    stream_offset: u32,
    /// In phases.
    opening_offset: u32,
    /// False for a replay, which walks the proof and checks none of it.
    checked: bool,

    pub const Options = struct {
        fiat_shamir_iv: Digest,
        public_input: Digest,
        checked: bool,
    };

    pub fn init(target: *Transcript, proof: *const Proof, options: *const Options) void {
        // The wire carries the stream's length and the phase count as `u32`.
        assert(proof.stream.len <= std.math.maxInt(u32));
        assert(proof.merkle_openings.len <= std.math.maxInt(u32));
        target.* = .{
            .proof = proof,
            .sponge = undefined,
            .stream_offset = 0,
            .opening_offset = 0,
            .checked = options.checked,
        };
        target.sponge.init(.{
            .fiat_shamir_iv = options.fiat_shamir_iv,
            .public_input = options.public_input,
        });
    }

    pub fn sample(transcript: *Transcript) E {
        assert(transcript.stream_offset <= transcript.proof.stream.len);
        return transcript.sponge.sample();
    }

    pub fn samples(transcript: *Transcript, target: []E) void {
        assert(target.len <= std.math.maxInt(u32));
        for (target) |*slot| slot.* = transcript.sample();
    }

    fn next(transcript: *Transcript) Error!E {
        assert(transcript.stream_offset <= transcript.proof.stream.len);
        if (transcript.stream_offset >= transcript.proof.stream.len) return error.StreamExhausted;
        const value = transcript.proof.stream[transcript.stream_offset];
        transcript.stream_offset += 1;
        assert(transcript.stream_offset <= transcript.proof.stream.len);
        return value;
    }

    pub fn next_scalar(transcript: *Transcript) Error!E {
        const value = try transcript.next();
        transcript.sponge.observe(value);
        return value;
    }

    pub fn next_scalars(transcript: *Transcript, target: []E) Error!void {
        assert(target.len <= std.math.maxInt(u32));
        for (target) |*slot| slot.* = try transcript.next_scalar();
    }

    /// The nonce is absorbed with its own tag, and the permutation that draws the next challenge
    /// must leave its third lane with the low `bits` bits zero. A grind of zero bits is nothing:
    /// no nonce, no permutation.
    pub fn grind_check(transcript: *Transcript, bits: u32) Error!void {
        assert(bits <= sponge_file.security_bits);
        if (bits == 0) return;
        const nonce = try transcript.next();
        const proof_of_work = transcript.sponge.absorb_nonce(nonce);
        if (transcript.checked) {
            if (!sponge_file.grind_holds(proof_of_work, bits)) return error.GrindingNonce;
        }
    }

    pub const MerkleOptions = struct {
        root: *const Digest,
        block_length: u64,
        queries: []const u64,
        leaf_words: u32,
    };

    /// The opened paths at `queries`, whose leaf images are authenticated against `root`.
    ///
    /// The paths' positions and sizes must be the protocol's, which is reading the proof, as the
    /// stream's length is, so a replay refuses paths that differ too.
    pub fn merkle(transcript: *Transcript, options: MerkleOptions) Error![]const MerklePath {
        const height = try multilinear.log2_strict(options.block_length);
        // What the protocol opens fits the wire format.
        assert(height <= constants.height_max);
        assert(options.leaf_words <= constants.leaf_words_max);
        assert(options.queries.len <= constants.queries_max);
        const openings = transcript.proof.merkle_openings;
        assert(transcript.opening_offset <= openings.len);
        if (transcript.opening_offset >= openings.len) return error.MerkleOpeningMissing;
        const paths = openings[transcript.opening_offset];
        transcript.opening_offset += 1;

        for (paths) |*path| {
            if (path.leaf.len != options.leaf_words) return error.MerkleOpeningShape;
            if (path.siblings.len != height) return error.MerkleOpeningShape;
        }
        if (paths.len != options.queries.len) return error.MerkleOpeningPosition;
        for (paths, options.queries) |*path, query| {
            if (path.leaf_index != query) return error.MerkleOpeningPosition;
        }
        if (transcript.checked) {
            for (paths) |*path| {
                if (!path.root().equal(options.root)) return error.MerkleRootMismatch;
            }
        }
        return paths;
    }

    pub const RoundOptions = struct {
        claim: E,
        eq_factor: ?E,
    };

    /// `target` takes `q(X) := c0 + c1 X + c2 X^2 + ...`, after the round's grind: the round's
    /// error is the degree of the whole round polynomial, eq factor included, over `|E|`.
    pub fn sumcheck_round_poly(
        transcript: *Transcript,
        options: RoundOptions,
        target: []E,
    ) Error!void {
        assert(target.len >= 2);
        assert(target.len <= round_coefficients_max);
        const count: u32 = @intCast(target.len);
        if (options.eq_factor) |eq_factor| {
            // `(1 + r) q(0) + r q(1) == claim`. The transcript contains c1, c2, c3 ...
            const tail = target[1..];
            try transcript.next_scalars(tail);
            target[0] = options.claim.add(eq_factor.multiply(field.sum(tail)));
        } else {
            // `q(0) + q(1) == claim`. The transcript contains c0, c2, c3 ...
            target[0] = try transcript.next_scalar();
            const tail = target[2..];
            try transcript.next_scalars(tail);
            target[1] = options.claim.add(field.sum(tail));
        }
        const degree = count - 1 + @intFromBool(options.eq_factor != null);
        try transcript.grind_check(grinding_bits(degree));
    }

    /// Nothing of the proof is left unread.
    pub fn finish(transcript: *const Transcript) Error!void {
        assert(transcript.stream_offset <= transcript.proof.stream.len);
        assert(transcript.opening_offset <= transcript.proof.merkle_openings.len);
        if (transcript.stream_offset != transcript.proof.stream.len) {
            return error.StreamNotConsumed;
        }
        if (transcript.opening_offset != transcript.proof.merkle_openings.len) {
            return error.MerkleNotConsumed;
        }
    }
};

pub const SumcheckOptions = struct {
    claim: E,
    /// The coefficients of a round's polynomial.
    count: u32,
    /// The point of the eq factor, a coordinate a round, or none.
    equalities: ?[]const E,
};

/// One round per coordinate of `point`, which takes the challenges. Returns the claim they
/// leave.
pub fn sumcheck(transcript: *Transcript, options: SumcheckOptions, point: []E) Error!E {
    assert(options.count >= 2);
    assert(options.count <= round_coefficients_max);
    if (options.equalities) |equalities| assert(equalities.len == point.len);
    var claim = options.claim;
    var message: [round_coefficients_max]E = undefined;
    for (point, 0..) |*coordinate, round| {
        const equality: ?E = if (options.equalities) |equalities| equalities[round] else null;
        try transcript.sumcheck_round_poly(
            .{ .claim = claim, .eq_factor = equality },
            message[0..options.count],
        );
        const challenge = transcript.sample();
        coordinate.* = challenge;
        claim = multilinear.poly_eval(message[0..options.count], challenge);
    }
    return claim;
}

/// The scalars a grind of `bits` bits reads: its nonce, and nothing at zero bits.
pub fn grind_scalars(bits: u32) u32 {
    assert(bits <= sponge_file.security_bits);
    const result: u32 = @intFromBool(bits > 0);
    assert(result <= 1);
    return result;
}

/// The scalars a sumcheck reads: a round sends all its coefficients but one, then grinds for
/// its degree, the eq factor included.
pub fn sumcheck_scalars(shape: struct { rounds: u32, count: u32, eq_factor: bool }) u32 {
    assert(shape.count >= 2);
    assert(shape.count <= round_coefficients_max);
    const degree = shape.count - 1 + @intFromBool(shape.eq_factor);
    return shape.rounds * (shape.count - 1 + grind_scalars(grinding_bits(degree)));
}

test "verifier: a transcript reads its stream once and binds it" {
    const stream = [_]E{ .{ .c0 = 3, .c1 = 4 }, .{ .c0 = 5, .c1 = 6 }, .{ .c0 = 7, .c1 = 8 } };
    const proof: Proof = .{ .stream = &stream, .merkle_openings = &.{} };
    const options: Transcript.Options = .{
        .fiat_shamir_iv = keccak.keccak256("iv"),
        .public_input = Digest.zero,
        .checked = true,
    };
    var transcript: Transcript = undefined;
    transcript.init(&proof, &options);
    try std.testing.expectError(error.StreamNotConsumed, transcript.finish());

    // A sumcheck round without an eq factor reads c0 and c2, and derives c1 from the claim.
    var message: [3]E = undefined;
    const claim: E = .{ .c0 = 9, .c1 = 9 };
    try transcript.sumcheck_round_poly(.{ .claim = claim, .eq_factor = null }, &message);
    try std.testing.expect(message[0].equal(stream[0]));
    try std.testing.expect(message[2].equal(stream[1]));
    const at_zero = multilinear.poly_eval(&message, E.zero);
    const at_one = multilinear.poly_eval(&message, E.one);
    try std.testing.expect(at_zero.add(at_one).equal(claim));

    // With one, it reads c1 and c2, and `(1 + r) q(0) + r q(1)` is the claim.
    var second: Transcript = undefined;
    second.init(&proof, &options);
    const r: E = .{ .c0 = 11, .c1 = 2 };
    try second.sumcheck_round_poly(.{ .claim = claim, .eq_factor = r }, &message);
    try std.testing.expect(message[1].equal(stream[0]));
    const weighted = E.one.add(r).multiply(multilinear.poly_eval(&message, E.zero))
        .add(r.multiply(multilinear.poly_eval(&message, E.one)));
    try std.testing.expect(weighted.equal(claim));

    // Both rounds read the same two scalars, so the two transcripts agree until one reads more.
    try std.testing.expect(transcript.sample().equal(second.sample()));
    _ = try transcript.next_scalar();
    try std.testing.expect(!transcript.sample().equal(second.sample()));
    try std.testing.expectError(error.StreamExhausted, transcript.next_scalar());
    try transcript.finish();
    try std.testing.expectError(error.MerkleOpeningMissing, transcript.merkle(.{
        .root = &Digest.zero,
        .block_length = 4,
        .queries = &.{},
        .leaf_words = 1,
    }));
}
