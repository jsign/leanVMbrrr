//! Fiat-Shamir: a duplex sponge over Keccak-f[1600], in overwrite mode.
//!
//! The rate is lanes 0..16 and the capacity lanes 16..25. A permutation writes waiting scalar `i`
//! over lanes `4i..4i+4`, zeroes the rest of the rate and keeps the capacity. A fifth scalar, or a
//! challenge, permutes what waits, and every challenge takes a permutation of its own.
//!
//! The verifier and the prover share this file, so they cannot disagree on a challenge.
//!
//! Upstream: `crates/verifier/src/transcript.rs` (`Sponge`, `grinding_bits`).

const std = @import("std");
const stdx = @import("stdx.zig");
const field = @import("field.zig");
const keccak = @import("keccak.zig");
const vectors = @import("testing/vectors.zig");
const assert = stdx.assert;
const E = field.E;
const Digest = keccak.Digest;

/// Scalars that wait to be absorbed. Upstream: `RATE_SCALARS`.
pub const rate_scalars = 4;
/// A scalar takes four rate lanes: its two limbs, a zero lane and a tag.
const scalar_lanes = 4;
const rate_lanes = rate_scalars * scalar_lanes;

/// The tag of an observed scalar. Upstream: `DS_OBSERVE`.
pub const tag_observe: u64 = 1;
/// The tag of a grinding nonce. Upstream: `DS_POW_NONCE`.
pub const tag_grind_nonce: u64 = 4;

/// Round-by-round target, in bits: every verifier message's error, after its grind, is at most
/// `2^-security_bits`. Upstream: `SECURITY_BITS`.
pub const security_bits: u32 = 125;
const field_bits: u32 = 128;

comptime {
    assert(rate_lanes == 16);
    assert(rate_lanes * 8 < keccak.rate_bytes);
    assert(rate_lanes < keccak.state_lanes);
    assert(security_bits < field_bits);
    assert(tag_observe != tag_grind_nonce);
}

pub const Sponge = struct {
    state: [keccak.state_lanes]u64,
    pending: [rate_scalars]Pending,
    pending_count: u32,
    /// The challenge a grind's permutation drew, which the next `sample` returns.
    ground: ?E,

    const Pending = struct { value: E, tag: u64 };

    pub const Seed = struct { fiat_shamir_iv: Digest, public_input: Digest };

    /// One permutation of the IV and the public input, from the zero state.
    pub fn init(target: *Sponge, seed: Seed) void {
        target.* = .{
            .state = @splat(0),
            .pending = undefined,
            .pending_count = 0,
            .ground = null,
        };
        target.state[0..4].* = seed.fiat_shamir_iv.words();
        target.state[4..8].* = seed.public_input.words();
        keccak.keccak_f(&target.state);
    }

    fn duplex(sponge: *Sponge) void {
        assert(sponge.pending_count <= rate_scalars);
        // A challenge a grind drew is always sampled before the sponge permutes again.
        assert(sponge.ground == null);
        @memset(sponge.state[0..rate_lanes], 0);
        for (sponge.pending[0..sponge.pending_count], 0..) |pending, i| {
            sponge.state[scalar_lanes * i ..][0..scalar_lanes].* = .{
                pending.value.c0,
                pending.value.c1,
                0,
                pending.tag,
            };
        }
        keccak.keccak_f(&sponge.state);
        sponge.pending_count = 0;
    }

    pub fn absorb(sponge: *Sponge, value: E, tag: u64) void {
        // A grind is followed by a challenge.
        assert(sponge.ground == null);
        assert(tag == tag_observe or tag == tag_grind_nonce);
        if (sponge.pending_count == rate_scalars) sponge.duplex();
        assert(sponge.pending_count < rate_scalars);
        sponge.pending[sponge.pending_count] = .{ .value = value, .tag = tag };
        sponge.pending_count += 1;
    }

    pub fn observe(sponge: *Sponge, value: E) void {
        sponge.absorb(value, tag_observe);
    }

    pub fn sample(sponge: *Sponge) E {
        if (sponge.ground) |challenge| {
            assert(sponge.pending_count == 0);
            sponge.ground = null;
            return challenge;
        }
        sponge.duplex();
        assert(sponge.pending_count == 0);
        return .{ .c0 = sponge.state[0], .c1 = sponge.state[1] };
    }

    /// The permutation input a grind's candidates share: this sponge with a zero nonce absorbed.
    /// A candidate writes its nonce into lane `lane` of `state`, permutes, and reads the proof of
    /// work in lane `proof_of_work_lane`. `absorb_nonce` with the winning nonce reaches the same
    /// output. Upstream: the `base` of `FiatShamirState::grind_from`.
    pub fn grind_template(sponge: *const Sponge) GrindTemplate {
        var trial = sponge.*;
        trial.absorb(E.zero, tag_grind_nonce);
        assert(trial.pending_count >= 1);
        const lane = scalar_lanes * (trial.pending_count - 1);

        var template: GrindTemplate = .{ .state = trial.state, .lane = lane };
        @memset(template.state[0..rate_lanes], 0);
        for (trial.pending[0..trial.pending_count], 0..) |pending, i| {
            template.state[scalar_lanes * i ..][0..scalar_lanes].* = .{
                pending.value.c0,
                pending.value.c1,
                0,
                pending.tag,
            };
        }
        assert(template.state[lane] == 0);
        assert(template.state[lane + 3] == tag_grind_nonce);
        return template;
    }

    /// Absorb a grinding nonce and permute. The output's first two lanes are the next challenge,
    /// kept for `sample`, and its third lane is returned: the proof of work.
    pub fn absorb_nonce(sponge: *Sponge, nonce: E) u64 {
        sponge.absorb(nonce, tag_grind_nonce);
        assert(sponge.pending_count >= 1);
        assert(sponge.pending[sponge.pending_count - 1].tag == tag_grind_nonce);
        sponge.duplex();
        sponge.ground = .{ .c0 = sponge.state[0], .c1 = sponge.state[1] };
        return sponge.state[2];
    }
};

pub const GrindTemplate = struct {
    state: [keccak.state_lanes]u64,
    lane: u32,

    /// The output lane whose low bits a grind zeroes.
    pub const proof_of_work_lane = 2;

    /// The proof of work of one candidate nonce.
    pub fn proof_of_work(template: *const GrindTemplate, nonce: u64) u64 {
        assert(template.lane < rate_lanes);
        assert(template.state[template.lane] == 0);
        var state = template.state;
        state[template.lane] = nonce;
        keccak.keccak_f(&state);
        return state[proof_of_work_lane];
    }
};

/// The grind before a verifier message whose round-by-round error is `numerator / |E|`: the
/// fewest bits that bring it to `2^-security_bits`. A message of degree `d` in its challenges has
/// numerator `d`. Upstream: `grinding_bits`.
pub fn grinding_bits(numerator: u128) u32 {
    const log: u32 = if (numerator <= 1) 0 else 128 - @as(u32, @clz(numerator - 1));
    const result = log -| (field_bits - security_bits);
    assert(result <= security_bits);
    if (numerator <= 8) assert(result == 0);
    return result;
}

/// Whether a proof of work of `bits` bits holds: the low `bits` bits of the lane are zero.
pub fn grind_holds(proof_of_work: u64, bits: u32) bool {
    assert(bits > 0);
    const mask: u64 = if (bits >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    return proof_of_work & mask == 0;
}

comptime {
    // Upstream's table (`crates/fiat_shamir_prover/src/lib.rs`): an error of N/|E| grinds
    // `ceil(log2 N) - 3` bits, and none for N <= 8.
    assert(grinding_bits(0) == 0);
    assert(grinding_bits(1) == 0);
    assert(grinding_bits(8) == 0);
    assert(grinding_bits(9) == 1);
    assert(grinding_bits(16) == 1);
    assert(grinding_bits(17) == 2);
    assert(grinding_bits(1 << 20) == 17);
    assert(grinding_bits((1 << 20) + 1) == 18);
}

test "sponge: a sponge is deterministic, and binds everything it absorbs" {
    const iv = keccak.keccak256("iv");
    const input = keccak.keccak256("input");
    var a: Sponge = undefined;
    var b: Sponge = undefined;
    a.init(.{ .fiat_shamir_iv = iv, .public_input = input });
    b.init(.{ .fiat_shamir_iv = iv, .public_input = input });
    try std.testing.expect(a.sample().equal(b.sample()));

    // Five scalars: the fifth permutes the first four.
    for (0..5) |i| {
        a.observe(.{ .c0 = i, .c1 = 7 });
        b.observe(.{ .c0 = i, .c1 = 7 });
    }
    try std.testing.expectEqual(1, a.pending_count);
    try std.testing.expect(a.sample().equal(b.sample()));

    a.observe(.{ .c0 = 1, .c1 = 0 });
    b.observe(.{ .c0 = 1, .c1 = 1 });
    try std.testing.expect(!a.sample().equal(b.sample()));
}

test "sponge: the seed binds the IV and the public input" {
    const one = keccak.keccak256("one");
    const two = keccak.keccak256("two");
    var a: Sponge = undefined;
    var b: Sponge = undefined;
    var c: Sponge = undefined;
    a.init(.{ .fiat_shamir_iv = one, .public_input = two });
    b.init(.{ .fiat_shamir_iv = two, .public_input = one });
    c.init(.{ .fiat_shamir_iv = one, .public_input = one });
    const sample_a = a.sample();
    try std.testing.expect(!sample_a.equal(b.sample()));
    try std.testing.expect(!sample_a.equal(c.sample()));
}

test "sponge: a grind keeps its challenge for the next sample" {
    var sponge: Sponge = undefined;
    sponge.init(.{ .fiat_shamir_iv = Digest.zero, .public_input = Digest.zero });
    sponge.observe(E.one);
    const proof_of_work = sponge.absorb_nonce(.{ .c0 = 42, .c1 = 0 });
    const state = sponge.state;
    try std.testing.expectEqual(state[2], proof_of_work);
    const challenge = sponge.sample();
    try std.testing.expectEqual(state[0], challenge.c0);
    try std.testing.expectEqual(state[1], challenge.c1);
    // The sample did not permute again.
    try std.testing.expectEqualSlices(u64, &state, &sponge.state);
    try std.testing.expect(sponge.ground == null);
}

test "sponge: the grind template agrees with absorb_nonce, with any number of scalars waiting" {
    for (0..2 * rate_scalars + 1) |waiting| {
        var sponge: Sponge = undefined;
        sponge.init(.{ .fiat_shamir_iv = keccak.keccak256("iv"), .public_input = Digest.zero });
        for (0..waiting) |i| sponge.observe(.{ .c0 = i, .c1 = 99 });

        const template = sponge.grind_template();
        for ([_]u64{ 0, 1, 77, std.math.maxInt(u64) }) |nonce| {
            var trial = sponge;
            const expected = trial.absorb_nonce(.{ .c0 = nonce, .c1 = 0 });
            try std.testing.expectEqual(expected, template.proof_of_work(nonce));
        }
    }
}

test "sponge: grind_holds reads the low bits" {
    try std.testing.expect(grind_holds(0b1000, 3));
    try std.testing.expect(!grind_holds(0b1000, 4));
    try std.testing.expect(grind_holds(0, 64));
    try std.testing.expect(!grind_holds(1 << 63, 64));
}

test "sponge: replays the trace of upstream's prover transcript" {
    const gpa = std.testing.allocator;
    const bytes = try vectors.read(gpa, "generated/primitives/sponge/trace.bin");
    defer gpa.free(bytes);

    // The seed, then operations: a tag byte and its payload.
    var sponge: Sponge = undefined;
    sponge.init(.{
        .fiat_shamir_iv = .{ .bytes = bytes[0..32].* },
        .public_input = .{ .bytes = bytes[32..64].* },
    });
    var offset: u64 = 64;
    var counts = [_]u32{ 0, 0, 0 };
    while (offset < bytes.len) {
        const tag = bytes[@intCast(offset)];
        const payload = bytes[@intCast(offset + 1)..];
        switch (tag) {
            1 => {
                sponge.observe(E.from_bytes(payload[0..16]));
                offset += 1 + 16;
            },
            2 => {
                try std.testing.expect(sponge.sample().equal(E.from_bytes(payload[0..16])));
                offset += 1 + 16;
            },
            3 => {
                const bits: u32 = payload[0];
                const nonce = std.mem.readInt(u64, payload[1..9], .little);
                // The nonce passes, and it is the smallest one that does.
                var trial = sponge;
                const proof_of_work_found = trial.absorb_nonce(.{ .c0 = nonce, .c1 = 0 });
                try std.testing.expect(grind_holds(proof_of_work_found, bits));
                for (0..nonce) |smaller| {
                    trial = sponge;
                    const proof_of_work = trial.absorb_nonce(.{ .c0 = smaller, .c1 = 0 });
                    try std.testing.expect(!grind_holds(proof_of_work, bits));
                }
                _ = sponge.absorb_nonce(.{ .c0 = nonce, .c1 = 0 });
                offset += 1 + 1 + 8;
            },
            else => return error.UnknownTag,
        }
        counts[tag - 1] += 1;
    }
    try std.testing.expectEqual(bytes.len, offset);
    try std.testing.expectEqual(6001, counts[0] + counts[1] + counts[2]);
    // Every kind of operation is exercised.
    for (counts) |count| try std.testing.expect(count > 1000);
}
