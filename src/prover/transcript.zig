//! Fiat-Shamir proof transport, prover side.
//!
//! `add_scalar` transmits and binds together, and that is the only way anything enters the
//! state: a transmitted value needs no separate absorb, a value derived from transmitted ones
//! needs none either, and the statement rides the seed the state starts from. So there is no
//! absorb-only method at all. Merkle hints are authenticated by their trees and are not absorbed.
//! The reading side is `src/verifier/transcript.zig`, over the same sponge.
//!
//! A scalar is 24 bytes on the wire and a Merkle root is 32 bytes (bound in the sponge as its
//! two halves).
//!
//! Upstream: `crates/prover/fiat_shamir_prover/src/transcript.rs` and `lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge_file = @import("../sponge.zig");
const constants = @import("../constants.zig");
const Pool = @import("../parallel/pool.zig");
const vectors = @import("../testing/vectors.zig");
const keccak_kernel = @import("../kernels/keccak.zig");
const assert = stdx.assert;
const E = field.E;
const Digest = keccak.Digest;
const Sponge = sponge_file.Sponge;
const GrindTemplate = sponge_file.GrindTemplate;

const ProverState = @This();

/// The longest grind the protocol asks for.
pub const grind_bits_max = 32;
/// Below this many bits a search is a few permutations, not worth a dispatch to the pool.
/// Upstream: the `bits < 10` of `grind`.
const grind_bits_parallel_min = 10;
/// A search of `2^bits` expected permutations gives up after `2^grind_overshoot_log` times that.
const grind_overshoot_log = 10;
/// Nonces one index of the search checks, four at a time. Upstream: `BATCH`.
const grind_batch = 64;

comptime {
    assert(constants.query_grinding_bits <= grind_bits_max);
    assert(grind_bits_max + grind_overshoot_log < 64);
    assert(grind_bits_parallel_min > 2);
}

sponge: Sponge,
/// The proof's front stream (24-byte scalars and 32-byte roots), in memory the caller owns.
stream: []u8,
stream_len: u32,
/// One opening per commitment opened. The bytes stay in the caller's memory.
openings: [constants.phases_max][]const u8,
phase_count: u32,
/// Where a long grind searches.
pool: *Pool,

pub const Options = struct {
    fiat_shamir_iv: Digest,
    public_input: Digest,
    stream: []u8,
    pool: *Pool,
};

pub fn init(state: *ProverState, options: Options) void {
    assert(options.stream.len > 0);
    assert(options.stream.len <= std.math.maxInt(u32));
    state.* = .{
        .sponge = undefined,
        .stream = options.stream,
        .stream_len = 0,
        .openings = undefined,
        .phase_count = 0,
        .pool = options.pool,
    };
    state.sponge.init(.{
        .fiat_shamir_iv = options.fiat_shamir_iv,
        .public_input = options.public_input,
    });
}

/// The byte length of `write_proof`.
pub fn proof_len(state: *const ProverState) u64 {
    assert(state.stream_len <= state.stream.len);
    assert(state.phase_count <= constants.phases_max);
    var total: u64 = state.stream_len;
    for (state.openings[0..state.phase_count]) |opening| total += opening.len;
    return total;
}

/// Write the proof's bytes into `target`: the front stream, then the Merkle openings last phase
/// first, so the verifier's two cursors read them from the front and back until they meet.
pub fn write_proof(state: *const ProverState, target: []u8) []u8 {
    const total = state.proof_len();
    assert(target.len >= total);
    const front = state.stream_bytes();
    @memcpy(target[0..front.len], front);
    var offset: u64 = front.len;
    var phase = state.phase_count;
    while (phase > 0) {
        phase -= 1;
        const opening = state.openings[phase];
        @memcpy(target[@intCast(offset)..][0..opening.len], opening);
        offset += opening.len;
    }
    assert(offset == total);
    return target[0..@intCast(total)];
}

pub fn stream_bytes(state: *const ProverState) []const u8 {
    assert(state.stream_len <= state.stream.len);
    assert(state.phase_count <= constants.phases_max);
    return state.stream[0..state.stream_len];
}

pub fn sample(state: *ProverState) E {
    return state.sponge.sample();
}

pub fn samples(state: *ProverState, target: []E) void {
    for (target) |*challenge| challenge.* = state.sponge.sample();
}

/// Send a Merkle opening (`pcs.merkle.open`). Not absorbed: its binding is the tree itself.
pub fn add_merkle_opening(state: *ProverState, opening: []const u8) void {
    assert(state.phase_count < constants.phases_max);
    assert(opening.len <= std.math.maxInt(u32));
    state.openings[state.phase_count] = opening;
    state.phase_count += 1;
}

/// Transmit a scalar into the proof and bind it into the state.
pub fn add_scalar(state: *ProverState, value: E) void {
    state.sponge.observe(value);
    const bytes = value.to_bytes();
    state.push_bytes(&bytes);
}

pub fn add_scalars(state: *ProverState, values: []const E) void {
    for (values) |value| state.add_scalar(value);
}

/// Transmit a root as its 32 bytes and bind it in the sponge as its two halves.
pub fn add_root(state: *ProverState, root: *const Digest) void {
    for (root.halves()) |half| state.sponge.observe(half);
    state.push_bytes(&root.bytes);
}

/// Send one sumcheck round polynomial, as its coefficients, constant first.
///
/// The message is every coefficient but one: the running claim fixes the remaining one, which
/// the verifier derives, so it is neither sent nor bound. `eq` says whether the round's eq weight
/// was factored out: `c_1` is fixed in a plain round, `c_0` in one whose eq weight was factored
/// out.
pub fn add_round_poly(state: *ProverState, coefficients: []const E, eq: bool) void {
    assert(coefficients.len >= 2);
    assert(coefficients.len <= std.math.maxInt(u32));
    const fixed: u32 = @intFromBool(!eq);
    for (coefficients, 0..) |coefficient, index| {
        if (index != fixed) state.add_scalar(coefficient);
    }
}

/// Proof-of-work grind of `bits` before the next challenge. Binds the smallest passing nonce and
/// transmits it on the stream as raw transport (already bound, so not absorbed again). A grind
/// of zero bits is nothing: no nonce, no permutation.
pub fn grind(state: *ProverState, bits: u32) void {
    assert(bits <= grind_bits_max);
    if (bits == 0) return;
    const nonce = grind_from(&state.sponge, state.pool, .{ .bits = bits, .from = 0 });
    const element: E = .{ .c0 = nonce, .c1 = 0, .c2 = 0 };
    const proof_of_work = state.sponge.absorb_nonce(element);
    assert(sponge_file.grind_holds(proof_of_work, bits));
    const bytes = element.to_bytes();
    state.push_bytes(&bytes);
}

fn push_bytes(state: *ProverState, bytes: []const u8) void {
    assert(bytes.len <= state.stream.len - state.stream_len);
    @memcpy(state.stream[state.stream_len..][0..bytes.len], bytes);
    state.stream_len += @intCast(bytes.len);
}

const GrindOptions = struct { bits: u32, from: u64 };

/// The smallest nonce at least `from` whose permutation, the one drawing the next challenge,
/// leaves the low `bits` bits of its output's fourth lane zero. The sponge is left as it was.
fn grind_from(sponge: *const Sponge, pool: *Pool, options: GrindOptions) u64 {
    assert(options.bits > 0);
    assert(options.bits <= grind_bits_max);
    const search: Search = .{
        .template = sponge.grind_template(),
        .bits = options.bits,
        .start = options.from,
    };
    const nonces_max = @as(u64, 1) << @intCast(options.bits + grind_overshoot_log);
    const batches_max = nonces_max / grind_batch;
    if (options.bits < grind_bits_parallel_min) {
        for (0..batches_max) |batch| {
            if (search.first(batch)) |nonce| return nonce;
        }
        @panic("no grinding nonce");
    }

    // Windows of a quarter of the expected search: the first window holding a hit holds the
    // smallest one. Upstream caps the window at 2^24 nonces.
    const window = @max(1, (@as(u64, 1) << @intCast(@min(options.bits, 26) - 2)) / grind_batch);
    var window_search = search;
    for (0..batches_max / window) |_| {
        if (pool.find_first(window, &window_search, Search.holds)) |index| {
            return window_search.first(index).?;
        }
        window_search.start += window * grind_batch;
    }
    @panic("no grinding nonce");
}

const Search = struct {
    template: GrindTemplate,
    bits: u32,
    start: u64,

    fn holds(search: *const Search, index: u64) bool {
        return search.first(index) != null;
    }

    /// The smallest passing nonce of batch `index`, the nonces from `start + 64 * index`, four
    /// permutations at a time. Upstream: `keccak256::first_nonce`.
    fn first(search: *const Search, index: u64) ?u64 {
        assert(search.bits > 0);
        assert(index <= (std.math.maxInt(u64) - search.start) / grind_batch - 1);
        const Lanes4 = keccak_kernel.Lanes4;
        var template: [keccak.state_lanes]Lanes4 = undefined;
        for (&template, search.template.state) |*lanes, word| lanes.* = @splat(word);
        const base = search.start + index * grind_batch;
        var quad: u64 = 0;
        while (quad < grind_batch) : (quad += 4) {
            var lanes = template;
            const nonce = base + quad;
            lanes[search.template.lane] = .{ nonce, nonce + 1, nonce + 2, nonce + 3 };
            keccak_kernel.permute(Lanes4, &lanes);
            const works: [4]u64 = lanes[GrindTemplate.proof_of_work_lane];
            for (works, 0..) |work, way| {
                if (sponge_file.grind_holds(work, search.bits)) return nonce + way;
            }
        }
        return null;
    }
};

const Replay = struct {
    script: []const u8,
    offset: u64,

    fn take(replay: *Replay, comptime count: u32) *const [count]u8 {
        assert(replay.offset + count <= replay.script.len);
        const bytes = replay.script[@intCast(replay.offset)..][0..count];
        replay.offset += count;
        return bytes;
    }

    fn element(replay: *Replay) E {
        assert(replay.offset <= replay.script.len);
        return E.from_bytes(replay.take(@sizeOf(E)));
    }
};

/// Runs upstream's script on our transcript, and returns how many operations it held.
fn replay_script(state: *ProverState, script: []const u8) !u32 {
    var replay: Replay = .{ .script = script, .offset = 64 };
    var operations: u32 = 0;
    var coefficients: [32]E = undefined;
    while (replay.offset < script.len) : (operations += 1) {
        switch (replay.take(1)[0]) {
            1 => state.add_scalar(replay.element()),
            2 => try std.testing.expect(state.sample().equal(replay.element())),
            3 => state.grind(replay.take(1)[0]),
            4 => {
                const count = replay.take(1)[0];
                const eq = replay.take(1)[0] == 1;
                for (coefficients[0..count]) |*coefficient| coefficient.* = replay.element();
                state.add_round_poly(coefficients[0..count], eq);
            },
            5 => state.add_root(&.{ .bytes = replay.take(32).* }),
            else => return error.UnknownTag,
        }
    }
    try std.testing.expectEqual(script.len, replay.offset);
    return operations;
}

test "prover transcript: the stream is upstream's, at every worker count" {
    const gpa = std.testing.allocator;
    const script = try vectors.read(gpa, "generated/prover_transcript/script.bin");
    defer gpa.free(script);
    const expected = try vectors.read(gpa, "generated/prover_transcript/stream.bin");
    defer gpa.free(expected);
    const stream = try gpa.alloc(u8, expected.len);
    defer gpa.free(stream);

    for ([_]u32{ 1, 4 }) |worker_count| {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = worker_count });
        defer pool.deinit();

        var state: ProverState = undefined;
        state.init(.{
            .fiat_shamir_iv = .{ .bytes = script[0..32].* },
            .public_input = .{ .bytes = script[32..64].* },
            .stream = stream,
            .pool = &pool,
        });
        try std.testing.expectEqual(1201, try replay_script(&state, script));
        try std.testing.expectEqualSlices(u8, expected, state.stream_bytes());
        try std.testing.expectEqual(expected.len, state.proof_len());
    }
}

test "prover transcript: an opening reaches the proof in reverse phase order" {
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 1 });
    defer pool.deinit();

    var stream: [64]u8 = undefined;
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = Digest.zero,
        .public_input = Digest.zero,
        .stream = &stream,
        .pool = &pool,
    });
    const before = state.sponge;
    const first = [_]u8{ 1, 2, 3 };
    const second = [_]u8{ 4, 5 };
    state.add_merkle_opening(&first);
    state.add_merkle_opening(&second);
    // An opening binds nothing.
    try std.testing.expectEqualSlices(u64, &before.state, &state.sponge.state);
    try std.testing.expectEqual(0, state.stream_bytes().len);
    var buffer: [16]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &.{ 4, 5, 1, 2, 3 }, state.write_proof(&buffer));
}
