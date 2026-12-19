//! Proof transport and Fiat-Shamir.
//!
//! A proof is bytes read by two cursors until they meet: 24 bytes a scalar, 32 a digest, 8 a
//! word. The front cursor reads every absorbed value, in transcript order. The back cursor reads
//! the Merkle openings from the end, a token at a time: a row, its words little-endian, or a
//! 32-byte sibling, each the last bytes left. An opening is the rows at the distinct positions,
//! ascending, then each sibling no path gives, bottom level first, left to right.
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
const merkle_file = @import("merkle.zig");
const multilinear = @import("multilinear.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Digest = keccak.Digest;
const Sponge = sponge_file.Sponge;
const MerklePath = merkle_file.MerklePath;
const Node = merkle_file.Node;
const Error = verifier.Error;

const phases_max = constants.phases_max;
const queries_max = constants.queries_max;
const leaf_words_max = constants.leaf_words_max;
const height_max = constants.height_max;
const paths_max = phases_max * queries_max;

comptime {
    assert(queries_max <= std.math.maxInt(u16));
}

/// The most coefficients a sumcheck round sends or derives: the bus GKR's two levels a step
/// are a product of four lines.
pub const round_coefficients_max = 5;

/// What a walk read of the proof: its scalars, and each Merkle opening as one whole path per
/// query, in the order the verifier sampled them.
pub const Read = struct {
    scalars: []const E,
    openings: []const []const MerklePath,

    pub fn equal(a: *const Read, b: *const Read) bool {
        assert(a.scalars.len <= verifier.stream_scalars_max);
        assert(b.scalars.len <= verifier.stream_scalars_max);
        if (a.scalars.len != b.scalars.len) return false;
        if (a.openings.len != b.openings.len) return false;
        for (a.scalars, b.scalars) |scalar_a, scalar_b| {
            if (!scalar_a.equal(scalar_b)) return false;
        }
        for (a.openings, b.openings) |phase_a, phase_b| {
            if (phase_a.len != phase_b.len) return false;
            for (phase_a, phase_b) |*path_a, *path_b| {
                if (!path_a.equal(path_b)) return false;
            }
        }
        return true;
    }
};

const MerkleScratch = struct {
    positions: [queries_max]u64,
    path_nodes: [queries_max]u16,
    siblings: [queries_max]Node,
    parents: [queries_max]u16,
    levels: [2]Level,

    const Level = struct {
        indexes: [queries_max]u64,
        hashes: [queries_max]Node,
        count: u32,
    };
};

/// Where a transcript unprunes a proof's Merkle phases: every path whole, at the protocol's
/// limits, without allocation.
pub const ReadStorage = struct {
    openings: [phases_max][]const MerklePath,
    paths: [paths_max]MerklePath,
    leaves: [paths_max * leaf_words_max]K,
    siblings: [paths_max * height_max]Node,
    scratch: MerkleScratch,

    fn leaf(storage: *ReadStorage, path: u32) *[leaf_words_max]K {
        assert(path < paths_max);
        return storage.leaves[@as(u64, path) * leaf_words_max ..][0..leaf_words_max];
    }

    fn path_siblings(storage: *ReadStorage, path: u32) *[height_max]Node {
        assert(path < paths_max);
        return storage.siblings[@as(u64, path) * height_max ..][0..height_max];
    }
};

const MerkleShape = struct {
    phase: u32,
    distinct: u32,
    height: u32,
    leaf_words: u32,
    row_words: u32,
};

pub const Transcript = struct {
    /// The bytes between the cursors.
    proof: []const u8,
    sponge: Sponge,
    storage: *ReadStorage,
    scalars: ?[]E,
    scalars_count: u32,
    opening_count: u32,
    /// False for a replay, which walks the proof and checks none of it.
    checked: bool,

    pub const Options = struct {
        fiat_shamir_iv: Digest,
        public_input: Digest,
        checked: bool,
        storage: *ReadStorage,
        scalars: ?[]E = null,
    };

    pub fn init(target: *Transcript, proof: []const u8, options: *const Options) void {
        assert(options.fiat_shamir_iv.bytes.len == 32);
        assert(options.public_input.bytes.len == 32);
        target.* = .{
            .proof = proof,
            .sponge = undefined,
            .storage = options.storage,
            .scalars = options.scalars,
            .scalars_count = 0,
            .opening_count = 0,
            .checked = options.checked,
        };
        target.sponge.init(.{
            .fiat_shamir_iv = options.fiat_shamir_iv,
            .public_input = options.public_input,
        });
    }

    pub fn sample(transcript: *Transcript) E {
        assert(transcript.opening_count <= phases_max);
        assert(transcript.proof.len <= std.math.maxInt(u64));
        return transcript.sponge.sample();
    }

    pub fn samples(transcript: *Transcript, target: []E) void {
        assert(target.len <= std.math.maxInt(u32));
        for (target) |*slot| slot.* = transcript.sample();
    }

    fn take_front(transcript: *Transcript, length: u64) Error![]const u8 {
        if (length > transcript.proof.len) return error.ProofExhausted;
        const head = transcript.proof[0..@intCast(length)];
        transcript.proof = transcript.proof[@intCast(length)..];
        assert(head.len == length);
        return head;
    }

    fn word_front(transcript: *Transcript) Error!K {
        const bytes = try transcript.take_front(8);
        return .{ .word = std.mem.readInt(u64, bytes[0..8], .little) };
    }

    /// The last `length` bytes left, for the back cursor.
    fn back(transcript: *Transcript, length: u64) Error![]const u8 {
        if (length > transcript.proof.len) return error.ProofExhausted;
        const at = transcript.proof.len - @as(u64, length);
        const token = transcript.proof[@intCast(at)..];
        transcript.proof = transcript.proof[0..@intCast(at)];
        assert(token.len == length);
        return token;
    }

    fn next(transcript: *Transcript) Error!E {
        const c0 = try transcript.word_front();
        const c1 = try transcript.word_front();
        const c2 = try transcript.word_front();
        const value: E = .{ .c0 = c0.word, .c1 = c1.word, .c2 = c2.word };
        if (transcript.scalars) |buffer| {
            assert(transcript.scalars_count < buffer.len);
            buffer[transcript.scalars_count] = value;
        }
        transcript.scalars_count += 1;
        return value;
    }

    /// A digest, its four words, observed and recorded as its two halves. Upstream: `next_digest`.
    pub fn next_digest(transcript: *Transcript) Error!Digest {
        const bytes = try transcript.take_front(keccak.digest_bytes);
        const digest: Digest = .{ .bytes = bytes[0..keccak.digest_bytes].* };
        for (digest.halves()) |half| {
            if (transcript.scalars) |buffer| {
                assert(transcript.scalars_count < buffer.len);
                buffer[transcript.scalars_count] = half;
            }
            transcript.scalars_count += 1;
            transcript.sponge.observe(half);
        }
        return digest;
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
    /// must leave its fourth lane with the low `bits` bits zero. A grind of zero bits is nothing:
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
        height: u32,
        queries: []const u64,
        row_words: u32,
        leaf_words: u32,
    };

    /// The leaves at `queries` in a tree of `2^height` leaves, authenticated against `root`:
    /// each leaf is `leaf_words - row_words` zeros, then the row the proof carries. A replay
    /// hashes too, to record the paths. Every query is below `2^height`.
    pub fn merkle(transcript: *Transcript, options: MerkleOptions) Error![]const MerklePath {
        const height = options.height;
        assert(height <= height_max);
        assert(options.row_words <= options.leaf_words);
        assert(options.leaf_words <= leaf_words_max);
        assert(options.queries.len <= queries_max);
        assert(transcript.opening_count < phases_max);
        const phase = transcript.opening_count;
        transcript.opening_count += 1;
        if (options.queries.len == 0) {
            transcript.storage.openings[phase] = transcript.storage.paths[0..0];
            return transcript.storage.openings[phase];
        }
        const storage = transcript.storage;
        const positions = distinct_positions(options.queries, &storage.scratch.positions);
        if (height < 64) assert(positions[positions.len - 1] >> @intCast(height) == 0);
        const shape: MerkleShape = .{
            .phase = phase,
            .distinct = @intCast(positions.len),
            .height = height,
            .leaf_words = options.leaf_words,
            .row_words = options.row_words,
        };
        try read_leaves(transcript, &shape);
        try read_siblings(transcript, &shape);
        if (transcript.checked) {
            const roots = &storage.scratch.levels[shape.height % 2];
            for (roots.hashes[0..roots.count]) |hash| {
                if (!std.mem.eql(u8, &hash, &options.root.bytes)) return error.MerkleRootMismatch;
            }
        }
        const base = phase * queries_max;
        const paths = storage.paths[base..][0..options.queries.len];
        for (paths, options.queries) |*path, query| {
            const distinct = base + position_find(positions, query);
            path.* = .{
                .leaf_index = query,
                .leaf = storage.leaf(distinct)[0..options.leaf_words],
                .siblings = storage.path_siblings(distinct)[0..height],
            };
        }
        storage.openings[phase] = paths;
        return paths;
    }

    pub const RoundOptions = struct {
        claim: E,
        eq_factor: ?E,
    };

    /// `target` takes `q(X) := c0 + c1 X + c2 X^2 + ...`.
    pub fn sumcheck_round_poly(
        transcript: *Transcript,
        options: RoundOptions,
        target: []E,
    ) Error!void {
        assert(target.len >= 2);
        assert(target.len <= round_coefficients_max);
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
    }

    /// The cursors meet, nothing of the proof left unread: what the walk read.
    pub fn finish(transcript: *const Transcript) Error!Read {
        assert(transcript.opening_count <= phases_max);
        if (transcript.proof.len != 0) return error.ProofNotConsumed;
        const scalars: []const E = if (transcript.scalars) |buffer|
            buffer[0..transcript.scalars_count]
        else
            &.{};
        return .{
            .scalars = scalars,
            .openings = transcript.storage.openings[0..transcript.opening_count],
        };
    }
};

/// The queries' distinct positions, ascending, in `positions`.
fn distinct_positions(queries: []const u64, positions: *[queries_max]u64) []const u64 {
    assert(queries.len <= queries_max);
    if (queries.len == 0) return positions[0..0];
    @memcpy(positions[0..queries.len], queries);
    std.sort.insertion(u64, positions[0..queries.len], {}, std.sort.asc(u64));
    var count: u32 = 1;
    for (positions[1..queries.len]) |position| {
        if (position == positions[count - 1]) continue;
        positions[count] = position;
        count += 1;
    }
    assert(count <= queries.len);
    return positions[0..count];
}

/// Where `query` sits among the distinct positions. A query is a position.
fn position_find(positions: []const u64, query: u64) u32 {
    assert(positions.len > 0);
    assert(positions.len <= queries_max);
    var low: u32 = 0;
    var high: u32 = @intCast(positions.len);
    // The range halves each step.
    for (0..stdx.log2_ceil(queries_max) + 1) |_| {
        if (high - low <= 1) break;
        const middle = low + (high - low) / 2;
        if (positions[middle] <= query) low = middle else high = middle;
    }
    assert(positions[low] == query);
    return low;
}

/// The leaf at each distinct position: the zero words every leaf of the phase starts with, then
/// its row read from the back cursor.
fn read_leaves(transcript: *Transcript, shape: *const MerkleShape) Error!void {
    assert(shape.distinct > 0);
    assert(shape.row_words <= shape.leaf_words);
    const storage = transcript.storage;
    const zeros = shape.leaf_words - shape.row_words;
    const row_bytes: u64 = @as(u64, shape.row_words) * 8;
    for (0..shape.distinct) |distinct| {
        const path = shape.phase * queries_max + @as(u32, @intCast(distinct));
        const leaf = storage.leaf(path);
        @memset(leaf[0..zeros], K.zero);
        const bytes = try transcript.back(row_bytes);
        for (leaf[zeros..shape.leaf_words], 0..) |*word, index| {
            word.* = .{ .word = std.mem.readInt(u64, bytes[8 * index ..][0..8], .little) };
        }
    }
}

/// Level by level, the nodes the paths climb through, and each path's sibling there.
fn read_siblings(transcript: *Transcript, shape: *const MerkleShape) Error!void {
    assert(shape.distinct > 0);
    assert(shape.distinct <= queries_max);
    assert(shape.height <= height_max);
    const storage = transcript.storage;
    const scratch = &storage.scratch;
    const base = shape.phase * queries_max;
    const leaves = &scratch.levels[0];
    for (0..shape.distinct) |distinct| {
        const path = base + @as(u32, @intCast(distinct));
        leaves.indexes[distinct] = scratch.positions[distinct];
        const hash = merkle_file.hash_leaf(storage.leaf(path)[0..shape.leaf_words]);
        leaves.hashes[distinct] = hash.bytes;
        scratch.path_nodes[distinct] = @intCast(distinct);
    }
    leaves.count = shape.distinct;

    for (0..shape.height) |level| {
        try climb(transcript, @intCast(level % 2));
        for (0..shape.distinct) |distinct| {
            const node = scratch.path_nodes[distinct];
            const path = base + @as(u32, @intCast(distinct));
            storage.path_siblings(path)[level] = scratch.siblings[node];
            scratch.path_nodes[distinct] = scratch.parents[node];
        }
    }
}

/// One level up, from `levels[from]` to the other: each node's sibling, which is the node beside
/// it or the next hash read from the back cursor, and the parents, each hashed once.
fn climb(transcript: *Transcript, from: u1) Error!void {
    const scratch = &transcript.storage.scratch;
    const nodes = &scratch.levels[from];
    const parents = &scratch.levels[from ^ 1];
    assert(nodes.count > 0);
    assert(nodes.count <= queries_max);
    parents.count = 0;
    for (0..nodes.count) |index| {
        const position = nodes.indexes[index];
        const node = &nodes.hashes[index];
        const left_child = position & 1 == 0;
        const sibling_hash: Node = sibling: {
            if (left_child) {
                const beside = index + 1 < nodes.count and nodes.indexes[index + 1] == position + 1;
                if (beside) break :sibling nodes.hashes[index + 1];
            } else {
                const beside = index > 0 and nodes.indexes[index - 1] == position - 1;
                if (beside) break :sibling nodes.hashes[index - 1];
            }
            const bytes = try transcript.back(keccak.digest_bytes);
            break :sibling bytes[0..keccak.digest_bytes].*;
        };
        scratch.siblings[index] = sibling_hash;

        // Two children of one parent are neighbors, and the left one has made the parent.
        const made = parents.count > 0 and parents.indexes[parents.count - 1] == position >> 1;
        if (!made) {
            const pair: merkle_file.Pair = if (left_child)
                .{ .left = node, .right = &sibling_hash }
            else
                .{ .left = &sibling_hash, .right = node };
            parents.indexes[parents.count] = position >> 1;
            parents.hashes[parents.count] = merkle_file.hash_pair(pair).bytes;
            parents.count += 1;
        }
        scratch.parents[index] = @intCast(parents.count - 1);
    }
    assert(parents.count <= nodes.count);
}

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

/// The scalars a sumcheck reads: each round sends all its coefficients but one.
pub fn sumcheck_scalars(shape: struct { rounds: u32, count: u32 }) u32 {
    assert(shape.count >= 2);
    assert(shape.count <= round_coefficients_max);
    return shape.rounds * (shape.count - 1);
}

test "verifier: a transcript reads its stream once and binds it" {
    const gpa = std.testing.allocator;
    const storage = try gpa.create(ReadStorage);
    defer gpa.destroy(storage);
    const stream = [_]E{
        .{ .c0 = 3, .c1 = 4, .c2 = 5 },
        .{ .c0 = 6, .c1 = 7, .c2 = 8 },
        .{ .c0 = 9, .c1 = 10, .c2 = 11 },
    };
    const proof = std.mem.sliceAsBytes(&stream);
    var scalars_a: [4]E = undefined;
    var scalars_b: [4]E = undefined;
    const options_a: Transcript.Options = .{
        .fiat_shamir_iv = keccak.keccak256("iv"),
        .public_input = Digest.zero,
        .checked = true,
        .storage = storage,
        .scalars = &scalars_a,
    };
    var options_b = options_a;
    options_b.scalars = &scalars_b;

    var transcript: Transcript = undefined;
    transcript.init(proof, &options_a);
    try std.testing.expectError(error.ProofNotConsumed, transcript.finish());

    // A sumcheck round without an eq factor reads c0 and c2, and derives c1 from the claim.
    var message: [3]E = undefined;
    const claim: E = .{ .c0 = 9, .c1 = 9, .c2 = 9 };
    try transcript.sumcheck_round_poly(.{ .claim = claim, .eq_factor = null }, &message);
    try std.testing.expect(message[0].equal(stream[0]));
    try std.testing.expect(message[2].equal(stream[1]));
    const at_zero = multilinear.poly_eval(&message, E.zero);
    const at_one = multilinear.poly_eval(&message, E.one);
    try std.testing.expect(at_zero.add(at_one).equal(claim));

    // With one, it reads c1 and c2, and `(1 + r) q(0) + r q(1)` is the claim.
    var second: Transcript = undefined;
    second.init(proof, &options_b);
    const r: E = .{ .c0 = 11, .c1 = 2, .c2 = 3 };
    try second.sumcheck_round_poly(.{ .claim = claim, .eq_factor = r }, &message);
    try std.testing.expect(message[1].equal(stream[0]));
    const weighted = E.one.add(r).multiply(multilinear.poly_eval(&message, E.zero))
        .add(r.multiply(multilinear.poly_eval(&message, E.one)));
    try std.testing.expect(weighted.equal(claim));

    // Both rounds read the same two scalars, so the two transcripts agree until one reads more.
    try std.testing.expect(transcript.sample().equal(second.sample()));
    _ = try transcript.next_scalar();
    try std.testing.expect(!transcript.sample().equal(second.sample()));
    try std.testing.expectError(error.ProofExhausted, transcript.next_scalar());
    const read = try transcript.finish();
    try std.testing.expectEqual(3, read.scalars.len);
    try std.testing.expectError(error.ProofExhausted, transcript.merkle(.{
        .root = &Digest.zero,
        .height = 2,
        .queries = &.{0},
        .row_words = 1,
        .leaf_words = 1,
    }));
}

fn append_merkle_proof(
    height: u32,
    levels: *const [4][8]Digest,
    leaf_words_list: *const [8][3]K,
    set: []const u64,
    out: *[1024]u8,
) []u8 {
    assert(height <= 3);
    // Build the tokens in read order (rows first, then missing siblings bottom-up), then
    // reverse into proof order (back cursor pops from the end).
    var tokens: [32][32]u8 = undefined;
    var token_lens: [32]u32 = undefined;
    var token_count: u32 = 0;
    for (set) |q| {
        const row = std.mem.sliceAsBytes(leaf_words_list[q][1..3]);
        @memcpy(tokens[token_count][0..16], row);
        token_lens[token_count] = 16;
        token_count += 1;
    }
    var known: [8]bool = @splat(false);
    for (set) |q| known[q] = true;
    var span: u64 = @as(u64, 1) << @intCast(height);
    for (0..height) |level| {
        for (0..span) |idx| {
            if (!known[idx] and known[idx ^ 1]) {
                tokens[token_count] = levels[level][idx].bytes;
                token_lens[token_count] = 32;
                token_count += 1;
            }
        }
        var next_known: [8]bool = @splat(false);
        for (0..span) |idx| {
            if (known[idx]) next_known[idx >> 1] = true;
        }
        known = next_known;
        span >>= 1;
    }
    var len: u32 = 0;
    var cursor = token_count;
    while (cursor > 0) {
        cursor -= 1;
        const size = token_lens[cursor];
        @memcpy(out[len..][0..size], tokens[cursor][0..size]);
        len += size;
    }
    return out[0..len];
}

test "verifier: merkle reads the opening the doc gives" {
    const gpa = std.testing.allocator;
    const storage = try gpa.create(ReadStorage);
    defer gpa.destroy(storage);
    var leaf_words_list: [8][3]K = undefined;
    var levels: [4][8]Digest = undefined;
    for (0..8) |q| {
        leaf_words_list[q] = .{
            .{ .word = 0 },
            .{ .word = q + 1 },
            .{ .word = 7 * q + 3 },
        };
        levels[0][q] = merkle_file.hash_leaf(&leaf_words_list[q]);
    }
    for (0..3) |level| {
        const pairs = @as(u32, 4) >> @intCast(level);
        for (0..pairs) |idx| {
            levels[level + 1][idx] = merkle_file.hash_pair(.{
                .left = &levels[level][2 * idx].bytes,
                .right = &levels[level][2 * idx + 1].bytes,
            });
        }
    }
    var proof_buf: [1024]u8 = undefined;
    for (0..4) |height_usize| {
        const height: u32 = @intCast(height_usize);
        const n = @as(u64, 1) << @intCast(height);
        const masks = @as(u64, 1) << @intCast(n);
        for (1..masks) |mask| {
            var set_buf: [8]u64 = undefined;
            var set_len: u32 = 0;
            for (0..n) |q| {
                if ((mask >> @intCast(q)) & 1 == 1) {
                    set_buf[set_len] = q;
                    set_len += 1;
                }
            }
            const set = set_buf[0..set_len];
            var queries_buf: [9]u64 = undefined;
            for (0..set_len) |i| queries_buf[i] = set[set_len - 1 - i];
            queries_buf[set_len] = set[0];
            const queries = queries_buf[0 .. set_len + 1];

            const proof = append_merkle_proof(height, &levels, &leaf_words_list, set, &proof_buf);
            var transcript: Transcript = undefined;
            transcript.init(proof, &.{
                .fiat_shamir_iv = Digest.zero,
                .public_input = Digest.zero,
                .checked = true,
                .storage = storage,
            });
            const paths = try transcript.merkle(.{
                .root = &levels[height][0],
                .height = height,
                .queries = queries,
                .row_words = 2,
                .leaf_words = 3,
            });
            const read = try transcript.finish();
            for (queries, paths, read.openings[0]) |q, *path, *recorded| {
                try std.testing.expectEqualSlices(K, &leaf_words_list[q], path.leaf);
                try std.testing.expectEqual(q, recorded.leaf_index);
                for (0..height) |level| {
                    const sib = levels[level][(q >> @intCast(level)) ^ 1].bytes;
                    try std.testing.expectEqualSlices(u8, &sib, &recorded.siblings[level]);
                }
            }
            // Flipped byte checks: root mismatch when checked, ok when replayed.
            var bad_buf: [1024]u8 = undefined;
            const bad = bad_buf[0..proof.len];
            for (0..proof.len) |at| {
                @memcpy(bad, proof);
                bad[at] ^= 1;
                transcript.init(bad, &.{
                    .fiat_shamir_iv = Digest.zero,
                    .public_input = Digest.zero,
                    .checked = true,
                    .storage = storage,
                });
                const res = transcript.merkle(.{
                    .root = &levels[height][0],
                    .height = height,
                    .queries = queries,
                    .row_words = 2,
                    .leaf_words = 3,
                });
                try std.testing.expectError(error.MerkleRootMismatch, res);
                transcript.init(bad, &.{
                    .fiat_shamir_iv = Digest.zero,
                    .public_input = Digest.zero,
                    .checked = false,
                    .storage = storage,
                });
                _ = try transcript.merkle(.{
                    .root = &levels[height][0],
                    .height = height,
                    .queries = queries,
                    .row_words = 2,
                    .leaf_words = 3,
                });
                _ = try transcript.finish();
            }
            // Short / long proof checks on the first mask per height to keep test quick.
            if (mask == 1 or mask == masks - 1) {
                transcript.init(proof[1..], &.{
                    .fiat_shamir_iv = Digest.zero,
                    .public_input = Digest.zero,
                    .checked = true,
                    .storage = storage,
                });
                try std.testing.expectError(error.ProofExhausted, transcript.merkle(.{
                    .root = &levels[height][0],
                    .height = height,
                    .queries = queries,
                    .row_words = 2,
                    .leaf_words = 3,
                }));
                var long_buf: [1025]u8 = undefined;
                long_buf[0] = 0;
                @memcpy(long_buf[1 .. 1 + proof.len], proof);
                transcript.init(long_buf[0 .. 1 + proof.len], &.{
                    .fiat_shamir_iv = Digest.zero,
                    .public_input = Digest.zero,
                    .checked = true,
                    .storage = storage,
                });
                _ = try transcript.merkle(.{
                    .root = &levels[height][0],
                    .height = height,
                    .queries = queries,
                    .row_words = 2,
                    .leaf_words = 3,
                });
                try std.testing.expectError(error.ProofNotConsumed, transcript.finish());
            }
        }
    }
}

test "verifier: merkle rejects a leaf with a nonzero left out word" {
    const gpa = std.testing.allocator;
    const storage = try gpa.create(ReadStorage);
    defer gpa.destroy(storage);
    const leaves_words = [2][3]K{
        .{ .{ .word = 0 }, .{ .word = 1 }, .{ .word = 3 } },
        .{ .{ .word = 1 }, .{ .word = 2 }, .{ .word = 10 } },
    };
    const leaves = [2]Digest{
        merkle_file.hash_leaf(&leaves_words[0]),
        merkle_file.hash_leaf(&leaves_words[1]),
    };
    const root = merkle_file.hash_pair(.{ .left = &leaves[0].bytes, .right = &leaves[1].bytes });
    for (0..2) |q_usize| {
        const q: u64 = @intCast(q_usize);
        var proof: [48]u8 = undefined;
        proof[0..32].* = leaves[q ^ 1].bytes;
        @memcpy(proof[32..48], std.mem.sliceAsBytes(leaves_words[q][1..3]));
        var transcript: Transcript = undefined;
        transcript.init(&proof, &.{
            .fiat_shamir_iv = Digest.zero,
            .public_input = Digest.zero,
            .checked = true,
            .storage = storage,
        });
        const queries = [1]u64{q};
        const res = transcript.merkle(.{
            .root = &root,
            .height = 1,
            .queries = &queries,
            .row_words = 2,
            .leaf_words = 3,
        });
        if (q == 0) {
            _ = try res;
            _ = try transcript.finish();
        } else {
            try std.testing.expectError(error.MerkleRootMismatch, res);
        }
    }
}
