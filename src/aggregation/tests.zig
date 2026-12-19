//! `aggregate` against upstream's: the four aggregation workloads of `vectors/generated/
//! workloads/`, each what upstream's `aggregate` was called with (`inputs.bin`), the witness and
//! statement it handed its prover (`streams.bin`, `public_input.bin`), the proof (`proof.bin`),
//! and what it returned (`output.bin`). Then upstream's own tests of the crate that need no
//! compiler, on the signers and children those workloads hold.
//!
//! A Debug build builds the witnesses and verifies upstream's aggregates; a release build proves
//! too, which takes seconds a workload.
//!
//! Upstream: `crates/aggregation/src/tests.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const verifier = @import("../verifier/verifier.zig");
const vectors = @import("../testing/vectors.zig");
const Pool = @import("../parallel/pool.zig");
const da = @import("../da/da.zig");
const aggregation = @import("aggregation.zig");
const testing_file = @import("testing.zig");
const proof_file = @import("proof.zig");
const assert = stdx.assert;
const E = field.E;
const Harness = testing_file.Harness;
const Inputs = testing_file.Inputs;
const AggregateProof = aggregation.AggregateProof;
const AggregateClaims = aggregation.AggregateClaims;

const workloads = [_][]const u8{ "xmss1300", "sphincs500", "blobs32", "recursion2" };
/// Proving is a release build's: Debug's field arithmetic is too slow for it.
const proving = builtin.mode != .debug;
const workers = if (proving) 8 else 4;

fn read(gpa: std.mem.Allocator, path_parts: struct { name: []const u8, file: []const u8 }) ![]u8 {
    const name = path_parts.name;
    const file = path_parts.file;
    var path_buffer: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, "generated/workloads/{s}/{s}", .{ name, file });
    assert(path.len > 0);
    return vectors.read(gpa, path);
}

/// `output.bin`: the claims' bytes and the aggregate's, each after its length.
const Output = struct {
    bytes: []u8,
    claims: []const u8,
    proof: []const u8,

    fn read_from(target: *Output, gpa: std.mem.Allocator, name: []const u8) !void {
        target.bytes = try read(gpa, .{ .name = name, .file = "output.bin" });
        assert(target.bytes.len > 8);
        var rest: []const u8 = target.bytes;
        var parts: [2][]const u8 = undefined;
        for (&parts) |*part| {
            const length = std.mem.readInt(u32, rest[0..4], .little);
            part.* = rest[4..][0..length];
            rest = rest[4 + length ..];
        }
        try std.testing.expectEqual(0, rest.len);
        target.claims = parts[0];
        target.proof = parts[1];
        // Two empty lists and no root, at the least.
        assert(target.claims.len >= 17);
    }
};

test "aggregation: the workloads build upstream's witness and statement, and prove its proof" {
    const gpa = std.testing.allocator;
    const harness = try gpa.create(Harness);
    defer gpa.destroy(harness);
    try harness.init(gpa, .{ .workers = workers, .prove = proving });
    defer harness.deinit();
    for (workloads) |name| {
        var inputs: Inputs = undefined;
        try testing_file.inputs_read(&inputs, gpa, harness.guest, name);
        defer inputs.deinit(gpa);
        var output: Output = undefined;
        try output.read_from(gpa, name);
        defer gpa.free(output.bytes);
        try workload(harness, &inputs, .{ .name = name, .output = &output });
    }
}

const Workload = struct { name: []const u8, output: *const Output };

fn workload(harness: *Harness, inputs: *const Inputs, case: Workload) !void {
    const gpa = std.testing.allocator;
    assert(harness.arena.used == 0);
    assert(inputs.log_inv_rate >= 1);
    const options = harness.options(inputs);
    const node = harness.node;
    // The witness does not depend on the worker count: verify single-worker first and release its
    // arena allocation before building the witness that `prove_witness` reads.
    var single: Pool = undefined;
    try single.init(.{ .worker_count = 1 });
    defer single.deinit();
    var options_single = options;
    options_single.pool = &single;
    const single_mark = harness.arena.mark();
    try aggregation.build_witness(node, &options_single);
    try expect_witness(harness, case);
    harness.arena.release(single_mark);

    const mark = harness.arena.mark();
    defer harness.arena.release(mark);
    aggregation.build_witness(node, &options) catch |err| {
        std.debug.print("{s}: {t} {s}\n", .{ case.name, err, node.reason });
        return err;
    };
    try expect_witness(harness, case);
    if (proving) {
        aggregation.prove_witness(node, &options) catch |err| {
            std.debug.print("{s}: {t} {any}\n", .{ case.name, err, node.proved.failure });
            return err;
        };
        const expected = try read(gpa, .{ .name = case.name, .file = "proof.bin" });
        defer gpa.free(expected);
        try std.testing.expectEqualSlices(u8, expected, node.proof.proof);
        const bytes = node.proof.to_bytes(harness.encoded);
        try std.testing.expectEqualSlices(u8, case.output.proof, bytes);
    }
    try expect_verdicts(harness, case.output);
}

/// The witness, the statement, the claims and the deferred point the node left, against
/// upstream's.
fn expect_witness(harness: *Harness, case: Workload) !void {
    const gpa = std.testing.allocator;
    const node = harness.node;
    assert(node.witness.streams.len > 0);
    assert(case.name.len > 0);
    const expected = try read(gpa, .{ .name = case.name, .file = "streams.bin" });
    defer gpa.free(expected);
    const buffer = try gpa.alloc(u8, expected.len + 1);
    defer gpa.free(buffer);
    const streams = testing_file.streams_bytes(node.witness.streams, buffer) catch &.{};
    if (!std.mem.eql(u8, expected, streams)) {
        std.debug.print("{s}: the streams differ\n", .{case.name});
        try testing_file.streams_diff(gpa, node.witness.streams, expected);
        return error.TestUnexpectedResult;
    }
    const public_input = try read(gpa, .{ .name = case.name, .file = "public_input.bin" });
    defer gpa.free(public_input);
    const published = std.mem.asBytes(&node.witness.public_input);
    try std.testing.expectEqualSlices(u8, public_input, published);
    var claims_buffer: [1 << 20]u8 = undefined;
    const claims = node.claims.to_bytes(&claims_buffer);
    try std.testing.expectEqualSlices(u8, case.output.claims, claims);
    var claim_buffer: [24 * (64 + 1)]u8 = undefined;
    const claim = proof_file.encode_claim(
        node.witness.claim.point_slice(),
        node.witness.claim.value,
        &claim_buffer,
    );
    try std.testing.expectEqualSlices(u8, case.output.proof[0..claim.len], claim);
}

/// Upstream's aggregate verifies against its claims, and not with a byte of it flipped.
fn expect_verdicts(harness: *Harness, output: *const Output) !void {
    const gpa = std.testing.allocator;
    const guest = harness.guest;
    assert(output.proof.len > 24 * (guest.bytecode_vars + 1));
    assert(output.claims.len >= 17);
    const claims = AggregateClaims.from_bytes(output.claims).?;
    var received: AggregateProof = undefined;
    try std.testing.expect(received.from_bytes(guest, output.proof));
    try std.testing.expect(received.verify(guest, &claims, harness.verifier_memory));
    try expect_other_claims_rejected(harness, &received, &claims);
    // The encoding is canonical: a trailing byte is no proof.
    const trailing = try gpa.alloc(u8, output.proof.len + 1);
    defer gpa.free(trailing);
    @memcpy(trailing[0..output.proof.len], output.proof);
    trailing[output.proof.len] = 0;
    var decoded_trailing: AggregateProof = undefined;
    try std.testing.expect(decoded_trailing.from_bytes(guest, trailing));
    try std.testing.expect(!decoded_trailing.verify(guest, &claims, harness.verifier_memory));
    try std.testing.expect(received.from_bytes(guest, output.proof));
    const flipped = try gpa.dupe(u8, output.proof);
    defer gpa.free(flipped);
    // A byte of the deferred claim, then one of the VM proof's stream.
    for ([_]u64{ 3, 24 * (guest.bytecode_vars + 1) + 4 + 24 * 40 + 5 }) |position| {
        flipped[@intCast(position)] ^= 0x10;
        const decoded = received.from_bytes(guest, flipped);
        const memory = harness.verifier_memory;
        try std.testing.expect(!decoded or !received.verify(guest, &claims, memory));
        flipped[@intCast(position)] ^= 0x10;
    }
}

const hints = @import("hints.zig");
const cells = @import("cells.zig");
const deferred = @import("deferred.zig");
const coverage = @import("coverage.zig");
const statement = @import("statement.zig");
const eq = @import("../prover/eq.zig");
const lean_xmss = aggregation.lean_xmss;
const lean_sphincs = aggregation.lean_sphincs;
const Node = testing_file.Node;
const Kept = testing_file.Kept;
const RawLeanXmss = aggregation.RawLeanXmss;
const RawLeanSphincs = aggregation.RawLeanSphincs;

/// Upstream: `message` of `signers_cache.rs`, which every recorded leanXMSS signer signs.
fn message() lean_xmss.Message {
    var result: lean_xmss.Message = undefined;
    for (&result, 0..) |*byte, i| byte.* = @truncate(i * 5 + 1);
    assert(result[1] == 6);
    return result;
}

/// The recorded inputs the tests draw their signers and children from.
const Recorded = struct {
    xmss: Inputs,
    sphincs: Inputs,
    recursion: Inputs,

    fn read_from(target: *Recorded, gpa: std.mem.Allocator, harness: *const Harness) !void {
        try testing_file.inputs_read(&target.xmss, gpa, harness.guest, "xmss1300");
        errdefer target.xmss.deinit(gpa);
        try testing_file.inputs_read(&target.sphincs, gpa, harness.guest, "sphincs500");
        errdefer target.sphincs.deinit(gpa);
        try testing_file.inputs_read(&target.recursion, gpa, harness.guest, "recursion2");
        assert(target.recursion.children_count == 2);
    }

    fn deinit(recorded: *Recorded, gpa: std.mem.Allocator) void {
        assert(recorded.recursion.children_count == 2);
        assert(recorded.xmss.lean_xmss.len > 0);
        recorded.xmss.deinit(gpa);
        recorded.sphincs.deinit(gpa);
        recorded.recursion.deinit(gpa);
    }
};

/// The receiver's own claims verify, others fail: another root, and a list with a claim twice.
/// Upstream: the checks of `aggregate_with_a_da_payload`, `tests.rs:348`.
fn expect_other_claims_rejected(
    harness: *Harness,
    received: *const AggregateProof,
    claims: *const AggregateClaims,
) !void {
    const memory = harness.verifier_memory;
    const zero_root: [32]u8 = @splat(0);
    var other = claims.*;
    other.da_commitment = &zero_root;
    assert(!other.equal(claims));
    try std.testing.expect(!received.verify(harness.guest, &other, memory));
    const zero_pk: [lean_xmss.public_key_bytes]u8 = @splat(0);
    const zero_msg: lean_xmss.Message = @splat(0);
    const claim: aggregation.LeanXmssClaim = .{
        .public_key = .from_bytes(&zero_pk),
        .message = zero_msg,
    };
    var unsorted = claims.*;
    unsorted.lean_xmss = &.{ claim, claim };
    try std.testing.expect(!received.verify(harness.guest, &unsorted, memory));
}

// Upstream: `invalid_da_selections_are_rejected_before_building_the_proof` (`tests.rs:381`),
// the refusals of `a_node_may_publish_less_than_it_covers` (`tests.rs:576`) and of
// `aggregate_two_to_one` (`tests.rs:323`), and `malformed_raw_signatures_are_errors`
// (`tests.rs:775`), on the recorded signers and children.
test "aggregation: a request that cannot be proved is refused before it is" {
    const gpa = std.testing.allocator;
    const harness = try gpa.create(Harness);
    defer gpa.destroy(harness);
    try harness.init(gpa, .{ .workers = 2, .prove = false });
    defer harness.deinit();
    const recorded = try gpa.create(Recorded);
    defer gpa.destroy(recorded);
    try recorded.read_from(gpa, harness);
    defer recorded.deinit(gpa);
    try expect_da_refusals(harness);
    try expect_coverage_refusals(harness, recorded);
    try expect_child_refusals(harness, recorded);
    try expect_signature_refusals(harness, recorded);
}

/// A node publishes a root it holds, and with blobs only their matrix's.
fn expect_da_refusals(harness: *Harness) !void {
    const gpa = std.testing.allocator;
    assert(harness.arena.used == 0);
    const root: [32]u8 = @splat(0xa5);
    const select = xmss_claims(&.{}, &root);
    const blobs = try gpa.alloc(da.Blob, 1);
    defer gpa.free(blobs);
    testing_file.blobs_fill(blobs, 3);
    const matrix = try gpa.create(da.BlobMatrix);
    defer gpa.destroy(matrix);
    try matrix.init(blobs);
    try harness.expect_refused(.{ .output = .{ .only = &select } }, .{
        .expected = error.InvalidInput,
        .reason = "the requested DA root is not a child's",
    });
    const blobs_root = "a node with blobs publishes their root";
    for ([_]*const AggregateClaims{ &select, &AggregateClaims.empty }) |declare| {
        try harness.expect_refused(.{ .blobs = matrix, .output = .{ .only = declare } }, .{
            .expected = error.InvalidInput,
            .reason = blobs_root,
        });
    }
    for ([_]u32{ 0, 5 }) |rate| {
        try harness.expect_refused(.{ .blobs = matrix, .log_inv_rate = rate }, .{
            .expected = error.InvalidInput,
            .reason = "log_inv_rate out of range",
        });
    }
}

/// A declaration has to publish something, and only claims the inputs cover.
fn expect_coverage_refusals(harness: *Harness, recorded: *const Recorded) !void {
    const children = recorded.recursion.children[0..1];
    assert(harness.arena.used == 0);
    assert(children[0].claims.lean_xmss.len > 0);
    try harness.expect_refused(.{ .children = children, .output = .{ .only = &.empty } }, .{
        .expected = error.InvalidInput,
        .reason = "nothing to publish",
    });
    // A covered pubkey against a message nobody signed, and a claim of the other child.
    var claims: [2]aggregation.LeanXmssClaim = .{
        children[0].claims.lean_xmss[0],
        recorded.recursion.children[1].claims.lean_xmss[0],
    };
    claims[0].message[0] ^= 1;
    for (&claims) |*claim| {
        const declare: AggregateClaims = .{
            .lean_xmss = claim[0..1],
            .lean_sphincs = &.{},
            .da_commitment = null,
        };
        try harness.expect_refused(.{ .children = children, .output = .{ .only = &declare } }, .{
            .expected = error.InvalidInput,
            .reason = "a requested claim is not covered by the inputs",
        });
    }
    var many: [aggregation.max_recursions + 1]aggregation.Child = undefined;
    @memset(&many, children[0]);
    try harness.expect_refused(.{ .children = &many }, .{
        .expected = error.InvalidInput,
        .reason = "more than MAX_RECURSIONS children",
    });
    var unsorted_claims = [_]aggregation.LeanXmssClaim{
        children[0].claims.lean_xmss[1],
        children[0].claims.lean_xmss[0],
    };
    const unsorted_declare = xmss_claims(&unsorted_claims, null);
    try harness.expect_refused(
        .{ .children = children, .output = .{ .only = &unsorted_declare } },
        .{
            .expected = error.InvalidInput,
            .reason = "the requested claim lists are not strictly sorted",
        },
    );
}

/// A child whose claims are out of order, or whose proof the replay cannot walk, is refused.
fn expect_child_refusals(harness: *Harness, recorded: *const Recorded) !void {
    const gpa = std.testing.allocator;
    const left = recorded.recursion.children[0];
    const right = recorded.recursion.children[1];
    assert(harness.arena.used == 0);
    assert(left.claims.lean_xmss.len > 1);
    const reversed = try gpa.dupe(aggregation.LeanXmssClaim, left.claims.lean_xmss);
    defer gpa.free(reversed);
    std.mem.reverse(aggregation.LeanXmssClaim, reversed);
    var unsorted = left;
    unsorted.claims.lean_xmss = reversed;
    try harness.expect_refused(.{ .children = &.{ unsorted, right } }, .{
        .expected = error.InvalidChild,
    });
    var cut_proof = left.proof.*;
    cut_proof.proof = cut_proof.proof[0 .. cut_proof.proof.len / 2];
    var cut = left;
    cut.proof = &cut_proof;
    try harness.expect_refused(.{ .children = &.{ cut, right } }, .{
        .expected = error.InvalidChild,
    });
}

/// A raw signature the hint builder cannot walk is a typed error: a leanXMSS randomizer whose
/// digest is not a codeword, and a leanSPHINCS counter that does not encode.
fn expect_signature_refusals(harness: *Harness, recorded: *const Recorded) !void {
    const gpa = std.testing.allocator;
    assert(harness.arena.used == 0);
    assert(recorded.sphincs.lean_sphincs.len > 0);
    const xmss = try gpa.create(RawLeanXmss);
    defer gpa.destroy(xmss);
    xmss.public_key = .from_bytes(&@as([lean_xmss.public_key_bytes]u8, @splat(0)));
    xmss.message = message();
    const randomizer = for (0..256) |byte| {
        const candidate: lean_xmss.Randomizer = @splat(@intCast(byte));
        const digest = lean_xmss.wots.message_digest(.{
            .randomizer = &candidate,
            .public_param = &xmss.public_key.public_param,
            .root = &xmss.public_key.merkle_root,
            .leaf_index = 0,
            .message = &xmss.message,
        });
        if (lean_xmss.wots.codeword(&digest) == null) break candidate;
    } else unreachable;
    // Leaf index 0, the randomizer, zero chain values, a zero path.
    var bytes: [lean_xmss.signature_bytes]u8 = @splat(0);
    bytes[4..][0..lean_xmss.randomizer_bytes].* = randomizer;
    xmss.signature.from_bytes(&bytes);
    const invalid_signature: Refusal = .{ .expected = error.InvalidSignature };
    try harness.expect_refused(.{ .lean_xmss = xmss[0..1] }, invalid_signature);

    const sphincs = try gpa.create(RawLeanSphincs);
    defer gpa.destroy(sphincs);
    sphincs.* = recorded.sphincs.lean_sphincs[0];
    // The bottom layer's counter follows the randomizer and the FORS openings.
    var signature: [lean_sphincs.signature_bytes]u8 = undefined;
    sphincs.signature.to_bytes(&signature);
    signature[lean_sphincs.hash.hash_bytes + @sizeOf(lean_sphincs.ForsOpening)] ^= 1;
    sphincs.signature.from_bytes(&signature);
    const verified = lean_sphincs.verify(&sphincs.public_key, &sphincs.message, &sphincs.signature);
    try std.testing.expect(!verified);
    try harness.expect_refused(.{ .lean_sphincs = sphincs[0..1] }, invalid_signature);
}

// Upstream: `a_node_passes_on_one_childs_da_root`, `tests.rs:403`. A node without blobs passes on
// one child's root, the first's by default or the one it selects, or none; a node with blobs
// publishes their matrix's, whatever its children hold.
test "aggregation: a node passes on one child's DA root" {
    if (!proving) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const harness = try gpa.create(Harness);
    defer gpa.destroy(harness);
    try harness.init(gpa, .{ .workers = workers, .prove = true });
    defer harness.deinit();
    var inputs: Inputs = undefined;
    try testing_file.inputs_read(&inputs, gpa, harness.guest, "xmss1300");
    defer inputs.deinit(gpa);
    const signers = inputs.lean_xmss[0..small_leaf_size];
    const blobs = try gpa.alloc(da.Blob, 2);
    defer gpa.free(blobs);
    const matrices = try gpa.alloc(da.BlobMatrix, 3);
    defer gpa.free(matrices);
    for (matrices, [_]u32{ 1, 2, 1 }, [_]u64{ 509, 510, 511 }) |*matrix, rows, seed| {
        testing_file.blobs_fill(blobs[0..rows], seed);
        try matrix.init(blobs[0..rows]);
    }
    const leaves = try gpa.alloc(Kept, 3);
    defer gpa.free(leaves);
    var leaves_count: u32 = 0;
    defer for (leaves[0..leaves_count]) |*leaf| leaf.deinit(gpa);
    for ([_]?*const da.BlobMatrix{ null, &matrices[0], &matrices[1] }) |blob| {
        try harness.aggregate(.{ .lean_xmss = signers, .blobs = blob });
        try leaves[leaves_count].init(gpa, harness);
        leaves_count += 1;
    }
    var children: [3]aggregation.Child = undefined;
    for (&children, leaves) |*child, *leaf| child.* = leaf.child();
    const first = leaves[1].claims.da_commitment.?;
    const second = leaves[2].claims.da_commitment.?;
    try std.testing.expect(!std.mem.eql(u8, first, second));
    const choose_second = xmss_claims(children[0].claims.lean_xmss, second);
    const choose_none = xmss_claims(children[0].claims.lean_xmss, null);
    try expect_pass_on(harness, .{ .children = &children }, first);
    const selected = [2]*const AggregateClaims{ &choose_second, &choose_none };
    for (selected, [2]?*const [32]u8{ second, null }) |declare, root| {
        const node: Node = .{ .children = &children, .output = .{ .only = declare } };
        try expect_pass_on(harness, node, root);
    }
    const third = matrices[2].commitment();
    try expect_pass_on(harness, .{ .children = &children, .blobs = &matrices[2] }, &third);
    // Passed on again, one level up.
    var middle: Kept = undefined;
    try harness.aggregate(.{ .children = children[1..] });
    try middle.init(gpa, harness);
    defer middle.deinit(gpa);
    try expect_pass_on(harness, .{ .children = &.{ children[0], middle.child() } }, first);
}

/// The recorded leanXMSS signers a small leaf holds. Upstream: `SMALL_LEAF_SIZE`.
const small_leaf_size = 6;

/// Claims of leanXMSS signers alone, and a root.
fn xmss_claims(claims: []const aggregation.LeanXmssClaim, root: ?*const [32]u8) AggregateClaims {
    const result: AggregateClaims = .{
        .lean_xmss = claims,
        .lean_sphincs = &.{},
        .da_commitment = root,
    };
    assert(result.lean_xmss.len == claims.len);
    assert(result.signature_claims_count() == claims.len);
    return result;
}

const Refusal = testing_file.Refusal;

/// Whether the harness's node verifies against its claims.
fn node_verifies(harness: *Harness) bool {
    const node = harness.node;
    assert(node.proof.defer_claim.point_count == harness.guest.bytecode_vars);
    assert(node.proof.proof.len > 0);
    return node.proof.verify(harness.guest, &node.claims, harness.verifier_memory);
}

/// The node aggregates, verifies, and publishes `root`.
fn expect_pass_on(harness: *Harness, node: Node, root: ?*const [32]u8) !void {
    assert(node.children.len > 0);
    try harness.aggregate(node);
    const published = harness.node.claims.da_commitment;
    try std.testing.expectEqual(root == null, published == null);
    if (root) |expected| try std.testing.expectEqualSlices(u8, expected, published.?);
    try std.testing.expect(node_verifies(harness));
}

// Upstream: `bytecode_values_are_the_bytecode_evaluation`, `tests.rs:756`. A claim's value, read
// off its sums or recomputed, is the bytecode's evaluation, at a pseudorandom point and at a
// leaf's, where both take a fast path.
test "aggregation: a deferred claim's value is the bytecode's evaluation" {
    const gpa = std.testing.allocator;
    const harness = try gpa.create(Harness);
    defer gpa.destroy(harness);
    try harness.init(gpa, .{ .workers = 4, .prove = false });
    defer harness.deinit();
    const guest = harness.guest;
    var points: [2][64]E = undefined;
    var state: u64 = 11;
    for (points[0][0..guest.bytecode_vars]) |*coordinate| {
        coordinate.* = .{
            .c0 = test_word(&state),
            .c1 = test_word(&state),
            .c2 = test_word(&state),
        };
    }
    @memset(points[1][0..guest.bytecode_vars], E.zero);
    const memory = harness.verifier_memory;
    const scratch: @import("../verifier/bytecode.zig").Bytecode.Scratch = .{
        .low_weights = &memory.bytecode_weights_low,
        .high_weights = memory.bytecode_weights_high,
    };
    for (&points) |*storage| {
        const point = storage[0..guest.bytecode_vars];
        var sums: [@import("guest.zig").block]E = undefined;
        const resources: eq.Resources = .{ .pool = &harness.pool, .arena = &harness.arena };
        deferred.bytecode_sums(resources, guest, point, &sums);
        const value = try guest.program.bytecode.evaluate(point, scratch);
        try std.testing.expect(deferred.bytecode_value(&sums, point).equal(value));
        var claim: deferred.DeferredClaim = undefined;
        try claim.recompute(guest, point, scratch);
        try std.testing.expect(claim.value.equal(value));
    }
}

fn test_word(state: *u64) u64 {
    state.* +%= 0x9E37_79B9_7F4A_7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

/// An edit to one value of a node's hints: how a test hands the guest a witness the honest host
/// would not. Upstream: `Forgery`.
const Forgery = struct {
    name: hints.Name,
    entry: u32 = 0,
    value: u32 = 0,
    edit: enum { add_one, times_generator, times_square, to_one, swap },

    fn apply(forgery: Forgery, entry: []E) void {
        assert(forgery.value < entry.len);
        const value = &entry[forgery.value];
        if (forgery.edit == .swap) assert(entry.len >= 2);
        switch (forgery.edit) {
            .add_one => value.* = value.add(E.one),
            .times_generator => value.* = value.multiply(cells.count(1)),
            .times_square => value.* = value.multiply(cells.count(2)),
            .to_one => value.* = cells.count(0),
            .swap => std.mem.swap(E, &entry[0], &entry[1]),
        }
    }
};

/// Aggregating `node` fails in the guest's run once `forgery` edits its hints. Upstream:
/// `assert_forgery_rejected`.
fn expect_forgery_rejected(harness: *Harness, node: Node, forgery: Forgery) !void {
    assert(harness.arena.used == 0);
    const options = harness.node_options(node);
    const mark = harness.arena.mark();
    defer harness.arena.release(mark);
    try aggregation.build_witness(harness.node, &options);
    const entry = hints.entry_mut(harness.node.witness.streams, forgery.name, forgery.entry).?;
    forgery.apply(entry);
    const result = aggregation.prove_witness(harness.node, &options);
    try std.testing.expectError(error.ProvingFailed, result);
    try std.testing.expect(harness.node.proved.failure == .execution);
}

// Upstream: `forged_lean_sphincs_hints_are_rejected` (`tests.rs:185`),
// `forged_lean_xmss_hints_are_rejected` (`tests.rs:201`), `forged_opening_hints_are_rejected`
// (`tests.rs:253`) and `forged_da_hints_are_rejected` (`tests.rs:218`).
test "aggregation: forged hints fail the guest's run" {
    if (!proving) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const harness = try gpa.create(Harness);
    defer gpa.destroy(harness);
    try harness.init(gpa, .{ .workers = workers, .prove = true });
    defer harness.deinit();
    const recorded = try gpa.create(Recorded);
    defer gpa.destroy(recorded);
    try recorded.read_from(gpa, harness);
    defer recorded.deinit(gpa);
    // A leanSPHINCS signature's digest and openings are bound: an index part, a FORS sibling,
    // or a layer counter changed fails the guest's run.
    const sphincs: Node = .{ .lean_sphincs = recorded.sphincs.lean_sphincs[0..1] };
    try expect_forgery_rejected(harness, sphincs, .{ .name = .sp_junk, .edit = .add_one });
    try expect_forgery_rejected(harness, sphincs, .{ .name = .sp_fors_sibs, .edit = .add_one });
    try expect_forgery_rejected(harness, sphincs, .{
        .name = .sp_ctr,
        .entry = 1,
        .edit = .times_generator,
    });
    try expect_forgery_rejected(harness, sphincs, .{
        .name = .sp_index_windows,
        .edit = .times_generator,
    });
    // A leanXMSS signature's leaf index and codeword are bound: another index, a path window
    // other than the index's, or a digit group other than the digest's.
    const xmss: Node = .{ .lean_xmss = recorded.xmss.lean_xmss[0..1] };
    try expect_forgery_rejected(harness, xmss, .{ .name = .lx_index, .edit = .add_one });
    try expect_forgery_rejected(harness, xmss, .{ .name = .lx_windows, .edit = .times_generator });
    try expect_forgery_rejected(harness, xmss, .{ .name = .lx_digits, .edit = .times_generator });
    // The child's opening rides in as hints: a forged opened row or cap node fails its Merkle
    // check.
    const child: Node = .{ .children = recorded.recursion.children[0..1] };
    try expect_forgery_rejected(harness, child, .{ .name = .merkle_leaf_rows, .edit = .add_one });
    try expect_forgery_rejected(harness, child, .{
        .name = .merkle_caps,
        .value = 4,
        .edit = .add_one,
    });
    try expect_forged_da_rejected(harness, recorded);
}

/// The guest reads each child's root off its statement and publishes the one the node picks,
/// which must be its own with blobs: a child's root other than the one its proof carries, a pick
/// past the children, a child's root picked over the node's blobs, or a membership challenge
/// other than the root's fails the guest's run.
fn expect_forged_da_rejected(harness: *Harness, recorded: *const Recorded) !void {
    const gpa = std.testing.allocator;
    assert(harness.arena.used == 0);
    assert(recorded.xmss.lean_xmss.len >= small_leaf_size);
    const blobs = try gpa.alloc(da.Blob, 1);
    defer gpa.free(blobs);
    const matrices = try gpa.alloc(da.BlobMatrix, 2);
    defer gpa.free(matrices);
    for (matrices, [_]u64{ 7, 8 }) |*matrix, seed| {
        testing_file.blobs_fill(blobs, seed);
        try matrix.init(blobs);
    }
    try harness.aggregate(.{
        .lean_xmss = recorded.xmss.lean_xmss[0..small_leaf_size],
        .blobs = &matrices[0],
    });
    var leaf: Kept = undefined;
    try leaf.init(gpa, harness);
    defer leaf.deinit(gpa);
    const children = &.{leaf.child()};
    const without: Node = .{ .children = children };
    const with: Node = .{ .children = children, .blobs = &matrices[1] };
    try expect_forgery_rejected(harness, without, .{ .name = .child_da, .edit = .add_one });
    try expect_forgery_rejected(harness, without, .{ .name = .da_pick, .edit = .times_square });
    try expect_forgery_rejected(harness, with, .{ .name = .da_pick, .edit = .to_one });
    try expect_forgery_rejected(harness, with, .{ .name = .da_challenge, .edit = .add_one });
}

// Upstream: `aggregate_mixed_leaf` (`tests.rs:163`), `raw_signatures_may_go_undeclared`
// (`tests.rs:635`), and the narrowings of `a_node_may_publish_less_than_it_covers`
// (`tests.rs:576`), on the recorded signers and children.
test "aggregation: mixed leaves and narrowed nodes prove and verify" {
    if (!proving) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const harness = try gpa.create(Harness);
    defer gpa.destroy(harness);
    try harness.init(gpa, .{ .workers = workers, .prove = true });
    defer harness.deinit();
    const recorded = try gpa.create(Recorded);
    defer gpa.destroy(recorded);
    try recorded.read_from(gpa, harness);
    defer recorded.deinit(gpa);
    try expect_mixed_leaf(harness, recorded);
    // A raw signature whose claim goes undeclared covers a duplicate slot.
    const signers = recorded.xmss.lean_xmss[0..2];
    const kept = [1]aggregation.LeanXmssClaim{signers[1].claim()};
    const declare = xmss_claims(&kept, null);
    const undeclared: Node = .{ .lean_xmss = signers, .output = .{ .only = &declare } };
    try expect_published(harness, undeclared, &kept);
    // Claims left undeclared take duplicate slots: a child narrowed to one claim.
    const child = recorded.recursion.children[0];
    const one = child.claims.lean_xmss[3..4];
    const narrowed = xmss_claims(one, null);
    const narrowing: Node = .{ .children = &.{child}, .output = .{ .only = &narrowed } };
    try expect_published(harness, narrowing, one);
}

/// The node aggregates, verifies, and publishes the leanXMSS claims `expected`.
fn expect_published(
    harness: *Harness,
    node: Node,
    expected: []const aggregation.LeanXmssClaim,
) !void {
    assert(expected.len > 0);
    try harness.aggregate(node);
    const claims = &harness.node.claims;
    const published = std.mem.sliceAsBytes(claims.lean_xmss);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), published);
    try std.testing.expect(node_verifies(harness));
}

/// A leaf of both schemes, each list in its own region, with no blobs and so no root. One
/// leanSPHINCS pubkey signs two messages, the repeat the statement allows: two claims, ordered
/// by the pair, each needing its own signature.
fn expect_mixed_leaf(harness: *Harness, recorded: *const Recorded) !void {
    const gpa = std.testing.allocator;
    assert(harness.arena.used == 0);
    assert(recorded.sphincs.lean_sphincs.len >= 3);
    const secret_key: lean_sphincs.SecretKey = @splat(77);
    const expanded = try gpa.create(lean_sphincs.ExpandedSecretKey);
    defer gpa.destroy(expanded);
    const sign_scratch = try gpa.create(lean_sphincs.SignScratch);
    defer gpa.destroy(sign_scratch);
    expanded.init(&secret_key);
    defer expanded.wipe();
    const public_key = expanded.public_key();
    const sphincs = try gpa.alloc(RawLeanSphincs, 5);
    defer gpa.free(sphincs);
    @memcpy(sphincs[0..3], recorded.sphincs.lean_sphincs[0..3]);
    for (sphincs[3..], [_]u8{ 3, 9 }) |*raw, tag| {
        for (&raw.message, 0..) |*byte, i| byte.* = tag *% @as(u8, @intCast(i + 1));
        raw.public_key = public_key;
        expanded.sign(&raw.message, sign_scratch, &raw.signature);
    }
    try harness.aggregate(.{ .lean_xmss = recorded.xmss.lean_xmss[0..3], .lean_sphincs = sphincs });
    const claims = &harness.node.claims;
    try std.testing.expectEqual(3, claims.lean_xmss.len);
    try std.testing.expectEqual(5, claims.lean_sphincs.len);
    try std.testing.expectEqualSlices(u8, &message(), &claims.lean_xmss[0].message);
    try std.testing.expect(claims.da_commitment == null);
    var twice: [2]u32 = undefined;
    var count: u32 = 0;
    for (claims.lean_sphincs, 0..) |claim, index| {
        if (!claim.public_key.equal(&public_key)) continue;
        twice[count] = @intCast(index);
        count += 1;
    }
    try std.testing.expectEqual(2, count);
    const first = &claims.lean_sphincs[twice[0]].message;
    const second = &claims.lean_sphincs[twice[1]].message;
    try std.testing.expect(std.mem.order(u8, first, second) == .lt);
    try std.testing.expect(node_verifies(harness));
}

// Upstream: `aggregate_three_levels`, `tests.rs:728`. Three levels, both schemes. Each node has
// a child of one scheme only, so it rebuilds a list empty on one side. Leaves overlap in claims
// of each scheme, within a node and across the two nodes, so the left node needs a duplicate
// slot and the root one in each region, each child's two lists landing in their own; the root
// adds a raw signature of each scheme alongside its children. The root's proof goes over the
// wire.
test "aggregation: three levels of both schemes prove and verify" {
    if (!proving) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const harness = try gpa.create(Harness);
    defer gpa.destroy(harness);
    try harness.init(gpa, .{ .workers = workers, .prove = true });
    defer harness.deinit();
    const recorded = try gpa.create(Recorded);
    defer gpa.destroy(recorded);
    try recorded.read_from(gpa, harness);
    defer recorded.deinit(gpa);
    const xmss = recorded.xmss.lean_xmss[0..19];
    const sphincs = recorded.sphincs.lean_sphincs[0..5];
    const kept = try gpa.alloc(Kept, 6);
    defer gpa.free(kept);
    var kept_count: u32 = 0;
    defer for (kept[0..kept_count]) |*node| node.deinit(gpa);
    const leaves = [4]Node{
        .{ .lean_xmss = xmss[0..6], .lean_sphincs = sphincs[0..2] },
        .{ .lean_xmss = xmss[5..11] },
        .{ .lean_xmss = xmss[10..17], .lean_sphincs = sphincs[1..3] },
        .{ .lean_sphincs = sphincs[3..4] },
    };
    for (leaves) |node| {
        try harness.aggregate(node);
        try kept[kept_count].init(gpa, harness);
        kept_count += 1;
    }
    for (0..2) |pair| {
        const children = [2]aggregation.Child{ kept[2 * pair].child(), kept[2 * pair + 1].child() };
        try harness.aggregate(.{ .children = &children });
        try kept[kept_count].init(gpa, harness);
        kept_count += 1;
    }
    try harness.aggregate(.{
        .children = &.{ kept[4].child(), kept[5].child() },
        .lean_xmss = xmss[17..],
        .lean_sphincs = sphincs[4..],
    });
    const root = harness.node;
    try std.testing.expectEqual(17 + 2, root.claims.lean_xmss.len);
    try std.testing.expectEqual(5, root.claims.lean_sphincs.len);
    var received: Kept = undefined;
    try received.init(gpa, harness);
    defer received.deinit(gpa);
    const again = received.proof.to_bytes(harness.encoded);
    try std.testing.expectEqualSlices(u8, received.proof_bytes, again);
    const memory = harness.verifier_memory;
    try std.testing.expect(received.proof.verify(harness.guest, &received.claims, memory));
}

// Upstream: `aggregate_two_to_one`, `tests.rs:323`. The right leaf holds more claims than one loop
// frame of its list hashes (`claim_group`), so both that leaf and the parent rebuilding it run
// the list's group loop and then a partial last group, while the left leaf's list is a partial
// group alone. The leaves share three signers, so the parent rebuilds the right list on the walk
// that allows repeated slots (`child_claim_list_any`).
test "aggregation: two overlapping leaves aggregate into one node" {
    if (!proving) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const harness = try gpa.create(Harness);
    defer gpa.destroy(harness);
    try harness.init(gpa, .{ .workers = workers, .prove = true });
    defer harness.deinit();
    var inputs: Inputs = undefined;
    try testing_file.inputs_read(&inputs, gpa, harness.guest, "xmss1300");
    defer inputs.deinit(gpa);
    const big = 2 * statement.claim_group + 3;
    const signers = inputs.lean_xmss[0 .. small_leaf_size + big];
    var leaves: [2]Kept = undefined;
    try harness.aggregate(.{ .lean_xmss = signers[0..small_leaf_size] });
    try leaves[0].init(gpa, harness);
    defer leaves[0].deinit(gpa);
    try harness.aggregate(.{ .lean_xmss = signers[small_leaf_size - 3 ..] });
    try leaves[1].init(gpa, harness);
    defer leaves[1].deinit(gpa);
    const children = [2]aggregation.Child{ leaves[0].child(), leaves[1].child() };
    var region: coverage.Region(aggregation.LeanXmssClaim) = undefined;
    const storage = try gpa.alloc(aggregation.LeanXmssClaim, signers.len + 3);
    defer gpa.free(storage);
    const lists = [2][]const aggregation.LeanXmssClaim{
        children[0].claims.lean_xmss,
        children[1].claims.lean_xmss,
    };
    try std.testing.expectEqual(null, coverage.plan(aggregation.LeanXmssClaim, &region, &.{
        .raw = &.{},
        .children = &lists,
        .declare = null,
        .signers_storage = storage,
        .arena = &harness.arena,
    }));
    // The right list takes the repeated-slot walk.
    const right = region.child_slots(1);
    try std.testing.expect(!std.sort.isSorted(u32, right, {}, std.sort.asc(u32)));
    harness.arena.release(.{ .used = 0 });
    try harness.aggregate(.{ .children = &children });
    try std.testing.expectEqual(signers.len, harness.node.claims.lean_xmss.len);
    try std.testing.expect(node_verifies(harness));
}
