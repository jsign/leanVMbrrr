//! The entry point that proves one node of an aggregation tree: `aggregate`, which is
//! `build_witness` and then `prove_witness`.
//!
//! Memory: the node's claims, its deferred claim and its proof live in the `Aggregate` the caller
//! owns; the proof's stream and Merkle paths in the prover's memory the options hand in. The
//! witness streams go on the arena first, with the scratch that builds them above, which is
//! released once they are laid out. `prove` then runs above the witness. `aggregate` releases the
//! witness when it returns; `build_witness` leaves it, for its caller to prove and release. The
//! arena holds `witness_arena_bytes` for the witness, and `prove`'s own `arena_bytes` above it:
//! a node whose witness the arena cannot hold fails as one too large to prove.
//!
//! Upstream: `crates/aggregation/src/node.rs`. Its lock, which makes calls run one at a time, has
//! no port: every buffer a call works in is its caller's, so two calls share nothing the caller
//! does not hand both.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const constants = @import("../constants.zig");
const isa = @import("../isa/isa.zig");
const vm = @import("../vm/vm.zig");
const pcs = @import("../pcs/pcs.zig");
const verifier = @import("../verifier/verifier.zig");
const prove_file = @import("../prover/prove.zig");
const eq = @import("../prover/eq.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const da = @import("../da/da.zig");
const aggregation = @import("aggregation.zig");
const cells = @import("cells.zig");
const child_file = @import("child.zig");
const coverage = @import("coverage.zig");
const deferred = @import("deferred.zig");
const guest_file = @import("guest.zig");
const hints_file = @import("hints.zig");
const proof_file = @import("proof.zig");
const signatures = @import("signatures.zig");
const statement = @import("statement.zig");
const assert = stdx.assert;
const E = field.E;
const Error = aggregation.Error;
const AggregateClaims = aggregation.AggregateClaims;
const LeanXmssClaim = aggregation.LeanXmssClaim;
const LeanSphincsClaim = aggregation.LeanSphincsClaim;
const Child = aggregation.Child;
const Guest = guest_file.Guest;
const Hints = hints_file.Hints;
const Bound = hints_file.Bound;
const DeferredClaim = deferred.DeferredClaim;
const AggregateProof = proof_file.AggregateProof;

const max_recursions = aggregation.max_recursions;
const claims_max = aggregation.claims_max;
const block = guest_file.block;
/// Raw signatures whose witnesses the workers compute at once, before they are pushed in order.
const signatures_batch = 256;

/// What `aggregate` takes. Upstream: the arguments of `aggregate`.
pub const Options = struct {
    guest: *const Guest,
    /// At most `max_recursions`, each with its claims.
    children: []const Child,
    /// In any order.
    raw_lean_xmss: []const aggregation.RawLeanXmss,
    raw_lean_sphincs: []const aggregation.RawLeanSphincs,
    /// The encoded blobs, if any.
    blobs: ?*const da.BlobMatrix = null,
    /// Which covered claims the proof attests.
    output: aggregation.OutputClaims = .all,
    /// The code rate's log: higher gives smaller proofs but slower proving.
    log_inv_rate: u32,
    pool: *Pool,
    arena: *Arena,
    /// Where each child's proof is replayed: sized for the guest's bytecode.
    verifier_memory: *verifier.Memory,
    /// What `prove` runs in: the interpreter's storage and g-powers, and where the proof's
    /// scalars and Merkle paths go, which the proof reads.
    storage: *vm.Storage,
    gpow: *vm.GPow,
    stream: []u8,
    openings: *pcs.Openings,
    proof_buffer: []u8,
    low_memory: bool = false,
};

/// The witness `build_witness` leaves on the arena: the streams, and the statement.
pub const Witness = struct {
    streams: []const isa.Stream,
    public_input: [2]E,
    /// The claim the node defers.
    claim: DeferredClaim,
};

/// A node: what `aggregate` returns, and the storage its claims live in. It holds pointers into
/// itself, so it is initialized in place and not moved.
pub const Aggregate = struct {
    /// The claims the proof attests, in the storage below.
    claims: AggregateClaims,
    proof: AggregateProof,
    stats: isa.Stats,
    /// The prover's transcript, which the proof's Merkle phases live in.
    proved: prove_file.Proved,
    /// Why the last call failed with `error.InvalidInput`: upstream's message.
    reason: []const u8,
    witness: Witness,
    lean_xmss: [claims_max]LeanXmssClaim,
    lean_sphincs: [claims_max]LeanSphincsClaim,
    da_commitment: [32]u8,
};

/// Aggregate leanXMSS and leanSPHINCS signatures, blobs and the claims of child proofs.
///
/// Signatures and children must be valid (children checked with `AggregateProof.verify`):
/// otherwise proving fails. Upstream: `aggregate`.
pub fn aggregate(target: *Aggregate, options: *const Options) Error!void {
    const arena = options.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    try build_witness(target, options);
    try prove_witness(target, options);
    // The witness goes with the arena.
    target.witness.streams = &.{};
    assert(target.proof.defer_claim.point_count == options.guest.bytecode_vars);
    assert(arena.used >= mark.used);
}

/// Everything `aggregate` does before it proves: the checks, the replays of the children, and
/// the witness, which stays on the arena for `prove_witness`.
pub fn build_witness(target: *Aggregate, options: *const Options) Error!void {
    target.reason = "";
    // The replays walk the guest's bytecode, which the verifier's memory is sized for.
    assert(options.verifier_memory.limits.bytecode_log_max >= options.guest.log_bytecode);
    try check_request(target, options);
    const pick = try pick_da(target, options);
    // The request's checks, on the claim lists alone, before any costly work.
    for (options.children) |child| {
        if (!proof_file.is_sorted(&child.claims)) return error.InvalidChild;
        if (child.proof.defer_claim.point_count != options.guest.bytecode_vars) {
            return error.InvalidChild;
        }
    }
    if (options.output == .only and !proof_file.is_sorted(options.output.only)) {
        return refuse(target, "the requested claim lists are not strictly sorted");
    }
    const arena = options.arena;
    const arena_bytes = witness_arena_bytes(options);
    // A node too large for the memory it was given is refused before any work.
    if (arena.available() < arena_bytes) return error.ProvingFailed;
    const mark = arena.mark();
    errdefer arena.release(mark);
    const peak_before = arena.used_max;
    arena.used_max = arena.used;
    defer {
        assert(arena.used_max - mark.used <= arena_bytes);
        arena.used_max = @max(peak_before, arena.used_max);
    }
    // The streams first, so that the scratch above them goes once they are laid out.
    const bound = witness_bound(options);
    const streams: hints_file.Streams = .{
        .streams = &arena.push([hints_file.names_count]isa.Stream, 1)[0],
        .values = arena.push(E, bound.values),
        .entry_ends = arena.push(u32, bound.entries),
    };
    const scratch_mark = arena.mark();
    defer arena.release(scratch_mark);
    const scratch = &arena.push(Scratch, 1)[0];
    scratch.hints.init(.{
        .values = arena.push(E, bound.values),
        .names = arena.push(hints_file.Name, bound.entries),
        .ends = arena.push(u64, bound.entries),
    });
    try plan(target, scratch, options);
    const published = scratch.lean_xmss.signers.len + scratch.lean_sphincs.signers.len;
    if (published == 0 and pick.root == null) return refuse(target, "nothing to publish");
    try replay_children(scratch, options);
    try push_witness(target, scratch, options, &pick);
    target.witness.streams = scratch.hints.finish(&streams);
    assert(scratch.hints.values_count <= bound.values);
    assert(scratch.hints.entries_count <= bound.entries);
}

/// Prove the witness `build_witness` left, and release nothing: the caller does.
pub fn prove_witness(target: *Aggregate, options: *const Options) Error!void {
    assert(target.witness.streams.len > 0);
    prove_file.prove(&target.proved, &.{
        .program = &options.guest.program,
        .witness = target.witness.streams,
        .public_input = target.witness.public_input,
        .log_inv_rate = options.log_inv_rate,
        .pool = options.pool,
        .arena = options.arena,
        .storage = options.storage,
        .gpow = options.gpow,
        .stream = options.stream,
        .openings = options.openings,
        .low_memory = options.low_memory,
    }) catch return error.ProvingFailed;
    const len = target.proved.proof_len();
    if (len > options.proof_buffer.len) return error.ProvingFailed;
    target.proof = .{
        .defer_claim = target.witness.claim,
        .proof = target.proved.write_proof(options.proof_buffer),
    };
    target.stats = target.proved.stats;
    assert(target.proof.proof.len > 0);
}

fn refuse(target: *Aggregate, reason: []const u8) Error {
    assert(reason.len > 0);
    assert(target.reason.len == 0);
    target.reason = reason;
    return error.InvalidInput;
}

fn check_request(target: *Aggregate, options: *const Options) Error!void {
    // Proving checks the rate too, but only after the witness is built.
    if (options.log_inv_rate < constants.log_inv_rate_min or
        options.log_inv_rate > constants.log_inv_rate_max)
    {
        return refuse(target, "log_inv_rate out of range");
    }
    if (options.children.len > max_recursions) {
        return refuse(target, "more than MAX_RECURSIONS children");
    }
    const too_many = "more claims of one scheme than claims_max";
    if (options.raw_lean_xmss.len > claims_max) return refuse(target, too_many);
    if (options.raw_lean_sphincs.len > claims_max) return refuse(target, too_many);
    for (options.children) |child| {
        if (child.claims.lean_xmss.len > claims_max) return refuse(target, too_many);
        if (child.claims.lean_sphincs.len > claims_max) return refuse(target, too_many);
    }
    assert(options.children.len <= max_recursions);
    assert(options.guest.bytecode_vars > guest_file.block_vars);
}

/// The published root and the guest's slot for it: a child's, or the children's count for the
/// node's own, its blobs' or none.
const DaPick = struct { pick: u32, root: ?[32]u8 };

fn pick_da(target: *Aggregate, options: *const Options) Error!DaPick {
    var result = try pick_da_choose(target, options);
    const commitment: ?*const [32]u8 = if (result.root) |*root| root else null;
    if (std.mem.allEqual(u8, &verifier.da.digest(commitment), 0)) {
        result.pick = @intCast(options.children.len);
    }
    assert(result.pick <= options.children.len);
    // A child's slot is picked only for its root.
    if (result.pick < options.children.len) assert(result.root != null);
    return result;
}

fn pick_da_choose(target: *Aggregate, options: *const Options) Error!DaPick {
    const own: u32 = @intCast(options.children.len);
    const declare: ?*const AggregateClaims = switch (options.output) {
        .all => null,
        .only => |claims| claims,
    };
    if (options.blobs) |matrix| {
        const root = matrix.commitment();
        if (declare) |claims| {
            const declared = claims.da_commitment;
            if (declared == null or !std.mem.eql(u8, declared.?, &root)) {
                return refuse(target, "a node with blobs publishes their root");
            }
        }
        return .{ .pick = own, .root = root };
    }
    if (declare) |claims| {
        const wanted = claims.da_commitment orelse return .{ .pick = own, .root = null };
        for (options.children, 0..) |child, index| {
            const root = child.claims.da_commitment orelse continue;
            if (std.mem.eql(u8, root, wanted)) return .{ .pick = @intCast(index), .root = root.* };
        }
        return refuse(target, "the requested DA root is not a child's");
    }
    for (options.children, 0..) |child, index| {
        const root = child.claims.da_commitment orelse continue;
        return .{ .pick = @intCast(index), .root = root.* };
    }
    return .{ .pick = own, .root = null };
}

const FreshPoint = struct {
    point: [guest_file.bytecode_vars_max]E,
    count: u32,

    fn slice(fp: *const FreshPoint) []const E {
        assert(fp.count <= guest_file.bytecode_vars_max);
        assert(fp.count > 0);
        return fp.point[0..fp.count];
    }
};

/// What a node's witness is built from, on the arena.
const Scratch = struct {
    hints: Hints,
    /// The raw signatures each once, sorted on their claims: indexes into the options' lists.
    raw_lean_xmss: []u32,
    raw_lean_sphincs: []u32,
    lean_xmss: coverage.Region(LeanXmssClaim),
    lean_sphincs: coverage.Region(LeanSphincsClaim),
    fresh_points: [max_recursions]FreshPoint,
    /// Each child's deferred claim, and the fresh one its verification raises.
    carried: [max_recursions]DeferredClaim,
    fresh: [max_recursions]DeferredClaim,
    public_inputs: [max_recursions][2]E,
    carried_sums: [max_recursions][block]E,
    fresh_sums: [max_recursions][block]E,
};

/// The raw signatures each once, and the coverage table over them and the children's claims.
fn plan(target: *Aggregate, scratch: *Scratch, options: *const Options) Error!void {
    const arena = options.arena;
    const declare: ?*const AggregateClaims = switch (options.output) {
        .all => null,
        .only => |claims| claims,
    };
    const raw_xmss = options.raw_lean_xmss;
    const raw_sphincs = options.raw_lean_sphincs;
    scratch.raw_lean_xmss = sorted_raw(aggregation.RawLeanXmss, arena, raw_xmss);
    scratch.raw_lean_sphincs = sorted_raw(aggregation.RawLeanSphincs, arena, raw_sphincs);
    var xmss_children: [max_recursions][]const LeanXmssClaim = undefined;
    var sphincs_children: [max_recursions][]const LeanSphincsClaim = undefined;
    for (options.children, 0..) |child, index| {
        xmss_children[index] = child.claims.lean_xmss;
        sphincs_children[index] = child.claims.lean_sphincs;
    }
    const children_count = options.children.len;
    const xmss: coverage.Input(LeanXmssClaim) = .{
        .raw = raw_claims(aggregation.RawLeanXmss, arena, raw_xmss, scratch.raw_lean_xmss),
        .children = xmss_children[0..children_count],
        .declare = if (declare) |claims| claims.lean_xmss else null,
        .signers_storage = &target.lean_xmss,
        .arena = arena,
    };
    const xmss_refusal = coverage.plan(LeanXmssClaim, &scratch.lean_xmss, &xmss);
    if (xmss_refusal) |refusal| return refuse(target, refusal.message());
    const sphincs: coverage.Input(LeanSphincsClaim) = .{
        .raw = raw_claims(aggregation.RawLeanSphincs, arena, raw_sphincs, scratch.raw_lean_sphincs),
        .children = sphincs_children[0..children_count],
        .declare = if (declare) |claims| claims.lean_sphincs else null,
        .signers_storage = &target.lean_sphincs,
        .arena = arena,
    };
    const sphincs_refusal = coverage.plan(LeanSphincsClaim, &scratch.lean_sphincs, &sphincs);
    if (sphincs_refusal) |refusal| return refuse(target, refusal.message());
    assert(scratch.lean_xmss.raw.len == scratch.raw_lean_xmss.len);
    assert(scratch.lean_sphincs.raw.len == scratch.raw_lean_sphincs.len);
}

/// Sort raw signatures on their claims and drop repeats: on the whole (pubkey, message) pair, so
/// a signer may appear once per message, and one claim needs one signature, whatever leaf index
/// a leanXMSS one carries. The first of a repeat stays. Upstream: `sorted_claims`, which sorts the
/// list itself.
fn sorted_raw(comptime Raw: type, arena: *Arena, raws: []const Raw) []u32 {
    assert(raws.len <= claims_max);
    const order = arena.push(u32, raws.len);
    for (order, 0..) |*index, position| index.* = @intCast(position);
    std.mem.sort(u32, order, raws, struct {
        fn less(list: []const Raw, a: u32, b: u32) bool {
            const claim_a = list[a].claim();
            const claim_b = list[b].claim();
            return coverage.claim_order(@TypeOf(claim_a), &claim_a, &claim_b) == .lt;
        }
    }.less);
    var count: u64 = 0;
    for (order) |index| {
        if (count > 0) {
            const last = raws[order[@intCast(count - 1)]].claim();
            const claim = raws[index].claim();
            if (coverage.claim_order(@TypeOf(claim), &last, &claim) == .eq) continue;
        }
        order[@intCast(count)] = index;
        count += 1;
    }
    assert(count <= raws.len);
    return order[0..@intCast(count)];
}

fn raw_claims(
    comptime Raw: type,
    arena: *Arena,
    raws: []const Raw,
    order: []const u32,
) []const @typeInfo(@TypeOf(Raw.claim)).@"fn".return_type.? {
    const Claim = @typeInfo(@TypeOf(Raw.claim)).@"fn".return_type.?;
    const claims = arena.push(Claim, order.len);
    for (claims, order) |*claim, index| claim.* = raws[index].claim();
    assert(claims.len == order.len);
    assert(coverage.strictly_sorted(Claim, claims));
    return claims;
}

/// Each child's carried claim and public input, then the summary its replay reads out of its
/// proof. Nothing here verifies a child: the replay fails only on a proof it cannot walk.
fn replay_children(scratch: *Scratch, options: *const Options) Error!void {
    const guest = options.guest;
    const resources: eq.Resources = .{ .pool = options.pool, .arena = options.arena };
    for (options.children, 0..) |child, index| {
        const point = child.proof.point_slice();
        deferred.bytecode_sums(resources, guest, point, &scratch.carried_sums[index]);
        scratch.carried[index].from_sums(point, &scratch.carried_sums[index]);
        // A child's carried value is recomputed from its point: a proof whose value bytes differ
        // is invalid.
        if (!child.proof.defer_claim.value.equal(scratch.carried[index].value)) {
            return error.InvalidChild;
        }
        scratch.public_inputs[index] = statement.statement_digest(
            &guest.fiat_shamir_iv,
            &child.claims,
            &scratch.carried[index],
        );
    }
    for (options.children, 0..) |child, index| {
        const bytes = prove_file.public_input_bytes(&scratch.public_inputs[index]);
        const summary = verifier.replay_unchecked(
            options.verifier_memory,
            &guest.program.bytecode,
            &bytes,
            child.proof.proof,
        ) catch return error.InvalidChild;
        const point = summary.bytecode_point_slice();
        // The bus's bytecode point has a coordinate per variable of the guest's bytecode.
        assert(point.len == guest.bytecode_vars);
        scratch.fresh_points[index].count = @intCast(point.len);
        @memcpy(scratch.fresh_points[index].point[0..point.len], point);
    }
    assert(options.children.len <= max_recursions);
}

/// The most `build_witness` pushes on the arena for these options: the witness it leaves, and
/// the scratch it builds it in at its deepest.
pub fn witness_arena_bytes(options: *const Options) u64 {
    const bound = witness_bound(options);
    const streams = eq.bytes_of([hints_file.names_count]isa.Stream, 1) +
        eq.bytes_of(E, bound.values) + eq.bytes_of(u32, bound.entries);
    const log = eq.bytes_of(Scratch, 1) + eq.bytes_of(E, bound.values) +
        eq.bytes_of(hints_file.Name, bound.entries) + eq.bytes_of(u64, bound.entries);
    const raw_xmss: u64 = options.raw_lean_xmss.len;
    const raw_sphincs: u64 = options.raw_lean_sphincs.len;
    var writes_xmss = raw_xmss;
    var writes_sphincs = raw_sphincs;
    for (options.children) |child| {
        writes_xmss += child.claims.lean_xmss.len;
        writes_sphincs += child.claims.lean_sphincs.len;
    }
    const declare: ?*const AggregateClaims = switch (options.output) {
        .all => null,
        .only => |claims| claims,
    };
    const plan_bytes = region_arena_bytes(LeanXmssClaim, .{
        .raw = raw_xmss,
        .writes = writes_xmss,
        .declare = if (declare) |claims| claims.lean_xmss.len else 0,
    }) + region_arena_bytes(LeanSphincsClaim, .{
        .raw = raw_sphincs,
        .writes = writes_sphincs,
        .declare = if (declare) |claims| claims.lean_sphincs.len else 0,
    });
    const guest = options.guest;
    const children: u64 = options.children.len;
    var stage = deferred.bytecode_sums_arena_bytes(guest, options.pool.worker_count);
    stage = @max(stage, raw_arena_bytes(signatures.LeanXmssWitness));
    stage = @max(stage, raw_arena_bytes(signatures.LeanSphincsWitness));
    const batch = eq.bytes_of(DeferredClaim, 2 * children) + eq.bytes_of([block]E, 2 * children) +
        deferred.batch_arena_bytes(guest, 2 * children);
    stage = @max(stage, batch);
    assert(stage > 0);
    assert(streams > 0);
    return streams + log + plan_bytes + stage;
}

/// The bytes one scheme's raw signatures and coverage region take on the arena.
fn region_arena_bytes(comptime Claim: type, counts: struct {
    raw: u64,
    writes: u64,
    declare: u64,
}) u64 {
    assert(counts.raw <= counts.writes);
    const raw = eq.bytes_of(u32, counts.raw) + eq.bytes_of(Claim, counts.raw);
    const walk = eq.bytes_of(bool, counts.writes) + eq.bytes_of(Claim, counts.writes) +
        eq.bytes_of(u32, counts.raw) + eq.bytes_of(u32, counts.writes);
    const result = raw + walk + eq.bytes_of(Claim, counts.declare);
    assert(result >= walk);
    return result;
}

/// The bytes a batch of raw signatures' witnesses takes.
fn raw_arena_bytes(comptime SignatureWitness: type) u64 {
    const result = eq.bytes_of(SignatureWitness, signatures_batch) +
        eq.bytes_of(bool, signatures_batch);
    assert(result >= signatures_batch * @sizeOf(SignatureWitness));
    return result;
}

/// The most `build_witness` pushes on the arena for these options: the witness it leaves, and
/// the scratch it builds it in at its deepest.
fn witness_bound(options: *const Options) Bound {
    // `meta`, `fiat_shamir_iv`, two splits, the deferred claim's batch, the DA's challenge, count
    // and pick.
    var bound: Bound = .{
        .entries = 1 + 1 + 2 + 2 + 3,
        .values = 8 + 2 + 2 * 3 + deferred.batch_messages_max + 1 + 3,
    };
    var writes: u64 = options.raw_lean_xmss.len + options.raw_lean_sphincs.len;
    for (options.children) |child| writes += child.claims.signature_claims_count();
    // A declared or duplicate claim per write.
    bound.add(.{ .entries = writes, .values = statement.claim_cells_count * writes });
    const xmss = options.raw_lean_xmss.len;
    bound.add(.{
        .entries = xmss * (1 + signatures.entries_xmss),
        .values = xmss * (1 + signatures.values_xmss),
    });
    const sphincs = options.raw_lean_sphincs.len;
    bound.add(.{
        .entries = sphincs * (1 + signatures.entries_sphincs),
        .values = sphincs * (1 + signatures.values_sphincs),
    });
    for (options.children) |child| bound.add(child_bound(&child));
    if (options.blobs) |matrix| {
        const blobs: u64 = matrix.blobs_count();
        bound.add(.{
            .entries = blobs * da.cells_per_row,
            .values = blobs * da.cells_per_row * da.cell_symbols,
        });
    }
    assert(bound.entries > 0);
    assert(bound.values >= bound.entries);
    return bound;
}

/// The most one child's hints hold: its slots, its claims, its stream, its group orders, and its
/// Merkle witness.
fn child_bound(child: *const Child) Bound {
    const slots = child.claims.signature_claims_count();
    var bound: Bound = .{
        .entries = 1 + 2 * 2 + slots + 2 + 5,
        .values = 2 + 2 * (3 + 1) + slots + (guest_file.bytecode_vars_max + 1) + 2 +
            child_file.stream_cap + 1 + vm.layout.tables_count + vm.layout.columns_count +
            vm.layout.blocks_max,
    };
    const per_level_entries: u64 = 2 + constants.queries_max * (2 + constants.height_max);
    const leaf_cells_max: u64 = (3 * constants.leaf_words_max) / 2;
    const per_level_values: u64 = (4 << child_file.cap_depth_max) +
        (2 << child_file.cap_depth_max) +
        constants.queries_max * (2 + leaf_cells_max + 2 * constants.height_max);
    bound.add(.{
        .entries = constants.whir_levels_max * per_level_entries,
        .values = constants.whir_levels_max * per_level_values,
    });
    assert(bound.entries > slots);
    assert(bound.values > child_file.stream_cap);
    return bound;
}

/// Every stream in upstream's order, then the node's claims and statement.
fn push_witness(
    target: *Aggregate,
    scratch: *Scratch,
    options: *const Options,
    pick: *const DaPick,
) Error!void {
    const hints = &scratch.hints;
    const guest = options.guest;
    push_header(hints, scratch, options);
    // Each slot is hinted as an offset into its scheme's region, which is how one range check
    // keeps a scheme's writers off the other's claims.
    try push_raw(signatures.LeanXmssWitness, .{
        .hints = hints,
        .pool = options.pool,
        .arena = options.arena,
        .name = .raw_index,
        .raws = options.raw_lean_xmss,
        .order = scratch.raw_lean_xmss,
        .slots = scratch.lean_xmss.raw,
    });
    try push_raw(signatures.LeanSphincsWitness, .{
        .hints = hints,
        .pool = options.pool,
        .arena = options.arena,
        .name = .sp_raw_index,
        .raws = options.raw_lean_sphincs,
        .order = scratch.raw_lean_sphincs,
        .slots = scratch.lean_sphincs.raw,
    });
    try push_children(scratch, options);
    push_deferred(&target.witness.claim, scratch, options);
    if (options.blobs) |matrix| push_blobs(hints, matrix);
    hints.push_one(.da_pick, cells.count(pick.pick));
    if (pick.root) |root| target.da_commitment = root;
    target.claims = .{
        .lean_xmss = scratch.lean_xmss.signers,
        .lean_sphincs = scratch.lean_sphincs.signers,
        .da_commitment = if (pick.root != null) &target.da_commitment else null,
    };
    target.witness.public_input = statement.statement_digest(
        &guest.fiat_shamir_iv,
        &target.claims,
        &target.witness.claim,
    );
    assert(hints.order_count > 0);
    assert(proof_file.is_sorted(&target.claims));
}

/// `meta`, `fiat_shamir_iv`, then both lists in the guest's order, leanXMSS first: each one's split
/// and its declared claims, then the duplicates.
fn push_header(hints: *Hints, scratch: *const Scratch, options: *const Options) void {
    const xmss = &scratch.lean_xmss;
    const sphincs = &scratch.lean_sphincs;
    const meta = [8]u64{
        xmss.signers.len,
        xmss.dups.len,
        scratch.raw_lean_xmss.len,
        sphincs.signers.len,
        sphincs.dups.len,
        scratch.raw_lean_sphincs.len,
        options.children.len,
        @intFromBool(options.blobs != null),
    };
    const slot = hints.reserve(.meta, meta.len);
    for (slot, meta) |*cell, value| cell.* = cells.count(value);
    hints.push(.fiat_shamir_iv, &options.guest.fiat_shamir_iv);
    if (xmss.signers.len > 0) hints.push(.signers_split, &statement.list_split(xmss.signers.len));
    push_claims(LeanXmssClaim, hints, .claims, xmss.signers);
    if (sphincs.signers.len > 0) {
        hints.push(.signers_split, &statement.list_split(sphincs.signers.len));
    }
    push_claims(LeanSphincsClaim, hints, .claims, sphincs.signers);
    push_claims(LeanXmssClaim, hints, .dup_claims, xmss.dups);
    push_claims(LeanSphincsClaim, hints, .dup_claims, sphincs.dups);
    assert(hints.order_count >= 2);
}

fn push_claims(
    comptime Claim: type,
    hints: *Hints,
    name: hints_file.Name,
    claims: []const Claim,
) void {
    comptime assert(Claim == LeanXmssClaim or Claim == LeanSphincsClaim);
    for (claims) |*claim| {
        const encoded = if (Claim == LeanXmssClaim)
            statement.lean_xmss_claim_cells(claim)
        else
            statement.lean_sphincs_claim_cells(claim);
        hints.push(name, &encoded);
    }
    assert(hints.entries_count >= claims.len);
}

/// One scheme's raw signatures, in their sorted order: each one's slot, then its witness. The
/// workers compute a batch of witnesses at a time, each its own, so the result does not depend
/// on the split.
fn push_raw(comptime SignatureWitness: type, input: anytype) Error!void {
    const Raw = @TypeOf(input.raws[0]);
    assert(input.order.len == input.slots.len);
    assert(input.order.len <= input.raws.len);
    if (input.order.len == 0) return;
    const arena = input.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const witnesses = arena.push(SignatureWitness, signatures_batch);
    const valid = arena.push(bool, signatures_batch);
    const batches = stdx.div_ceil(input.order.len, signatures_batch);
    for (0..batches) |batch| {
        const first = batch * signatures_batch;
        const count = @min(signatures_batch, input.order.len - first);
        const job: WitnessJob(SignatureWitness, Raw) = .{
            .raws = input.raws,
            .order = input.order[first..][0..count],
            .witnesses = witnesses[0..count],
            .valid = valid[0..count],
        };
        input.pool.for_each_range(count, &job, WitnessJob(SignatureWitness, Raw).run);
        const slots = input.slots[first..][0..count];
        for (witnesses[0..count], valid[0..count], slots) |*witness, ok, slot| {
            input.hints.push_one(input.name, cells.count(slot));
            if (!ok) return error.InvalidSignature;
            witness.push(input.hints);
        }
    }
}

fn WitnessJob(comptime SignatureWitness: type, comptime Raw: type) type {
    return struct {
        raws: []const Raw,
        order: []const u32,
        witnesses: []SignatureWitness,
        valid: []bool,

        fn run(job: *const @This(), worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.end <= job.order.len);
            for (range.start..range.end) |index| {
                job.valid[index] = job.witnesses[index].init(&job.raws[job.order[index]]);
            }
        }
    };
}

/// Each child: its claims' slots, its carried claim and DA digest, and the witness of its
/// verification, after the fresh claims its verifications raise.
fn push_children(scratch: *Scratch, options: *const Options) Error!void {
    const guest = options.guest;
    const hints = &scratch.hints;
    const resources: eq.Resources = .{ .pool = options.pool, .arena = options.arena };
    assert(options.children.len <= max_recursions);
    for (scratch.fresh_points[0..options.children.len], 0..) |*fresh_point, index| {
        const point = fresh_point.slice();
        assert(point.len == guest.bytecode_vars);
        deferred.bytecode_sums(resources, guest, point, &scratch.fresh_sums[index]);
        scratch.fresh[index].from_sums(point, &scratch.fresh_sums[index]);
    }
    for (options.children, 0..) |child, index| {
        const child_index: u32 = @intCast(index);
        hints.push(.child_meta, &.{
            cells.count(child.claims.lean_xmss.len),
            cells.count(child.claims.lean_sphincs.len),
        });
        push_child_slots(hints, scratch.lean_xmss.child_slots(child_index));
        push_child_slots(hints, scratch.lean_sphincs.child_slots(child_index));
        const carried = &scratch.carried[index];
        carried.cells_write(hints.reserve(.child_defer, carried.cells_count()));
        const digest: keccak.Digest = .{ .bytes = verifier.da.digest(child.claims.da_commitment) };
        hints.push(.child_da, &cells.hash_to_scalars(&digest));
        const bytes = prove_file.public_input_bytes(&scratch.public_inputs[index]);
        const summary = verifier.replay_unchecked(
            options.verifier_memory,
            &guest.program.bytecode,
            &bytes,
            child.proof.proof,
        ) catch return error.InvalidChild;
        const verified = child_file.gen_verify(hints, guest.log_bytecode, summary);
        if (!verified) return error.InvalidChild;
    }
}

/// A child's slots in one region: strictly increasing ones go as gaps
/// (`child_claim_list_mono`), others one by one.
fn push_child_slots(hints: *Hints, slots: []const u32) void {
    if (slots.len == 0) return;
    assert(slots.len <= claims_max);
    hints.push(.signers_split, &statement.list_split(slots.len));
    var increasing = true;
    for (slots[0 .. slots.len - 1], slots[1..]) |a, b| increasing = increasing and a < b;
    hints.push_one(.child_mono, cells.count(@intFromBool(increasing)));
    var next: u32 = 0;
    for (slots) |slot| {
        if (increasing) {
            assert(slot >= next);
            hints.push_one(.child_claim_gap, cells.count(slot - next));
            next = slot + 1;
        } else {
            hints.push_one(.child_claim_index, cells.count(slot));
        }
    }
}

/// The claim the node defers: a leaf's, or the batch of its children's fresh and carried ones.
fn push_deferred(target: *DeferredClaim, scratch: *Scratch, options: *const Options) void {
    const hints = &scratch.hints;
    const children = options.children.len;
    assert(children <= max_recursions);
    if (children == 0) {
        target.leaf(options.guest);
        hints.push_one(.leaf_defer, target.value);
        return;
    }
    const arena = options.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    // Each child's fresh claim, then its carried one: the batch's order.
    const claims = arena.push(DeferredClaim, 2 * children);
    const sums = arena.push([block]E, 2 * children);
    for (0..children) |index| {
        claims[2 * index] = scratch.fresh[index];
        claims[2 * index + 1] = scratch.carried[index];
        sums[2 * index] = scratch.fresh_sums[index];
        sums[2 * index + 1] = scratch.carried_sums[index];
    }
    var batch: deferred.Batch = undefined;
    const resources: eq.Resources = .{ .pool = options.pool, .arena = arena };
    deferred.aggregate_deferred_claims(&batch, resources, options.guest, &.{
        .public_inputs = scratch.public_inputs[0..children],
        .claims = claims,
        .sums = sums,
    });
    hints.push(.bc_sumcheck_msgs, batch.messages_slice());
    hints.push_one(.bc_star_hint, batch.reduced.value);
    target.* = batch.reduced;
    assert(target.point_count == options.guest.bytecode_vars);
}

/// The blobs' membership challenge, their count and their symbols, blob by blob. Padding rows are
/// constants the guest bakes, so only the real rows' symbols ride the stream.
fn push_blobs(hints: *Hints, matrix: *const da.BlobMatrix) void {
    const commitment = matrix.commitment();
    hints.push_one(.da_challenge, verifier.da.membership_challenge(&commitment));
    const blobs = matrix.blobs_count();
    assert(blobs <= da.da_max_rows);
    hints.push_one(.da_n_blobs, cells.count(blobs));
    for (0..blobs) |blob| {
        for (0..da.cells_per_row) |column| {
            const cell = matrix.cell(@intCast(blob), @intCast(column)).?;
            const slot = hints.reserve(.da_symbols, da.cell_symbols);
            for (slot, cell) |*value, symbol| {
                value.* = cells.symbol(symbol);
            }
        }
    }
    assert(blobs >= 1);
}
