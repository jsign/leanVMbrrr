//! The whole proof: `prove` runs the program, commits its witness, and proves, in transcript
//! order, the bus, the table sumcheck, the public input's binding, the Keccak reduction and the
//! opening, binding the six instruction tables to one commitment through the state, memory and
//! bytecode buses. `verify` wraps the verifier.
//!
//! Memory: the caller owns the interpreter's `Storage`, the arena, the stream the proof's scalars
//! go into and the `Openings` its Merkle paths go into; the proof lives in those last two and in
//! the `Proved` it is returned in. The arena is sized by `arena_bytes` from the layout, which a
//! run's sizes fix, the rate and the workers: a statement whose bound the arena does not hold is
//! refused after the run and before its witness. Everything `prove` pushes on the arena it
//! releases before it returns.
//!
//! The stack of the arena, bottom to top: the layout and the small outputs of the stages, the
//! stack `q`, the commitment's codeword and tree, which `open` reads last, then the `KECCAK`
//! output lanes, which die after the table sumcheck, on top so that they can go. Each stage
//! pushes its scratch above them and releases it.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/cpu/mod.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier = @import("../verifier/verifier.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("../isa/isa.zig");
const vm = @import("../vm/vm.zig");
const keccak_gkr = @import("../keccak_gkr/keccak_gkr.zig");
const pcs = @import("../pcs/pcs.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const ProverState = @import("transcript.zig");
const eq = @import("eq.zig");
const leaf = @import("leaf.zig");
const constraints = @import("constraints.zig");
const prover_keccak = @import("keccak.zig");
const prover_pcs = @import("pcs.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Digest = keccak.Digest;
const Layout = vm.Layout;
const Form = constraints.Form;
const linux = std.os.linux;

const tables_count = verifier_layout.tables_count;
const columns_count = verifier_layout.columns_count;
const op_keccak = verifier_layout.op_keccak;
const qkeccak = verifier_layout.qkeccak;
const qkeccak_slots_total = verifier_layout.qkeccak_slots + verifier_layout.qkeccak_spare;

/// The stages, named after upstream's `stage!` spans, in their order.
pub const Stage = enum {
    execute_program,
    build_witness,
    commit,
    prove_bus,
    prove_constraints,
    keccak_reduction,
    pcs_open,

    /// Upstream's span name.
    pub fn name(stage: Stage) []const u8 {
        const names = [_][]const u8{
            "Execute program",   "Build witness",    "Commit",   "Prove bus",
            "Prove constraints", "Keccak reduction", "PCS open",
        };
        comptime assert(names.len == @typeInfo(Stage).@"enum".field_names.len);
        assert(@backingInt(stage) < names.len);
        return names[@backingInt(stage)];
    }
};

pub const stages_count = @typeInfo(Stage).@"enum".field_names.len;

/// Each stage's wall time, in nanoseconds.
pub const Times = struct {
    nanoseconds: [stages_count]u64,

    pub fn total(times: *const Times) u64 {
        assert(times.nanoseconds.len == stages_count);
        var sum: u64 = 0;
        for (times.nanoseconds) |nanoseconds| sum += nanoseconds;
        assert(sum >= times.nanoseconds[0]);
        return sum;
    }
};

/// Why `prove` made no proof. Upstream: `ProveError`, and our limits, the last two.
pub const Error = error{
    /// `log_inv_rate` is outside the range the WHIR configuration accepts.
    InvalidRate,
    /// The program has no execution on this input and advice, or outgrew the interpreter's
    /// storage (`Fault.limit`): `Proved.failure.execution` says which.
    Execution,
    /// The run read cells before anything wrote them, so their values would be the prover's.
    UnconstrainedReads,
    /// The committed witness would be outside the sizes every verifier accepts.
    WitnessOutOfRange,
    /// The arena holds less than this statement's `arena_bytes`.
    ArenaTooSmall,
    /// The stream holds fewer scalars than this statement's proof.
    StreamTooSmall,
};

/// What `prove` leaves: the proof, the run's statistics and the stages' times, or why it failed.
pub const Proved = struct {
    /// The transcript, whose stream and Merkle paths are in the caller's memory.
    state: ProverState,
    stats: isa.Stats,
    times: Times,
    /// The most the arena held above where it stood when `prove` began, during the proof and
    /// during each stage.
    arena_peak_bytes: u64,
    arena_peaks: [stages_count]u64,
    /// Where the arena stood when `prove` began.
    arena_base: u64,
    /// What `arena_bytes` asked of the arena for this statement.
    arena_bound_bytes: u64,
    /// Why the last `prove` failed, when it returned an error.
    failure: Failure,

    /// How many bytes `write_proof` writes.
    pub fn proof_len(proved: *const Proved) u64 {
        const length = proved.state.proof_len();
        assert(length > 0);
        assert(proved.state.stream_len > 0);
        return length;
    }

    /// Encodes the proof into the front of `target` and returns the written slice.
    pub fn write_proof(proved: *const Proved, target: []u8) []u8 {
        assert(proved.state.stream_len > 0);
        assert(target.len >= proved.state.proof_len());
        return proved.state.write_proof(target);
    }
};

pub const Failure = union(enum) {
    none,
    invalid_rate: u32,
    execution: vm.ExecError,
    /// How many cells, and the first of them.
    unconstrained_reads: struct { count: u64, first: u32 },
    witness_out_of_range: struct { log_committed: u32 },
    arena_too_small: struct { needed: u64, available: u64 },
    stream_too_small: struct { needed: u64, available: u64 },
};

/// What `prove` takes.
pub const Options = struct {
    program: *const isa.Program,
    /// The streams of the program's `hint_witness` calls.
    witness: []const isa.Stream,
    public_input: [2]E,
    /// The PCS rate is `2^-log_inv_rate`.
    log_inv_rate: u32,
    pool: *Pool,
    /// Holds `arena_bytes(layout, .{ log_inv_rate, worker_count })` past what it already holds.
    arena: *Arena,
    /// The interpreter's memory, rows and hints' state, and its g-powers.
    storage: *vm.Storage,
    gpow: *vm.GPow,
    /// Where the proof's front stream goes: `verifier.stream_bytes_max` always suffices.
    stream: []u8,
    /// Where the proof's Merkle paths go. It must outlive the proof.
    openings: *pcs.Openings,
    /// When given, what the stages hand on that the proof's stream does not show, for a test.
    inspection: ?*Inspection = null,
    /// Recomputes level 0's codeword instead of retaining it, saving memory at a speed cost.
    low_memory: bool = false,
};

/// What the stages hand on, copied out: the bus's point and claims, the table sumcheck's claims,
/// the Keccak reduction's output claim, and the opening's claims in the order that feeds its
/// batch, the ring-switched claim apart.
pub const Inspection = struct {
    bus: leaf.BusProof,
    tables: constraints.TableClaims,
    keccak_instance: [constants.table_log_max]E,
    keccak_instance_count: u32,
    keccak_value: E,
    stack_claims: [stack_claims_max]Claim,
    stack_claims_count: u32,
    ring: RingClaim,

    pub const Claim = struct {
        offset: u64,
        point: [verifier.keccak_gkr.opening_point_max]E,
        point_count: u32,
        value: E,

        fn init(target: *Claim, offset: u64, point: []const E, value: E) void {
            assert(point.len <= target.point.len);
            assert(offset % (@as(u64, 1) << @intCast(point.len)) == 0);
            target.offset = offset;
            target.point_count = @intCast(point.len);
            @memcpy(target.point[0..point.len], point);
            target.value = value;
        }

        pub fn point_slice(claim: *const Claim) []const E {
            assert(claim.point_count <= claim.point.len);
            assert(claim.point_count > 0);
            return claim.point[0..claim.point_count];
        }
    };

    pub const RingClaim = struct {
        offset: u64,
        point: [verifier.keccak_gkr.opening_point_max]E,
        point_count: u32,
        slices: [constants.k_bits]E,

        fn init(target: *RingClaim, offset: u64, opening: *const keccak_gkr.Opening) void {
            const point = opening.point_slice();
            assert(point.len <= target.point.len);
            assert(offset % (@as(u64, 1) << @intCast(point.len)) == 0);
            target.offset = offset;
            target.point_count = @intCast(point.len);
            @memcpy(target.point[0..point.len], point);
            target.slices = opening.slices;
        }

        pub fn point_slice(claim: *const RingClaim) []const E {
            assert(claim.point_count <= claim.point.len);
            assert(claim.point_count > 0);
            return claim.point[0..claim.point_count];
        }
    };

    fn copy(target: *Inspection, outputs: *const Outputs) void {
        target.bus = outputs.bus;
        target.tables = outputs.tables;
        // The bus's claims point into its own point.
        for (target.bus.claims[0..target.bus.claims_count]) |*claim| {
            claim.point = target.bus.point[0..claim.point.len];
        }
        const instance = outputs.tables.point(op_keccak);
        target.keccak_instance_count = @intCast(instance.len);
        @memcpy(target.keccak_instance[0..instance.len], instance);
        target.keccak_value = outputs.keccak_value;
        target.stack_claims_count = outputs.stack_claims_count;
        const claims = outputs.stack_claims[0..outputs.stack_claims_count];
        const values = outputs.stack_claim_values[0..outputs.stack_claims_count];
        for (target.stack_claims[0..claims.len], claims, values) |*claim, source, value| {
            claim.init(source.offset, source.low_point, value);
        }
        target.ring.init(outputs.ring_offset, &outputs.keccak_opening);
        assert(target.stack_claims_count <= stack_claims_max);
        assert(target.bus.point_count > 0);
    }
};

/// Prove the program on its public input and witness streams at the PCS rate
/// `2^-log_inv_rate`: run it, commit its witness, and prove, in transcript order, the bus, the
/// table sumcheck, the public input's binding, the Keccak reduction and the opening. Upstream:
/// `prove`.
pub fn prove(target: *Proved, options: *const Options) Error!void {
    target.failure = .none;
    target.times.nanoseconds = @splat(0);
    if (options.log_inv_rate < constants.log_inv_rate_min or
        options.log_inv_rate > constants.log_inv_rate_max)
    {
        target.failure = .{ .invalid_rate = options.log_inv_rate };
        return error.InvalidRate;
    }
    const arena = options.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const available = arena.available();
    // The peaks of this proof's stages, then the arena's own peak again.
    const peak_before = arena.used_max;
    defer arena.used_max = @max(peak_before, arena.used_max);
    target.arena_base = mark.used;
    target.arena_peak_bytes = 0;
    target.arena_peaks = @splat(0);
    var execution: vm.Execution = undefined;
    const layout = &arena.push(Layout, 1)[0];
    try execute_and_lay_out(target, options, &execution, layout);
    target.arena_bound_bytes = arena_bytes(layout, .{
        .log_inv_rate = options.log_inv_rate,
        .worker_count = options.pool.worker_count,
        .low_memory = options.low_memory,
    });
    if (available < target.arena_bound_bytes) {
        target.failure = .{ .arena_too_small = .{
            .needed = target.arena_bound_bytes,
            .available = available,
        } };
        return error.ArenaTooSmall;
    }
    const bytes_needed = stream_bytes(layout);
    if (options.stream.len < bytes_needed) {
        target.failure = .{ .stream_too_small = .{
            .needed = bytes_needed,
            .available = options.stream.len,
        } };
        return error.StreamTooSmall;
    }
    prove_witness(target, options, &execution, layout);
    assert(target.arena_peak_bytes <= target.arena_bound_bytes);
    assert(target.state.stream_bytes().len == bytes_needed);
}

/// "Execute program", then the layout, which follows from the run's sizes alone, so that a run
/// too large to commit is refused before its witness.
fn execute_and_lay_out(
    target: *Proved,
    options: *const Options,
    execution: *vm.Execution,
    layout: *Layout,
) Error!void {
    const program = options.program;
    const start = stage_start(options.arena);
    vm.execute(execution, &.{
        .program = program.compiled,
        .witness = options.witness,
        .public_input = options.public_input,
        .storage = options.storage,
        .gpow = options.gpow,
        .pool = options.pool,
        .arena = options.arena,
    }) catch {
        target.failure = .{ .execution = execution.fault };
        return error.Execution;
    };
    stage_stop(target, .execute_program, .{ .start = start, .arena = options.arena });
    // A value read before anything wrote it is the prover's to choose: the proof would be of a
    // weaker statement than the program's.
    if (execution.unconstrained_reads_count > 0) {
        target.failure = .{ .unconstrained_reads = .{
            .count = execution.unconstrained_reads_count,
            .first = execution.unconstrained_reads[0],
        } };
        return error.UnconstrainedReads;
    }
    vm.layout_of(layout, .{
        .log_bytecode = std.math.log2_int(u64, program.compiled.prog.len),
        .log_mem = std.math.log2_int(u64, execution.mem.len()),
        .rows = execution.rows(),
    });
    if (layout.shape.mu > constants.stack_log_max) {
        target.failure = .{ .witness_out_of_range = .{ .log_committed = layout.shape.mu } };
        return error.WitnessOutOfRange;
    }
    target.stats = .{
        .cycles = execution.cycles,
        .table_heights = layout.rows,
        .total_committed = layout.committed_size(),
        .memory_used = execution.mem_used,
    };
    assert(target.stats.rows_total() == execution.cycles);
    assert(layout.shape.mu >= constants.stack_log_min);
}

/// The small things every stage leaves for the ones after it, on the arena under the stack.
const Outputs = struct {
    bus: leaf.BusProof,
    tables: constraints.TableClaims,
    summands: [tables_count]Form,
    stack_claims: [stack_claims_max]pcs.StackClaim,
    stack_claim_values: [stack_claims_max]E,
    stack_claims_count: u32,
    pi_point: [constants.memory_log_max]E,
    keccak_value: E,
    keccak_opening: keccak_gkr.Opening,
    ring_points: [1][]const E,
    /// `q_keccak`'s offset, where the ring claim sits.
    ring_offset: u64,
    committed: pcs.Committed,
};

/// The claims the opening discharges, the OOD sample's aside: the bus's, every table column's
/// but the virtual KECCAK word columns', and the public input's three.
const stack_claims_max = leaf.claims_max +
    (verifier_layout.table_columns_count - vm.layout.virtual_columns) + 3;

/// Everything after the layout: the witness, the commitment, and the proof of it.
fn prove_witness(
    target: *Proved,
    options: *const Options,
    execution: *const vm.Execution,
    layout: *const Layout,
) void {
    const arena = options.arena;
    const outputs = &arena.push(Outputs, 1)[0];
    const q = arena.push(K, layout.shape.committed_len());
    const shape: pcs.Shape = .{
        .log_n = layout.shape.mu,
        .log_inv_rate = options.log_inv_rate,
        .low_memory = options.low_memory,
    };
    const commit_memory = pcs.commit_memory(arena, q.len, shape, options.pool.worker_count);
    // A codeword row is at most the leaf's lanes, a lane block's `2^(mu - 6)` rows at the rate.
    assert(commit_memory.codeword.len <= @as(u64, 1) << @intCast(shape.log_n + shape.log_inv_rate));
    const virt_mark = arena.mark();
    const steps = @as(u64, 1) << @intCast(layout.taus[op_keccak]);
    const virt = arena.push(K, vm.layout.virtual_columns * steps);
    assert(layout.rows[op_keccak] <= steps);
    var witness: vm.Witness = undefined;
    const build_start = stage_start(arena);
    vm.build(&witness, &.{
        .program = options.program.compiled,
        .execution = execution,
        .layout = layout,
        .pool = options.pool,
        .arena = arena,
        .q = q,
        .virt = virt,
    });
    stage_stop(target, .build_witness, .{ .start = build_start, .arena = arena });

    // The statement, the program's IV and the public input, seeds the transcript; the sizes and
    // the commitment come before any challenge.
    target.state.init(.{
        .fiat_shamir_iv = options.program.bytecode.fiat_shamir_iv,
        .public_input = public_input_digest(&options.public_input),
        .stream = options.stream,
        .pool = options.pool,
    });
    announce_public(&target.state, .{
        .log_mem = std.math.log2_int(u64, execution.mem.len()),
        .rows = layout.rows,
        .log_inv_rate = options.log_inv_rate,
    });
    const context: pcs.Context = .{ .state = &target.state, .pool = options.pool, .arena = arena };
    const commit_start = stage_start(arena);
    pcs.commit(&context, &outputs.committed, q, shape, &commit_memory);
    stage_stop(target, .commit, .{ .start = commit_start, .arena = arena });
    var columns: [columns_count][]const K = undefined;
    witness.columns(&columns);
    prove_tables(target, &context, .{
        .layout = layout,
        .columns = &columns,
        .stacked_bytecode = options.program.stacked_bytecode,
    }, outputs);
    // The virtual columns' last readers were the bus and the table sumcheck.
    arena.release(virt_mark);
    prove_rest(target, &context, .{
        .layout = layout,
        .q = q,
        .witness = &witness,
        .public_input = options.public_input,
    }, outputs);
    if (options.inspection) |inspection| inspection.copy(outputs);
    pcs_open(target, &context, .{ .q = q, .openings = options.openings }, outputs);
}

/// "Prove bus", then "Prove constraints".
fn prove_tables(
    target: *Proved,
    context: *const pcs.Context,
    input: leaf.Input,
    outputs: *Outputs,
) void {
    const state = context.state;
    assert(state.stream_len > 0);
    const bus_start = stage_start(context.arena);
    leaf.prove_balance(context, &input, &outputs.bus);
    stage_stop(target, .prove_bus, .{ .start = bus_start, .arena = context.arena });
    const constraints_start = stage_start(context.arena);
    const xi = state.sample();
    var airs: [tables_count]constraints.Air = undefined;
    airs_of(&airs, .{
        .taus = &input.layout.taus,
        .bus = &outputs.bus,
        .columns = input.columns,
        .xi = xi,
        .summands = &outputs.summands,
    });
    constraints.prove(context, &airs, outputs.bus.point_slice(), &outputs.tables);
    stage_stop(target, .prove_constraints, .{ .start = constraints_start, .arena = context.arena });
    assert(outputs.tables.chi_count <= outputs.bus.point_count);
}

/// The public input's binding, the opening's claim list, and "Keccak reduction".
fn prove_rest(
    target: *Proved,
    context: *const pcs.Context,
    input: struct {
        layout: *const Layout,
        q: []const K,
        witness: *const vm.Witness,
        public_input: [2]E,
    },
    outputs: *Outputs,
) void {
    assert(input.q.len == input.layout.shape.committed_len());
    const layout = input.layout;
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    // The public input's binding sends nothing: its claims are lines in `r_pi` the verifier
    // evaluates itself.
    const r_pi = context.state.sample();
    const weights = &arena.push([verifier_keccak.bits]E, 1)[0];
    const block_weights = &arena.push([64 * qkeccak_slots_total]E, 1)[0];
    const output = keccak_output_claim(context.state, &outputs.tables, weights, block_weights);
    outputs.keccak_value = output.value;
    const pi = pi_point(r_pi, layout, &outputs.pi_point);
    finish_claims(layout, .{
        .bus = &outputs.bus,
        .tables = &outputs.tables,
        .pi = pi,
        .public_input = input.public_input,
    }, outputs);
    const placement = layout.placements[qkeccak];
    const q_keccak_words = @as(u64, 1) << @intCast(placement.n_vars);
    const q_keccak = input.q[@intCast(placement.offset)..][0..@intCast(q_keccak_words)];
    const keccak_start = stage_start(arena);
    const reduction = input.witness.keccak_reduction;
    prover_keccak.prove(context, reduction, q_keccak, &output, &outputs.keccak_opening);
    stage_stop(target, .keccak_reduction, .{ .start = keccak_start, .arena = arena });
    const ring = prover_keccak.into_pcs_claims(
        &outputs.keccak_opening,
        placement.offset,
        &outputs.ring_points,
    );
    assert(ring.points.ptr == &outputs.ring_points);
}

/// "PCS open": every claim in one stacked WHIR opening.
fn pcs_open(
    target: *Proved,
    context: *const pcs.Context,
    input: struct { q: []const K, openings: *pcs.Openings },
    outputs: *const Outputs,
) void {
    assert(input.q.len > 0);
    assert(outputs.keccak_opening.point_count > 0);
    const ring: pcs.RingSwitchOpen = .{
        .offset = ring_offset(outputs),
        .points = &outputs.ring_points,
    };
    const open_start = stage_start(context.arena);
    input.openings.init();
    pcs.open(context, &outputs.committed, input.q, &.{
        .points = outputs.stack_claims[0..outputs.stack_claims_count],
        .ring = &ring,
    }, input.openings);
    stage_stop(target, .pcs_open, .{ .start = open_start, .arena = context.arena });
}

/// `q_keccak`'s offset, where the ring claim sits. `finish_claims` keeps it beside the claims.
fn ring_offset(outputs: *const Outputs) u64 {
    assert(outputs.ring_points[0].len > 0);
    const offset = outputs.ring_offset;
    assert(offset % (@as(u64, 1) << @intCast(outputs.ring_points[0].len)) == 0);
    return offset;
}

/// Announce the prover's sizes on the stream, from which the verifier rebuilds the layout. The
/// statement, the program and the public input, is not announced: it seeds the transcript.
/// Upstream: `announce_public`.
fn announce_public(state: *ProverState, sizes: struct {
    log_mem: u32,
    rows: [tables_count]u64,
    log_inv_rate: u32,
}) void {
    assert(sizes.log_mem <= constants.memory_log_max);
    assert(sizes.log_inv_rate <= constants.log_inv_rate_max);
    state.add_scalar(.{ .c0 = sizes.log_mem, .c1 = 0, .c2 = 0 });
    for (sizes.rows) |rows| state.add_scalar(.{ .c0 = rows, .c1 = 0, .c2 = 0 });
    state.add_scalar(.{ .c0 = sizes.log_inv_rate, .c1 = 0, .c2 = 0 });
}

/// Where the bus forms' `xi` powers start: after every table's identities, one power per tree,
/// shared by every table. Shared, the batch's claim is `sum_s xi^(base + s) rem_s`, which the
/// verifier derives from the leaf claims. Upstream: `xi_form_base`.
pub const xi_form_base = verifier_layout.constraints_count;
/// The batch's `xi` powers: one per identity, then one per bus tree. Upstream: `n_xi_powers`.
pub const n_xi_powers = xi_form_base + leaf.trees_count;

/// The tables' entries in the table sumcheck, in table order: each table's committed columns and
/// its summand, its identities weighted by its own range of `xi` powers, each tree's bus form by
/// the tree's power at `xi_form_base`. Upstream: `airs`.
fn airs_of(target: *[tables_count]constraints.Air, input: struct {
    taus: *const [tables_count]u32,
    bus: *const leaf.BusProof,
    columns: *const [columns_count][]const K,
    xi: E,
    summands: *[tables_count]Form,
}) void {
    var powers: [n_xi_powers]E = undefined;
    field.powers(input.xi, &powers);
    var identities_counts: [tables_count]u32 = undefined;
    for (&identities_counts, 0..) |*count, table| {
        count.* = @intCast(vm.tables.identities(@intCast(table)).len);
    }
    const offsets = constraints.xi_offsets(identities_counts);
    for (target, input.summands, 0..) |*air, *summand, table| {
        const width = verifier_layout.table_widths[table];
        summand.init(width);
        for (0..leaf.trees_count) |tree| {
            summand.add_scaled(&input.bus.forms[tree][table], powers[xi_form_base + tree]);
        }
        const identities = vm.tables.identities(@intCast(table));
        for (identities, powers[offsets[table]..][0..identities.len]) |identity, power| {
            summand.add_linear(identity.linear, power);
            summand.add_product(identity.left, identity.right, power);
        }
        const base = verifier_layout.global_column_bases[table];
        air.* = .{
            .tau = input.taus[table],
            .columns = input.columns[base..][0..width],
            .form = summand,
        };
    }
    assert(powers[0].equal(E.one));
    assert(offsets[tables_count - 1] + identities_counts[tables_count - 1] == xi_form_base);
}

/// The KECCAK table's claims on its output and input words at its point, as the Keccak
/// reduction's claims on the permutation's output and on the committed block: an `eq` table over
/// `keccak_word_bits` challenges weighs the words. Upstream: `keccak_output_claim`.
fn keccak_output_claim(
    state: *ProverState,
    tables: *const constraints.TableClaims,
    weights: *[verifier_keccak.bits]E,
    block_weights: *[64 * qkeccak_slots_total]E,
) keccak_gkr.OutputClaim {
    var word_challenges: [constants.keccak_word_bits]E = undefined;
    state.samples(&word_challenges);
    var word_weights: [1 << constants.keccak_word_bits]E = undefined;
    multilinear.eq_table_serial(&word_challenges, &word_weights);
    const w_out = word_weights[0..verifier_keccak.output_words];
    const w_in = word_weights[constants.keccak_input_base..][0..verifier_keccak.input_words];
    verifier_keccak.output_weights(w_out, weights);
    verifier_keccak.input_weights(w_in, block_weights);
    const evals = tables.values(op_keccak);
    const out_evals = evals[verifier_layout.keccak_out..][0..verifier_keccak.output_words];
    var value = E.zero;
    for (w_out, out_evals) |weight, eval| value = value.add(weight.multiply(eval));
    const instance = tables.point(op_keccak);
    assert(instance.len == tables.taus[op_keccak]);
    assert(block_weights.len == 64 * qkeccak_slots_total);
    return .{
        .instance = instance,
        .weights = weights,
        .value = value,
        .block_weights = block_weights,
    };
}

/// The point of the public-input binding: each committed `MEM` limb at `(r, 0, ..., 0)` must
/// equal the line through that limb of `pi[0]` and `pi[1]`. The public input is the statement, so
/// the verifier evaluates the lines itself; the prover sends nothing. Upstream: `pi_point`.
fn pi_point(r: E, layout: *const Layout, buffer: *[constants.memory_log_max]E) []const E {
    const variables = layout.placements[verifier_layout.memory_0].n_vars;
    assert(variables >= 1);
    assert(variables <= constants.memory_log_max);
    const point = buffer[0..variables];
    @memset(point, E.zero);
    point[0] = r;
    return point;
}

/// Everything the PCS has to open but the Keccak reduction's ring claim, in the order that feeds
/// the batch's weights: the bus's framework claims, then the table sumcheck's per-table column
/// claims (less the virtual KECCAK columns', which go to the reduction), then the three
/// public-input limb claims, each located in its committed slot. Upstream: `finish_claims`.
fn finish_claims(layout: *const Layout, claims: struct {
    bus: *const leaf.BusProof,
    tables: *const constraints.TableClaims,
    pi: []const E,
    public_input: [2]E,
}, outputs: *Outputs) void {
    outputs.stack_claims_count = 0;
    for (claims.bus.claims_slice()) |claim| {
        stack_claim_push(outputs, slot_claim(layout, claim.column, claim.point), claim.value);
    }
    const bases = verifier_layout.global_column_bases;
    for (bases, verifier_layout.table_widths, 0..) |base, width, table| {
        const point = claims.tables.point(@intCast(table));
        const values = claims.tables.values(@intCast(table));
        for (0..width) |local| {
            const column = base + @as(u32, @intCast(local));
            if (vm.layout.keccak_column(column)) |kind| {
                if (kind.is_virtual()) continue;
            }
            stack_claim_push(outputs, slot_claim(layout, column, point), values[local]);
        }
    }
    const a = claims.public_input[0];
    const b = claims.public_input[1];
    const pairs = [3][2]K{
        .{ .{ .word = a.c0 }, .{ .word = b.c0 } },
        .{ .{ .word = a.c1 }, .{ .word = b.c1 } },
        .{ .{ .word = a.c2 }, .{ .word = b.c2 } },
    };
    const r = claims.pi[0];
    const pi_cols = [3]u32{
        verifier_layout.memory_0,
        verifier_layout.memory_1,
        verifier_layout.memory_2,
    };
    for (pi_cols, pairs) |column, pair| {
        const value = E.from_k(pair[0]).add(r.multiply_k(pair[0].add(pair[1])));
        stack_claim_push(outputs, slot_claim(layout, column, claims.pi), value);
    }
    outputs.ring_offset = layout.placements[qkeccak].offset;
    const tables_claims = verifier_layout.table_columns_count - vm.layout.virtual_columns;
    assert(outputs.stack_claims_count == claims.bus.claims_count + tables_claims + 3);
    assert(claims.pi.len == layout.placements[verifier_layout.memory_0].n_vars);
}

fn stack_claim_push(outputs: *Outputs, claim: pcs.StackClaim, value: E) void {
    assert(outputs.stack_claims_count < stack_claims_max);
    assert(claim.offset % (@as(u64, 1) << @intCast(claim.low_point.len)) == 0);
    outputs.stack_claims[outputs.stack_claims_count] = claim;
    outputs.stack_claim_values[outputs.stack_claims_count] = value;
    outputs.stack_claims_count += 1;
}

/// Locate a claim on column `column` at `point`: it lives in the slot at the column's offset,
/// with the claim's point as the low point. The columns `q_keccak` carries are virtual: a claim
/// on one, at the instance point, is the claim on its slot's `2^|point|` words of `q_keccak`,
/// which folds into the one opening like every other point claim. Upstream: `slot_claim`.
fn slot_claim(layout: *const Layout, column: u32, point: []const E) pcs.StackClaim {
    const placement = layout.placements[column];
    const offset = if (vm.layout.keccak_column(column)) |kind| switch (kind) {
        .slot => |slot| layout.placements[qkeccak].offset + (@as(u64, slot) << @intCast(point.len)),
        .virtual => unreachable,
    } else placement.offset;
    if (vm.layout.keccak_column(column) == null) assert(placement.n_vars == point.len);
    assert(offset < layout.shape.committed_len());
    return .{ .offset = offset, .low_point = point };
}

/// The statement as the 32 bytes the verifier takes: the two limbs of each half. Upstream:
/// `public_input_bytes`.
pub fn public_input_bytes(public_input: *const [2]E) [32]u8 {
    const result = Digest.from_halves(public_input.*);
    assert(result.halves()[0].equal(public_input[0]));
    assert(result.halves()[1].equal(public_input[1]));
    return result.bytes;
}

fn public_input_digest(public_input: *const [2]E) Digest {
    const bytes = public_input_bytes(public_input);
    assert(std.mem.readInt(u64, bytes[0..8], .little) == public_input[0].c0);
    assert(bytes.len == 32);
    return .{ .bytes = bytes };
}

/// Verify a proof against the public statement, the program and the public input: the verifier
/// does it, this only builds its inputs. Upstream: `verify`.
pub fn verify(
    memory: *verifier.Memory,
    program: *const isa.Program,
    public_input: *const [2]E,
    proof: []const u8,
) verifier.Error!*const verifier.Summary {
    const bytes = public_input_bytes(public_input);
    assert(program.bytecode.len() == program.stacked_bytecode.len);
    assert(proof.len > 0);
    return verifier.verify_execution(memory, &program.bytecode, &bytes, proof);
}

/// The front-stream wire bytes of the proof of a run of this layout: the verifier's count.
pub fn stream_bytes(layout: *const Layout) u32 {
    var kappas: [vm.layout.side_blocks_count]u32 = undefined;
    var offsets: [vm.layout.side_blocks_count]u64 = undefined;
    for (&kappas, &layout.push) |*kappa, *block| kappa.* = block.kappa;
    const bus_depth = verifier.stack_offsets(&kappas, &offsets);
    var table_log_height: u32 = 0;
    for (layout.taus) |tau| table_log_height = @max(table_log_height, tau);
    const result = verifier.stream_bytes(.{
        .bus_depth = bus_depth,
        .table_log_height = table_log_height,
        .keccak = .{ .log_steps = layout.taus[op_keccak], .depth = constants.keccak_depth },
        .stack_log = layout.shape.mu,
    });
    assert(result <= verifier.stream_bytes_max);
    assert(bus_depth >= table_log_height);
    return result;
}

/// The rate and the workers a proof's arena is sized for, beside its layout.
pub const Sizes = struct {
    log_inv_rate: u32,
    worker_count: u32,
    low_memory: bool = false,
};

/// The bytes `prove` pushes on the arena for a run of this layout at this rate on
/// `worker_count` workers: the layout and the stages' outputs, the stack, the commitment, the
/// virtual columns, and the most any stage pushes above them.
pub fn arena_bytes(layout: *const Layout, sizes: Sizes) u64 {
    assert(sizes.worker_count >= 1);
    assert(sizes.log_inv_rate >= constants.log_inv_rate_min);
    const workers = sizes.worker_count;
    const stack_words = layout.shape.committed_len();
    const shape: pcs.Shape = .{
        .log_n = layout.shape.mu,
        .log_inv_rate = sizes.log_inv_rate,
        .low_memory = sizes.low_memory,
    };
    const base = eq.bytes_of(Layout, 1) + eq.bytes_of(Outputs, 1) +
        eq.bytes_of(K, stack_words) + prover_pcs.commit_memory_bytes(stack_words, shape, workers);
    const steps = @as(u64, 1) << @intCast(layout.taus[op_keccak]);
    const virt = eq.bytes_of(K, vm.layout.virtual_columns * steps);
    var stages: u64 = virt + eq.bytes_of(K, powers_count_max(layout));
    stages = @max(stages, virt + prover_pcs.commit_arena_bytes(stack_words, shape, workers));
    stages = @max(stages, virt + leaf.arena_bytes(layout, workers));
    stages = @max(stages, virt + constraints.arena_bytes(layout.taus, workers));
    const reduction: vm.keccak.Reduction = .{
        .log_steps = layout.taus[op_keccak],
        .steps = layout.rows[op_keccak],
    };
    const keccak_claim = eq.bytes_of([verifier_keccak.bits]E, 1) +
        eq.bytes_of([64 * qkeccak_slots_total]E, 1);
    stages = @max(stages, keccak_claim + prover_keccak.arena_bytes(reduction, workers));
    stages = @max(stages, prover_pcs.open_arena_bytes(.{
        .log_n = layout.shape.mu,
        .log_inv_rate = sizes.log_inv_rate,
        .lanes_count = layout.shape.n_lanes,
        .claims_count = stack_claims_max,
        .patterns_count_max = stack_patterns_max(layout),
        .rings_count = 1,
        .low_memory = sizes.low_memory,
    }, workers));
    assert(stages >= virt);
    return base + stages;
}

/// Upper bound on distinct low-point patterns among the opening's point claims (OOD included).
/// Claims sharing a point of at least `low_vars` coordinates produce identical low-bit factors
/// and collapse to one pattern; shorter tables also encode offset bits below `low_vars`.
fn stack_patterns_max(layout: *const Layout) u32 {
    assert(layout.shape.mu > prover_pcs.log_batch);
    const low_vars: u32 = @min(pcs.basis.low_vars_max, layout.shape.mu - prover_pcs.log_batch);
    const pi_vars = layout.placements[verifier_layout.memory_0].n_vars;
    var count: u32 = 1 + leaf.claims_max + @as(u32, if (pi_vars >= low_vars) 1 else 3);
    for (layout.taus, verifier_layout.table_widths, 0..) |tau, width, table| {
        if (tau >= low_vars) {
            count += 1;
        } else if (table == op_keccak) {
            count += width - vm.layout.virtual_columns;
        } else {
            count += width;
        }
    }
    const result = @min(count, stack_claims_max + 1);
    assert(result >= 1 and result <= stack_claims_max + 1);
    return result;
}

/// The most g-powers the witness build looks up: past every cell, every instruction, and every
/// access count, each row of a table counting at most one access per read-count column.
fn powers_count_max(layout: *const Layout) u64 {
    assert(!layout.placements[verifier_layout.memory_0].is_virtual());
    const cells = @as(u64, 1) << @intCast(layout.placements[verifier_layout.memory_0].n_vars);
    const bytecode_vars = layout.placements[verifier_layout.bytecode_final_counters].n_vars;
    const instructions = @as(u64, 1) << @intCast(bytecode_vars);
    var accesses: u64 = 1;
    for (layout.rows, verifier_layout.tables) |rows, table| accesses += rows * table.counts.len;
    const result = @max(cells, instructions, accesses);
    assert(result >= cells);
    return result;
}

/// A stage begins: its peak is measured from here.
fn stage_start(arena: *Arena) u64 {
    assert(arena.used <= arena.memory.len);
    assert(arena.used % Arena.alignment_bytes == 0);
    arena.used_max = arena.used;
    return now();
}

/// A stage ends: its time, and the most the arena held during it.
fn stage_stop(
    target: *Proved,
    stage: Stage,
    began: struct { start: u64, arena: *const Arena },
) void {
    const elapsed = now() - began.start;
    assert(began.arena.used_max >= target.arena_base);
    assert(began.arena.used_max >= began.arena.used);
    const peak = began.arena.used_max - target.arena_base;
    target.times.nanoseconds[@backingInt(stage)] = elapsed;
    target.arena_peaks[@backingInt(stage)] = peak;
    target.arena_peak_bytes = @max(target.arena_peak_bytes, peak);
}

fn now() u64 {
    var time: linux.timespec = undefined;
    const result = linux.clock_gettime(.MONOTONIC, &time);
    assert(result == 0);
    assert(time.sec >= 0);
    return @as(u64, @intCast(time.sec)) * std.time.ns_per_s + @as(u64, @intCast(time.nsec));
}
