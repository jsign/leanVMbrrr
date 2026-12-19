//! From the claims the layers leave to one opening of the commitment.
//!
//! A claim weighs every bit of the committed states it speaks of. The commitment holds those bits
//! as lanes, 64 positions to a word, so an opening is the 64 partial evaluations along `z` at one
//! point of the word index, a step then a slot. Three claims meet there: the inputs' the layers
//! leave, and at the caller's instance point the committed outputs' part of the first claim and
//! the caller's own claim on the block. Batched, one sumcheck over the step and then the slot
//! takes them to one point.
//!
//! The step sumcheck runs on each step's weighted sum of the block's bits (`step_sums`), the slot
//! sumcheck on the slices at the step point (`slot_slices`).
//!
//! Upstream: `crates/prover/keccak_gkr/src/open.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const primitives_field = @import("../primitives/field.zig");
const pcs_fold = @import("../kernels/pcs_fold.zig");
const lanes = @import("../primitives/lanes.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const row_maps = @import("../kernels/keccak_gkr_rows.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const plan = @import("keccak_gkr.zig");
const protocol = @import("protocol.zig");
const witness = @import("witness.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const EUnreduced = primitives_field.EUnreduced;
const Claim = protocol.Claim;
const Shape = witness.Shape;

const bits = verifier_keccak.bits;
const pack = verifier_keccak.pack;
const pack_bits = verifier_keccak.pack_bits;
const state_lanes = keccak.state_lanes;
const opening_point_max = verifier_keccak.opening_point_max;
/// Bits of a word: an opening sends one evaluation per bit position along `z`.
const word_bits = 64;
/// Rows per `pcs_fold.fold_columns`.
const block_rows = pcs_fold.rows;
/// Steps a `step_sums` task sums: a fold's tables serve all of them in turn.
const step_chunk = 512;
/// Weighted slots a `step_sums` fold reads at once.
const group_max = 8;
/// Most groups a single `step_sums` batch holds at once, bounding the nibble tables on the arena.
const batch_groups_max = 16;
const slot_nibbles = 8 * pcs_fold.out_bytes;
const batch_tables_max = batch_groups_max * group_max * slot_nibbles;
/// Maximum groups across two tables of up to `1 << slot_bits_max` slots.
const groups_max = 2 * ((1 << verifier_keccak.slot_bits_max) / group_max + 4);
/// Rows a `step_sumcheck` task processes at a time, an even count.
const row_chunk = 1024;
/// Step variables of a `slot_slices` chunk.
const chunk_vars = 8;
const chunk_steps = 1 << chunk_vars;

comptime {
    assert(block_rows == word_bits);
    assert(step_chunk % block_rows == 0);
    assert(step_chunk <= witness.block);
    assert(chunk_steps == 256);
    assert(chunk_steps % 8 == 0);
    assert(row_chunk % 2 == 0);
}

/// The 64 slices of the committed block at `point`, sent: bit `z` of every word, as a multilinear.
/// A point is a step, then a slot. Upstream: `Opening`.
pub const Opening = struct {
    point: [opening_point_max]E,
    point_count: u32,
    slices: [word_bits]E,

    /// Upstream: `point`.
    pub fn point_slice(opening: *const Opening) []const E {
        assert(opening.point_count > pack_bits);
        assert(opening.point_count <= opening_point_max);
        return opening.point[0..opening.point_count];
    }
};

/// The two claims at the instance point, per step: the committed outputs' part of the first claim
/// and the caller's claim on the block, each with its weights on the block's bits.
pub const AtInstance = struct {
    sums: [][2]E,
    committed_weights: []E,
    block_weights: []const E,

    pub fn init(
        target: *AtInstance,
        pool: *Pool,
        arena: *Arena,
        options: struct {
            shape: Shape,
            committed: []const K,
            first: *const Claim,
            block_weights: []const E,
            sums: [][2]E,
            committed_weights: []E,
        },
    ) void {
        const shape = options.shape;
        assert(options.sums.len == shape.n());
        assert(options.committed_weights.len == @as(u64, word_bits) << @intCast(shape.slot_log()));
        assert(options.block_weights.len == options.committed_weights.len);
        slot_weights(
            shape,
            options.first,
            .{ .first = 1, .count = shape.segments() - 1 },
            options.committed_weights,
        );
        step_sums(
            2,
            pool,
            arena,
            shape,
            options.committed,
            .{ options.committed_weights, options.block_weights },
            options.sums,
        );
        target.* = .{
            .sums = options.sums,
            .committed_weights = options.committed_weights,
            .block_weights = options.block_weights,
        };
    }

    /// The committed outputs' part of the first claim: its step sums at the instance, whose `eq`
    /// table is `eq`.
    pub fn value(at_instance: *const AtInstance, pool: *Pool, arena: *Arena, eq: []const E) E {
        const n = at_instance.sums.len;
        assert(eq.len == n);
        assert(n % step_chunk == 0);
        const mark = arena.mark();
        defer arena.release(mark);
        const accs = arena.push(EUnreduced, pool.worker_count);
        @memset(accs, EUnreduced.zero);
        const job: ValueJob = .{ .eq = eq, .sums = at_instance.sums, .accs = accs };
        pool.for_each_range(n / step_chunk, &job, ValueJob.run);
        var total = EUnreduced.zero;
        for (accs) |*acc| total = total.add(acc);
        return total.reduce();
    }
};

const ValueJob = struct {
    eq: []const E,
    sums: []const [2]E,
    accs: []EUnreduced,

    fn run(job: *const ValueJob, worker: u32, range: Pool.Range) void {
        assert(worker < job.accs.len);
        assert(range.end * step_chunk <= job.eq.len);
        var acc = job.accs[worker];
        for (range.start..range.end) |chunk| {
            const start = chunk * step_chunk;
            for (job.eq[start..][0..step_chunk], job.sums[start..][0..step_chunk]) |weight, sum| {
                acc = acc.add(&EUnreduced.multiply(weight, sum[0]));
            }
        }
        job.accs[worker] = acc;
    }
};

/// The weight a claim puts on each `(slot, z)`: its position weights, on the slots of the states
/// it speaks of, scaled by the segment. `first` is the state segment 0 claims, and only the first
/// `count` segments' states are committed.
fn slot_weights(
    shape: Shape,
    claim: *const Claim,
    segments: struct { first: u32, count: u32 },
    target: []E,
) void {
    assert(target.len == @as(u64, word_bits) << @intCast(shape.slot_log()));
    assert(segments.first + segments.count <= shape.segments());
    var segment_buffer: [1 << protocol.segment_bits_max]E = undefined;
    const point = claim.point_slice()[shape.pack_vars()..];
    assert(point.len == shape.segment_log());
    const weights = segment_buffer[0 .. @as(u32, 1) << @intCast(point.len)];
    multilinear.eq_table_serial(point, weights);
    @memset(target, E.zero);
    for (0..segments.count) |segment| {
        const base = word_bits * state_lanes * (segments.first + segment);
        for (target[base..][0..bits], claim.weights) |*slot, weight| {
            slot.* = weights[segment].multiply(weight);
        }
    }
}

/// A group of non-zero weighted slots belonging to one of the tables in `step_sums`.
const SlotGroup = struct {
    table: u32,
    count: u32,
    slots: [group_max]u32,
    table_offset: u32,
};

/// Collects the weighted slots of each table in `weights` into power-of-two groups of at most
/// `group_max` slots.
fn collect_groups(comptime count: u32, weights: [count][]const E, target: []SlotGroup) u32 {
    assert(target.len >= groups_max);
    var group_count: u32 = 0;
    var active: [1 << verifier_keccak.slot_bits_max]u32 = undefined;
    for (0..count) |k| {
        const slot_count = weights[k].len / word_bits;
        assert(slot_count <= active.len);
        var active_len: u32 = 0;
        for (0..slot_count) |slot| {
            if (slot_nonzero(weights[k][word_bits * slot ..][0..word_bits])) {
                active[active_len] = @intCast(slot);
                active_len += 1;
            }
        }
        var offset: u32 = 0;
        while (offset < active_len) {
            const rem = active_len - offset;
            const take: u32 = @min(group_max, @as(u32, 1) << std.math.log2_int(u32, rem));
            var group: SlotGroup = .{
                .table = @intCast(k),
                .count = take,
                .slots = @splat(0),
                .table_offset = 0,
            };
            @memcpy(group.slots[0..take], active[offset..][0..take]);
            target[group_count] = group;
            group_count += 1;
            offset += take;
        }
    }
    return group_count;
}

fn slot_nonzero(weights: []const E) bool {
    assert(weights.len == word_bits);
    for (weights) |weight| {
        if (!weight.equal(E.zero)) return true;
    }
    assert(weights[0].equal(E.zero));
    return false;
}

/// Each step's sums of the committed block's bits, one under each of `weights`, which weighs bit
/// `z` of slot `s` at `64 s + z`. The weighted slots fold in groups of up to `group_max`, a batch
/// of at most `batch_groups_max` groups at a time so the `BitFold` tables stay bounded.
fn step_sums(
    comptime count: u32,
    pool: *Pool,
    arena: *Arena,
    shape: Shape,
    committed: []const K,
    weights: [count][]const E,
    target: [][count]E,
) void {
    const n = shape.n();
    assert(target.len == n);
    assert(n % step_chunk == 0);
    @memset(target, @splat(E.zero));
    const mark = arena.mark();
    defer arena.release(mark);
    const groups = arena.push(SlotGroup, groups_max);
    const total_groups = collect_groups(count, weights, groups);
    if (total_groups == 0) return;

    const tables = arena.push(pcs_fold.Nibbles, batch_tables_max);
    const words: []const u64 = @ptrCast(committed);
    var start: u32 = 0;
    while (start < total_groups) {
        const end = @min(start + batch_groups_max, total_groups);
        const batch = groups[start..end];
        var table_offset: u32 = 0;
        for (batch) |*group| {
            group.table_offset = table_offset;
            table_offset += group.count * slot_nibbles;
        }
        assert(table_offset <= batch_tables_max);
        const build: BuildFoldsJob(count) = .{
            .groups = batch,
            .weights = weights,
            .tables = tables,
        };
        pool.for_each_range(batch.len, &build, BuildFoldsJob(count).run);
        const sum_job: StepSumsJob(count) = .{
            .n = n,
            .words = words,
            .groups = batch,
            .tables = tables,
            .target = target,
        };
        pool.for_each_range(n / step_chunk, &sum_job, StepSumsJob(count).run);
        start = end;
    }
}

fn BuildFoldsJob(comptime count: u32) type {
    return struct {
        groups: []const SlotGroup,
        weights: [count][]const E,
        tables: []pcs_fold.Nibbles,

        const Self = @This();

        fn run(job: *const Self, worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.end <= job.groups.len);
            var row_weights: [word_bits * group_max]E = undefined;
            for (range.start..range.end) |g| {
                const group = job.groups[g];
                const slice = job.tables[group.table_offset..][0 .. group.count * slot_nibbles];
                for (group.slots[0..group.count], 0..) |slot, s| {
                    const slot_w = job.weights[group.table][word_bits * slot ..][0..word_bits];
                    @memcpy(row_weights[s * word_bits ..][0..word_bits], slot_w);
                }
                pcs_fold.nibble_tables(row_weights[0 .. group.count * word_bits], slice);
            }
        }
    };
}

fn StepSumsJob(comptime count: u32) type {
    return struct {
        n: u64,
        words: []const u64,
        groups: []const SlotGroup,
        tables: []const pcs_fold.Nibbles,
        target: [][count]E,

        const Self = @This();

        fn run(job: *const Self, worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.end * step_chunk <= job.target.len);
            var cols: [8 * group_max]pcs_fold.Column = undefined;
            var folded: [block_rows]E = undefined;
            for (range.start..range.end) |chunk| {
                const chunk_base = chunk * step_chunk;
                for (job.groups) |group| {
                    const nibbles =
                        job.tables[group.table_offset..][0 .. group.count * slot_nibbles];
                    var block: u64 = 0;
                    while (block < step_chunk) : (block += block_rows) {
                        const start = chunk_base + block;
                        for (group.slots[0..group.count], 0..) |slot, s| {
                            const src = job.words[@intCast(@as(u64, slot) * job.n + start)..];
                            row_maps.byte_columns(src[0..block_rows], cols[8 * s ..][0..8]);
                        }
                        pcs_fold.fold_columns(nibbles, cols[0 .. 8 * group.count], &folded);
                        const sums = job.target[start..][0..block_rows];
                        for (row_maps.step_order, folded) |step, value| {
                            const slot_sum = &sums[step][group.table];
                            slot_sum.* = slot_sum.add(value);
                        }
                    }
                }
            }
        }
    };
}

/// Open the claim on the inputs, `claim`, with the two at the instance point, whose `eq` table is
/// `eq`: batched by the powers of `gamma`, a sumcheck over the step, then over the slot of the
/// slices there. Writes the result into `opening`.
pub fn open(
    pool: *Pool,
    arena: *Arena,
    state: *ProverState,
    options: struct {
        shape: Shape,
        committed: []const K,
        claim: *const Claim,
        eq: []const E,
        at_instance: *const AtInstance,
    },
    opening: *Opening,
) void {
    const shape = options.shape;
    const claim = options.claim;
    const slot_count = @as(u64, 1) << @intCast(shape.slot_log());
    assert(claim.point_count == shape.pack_vars() + shape.segment_log());
    assert(options.eq.len == shape.n());
    const mark = arena.mark();
    defer arena.release(mark);

    const gamma = state.sample();
    const inputs = arena.push(E, word_bits * slot_count);
    slot_weights(shape, claim, .{ .first = 0, .count = shape.segments() }, inputs);
    const step_point = opening.point[0..shape.n_log];
    const at_step = run_step_phase(pool, arena, state, .{
        .shape = shape,
        .committed = options.committed,
        .claim = claim,
        .inputs = inputs,
        .eq = options.eq,
        .at_instance = options.at_instance,
        .gamma = gamma,
    }, step_point);

    const slices = arena.push(E, word_bits * slot_count);
    slot_slices(pool, arena, shape, options.committed, step_point, slices);
    const weights = arena.push(E, word_bits * slot_count);
    const at_instance = options.at_instance;
    const scale = at_step[1].multiply(gamma);
    for (
        weights,
        inputs,
        at_instance.committed_weights,
        at_instance.block_weights,
    ) |*w, inp, cw, bw| {
        w.* = at_step[0].multiply(inp).add(scale.multiply(cw.add(gamma.multiply(bw))));
    }
    const slot_point = opening.point[shape.n_log..][0..shape.slot_log()];
    slot_sumcheck(state, slices, weights, slot_point);
    state.add_scalars(slices[0..word_bits]);
    @memcpy(&opening.slices, slices[0..word_bits]);
    opening.point_count = shape.n_log + shape.slot_log();
}

/// Runs `step_sums` for the inputs, builds `pack_eq`, and executes `step_sumcheck`, releasing all
/// step-length buffers before returning.
fn run_step_phase(
    pool: *Pool,
    arena: *Arena,
    state: *ProverState,
    options: struct {
        shape: Shape,
        committed: []const K,
        claim: *const Claim,
        inputs: []const E,
        eq: []const E,
        at_instance: *const AtInstance,
        gamma: E,
    },
    step_point: []E,
) [2]E {
    const shape = options.shape;
    const n = shape.n();
    assert(step_point.len == shape.n_log);
    assert(options.eq.len == n);
    const mark = arena.mark();
    defer arena.release(mark);

    const input_sums = arena.push([1]E, n);
    step_sums(1, pool, arena, shape, options.committed, .{options.inputs}, input_sums);
    const pack_eq = arena.push(E, n / pack);
    multilinear.eq_table(pool, arena, options.claim.point[0..shape.pack_vars()], pack_eq);
    return step_sumcheck(pool, arena, state, .{
        .n = n,
        .mu = &options.claim.mu,
        .pack_eq = pack_eq,
        .eq = options.eq,
        .input_sums = input_sums,
        .instance_sums = options.at_instance.sums,
        .gamma = options.gamma,
    }, step_point);
}

/// The sumcheck over the step of the `n` rows `[a_0, a_1, b_0, b_1]`, binding
/// `sum a_0 b_0 + a_1 b_1` from the low variable up. Returns the `a` of the one row left and
/// writes the point.
fn step_sumcheck(
    pool: *Pool,
    arena: *Arena,
    state: *ProverState,
    options: struct {
        n: u64,
        mu: *const [pack]E,
        pack_eq: []const E,
        eq: []const E,
        input_sums: []const [1]E,
        instance_sums: []const [2]E,
        gamma: E,
    },
    point: []E,
) [2]E {
    const n = options.n;
    assert(n >= 2);
    assert(@as(u64, 1) << @intCast(point.len) == n);
    const mark = arena.mark();
    defer arena.release(mark);
    var src: [][4]E = arena.push([4]E, n);
    var dst: [][4]E = arena.push([4]E, n / 2);
    const worker_sums = arena.push([2]EUnreduced, pool.worker_count);

    var sums = init_step_rows(pool, .{
        .mu = options.mu,
        .pack_eq = options.pack_eq,
        .eq = options.eq,
        .input_sums = options.input_sums,
        .instance_sums = options.instance_sums,
        .gamma = options.gamma,
        .out = src,
        .worker_sums = worker_sums,
    });
    var len = n;
    for (point) |*coord| {
        // The linear coefficient follows from the claim and is not sent.
        state.add_round_poly(&.{ sums[0], E.zero, sums[1] }, false);
        const challenge = state.sample();
        coord.* = challenge;
        len /= 2;
        sums = fold_step_rows(pool, src[0 .. 2 * len], dst[0..len], challenge, worker_sums);
        std.mem.swap([][4]E, &src, &dst);
    }
    assert(len == 1);
    return .{ src[0][0], src[0][1] };
}

fn init_step_rows(pool: *Pool, options: struct {
    mu: *const [pack]E,
    pack_eq: []const E,
    eq: []const E,
    input_sums: []const [1]E,
    instance_sums: []const [2]E,
    gamma: E,
    out: [][4]E,
    worker_sums: [][2]EUnreduced,
}) [2]E {
    assert(options.out.len % 2 == 0);
    assert(options.worker_sums.len == pool.worker_count);
    @memset(options.worker_sums, .{ EUnreduced.zero, EUnreduced.zero });
    const chunks = stdx.div_ceil(options.out.len, row_chunk);
    const job: InitRowsJob = .{
        .mu = options.mu,
        .pack_eq = options.pack_eq,
        .eq = options.eq,
        .input_sums = options.input_sums,
        .instance_sums = options.instance_sums,
        .gamma = options.gamma,
        .out = options.out,
        .worker_sums = options.worker_sums,
    };
    pool.for_each_range(chunks, &job, InitRowsJob.run);
    return reduce_pair_sums(options.worker_sums);
}

const InitRowsJob = struct {
    mu: *const [pack]E,
    pack_eq: []const E,
    eq: []const E,
    input_sums: []const [1]E,
    instance_sums: []const [2]E,
    gamma: E,
    out: [][4]E,
    worker_sums: [][2]EUnreduced,

    inline fn row_at(job: *const InitRowsJob, t: u64) [4]E {
        assert(t < job.eq.len);
        assert(t / pack < job.pack_eq.len);
        const idx: usize = @intCast(t);
        const inst = job.instance_sums[idx];
        return .{
            job.mu[idx % pack].multiply(job.pack_eq[idx / pack]),
            job.eq[idx],
            job.input_sums[idx][0],
            job.gamma.multiply(inst[0].add(job.gamma.multiply(inst[1]))),
        };
    }

    fn run(job: *const InitRowsJob, worker: u32, range: Pool.Range) void {
        assert(worker < job.worker_sums.len);
        assert(job.out.len % 2 == 0);
        var zero = job.worker_sums[worker][0];
        var inf = job.worker_sums[worker][1];
        for (range.start..range.end) |chunk| {
            const first = chunk * row_chunk;
            const end = @min(first + row_chunk, job.out.len);
            var t = first;
            while (t < end) : (t += 2) {
                const a = job.row_at(t);
                const b = job.row_at(t + 1);
                job.out[t] = a;
                job.out[t + 1] = b;
                accumulate_pair(&zero, &inf, a, b);
            }
        }
        job.worker_sums[worker] = .{ zero, inf };
    }
};

fn fold_step_rows(
    pool: *Pool,
    src: []const [4]E,
    dst: [][4]E,
    challenge: E,
    worker_sums: [][2]EUnreduced,
) [2]E {
    assert(src.len == 2 * dst.len);
    assert(worker_sums.len == pool.worker_count);
    @memset(worker_sums, .{ EUnreduced.zero, EUnreduced.zero });
    const chunks = stdx.div_ceil(dst.len, row_chunk);
    const job: FoldRowsJob = .{
        .src = src,
        .dst = dst,
        .challenge = challenge,
        .worker_sums = worker_sums,
    };
    pool.for_each_range(chunks, &job, FoldRowsJob.run);
    return reduce_pair_sums(worker_sums);
}

const FoldRowsJob = struct {
    src: []const [4]E,
    dst: [][4]E,
    challenge: E,
    worker_sums: [][2]EUnreduced,

    inline fn fold_one(job: *const FoldRowsJob, j: u64) [4]E {
        const idx: usize = @intCast(j);
        assert(2 * idx + 1 < job.src.len);
        assert(idx < job.dst.len);
        const low = job.src[2 * idx];
        const high = job.src[2 * idx + 1];
        var out: [4]E = undefined;
        for (&out, low, high) |*slot, a, b| {
            slot.* = multilinear.interp(.{ .low = a, .high = b, .at = job.challenge });
        }
        return out;
    }

    fn run(job: *const FoldRowsJob, worker: u32, range: Pool.Range) void {
        assert(worker < job.worker_sums.len);
        assert(job.src.len == 2 * job.dst.len);
        var zero = job.worker_sums[worker][0];
        var inf = job.worker_sums[worker][1];
        for (range.start..range.end) |chunk| {
            const first = chunk * row_chunk;
            const end = @min(first + row_chunk, job.dst.len);
            var j = first;
            while (j + 1 < end) : (j += 2) {
                const a = job.fold_one(j);
                const b = job.fold_one(j + 1);
                job.dst[j] = a;
                job.dst[j + 1] = b;
                accumulate_pair(&zero, &inf, a, b);
            }
            if (j < end) job.dst[j] = job.fold_one(j);
        }
        job.worker_sums[worker] = .{ zero, inf };
    }
};

inline fn accumulate_pair(zero: *EUnreduced, inf: *EUnreduced, a: [4]E, b: [4]E) void {
    assert(a.len == 4);
    assert(b.len == 4);
    const d0 = a[0].add(b[0]);
    const d1 = a[1].add(b[1]);
    const d2 = a[2].add(b[2]);
    const d3 = a[3].add(b[3]);
    zero.* = zero.add(&EUnreduced.multiply(a[0], a[2])).add(&EUnreduced.multiply(a[1], a[3]));
    inf.* = inf.add(&EUnreduced.multiply(d0, d2)).add(&EUnreduced.multiply(d1, d3));
}

fn reduce_pair_sums(worker_sums: []const [2]EUnreduced) [2]E {
    assert(worker_sums.len >= 1);
    assert(worker_sums.len <= Pool.workers_max);
    var zero = EUnreduced.zero;
    var inf = EUnreduced.zero;
    for (worker_sums) |*pair| {
        zero = zero.add(&pair[0]);
        inf = inf.add(&pair[1]);
    }
    return .{ zero.reduce(), inf.reduce() };
}

/// The sumcheck over the slot of `sum a b`, `a` and `b` of 64 entries a slot: binds the slot's
/// variables from the low one up, folding `a` and `b` in place.
fn slot_sumcheck(state: *ProverState, a: []E, b: []E, point: []E) void {
    assert(a.len == b.len);
    assert(a.len == (@as(u64, word_bits) << @intCast(point.len)));
    var len = a.len;
    for (point) |*coord| {
        var zero = EUnreduced.zero;
        var inf = EUnreduced.zero;
        const pairs = len / (2 * word_bits);
        for (0..pairs) |p| {
            const a0 = a[2 * p * word_bits ..][0..word_bits];
            const a1 = a[(2 * p + 1) * word_bits ..][0..word_bits];
            const b0 = b[2 * p * word_bits ..][0..word_bits];
            const b1 = b[(2 * p + 1) * word_bits ..][0..word_bits];
            for (0..word_bits) |z| {
                zero = zero.add(&EUnreduced.multiply(a0[z], b0[z]));
                inf = inf.add(&EUnreduced.multiply(a0[z].add(a1[z]), b0[z].add(b1[z])));
            }
        }
        state.add_round_poly(&.{ zero.reduce(), E.zero, inf.reduce() }, false);
        const challenge = state.sample();
        coord.* = challenge;
        for (0..pairs) |p| {
            for (0..word_bits) |z| {
                a[p * word_bits + z] = multilinear.interp(.{
                    .low = a[2 * p * word_bits + z],
                    .high = a[(2 * p + 1) * word_bits + z],
                    .at = challenge,
                });
                b[p * word_bits + z] = multilinear.interp(.{
                    .low = b[2 * p * word_bits + z],
                    .high = b[(2 * p + 1) * word_bits + z],
                    .at = challenge,
                });
            }
        }
        len /= 2;
    }
    assert(len == word_bits);
}

/// Every slot of the committed block as its 64 bit slices at a step point: entry `64 * slot + z`
/// is `sum_step eq(point, step) bit z of committed[slot * n + step]`.
fn slot_slices(
    pool: *Pool,
    arena: *Arena,
    shape: Shape,
    committed: []const K,
    point: []const E,
    target: []E,
) void {
    const n = shape.n();
    const slot_count = @as(u64, 1) << @intCast(shape.slot_log());
    assert(point.len == shape.n_log);
    assert(target.len == word_bits * slot_count);
    const mark = arena.mark();
    defer arena.release(mark);

    var low_eq: [chunk_steps]E = undefined;
    multilinear.eq_table_serial(point[0..chunk_vars], &low_eq);
    const fold_tables = arena.push(pcs_fold.Nibbles, 3 * chunk_steps);
    pcs_fold.nibble_tables(&low_eq, fold_tables);
    const high_eq = arena.push(E, n >> chunk_vars);
    multilinear.eq_table(pool, arena, point[chunk_vars..], high_eq);

    const job: SlotSlicesJob = .{
        .n = n,
        .words = @ptrCast(committed),
        .tables = fold_tables,
        .high_eq = high_eq,
        .target = target,
    };
    pool.for_each_range(slot_count, &job, SlotSlicesJob.run);
}

const SlotSlicesJob = struct {
    n: u64,
    words: []const u64,
    tables: []const pcs_fold.Nibbles,
    high_eq: []const E,
    target: []E,

    fn run(job: *const SlotSlicesJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end * job.n <= job.words.len);
        var cols: [chunk_steps / 8]pcs_fold.Column = undefined;
        var sums: [block_rows]E = undefined;
        const groups = word_bits / lanes.width;
        for (range.start..range.end) |slot| {
            var acc: [groups]lanes.Acc8 = @splat(lanes.Acc8.zero);
            for (job.high_eq, 0..) |weight, chunk| {
                const base = @as(u64, slot) * job.n + (@as(u64, chunk) << chunk_vars);
                const steps = job.words[@intCast(base)..][0..chunk_steps];
                for (&cols, 0..) |*col, g| {
                    col.* = std.mem.toBytes(lanes.transpose_bits(steps[8 * g ..][0..8]));
                }
                pcs_fold.fold_columns(job.tables, &cols, &sums);
                const w8 = lanes.E8.splat(weight);
                for (&acc, 0..) |*slot_acc, g| {
                    const s8 = lanes.E8.load(sums[g * lanes.width ..][0..lanes.width]);
                    slot_acc.* = slot_acc.add(&w8.multiply_unreduced(&s8));
                }
            }
            const out = job.target[slot * word_bits ..][0..word_bits];
            for (&acc, 0..) |*slot_acc, g| {
                slot_acc.reduce().store(out[g * lanes.width ..][0..lanes.width]);
            }
        }
    }
};

/// The most `step_sums` pushes on the arena.
pub fn step_sums_arena_bytes() u64 {
    const result = plan.arena_bytes(SlotGroup, groups_max) +
        plan.arena_bytes(pcs_fold.Nibbles, batch_tables_max);
    assert(result > 0);
    assert(result % Arena.alignment_bytes == 0);
    return result;
}

/// The most `AtInstance.value` pushes on the arena.
pub fn value_arena_bytes(worker_count: u32) u64 {
    assert(worker_count >= 1);
    const result = plan.arena_bytes(EUnreduced, worker_count);
    assert(result >= worker_count * @sizeOf(EUnreduced));
    return result;
}

/// The most `open` pushes on the arena.
pub fn arena_bytes(shape: Shape, worker_count: u32) u64 {
    const n = shape.n();
    const slot_count = @as(u64, 1) << @intCast(shape.slot_log());
    const inputs = plan.arena_bytes(E, word_bits * slot_count);
    const step_sc = plan.arena_bytes([4]E, n) + plan.arena_bytes([4]E, n / 2) +
        plan.arena_bytes([2]EUnreduced, worker_count);
    const step_phase = plan.arena_bytes([1]E, n) +
        @max(
            step_sums_arena_bytes(),
            plan.eq_arena_bytes(shape.pack_vars()),
            plan.arena_bytes(E, n / pack) + step_sc,
        );
    const slices_scratch = plan.arena_bytes(pcs_fold.Nibbles, 3 * chunk_steps) +
        plan.eq_arena_bytes(shape.n_log - chunk_vars);
    const slot_phase = plan.arena_bytes(E, word_bits * slot_count) +
        @max(slices_scratch, plan.arena_bytes(E, word_bits * slot_count));
    const result = inputs + @max(step_phase, slot_phase);
    assert(result > inputs);
    assert(worker_count >= 1);
    return result;
}
