//! The bus: its three trees' leaves, their grand products by GKR, and the leaf claims that GKR
//! ends on, split into what the verifier can check.
//!
//! A tree's leaves are a stack of blocks, one per flush of each table and one per boundary set:
//! block `b` holds the fingerprints `beta + sum_x alpha_x sigma_x(z)` of its rows' tuples, the
//! identity on its padding rows. The push and pull trees have one product (the bus balances), the
//! count tree the product of every access count (each nonzero). The batched GKR (`gkr.zig`) leaves
//! one claim per tree at one point `zeta`, which splits by block: a boundary block's share is a
//! combination of public columns and of committed columns at `zeta`, whose values are sent; a
//! table's blocks become one degree-two `Form` over its columns, which the table sumcheck proves
//! (`constraints.zig`).
//!
//! The leaves are built a chunk of rows at a time, the blocks of one height and row count
//! together (a table's push, pull and count blocks, which read the same columns), so a column is
//! read once however many blocks flush it, and each chunk's products of four and of sixteen, the
//! GKR's next two levels, are formed while the chunk is in cache. A pull block, laid out as its
//! push block and differing from it in a coordinate or two, is filled onto the push block's
//! leaves as their difference when that has fewer terms. A table's padding rows are runs of
//! identity leaves, which the GKR skips.
//!
//! Memory: the leaves and the two levels above them go on the arena, with the GKR's levels above
//! them, and are released before the decomposition. What the bus hands on goes into a `BusProof`
//! the caller owns.
//!
//! Upstream: `crates/prover/lean_vm_core/src/leaf.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const primitives = @import("../primitives/primitives.zig");
const primitives_field = @import("../primitives/field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const lanes = @import("../primitives/lanes.zig");
const verifier_layout = @import("../verifier/layout.zig");
const verifier_multilinear = @import("../verifier/multilinear.zig");
const vm_layout = @import("../vm/layout.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const pcs = @import("../pcs/pcs.zig");
const eq = @import("eq.zig");
const gkr = @import("gkr.zig");
const streaming = @import("../kernels/prover_stream.zig");
const constraints = @import("constraints.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const K8 = lanes.K8;
const E8 = lanes.E8;
const Acc8 = lanes.Acc8;
const EUnreduced = primitives_field.EUnreduced;
const Block = vm_layout.Block;
const Layout = vm_layout.Layout;
const Form = constraints.Form;
const Leaves = gkr.Leaves;

pub const trees_count = gkr.trees_count;
const tables_count = verifier_layout.tables_count;
const columns_count = verifier_layout.columns_count;
const bus_slots = constants.bus_slots;
const bus_bits = constants.bus_bits;
/// The committed columns the boundary blocks name: the memory's three limbs and its final counts,
/// and the bytecode's final counts.
pub const claims_max = 5;
/// The most terms a block's leaf is a sum of: a flush block's terms, or a boundary block's
/// coordinates.
const formula_terms_max: u32 = @max(verifier_layout.block_terms_max, bus_slots);
/// The most terms a leaf formula holds while a difference of two is formed.
const terms_max = 2 * formula_terms_max;
/// The longest point of the bus: its tree's depth.
const target_point_max = gkr.depth_max;
/// Every block of the three trees.
const blocks_max = 2 * vm_layout.side_blocks_count + vm_layout.count_blocks_count;
/// Rows staged at a time: one block's chunk stays in cache while its products are formed.
/// Upstream: `CHUNK`.
const chunk_rows = 1 << 11;
/// Leaves per task, whatever the group's block count, so that tasks balance. Upstream:
/// `TASK_LEAVES`.
const task_leaves = 1 << 15;
/// Blocks below this height are left to a serial pass, being too small to own whole sixteens.
/// Upstream: `CHUNKED`.
const chunked_kappa_min = 4;
/// Rows of a lane group.
const lane_rows = lanes.width;

comptime {
    assert(chunk_rows % 16 == 0);
    assert(lane_rows == 8);
    assert(gkr.runs_max >= vm_layout.side_blocks_count);
}

/// An evaluation claim on a committed column, settled by the PCS opening. Upstream:
/// `ColumnClaim`.
pub const ColumnClaim = struct { column: u32, point: []const E, value: E };

/// What the bus hands on: the boundary blocks' column claims, the GKR's point `zeta` (the table
/// sumcheck's eq point), and per tree each table's form. What the forms sum to is never sent: the
/// verifier derives each tree's total. Upstream: `BusProof`.
pub const BusProof = struct {
    claims: [claims_max]ColumnClaim,
    claims_count: u32,
    point: [gkr.depth_max]E,
    point_count: u32,
    /// `forms[tree][table]`.
    forms: [trees_count][tables_count]Form,

    pub fn point_slice(proof: *const BusProof) []const E {
        assert(proof.point_count <= gkr.depth_max);
        assert(proof.point_count > 0);
        return proof.point[0..proof.point_count];
    }

    pub fn claims_slice(proof: *const BusProof) []const ColumnClaim {
        assert(proof.claims_count <= claims_max);
        assert(proof.claims_count > 0);
        return proof.claims[0..proof.claims_count];
    }
};

/// What the bus reads: the layout's blocks, every column, and the stacked bytecode, whose columns
/// the bytecode blocks name.
pub const Input = struct {
    layout: *const Layout,
    columns: *const [columns_count][]const K,
    stacked_bytecode: []const u64,

    /// Column `slot` of the stacked bytecode.
    fn public(input: *const Input, slot: u32) []const K {
        assert(slot < bus_slots);
        const length = input.stacked_bytecode.len >> bus_bits;
        assert(length << bus_bits == input.stacked_bytecode.len);
        const words = input.stacked_bytecode[slot * length ..][0..length];
        return primitives.cast_slice(K, words);
    }
};

/// One bus tree: its blocks, where they sit, and its fingerprint weights and `beta`.
const Tree = struct {
    blocks: []const Block,
    offsets: [vm_layout.side_blocks_count]u64,
    /// The log of the tree's own cube, and its leaves up to its last block.
    depth: u32,
    leaves: u64,
    weights: [bus_slots]E,
    beta: E,

    fn init(target: *Tree, blocks: []const Block) void {
        assert(blocks.len >= 1);
        assert(blocks.len <= vm_layout.side_blocks_count);
        var kappas: [vm_layout.side_blocks_count]u32 = undefined;
        for (kappas[0..blocks.len], blocks) |*kappa, *block| kappa.* = block.kappa;
        target.blocks = blocks;
        target.depth = verifier_multilinear.stack_offsets(
            kappas[0..blocks.len],
            target.offsets[0..blocks.len],
        );
        target.leaves = 0;
        for (blocks) |*block| target.leaves += @as(u64, 1) << @intCast(block.kappa);
        assert(target.leaves <= @as(u64, 1) << @intCast(target.depth));
    }
};

/// Prove the bus balances. The stream: the bus grind and the fingerprint `(alpha, beta)`; the
/// batched GKR; the boundary blocks' fresh column values; the bytecode's share. Upstream:
/// `prove_balance`.
pub fn prove_balance(context: *const pcs.Context, input: *const Input, target: *BusProof) void {
    const layout = input.layout;
    var trees: [trees_count]Tree = undefined;
    trees[0].init(&layout.push);
    trees[1].init(&layout.pull);
    trees[2].init(&layout.count);
    const mu = trees[0].depth;
    // Push and pull blocks are paired, so their layouts match, and the count tree is the
    // shortest: its leaves are a prefix of the push tree's depth, at which zeta splits.
    assert(trees[1].depth == mu);
    assert(trees[2].depth <= mu);
    const state = context.state;
    state.samples(&trees[0].weights);
    trees[0].beta = state.sample();
    trees[1].weights = trees[0].weights;
    trees[1].beta = trees[0].beta;
    // The count tree's leaf is the count itself: weight one in slot 0, `beta = 0`.
    trees[2].weights = @splat(E.zero);
    trees[2].weights[0] = E.one;
    trees[2].beta = E.zero;

    target.point_count = mu;
    leaves_and_products(context, input, &trees, target.point[0..mu]);
    target.claims_count = 0;
    for (&target.forms) |*forms| {
        for (forms, verifier_layout.table_widths) |*form, width| form.init(width);
    }
    for (&trees, 0..) |*tree, index| decompose(context, input, tree, .{
        .tree = @intCast(index),
        .target = target,
    });
    bytecode_share(context, input, &trees[0], target.point_slice());
}

/// Every tree's leaves, then their grand products. The leaves die with the GKR.
fn leaves_and_products(
    context: *const pcs.Context,
    input: *const Input,
    trees: *const [trees_count]Tree,
    point: []E,
) void {
    // The count tree's leaves are a prefix of the push tree's depth.
    assert(trees[2].depth <= point.len);
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    var leaves: [trees_count]Leaves = undefined;
    for (&leaves, trees) |*tree_leaves, *tree| {
        tree_leaves.values = arena.push(E, Leaves.capacity(tree.leaves));
        tree_leaves.count = tree.leaves;
        tree_leaves.ones = .none;
    }
    const fours_mark = arena.mark();
    for (&leaves) |*tree_leaves| {
        tree_leaves.fours = arena.push(E, Leaves.capacity(stdx.div_ceil(tree_leaves.count, 4)));
    }
    const sixteens_mark = arena.mark();
    for (&leaves) |*tree_leaves| {
        const count = stdx.div_ceil(tree_leaves.count, 16);
        tree_leaves.sixteens = arena.push(E, Leaves.capacity(count));
    }
    build_leaves(context, input, trees, &leaves);
    _ = gkr.prove_products(context, &leaves, .{
        .fours = fours_mark,
        .sixteens = sixteens_mark,
    }, point);
    assert(point.len == trees[0].depth);
}

/// What a term of a leaf reads at row `z`, in K: a column (the stacked bytecode's too), the
/// product of two, or the index column `g^z`. Upstream: `Source`.
const TermKind = enum { column, product, index };

/// A term of a leaf: its weight times its source at the row. A term of weight one, the count
/// tree's, is the source itself, with no product.
const Term = struct {
    kind: TermKind,
    a: []const K,
    b: []const K,
    weight: E,

    fn same_source(term: *const Term, other: *const Term) bool {
        assert(term.kind != .index or term.a.len == 0);
        assert(other.kind != .index or other.a.len == 0);
        if (term.kind != other.kind) return false;
        return term.a.ptr == other.a.ptr and term.b.ptr == other.b.ptr;
    }
};

/// One block's leaves: `constant + sum_terms weight * term(z)` on its first `rows` rows, the
/// identity past them, at `offset` in its tree. With `onto`, the leaves add onto the previous
/// block's, this formula being their difference. Upstream: `LeafBlock`.
const LeafBlock = struct {
    tree: u32,
    offset: u64,
    kappa: u32,
    rows: u64,
    constant: E,
    terms: [terms_max]Term,
    count: u32,
    onto: bool,

    /// Add a term, summed into the one of the same source, which a zero sum drops. Upstream:
    /// `add_term`.
    fn push(block: *LeafBlock, term: Term) void {
        if (term.kind == .product) assert(term.b.len == term.a.len);
        for (block.terms[0..block.count], 0..) |*slot, index| {
            if (!slot.same_source(&term)) continue;
            slot.weight = slot.weight.add(term.weight);
            if (slot.weight.equal(E.zero)) {
                block.count -= 1;
                block.terms[index] = block.terms[block.count];
            }
            return;
        }
        assert(block.count < terms_max);
        block.terms[block.count] = term;
        block.count += 1;
        assert(block.count <= terms_max);
    }

    /// A boundary block's leaf: its coordinates, each a constant, a column, the index or a
    /// column of the stacked bytecode.
    fn boundary(
        target: *LeafBlock,
        input: *const Input,
        tree: *const Tree,
        block: *const Block,
    ) void {
        assert(block.tuple == .boundary);
        target.constant = tree.beta;
        const coordinates = block.tuple.boundary.slice();
        for (coordinates, tree.weights[0..coordinates.len]) |coordinate, weight| {
            switch (coordinate) {
                .constant => |value| {
                    target.constant = target.constant.add(weight.multiply_k(value));
                },
                .column => |column| target.push(.{
                    .kind = .column,
                    .a = input.columns[column],
                    .b = &.{},
                    .weight = weight,
                }),
                .index => target.push(.{ .kind = .index, .a = &.{}, .b = &.{}, .weight = weight }),
                .public => |slot| target.push(.{
                    .kind = .column,
                    .a = input.public(slot),
                    .b = &.{},
                    .weight = weight,
                }),
            }
        }
        assert(target.count <= coordinates.len);
    }

    /// A table block's leaf: its tuple's terms gathered by monomial, each monomial once.
    fn flush(target: *LeafBlock, input: *const Input, tree: *const Tree, block: *const Block) void {
        assert(block.tuple == .flush);
        const owner = block.tuple.flush.owner;
        assert(owner < tables_count);
        const table = &verifier_layout.tables[owner];
        var weights: [verifier_layout.monomials_max]E = @splat(E.zero);
        const tuple = block.tuple.flush.tuple;
        assert(tuple.len <= bus_slots);
        for (tuple, tree.weights[0..tuple.len]) |coordinate, slot_weight| {
            for (coordinate) |term| {
                const slot = &weights[term.monomial];
                slot.* = slot.add(slot_weight.multiply(term.coefficient));
            }
        }
        const base = verifier_layout.global_column_bases[owner];
        const none = verifier_layout.Monomial.none;
        target.constant = tree.beta;
        for (table.monomials, weights[0..table.monomials.len]) |monomial, weight| {
            if (monomial.a == none) {
                target.constant = target.constant.add(weight);
                continue;
            }
            if (weight.equal(E.zero)) continue;
            const a = input.columns[base + monomial.a];
            const b: []const K = if (monomial.b == none) &.{} else input.columns[base + monomial.b];
            const kind: TermKind = if (monomial.b == none) .column else .product;
            target.push(.{ .kind = kind, .a = a, .b = b, .weight = weight });
        }
    }

    /// `next`'s formula less `previous`'s, for a block of the same shape: shared terms cancel.
    /// Upstream: `LeafBlock::delta`.
    fn difference(target: *LeafBlock, previous: *const LeafBlock, next: *const LeafBlock) void {
        assert(previous.kappa == next.kappa);
        assert(previous.rows == next.rows);
        target.* = next.*;
        target.count = previous.count;
        @memcpy(target.terms[0..previous.count], previous.terms[0..previous.count]);
        target.constant = previous.constant.add(next.constant);
        for (next.terms[0..next.count]) |term| target.push(term);
        target.onto = true;
    }
};

/// Every tree's leaves, and the two levels above them: block `b` row `z` holds
/// `beta + sum_x w_x c_x(z)` for the tree's fingerprint weights `w`. Upstream: `build_leaves`.
fn build_leaves(
    context: *const pcs.Context,
    input: *const Input,
    trees: *const [trees_count]Tree,
    leaves: *[trees_count]Leaves,
) void {
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const blocks = arena.push(LeafBlock, blocks_max);
    var count: u32 = 0;
    for (trees, 0..) |*tree, t| {
        for (tree.blocks, tree.offsets[0..tree.blocks.len]) |*block, offset| {
            const leaf = &blocks[count];
            leaf.* = .{
                .tree = @intCast(t),
                .offset = offset,
                .kappa = block.kappa,
                .rows = block.rows,
                .constant = E.zero,
                .terms = undefined,
                .count = 0,
                .onto = false,
            };
            switch (block.tuple) {
                .boundary => leaf.boundary(input, tree, block),
                .flush => leaf.flush(input, tree, block),
            }
            count += 1;
        }
    }
    // Every tree has a block, and every block is one of the layout's.
    assert(count >= trees_count);
    assert(count <= blocks_max);
    const plan = Plan.push(arena, blocks[0..count]);
    build_chunked(context, &plan, leaves);
    build_small(blocks[0..count], leaves);
    for (leaves, 0..) |*tree_leaves, t| {
        identity_runs(blocks[0..count], @intCast(t), &tree_leaves.ones);
    }
}

/// The chunked blocks grouped by shape, each group in offset order with the blocks it fills onto
/// their predecessor replaced by their differences, and the tasks over the groups' rows. The
/// groups hold the blocks by address: a block's formula is large.
const Plan = struct {
    groups: []const []const *const LeafBlock,
    tasks: []const Task,

    const Task = struct { group: u32, first: u64, rows: u64 };

    fn push(arena: *Arena, blocks: []const LeafBlock) Plan {
        assert(blocks.len <= blocks_max);
        var order: [blocks_max]u32 = undefined;
        var chunked: u32 = 0;
        for (blocks, 0..) |*block, index| {
            if (block.kappa < chunked_kappa_min) continue;
            order[chunked] = @intCast(index);
            chunked += 1;
        }
        std.sort.insertion(u32, order[0..chunked], blocks, block_less);
        const members = arena.push(*const LeafBlock, chunked);
        const differences = arena.push(LeafBlock, chunked);
        const groups = arena.push([]const *const LeafBlock, chunked);
        var groups_count: u32 = 0;
        var differences_count: u32 = 0;
        var start: u32 = 0;
        while (start < chunked) {
            const first = &blocks[order[start]];
            var end = start + 1;
            while (end < chunked and same_shape(&blocks[order[end]], first)) end += 1;
            for (members[start..end], order[start..end]) |*member, index| member.* = &blocks[index];
            differences_count += onto_previous(.{
                .blocks = blocks,
                .order = order[start..end],
                .members = members[start..end],
                .differences = differences[differences_count..],
            });
            groups[groups_count] = members[start..end];
            groups_count += 1;
            start = end;
        }
        assert(differences_count < chunked or chunked == 0);
        return .{
            .groups = groups[0..groups_count],
            .tasks = tasks_of(arena, groups[0..groups_count]),
        };
    }

    /// One task per run of rows of a group: about `task_leaves` leaves each, and at least one
    /// sixteen, or its sixteens would go unwritten.
    fn tasks_of(arena: *Arena, groups: []const []const *const LeafBlock) []const Task {
        var total: u64 = 0;
        for (groups) |group| {
            const height = @as(u64, 1) << @intCast(group[0].kappa);
            total += height / task_rows(group);
        }
        const tasks = arena.push(Task, total);
        assert(tasks.len == total);
        var next: u64 = 0;
        for (groups, 0..) |group, g| {
            const height = @as(u64, 1) << @intCast(group[0].kappa);
            const rows = task_rows(group);
            var first: u64 = 0;
            while (first < height) : (first += rows) {
                tasks[next] = .{ .group = @intCast(g), .first = first, .rows = rows };
                next += 1;
            }
        }
        assert(next == total);
        return tasks;
    }

    fn task_rows(group: []const *const LeafBlock) u64 {
        assert(group.len > 0);
        const height = @as(u64, 1) << @intCast(group[0].kappa);
        const share = std.math.ceilPowerOfTwoAssert(u64, @max(1, task_leaves / group.len));
        const result = std.math.clamp(share, 16, height);
        // A power of two no taller than the block tiles it.
        assert(height % result == 0);
        return result;
    }
};

fn same_shape(a: *const LeafBlock, b: *const LeafBlock) bool {
    assert(a.kappa >= chunked_kappa_min);
    assert(b.kappa >= chunked_kappa_min);
    return a.kappa == b.kappa and a.rows == b.rows;
}

/// By shape, then by offset, then by place in the trees.
fn block_less(blocks: []const LeafBlock, a: u32, b: u32) bool {
    assert(a != b);
    const x = &blocks[a];
    const y = &blocks[b];
    if (x.kappa != y.kappa) return x.kappa > y.kappa;
    if (x.rows != y.rows) return x.rows > y.rows;
    if (x.offset != y.offset) return x.offset < y.offset;
    return a < b;
}

const OntoInput = struct {
    blocks: []const LeafBlock,
    /// A group's blocks, by index into `blocks`, in offset order, and by address.
    order: []const u32,
    members: []*const LeafBlock,
    /// Room for the group's differences.
    differences: []LeafBlock,
};

/// By offset, an interaction's pull block follows its push block, laid out alike, whose formula
/// differs from its own in a coordinate or two: filled onto the push's leaves as their
/// difference, it forms the products they share once. Returns the differences kept.
fn onto_previous(input: OntoInput) u32 {
    assert(input.order.len == input.members.len);
    assert(input.differences.len >= input.order.len - 1);
    var kept: u32 = 0;
    // From the back: each difference reads its predecessor's own formula.
    var index = input.order.len;
    while (index > 1) {
        index -= 1;
        const scratch = &input.differences[kept];
        const next = &input.blocks[input.order[index]];
        scratch.difference(&input.blocks[input.order[index - 1]], next);
        if (scratch.count < next.count) {
            input.members[index] = scratch;
            kept += 1;
        }
    }
    assert(!input.members[0].onto);
    return kept;
}

const ChunkJob = struct {
    plan: *const Plan,
    leaves: *[trees_count]Leaves,
    /// Per worker: a chunk's leaves, its fours and its sixteens.
    stages: []E,

    const stage_elements = chunk_rows + chunk_rows / 4 + chunk_rows / 16;

    fn run(job: *const ChunkJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        const stage = job.stages[@as(u64, worker) * stage_elements ..][0..stage_elements];
        const values = stage[0..chunk_rows];
        const fours = stage[chunk_rows..][0 .. chunk_rows / 4];
        const sixteens = stage[chunk_rows + chunk_rows / 4 ..][0 .. chunk_rows / 16];
        assert(range.end <= job.plan.tasks.len);
        for (job.plan.tasks[@intCast(range.start)..@intCast(range.end)]) |task| {
            const group = job.plan.groups[task.group];
            var z0 = task.first;
            while (z0 < task.first + task.rows) : (z0 += chunk_rows) {
                const length = @min(chunk_rows, task.rows);
                for (group) |block| {
                    job.chunk(block, z0, .{
                        .values = values[0..@intCast(length)],
                        .fours = fours[0..@intCast(length / 4)],
                        .sixteens = sixteens[0..@intCast(length / 16)],
                    });
                }
            }
        }
        streaming.fence();
    }

    /// Rows `z0..` of a block, its products of four and of sixteen, then published. An `onto`
    /// block adds onto the previous block's leaves, still in the stage.
    fn chunk(job: *const ChunkJob, block: *const LeafBlock, z0: u64, stage: Stage) void {
        const length = stage.values.len;
        assert(length % 16 == 0);
        fill(block, z0, stage.values);
        // Past the block's rows every leaf, and so every tuple's product, is the identity.
        const live: u64 = if (block.rows > z0) @min(length, round_up(block.rows - z0, 16)) else 0;
        gkr.products_into(stage.values[0..@intCast(live)], stage.fours[0..@intCast(live / 4)]);
        const fours = stage.fours[0..@intCast(live / 4)];
        gkr.products_into(fours, stage.sixteens[0..@intCast(live / 16)]);
        @memset(stage.fours[@intCast(live / 4)..], E.one);
        @memset(stage.sixteens[@intCast(live / 16)..], E.one);
        const tree = &job.leaves[block.tree];
        const at = block.offset + z0;
        assert(at % 16 == 0);
        // The GKR reads all three levels long after this pass has evicted them.
        streaming.copy(tree.values[@intCast(at)..][0..length], stage.values);
        streaming.copy(tree.fours[@intCast(at / 4)..][0 .. length / 4], stage.fours);
        streaming.copy(tree.sixteens[@intCast(at / 16)..][0 .. length / 16], stage.sixteens);
    }
};

const Stage = struct { values: []E, fours: []E, sixteens: []E };

fn round_up(value: u64, multiple: u64) u64 {
    assert(multiple > 0);
    const result = stdx.div_ceil(value, multiple) * multiple;
    assert(result >= value);
    return result;
}

/// The chunked blocks' leaves and products, in parallel over the plan's tasks.
fn build_chunked(
    context: *const pcs.Context,
    plan: *const Plan,
    leaves: *[trees_count]Leaves,
) void {
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const pool = context.pool;
    const job: ChunkJob = .{
        .plan = plan,
        .leaves = leaves,
        .stages = arena.push(E, @as(u64, pool.worker_count) * ChunkJob.stage_elements),
    };
    assert(job.stages.len == @as(u64, pool.worker_count) * ChunkJob.stage_elements);
    assert(plan.tasks.len >= plan.groups.len);
    if (plan.tasks.len < 2) {
        if (plan.tasks.len > 0) job.run(0, .{ .start = 0, .end = plan.tasks.len });
    } else {
        pool.for_each_range(plan.tasks.len, &job, ChunkJob.run);
    }
}

/// The blocks too small to chunk, in place, and every tuple among them, the last ones padded
/// with the identity. The chunked blocks tile the leaves before them.
fn build_small(blocks: []const LeafBlock, leaves: *[trees_count]Leaves) void {
    for (leaves, 0..) |*tree, t| {
        var tail = tree.count;
        for (blocks) |*block| {
            if (block.tree != t or block.kappa >= chunked_kappa_min) continue;
            const size = @as(u64, 1) << @intCast(block.kappa);
            fill(block, 0, tree.values[@intCast(block.offset)..][0..@intCast(size)]);
            tail = @min(tail, block.offset);
        }
        assert(tail % 16 == 0);
        assert(tail <= tree.count);
        const fours_count = stdx.div_ceil(tree.count, 4);
        const values = tree.values[@intCast(tail)..@intCast(tree.count)];
        padded_products(values, tree.fours[@intCast(tail / 4)..]);
        const fours = tree.fours[@intCast(tail / 4)..@intCast(fours_count)];
        padded_products(fours, tree.sixteens[@intCast(tail / 16)..]);
    }
}

/// `target[i]` the product of `values[4i..4i + 4]`, an incomplete last tuple padded with the
/// identity. Upstream: `padded_products`.
fn padded_products(values: []const E, target: []E) void {
    assert(target.len * 4 >= values.len);
    const full = values.len / 4;
    assert(target.len >= stdx.div_ceil(values.len, 4));
    gkr.products_into(values[0 .. 4 * full], target[0..full]);
    if (4 * full == values.len) return;
    var product = E.one;
    for (values[4 * full ..]) |value| product = product.multiply(value);
    target[full] = product;
}

/// The padding rows of a tree's chunked blocks, by offset.
fn identity_runs(blocks: []const LeafBlock, tree: u32, target: *gkr.Runs) void {
    assert(tree < trees_count);
    var starts: [blocks_max]gkr.Range = undefined;
    var count: u32 = 0;
    for (blocks) |*block| {
        if (block.tree != tree or block.kappa < chunked_kappa_min) continue;
        const size = @as(u64, 1) << @intCast(block.kappa);
        if (block.rows == size) continue;
        starts[count] = .{ .start = block.offset + block.rows, .end = block.offset + size };
        count += 1;
    }
    std.sort.insertion(gkr.Range, starts[0..count], {}, range_less);
    target.* = .none;
    for (starts[0..count]) |range| target.push(range);
    assert(target.count == count);
}

fn range_less(_: void, a: gkr.Range, b: gkr.Range) bool {
    // Blocks are disjoint, and so are their padding rows.
    assert(a.start != b.start);
    return a.start < b.start;
}

/// The leaves of rows `z0..z0 + out.len` of a block, or with `onto` the previous block's there
/// plus this formula's, the identity past its rows: eight rows at a time in the field lanes,
/// every term one lane-wise mixed product, reduced once. Upstream: `LeafBlock::fill`.
fn fill(block: *const LeafBlock, z0: u64, out: []E) void {
    const real: u64 = if (block.rows > z0) @min(block.rows - z0, out.len) else 0;
    assert(real <= out.len);
    assert(block.count <= terms_max);
    @memset(out[@intCast(real)..], E.one);
    const terms = block.terms[0..block.count];
    var has_index = false;
    var is_unit: [terms_max]bool = undefined;
    var weights: [terms_max]E8 = undefined;
    for (terms, 0..) |*term, t| {
        if (term.kind == .index) has_index = true;
        is_unit[t] = term.weight.equal(E.one);
        if (!is_unit[t]) weights[t] = E8.splat(term.weight);
    }
    const constant = E8.splat(block.constant);
    var power = if (has_index) primitives_field.g_pow(z0) else K.one;
    var z: u64 = 0;
    while (z + lane_rows <= real) : (z += lane_rows) {
        var indexes: [lane_rows]K = undefined;
        if (has_index) {
            for (&indexes) |*index| {
                index.* = power;
                power = primitives_field.multiply_by_g(power);
            }
        }
        var sum = Acc8.zero;
        var units = K8.zero;
        for (terms, 0..) |*term, t| {
            const value = term_values(term, z0 + z, &indexes);
            if (is_unit[t]) {
                units = units.add(&value);
            } else {
                sum = sum.add(&weights[t].multiply_k_unreduced(&value));
            }
        }
        var leaves = sum.reduce().add(&E8.from_k(&units)).add(&constant);
        const slot = out[@intCast(z)..][0..lane_rows];
        if (block.onto) leaves = leaves.add(&E8.load(slot));
        leaves.store(slot);
    }
    while (z < real) : (z += 1) {
        const leaf = leaf_at(block, z0 + z, power);
        out[@intCast(z)] = if (block.onto) out[@intCast(z)].add(leaf) else leaf;
        if (has_index) power = primitives_field.multiply_by_g(power);
    }
}

/// A term's source at the eight rows from `z`.
inline fn term_values(term: *const Term, z: u64, indexes: *const [lane_rows]K) K8 {
    assert(term.kind == .index or z + lane_rows <= term.a.len);
    return switch (term.kind) {
        .column => K8.load(term.a[@intCast(z)..][0..lane_rows]),
        .product => K8.load(term.a[@intCast(z)..][0..lane_rows])
            .multiply(&K8.load(term.b[@intCast(z)..][0..lane_rows])),
        .index => K8.from_array(indexes),
    };
}

/// The leaf of row `z`, whose index column value `g^z` is `index`, reduced once.
/// Upstream: `LeafBlock::leaf`.
fn leaf_at(block: *const LeafBlock, z: u64, index: K) E {
    assert(z < block.rows);
    var sum = EUnreduced.zero;
    for (block.terms[0..block.count]) |*term| {
        const value: K = switch (term.kind) {
            .column => term.a[@intCast(z)],
            .product => term.a[@intCast(z)].multiply(term.b[@intCast(z)]),
            .index => index,
        };
        sum = sum.add(&EUnreduced.multiply_k(term.weight, value));
    }
    const result = sum.reduce().add(block.constant);
    assert(block.count <= terms_max);
    return result;
}

const DecomposeTarget = struct { tree: u32, target: *BusProof };

/// Split a tree's leaf claim by block. A table's blocks accumulate into its form; a boundary
/// block's committed columns are claimed at `zeta_{<kappa}`, each value not already claimed sent
/// and recorded, in coordinate order. The rest of the claim is public, and the verifier derives
/// the forms' share from it. Upstream: `decompose`.
fn decompose(
    context: *const pcs.Context,
    input: *const Input,
    tree: *const Tree,
    output: DecomposeTarget,
) void {
    assert(output.tree < trees_count);
    const target = output.target;
    const zeta = target.point_slice();
    assert(tree.depth <= zeta.len);
    for (tree.blocks, tree.offsets[0..tree.blocks.len]) |*block, offset| {
        const placement: verifier_multilinear.Placement = .{
            .variables = block.kappa,
            .index = offset,
        };
        switch (block.tuple) {
            .flush => |flush| {
                const selector = placement.eq_above(zeta);
                const form = &target.forms[output.tree][flush.owner];
                add_to_form(form, flush, .{ .selector = selector, .tree = tree });
            },
            .boundary => |*boundary| boundary_claims(context, input, .{
                .coordinates = boundary.slice(),
                .point = zeta[0..block.kappa],
                .target = target,
            }),
        }
    }
}

/// Add a table block's fingerprint to its table's form, at its selector's weight. Upstream:
/// the owned branch of `decompose`, and `add_to_form`.
fn add_to_form(
    form: *Form,
    flush: vm_layout.Flush,
    weighting: struct { selector: E, tree: *const Tree },
) void {
    assert(flush.owner < tables_count);
    const table = &verifier_layout.tables[flush.owner];
    const none = verifier_layout.Monomial.none;
    const tree = weighting.tree;
    form.constant = form.constant.add(weighting.selector.multiply(tree.beta));
    for (flush.tuple, tree.weights[0..flush.tuple.len]) |coordinate, slot_weight| {
        const weight = weighting.selector.multiply(slot_weight);
        for (coordinate) |term| {
            const monomial = table.monomials[term.monomial];
            const value = weight.multiply(term.coefficient);
            if (monomial.a == none) {
                form.constant = form.constant.add(value);
            } else if (monomial.b == none) {
                form.add_linear(monomial.a, value);
            } else {
                form.add_product(monomial.a, monomial.b, value);
            }
        }
    }
    assert(form.width == table.width());
}

const BoundaryClaims = struct {
    coordinates: []const vm_layout.Coordinate,
    point: []const E,
    target: *BusProof,
};

/// A boundary block's columns not yet claimed at its point, in coordinate order, at that point in
/// one pass: each value sent, and its claim recorded. Push and pull share their point, so a
/// column read by both, or by two blocks of one height, is sent and opened once.
fn boundary_claims(context: *const pcs.Context, input: *const Input, block: BoundaryClaims) void {
    assert(block.coordinates.len <= bus_slots);
    assert(block.point.len <= target_point_max);
    const target = block.target;
    var fresh: [bus_slots]u32 = undefined;
    var fresh_count: u32 = 0;
    for (block.coordinates) |coordinate| {
        const column = switch (coordinate) {
            .column => |column| column,
            else => continue,
        };
        if (known_claim(target, column, block.point.len)) continue;
        if (std.mem.indexOfScalar(u32, fresh[0..fresh_count], column) != null) continue;
        fresh[fresh_count] = column;
        fresh_count += 1;
    }
    if (fresh_count == 0) return;
    var terms: [bus_slots]eq.Term = undefined;
    for (terms[0..fresh_count], fresh[0..fresh_count]) |*term, column| {
        term.* = .{ .a = input.columns[column] };
    }
    var values: [bus_slots]E = undefined;
    const resources: eq.Resources = .{ .pool = context.pool, .arena = context.arena };
    eq.eq_sums(resources, block.point, terms[0..fresh_count], values[0..fresh_count]);
    for (fresh[0..fresh_count], values[0..fresh_count]) |column, value| {
        context.state.add_scalar(value);
        assert(target.claims_count < claims_max);
        target.claims[target.claims_count] = .{
            .column = column,
            .point = block.point,
            .value = value,
        };
        target.claims_count += 1;
    }
}

/// Whether column `column` is already claimed at the point of `variables` coordinates: every
/// point of the bus is a prefix of `zeta`. Upstream: `known_claim`.
fn known_claim(target: *const BusProof, column: u32, variables: u64) bool {
    assert(column < columns_count);
    assert(target.claims_count <= claims_max);
    for (target.claims[0..target.claims_count]) |claim| {
        if (claim.column == column and claim.point.len == variables) return true;
    }
    return false;
}

/// The program's share of a bytecode leaf, `S = sum_x alpha_x P(zeta_lo, x)` over the slots `x`
/// of the stacked bytecode `P`, reduced to one evaluation of `P`. The stream: `S`, a sumcheck of
/// `bus_bits` degree-two rounds over `x`, the low bit bound first, ending at `r`, then
/// `P(zeta_lo, r)`, whose product with `alpha(r)` the verifier checks against the last round.
/// Upstream: `prove_bytecode_share`.
fn bytecode_share(
    context: *const pcs.Context,
    input: *const Input,
    push: *const Tree,
    zeta: []const E,
) void {
    const block = bytecode_block(push.blocks);
    assert(block.kappa <= zeta.len);
    const coordinates = block.tuple.boundary.slice();
    var terms: [bus_slots]eq.Term = undefined;
    var terms_count: u32 = 0;
    for (coordinates) |coordinate| {
        const slot = switch (coordinate) {
            .public => |slot| slot,
            else => continue,
        };
        terms[terms_count] = .{ .a = input.public(slot) };
        terms_count += 1;
    }
    var evaluations: [bus_slots]E = undefined;
    const resources: eq.Resources = .{ .pool = context.pool, .arena = context.arena };
    eq.eq_sums(resources, zeta[0..block.kappa], terms[0..terms_count], evaluations[0..terms_count]);
    var slots: [bus_slots]E = @splat(E.zero);
    var next: u32 = 0;
    for (coordinates, slots[0..coordinates.len]) |coordinate, *slot| {
        if (coordinate != .public) continue;
        slot.* = evaluations[next];
        next += 1;
    }
    assert(next == terms_count);
    var weights = push.weights;
    context.state.add_scalar(primitives_field.dot(&weights, &slots));
    var len: u32 = bus_slots;
    for (0..bus_bits) |_| {
        const pairs = len / 2;
        var c0 = E.zero;
        var c2 = E.zero;
        for (0..pairs) |i| {
            c0 = c0.add(weights[2 * i].multiply(slots[2 * i]));
            const dw = weights[2 * i].add(weights[2 * i + 1]);
            const ds = slots[2 * i].add(slots[2 * i + 1]);
            c2 = c2.add(dw.multiply(ds));
        }
        context.state.add_round_poly(&.{ c0, E.zero, c2 }, false);
        const r = context.state.sample();
        for (0..pairs) |i| {
            weights[i] = multilinear.interp(.{
                .low = weights[2 * i],
                .high = weights[2 * i + 1],
                .at = r,
            });
            slots[i] = multilinear.interp(.{
                .low = slots[2 * i],
                .high = slots[2 * i + 1],
                .at = r,
            });
        }
        len = pairs;
    }
    assert(len == 1);
    context.state.add_scalar(slots[0]);
}

/// The push side's block that seeds the bytecode: the first with a public coordinate.
fn bytecode_block(blocks: []const Block) *const Block {
    assert(blocks.len >= vm_layout.boundary_blocks_count);
    for (blocks) |*block| {
        const boundary = switch (block.tuple) {
            .boundary => |*boundary| boundary,
            .flush => continue,
        };
        for (boundary.slice()) |coordinate| {
            if (coordinate != .public) continue;
            // The bytecode's tuple fills every slot.
            assert(boundary.count == bus_slots);
            return block;
        }
    }
    unreachable;
}

/// The bytes `prove_balance` pushes on the arena: the leaves and the two levels above them, then
/// the larger of the builder's plan and stages and the GKR above them, then the decomposition's
/// sums.
pub fn arena_bytes(layout: *const Layout, worker_count: u32) u64 {
    var trees: [trees_count]Tree = undefined;
    trees[0].init(&layout.push);
    trees[1].init(&layout.pull);
    trees[2].init(&layout.count);
    var leaves: [trees_count]u64 = undefined;
    var leaves_bytes: u64 = 0;
    for (&leaves, &trees) |*count, *tree| {
        count.* = tree.leaves;
        leaves_bytes += eq.bytes_of(E, Leaves.capacity(tree.leaves));
        leaves_bytes += eq.bytes_of(E, Leaves.capacity(stdx.div_ceil(tree.leaves, 4)));
        leaves_bytes += eq.bytes_of(E, Leaves.capacity(stdx.div_ceil(tree.leaves, 16)));
    }
    const mu = trees[0].depth;
    // The plan: the blocks and their differences, the groups' members and the groups, and a tight
    // bound on the task count (each chunked block adds at most `2 * ceil(2^kappa / task_leaves)`
    // tasks once grouped).
    var tasks: u64 = 0;
    for (&trees) |*tree| {
        for (tree.blocks) |*block| {
            if (block.kappa < chunked_kappa_min) continue;
            tasks += 2 * stdx.div_ceil(@as(u64, 1) << @intCast(block.kappa), task_leaves);
        }
    }
    const plan = 2 * eq.bytes_of(LeafBlock, blocks_max) +
        eq.bytes_of(*const LeafBlock, blocks_max) +
        eq.bytes_of([]const *const LeafBlock, blocks_max) + eq.bytes_of(Plan.Task, tasks);
    const stages = eq.bytes_of(E, @as(u64, worker_count) * ChunkJob.stage_elements);
    const build = leaves_bytes + plan + stages;
    const products = @max(build, gkr.arena_bytes(leaves, mu));
    const sums = eq.eq_sums_arena_bytes(mu, bus_slots, worker_count);
    const result = @max(products, sums);
    assert(result >= leaves_bytes);
    assert(mu <= gkr.depth_max);
    return result;
}

test "prover: the built leaves are their definition, every block at its offset" {
    // Upstream: `built_leaves_match_the_definition`, over the blocks of a run's layout.
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 3 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 27 });
    defer arena.deinit();
    const layout = &arena.push(Layout, 1)[0];
    vm_layout.layout_of(layout, .{
        .log_bytecode = 5,
        .log_mem = 7,
        .rows = .{ 5, 3, 9, 2, 7, 600 },
    });
    var state: u64 = 0x9E37_79B9_7F4A_7C15;
    var columns: [columns_count][]const K = undefined;
    const keccak_rows = @as(u64, 1) << @intCast(layout.taus[verifier_layout.op_keccak]);
    for (&columns, &layout.placements) |*column, *placement| {
        const placed = @as(u64, 1) << @intCast(placement.n_vars & 63);
        const length = if (placement.is_virtual()) keccak_rows else placed;
        const words = arena.push(K, length);
        for (words) |*word| word.* = .{ .word = test_word(&state) };
        column.* = words;
    }
    const stacked = arena.push(u64, @as(u64, bus_slots) << 5);
    for (stacked) |*word| word.* = test_word(&state);
    const input: Input = .{ .layout = layout, .columns = &columns, .stacked_bytecode = stacked };
    var trees: [trees_count]Tree = undefined;
    trees[0].init(&layout.push);
    trees[1].init(&layout.pull);
    trees[2].init(&layout.count);
    for (&trees, 0..) |*tree, index| {
        for (&tree.weights) |*weight| {
            weight.* = .{
                .c0 = test_word(&state),
                .c1 = test_word(&state),
                .c2 = test_word(&state),
            };
        }
        tree.beta = if (index == 2) E.zero else .{ .c0 = 27, .c1 = 18, .c2 = 9 };
    }
    trees[1].weights = trees[0].weights;
    trees[2].weights = @splat(E.zero);
    trees[2].weights[0] = E.one;
    var state_proof: ProverStateForTest = undefined;
    _ = &state_proof;
    const context: pcs.Context = .{ .state = undefined, .pool = &pool, .arena = &arena };
    var leaves: [trees_count]Leaves = undefined;
    for (&leaves, &trees) |*tree_leaves, *tree| {
        tree_leaves.values = arena.push(E, Leaves.capacity(tree.leaves));
        tree_leaves.count = tree.leaves;
        tree_leaves.fours = arena.push(E, Leaves.capacity(stdx.div_ceil(tree.leaves, 4)));
        tree_leaves.sixteens = arena.push(E, Leaves.capacity(stdx.div_ceil(tree.leaves, 16)));
    }
    build_leaves(&context, &input, &trees, &leaves);
    for (&trees, &leaves) |*tree, *tree_leaves| {
        try test_tree_leaves(&input, tree, tree_leaves);
    }
    arena.release(.{ .used = 0 });
}

const ProverStateForTest = u8;

/// One tree's leaves and products against their definitions, its runs all identity leaves.
fn test_tree_leaves(input: *const Input, tree: *const Tree, leaves: *const Leaves) !void {
    assert(leaves.count == tree.leaves);
    assert(leaves.values.len >= leaves.count);
    for (tree.blocks, tree.offsets[0..tree.blocks.len]) |*block, offset| {
        for (0..@as(u64, 1) << @intCast(block.kappa)) |z| {
            const want = if (z < block.rows) naive_leaf(input, tree, block, z) else E.one;
            try std.testing.expect(leaves.values[offset + z].equal(want));
        }
    }
    for (0..stdx.div_ceil(leaves.count, 4)) |row| {
        var product = E.one;
        for (4 * row..@min(4 * row + 4, leaves.count)) |i| {
            product = product.multiply(leaves.values[i]);
        }
        try std.testing.expect(leaves.fours[row].equal(product));
    }
    const fours = stdx.div_ceil(leaves.count, 4);
    for (0..stdx.div_ceil(fours, 4)) |row| {
        var product = E.one;
        for (4 * row..@min(4 * row + 4, fours)) |i| product = product.multiply(leaves.fours[i]);
        try std.testing.expect(leaves.sixteens[row].equal(product));
    }
    for (leaves.ones.slice()) |range| {
        for (range.start..range.end) |i| try std.testing.expect(leaves.values[i].equal(E.one));
    }
}

/// A leaf by its definition: `beta + sum_x weight_x * coordinate_x(z)`.
fn naive_leaf(input: *const Input, tree: *const Tree, block: *const Block, z: u64) E {
    assert(z < block.rows);
    var leaf = tree.beta;
    switch (block.tuple) {
        .boundary => |*boundary| {
            const weights = tree.weights[0..boundary.count];
            for (boundary.slice(), weights) |coordinate, weight| {
                const value: K = switch (coordinate) {
                    .constant => |constant| constant,
                    .column => |column| input.columns[column][z],
                    .index => primitives_field.g_pow(z),
                    .public => |slot| input.public(slot)[z],
                };
                leaf = leaf.add(weight.multiply_k(value));
            }
        },
        .flush => |flush| {
            const table = &verifier_layout.tables[flush.owner];
            const base = verifier_layout.global_column_bases[flush.owner];
            const none = verifier_layout.Monomial.none;
            for (flush.tuple, tree.weights[0..flush.tuple.len]) |coordinate, weight| {
                for (coordinate) |term| {
                    const monomial = table.monomials[term.monomial];
                    var value = term.coefficient;
                    for ([2]u8{ monomial.a, monomial.b }) |local| {
                        if (local == none) continue;
                        value = value.multiply_k(input.columns[base + local][z]);
                    }
                    leaf = leaf.add(weight.multiply(value));
                }
            }
        },
    }
    assert(z < @as(u64, 1) << @intCast(block.kappa));
    return leaf;
}

fn test_word(state: *u64) u64 {
    assert(state.* != 0);
    state.* ^= state.* << 13;
    state.* ^= state.* >> 7;
    state.* ^= state.* << 17;
    return state.*;
}
