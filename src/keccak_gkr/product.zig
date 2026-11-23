//! Step 1, the product polynomial: the coefficients of
//!
//!     U = sum over packs y, segments m and positions j of
//!             eq(point, (y, m)) * weights[j] * chi(y, j)
//!     chi(y, j) = ones * (u[j] + u[j + 2]) + u[j + 1] * u[j + 2]
//!
//! on pack `y`'s embeddings, the unprojected chi. Nothing knows yet where `U` will be evaluated,
//! so each product meets its weight bit by bit. The position weights are the same in every
//! block, so a block's sum over positions is taken bit by bit, by digit buckets
//! (`src/kernels/keccak_gkr_product.zig`), and only that sum meets the block's weight, as field
//! elements. The packs' weights come last.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/prover.rs` (`Layer::pack_products`,
//! `Layer::pack_products_buckets`), the arm that runs without GFNI.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const kernel = @import("../kernels/keccak_gkr_product.zig");
const kernels_field = @import("../kernels/field.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const plan = @import("keccak_gkr.zig");
const kernels = @import("kernels.zig");
const protocol = @import("protocol.zig");
const witness = @import("witness.zig");
const Layer = @import("layer.zig").Layer;
const assert = stdx.assert;
const E = field.E;
const Claim = protocol.Claim;
const Part = kernel.Part;
const Wide = kernel.Wide;

const bits = verifier_keccak.bits;
const product_bits = verifier_keccak.product_bits;
const packs = kernels.packs;
const packs_log = kernels.packs_log;
const payload_bits = kernel.payload_bits;

comptime {
    assert(kernel.bits == bits);
    assert(kernel.block_len == witness.block_len);
    assert(payload_bits == 48 * packs);
    assert(product_bits <= 48);
}

/// `U` into `total`, and the 32 packs' parts of it before their weights `eq(point[..5], pack)`,
/// which the skip's binary points read, into `per_pack`.
pub fn polynomial(pool: *Pool, arena: *Arena, options: struct {
    layer: *const Layer,
    claim: *const Claim,
}, target: struct {
    total: *[product_bits]E,
    per_pack: [][product_bits]E,
}) void {
    const layer = options.layer;
    const claim = options.claim;
    assert(target.per_pack.len == packs);
    assert(claim.point_count >= packs_log);
    const mark = arena.mark();
    defer arena.release(mark);

    // Only the written blocks are summed by buckets.
    const groups = &arena.push(kernel.Groups, 1)[0];
    if (layer.written() > 0) kernel.groups_init(groups, &claim.weights);
    const high = claim.point_slice()[packs_log..];
    const eq = arena.push(E, @as(u64, 1) << @intCast(high.len));
    multilinear.eq_table(pool, arena, high, eq);
    const tasks = arena.push(E, layer.n_tasks());
    layer.task_weights(eq, tasks);

    const workers: u64 = pool.worker_count;
    const job: Job = .{
        .layer = layer,
        .weights = &claim.weights,
        .groups = groups,
        .tasks = tasks,
        .payloads = arena.push(Part, workers * bits),
        .rows = arena.push(Part, workers * 128),
        .sums = arena.push(Wide, workers * payload_bits),
    };
    @memset(job.sums, kernel.wide_zero);
    pool.for_each_range(layer.n_tasks(), &job, Job.run);
    reduce_sums(job.sums, pool.worker_count, target.per_pack);
    var pack_weights: [packs]E = undefined;
    multilinear.eq_table_serial(claim.point[0..packs_log], &pack_weights);
    for (target.total, 0..) |*coefficient, c| {
        var sum = E.zero;
        for (pack_weights, target.per_pack) |weight, *coefficients| {
            sum = sum.add(weight.multiply(coefficients[c]));
        }
        coefficient.* = sum;
    }
}

/// Each worker's sums, added and reduced: a sum in E is an XOR, so the split does not matter.
/// Pack `q`'s coefficient `c` is sum `48 q + c`.
fn reduce_sums(sums: []Wide, worker_count: u32, per_pack: [][product_bits]E) void {
    assert(sums.len == @as(u64, worker_count) * payload_bits);
    assert(per_pack.len == packs);
    const first = sums[0..payload_bits];
    for (1..worker_count) |worker| {
        for (first, sums[worker * payload_bits ..][0..payload_bits]) |*sum, other| {
            sum.* = .{ sum[0] ^ other[0], sum[1] ^ other[1] };
        }
    }
    for (per_pack, 0..) |*coefficients, q| {
        for (coefficients, first[48 * q ..][0..product_bits]) |*coefficient, sum| {
            const reduced = kernels_field.reduce_e(sum);
            coefficient.* = .{ .c0 = reduced[0], .c1 = reduced[1] };
        }
    }
}

/// The most `polynomial` pushes on the arena: the buckets, the blocks' `eq` table, the tasks'
/// weights, and each worker's payloads, rows and sums.
pub fn arena_bytes(shape: witness.Shape, worker_count: u32) u64 {
    const workers: u64 = worker_count;
    const tasks = @as(u64, shape.segments()) * shape.n_blocks();
    const scratch = plan.arena_bytes(Part, workers * bits) +
        plan.arena_bytes(Part, workers * 128) + plan.arena_bytes(Wide, workers * payload_bits);
    const result = plan.arena_bytes(kernel.Groups, 1) +
        plan.eq_arena_bytes(shape.pack_vars() + shape.segment_log() - packs_log) +
        plan.arena_bytes(E, tasks) + scratch;
    assert(result > scratch);
    assert(tasks >= 1);
    return result;
}

/// The product pass on the pool: task `t` is the layer's task `t`, each worker summing into its
/// own sums.
const Job = struct {
    layer: *const Layer,
    weights: *const [bits]E,
    groups: *const kernel.Groups,
    tasks: []const E,
    /// Per worker: a block's payloads and rows, and the sums so far.
    payloads: []Part,
    rows: []Part,
    sums: []Wide,

    fn run(job: *const Job, worker: u32, range: Pool.Range) void {
        assert(range.end <= job.tasks.len);
        assert((@as(u64, worker) + 1) * payload_bits <= job.sums.len);
        const payloads = job.payloads[worker * bits ..][0..bits];
        const rows = job.rows[worker * 128 ..][0..128];
        const sums = job.sums[worker * payload_bits ..][0..payload_bits];
        const held = job.layer.witness.held();
        for (range.start..range.end) |task| {
            const block = job.layer.task(task);
            // The padding block's packs are all equal, and its positions take one of eight
            // products.
            if (task % held == job.layer.written()) {
                kernel.add_padding(block, job.weights, job.tasks[task], sums);
                continue;
            }
            kernel.block_payloads(block, payloads);
            kernel.add_rows(job.groups, payloads, rows);
            kernel.add_weighted(rows, job.tasks[task], sums);
        }
    }
};
