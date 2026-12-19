//! The `KECCAK` glue to the Keccak reduction (`src/keccak_gkr/`, Annex C), over the one
//! commitment.
//!
//! The committed column `q_keccak` holds every step's input lanes and its state every `depth`
//! rounds before the output, a slot per lane and a word per step; the output is not committed.
//! The reduction proves the rounds between and leaves one ring-switched opening of `q_keccak`.
//!
//! Upstream: `crates/prover/lean_vm_core/src/keccak.rs` (`Reduction::prove`), and
//! `Opening::into_pcs_claims` of `crates/prover/keccak_gkr/src/open.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak_gkr = @import("../keccak_gkr/keccak_gkr.zig");
const vm_keccak = @import("../vm/keccak.zig");
const pcs = @import("../pcs/pcs.zig");
const eq = @import("eq.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;

/// The reduction's shape for a run's `KECCAK` steps.
pub fn shape_of(reduction: vm_keccak.Reduction) keccak_gkr.Shape {
    const shape = keccak_gkr.Shape.init(reduction.steps, vm_keccak.depth);
    // The KECCAK table is the reduction's batch.
    assert(shape.n_log == reduction.log_steps);
    assert(shape.slot_log() == vm_keccak.slot_log);
    return shape;
}

/// Rebuild the reduction's witness from `q_keccak`, the whole committed column, and run the
/// reduction, into `opening`. The witness's blocks go on the arena and are released before this
/// returns. Upstream: `Reduction::prove`.
pub fn prove(
    context: *const pcs.Context,
    reduction: vm_keccak.Reduction,
    q_keccak: []const K,
    output: *const keccak_gkr.OutputClaim,
    opening: *keccak_gkr.Opening,
) void {
    const shape = shape_of(reduction);
    assert(q_keccak.len == @as(u64, 1) << @intCast(shape.stack_log()));
    assert(output.instance.len == shape.n_log);
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const blocks = arena.push(u64, keccak_gkr.Witness.blocks_words(shape, reduction.steps));
    var witness: keccak_gkr.Witness = undefined;
    witness.from_committed(context.pool, arena, .{
        .shape = shape,
        .instances = reduction.steps,
        .committed = q_keccak,
        .blocks = blocks,
    });
    keccak_gkr.prove(&witness, context.pool, arena, context.state, .{
        .committed = q_keccak,
        .output = output,
    }, opening);
}

/// The bytes `prove` pushes on the arena: the witness's blocks, then the more of what rebuilding
/// it and running the reduction push.
pub fn arena_bytes(reduction: vm_keccak.Reduction, worker_count: u32) u64 {
    assert(worker_count >= 1);
    const shape = shape_of(reduction);
    const blocks = eq.bytes_of(u64, keccak_gkr.Witness.blocks_words(shape, reduction.steps));
    const build = keccak_gkr.Witness.arena_bytes(worker_count);
    const run = keccak_gkr.prove_arena_bytes(shape, worker_count);
    const result = blocks + @max(build, run);
    assert(result > blocks);
    return result;
}

/// The opening as a ring-switched claim on `q_keccak`, placed at `offset` of the stack. `points`
/// holds the ring's one point and lives as long as the claim. Upstream: `Opening::into_pcs_claims`.
pub fn into_pcs_claims(
    opening: *const keccak_gkr.Opening,
    offset: u64,
    points: *[1][]const E,
) pcs.RingSwitchOpen {
    points[0] = opening.point_slice();
    const ring: pcs.RingSwitchOpen = .{ .offset = offset, .points = points };
    assert(ring.points.len == 1);
    assert(offset % (@as(u64, 1) << @intCast(points[0].len)) == 0);
    return ring;
}

test "prover: the opening becomes the ring claim at q_keccak's offset" {
    var opening: keccak_gkr.Opening = undefined;
    opening.point_count = 15;
    for (&opening.point, 0..) |*coord, i| coord.* = .{ .c0 = i, .c1 = 0, .c2 = 0 };
    var points: [1][]const E = undefined;
    const ring = into_pcs_claims(&opening, 1 << 15, &points);
    try std.testing.expectEqual(1 << 15, ring.offset);
    try std.testing.expectEqual(15, ring.qkeccak_vars());
    try std.testing.expect(ring.points[0][3].equal(.{ .c0 = 3, .c1 = 0, .c2 = 0 }));
}
