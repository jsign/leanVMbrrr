//! The polynomial commitment (Annex B): the additive NTT, Merkle trees, ring switching and the
//! stacked WHIR opening, after the experimental prover's algorithms. A stack of K words, each
//! packing 64 witness bits, is committed and opened over E.
//!
//! The crates above the commitment use `commit`, `open`, `Committed`, `StackClaim`,
//! `RingSwitchOpen`, the NTT and the Merkle helpers. A prover function here takes its transcript,
//! its pool and its arena in a `Context`.
//!
//! Upstream: `crates/experimental_prover/pcs/src/lib.rs`, and the stable tree's
//! `crates/stable_prover/pcs/src/lib.rs`. Its `collect_chunks`, which fills a vector
//! `N` values per pool task, is `Pool.for_each_range` over memory the caller pushed: each
//! function here writes its chunks into its target directly.

const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const assert = stdx.assert;

pub const merkle = @import("merkle.zig");
pub const oracle = @import("oracle.zig");
pub const ntt = @import("ntt.zig");
pub const ring_switch = @import("ring_switch.zig");
pub const stack_open = @import("stack_open.zig");
pub const sumcheck = @import("sumcheck.zig");
pub const whir = @import("whir.zig");
pub const whir_induce = @import("whir_induce.zig");
pub const whir_lanes = @import("whir_lanes.zig");
pub const xmul = @import("xmul.zig");
pub const basis = @import("stack_open/basis.zig");

pub const AdditiveNtt = ntt.AdditiveNtt;
pub const MerklePath = merkle.MerklePath;
pub const hash_words = merkle.hash_words;
pub const hash_to_scalars = merkle.hash_to_scalars;
pub const merkle_open = merkle.open;
pub const product_sumcheck = sumcheck.product_sumcheck;
pub const Committed = stack_open.Committed;
pub const CommitMemory = stack_open.CommitMemory;
pub const RingSwitchOpen = stack_open.RingSwitchOpen;
pub const StackClaim = stack_open.StackClaim;
pub const Shape = stack_open.Shape;
pub const Claims = stack_open.Claims;
pub const Openings = merkle.Openings;
pub const commit = stack_open.commit;
pub const commit_memory = stack_open.commit_memory;
pub const open = stack_open.open;

comptime {
    // Merkle leaves and the ring switch read words as their bytes, which are the little-endian
    // ones the verifier hashes.
    assert(builtin.cpu.arch.endian() == .little);
}

/// What a prover function runs on: its transcript, the pool its loops and grinds run on, and
/// the arena its memory comes from. The transcript's pool is the same pool.
pub const Context = struct {
    state: *ProverState,
    pool: *Pool,
    arena: *Arena,
};

test {
    _ = @import("../kernels/pcs_ntt.zig");
    _ = @import("../kernels/pcs_hash.zig");
    _ = @import("../kernels/pcs_field.zig");
    _ = @import("../kernels/pcs_fold.zig");
    _ = @import("ntt/twiddles.zig");
    _ = @import("ntt/plan.zig");
    _ = @import("ntt/layers.zig");
    _ = @import("ntt/encode.zig");
    _ = basis;
    _ = merkle;
    _ = oracle;
    _ = ntt;
    _ = ring_switch;
    _ = stack_open;
    _ = sumcheck;
    _ = whir;
    _ = whir_induce;
    _ = whir_lanes;
    _ = xmul;
}
