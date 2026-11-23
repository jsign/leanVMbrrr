//! The prover's root: it re-exports the stages and `prove`, and references their tests.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/lib.rs`.

pub const ProverState = @import("transcript.zig");
pub const eq = @import("eq.zig");
pub const gkr = @import("gkr.zig");
pub const leaf = @import("leaf.zig");
pub const constraints = @import("constraints.zig");
pub const keccak = @import("keccak.zig");
pub const pcs = @import("pcs.zig");
pub const stable = @import("stable.zig");
pub const prove_file = @import("prove.zig");

pub const prove = prove_file.prove;
pub const verify = prove_file.verify;
pub const Options = prove_file.Options;
pub const Proved = prove_file.Proved;
pub const Error = prove_file.Error;
pub const Stage = prove_file.Stage;
pub const Times = prove_file.Times;
pub const arena_bytes = prove_file.arena_bytes;

test {
    _ = ProverState;
    _ = eq;
    _ = gkr;
    _ = leaf;
    _ = constraints;
    _ = keccak;
    _ = pcs;
    _ = stable;
    _ = prove_file;
    _ = @import("vectors_test.zig");
    _ = @import("workloads_test.zig");
}
