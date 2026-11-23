//! leanVM in Zig: a hash-based zkVM over binary fields, ported from
//! https://github.com/leanEthereum/leanVM at the commit in `README.md`.

pub const stdx = @import("stdx.zig");
pub const field = @import("field.zig");
pub const keccak = @import("keccak.zig");
pub const sponge = @import("sponge.zig");
pub const Pool = @import("parallel/pool.zig");
pub const topology = @import("parallel/topology.zig");
pub const Arena = @import("memory/arena.zig");
pub const kernels = @import("kernels/kernels.zig");
pub const primitives = @import("primitives/primitives.zig");
pub const pcs = @import("pcs/pcs.zig");
pub const keccak_gkr = @import("keccak_gkr/keccak_gkr.zig");
pub const isa = @import("isa/isa.zig");
pub const vm = @import("vm/vm.zig");
pub const prover = @import("prover/prover.zig");
pub const ProverState = prover.ProverState;
pub const verifier = @import("verifier/verifier.zig");
pub const schemes = @import("schemes/schemes.zig");
pub const da = @import("da/da.zig");
pub const aggregation = @import("aggregation/aggregation.zig");
pub const zkdsl = @import("zkdsl/zkdsl.zig");
pub const sidecar = @import("sidecar/sidecar.zig");
pub const c_abi = @import("c_abi/c_abi.zig");

test {
    _ = stdx;
    _ = field;
    _ = keccak;
    _ = sponge;
    _ = Pool;
    _ = topology;
    _ = Arena;
    _ = kernels;
    _ = primitives;
    _ = pcs;
    _ = keccak_gkr;
    _ = isa;
    _ = vm;
    _ = prover;
    _ = verifier;
    _ = schemes;
    _ = da;
    _ = aggregation;
    _ = zkdsl;
    _ = sidecar;
    _ = c_abi;
    _ = @import("testing/vectors.zig");
    _ = @import("tidy.zig");
    // The subsystems' test roots, for the test files only they reference: the workloads, the
    // sidecar's server and binary.
    _ = @import("core.zig");
    _ = @import("verifier.zig");
    _ = @import("schemes.zig");
    _ = @import("primitives.zig");
    _ = @import("kernels.zig");
    _ = @import("pcs.zig");
    _ = @import("keccak_gkr.zig");
    _ = @import("vm.zig");
    _ = @import("prover.zig");
    _ = @import("aggregation.zig");
    _ = @import("sidecar.zig");
    _ = @import("zkdsl.zig");
}
