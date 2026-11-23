//! The kernels: the hot loops of the prover on AVX2, PCLMULQDQ and BMI2, each with a scalar twin
//! taken from the reference arithmetic and a test that compares the two.
//!
//! Upstream: `crates/experimental_prover/primitives/src/field`, `crates/keccak256/src/lanes.rs`
//! and `crates/experimental_prover/pcs/src/ntt/kernels.rs`.

pub const instructions = @import("instructions.zig");
pub const generator = @import("generator.zig");
pub const field = @import("field.zig");
pub const keccak = @import("keccak.zig");
pub const ntt = @import("ntt.zig");
pub const upstream = @import("upstream.zig");

test {
    _ = instructions;
    _ = generator;
    _ = field;
    _ = keccak;
    _ = ntt;
    _ = upstream;
}
