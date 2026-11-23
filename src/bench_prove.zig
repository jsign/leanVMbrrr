//! The prover's benchmark.
//!
//! `zig build bench:prove` builds this root, so that `bench/prove.zig` imports the prover, the
//! pool and the arena by path: a root inside `bench/` could not reach them.

pub const main = @import("bench/prove.zig").main;
