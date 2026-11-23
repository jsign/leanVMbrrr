//! The Keccak reduction's benchmark.
//!
//! `zig build bench:keccak-gkr` builds this root, so that `bench/keccak_gkr.zig` imports the
//! reduction, the pool and the arena by path: a root inside `bench/` could not reach them.

pub const main = @import("bench/keccak_gkr.zig").main;
