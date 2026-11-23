//! The benchmarks.
//!
//! `zig build bench:kernels` builds this root, so that `bench/kernels.zig` imports the kernels
//! and the reference arithmetic by path: a root inside `bench/` could not reach them.

pub const main = @import("bench/kernels.zig").main;
