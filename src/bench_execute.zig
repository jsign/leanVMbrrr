//! The interpreter's benchmark.
//!
//! `zig build bench:execute` builds this root, so that `bench/execute.zig` imports the
//! interpreter and the pool by path: a root inside `bench/` could not reach them.

pub const main = @import("bench/execute.zig").main;
