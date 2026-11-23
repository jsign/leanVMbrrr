//! The polynomial commitment's benchmark.
//!
//! `zig build bench:pcs` builds this root, so that `bench/pcs.zig` imports the PCS, the pool and
//! the arena by path: a root inside `bench/` could not reach them.

pub const main = @import("bench/pcs.zig").main;
