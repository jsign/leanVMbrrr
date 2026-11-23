//! The root of the `leanvm-sidecar` binary, which `zig build leanvm-sidecar` builds. It sits in
//! `src/` so that `cli/leanvm_sidecar.zig` reaches the sidecar, the aggregation and the prover:
//! a module cannot import above its root's directory. The build embeds the guest's zkDSL source,
//! which the binary compiles at startup.
//!
//! Upstream: `bins/leanvm-sidecar/src/main.rs`.

const std = @import("std");
const stdx = @import("stdx.zig");
const cli = @import("cli/leanvm_sidecar.zig");

/// Upstream: `GUEST_SOURCE`, the source `unified_guest` compiles.
const guest_source = @embedFile("guest_source");

pub fn main(init: std.process.Init) u8 {
    comptime stdx.assert(guest_source.len > 0);
    return cli.main(init, guest_source);
}
