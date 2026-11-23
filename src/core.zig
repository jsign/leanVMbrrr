//! The foundation every subsystem builds on.
//!
//! `zig build test -Dsubsystem=core` tests this file and what it imports, and nothing else.

test {
    _ = @import("stdx.zig");
    _ = @import("field.zig");
    _ = @import("keccak.zig");
    _ = @import("sponge.zig");
    _ = @import("parallel/pool.zig");
    _ = @import("parallel/topology.zig");
    _ = @import("memory/arena.zig");
    _ = @import("testing/vectors.zig");
}
