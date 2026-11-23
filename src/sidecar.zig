//! The sidecar protocol, its client and its server, the `leanvm-sidecar` binary's flags, and the
//! `lpq_*` C ABI.
//!
//! `zig build test -Dsubsystem=sidecar` tests this file and what it imports, and nothing else.

test {
    _ = @import("sidecar/sidecar.zig");
    _ = @import("sidecar/aggregator.zig");
    _ = @import("sidecar/server.zig");
    _ = @import("sidecar/server_test.zig");
    _ = @import("cli/leanvm_sidecar.zig");
    _ = @import("c_abi/c_abi.zig");
}
