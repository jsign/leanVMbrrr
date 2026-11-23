//! The root of `liblean_pq_native.a`, the `lpq_*` C ABI: `src/c_abi/c_abi.zig` exports every
//! symbol of `include/lean_pq_native.h`. `zig build lib:native` builds it.

comptime {
    _ = @import("c_abi/c_abi.zig");
}
