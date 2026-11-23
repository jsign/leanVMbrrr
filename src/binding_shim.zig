//! The root of the build-time tool that lets Zig 0.17 compile upstream's Zig binding.

pub const main = @import("c_abi/binding_shim.zig").main;
