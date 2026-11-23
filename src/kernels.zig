//! The AVX2 kernels and their scalar twins.
//!
//! `zig build test -Dsubsystem=kernels` tests this file and what it imports, and nothing else.

test {
    _ = @import("kernels/kernels.zig");
}
