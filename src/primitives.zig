//! The prover's primitives.
//!
//! `zig build test -Dsubsystem=primitives` tests this file and what it imports, and nothing else.

test {
    _ = @import("primitives/primitives.zig");
}
