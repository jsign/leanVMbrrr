//! The native verifier.
//!
//! `zig build test -Dsubsystem=verifier` tests this file and what it imports, and nothing else.

test {
    _ = @import("verifier/verifier.zig");
}
