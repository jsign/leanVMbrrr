//! leanXMSS, leanSPHINCS, the VRF tree and the claims.
//!
//! `zig build test -Dsubsystem=schemes` tests this file and what it imports, and nothing else.

test {
    _ = @import("schemes/schemes.zig");
}
