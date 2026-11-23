//! The polynomial commitment: the additive NTT, Merkle trees, ring switching and the stacked WHIR
//! opening.
//!
//! `zig build test -Dsubsystem=pcs` tests this file and what it imports, and nothing else.

test {
    _ = @import("pcs/pcs.zig");
}
