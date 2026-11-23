//! The GKR reduction for batched Keccak-f[1600], prover side.
//!
//! `zig build test -Dsubsystem=keccak_gkr` tests this file and what it imports, and nothing else.

test {
    _ = @import("keccak_gkr/keccak_gkr.zig");
}
