//! The prover: its transcript, the bus, the constraint sumcheck and `prove`.
//!
//! `zig build test -Dsubsystem=prover` tests this file and what it imports, and nothing else.

test {
    _ = @import("prover/prover.zig");
}
