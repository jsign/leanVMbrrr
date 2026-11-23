//! The instruction set, the interpreter, its trace, the layout and the witness.
//!
//! `zig build test -Dsubsystem=vm` tests this file and what it imports, and nothing else.

test {
    _ = @import("isa/isa.zig");
    _ = @import("vm/vm.zig");
    _ = @import("vm/workloads_test.zig");
}
