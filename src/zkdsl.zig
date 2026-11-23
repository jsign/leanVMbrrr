//! The zkDSL compiler and the aggregation guest's constants.
//!
//! `zig build test -Dsubsystem=zkdsl` tests this file and what it imports, and nothing else.

test {
    _ = @import("zkdsl/zkdsl.zig");
}
