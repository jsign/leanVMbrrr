//! Recursive aggregation and the data-availability blobs.
//!
//! `zig build test -Dsubsystem=aggregation` tests this file and what it imports, and nothing else.

test {
    _ = @import("aggregation/aggregation.zig");
    _ = @import("da/da.zig");
}
