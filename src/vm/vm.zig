//! What turns a compiled program into the committed witness: the write-once interpreter and its
//! hints, the per-opcode trace, the public layout of a run, and the witness the prover commits.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/cpu/` (`execute.rs`, `hints.rs`, `trace.rs`,
//! `layout.rs`), `witness.rs`, the fill of `tables.rs`, and `keccak.rs`.

pub const execute_file = @import("execute.zig");
pub const segments = @import("segments.zig");
pub const hints = @import("hints.zig");
pub const trace = @import("trace.zig");
pub const tables = @import("tables.zig");
pub const keccak = @import("keccak.zig");
pub const witness = @import("witness.zig");
pub const layout = @import("layout.zig");

pub const execute = execute_file.execute;
pub const Execution = execute_file.Execution;
pub const Memory = execute_file.Memory;
pub const Cell = execute_file.Cell;
pub const Fault = execute_file.Fault;
pub const ExecError = execute_file.ExecError;
pub const Limits = execute_file.Limits;
pub const Storage = execute_file.Storage;
pub const Options = execute_file.Options;
pub const GPow = hints.GPow;
pub const Trace = trace.Trace;
pub const Layout = layout.Layout;
pub const Witness = layout.Witness;
pub const layout_of = layout.layout_of;
pub const build = layout.build;

test {
    _ = execute_file;
    _ = segments;
    _ = hints;
    _ = trace;
    _ = tables;
    _ = keccak;
    _ = witness;
    _ = layout;
    _ = @import("vectors_test.zig");
}
