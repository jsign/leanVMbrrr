//! The aggregation guest, loaded from its recorded compilation, and what every prover and
//! verifier derives from it once.
//!
//! Upstream compiles `guests/lean_ethereum.py` to a fixed point on its own size (`unified_guest`):
//! the recursion placeholders depend on the inner bytecode's log size, and here the inner bytecode
//! is this one. The program upstream's `unified_guest` returns is recorded by
//! `oracle/src/bin/workloads.rs` as `vectors/generated/workloads/guest/program.bin`, and
//! `Guest.init` loads it. `unified_guest.zig` compiles the same program from the source.
//!
//! Upstream: `crates/aggregation/src/guest.rs`, and `bytecode_rows` and `bytecode_vars` of
//! `deferred.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const verifier_bytecode = @import("../verifier/bytecode.zig");
const cells = @import("cells.zig");
const assert = stdx.assert;
const E = field.E;

/// The largest guest, as a log of its instructions: the recorded one has `2^19`.
pub const log_bytecode_max = 20;
/// Low row variables of the stacked bytecode, which the deferred claims' batch binds first.
/// Upstream: `BLOCK_VARS`.
pub const block_vars = 10;
/// Upstream: `BLOCK`.
pub const block = 1 << block_vars;
/// Variables of a bytecode claim's point at most: the log row count plus the stacking selectors.
pub const bytecode_vars_max = log_bytecode_max + constants.bus_bits;

comptime {
    assert(log_bytecode_max <= constants.bytecode_log_max);
    assert(block_vars < bytecode_vars_max);
}

pub const Error = isa.dump.Error || isa.program.Error || error{GuestShape};

/// Where a guest lives: its program, its stacked bytecode, and that bytecode prepared for the
/// verifier. `storage_counts` sizes them.
pub const Storage = struct {
    program: isa.dump.ProgramStorage,
    tables: *const isa.GPowTables,
    stacked_bytecode: []u64,
    bytecode: []align(8) u8,
};

/// The rows of `block` entries of the stacked bytecode that hold its populated slots: every
/// other row is structurally zero.
pub const Rows = struct { start: u64, end: u64 };

/// The one fixed program every node proves, and whose stacked bytecode every node's bytecode
/// claims are about. It holds pointers into itself: it is initialized in place and not moved.
pub const Guest = struct {
    compiled: isa.CompiledProgram,
    program: isa.Program,
    /// The guest's Fiat-Shamir IV as the two words a statement carries it in. Upstream:
    /// `fiat_shamir_iv_scalars`.
    fiat_shamir_iv: [2]E,
    /// The bytecode's log size, which the placeholders were computed at. Upstream: `kbc`.
    log_bytecode: u32,
    /// Variables of a bytecode claim's point. Upstream: `bytecode_vars`.
    bytecode_vars: u32,
    /// Upstream: `bytecode_rows`.
    rows: Rows,

    /// The guest whose `program.bin` dump is `bytes`. Upstream: `unified_guest`.
    pub fn init(target: *Guest, storage: *const Storage, bytes: []const u8) Error!void {
        try isa.dump.load_program(&target.compiled, &storage.program, bytes);
        const instructions = target.compiled.prog.len;
        if (instructions > @as(u64, 1) << log_bytecode_max) return error.GuestShape;
        try target.program.init(.{
            .compiled = &target.compiled,
            .tables = storage.tables,
            .stacked_bytecode = storage.stacked_bytecode,
            .bytecode_storage = storage.bytecode,
        });
        target.log_bytecode = std.math.log2_int(u64, instructions);
        target.bytecode_vars = target.log_bytecode + constants.bus_bits;
        if (target.bytecode_vars <= block_vars) return error.GuestShape;
        target.fiat_shamir_iv = cells.hash_to_scalars(&target.program.bytecode.fiat_shamir_iv);
        target.rows = try bytecode_rows(target.program.stacked_bytecode);
        const words = target.program.stacked_bytecode.len;
        assert(words == @as(u64, 1) << @intCast(target.bytecode_vars));
        assert(target.rows.start < target.rows.end);
    }

    pub fn stacked_bytecode(guest: *const Guest) []const u64 {
        const table = guest.program.stacked_bytecode;
        assert(table.len == @as(u64, 1) << @intCast(guest.bytecode_vars));
        assert(table.len % block == 0);
        return table;
    }

    /// The populated rows of the stacked bytecode, `block` words each, end to end.
    pub fn live_table(guest: *const Guest) []const u64 {
        const table = guest.stacked_bytecode();
        assert(guest.rows.end * block <= table.len);
        assert(guest.rows.start < guest.rows.end);
        return table[@intCast(guest.rows.start * block)..@intCast(guest.rows.end * block)];
    }
};

/// The rows of `block` entries that hold the stacked bytecode's populated slots: from the first
/// slot that holds a nonzero word to the last. Upstream: `bytecode_rows`.
fn bytecode_rows(table: []const u64) Error!Rows {
    assert(table.len % block == 0);
    const rows_count = table.len / block;
    const per_slot = rows_count >> constants.bus_bits;
    // A slot is whole groups of rows, as `combine_rows` may require.
    if (per_slot == 0 or per_slot % 8 != 0) return error.GuestShape;
    const slot_words = per_slot * block;
    var first: ?u64 = null;
    var last: u64 = 0;
    for (0..constants.bus_slots) |slot| {
        const words = table[slot * slot_words ..][0..slot_words];
        if (std.mem.allEqual(u64, words, 0)) continue;
        if (first == null) first = slot;
        last = slot;
    }
    const start = first orelse return error.GuestShape;
    const result: Rows = .{ .start = start * per_slot, .end = (last + 1) * per_slot };
    assert(result.end <= rows_count);
    assert(result.start < result.end);
    return result;
}

/// The words `Storage` holds for a guest of at most `2^log_bytecode_max` instructions.
pub fn storage_counts() struct { ops: u64, stacked_words: u64, bytecode_bytes: u64 } {
    const ops = @as(u64, 1) << log_bytecode_max;
    const stacked_words = isa.Program.stacked_words(ops);
    const bytecode_bytes = verifier_bytecode.Bytecode.storage_size(stacked_words);
    assert(stacked_words == ops << constants.bus_bits);
    assert(bytecode_bytes >= stacked_words * 8);
    return .{ .ops = ops, .stacked_words = stacked_words, .bytecode_bytes = bytecode_bytes };
}
