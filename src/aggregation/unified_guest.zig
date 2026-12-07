//! The aggregation guest, compiled from its zkDSL source to a fixed point on its own size: the
//! recursion placeholders depend on the inner bytecode's log size, and the inner bytecode is this
//! one, so the size has to agree with itself.
//!
//! Upstream: `unified_guest` and `compile_guest` of `crates/aggregation/src/guest.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const isa = @import("../isa/isa.zig");
const zkdsl = @import("../zkdsl/zkdsl.zig");
const placeholders = @import("placeholders.zig");
const assert = stdx.assert;

/// The guess at the guest's own size: right, it compiles once; wrong, one more round.
pub const log_bytecode_guess = 19;
/// Upstream gives up after eight rounds.
pub const rounds_max = 8;

pub const Error = zkdsl.Error || placeholders.Error || error{NotConverged};

/// The placeholders' storage and the replacement list made from them.
pub const Storage = struct {
    placeholders: placeholders.Storage,
    /// At least `placeholders.entries_max` entries.
    replacements: []zkdsl.Replacement,
};

/// The guest at its fixed point, compiled by `compiler` from `source` (`guests/lean_ethereum.py`).
/// Its slices live in the compiler's storage. Upstream: `unified_guest`.
pub fn unified_guest(
    compiler: *zkdsl.Compiler,
    storage: *const Storage,
    source: []const u8,
) Error!isa.CompiledProgram {
    assert(compiler.context.message_len <= compiler.context.message.len);
    assert(storage.replacements.len >= placeholders.entries_max);
    var guess: u32 = log_bytecode_guess;
    for (0..rounds_max) |_| {
        const compiled = try compile_guest(
            compiler,
            storage,
            .{ .source = source, .log_bytecode = guess },
        );
        const actual: u32 = std.math.log2_int(u64, compiled.prog.len);
        if (actual == guess) return compiled;
        guess = actual;
    }
    return error.NotConverged;
}

/// The guest compiled with the placeholders of a `2^log_bytecode`-instruction inner bytecode.
/// Upstream: `compile_guest`.
pub fn compile_guest(
    compiler: *zkdsl.Compiler,
    storage: *const Storage,
    options: struct { source: []const u8, log_bytecode: u32 },
) Error!isa.CompiledProgram {
    assert(options.source.len > 0);
    assert(options.log_bytecode >= 1);
    const map = try placeholders.placeholder_map(&storage.placeholders, options.log_bytecode);
    assert(map.len <= storage.replacements.len);
    for (map, storage.replacements[0..map.len]) |entry, *replacement| {
        replacement.* = .{ .name = entry.name, .value = entry.value };
    }
    compiler.reset();
    const program = try zkdsl.parse(compiler, options.source, storage.replacements[0..map.len]);
    const result = try zkdsl.compile(compiler, program);
    assert(std.math.isPowerOfTwo(result.prog.len));
    return result;
}

/// The limits the guest compiles in: `zkdsl.Limits`' defaults.
pub const guest_limits: zkdsl.Limits = .{};

test "zkdsl: the unified guest is upstream's, byte for byte, with its stacked bytecode and IV" {
    if (builtin.mode == .debug) return error.SkipZigTest;
    const tests = @import("../zkdsl/tests.zig");
    const guest_file = @import("guest.zig");
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const allocator = arena.allocator();
    const compiler = try tests.new_compiler(gpa, &arena, guest_limits);
    const needs = placeholders.Storage.needs();
    const storage: Storage = .{
        .placeholders = .{
            .entries = try allocator.alloc(placeholders.Placeholder, needs.entries),
            .values = try allocator.alloc(u8, needs.value_bytes),
            .scratch = try allocator.alloc(u8, needs.scratch_bytes),
        },
        .replacements = try allocator.alloc(zkdsl.Replacement, placeholders.entries_max),
    };
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "guests/lean_ethereum.py",
        allocator,
        .limited(1 << 22),
    );
    const start = std.Io.Clock.awake.now(std.testing.io);
    const compiled = unified_guest(compiler, &storage, source) catch |e| {
        std.debug.print("the guest: {s}\n", .{compiler.message()});
        return e;
    };
    const elapsed = start.durationTo(std.Io.Clock.awake.now(std.testing.io));
    std.debug.print("the guest compiled in {d} ms: 2^{d} instructions\n", .{
        @divFloor(
            elapsed.toNanoseconds(),
            std.time.ns_per_ms,
        ),
        std.math.log2_int(u64, compiled.prog.len),
    });
    const storage_bytes = zkdsl.Compiler.storage_bytes(guest_limits);
    std.debug.print("  the compiler's storage: {d} bytes\n", .{storage_bytes});
    var usage_buffer: [64]zkdsl.Usage = undefined;
    for (usage_buffer[0..zkdsl.usage(compiler, &usage_buffer)]) |entry| {
        std.debug.print("  {s}: {d} of {d}\n", .{ entry.name, entry.peak, entry.max });
    }
    const want = try tests.read(gpa, "generated/workloads/guest/program.bin", .{});
    defer gpa.free(want);
    const ranges = try tests.read(gpa, "generated/zkdsl/guest/fn_ranges.txt", .{});
    defer gpa.free(ranges);
    try std.testing.expect(try tests.expect_program(gpa, "guest", &compiled, want, ranges));
    // The guest as the aggregation loads it, from these bytes and from the recorded ones.
    const ours = try allocator.alloc(u8, zkdsl.dump.program_bytes_count(&compiled));
    var writer: std.Io.Writer = .fixed(ours);
    try zkdsl.dump.write_program(&writer, &compiled);
    const recorded = try load_guest(allocator, want);
    const compiled_guest = try load_guest(allocator, ours);
    try std.testing.expect(compiled_guest.fiat_shamir_iv[0].equal(recorded.fiat_shamir_iv[0]));
    try std.testing.expect(compiled_guest.fiat_shamir_iv[1].equal(recorded.fiat_shamir_iv[1]));
    try std.testing.expectEqualSlices(
        u64,
        recorded.stacked_bytecode(),
        compiled_guest.stacked_bytecode(),
    );
    _ = guest_file;
}

fn load_guest(allocator: std.mem.Allocator, bytes: []const u8) !*@import("guest.zig").Guest {
    const guest_file = @import("guest.zig");
    const verifier_bytecode = @import("../verifier/bytecode.zig");
    assert(bytes.len >= 16);
    const instructions = std.mem.readInt(u32, bytes[0..4], .little);
    const hints_count = std.mem.readInt(u32, bytes[8..12], .little);
    const tables = try allocator.create(isa.GPowTables);
    tables.init();
    const words = isa.Program.stacked_words(instructions);
    const storage: guest_file.Storage = .{
        .program = .{
            .ops = try allocator.alloc(isa.Op, instructions),
            .hints = try allocator.alloc(isa.RHint, hints_count),
            .hint_starts = try allocator.alloc(u32, instructions + 1),
            .names = try allocator.alloc([]const u8, 1 << 10),
            .name_bytes = try allocator.alloc(u8, 1 << 16),
            .arm_sizes = try allocator.alloc(u32, isa.dump.arm_sizes_max),
        },
        .tables = tables,
        .stacked_bytecode = try allocator.alloc(u64, words),
        .bytecode = try allocator.alignedAlloc(
            u8,
            .@"8",
            verifier_bytecode.Bytecode.storage_size(words),
        ),
    };
    const guest = try allocator.create(guest_file.Guest);
    try guest.init(&storage, bytes);
    assert(guest.compiled.prog.len == instructions);
    return guest;
}
