//! End to end: the programs this compiler compiles prove as upstream's compiled ones do. Every
//! case of `vectors/generated/fixtures` and `vectors/generated/corpus` that runs a test program
//! is proved from the program compiled here, and the proof is upstream's `proof.wire` byte for
//! byte. The hand-assembled chain programs are not the compiler's and are left out.
//!
//! Upstream: `crates/zkdsl_compiler/tests/suite/vm_proofs.rs` and `py_source.rs`, which prove the
//! test programs, and `formal/lean_vm/scripts/export-rust.sh`, which made the cases.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const verifier = @import("../verifier/verifier.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const prove_file = @import("../prover/prove.zig");
const prover_tests = @import("../prover/vectors_test.zig");
const zkdsl = @import("zkdsl.zig");
const tests = @import("tests.zig");
const assert = stdx.assert;
const E = field.E;

/// Every case's proof fits, the largest test program's at rate 4.
const arena_bytes_max = 3 << 30;

test "zkdsl: the corpus proves from the programs compiled here, byte for byte" {
    if (builtin.mode == .debug) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const harness = try prover_tests.Harness.init(gpa);
    defer harness.deinit();
    var arena_allocator: std.heap.ArenaAllocator = .init(gpa);
    defer arena_allocator.deinit();
    const compiler = try tests.new_compiler(gpa, &arena_allocator, tests.small_limits);
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 4 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = arena_bytes_max });
    defer arena.deinit();
    const names = try arena_allocator.allocator().create(tests.CaseNames);
    var proved: u32 = 0;
    for ([_][]const u8{ "fixtures", "corpus" }) |set| {
        var path_buffer: [64]u8 = undefined;
        try names.init(try std.fmt.bufPrint(&path_buffer, "generated/{s}", .{set}));
        for (0..names.count) |index| {
            const name = names.name(@intCast(index));
            if (std.mem.startsWith(u8, name, "chain")) continue;
            try prove_case(
                .{ .harness = harness, .compiler = compiler, .pool = &pool, .arena = &arena },
                set,
                name,
            );
            proved += 1;
        }
    }
    // The 16 test programs that declare a public input, each at its rates in both sets.
    try std.testing.expect(proved >= 64);
    std.debug.print(
        "zkdsl: {d} cases proved from programs compiled here, as upstream's\n",
        .{proved},
    );
}

const Context = struct {
    harness: *prover_tests.Harness,
    compiler: *zkdsl.Compiler,
    pool: *Pool,
    arena: *Arena,
};

fn prove_case(context: Context, set: []const u8, name: []const u8) !void {
    assert(context.pool.worker_count >= 1);
    assert(name.len > "-rate".len);
    const gpa = std.testing.allocator;
    const harness = context.harness;
    const suffix = std.mem.lastIndexOf(u8, name, "-rate").?;
    const program_name = name[0..suffix];
    var file_buffer: [64]u8 = undefined;
    const file = file_buffer[0..program_name.len];
    _ = std.mem.replace(u8, program_name, "-", "_", file);
    const source = try tests.read(gpa, "upstream/programs/{s}.py", .{file});
    defer gpa.free(source);
    context.compiler.reset();
    const program = try zkdsl.parse(context.compiler, source, &.{});
    var loaded: prover_tests.Loaded = undefined;
    loaded.compiled = try zkdsl.compile(context.compiler, program);
    try load_inputs(harness, &loaded, program_name);
    const rate = std.fmt.parseInt(u32, name[suffix + "-rate".len ..], 10) catch unreachable;
    const wire = try tests.read(gpa, "generated/{s}/{s}/proof.wire", .{ set, name });
    defer gpa.free(wire);
    const proved = try gpa.create(prove_file.Proved);
    defer gpa.destroy(proved);
    try harness.prove(
        &loaded,
        .{ .log_inv_rate = rate, .pool = context.pool, .arena = context.arena, .proved = proved },
    );
    const proof = proved.proof();
    const bytes = try harness.encode_and_verify(&loaded, &proof);
    std.testing.expectEqualSlices(u8, wire, bytes) catch |e| {
        std.debug.print("zkdsl: {s}/{s}: the proof differs from upstream's\n", .{ set, name });
        return e;
    };
}

/// The witness streams and the public input of the program's case, and the program prepared for
/// the prover.
fn load_inputs(
    harness: *prover_tests.Harness,
    loaded: *prover_tests.Loaded,
    program_name: []const u8,
) !void {
    const gpa = std.testing.allocator;
    const streams = try tests.read(gpa, "generated/vm/programs/{s}/streams.bin", .{program_name});
    defer gpa.free(streams);
    loaded.witness = try isa.dump.load_streams(&harness.streams_storage, streams);
    const public_input = try tests.read(
        gpa,
        "generated/vm/programs/{s}/public_input.bin",
        .{program_name},
    );
    defer gpa.free(public_input);
    try std.testing.expectEqual(32, public_input.len);
    loaded.public_input = .{
        E.from_bytes(public_input[0..16]),
        E.from_bytes(public_input[16..32]),
    };
    try loaded.program.init(.{
        .compiled = &loaded.compiled,
        .tables = harness.tables,
        .stacked_bytecode = harness.stacked,
        .bytecode_storage = harness.bytecode_storage,
    });
    assert(loaded.compiled.prog.len > 0);
    assert(loaded.witness.len <= harness.streams_storage.streams.len);
}
