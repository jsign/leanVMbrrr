//! The verifier against upstream's proofs: `vectors/generated/fixtures` and
//! `vectors/generated/corpus`, each case a proof upstream's prover made and upstream's verifier
//! accepted, then upstream's tamper table and mutations of our own.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/tests/verifiers/portable_verifier.rs` for the
//! tampers, and `formal/lean_vm/scripts/export-rust.sh` for the cases.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const sponge = @import("../sponge.zig");
const vectors = @import("../testing/vectors.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const Bytecode = verifier.Bytecode;
const Memory = verifier.Memory;
const Summary = verifier.Summary;
const constants = verifier.constants;

const fixtures_count = 12;
const corpus_count = 76;
const cases_max = 128;
const name_bytes_max = 64;
/// No case's proof is larger.
const proof_bytes_max = 1 << 20;
/// No case's bytecode is larger, as a log of its instructions.
const bytecode_log_max = 12;

/// What every test here verifies with: the memories of a verification and a replay, and storage
/// for a prepared bytecode, all taken once.
const Harness = struct {
    gpa: std.mem.Allocator,
    memory_buffer: []align(@alignOf(Memory)) u8,
    memory: *Memory,
    replay_buffer: []align(@alignOf(Memory)) u8,
    replay_memory: *Memory,
    bytecode_storage: []align(8) u8,
    bytecode_words: []u64,
    names: [cases_max][name_bytes_max]u8,
    name_lengths: [cases_max]u8,

    fn init(gpa: std.mem.Allocator) !*Harness {
        const harness = try gpa.create(Harness);
        errdefer gpa.destroy(harness);
        const limits: verifier.Limits = .{ .bytecode_log_max = bytecode_log_max };
        const words_max = @as(u64, 1) << (bytecode_log_max + constants.bus_bits);
        harness.gpa = gpa;
        harness.memory_buffer = try gpa.alignedAlloc(u8, .of(Memory), Memory.size(limits));
        errdefer gpa.free(harness.memory_buffer);
        harness.memory = Memory.init(harness.memory_buffer, limits);
        harness.replay_buffer = try gpa.alignedAlloc(u8, .of(Memory), Memory.size(limits));
        errdefer gpa.free(harness.replay_buffer);
        harness.replay_memory = Memory.init(harness.replay_buffer, limits);
        const storage_size = Bytecode.storage_size(words_max);
        harness.bytecode_storage = try gpa.alignedAlloc(u8, .@"8", storage_size);
        errdefer gpa.free(harness.bytecode_storage);
        harness.bytecode_words = try gpa.alloc(u64, words_max);
        assert(harness.memory.limits.bytecode_log_max == bytecode_log_max);
        assert(harness.bytecode_storage.len >= Bytecode.storage_size(harness.bytecode_words.len));
        return harness;
    }

    fn deinit(harness: *Harness) void {
        assert(@intFromPtr(harness.memory) == @intFromPtr(harness.memory_buffer.ptr));
        assert(@intFromPtr(harness.replay_memory) == @intFromPtr(harness.replay_buffer.ptr));
        const gpa = harness.gpa;
        gpa.free(harness.bytecode_words);
        gpa.free(harness.bytecode_storage);
        gpa.free(harness.replay_buffer);
        gpa.free(harness.memory_buffer);
        gpa.destroy(harness);
    }

    /// The case directories of `vectors/generated/<set>`, sorted, or null when the set is not
    /// there.
    fn cases(harness: *Harness, set: []const u8) !?u32 {
        assert(set.len > 0);
        assert(std.mem.indexOfScalar(u8, set, '/') == null);
        const io = std.testing.io;
        var path_buffer: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, "{s}/generated/{s}", .{
            build_options.vectors_path, set,
        });
        var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |err| {
            if (err == error.FileNotFound) return null;
            return err;
        };
        defer dir.close(io);
        var count: u32 = 0;
        var iterator = dir.iterate();
        while (try iterator.next(io)) |entry| {
            if (entry.kind != .directory) continue;
            try std.testing.expect(count < cases_max);
            try std.testing.expect(entry.name.len <= name_bytes_max);
            @memcpy(harness.names[count][0..entry.name.len], entry.name);
            harness.name_lengths[count] = @intCast(entry.name.len);
            count += 1;
        }
        // Directory order is the file system's: sort, so that a failure names the same case
        // everywhere.
        for (1..count) |index| {
            var position = index;
            while (position > 0 and harness.name_less(position, position - 1)) : (position -= 1) {
                const names = harness.names[position - 1 ..][0..2];
                const lengths = harness.name_lengths[position - 1 ..][0..2];
                std.mem.swap([name_bytes_max]u8, &names[0], &names[1]);
                std.mem.swap(u8, &lengths[0], &lengths[1]);
            }
        }
        assert(count <= cases_max);
        return count;
    }

    fn name(harness: *const Harness, index: u64) []const u8 {
        assert(index < cases_max);
        assert(harness.name_lengths[index] > 0);
        return harness.names[index][0..harness.name_lengths[index]];
    }

    fn name_less(harness: *const Harness, a: u64, b: u64) bool {
        assert(a != b);
        // Two directories of one set have two names.
        assert(!std.mem.eql(u8, harness.name(a), harness.name(b)));
        return std.mem.order(u8, harness.name(a), harness.name(b)) == .lt;
    }
};

/// One case, read from its directory: the prepared bytecode, the public input and the proof.
/// The bytecode lives in the harness, so one case is loaded at a time.
const Case = struct {
    bytecode: Bytecode,
    public_input: [32]u8,
    proof: []u8,
    /// `trace.txt`: the log of the memory's cells, and the rate.
    log_memory: u32,
    log_inv_rate: u32,

    fn load(target: *Case, harness: *Harness, set: []const u8, case_name: []const u8) !void {
        assert(set.len > 0);
        assert(case_name.len > 0);
        const gpa = harness.gpa;
        var path_buffer: [256]u8 = undefined;
        const stem = (try std.fmt.bufPrint(&path_buffer, "generated/{s}/{s}/", .{
            set, case_name,
        })).len;

        const table = try vectors.read(gpa, try path_join(&path_buffer, stem, "bytecode.bin"));
        defer gpa.free(table);
        try std.testing.expect(table.len % 8 == 0);
        const words = harness.bytecode_words[0 .. table.len / 8];
        @memcpy(std.mem.sliceAsBytes(words), table);
        try target.bytecode.init(harness.bytecode_storage, words);

        const public_input_path = try path_join(&path_buffer, stem, "public_input.bin");
        const public_input = try vectors.read(gpa, public_input_path);
        defer gpa.free(public_input);
        try std.testing.expectEqual(32, public_input.len);
        target.public_input = public_input[0..32].*;

        const trace = try vectors.read(gpa, try path_join(&path_buffer, stem, "trace.txt"));
        defer gpa.free(trace);
        var fields = std.mem.tokenizeAny(u8, trace, " \n");
        target.log_memory = try std.fmt.parseInt(u32, fields.next().?, 10);
        _ = fields.next().?;
        target.log_inv_rate = try std.fmt.parseInt(u32, fields.next().?, 10);

        target.proof = try vectors.read(gpa, try path_join(&path_buffer, stem, "proof.bin"));
        try std.testing.expect(target.proof.len <= proof_bytes_max);
    }

    fn deinit(case: *Case, harness: *Harness) void {
        assert(case.proof.len >= 8);
        assert(case.bytecode.len() <= harness.bytecode_words.len);
        harness.gpa.free(case.proof);
    }
};

fn path_join(buffer: *[256]u8, stem: u64, file: []const u8) ![]const u8 {
    assert(stem > 0);
    assert(file.len > 0);
    if (stem + file.len > buffer.len) return error.NameTooLong;
    @memcpy(buffer[stem..][0..file.len], file);
    return buffer[0 .. stem + file.len];
}

/// Every case of a set: its proof verifies and replays to the summary verifying it leaves.
fn verify_set(set: []const u8, count_expected: u32) !void {
    assert(count_expected > 0);
    assert(count_expected <= cases_max);
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    const count = try harness.cases(set) orelse return error.SkipZigTest;
    var scalars: u64 = 0;
    var openings: u64 = 0;
    for (0..count) |index| {
        errdefer std.debug.print("verifier: {s}/{s} failed\n", .{ set, harness.name(index) });
        var case: Case = undefined;
        try case.load(harness, set, harness.name(index));
        defer case.deinit(harness);

        const memory = harness.memory;
        const verified = try verifier.verify_execution(
            memory,
            &case.bytecode,
            &case.public_input,
            case.proof,
        );
        const replayed = try verifier.replay_unchecked(
            harness.replay_memory,
            &case.bytecode,
            &case.public_input,
            case.proof,
        );
        try std.testing.expect(verified.equal(replayed));
        try std.testing.expectEqual(0, memory.diagnostics.gkr_layer);

        // What upstream's exporter wrote beside the proof agrees with what the proof announces,
        // and the Keccak reduction's range lies in the scalars read.
        try std.testing.expectEqual(case.log_memory, verified.log_memory);
        try std.testing.expectEqual(case.log_inv_rate, verified.log_inv_rate);
        try std.testing.expect(verified.keccak_scalars.start < verified.keccak_scalars.end);
        try std.testing.expect(verified.keccak_scalars.end < verified.read.scalars.len);

        // The scalar stream is as long as its shape says, and the bound on every shape holds.
        var table_log_height: u32 = 0;
        for (memory.layout.table_log_heights) |height| {
            table_log_height = @max(table_log_height, height);
        }
        const shape: verifier.StreamShape = .{
            .bus_depth = memory.bus.push_layout.depth,
            .table_log_height = table_log_height,
            .keccak = memory.layout.keccak,
            .stack_log = memory.layout.stack_log,
        };
        try std.testing.expectEqual(verified.read.scalars.len, verifier.stream_scalars(shape));
        try std.testing.expectEqual(
            verified.keccak_scalars.end - verified.keccak_scalars.start,
            verifier.keccak_gkr.stream_scalars(shape.keccak),
        );
        try std.testing.expect(verified.read.scalars.len <= verifier.stream_scalars_max);
        scalars += verified.read.scalars.len;
        for (verified.read.openings) |paths| openings += paths.len;
    }
    try std.testing.expectEqual(count_expected, count);
    std.debug.print("verifier: {s}: {d} of {d} proofs verify and replay " ++
        "({d} scalars, {d} openings)\n", .{ set, count, count_expected, scalars, openings });
}

test "verifier: the fixtures verify and replay" {
    try verify_set("fixtures", fixtures_count);
}

test "verifier: the corpus verifies and replays" {
    try verify_set("corpus", corpus_count);
}

/// Mutate scalar `position` (at byte `16 * position + 8`) by XORing its high limb with `delta`.
fn xor_scalar_high(proof: []u8, position: u64, delta: u64) u64 {
    const at = 16 * position + 8;
    const limb = std.mem.readInt(u64, proof[@intCast(at)..][0..8], .little);
    std.mem.writeInt(u64, proof[@intCast(at)..][0..8], limb ^ delta, .little);
    return limb;
}

/// Restore scalar `position`'s high limb to `limb`.
fn restore_scalar_high(proof: []u8, position: u64, limb: u64) void {
    const at = 16 * position + 8;
    std.mem.writeInt(u64, proof[@intCast(at)..][0..8], limb, .little);
}

/// Upstream's table: the scalar a tamper changes, and the check that must catch it.
const Tamper = struct { position: u64, expected: verifier.Error };

/// A grind sends its nonce after the scalars it follows, none at zero bits.
fn nonce(numerator: u32) u64 {
    const result: u64 = @intFromBool(sponge.grinding_bits(numerator) > 0);
    assert(result <= 1);
    return result;
}

/// The twelve tampers of upstream's `tampers_fail_their_check`, for a proof of this summary: a
/// high limb on an announced size, an OOD sample value at the first grind after it, the bus's
/// bytecode share and the evaluation its sumcheck ends on at that sumcheck's terminal check, each
/// check of the Keccak reduction tripped by the scalar it reads last, and in the WHIR opening a
/// fold-table scalar, a high-part scalar and a grinding nonce, each caught by the grind that
/// follows it, and the last tail scalar by the terminal check.
fn tampers(
    summary: *const Summary,
    shape: struct { stack_log: u32, end: u64, bytecode_value: u64 },
) [12]Tamper {
    assert(shape.stack_log >= constants.stack_log_min);
    assert(shape.bytecode_value < summary.keccak_scalars.start);
    assert(summary.keccak_scalars.end < shape.end);
    // A sumcheck round of degree `d` grinds for it, a degree-3 one sending two scalars.
    const round = 2 + nonce(2);
    // The reduction's stream: a grind and the committed outputs' claim, then each layer opening
    // on its product polynomial and ending on three evaluations and the grind before beta. The
    // output opening follows (a slot sumcheck, then the word), then the input opening (a sumcheck
    // over a pack's instances, one over the slot, then the slices).
    const segment_and_lane_bits = 1 + 5; // Two segments, 25 lanes.
    const product_coefficients = 47; // A product of two degree-23 embeddings.
    const pack_bits = 4; // Sixteen instances a pack.
    const slot_bits = 6; // 25 lanes of the 2 segments' states.
    const slices = 64;
    const keccak = summary.keccak_scalars;
    const input_opening = round * (pack_bits + slot_bits) + slices;
    const output_opening = round * slot_bits + 1;
    const last_layer = keccak.end - input_opening - output_opening - nonce(2);
    // The WHIR opening ends the stream. Its final level, after its `k` rounds of four scalars
    // and a nonce: the `2^mu + k` coefficients of the folded lane, the query nonce, then the tail
    // rounds. The level before ends on its high part, the OOD nonce, the OOD value and the query
    // nonce. The ladder: 6 lane variables, then 4 a level while over 5 remain.
    var mu: u64 = shape.stack_log - 6;
    var k: u64 = 6;
    for (0..constants.whir_levels_max) |_| {
        if (mu <= 5) break;
        k = @min(mu, 4);
        mu -= k;
    }
    assert(mu <= 5);
    const end = shape.end;
    const tail = round * mu;
    const final_coefficients = (@as(u64, 1) << @intCast(mu)) + k;
    const final_level = 5 * k + final_coefficients + 1 + tail;
    // After the announced sizes (the memory, six tables and the rate), the root and the OOD
    // sample's nonce: its value, which the transcript binds, so the first grind after it, the
    // bus's, already fails.
    const ood_value = 1 + 6 + 1 + 2 + 1;
    // The bytecode sumcheck's degree-two rounds over the four slot bits follow the share.
    const bytecode_share = shape.bytecode_value - 4 * round - 1;
    return .{
        .{ .position = 0, .expected = error.AnnouncedHighLimb },
        .{ .position = ood_value, .expected = error.GrindingNonce },
        .{ .position = bytecode_share, .expected = error.BytecodeShare },
        .{ .position = shape.bytecode_value, .expected = error.BytecodeShare },
        .{ .position = end - tail - final_coefficients - 3, .expected = error.GrindingNonce },
        .{ .position = end - final_level - 4, .expected = error.GrindingNonce },
        .{ .position = end - tail - 1, .expected = error.GrindingNonce },
        .{ .position = end - nonce(2) - 1, .expected = error.WhirTerminal },
        .{
            .position = keccak.start + nonce(segment_and_lane_bits) + product_coefficients,
            .expected = error.KeccakProduct,
        },
        .{ .position = last_layer - 1, .expected = error.KeccakLayer },
        .{ .position = keccak.end - input_opening - 1, .expected = error.KeccakOutputOpening },
        .{ .position = keccak.end - 1, .expected = error.KeccakInputOpening },
    };
}

test "verifier: upstream's twelve tampers fail their check on every fixture" {
    const gpa = std.testing.allocator;
    const harness = try Harness.init(gpa);
    defer harness.deinit();
    const count = try harness.cases("fixtures") orelse return error.SkipZigTest;
    const memory = harness.memory;
    var rates_seen: [constants.log_inv_rate_max + 1]u32 = @splat(0);
    var caught: u32 = 0;
    for (0..count) |index| {
        errdefer std.debug.print("verifier: fixtures/{s} failed\n", .{harness.name(index)});
        var case: Case = undefined;
        try case.load(harness, "fixtures", harness.name(index));
        defer case.deinit(harness);
        const summary = (try verifier.verify_execution(
            memory,
            &case.bytecode,
            &case.public_input,
            case.proof,
        )).*;
        rates_seen[summary.log_inv_rate] += 1;

        // The bytecode sumcheck ends on the stacked bytecode at the summary's point, the scalar
        // the stream holds.
        const scratch = try gpa.alloc(E, (1 << bytecode_log_max) + 4);
        defer gpa.free(scratch);
        const bytecode_value = try case.bytecode.evaluate(summary.bytecode_point_slice(), .{
            .low_weights = scratch[0 .. 1 << bytecode_log_max],
            .high_weights = scratch[1 << bytecode_log_max ..],
        });
        var bytecode_value_position: ?u64 = null;
        for (summary.read.scalars, 0..) |scalar, position| {
            if (bytecode_value_position == null and scalar.equal(bytecode_value)) {
                bytecode_value_position = position;
            }
        }

        const table = tampers(&summary, .{
            .stack_log = memory.layout.stack_log,
            .end = summary.read.scalars.len,
            .bytecode_value = bytecode_value_position.?,
        });
        for (table) |tamper| {
            // A tamper that a few-bit grind after it lets through moves every later challenge and
            // fails elsewhere: each case takes the first tamper that reaches its check.
            var found = false;
            for (1..65) |delta| {
                const saved = xor_scalar_high(case.proof, tamper.position, delta);
                defer restore_scalar_high(case.proof, tamper.position, saved);
                const verdict = verifier.verify_execution(
                    memory,
                    &case.bytecode,
                    &case.public_input,
                    case.proof,
                );
                try std.testing.expect(std.meta.isError(verdict));
                if (verdict == tamper.expected) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                std.debug.print("verifier: no tamper of scalar {d} fails with {s}\n", .{
                    tamper.position, @errorName(tamper.expected),
                });
                return error.TestUnexpectedResult;
            }
            caught += 1;
        }
    }
    try std.testing.expectEqual(fixtures_count, count);
    // Three fixtures at each of the four rates.
    for (rates_seen[constants.log_inv_rate_min..]) |seen| try std.testing.expectEqual(3, seen);
    std.debug.print("verifier: tampers: {d} of {d} fail their check, 12 on each of {d} " ++
        "fixtures\n", .{ caught, 12 * fixtures_count, count });
}

test "verifier: flipped bits and truncations of a proof fail cleanly" {
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    const count = try harness.cases("fixtures") orelse return error.SkipZigTest;
    // More mutations where a verification is cheap.
    const flips_per_case: u32 = if (builtin.mode == .debug) 24 else 400;
    var prng: std.Random.DefaultPrng = .init(0x6c65_616e_564d);
    const random = prng.random();
    var rejected: u32 = 0;
    for (0..count) |index| {
        errdefer std.debug.print("verifier: fixtures/{s} failed\n", .{harness.name(index)});
        var case: Case = undefined;
        try case.load(harness, "fixtures", harness.name(index));
        defer case.deinit(harness);

        for (0..flips_per_case) |flip| {
            // A third of the flips land in the announced sizes, where the shape of the proof is
            // decided.
            const range = if (flip % 3 == 0) @min(case.proof.len, 256) else case.proof.len;
            const bit = random.uintLessThan(u64, range * 8);
            case.proof[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
            defer case.proof[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
            const both = verdicts(harness, &case, case.proof);
            try std.testing.expect(std.meta.isError(both.verify));
            // A replay walks whatever does not break structure, and never panics.
            both.replay catch {};
            rejected += 1;
        }
        for (0..flips_per_case / 4) |_| {
            const length = random.uintLessThan(u64, case.proof.len);
            const both = verdicts(harness, &case, case.proof[0..length]);
            try std.testing.expect(std.meta.isError(both.verify));
            try std.testing.expectEqual(error.ProofExhausted, both.replay);
            rejected += 1;
        }
    }
    try std.testing.expectEqual(fixtures_count, count);
    try std.testing.expect(rejected > 0);
    std.debug.print("verifier: mutations: {d} verified failed cleanly, none accepted\n", .{
        rejected,
    });
}

const Verdicts = struct { verify: verifier.Error!void, replay: verifier.Error!void };

fn verdicts(harness: *Harness, case: *const Case, proof: []const u8) Verdicts {
    const program = &case.bytecode;
    const input = &case.public_input;
    var result: Verdicts = .{ .verify = {}, .replay = {} };
    if (verifier.verify_execution(harness.memory, program, input, proof)) |_| {} else |err| {
        result.verify = err;
    }
    if (verifier.replay_unchecked(
        harness.replay_memory,
        program,
        input,
        proof,
    )) |_| {} else |err| {
        result.replay = err;
    }
    // A replay refuses nothing that verifies.
    if (!std.meta.isError(result.verify)) assert(!std.meta.isError(result.replay));
    return result;
}

test "verifier: every scalar of the stream is bound" {
    const gpa = std.testing.allocator;
    const harness = try Harness.init(gpa);
    defer harness.deinit();
    const count = try harness.cases("fixtures") orelse return error.SkipZigTest;
    // Every scalar where a verification is cheap, and a sample of them where it is not.
    const stride: u32 = if (builtin.mode == .debug) 97 else 1;
    var tampered_count: u32 = 0;
    for (0..count) |index| {
        // One fixture at each rate.
        if (index % 3 != 0 and stride == 1) continue;
        errdefer std.debug.print("verifier: fixtures/{s} failed\n", .{harness.name(index)});
        var case: Case = undefined;
        try case.load(harness, "fixtures", harness.name(index));
        defer case.deinit(harness);
        const summary = try verifier.verify_execution(
            harness.memory,
            &case.bytecode,
            &case.public_input,
            case.proof,
        );
        const scalars_count = summary.read.scalars.len;
        var position: u64 = index % stride;
        while (position < scalars_count) : (position += stride) {
            const saved = xor_scalar_high(case.proof, position, 1);
            defer restore_scalar_high(case.proof, position, saved);
            const verdict = verifier.verify_execution(
                harness.memory,
                &case.bytecode,
                &case.public_input,
                case.proof,
            );
            try std.testing.expect(std.meta.isError(verdict));
            tampered_count += 1;
        }
    }
    try std.testing.expectEqual(fixtures_count, count);
    std.debug.print("verifier: scalars: {d} tampered one at a time, every one rejected\n", .{
        tampered_count,
    });
}

test "verifier: a replay skips the checks and still refuses what it cannot walk" {
    const gpa = std.testing.allocator;
    const harness = try Harness.init(gpa);
    defer harness.deinit();
    const count = try harness.cases("fixtures") orelse return error.SkipZigTest;
    try std.testing.expect(count > 0);
    var case: Case = undefined;
    try case.load(harness, "fixtures", harness.name(0));
    defer case.deinit(harness);
    const summary = try verifier.verify_execution(
        harness.memory,
        &case.bytecode,
        &case.public_input,
        case.proof,
    );
    const scalars_count = summary.read.scalars.len;
    const last = scalars_count - 1;

    // Checks: a replay skips them. The last tail scalar, which nothing after it reads.
    const saved = xor_scalar_high(case.proof, last, 1);
    var both = verdicts(harness, &case, case.proof);
    try std.testing.expectEqual(error.WhirTerminal, both.verify);
    try both.replay;
    restore_scalar_high(case.proof, last, saved);

    // A Merkle byte at the back: a replay skips Merkle hashing.
    case.proof[case.proof.len - 1] ^= 1;
    both = verdicts(harness, &case, case.proof);
    try std.testing.expectEqual(error.MerkleRootMismatch, both.verify);
    try both.replay;
    case.proof[case.proof.len - 1] ^= 1;

    // The proof's length and announced sizes are not checks: both refuse bad ones.
    both = verdicts(harness, &case, case.proof[0 .. case.proof.len - 1]);
    try std.testing.expectEqual(error.MerkleRootMismatch, both.verify);
    try std.testing.expectEqual(error.ProofExhausted, both.replay);
    both = verdicts(harness, &case, case.proof[0 .. 16 * 8 - 1]);
    try std.testing.expectEqual(error.ProofExhausted, both.verify);
    try std.testing.expectEqual(error.ProofExhausted, both.replay);
    const mid = 16 * scalars_count;
    const longer = try gpa.alloc(u8, case.proof.len + 1);
    defer gpa.free(longer);
    @memcpy(longer[0..mid], case.proof[0..mid]);
    longer[mid] = 0;
    @memcpy(longer[mid + 1 ..], case.proof[mid..]);
    both = verdicts(harness, &case, longer);
    try std.testing.expectEqual(error.ProofNotConsumed, both.verify);
    try std.testing.expectEqual(error.ProofNotConsumed, both.replay);

    const announced = [_]struct { position: u32, value: E, expected: verifier.Error }{
        .{ .position = 3, .value = .{ .c0 = 0, .c1 = 1 }, .expected = error.AnnouncedHighLimb },
        .{ .position = 7, .value = .{ .c0 = 0, .c1 = 0 }, .expected = error.PcsInverseRate },
        .{ .position = 7, .value = .{ .c0 = 5, .c1 = 0 }, .expected = error.PcsInverseRate },
        .{ .position = 0, .value = .{ .c0 = 0, .c1 = 0 }, .expected = error.AnnouncedTableSizes },
        .{ .position = 0, .value = .{ .c0 = 31, .c1 = 0 }, .expected = error.AnnouncedTableSizes },
        .{
            .position = 2,
            .value = .{ .c0 = (1 << 30) + 1, .c1 = 0 },
            .expected = error.AnnouncedTableSizes,
        },
        .{ .position = 0, .value = .{ .c0 = 30, .c1 = 0 }, .expected = error.CommittedSize },
    };
    for (announced) |change| {
        const at = 16 * change.position;
        const original = case.proof[at..][0..16].*;
        case.proof[at..][0..16].* = change.value.to_bytes();
        both = verdicts(harness, &case, case.proof);
        try std.testing.expectEqual(change.expected, both.verify);
        try std.testing.expectEqual(change.expected, both.replay);
        case.proof[at..][0..16].* = original;
    }
    both = verdicts(harness, &case, case.proof);
    try both.verify;
    try both.replay;
}

test "verifier: a statement past the configured limits is refused before any work" {
    const gpa = std.testing.allocator;
    const harness = try Harness.init(gpa);
    defer harness.deinit();
    const count = try harness.cases("fixtures") orelse return error.SkipZigTest;
    try std.testing.expect(count > 0);
    var case: Case = undefined;
    try case.load(harness, "fixtures", harness.name(0));
    defer case.deinit(harness);

    // A memory sized for a bytecode of four instructions.
    const limits: verifier.Limits = .{ .bytecode_log_max = 2 };
    const buffer = try gpa.alignedAlloc(u8, .of(Memory), Memory.size(limits));
    defer gpa.free(buffer);
    const small = Memory.init(buffer, limits);
    try std.testing.expect(case.bytecode.len() > 4 << constants.bus_bits);
    try std.testing.expectError(
        error.LimitExceeded,
        verifier.verify_execution(small, &case.bytecode, &case.public_input, case.proof),
    );
    try std.testing.expectError(
        error.LimitExceeded,
        verifier.replay_unchecked(small, &case.bytecode, &case.public_input, case.proof),
    );
    // At exactly the bytecode's size it verifies.
    const log_exact = stdx.log2_exact(case.bytecode.len()).? - constants.bus_bits;
    const exact_limits: verifier.Limits = .{ .bytecode_log_max = log_exact };
    const exact_buffer = try gpa.alignedAlloc(u8, .of(Memory), Memory.size(exact_limits));
    defer gpa.free(exact_buffer);
    const exact = Memory.init(exact_buffer, exact_limits);
    _ = try verifier.verify_execution(exact, &case.bytecode, &case.public_input, case.proof);
}
