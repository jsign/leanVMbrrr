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
const MerklePath = verifier.MerklePath;
const Proof = verifier.Proof;
const Summary = verifier.Summary;
const constants = verifier.constants;

const fixtures_count = 12;
const corpus_count = 76;
const cases_max = 128;
const name_bytes_max = 64;
/// No case's wire proof is larger.
const wire_bytes_max = 1 << 20;
/// No case's bytecode is larger, as a log of its instructions.
const bytecode_log_max = 12;

/// What every test here verifies with: the memory of a walk, the storage of a decoded proof and
/// of a prepared bytecode, all taken once.
const Harness = struct {
    gpa: std.mem.Allocator,
    memory_buffer: []align(@alignOf(Memory)) u8,
    memory: *Memory,
    proof_storage: *Proof.Storage,
    bytecode_storage: []align(8) u8,
    bytecode_words: []u64,
    encoded: []u8,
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
        harness.proof_storage = try gpa.create(Proof.Storage);
        errdefer gpa.destroy(harness.proof_storage);
        const storage_size = Bytecode.storage_size(words_max);
        harness.bytecode_storage = try gpa.alignedAlloc(u8, .@"8", storage_size);
        errdefer gpa.free(harness.bytecode_storage);
        harness.bytecode_words = try gpa.alloc(u64, words_max);
        errdefer gpa.free(harness.bytecode_words);
        harness.encoded = try gpa.alloc(u8, 4 * wire_bytes_max);
        assert(harness.memory.limits.bytecode_log_max == bytecode_log_max);
        assert(harness.bytecode_storage.len >= Bytecode.storage_size(harness.bytecode_words.len));
        return harness;
    }

    fn deinit(harness: *Harness) void {
        assert(@intFromPtr(harness.memory) == @intFromPtr(harness.memory_buffer.ptr));
        assert(harness.encoded.len == 4 * wire_bytes_max);
        const gpa = harness.gpa;
        gpa.free(harness.encoded);
        gpa.free(harness.bytecode_words);
        gpa.free(harness.bytecode_storage);
        gpa.destroy(harness.proof_storage);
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

/// One case, read from its directory: the prepared bytecode, the public input and the wire
/// proof. The bytecode lives in the harness, so one case is loaded at a time.
const Case = struct {
    bytecode: Bytecode,
    public_input: [32]u8,
    wire: []u8,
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

        target.wire = try vectors.read(gpa, try path_join(&path_buffer, stem, "proof.wire"));
        try std.testing.expect(target.wire.len <= wire_bytes_max);
    }

    fn deinit(case: *Case, harness: *Harness) void {
        assert(case.wire.len >= 8);
        assert(case.bytecode.len() <= harness.bytecode_words.len);
        harness.gpa.free(case.wire);
    }
};

fn path_join(buffer: *[256]u8, stem: u64, file: []const u8) ![]const u8 {
    assert(stem > 0);
    assert(file.len > 0);
    if (stem + file.len > buffer.len) return error.NameTooLong;
    @memcpy(buffer[stem..][0..file.len], file);
    return buffer[0 .. stem + file.len];
}

/// Every case of a set: its proof decodes, re-encodes to the same bytes, verifies, and replays
/// to the summary verifying it leaves.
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

        const proof = Proof.from_bytes(harness.proof_storage, case.wire) orelse {
            return error.TestUnexpectedResult;
        };
        try std.testing.expect(proof.bytes_max() <= harness.encoded.len);
        try std.testing.expectEqualSlices(u8, case.wire, proof.to_bytes(harness.encoded));

        const memory = harness.memory;
        const verified = (try verifier.verify_execution(
            memory,
            &case.bytecode,
            &case.public_input,
            &proof,
        )).*;
        const replayed = try verifier.replay_unchecked(
            memory,
            &case.bytecode,
            &case.public_input,
            &proof,
        );
        try std.testing.expect(verified.equal(replayed));
        try std.testing.expectEqual(0, memory.diagnostics.gkr_layer);

        // What upstream's exporter wrote beside the proof agrees with what the proof announces,
        // and the Keccak reduction's range lies in the stream.
        try std.testing.expectEqual(case.log_memory, verified.log_memory);
        try std.testing.expectEqual(case.log_inv_rate, verified.log_inv_rate);
        try std.testing.expect(verified.keccak_scalars.start < verified.keccak_scalars.end);
        try std.testing.expect(verified.keccak_scalars.end < proof.stream.len);

        // The stream is as long as its shape says, and the bound on every shape holds.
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
        try std.testing.expectEqual(proof.stream.len, verifier.stream_scalars(shape));
        try std.testing.expectEqual(
            verified.keccak_scalars.end - verified.keccak_scalars.start,
            verifier.keccak_gkr.stream_scalars(shape.keccak),
        );
        try std.testing.expect(proof.stream.len <= verifier.stream_scalars_max);
        scalars += proof.stream.len;
        for (proof.merkle_openings) |paths| openings += paths.len;
    }
    try std.testing.expectEqual(count_expected, count);
    std.debug.print("verifier: {s}: {d} of {d} proofs decode, re-encode, verify and replay " ++
        "({d} scalars, {d} openings)\n", .{ set, count, count_expected, scalars, openings });
}

test "verifier: the fixtures decode, re-encode, verify and replay" {
    try verify_set("fixtures", fixtures_count);
}

test "verifier: the corpus decodes, re-encodes, verifies and replays" {
    try verify_set("corpus", corpus_count);
}

/// A proof whose stream can be changed: the stream copied out of the wire bytes.
const Tampered = struct {
    stream: []E,
    proof: Proof,

    fn init(gpa: std.mem.Allocator, proof: *const Proof) !Tampered {
        assert(proof.stream.len > 0);
        const stream = try gpa.alloc(E, proof.stream.len);
        @memcpy(stream, proof.stream);
        assert(stream[0].equal(proof.stream[0]));
        return .{
            .stream = stream,
            .proof = .{ .stream = stream, .merkle_openings = proof.merkle_openings },
        };
    }

    fn deinit(tampered: *Tampered, gpa: std.mem.Allocator) void {
        // The proof reads this stream, whole or a prefix of it.
        assert(tampered.proof.stream.len <= tampered.stream.len + 1);
        gpa.free(tampered.stream);
    }
};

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
        const proof = Proof.from_bytes(harness.proof_storage, case.wire).?;
        const summary = (try verifier.verify_execution(
            memory,
            &case.bytecode,
            &case.public_input,
            &proof,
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
        for (proof.stream, 0..) |scalar, position| {
            if (bytecode_value_position == null and scalar.equal(bytecode_value)) {
                bytecode_value_position = position;
            }
        }

        var tampered = try Tampered.init(gpa, &proof);
        defer tampered.deinit(gpa);
        const table = tampers(&summary, .{
            .stack_log = memory.layout.stack_log,
            .end = proof.stream.len,
            .bytecode_value = bytecode_value_position.?,
        });
        for (table) |tamper| {
            // A tamper that a few-bit grind after it lets through moves every later challenge and
            // fails elsewhere: each case takes the first tamper that reaches its check.
            var found = false;
            for (1..65) |delta| {
                const honest = tampered.stream[tamper.position];
                tampered.stream[tamper.position] = honest.add(.{ .c0 = 0, .c1 = delta });
                defer tampered.stream[tamper.position] = honest;
                const verdict = verifier.verify_execution(
                    memory,
                    &case.bytecode,
                    &case.public_input,
                    &tampered.proof,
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

test "verifier: flipped bits and truncations of a wire proof fail cleanly" {
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    const count = try harness.cases("fixtures") orelse return error.SkipZigTest;
    // More mutations where a verification is cheap.
    const flips_per_case: u32 = if (builtin.mode == .debug) 24 else 400;
    var prng: std.Random.DefaultPrng = .init(0x6c65_616e_564d);
    const random = prng.random();
    var undecodable: u32 = 0;
    var rejected: u32 = 0;
    for (0..count) |index| {
        errdefer std.debug.print("verifier: fixtures/{s} failed\n", .{harness.name(index)});
        var case: Case = undefined;
        try case.load(harness, "fixtures", harness.name(index));
        defer case.deinit(harness);

        for (0..flips_per_case) |flip| {
            // A third of the flips land in the header and the announced sizes, where the shape
            // of the whole proof is decided.
            const range = if (flip % 3 == 0) @min(case.wire.len, 256) else case.wire.len;
            const bit = random.uintLessThan(u64, range * 8);
            case.wire[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
            defer case.wire[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
            const proof = Proof.from_bytes(harness.proof_storage, case.wire) orelse {
                undecodable += 1;
                continue;
            };
            // What decodes is the one encoding of what it decodes to.
            try std.testing.expectEqualSlices(u8, case.wire, proof.to_bytes(harness.encoded));
            const both = verdicts(harness, &case, &proof);
            try std.testing.expect(std.meta.isError(both.verify));
            // A replay walks whatever decodes, to a summary or to an error, and never further
            // than the proof goes.
            both.replay catch {};
            rejected += 1;
        }
        for (0..flips_per_case / 4) |_| {
            const length = random.uintLessThan(u64, case.wire.len);
            const decoded = Proof.from_bytes(harness.proof_storage, case.wire[0..length]);
            try std.testing.expect(decoded == null);
            undecodable += 1;
        }
    }
    try std.testing.expectEqual(fixtures_count, count);
    try std.testing.expect(rejected > 0);
    std.debug.print("verifier: mutations: {d} refused by the decoder, {d} decoded and rejected, " ++
        "none accepted\n", .{ undecodable, rejected });
}

/// A copy of a proof's openings that can be changed, one path at a time.
const Reopened = struct {
    phases: [][]const MerklePath,
    paths: []MerklePath,
    siblings: []merkle_node,

    const merkle_node = verifier.merkle.Node;

    /// Copies the phases, the paths of `phase` and the siblings of its first path.
    fn init(gpa: std.mem.Allocator, proof: *const Proof, phase: u32) !Reopened {
        assert(phase < proof.merkle_openings.len);
        assert(proof.merkle_openings[phase].len > 0);
        const phases = try gpa.alloc([]const MerklePath, proof.merkle_openings.len + 1);
        errdefer gpa.free(phases);
        @memcpy(phases[0..proof.merkle_openings.len], proof.merkle_openings);
        const paths = try gpa.dupe(MerklePath, proof.merkle_openings[phase]);
        errdefer gpa.free(paths);
        const siblings = try gpa.dupe(merkle_node, paths[0].siblings);
        phases[phase] = paths;
        phases[proof.merkle_openings.len] = paths;
        return .{ .phases = phases, .paths = paths, .siblings = siblings };
    }

    fn deinit(reopened: *Reopened, gpa: std.mem.Allocator) void {
        assert(reopened.phases.len >= 2);
        assert(reopened.paths.len > 0);
        gpa.free(reopened.siblings);
        gpa.free(reopened.paths);
        gpa.free(reopened.phases);
    }
};

const Verdicts = struct { verify: verifier.Error!void, replay: verifier.Error!void };

fn verdicts(harness: *Harness, case: *const Case, proof: *const Proof) Verdicts {
    assert(proof.stream.len > 0);
    const memory = harness.memory;
    const program = &case.bytecode;
    const input = &case.public_input;
    var result: Verdicts = .{ .verify = {}, .replay = {} };
    if (verifier.verify_execution(memory, program, input, proof)) |_| {} else |err| {
        result.verify = err;
    }
    if (verifier.replay_unchecked(memory, program, input, proof)) |_| {} else |err| {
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
        const proof = Proof.from_bytes(harness.proof_storage, case.wire).?;
        var tampered = try Tampered.init(gpa, &proof);
        defer tampered.deinit(gpa);
        var position: u64 = index % stride;
        while (position < tampered.stream.len) : (position += stride) {
            const honest = tampered.stream[position];
            tampered.stream[position] = honest.add(.{ .c0 = 1, .c1 = 0 });
            defer tampered.stream[position] = honest;
            const verdict = verifier.verify_execution(
                harness.memory,
                &case.bytecode,
                &case.public_input,
                &tampered.proof,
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
    const proof = Proof.from_bytes(harness.proof_storage, case.wire).?;
    const phases = proof.merkle_openings.len;
    var tampered = try Tampered.init(gpa, &proof);
    defer tampered.deinit(gpa);
    const stream = tampered.stream;
    const last = stream.len - 1;

    // Checks: a replay skips them. The last tail scalar, which nothing after it reads.
    stream[last] = stream[last].add(E.one);
    var both = verdicts(harness, &case, &tampered.proof);
    try std.testing.expectEqual(error.WhirTerminal, both.verify);
    try both.replay;
    stream[last] = proof.stream[last];
    // The OOD sample's grinding nonce: a replay skips the grind, but the nonce moves every
    // later challenge, the query positions among them, and the paths are not at those.
    stream[10] = stream[10].add(E.one);
    both = verdicts(harness, &case, &tampered.proof);
    try std.testing.expectEqual(error.GrindingNonce, both.verify);
    try std.testing.expectEqual(error.MerkleOpeningPosition, both.replay);
    stream[10] = proof.stream[10];

    var reopened = try Reopened.init(gpa, &proof, 0);
    defer reopened.deinit(gpa);
    var changed: Proof = .{ .stream = proof.stream, .merkle_openings = reopened.phases[0..phases] };
    // A Merkle sibling: a replay hashes no path.
    reopened.siblings[0][0] ^= 1;
    reopened.paths[0].siblings = reopened.siblings;
    both = verdicts(harness, &case, &changed);
    try std.testing.expectEqual(error.MerkleRootMismatch, both.verify);
    try both.replay;

    // Reading the proof is not a check: both refuse a path of another shape or at another
    // position, a missing phase and a phase too many.
    reopened.paths[0].siblings = reopened.siblings[1..];
    both = verdicts(harness, &case, &changed);
    try std.testing.expectEqual(error.MerkleOpeningShape, both.verify);
    try std.testing.expectEqual(error.MerkleOpeningShape, both.replay);
    reopened.paths[0] = proof.merkle_openings[0][0];
    reopened.paths[0].leaf_index ^= 1;
    both = verdicts(harness, &case, &changed);
    try std.testing.expectEqual(error.MerkleOpeningPosition, both.verify);
    try std.testing.expectEqual(error.MerkleOpeningPosition, both.replay);
    reopened.paths[0] = proof.merkle_openings[0][0];
    changed.merkle_openings = reopened.phases[0 .. phases - 1];
    both = verdicts(harness, &case, &changed);
    try std.testing.expectEqual(error.MerkleOpeningMissing, both.verify);
    try std.testing.expectEqual(error.MerkleOpeningMissing, both.replay);
    changed.merkle_openings = reopened.phases[0 .. phases + 1];
    both = verdicts(harness, &case, &changed);
    try std.testing.expectEqual(error.MerkleNotConsumed, both.verify);
    try std.testing.expectEqual(error.MerkleNotConsumed, both.replay);

    // So is the stream's length, and so are the announced sizes.
    tampered.proof.stream = stream[0..last];
    both = verdicts(harness, &case, &tampered.proof);
    try std.testing.expectEqual(error.StreamExhausted, both.verify);
    try std.testing.expectEqual(error.StreamExhausted, both.replay);
    const longer = try gpa.alloc(E, stream.len + 1);
    defer gpa.free(longer);
    @memcpy(longer[0..stream.len], stream);
    longer[stream.len] = E.zero;
    tampered.proof.stream = longer;
    both = verdicts(harness, &case, &tampered.proof);
    try std.testing.expectEqual(error.StreamNotConsumed, both.verify);
    try std.testing.expectEqual(error.StreamNotConsumed, both.replay);
    tampered.proof.stream = stream;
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
        stream[change.position] = change.value;
        both = verdicts(harness, &case, &tampered.proof);
        try std.testing.expectEqual(change.expected, both.verify);
        try std.testing.expectEqual(change.expected, both.replay);
        stream[change.position] = proof.stream[change.position];
    }
    both = verdicts(harness, &case, &tampered.proof);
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
    const proof = Proof.from_bytes(harness.proof_storage, case.wire).?;

    // A memory sized for a bytecode of four instructions.
    const limits: verifier.Limits = .{ .bytecode_log_max = 2 };
    const buffer = try gpa.alignedAlloc(u8, .of(Memory), Memory.size(limits));
    defer gpa.free(buffer);
    const small = Memory.init(buffer, limits);
    try std.testing.expect(case.bytecode.len() > 4 << constants.bus_bits);
    try std.testing.expectError(
        error.LimitExceeded,
        verifier.verify_execution(small, &case.bytecode, &case.public_input, &proof),
    );
    try std.testing.expectError(
        error.LimitExceeded,
        verifier.replay_unchecked(small, &case.bytecode, &case.public_input, &proof),
    );
    // At exactly the bytecode's size it verifies.
    const log_exact = stdx.log2_exact(case.bytecode.len()).? - constants.bus_bits;
    const exact_limits: verifier.Limits = .{ .bytecode_log_max = log_exact };
    const exact_buffer = try gpa.alignedAlloc(u8, .of(Memory), Memory.size(exact_limits));
    defer gpa.free(exact_buffer);
    const exact = Memory.init(exact_buffer, exact_limits);
    _ = try verifier.verify_execution(exact, &case.bytecode, &case.public_input, &proof);
}
