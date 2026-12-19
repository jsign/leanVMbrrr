//! The Keccak reduction alone, on a batch of random permutations, as upstream's `hash_batch`
//! benchmark runs its own:
//!
//!     zig build bench:keccak-gkr -- [n_log] [--threads n] [--repeat k] [--instances i]
//!
//! A pass is what the prover's "Keccak reduction" stage does: the witness rebuilt from the
//! committed states, then `prove` on a fresh transcript after the output claim. The committed
//! states are made once, at startup, and every buffer is taken then. Each pass prints its time,
//! the parts `prove` reports, and a checksum of the stream, which must be the same on every pass
//! and at every worker count.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/benches/hash_batch.rs` and `batch_bench.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const constants = @import("../constants.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const keccak_gkr = @import("../keccak_gkr/keccak_gkr.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const topology = @import("../parallel/topology.zig");
const Arena = @import("../memory/arena.zig");
const product_kernel = @import("../kernels/keccak_gkr_product.zig");
const skip_kernel = @import("../kernels/keccak_gkr_skip.zig");
const bits_kernel = @import("../kernels/keccak_gkr_bits.zig");
const power_kernel = @import("../kernels/keccak_gkr_power.zig");
const rows_kernel = @import("../kernels/keccak_gkr_rows.zig");
const basis_file = @import("../keccak_gkr/basis.zig");
const bit_fold = @import("../primitives/bit_fold.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Shape = keccak_gkr.Shape;
const Witness = keccak_gkr.Witness;
const linux = std.os.linux;

const n_log_default = 14;
const n_log_max = 22;
const repeat_max = 64;
const depth = 12;

const usage =
    \\usage: zig build bench:keccak-gkr -- [n_log] [--threads n] [--repeat k] [--instances i]
    \\  n_log: log2 of the batch, 9 to 22 (default 14)
    \\  --instances: permutations with an input, the rest padding (default all)
    \\  --threads: workers, 0 for one per physical core (default 0)
    \\  --repeat: measured passes after the warm-up, 1 to 64 (default 3)
    \\
;

const Arguments = struct {
    n_log: u32 = n_log_default,
    threads: u32 = 0,
    repeat: u32 = 3,
    instances: ?u64 = null,
};

fn parse(arguments: []const []const u8) error{Usage}!Arguments {
    assert(arguments.len >= 1);
    var result: Arguments = .{};
    var index: u32 = 1;
    while (index < arguments.len) : (index += 1) {
        const argument = arguments[index];
        if (std.mem.eql(u8, argument, "--instances")) {
            index += 1;
            if (index >= arguments.len) return error.Usage;
            result.instances = std.fmt.parseInt(u64, arguments[index], 10) catch return error.Usage;
            continue;
        }
        if (std.mem.eql(u8, argument, "--threads") or std.mem.eql(u8, argument, "--repeat")) {
            index += 1;
            if (index >= arguments.len) return error.Usage;
            const value = std.fmt.parseInt(u32, arguments[index], 10) catch return error.Usage;
            if (argument[2] == 't') result.threads = value else result.repeat = value;
            continue;
        }
        result.n_log = std.fmt.parseInt(u32, argument, 10) catch return error.Usage;
    }
    if (result.n_log < constants.keccak_steps_log_min or result.n_log > n_log_max) {
        return error.Usage;
    }
    if (result.threads > Pool.workers_max) return error.Usage;
    if (result.instances) |count| {
        if (count > @as(u64, 1) << @intCast(result.n_log)) return error.Usage;
    }
    if (result.repeat == 0 or result.repeat > repeat_max) return error.Usage;
    assert(result.n_log >= constants.keccak_steps_log_min);
    return result;
}

const Bench = struct {
    shape: Shape,
    pool: Pool,
    arena: Arena,
    committed: []K,
    blocks: []align(64) u64,
    stream: []u8,
    block_weights: []E,
    inputs: []keccak.State,
    instances: u64,

    fn init(bench: *Bench, gpa: std.mem.Allocator, io: std.Io, arguments: Arguments) !void {
        const n = @as(u64, 1) << @intCast(arguments.n_log);
        bench.shape = Shape.init(n, depth);
        var cpus_buffer: [Pool.workers_max]u32 = undefined;
        const cpus = try topology.physical_cpus(io, &cpus_buffer);
        const cores: u32 = @intCast(cpus.len);
        const workers = if (arguments.threads == 0) cores else arguments.threads;
        const pinned = workers <= cpus.len;
        const pinned_cpus = if (pinned) cpus[0..workers] else &.{};
        try bench.pool.init(.{ .worker_count = workers, .cpus = pinned_cpus });
        const arena_bytes = keccak_gkr.prove_arena_bytes(bench.shape, workers) +
            Witness.arena_bytes(workers) + (1 << 24);
        try bench.arena.init(.{ .bytes = arena_bytes });
        bench.arena.prefault(&bench.pool);
        bench.instances = arguments.instances orelse n;
        bench.inputs = try gpa.alloc(keccak.State, bench.instances);
        var seed: u64 = 1;
        for (bench.inputs) |*input| {
            for (input) |*lane| lane.* = next(&seed);
        }
        bench.committed = try gpa.alloc(K, @as(u64, 1) << @intCast(bench.shape.stack_log()));
        @memset(bench.committed, K.zero);
        const states = bench.committed[0 .. bench.shape.slots() * n];
        keccak_gkr.commit_states(&bench.pool, &bench.arena, bench.shape, bench.inputs, states);
        const blocks_words = Witness.blocks_words(bench.shape, bench.instances);
        bench.blocks = try gpa.alignedAlloc(u64, .fromByteUnits(64), blocks_words);
        @memset(bench.blocks, 0);
        assert(bench.instances <= n);
        const scalars = verifier_keccak.stream_scalars(bench.shape.keccak_shape());
        bench.stream = try gpa.alloc(u8, 2 * 24 * (scalars + 64));
        const slot_bits = @as(u64, 64) << @intCast(bench.shape.slot_log());
        bench.block_weights = try gpa.alloc(E, slot_bits);
        @memset(bench.block_weights, E.zero);
        assert(bench.arena.used == 0);
    }

    /// One pass: the witness rebuilt, then the reduction. Returns the nanoseconds, and fills
    /// `timings` and the stream's checksum.
    fn pass(bench: *Bench, timings: *keccak_gkr.Timings, checksum: *u64) u64 {
        const shape = bench.shape;
        assert(bench.arena.used == 0);
        const start = now();
        var witness: Witness = undefined;
        witness.from_committed(&bench.pool, &bench.arena, .{
            .shape = shape,
            .instances = bench.instances,
            .committed = bench.committed,
            .blocks = bench.blocks,
        });
        const witness_ns = now() - start;
        var state: ProverState = undefined;
        state.init(.{
            .fiat_shamir_iv = keccak.keccak256("keccak-gkr-bench"),
            .public_input = keccak.Digest.zero,
            .stream = bench.stream,
            .pool = &bench.pool,
        });
        var instance: [constants.table_log_max]E = undefined;
        state.samples(instance[0..shape.n_log]);
        // A claim on the outputs, not the true one: the reduction's work does not depend on it.
        var weights: [verifier_keccak.bits]E = undefined;
        for (&weights, 0..) |*weight, j| weight.* = .{ .c0 = j + 1, .c1 = 7, .c2 = 3 };
        const value: E = .{ .c0 = 1, .c1 = 2, .c2 = 3 };
        state.add_scalar(value);
        const output: keccak_gkr.OutputClaim = .{
            .instance = instance[0..shape.n_log],
            .weights = &weights,
            .value = value,
            .block_weights = bench.block_weights,
        };
        var opening: keccak_gkr.Opening = undefined;
        timings.* = .{};
        keccak_gkr.prove(&witness, &bench.pool, &bench.arena, &state, .{
            .committed = bench.committed,
            .output = &output,
            .timings = timings,
        }, &opening);
        const elapsed = now() - start;
        timings.witness_ns = witness_ns;
        var hash: u64 = 0;
        for (state.stream[0..state.stream_len]) |byte| {
            hash = (hash ^ byte) *% 0x100_0000_01b3;
        }
        checksum.* = hash;
        assert(bench.arena.used == 0);
        return elapsed;
    }
};

/// SplitMix64.
fn next(seed: *u64) u64 {
    const before = seed.*;
    seed.* +%= 0x9e37_79b9_7f4a_7c15;
    assert(seed.* != before);
    var z = seed.*;
    z = (z ^ (z >> 30)) *% 0xbf58_476d_1ce4_e5b9;
    z = (z ^ (z >> 27)) *% 0x94d0_49bb_1331_11eb;
    assert(seed.* -% before == 0x9e37_79b9_7f4a_7c15);
    return z ^ (z >> 31);
}

fn now() u64 {
    var time: linux.timespec = undefined;
    const result = linux.clock_gettime(.MONOTONIC, &time);
    assert(result == 0);
    assert(time.sec >= 0);
    return @as(u64, @intCast(time.sec)) * std.time.ns_per_s + @as(u64, @intCast(time.nsec));
}

fn ms(nanoseconds: u64) f64 {
    const result = @as(f64, @floatFromInt(nanoseconds)) / 1e6;
    assert(result >= 0);
    assert(nanoseconds > 0 or result == 0);
    return result;
}

/// `kernels`: each kernel of a layer's passes on one random block, in microseconds per block.
const Kernels = struct {
    const iterations = 200;
    const bits = verifier_keccak.bits;

    block: *[keccak_gkr.witness.block_len]u64,
    weights: *[bits]E,
    words: *[3][bits]u64,
    table_rows: []u64,
    basis: basis_file.Basis,
    field: power_kernel.Field,
    seed: u64,

    fn run(gpa: std.mem.Allocator) !void {
        var k: Kernels = undefined;
        k.seed = 3;
        k.block = try gpa.create([keccak_gkr.witness.block_len]u64);
        for (k.block) |*word| word.* = next(&k.seed);
        k.weights = try gpa.create([bits]E);
        for (k.weights) |*weight| {
            weight.* = .{ .c0 = next(&k.seed), .c1 = next(&k.seed), .c2 = next(&k.seed) };
        }
        k.words = try gpa.create([3][bits]u64);
        for (k.words) |*limb| {
            for (limb) |*word| word.* = next(&k.seed);
        }
        k.table_rows = try gpa.alloc(u64, 12 * bits);
        assert(k.table_rows.len == 4 * 3 * bits);
        assert(k.seed != 3);
        try k.product(gpa);
        try k.skip(gpa);
        try k.tables(gpa);
    }

    fn product(k: *Kernels, gpa: std.mem.Allocator) !void {
        const groups = try gpa.create(product_kernel.Groups);
        assert(k.block.len == product_kernel.block_len);
        assert(k.weights.len == product_kernel.bits);
        var start = now();
        for (0..iterations) |_| product_kernel.groups_init(groups, k.weights);
        report("product: groups init", start, iterations);
        const payloads = try gpa.create([bits]product_kernel.Part);
        const rows = try gpa.create([192]product_kernel.Part);
        const sums = try gpa.create([product_kernel.payload_bits]product_kernel.Wide);
        @memset(sums, product_kernel.wide_zero);
        start = now();
        for (0..iterations) |_| product_kernel.block_payloads(k.block, payloads);
        report("product: payloads", start, iterations);
        start = now();
        for (0..iterations) |_| product_kernel.add_rows(groups, payloads, rows);
        report("product: buckets", start, iterations);
        start = now();
        for (0..iterations) |_| product_kernel.add_weighted(rows, k.weights[5], sums);
        report("product: weighted", start, iterations);
        std.mem.doNotOptimizeAway(sums);
    }

    fn skip(k: *Kernels, gpa: std.mem.Allocator) !void {
        const skip_block = try gpa.create(skip_kernel.Skip);
        assert(k.words.len == 3);
        assert(k.words[0].len == bits);
        var start = now();
        for (0..iterations) |_| skip_kernel.run(skip_block, k.block, k.words);
        report("skip: block", start, iterations);
        std.mem.doNotOptimizeAway(skip_block);
        const basis_tables = try gpa.alloc(bit_fold.Table, basis_file.tables_count);
        const s: E = .{ .c0 = next(&k.seed), .c1 = next(&k.seed), .c2 = next(&k.seed) | 1 };
        start = now();
        for (0..iterations) |_| k.basis.init(basis_tables, s);
        report("basis: init", start, iterations);
        k.field = power_kernel.Field.init(k.basis.to_poly(s.power(192)));
    }

    fn tables(k: *Kernels, gpa: std.mem.Allocator) !void {
        const maps = try gpa.create(rows_kernel.RowMaps);
        assert(k.field.modulus[0] != 0 or k.field.modulus[1] != 0 or k.field.modulus[2] != 0);
        assert(k.table_rows.len >= 4 * 3 * bits);
        var fold: [3][rows_kernel.RowMaps.group]u64 = undefined;
        for (&fold) |*limb| {
            for (limb) |*word| word.* = next(&k.seed);
        }
        var start = now();
        for (0..iterations) |_| maps.init(&k.field, &fold);
        report("row maps: init", start, iterations);
        start = now();
        for (0..iterations) |_| maps.rows(k.block, k.table_rows, 4);
        report("row maps: block", start, iterations);
        const row = 3 * bits;
        const split_weights = try gpa.alloc(u64, 3 * row);
        power_kernel.split_row(&k.field, k.table_rows[0..row], bits, split_weights);
        var sources: [25][2]u32 = undefined;
        for (&sources, 0..) |*source, lane| {
            const along = verifier_keccak.along;
            source.* = .{ along(@intCast(64 * lane), 1), along(@intCast(64 * lane), 2) };
        }
        const rows = k.table_rows;
        const quad: power_kernel.Quad = .{
            .a = split_weights,
            .c = rows[row..][0..row],
            .rows = .{
                rows[0..row],             rows[row..][0..row],
                rows[2 * row ..][0..row], rows[3 * row ..][0..row],
            },
            .width = bits,
            .run = 64,
            .sources = &sources,
        };
        var check: u64 = 0;
        start = now();
        for (0..iterations) |_| check ^= power_kernel.quad_sums(&k.field, &quad)[3][1];
        report("tables: quad sums", start, iterations);
        std.mem.doNotOptimizeAway(&check);
    }
};

fn report(name: []const u8, start: u64, iterations: u64) void {
    assert(name.len > 0);
    assert(iterations > 0);
    const elapsed = now() - start;
    const per_block = @as(f64, @floatFromInt(elapsed)) / @as(f64, @floatFromInt(iterations)) / 1e3;
    std.debug.print("  {s:<24} {d:9.1} us per block\n", .{ name, per_block });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(allocator);
    if (argv.len == 2 and std.mem.eql(u8, argv[1], "kernels")) return Kernels.run(allocator);
    const arguments = parse(argv) catch {
        std.debug.print(usage, .{});
        std.process.exit(2);
    };
    assert(arguments.repeat >= 1);
    assert(arguments.repeat <= repeat_max);
    const bench = try allocator.create(Bench);
    try bench.init(allocator, init.io, arguments);
    std.debug.print("keccak reduction, 2^{d} permutations, depth {d}, {d} workers\n", .{
        arguments.n_log, depth, bench.pool.worker_count,
    });
    var timings: keccak_gkr.Timings = undefined;
    var checksum: u64 = 0;
    _ = bench.pass(&timings, &checksum);
    const first = checksum;
    var total: u64 = 0;
    for (0..arguments.repeat) |_| {
        const elapsed = bench.pass(&timings, &checksum);
        total += elapsed;
        if (checksum != first) std.debug.print("the stream changed between passes\n", .{});
        std.debug.print(
            "  {d:8.1} ms: witness {d:.1}, outputs {d:.1}, product {d:.1}, skip {d:.1}, " ++
                "tables {d:.1}, tail {d:.1}, positions {d:.1}, openings {d:.1}\n",
            .{
                ms(elapsed),            ms(timings.witness_ns),   ms(timings.outputs_ns),
                ms(timings.product_ns), ms(timings.skip_ns),      ms(timings.tables_ns),
                ms(timings.tail_ns),    ms(timings.positions_ns), ms(timings.openings_ns),
            },
        );
    }
    std.debug.print("  mean {d:.1} ms, stream checksum {x:0>16}\n", .{
        ms(total / arguments.repeat), checksum,
    });
    bench.arena.deinit();
    bench.pool.deinit();
}

comptime {
    assert(n_log_max <= constants.table_log_max);
    assert(n_log_default >= constants.keccak_steps_log_min);
    _ = multilinear;
}
