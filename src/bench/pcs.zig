//! The polynomial commitment alone: `commit` and `open` of a stack of a benchmark workload's
//! shape, a few times, at a worker count.
//!
//!     zig build bench:pcs -- [--log-n n] [--lanes l] [--rate r] [--threads t] [--repeat k]
//!
//! The default shape is xmss1300's opening: `2^26` words, 43 committed lanes, rate 1/4. The stack
//! is SplitMix64 words with runs of equal blocks, and the claims are shaped like the prover's:
//! columns of a lane and slices of one, at shared points, the whole stack, and a ring claim over
//! two lanes. The transcript is seeded with fixed bytes. The work matches a proof's in kind, not
//! the bytes of any proof: `zig build test -Dsubsystem=pcs` pins those.
//!
//! Upstream: `crates/experimental_prover/pcs/benches/throughput.rs`, which measures the same two.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const pcs = @import("../pcs/pcs.zig");
const prover_pcs = @import("../prover/pcs.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const topology = @import("../parallel/topology.zig");
const Arena = @import("../memory/arena.zig");
const testing = @import("../primitives/testing.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const linux = std.os.linux;

/// The claims of the instance: four points, each over a lane and over slices of it.
const claims_count = 128;
const usage = "usage: bench-pcs [--log-n n] [--lanes l] [--rate r] [--threads t] [--repeat k]\n";
const stream_max = @import("../verifier/verifier.zig").stream_bytes_max;

const Arguments = struct {
    log_n: u32 = 26,
    lanes: u32 = 43,
    rate: u32 = 2,
    threads: u32 = 0,
    repeat: u32 = 3,
};

fn parse(argv: []const [:0]const u8) !Arguments {
    assert(argv.len >= 1);
    var result: Arguments = .{};
    var i: usize = 1;
    while (i + 1 < argv.len) : (i += 2) {
        const value = try std.fmt.parseInt(u32, argv[i + 1], 10);
        const name = argv[i];
        if (std.mem.eql(u8, name, "--log-n")) {
            result.log_n = value;
        } else if (std.mem.eql(u8, name, "--lanes")) {
            result.lanes = value;
        } else if (std.mem.eql(u8, name, "--rate")) {
            result.rate = value;
        } else if (std.mem.eql(u8, name, "--threads")) {
            result.threads = value;
        } else if (std.mem.eql(u8, name, "--repeat")) {
            result.repeat = value;
        } else return error.Usage;
    }
    if (i != argv.len) return error.Usage;
    if (result.lanes < 4 or result.lanes > 64) return error.Usage;
    if (result.log_n < 16 or result.log_n > 30) return error.Usage;
    if (result.threads > Pool.workers_max) return error.Usage;
    assert(result.rate >= 1);
    return result;
}

const Instance = struct {
    shape: pcs.Shape,
    stack: []K,
    points: []E,
    claims: [claims_count]pcs.StackClaim,
    ring_points: [1][]const E,
    ring: pcs.RingSwitchOpen,

    fn init(target: *Instance, allocator: std.mem.Allocator, arguments: Arguments) !void {
        // The claims take slices of a lane two variables short of it.
        assert(arguments.log_n >= prover_pcs.log_batch + 2);
        const lane_vars = arguments.log_n - prover_pcs.log_batch;
        const lane_words = @as(u64, 1) << @intCast(lane_vars);
        target.shape = .{ .log_n = arguments.log_n, .log_inv_rate = arguments.rate };
        target.stack = try allocator.alloc(K, arguments.lanes * lane_words);
        var state: u64 = 0x7063735f62656e63;
        for (target.stack, 0..) |*word, i| {
            // A run of equal blocks of 1024 words in every fourth group, as padding repeats.
            const block = i / 1024;
            const repeat = block % 16 > 12;
            word.* = if (repeat) target.stack[i - 1024] else .{ .word = testing.next_word(&state) };
        }
        target.points = try allocator.alloc(E, 8 * arguments.log_n);
        for (target.points) |*value| value.* = testing.next_element(&state);
        for (&target.claims, 0..) |*claim, c| {
            // Point `c % 4` over lane `c / 4`, or over a slice of it.
            const lane = (c / 4) % arguments.lanes;
            const vars = if (c % 8 < 4) lane_vars else lane_vars - 2;
            const point = target.points[(c % 4) * arguments.log_n ..][0..vars];
            claim.* = .{ .offset = lane * lane_words, .low_point = point };
        }
        const whole = target.points[4 * arguments.log_n ..][0..arguments.log_n];
        target.claims[claims_count - 1] = .{ .offset = 0, .low_point = whole };
        target.ring_points[0] = target.points[5 * arguments.log_n ..][0 .. lane_vars + 1];
        target.ring = .{ .offset = 2 * lane_words, .points = &target.ring_points };
        assert(arguments.lanes >= 4);
    }
};

fn now() u64 {
    var time: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &time);
    assert(time.sec >= 0);
    assert(time.nsec >= 0);
    return @as(u64, @intCast(time.sec)) * std.time.ns_per_s + @as(u64, @intCast(time.nsec));
}

/// The arena's bound for the instance: the commitment's memory, then the most of what commit and
/// open push above it.
fn bound_bytes(instance: *const Instance, lanes_count: u32, worker_count: u32) u64 {
    assert(worker_count >= 1);
    assert(lanes_count >= 4);
    const base = prover_pcs.commit_memory_bytes(instance.stack.len, instance.shape, worker_count);
    const commit = prover_pcs.commit_arena_bytes(instance.stack.len, instance.shape, worker_count);
    const open = prover_pcs.open_arena_bytes(.{
        .log_n = instance.shape.log_n,
        .log_inv_rate = instance.shape.log_inv_rate,
        .lanes_count = lanes_count,
        .claims_count = claims_count,
        .rings_count = 1,
    }, worker_count);
    return base + @max(commit, open);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(allocator);
    const arguments = parse(argv) catch {
        std.debug.print(usage, .{});
        std.process.exit(2);
    };
    const instance = try allocator.create(Instance);
    try instance.init(allocator, arguments);
    var cpus_buffer: [Pool.workers_max]u32 = undefined;
    const cpus = try topology.physical_cpus(init.io, &cpus_buffer);
    const worker_count: u32 = if (arguments.threads == 0) @intCast(cpus.len) else arguments.threads;
    assert(worker_count >= 1);
    assert(worker_count <= Pool.workers_max);
    const pool = try allocator.create(Pool);
    try pool.init(.{ .worker_count = worker_count, .cpus = cpus[0..@min(worker_count, cpus.len)] });
    defer pool.deinit();
    const bound = bound_bytes(instance, arguments.lanes, worker_count);
    const arena = try allocator.create(Arena);
    try arena.init(.{ .bytes = bound });
    defer arena.deinit();
    arena.prefault(pool);
    const ratio = @as(u32, 1) << @intCast(arguments.rate);
    const bound_gib = @as(f64, @floatFromInt(bound)) / (1 << 30);
    const header = "bench-pcs: log_n {d} rate 1/{d} lanes {d}, {d} workers, " ++
        "arena bound {d:.3} GiB\n";
    std.debug.print(header, .{
        arguments.log_n, ratio, arguments.lanes, worker_count, bound_gib,
    });
    const stream = try allocator.alloc(u8, stream_max);
    const openings = try allocator.create(pcs.Openings);
    for (0..arguments.repeat + 1) |pass| {
        const resources: Resources = .{
            .pool = pool,
            .arena = arena,
            .stream = stream,
            .openings = openings,
        };
        const times = prove(instance, resources);
        std.debug.print("pass {d}: commit {d:.1} ms, open {d:.1} ms, arena peak {d:.3} GiB\n", .{
            pass, times[0], times[1], @as(f64, @floatFromInt(arena.used_max)) / (1 << 30),
        });
        assert(arena.used_max <= bound);
    }
}

const Resources = struct { pool: *Pool, arena: *Arena, stream: []u8, openings: *pcs.Openings };

/// One commit and open of the instance, their times in milliseconds.
fn prove(instance: *const Instance, resources: Resources) [2]f64 {
    const arena = resources.arena;
    assert(arena.used == 0);
    assert(instance.stack.len > 0);
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = keccak.keccak256("bench-pcs"),
        .public_input = keccak.Digest.zero,
        .stream = resources.stream,
        .pool = resources.pool,
    });
    const context: pcs.Context = .{ .state = &state, .pool = resources.pool, .arena = arena };
    arena.used_max = 0;
    const workers = resources.pool.worker_count;
    const memory = pcs.commit_memory(arena, instance.stack.len, instance.shape, workers);
    var committed: pcs.Committed = undefined;
    const start = now();
    pcs.commit(&context, &committed, instance.stack, instance.shape, &memory);
    const middle = now();
    resources.openings.init();
    const claims: pcs.Claims = .{ .points = &instance.claims, .ring = &instance.ring };
    pcs.open(&context, &committed, instance.stack, &claims, resources.openings);
    const end = now();
    arena.release(.{ .used = 0 });
    const commit_ms = @as(f64, @floatFromInt(middle - start)) / 1e6;
    return .{ commit_ms, @as(f64, @floatFromInt(end - middle)) / 1e6 };
}
