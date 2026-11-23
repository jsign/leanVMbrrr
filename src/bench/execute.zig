//! The interpreter alone: `vm.execute` on the benchmark workloads, as a proof's `Execute program`
//! stage runs it, a few times after a discarded warm-up run.
//!
//!     zig build bench:execute -- [workload] [--repeat k]
//!
//! Without a workload it runs all six. Each line has the fastest run, the mean, and the
//! nanoseconds a cycle of the fastest. Every run must end with the cycles of upstream's
//! (`run.bin`). The interpreter is serial, so the process is pinned to the first physical core,
//! where `bench:prove` runs it too.
//!
//! Upstream: the `Execute program` span of `crates/experimental_prover/lean_vm_core/src/prover.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const vm = @import("../vm/vm.zig");
const Pool = @import("../parallel/pool.zig");
const topology = @import("../parallel/topology.zig");
const workload_file = @import("workload.zig");
const assert = stdx.assert;
const Io = std.Io;
const Name = workload_file.Name;
const Workload = workload_file.Workload;

const names_count = workload_file.names_count;
/// The most measured runs of a workload.
const repeat_max = 64;
const arguments_max = 4;

const usage =
    \\usage: zig build bench:execute -- [workload] [--repeat k]
    \\  workload: xmss1400, sphincs500, blobs32, recursion2, recursion16 or fibonacci2m
    \\    (default: all six)
    \\  --repeat: measured runs after the warm-up, 1 to 64 (default 5)
    \\
;

const Arguments = struct {
    /// Null for every workload.
    name: ?Name = null,
    repeat: u32 = 5,
};

fn parse(arguments: []const []const u8) error{Usage}!Arguments {
    if (arguments.len < 1 or arguments.len > arguments_max) return error.Usage;
    var result: Arguments = .{};
    var index: u32 = 1;
    while (index < arguments.len) : (index += 1) {
        const argument = arguments[index];
        if (std.mem.eql(u8, argument, "--repeat")) {
            if (index + 1 >= arguments.len) return error.Usage;
            index += 1;
            result.repeat = std.fmt.parseInt(u32, arguments[index], 10) catch return error.Usage;
        } else if (result.name == null) {
            result.name = std.meta.stringToEnum(Name, argument) orelse return error.Usage;
        } else return error.Usage;
    }
    if (result.repeat < 1 or result.repeat > repeat_max) return error.Usage;
    assert(index == arguments.len);
    return result;
}

/// The fastest and the mean of a workload's measured runs, in nanoseconds.
const Timing = struct {
    fastest_ns: u64,
    mean_ns: u64,
};

/// One discarded run, then `repeat` measured ones, each checked against upstream's cycles.
fn measure(io: Io, workload: *Workload, repeat: u32) !Timing {
    assert(repeat >= 1);
    assert(repeat <= repeat_max);
    var fastest_ns: u64 = std.math.maxInt(u64);
    var total_ns: u64 = 0;
    var index: u32 = 0;
    while (index <= repeat) : (index += 1) {
        var execution: vm.Execution = undefined;
        const start = Io.Timestamp.now(io, .awake);
        try vm.execute(&execution, &.{
            .program = &workload.compiled,
            .witness = workload.witness,
            .public_input = workload.public_input,
            .storage = &workload.storage,
            .gpow = &workload.gpow,
        });
        const elapsed_ns: u64 = @intCast(start.untilNow(io, .awake).nanoseconds);
        if (execution.cycles != workload.stats.cycles) return error.CyclesDiffer;
        if (index == 0) continue;
        fastest_ns = @min(fastest_ns, elapsed_ns);
        total_ns += elapsed_ns;
    }
    assert(fastest_ns <= total_ns);
    return .{ .fastest_ns = fastest_ns, .mean_ns = total_ns / repeat };
}

fn milliseconds(nanoseconds: u64) f64 {
    const result = @as(f64, @floatFromInt(nanoseconds)) / std.time.ns_per_ms;
    assert(result >= 0);
    return result;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(allocator);
    const arguments = parse(argv) catch {
        std.debug.print(usage, .{});
        std.process.exit(2);
    };
    var cpus_buffer: [Pool.workers_max]u32 = undefined;
    const cpus = try topology.physical_cpus(init.io, &cpus_buffer);
    // A pool of one worker starts no thread: it only pins this one.
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 1, .cpus = cpus[0..1] });
    defer pool.deinit();
    const workload = try allocator.create(Workload);
    try workload.init(allocator);

    std.debug.print("bench: vm.execute pinned to CPU {d}, 1 warm-up and {d} measured runs\n", .{
        cpus[0], arguments.repeat,
    });
    std.debug.print("  {s:<12} {s:>10} {s:>10} {s:>12}\n", .{
        "workload", "fastest ms", "mean ms", "ns a cycle",
    });
    for (0..names_count) |index| {
        const name: Name = @fromBackingInt(@intCast(index));
        if (arguments.name) |only| if (only != name) continue;
        try workload.load(.{ .gpa = init.gpa, .io = init.io, .name = name });
        const timing = try measure(init.io, workload, arguments.repeat);
        const cycles: f64 = @floatFromInt(workload.stats.cycles);
        std.debug.print("  {s:<12} {d:>10.1} {d:>10.1} {d:>12.1}\n", .{
            @tagName(name),
            milliseconds(timing.fastest_ns),
            milliseconds(timing.mean_ns),
            @as(f64, @floatFromInt(timing.fastest_ns)) / cycles,
        });
    }
    assert(pool.worker_count == 1);
}
