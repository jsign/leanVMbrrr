//! The prover on one of upstream's six benchmark workloads, measured as upstream's benchmark
//! measures its own:
//!
//!     zig build bench:prove -- <workload> [--threads n] [--repeat k] [--cooldown s]
//!
//! Every buffer is taken at startup: the workload's (`workload.zig`), and an arena of the size
//! `arena_bytes` gives for the run's layout, on huge pages and prefaulted by the pool's workers.
//! Nothing is allocated during a proof. One discarded warm-up pass comes first, then `repeat`
//! measured passes, each after `cooldown` seconds idle. Every proof must be upstream's
//! `proof.bin` byte for byte, and the verifier must accept it. Verification is then timed
//! `repeat` times on the last proof.
//!
//! The report is upstream's lines, then each stage of the last pass next to upstream's on the
//! reference machine (`baselines`). Peak memory is the process's peak resident set, as upstream
//! reports it.
//!
//! `--threads 0`, the default, is one worker per physical core, each pinned to its core.
//! `--threads n` pins `n` workers to the first `n` physical cores, and leaves them unpinned when
//! there are fewer cores. `--threads 1` is strictly sequential.
//!
//! Upstream: `bench/src/main.rs`, `bench/src/benchmark.rs`, `bench/src/fibonacci.rs`,
//! `bench/src/report.rs`, and `Plan::warm_then_measure` and `mean_and_ci` of
//! `crates/bench_harness/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const isa = @import("../isa/isa.zig");
const prove_file = @import("../prover/prove.zig");
const Pool = @import("../parallel/pool.zig");
const topology = @import("../parallel/topology.zig");
const Arena = @import("../memory/arena.zig");
const workload_file = @import("workload.zig");
const assert = stdx.assert;
const Io = std.Io;
const Name = workload_file.Name;
const Workload = workload_file.Workload;
const Proved = prove_file.Proved;
const Stage = prove_file.Stage;
const linux = std.os.linux;

const stages_count = prove_file.stages_count;
const names_count = workload_file.names_count;
/// The most measured passes, and the longest cooldown.
const repeat_max = 64;
const cooldown_seconds_max = 600;
const arguments_max = 9;
const gib: f64 = 1 << 30;
const mib: f64 = 1 << 20;

const usage =
    \\usage: zig build bench:prove -- <workload> [options]
    \\  workload: xmss1300, sphincs500, blobs32, recursion2, recursion16 or fibonacci2m
    \\  --threads n: workers, 0 for one per physical core (default 0)
    \\  --repeat k: measured passes after the warm-up, 1 to 64 (default 1)
    \\  --cooldown s: idle seconds before each measured pass (default 2)
    \\  --low-memory: lower peak memory, slower proving
    \\
;

/// What upstream's benchmark proves for each workload, as its report names it. Upstream:
/// `run_aggregation`, `run_recursion` and `run_fibonacci`.
const Shape = struct {
    title: []const u8,
    signatures: u32 = 0,
    blobs: u32 = 0,
};

const shapes = [names_count]Shape{
    .{ .title = "\naggregation, 1,300 leanXMSS signatures", .signatures = 1300 },
    .{ .title = "\naggregation, 500 leanSPHINCS signatures", .signatures = 500 },
    .{ .title = "\naggregation, 32 blobs", .blobs = 32 },
    .{ .title = "\nrecursion 2\u{2192}1, over leaves of 1,300 leanXMSS signatures, " ++
        "leaf rate = 1/4, recursion rate = 1/2" },
    .{ .title = "\nrecursion 16\u{2192}1, over leaves of 1,300 leanXMSS signatures, " ++
        "leaf rate = 1/4, recursion rate = 1/2" },
    .{ .title = "Fibonacci (in the exponent, i.e. modulo 2^64 - 1), N = 2,000,000" },
};

/// A blob is `lean_da::BLOB_SYMBOLS` symbols of 16 bytes: 128 KiB.
const blob_bytes = 128 * 1024;

/// Upstream's stages, in milliseconds, from the tracing tree of its last pass on the reference
/// machine. A row per stage in `Stage` order, a column per workload in `Name` order.
/// `docs/baseline.md` predates `recursion16`, so its column is `not_measured`.
const Baseline = struct {
    label: []const u8,
    milliseconds: [stages_count][names_count]u32,
};

const not_measured = 0;

const baselines = [_]Baseline{
    .{ .label = "experimental, all", .milliseconds = .{
        .{ 105, 134, 106, 27, not_measured, 46 },
        .{ 65, 95, 96, 13, not_measured, 34 },
        .{ 793, 669, 817, 130, not_measured, 294 },
        .{ 346, 572, 584, 109, not_measured, 300 },
        .{ 104, 205, 274, 31, not_measured, 128 },
        .{ 1290, 1100, 370, 85, not_measured, 11 },
        .{ 685, 909, 1040, 160, not_measured, 358 },
    } },
    .{ .label = "experimental, 1", .milliseconds = .{
        .{ 679, 540, 346, 33, not_measured, 45 },
        .{ 188, 242, 142, 24, not_measured, 46 },
        .{ 4760, 4170, 4190, 621, not_measured, 1940 },
        .{ 1400, 2440, 2120, 439, not_measured, 1260 },
        .{ 220, 411, 475, 63, not_measured, 230 },
        .{ 6980, 6900, 1900, 378, not_measured, 12 },
        .{ 3970, 4810, 4670, 635, not_measured, 1880 },
    } },
    .{ .label = "stable, all", .milliseconds = .{
        .{ 202, 279, 166, 33, not_measured, 91 },
        .{ 199, 203, 192, 29, not_measured, 82 },
        .{ 1620, 1520, 1540, 209, not_measured, 614 },
        .{ 431, 860, 825, 158, not_measured, 400 },
        .{ 215, 329, 371, 40, not_measured, 133 },
        .{ 6840, 7160, 2110, 454, not_measured, 67 },
        .{ 1170, 1590, 1660, 229, not_measured, 686 },
    } },
};

comptime {
    assert(stages_count == 7);
    assert(shapes.len == names_count);
    assert(repeat_max <= std.math.maxInt(u32));
}

const Arguments = struct {
    name: Name,
    /// Zero for one worker per physical core.
    threads: u32 = 0,
    repeat: u32 = 1,
    cooldown_seconds: u32 = 2,
    low_memory: bool = false,
};

fn parse(arguments: []const []const u8) error{Usage}!Arguments {
    if (arguments.len < 2 or arguments.len > arguments_max) return error.Usage;
    const name = std.meta.stringToEnum(Name, arguments[1]) orelse return error.Usage;
    var result: Arguments = .{ .name = name };
    var index: u32 = 2;
    while (index < arguments.len) {
        const flag = arguments[index];
        if (std.mem.eql(u8, flag, "--low-memory")) {
            result.low_memory = true;
            index += 1;
            continue;
        }
        if (index + 1 >= arguments.len) return error.Usage;
        const value = std.fmt.parseInt(u32, arguments[index + 1], 10) catch return error.Usage;
        if (std.mem.eql(u8, flag, "--threads")) {
            result.threads = value;
        } else if (std.mem.eql(u8, flag, "--repeat")) {
            result.repeat = value;
        } else if (std.mem.eql(u8, flag, "--cooldown")) {
            result.cooldown_seconds = value;
        } else return error.Usage;
        index += 2;
    }
    if (result.threads > Pool.workers_max) return error.Usage;
    if (result.repeat < 1 or result.repeat > repeat_max) return error.Usage;
    if (result.cooldown_seconds > cooldown_seconds_max) return error.Usage;
    assert(index == arguments.len);
    return result;
}

/// Everything a run of the benchmark holds, taken at startup.
const Bench = struct {
    io: Io,
    writer: *Io.Writer,
    arguments: Arguments,
    workload: *Workload,
    pool: Pool,
    arena: Arena,
    proved: *Proved,
    cpus_buffer: [Pool.workers_max]u32,
    /// The physical cores' CPUs, and whether the workers are pinned to the first of them.
    cpus: []const u32,
    pinned: bool,
    /// Wall times of the measured passes, and of the verifications, in nanoseconds.
    prove_samples: [repeat_max]u64,
    verify_samples: [repeat_max]u64,
    /// Proofs made, every one of them upstream's bytes, which the verifier accepted.
    proofs_checked: u32,

    fn init(bench: *Bench, process: *const std.process.Init, arguments: Arguments) !void {
        const allocator = process.arena.allocator();
        bench.io = process.io;
        bench.arguments = arguments;
        bench.proofs_checked = 0;
        bench.workload = try allocator.create(Workload);
        try bench.workload.init(allocator);
        try bench.workload.load(.{ .gpa = process.gpa, .io = process.io, .name = arguments.name });
        bench.cpus = try topology.physical_cpus(process.io, &bench.cpus_buffer);
        const cores: u32 = @intCast(bench.cpus.len);
        const worker_count = if (arguments.threads == 0) cores else arguments.threads;
        bench.pinned = worker_count <= cores;
        const cpus = if (bench.pinned) bench.cpus[0..worker_count] else &.{};
        try bench.pool.init(.{ .worker_count = worker_count, .cpus = cpus });
        const arena_bytes = try bench.workload.arena_bytes_for(.{
            .worker_count = worker_count,
            .low_memory = arguments.low_memory,
        });
        try bench.arena.init(.{ .bytes = arena_bytes });
        bench.arena.prefault(&bench.pool);
        bench.proved = try allocator.create(Proved);
        assert(bench.pool.worker_count == worker_count);
        assert(bench.arena.memory.len >= arena_bytes);
    }

    /// One proof, checked against upstream's and verified: the nanoseconds `prove` took.
    fn pass(bench: *Bench) !u64 {
        assert(bench.arena.used == 0);
        const start = Io.Timestamp.now(bench.io, .awake);
        try bench.workload.prove(.{
            .pool = &bench.pool,
            .arena = &bench.arena,
            .proved = bench.proved,
            .low_memory = bench.arguments.low_memory,
        });
        const elapsed = start.untilNow(bench.io, .awake).nanoseconds;
        try bench.workload.check(bench.proved);
        try bench.workload.verify(bench.proved);
        bench.proofs_checked += 1;
        assert(elapsed > 0);
        return @intCast(elapsed);
    }

    /// A discarded warm-up pass, then the measured ones, each after the cooldown, then the
    /// verifications. Upstream: `Plan::warm_then_measure`, then `Plan::measure_quiet`.
    fn measure(bench: *Bench) !void {
        const repeat = bench.arguments.repeat;
        assert(repeat >= 1);
        _ = try bench.pass();
        for (bench.prove_samples[0..repeat], 0..) |*sample, index| {
            const cooldown = Io.Duration.fromSeconds(bench.arguments.cooldown_seconds);
            try bench.io.sleep(cooldown, .awake);
            sample.* = try bench.pass();
            if (repeat == 1) continue;
            if (index == 0) std.debug.print("  passes                      : ", .{});
            std.debug.print("{d:.3} s  ", .{seconds(sample.*)});
            if (index + 1 == repeat) std.debug.print("\n", .{});
        }
        for (bench.verify_samples[0..repeat]) |*sample| {
            const start = Io.Timestamp.now(bench.io, .awake);
            try bench.workload.verify(bench.proved);
            sample.* = @intCast(start.untilNow(bench.io, .awake).nanoseconds);
        }
        assert(bench.proofs_checked == repeat + 1);
    }
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(allocator);
    const arguments = parse(argv) catch {
        std.debug.print(usage, .{});
        std.process.exit(2);
    };
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(init.io, &stdout_buffer);
    const bench = try allocator.create(Bench);
    bench.writer = &stdout.interface;
    try bench.init(&init, arguments);
    try write_setup(bench);
    try stdout.interface.flush();
    try bench.measure();
    try write_report(bench);
    try write_stages(bench);
    try stdout.interface.flush();
    bench.arena.deinit();
    bench.pool.deinit();
}

/// What the run is about to measure, before it does.
fn write_setup(bench: *const Bench) !void {
    const writer = bench.writer;
    const workload = bench.workload;
    try writer.print("bench: {t} at rate 1/{d}, {d} {s}", .{
        workload.name,
        @as(u32, 1) << @intCast(workload.log_inv_rate),
        bench.pool.worker_count,
        if (bench.pool.worker_count == 1) "worker" else "workers",
    });
    if (bench.pinned) {
        try writer.writeAll(" pinned to CPU");
        if (bench.pool.worker_count > 1) try writer.writeAll("s");
        for (bench.cpus[0..bench.pool.worker_count]) |cpu| try writer.print(" {d}", .{cpu});
    } else {
        try writer.print(", unpinned: {d} physical cores", .{bench.cpus.len});
    }
    const pages = if (bench.arena.huge_pages_explicit) "explicit" else "transparent";
    try writer.print("; an arena of {d:.3} GiB on {s} huge pages; 1 warm-up and {d} measured " ++
        "{s}, {d} s of cooldown before each\n", .{
        @as(f64, @floatFromInt(bench.arena.memory.len)) / gib,
        pages,
        bench.arguments.repeat,
        if (bench.arguments.repeat == 1) "pass" else "passes",
        bench.arguments.cooldown_seconds,
    });
    assert(bench.pool.worker_count >= 1);
    assert(bench.arguments.repeat >= 1);
}

/// Upstream's report lines. Upstream: `report` of `benchmark.rs`, `run_fibonacci`.
fn write_report(bench: *const Bench) !void {
    const writer = bench.writer;
    const workload = bench.workload;
    const stats = &bench.proved.stats;
    const shape = &shapes[@backingInt(workload.name)];
    const prove_time = Timing.of(bench.prove_samples[0..bench.arguments.repeat]);
    const verify_time = Timing.of(bench.verify_samples[0..bench.arguments.repeat]);
    if (workload.name == .recursion2 or workload.name == .recursion16) {
        try writer.writeAll("aggregation bytecode: ");
        try write_integer(writer, workload.code_count);
        try writer.print(" instructions (2^{d} padded)\n", .{
            std.math.log2_int(u64, workload.compiled.prog.len),
        });
    }
    try writer.print("{s}\n  cycles (VM steps)           : ", .{shape.title});
    try write_integer(writer, stats.cycles);
    if (workload.name != .fibonacci2m) {
        try writer.writeAll(" = 2^");
        try write_f64(writer, log2(stats.cycles));
    }
    try writer.writeAll("\n    details                   : ");
    try write_details(writer, stats, workload.code_count);
    const proof_bytes = bench.workload.proof_bytes;
    try writer.print("\n  proof size                  : {d:.1} KiB\n", .{
        @as(f64, @floatFromInt(proof_bytes)) / 1024.0,
    });
    try write_proving(bench, &prove_time);
    try write_throughput(writer, shape, prove_time.mean);
    try writer.writeAll("  verifying                   : ");
    try write_f64(writer, verify_time.mean * 1000.0);
    try writer.print(" ms\n  proofs                      : {d}, each upstream's proof.bin byte " ++
        "for byte, and verified\n", .{bench.proofs_checked});
    assert(stats.cycles == workload.stats.cycles);
    assert(bench.proofs_checked == bench.arguments.repeat + 1);
}

fn write_proving(bench: *const Bench, prove_time: *const Timing) !void {
    const writer = bench.writer;
    assert(prove_time.mean > 0);
    if (bench.workload.name == .fibonacci2m) {
        try writer.writeAll("  proving                     : ");
    } else {
        try writer.writeAll("  proving time                : ");
    }
    try write_f64(writer, prove_time.mean);
    try writer.writeAll(" s");
    try prove_time.write_spread(writer);
    if (bench.workload.name == .fibonacci2m) {
        const cycles: f64 = @floatFromInt(bench.proved.stats.cycles);
        try writer.writeAll("   ");
        try write_integer(writer, @intFromFloat(@round(cycles / prove_time.mean)));
        try writer.writeAll(" cycles/s");
    }
    try writer.writeAll("      peak memory ");
    try write_f64(writer, @as(f64, @floatFromInt(peak_resident_bytes())) / gib);
    try writer.writeAll(" GiB\n");
    assert(bench.arguments.repeat >= 1);
}

fn write_throughput(writer: *Io.Writer, shape: *const Shape, mean: f64) !void {
    assert(mean > 0);
    assert(shape.title.len > 0);
    if (shape.signatures > 0) {
        try writer.writeAll("  per signature               : ");
        try write_f64(writer, @as(f64, @floatFromInt(shape.signatures)) / mean);
        try writer.writeAll(" signatures/s\n");
    }
    if (shape.blobs > 0) {
        const blobs: f64 = @floatFromInt(shape.blobs);
        try writer.writeAll("  blob throughput             : ");
        try write_f64(writer, blobs / mean);
        try writer.writeAll(" blobs/s, ");
        try write_f64(writer, blobs * blob_bytes / mib / mean);
        try writer.writeAll(" MiB/s\n");
    }
}

/// Each stage of the last pass, and the arena it held, next to upstream's in `baselines`.
fn write_stages(bench: *const Bench) !void {
    const writer = bench.writer;
    const proved = bench.proved;
    const column = @backingInt(bench.workload.name);
    try writer.writeAll("\nstages of the last pass, ms  :     ours");
    for (baselines) |baseline| try writer.print("  {s: >17}", .{baseline.label});
    try writer.writeAll("   arena peak, GiB\n");
    var totals: [baselines.len]u64 = @splat(0);
    for (0..stages_count) |index| {
        const stage: Stage = @fromBackingInt(@intCast(index));
        try writer.print("  {s: <28}: {d: >8}", .{
            stage.name(),
            proved.times.nanoseconds[index] / std.time.ns_per_ms,
        });
        for (baselines, &totals) |baseline, *total| {
            const upstream = baseline.milliseconds[index][column];
            try write_baseline(writer, upstream);
            total.* += upstream;
        }
        const peak: f64 = @floatFromInt(proved.arena_peaks[index]);
        try writer.print("   {d: >15.3}\n", .{peak / gib});
    }
    try writer.print("  {s: <28}: {d: >8}", .{ "sum", proved.times.total() / std.time.ns_per_ms });
    for (totals) |total| try write_baseline(writer, total);
    const peak: f64 = @floatFromInt(proved.arena_peak_bytes);
    const bound: f64 = @floatFromInt(proved.arena_bound_bytes);
    try writer.print("   {d: >15.3}\n  the arena's peak bound, GiB : {d:.3}\n", .{
        peak / gib,
        bound / gib,
    });
    assert(proved.arena_peak_bytes <= proved.arena_bound_bytes);
    assert(column < names_count);
}

/// One of upstream's stage times, a dash where `docs/baseline.md` has none.
fn write_baseline(writer: *Io.Writer, milliseconds: u64) !void {
    assert(milliseconds < std.time.ms_per_hour);
    if (milliseconds == not_measured) {
        try writer.print("  {s: >17}", .{"-"});
    } else {
        try writer.print("  {d: >17}", .{milliseconds});
    }
}

/// One line of per-table counts and shares, largest first, then the memory, bytecode and
/// committed sizes. Upstream: `details` of `report.rs`.
fn write_details(writer: *Io.Writer, stats: *const isa.Stats, code_count: u64) !void {
    assert(stats.cycles > 0);
    assert(code_count > 0);
    var order: [isa.Stats.tables.len]u8 = undefined;
    for (&order, 0..) |*slot, index| slot.* = @intCast(index);
    std.sort.insertion(u8, &order, stats, height_greater);
    const cycles: f64 = @floatFromInt(stats.cycles);
    for (order) |table| {
        const height = stats.table_heights[table];
        if (height == 0) continue;
        try writer.print("{s} 2^", .{isa.Stats.tables[table]});
        try write_f64(writer, log2(height));
        try writer.print(" ({d:.1}%)  ", .{100.0 * @as(f64, @floatFromInt(height)) / cycles});
    }
    try writer.writeAll("MEMORY 2^");
    try write_f64(writer, log2(stats.memory_used));
    try writer.writeAll("  BYTECODE 2^");
    try write_f64(writer, log2(code_count));
    try writer.writeAll("  TOTAL_COMMITTED 2^");
    try write_f64(writer, log2(stats.total_committed));
}

fn height_greater(stats: *const isa.Stats, a: u8, b: u8) bool {
    assert(a < stats.table_heights.len);
    assert(b < stats.table_heights.len);
    return stats.table_heights[a] > stats.table_heights[b];
}

fn log2(value: u64) f64 {
    const result = std.math.log2(@as(f64, @floatFromInt(@max(value, 1))));
    assert(result >= 0);
    assert(result <= 64);
    return result;
}

fn seconds(nanoseconds: u64) f64 {
    const result = @as(f64, @floatFromInt(nanoseconds)) / std.time.ns_per_s;
    assert(result >= 0);
    assert(nanoseconds == 0 or result > 0);
    return result;
}

/// The mean of the samples and the half-width of its 95% interval, in seconds.
/// Upstream: `mean_and_ci` and `Timing::spread`.
const Timing = struct {
    mean: f64,
    interval: f64,
    count: u32,

    fn of(samples: []const u64) Timing {
        assert(samples.len >= 1);
        assert(samples.len <= repeat_max);
        const count: f64 = @floatFromInt(samples.len);
        var sum: f64 = 0;
        for (samples) |sample| sum += seconds(sample);
        const mean = sum / count;
        if (samples.len < 2) return .{ .mean = mean, .interval = 0, .count = 1 };
        var squares: f64 = 0;
        for (samples) |sample| squares += (seconds(sample) - mean) * (seconds(sample) - mean);
        const variance = squares / (count - 1);
        const error_standard = @sqrt(variance / count);
        const interval = t_critical_95(@intCast(samples.len - 1)) * error_standard;
        return .{ .mean = mean, .interval = interval, .count = @intCast(samples.len) };
    }

    /// `" ± 0.4%"` for more than one sample, else nothing.
    fn write_spread(timing: *const Timing, writer: *Io.Writer) !void {
        assert(timing.count >= 1);
        assert(timing.interval >= 0);
        if (timing.count < 2 or timing.mean == 0) return;
        try writer.print(" \u{b1} {d:.1}%", .{100.0 * timing.interval / timing.mean});
    }
};

/// The two-sided 95% Student-t critical value, by the Cornish-Fisher expansion around the normal
/// quantile. Upstream: `t_critical_95`.
fn t_critical_95(degrees: u32) f64 {
    assert(degrees >= 1);
    assert(degrees < repeat_max);
    const z = 1.959964;
    const df: f64 = @floatFromInt(degrees);
    return z + (z * z * z + z) / (4.0 * df) +
        (5.0 * std.math.pow(f64, z, 5) + 16.0 * z * z * z + 3.0 * z) / (96.0 * df * df);
}

/// An integer with its digits grouped by threes. Upstream: `pretty_integer`.
fn write_integer(writer: *Io.Writer, value: u64) !void {
    var buffer: [24]u8 = undefined;
    const digits = std.fmt.bufPrint(&buffer, "{d}", .{value}) catch unreachable;
    assert(digits.len >= 1);
    try write_grouped(writer, digits);
}

fn write_grouped(writer: *Io.Writer, text: []const u8) !void {
    assert(text.len >= 1);
    const negative = text[0] == '-';
    const digits = if (negative) text[1..] else text;
    assert(digits.len >= 1);
    if (negative) try writer.writeByte('-');
    for (digits, 0..) |digit, index| {
        if (index != 0 and (digits.len - index) % 3 == 0) try writer.writeByte(',');
        try writer.writeByte(digit);
    }
}

/// A float with its integer part grouped and at most three meaningful fractional digits, the
/// zeros after the point not counted, rounded and with trailing zeros trimmed. Upstream:
/// `pretty_f64`.
fn write_f64(writer: *Io.Writer, value: f64) !void {
    assert(std.math.isFinite(value));
    const magnitude = @abs(value);
    var precision: u32 = 3;
    if (magnitude != 0 and magnitude < 1) {
        precision = @intFromFloat(-@floor(std.math.log10(magnitude)) + 2);
    }
    var buffer: [400]u8 = undefined;
    var text = fixed(&buffer, value, @min(precision, fixed_digits_max));
    if (std.mem.indexOfScalar(u8, text, '.') != null) {
        text = std.mem.trimEnd(u8, text, "0");
        text = std.mem.trimEnd(u8, text, ".");
    }
    if (std.mem.eql(u8, text, "-0")) return writer.writeAll("0");
    const point = std.mem.indexOfScalar(u8, text, '.') orelse text.len;
    try write_grouped(writer, text[0..point]);
    try writer.writeAll(text[point..]);
}

const fixed_digits_max = 12;

fn fixed(buffer: []u8, value: f64, precision: u32) []const u8 {
    assert(precision <= fixed_digits_max);
    assert(buffer.len >= 400);
    return switch (precision) {
        inline 0...fixed_digits_max => |digits| std.fmt.bufPrint(
            buffer,
            std.fmt.comptimePrint("{{d:.{d}}}", .{digits}),
            .{value},
        ) catch unreachable,
        else => unreachable,
    };
}

/// The process's peak resident set, in bytes: `ru_maxrss` is in KiB on Linux. Upstream:
/// `peak_rss_bytes`.
fn peak_resident_bytes() u64 {
    var usage_self: linux.rusage = undefined;
    const result = linux.getrusage(linux.rusage.SELF, &usage_self);
    assert(result == 0);
    assert(usage_self.maxrss > 0);
    return @as(u64, @intCast(usage_self.maxrss)) * 1024;
}
