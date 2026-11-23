//! `zig build bench:site` measures the two benchmarks of `site/index.html` and writes
//! `site/benchmarks.json`, which the page reads.
//!
//!     zig build bench:site -- [--repeat k] [--cooldown s]
//!
//! The benchmarks are leanvm.org's: aggregation, 1,400 leanXMSS signatures at rate 1/4 (our
//! `xmss1400`), and recursion 16 to 1, sixteen leaves of 1,400 leanXMSS signatures at rate 1/4
//! into one node at rate 1/2 (our `recursion16`). Each runs at leanvm.org's worker counts: 4, 8
//! and "full", each prover's default of one worker per core.
//!
//! For each benchmark and worker count, upstream's experimental prover (`leanvm-bench`, built here
//! from `.upstream/leanVM` at the pin) and ours (`bench-prove`) run back to back, with the same
//! passes and cooldown. Both print upstream's report lines, so one parser reads both: the proving
//! time and its interval, and the peak memory. Ours fails unless every proof is upstream's
//! `proof.wire`. The proof size is upstream's: it reports the `AggregateProof` a receiver gets,
//! where ours reports the execution proof inside it.
//!
//! The whole run holds an exclusive lock on `lock_path`, which every benchmark on this machine
//! takes, so nothing else is measured meanwhile.

const std = @import("std");
const stdx = @import("stdx");
const assert = stdx.assert;
const Io = std.Io;

/// The upstream commit the port follows. `src/scripts/vectors.zig` and `README.md` name it too.
const upstream_commit = "68b4844b5e35571670eccc33059ba85110ba8289";
const upstream_path = ".upstream/leanVM";
const upstream_bench_path = upstream_path ++ "/target/release/leanvm-bench";
const output_path = "site/benchmarks.json";
const lock_path = "/tmp/leanvm-bench.lock";

const repeat_max = 64;
const cooldown_seconds_max = 600;
const arguments_max = 6;
/// A report is a few dozen lines. Upstream's also carries its key generation's progress.
const report_bytes_max = 1 << 20;
const report_lines_max = 1 << 14;
const cpuinfo_bytes_max = 1 << 20;
const cpuinfo_lines_max = 1 << 16;
const sockets_max = 16;

const Benchmark = struct {
    /// The key of `results` and `proof_kib` in the JSON, and the page's.
    key: []const u8,
    /// Our workload, as `bench-prove` names it.
    workload: []const u8,
    /// The subcommand of `leanvm-bench` that proves the same statement.
    upstream: []const []const u8,
    /// The title both reports print.
    title: []const u8,
};

const benchmarks = [_]Benchmark{
    .{
        .key = "aggregation",
        .workload = "xmss1400",
        .upstream = &.{ "aggregate", "--xmss", "1400", "--log-inv-rate", "2" },
        .title = "aggregation, 1,400 leanXMSS signatures",
    },
    .{
        .key = "recursion",
        .workload = "recursion16",
        .upstream = &.{
            "recursion",           "--n", "16",             "--xmss-per-leaf", "1400",
            "--leaf-log-inv-rate", "2",   "--log-inv-rate", "1",
        },
        .title = "recursion 16\u{2192}1, over leaves of 1,400 leanXMSS signatures, " ++
            "leaf rate = 1/4, recursion rate = 1/2",
    },
};

/// leanvm.org's worker counts. `full` is each prover's default, `--threads 0` for both.
const Workers = struct { key: []const u8, threads: []const u8 };
const workers = [_]Workers{
    .{ .key = "4", .threads = "4" },
    .{ .key = "8", .threads = "8" },
    .{ .key = "full", .threads = "0" },
};

/// One prover's numbers: the mean proving time in seconds, the half-width of its 95% interval
/// in percent of the mean, and the peak resident set in GiB.
const Side = struct { time: f64, interval_percent: f64, ram: f64 };
const Pair = struct { upstream: Side, ours: Side };
const Runs = struct { @"4": Pair, @"8": Pair, full: Pair };

const Machine = struct {
    cpu: []const u8,
    cores: u32,
    threads: u32,
    memory_gib: u32,
    simd: []const u8,
};

/// `site/benchmarks.json`.
const Report = struct {
    commit: []const u8,
    /// Whether tracked files outside `site/` differed from `commit` when the run was made.
    dirty: bool,
    upstream_commit: []const u8,
    date: []const u8,
    passes: u32,
    cooldown_seconds: u32,
    machine: Machine,
    proof_kib: struct { aggregation: f64, recursion: f64 },
    results: struct { aggregation: Runs, recursion: Runs },
};

comptime {
    assert(benchmarks.len == 2);
    assert(workers.len == 3);
    assert(@typeInfo(Runs).@"struct".field_names.len == workers.len);
    assert(upstream_commit.len == 40);
}

const Arguments = struct {
    bench_prove: []const u8,
    repeat: u32 = 3,
    cooldown_seconds: u32 = 2,
};

const Context = struct {
    arena: std.mem.Allocator,
    io: Io,
    arguments: Arguments,
};

/// What one report says.
const Parsed = struct {
    side: Side,
    proof_kib: f64,
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(arena);
    const arguments = parse_arguments(argv) catch usage();
    const context: Context = .{ .arena = arena, .io = init.io, .arguments = arguments };

    const head = try run_captured(&context, &.{ "git", "-C", upstream_path, "rev-parse", "HEAD" });
    if (!std.mem.eql(u8, std.mem.trim(u8, head, " \n"), upstream_commit)) {
        std.process.fatal("{s} is not at {s}, see AGENTS.md", .{ upstream_path, upstream_commit });
    }
    try run_inherited(&context, .{ .path = upstream_path }, &.{
        "cargo", "build", "--release", "--quiet", "-p", "leanvm-bench",
    });

    const lock = try Io.Dir.cwd().createFile(init.io, lock_path, .{ .truncate = false });
    defer lock.close(init.io);
    std.debug.print("waiting for {s}\n", .{lock_path});
    try lock.lock(init.io, .exclusive);
    defer lock.unlock(init.io);

    const report = try arena.create(Report);
    try describe(&context, report);
    inline for (benchmarks) |benchmark| {
        var proof_kib: f64 = 0;
        inline for (workers) |worker| {
            const pair = try measure_pair(&context, &benchmark, worker.threads, &proof_kib);
            @field(@field(report.results, benchmark.key), worker.key) = pair;
        }
        @field(report.proof_kib, benchmark.key) = proof_kib;
    }

    const json = try std.json.Stringify.valueAlloc(arena, report.*, .{ .whitespace = .indent_2 });
    try Io.Dir.cwd().createDirPath(init.io, std.fs.path.dirname(output_path).?);
    try Io.Dir.cwd().writeFile(init.io, .{
        .sub_path = output_path,
        .data = try std.mem.concat(arena, u8, &.{ json, "\n" }),
    });
    std.debug.print("{s}: written\n", .{output_path});
    assert(report.passes == arguments.repeat);
}

fn usage() noreturn {
    std.debug.print("usage: zig build bench:site -- [--repeat k] [--cooldown s]\n", .{});
    std.process.exit(2);
}

/// `argv[1]` is `bench-prove`, which the build passes. The rest are the user's.
fn parse_arguments(argv: []const []const u8) error{Usage}!Arguments {
    if (argv.len < 2 or argv.len > arguments_max) return error.Usage;
    var result: Arguments = .{ .bench_prove = argv[1] };
    var index: u32 = 2;
    while (index < argv.len) : (index += 2) {
        if (index + 1 >= argv.len) return error.Usage;
        const value = std.fmt.parseInt(u32, argv[index + 1], 10) catch return error.Usage;
        if (std.mem.eql(u8, argv[index], "--repeat")) {
            result.repeat = value;
        } else if (std.mem.eql(u8, argv[index], "--cooldown")) {
            result.cooldown_seconds = value;
        } else return error.Usage;
    }
    if (result.repeat < 1 or result.repeat > repeat_max) return error.Usage;
    if (result.cooldown_seconds > cooldown_seconds_max) return error.Usage;
    assert(index >= argv.len);
    assert(result.bench_prove.len > 0);
    return result;
}

/// Everything in the report but the results: the commits, the date and the machine.
fn describe(context: *const Context, report: *Report) !void {
    const commit = try run_captured(context, &.{ "git", "rev-parse", "HEAD" });
    report.commit = std.mem.trim(u8, commit, " \n");
    // The JSON a previous run wrote is not the code being measured.
    const status = try run_captured(context, &.{
        "git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!site",
    });
    report.dirty = std.mem.trim(u8, status, " \n").len > 0;
    report.upstream_commit = upstream_commit;
    report.date = try date(context);
    report.passes = context.arguments.repeat;
    report.cooldown_seconds = context.arguments.cooldown_seconds;
    report.machine = try machine(context);
    if (report.dirty) std.debug.print("warning: the tree has uncommitted changes\n", .{});
    assert(report.commit.len == 40);
    assert(report.machine.cores > 0);
}

/// Today, in UTC, as `YYYY-MM-DD`.
fn date(context: *const Context) ![]const u8 {
    const now = Io.Clock.real.now(context.io);
    const seconds: u64 = @intCast(@divFloor(now.nanoseconds, std.time.ns_per_s));
    const epoch: std.time.epoch.EpochSeconds = .{ .secs = seconds };
    const year_day = epoch.getEpochDay().calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const result = try std.fmt.allocPrint(context.arena, "{d}-{d:0>2}-{d:0>2}", .{
        year_day.year, month_day.month.numeric(), @as(u32, month_day.day_index) + 1,
    });
    assert(result.len == "YYYY-MM-DD".len);
    assert(year_day.year >= 2026);
    return result;
}

/// The CPU, its cores and threads, its widest vector extension, and the memory, from `/proc`.
fn machine(context: *const Context) !Machine {
    const cpuinfo = try read_proc(context, "/proc/cpuinfo");
    const meminfo = try read_proc(context, "/proc/meminfo");
    var result: Machine = .{ .cpu = "", .cores = 0, .threads = 0, .memory_gib = 0, .simd = "" };
    var sockets: [sockets_max]bool = @splat(false);
    var cores_per_socket: u32 = 0;
    var flags: []const u8 = "";
    var lines = std.mem.splitScalar(u8, cpuinfo, '\n');
    var count: u32 = 0;
    while (lines.next()) |line| : (count += 1) {
        if (count == cpuinfo_lines_max) return error.CpuinfoTooLong;
        const value = field_value(line) orelse continue;
        if (std.mem.startsWith(u8, line, "processor")) result.threads += 1;
        if (std.mem.startsWith(u8, line, "model name")) result.cpu = value;
        if (std.mem.startsWith(u8, line, "cpu cores")) {
            cores_per_socket = try std.fmt.parseInt(u32, value, 10);
        }
        if (std.mem.startsWith(u8, line, "physical id")) {
            const socket = try std.fmt.parseInt(u32, value, 10);
            if (socket >= sockets_max) return error.TooManySockets;
            sockets[socket] = true;
        }
        if (std.mem.startsWith(u8, line, "flags")) flags = value;
    }
    for (sockets) |present| result.cores += if (present) cores_per_socket else 0;
    result.simd = simd(flags);
    result.memory_gib = try memory_gib(meminfo);
    if (result.cpu.len == 0 or result.cores == 0 or result.threads == 0) {
        return error.CpuinfoUnreadable;
    }
    assert(result.cores <= result.threads);
    assert(result.memory_gib > 0);
    return result;
}

/// A file of `/proc`, which reports a size of zero: read until its end, not to its size.
fn read_proc(context: *const Context, path: []const u8) ![]const u8 {
    assert(std.mem.startsWith(u8, path, "/proc/"));
    const file = try Io.Dir.cwd().openFile(context.io, path, .{});
    defer file.close(context.io);
    var buffer: [4096]u8 = undefined;
    var reader = file.readerStreaming(context.io, &buffer);
    const result = try reader.interface.allocRemaining(context.arena, .limited(cpuinfo_bytes_max));
    assert(result.len <= cpuinfo_bytes_max);
    return result;
}

/// The value of a `name : value` line of `/proc/cpuinfo` or `/proc/meminfo`.
fn field_value(line: []const u8) ?[]const u8 {
    const colon = std.mem.indexOfScalar(u8, line, ':') orelse return null;
    assert(colon < line.len);
    const result = std.mem.trim(u8, line[colon + 1 ..], " \t");
    assert(result.len < line.len);
    return result;
}

fn simd(flags: []const u8) []const u8 {
    assert(flags.len < cpuinfo_bytes_max);
    var words = std.mem.tokenizeScalar(u8, flags, ' ');
    var avx2 = false;
    var avx512 = false;
    while (words.next()) |word| {
        if (std.mem.eql(u8, word, "avx2")) avx2 = true;
        if (std.mem.eql(u8, word, "avx512f")) avx512 = true;
    }
    const result = if (avx512) "AVX-512" else if (avx2) "AVX2" else "SSE";
    assert(result.len > 0);
    return result;
}

/// `MemTotal`, rounded to the nearest GiB.
fn memory_gib(meminfo: []const u8) !u32 {
    var lines = std.mem.splitScalar(u8, meminfo, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemTotal")) continue;
        const value = field_value(line) orelse return error.MeminfoUnreadable;
        const kib_text = std.mem.trimEnd(u8, value, " kB");
        const kib = try std.fmt.parseInt(u64, kib_text, 10);
        const result: u32 = @intCast((kib + (1 << 19)) >> 20);
        assert(result > 0);
        return result;
    }
    return error.MeminfoUnreadable;
}

/// Upstream, then ours, on one benchmark at one worker count.
fn measure_pair(
    context: *const Context,
    benchmark: *const Benchmark,
    threads: []const u8,
    proof_kib: *f64,
) !Pair {
    const arguments = &context.arguments;
    const repeat = try std.fmt.allocPrint(context.arena, "{d}", .{arguments.repeat});
    const cooldown = try std.fmt.allocPrint(context.arena, "{d}", .{arguments.cooldown_seconds});
    const upstream_argv = try std.mem.concat(context.arena, []const u8, &.{
        &.{ upstream_bench_path, "--prover", "experimental", "--threads", threads },
        &.{ "--repeat", repeat, "--cooldown", cooldown },
        benchmark.upstream,
    });
    const upstream = try run_report(context, upstream_argv, benchmark.title);
    const ours = try run_report(context, &.{
        arguments.bench_prove, benchmark.workload, "--threads",  threads,
        "--repeat",            repeat,             "--cooldown", cooldown,
    }, benchmark.title);
    // The execution proof is part of the aggregate.
    if (ours.proof_kib > upstream.proof_kib) return error.ProofSizesInconsistent;
    proof_kib.* = upstream.proof_kib;
    assert(upstream.side.time > 0);
    assert(ours.side.time > 0);
    return .{ .upstream = upstream.side, .ours = ours.side };
}

/// Runs one benchmark, shows its report, and reads it.
fn run_report(context: *const Context, argv: []const []const u8, title: []const u8) !Parsed {
    assert(argv.len > 0);
    assert(title.len > 0);
    const output = try run_captured(context, argv);
    std.debug.print("{s}", .{output});
    if (std.mem.indexOf(u8, output, title) == null) {
        std.process.fatal("{s} did not report \"{s}\"", .{ argv[0], title });
    }
    return parse_report(output) catch |err| {
        std.process.fatal("{s}: its report is unreadable: {t}", .{ argv[0], err });
    };
}

const interval_marker = "\u{b1} ";
const memory_marker = "peak memory ";

/// The lines `proof size : 202.5 KiB` and
/// `proving time : 2.683 s ± 1.5%      peak memory 1.995 GiB`, the interval only after more than
/// one pass. A line may carry progress before a carriage return.
fn parse_report(output: []const u8) !Parsed {
    var result: Parsed = .{
        .side = .{ .time = 0, .interval_percent = 0, .ram = 0 },
        .proof_kib = 0,
    };
    var lines = std.mem.splitScalar(u8, output, '\n');
    var count: u32 = 0;
    while (lines.next()) |line_whole| : (count += 1) {
        if (count == report_lines_max) return error.ReportTooLong;
        const start = if (std.mem.lastIndexOfScalar(u8, line_whole, '\r')) |at| at + 1 else 0;
        const line = std.mem.trim(u8, line_whole[start..], " ");
        const value = field_value(line) orelse continue;
        if (std.mem.startsWith(u8, line, "proof size")) {
            result.proof_kib = try number_before(.{ .text = value, .suffix = " KiB" });
        } else if (std.mem.startsWith(u8, line, "proving time")) {
            result.side.time = try number_before(.{ .text = value, .suffix = " s" });
            if (std.mem.indexOf(u8, value, interval_marker)) |at| {
                const interval = value[at + interval_marker.len ..];
                const percent = try number_before(.{ .text = interval, .suffix = "%" });
                result.side.interval_percent = percent;
            }
            const at = std.mem.indexOf(u8, value, memory_marker) orelse return error.NoPeakMemory;
            const memory = value[at + memory_marker.len ..];
            result.side.ram = try number_before(.{ .text = memory, .suffix = " GiB" });
        }
    }
    if (result.side.time == 0) return error.NoProvingTime;
    if (result.side.ram == 0) return error.NoPeakMemory;
    if (result.proof_kib == 0) return error.NoProofSize;
    assert(result.side.interval_percent >= 0);
    return result;
}

/// The number at the start of `text`, which `suffix` follows. Digits may be grouped by commas.
fn number_before(options: struct { text: []const u8, suffix: []const u8 }) !f64 {
    const text = options.text;
    const suffix = options.suffix;
    assert(suffix.len > 0);
    const end = std.mem.indexOf(u8, text, suffix) orelse return error.NoNumber;
    var digits: [32]u8 = undefined;
    var length: u32 = 0;
    for (text[0..end]) |character| {
        if (character == ',') continue;
        if (length == digits.len) return error.NoNumber;
        digits[length] = character;
        length += 1;
    }
    const result = try std.fmt.parseFloat(f64, digits[0..length]);
    if (!std.math.isFinite(result) or result <= 0) return error.NoNumber;
    assert(result > 0);
    return result;
}

fn run_inherited(
    context: *const Context,
    cwd: std.process.Child.Cwd,
    argv: []const []const u8,
) !void {
    assert(argv.len > 0);
    std.debug.print("$ {s}\n", .{try std.mem.join(context.arena, " ", argv)});
    var child = try std.process.spawn(context.io, .{ .argv = argv, .cwd = cwd });
    const term = try child.wait(context.io);
    if (!term.success()) std.process.fatal("{s} failed", .{argv[0]});
    assert(term.exited == 0);
}

/// Runs `argv` with its standard error on ours, and returns its standard output.
fn run_captured(context: *const Context, argv: []const []const u8) ![]const u8 {
    assert(argv.len > 0);
    std.debug.print("$ {s}\n", .{try std.mem.join(context.arena, " ", argv)});
    var child = try std.process.spawn(context.io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .pipe,
    });
    var buffer: [4096]u8 = undefined;
    var reader = child.stdout.?.readerStreaming(context.io, &buffer);
    const output = try reader.interface.allocRemaining(context.arena, .limited(report_bytes_max));
    const term = try child.wait(context.io);
    if (!term.success()) std.process.fatal("{s} failed", .{argv[0]});
    assert(term.exited == 0);
    return output;
}

test "bench_site: reads upstream's report and ours" {
    const upstream =
        \\generating leanXMSS keys: 1/32  generating leanXMSS keys: 2/32
        \\aggregation, 1,400 leanXMSS signatures
        \\  cycles (VM steps)           : 1,143,515 = 2^20.1
        \\  proof size                  : 202.5 KiB
        \\  proving time                : 3.063 s ± 7.8%      peak memory 3.037 GiB
        \\  verifying                   : 12.1 ms
        \\
    ;
    const parsed = try parse_report(upstream);
    try std.testing.expectEqual(3.063, parsed.side.time);
    try std.testing.expectEqual(7.8, parsed.side.interval_percent);
    try std.testing.expectEqual(3.037, parsed.side.ram);
    try std.testing.expectEqual(202.5, parsed.proof_kib);

    const single = "progress\r  proof size                  : 1,270.5 KiB\n" ++
        "  proving time                : 16.414 s      peak memory 1.995 GiB\n";
    const parsed_single = try parse_report(single);
    try std.testing.expectEqual(16.414, parsed_single.side.time);
    try std.testing.expectEqual(0, parsed_single.side.interval_percent);
    try std.testing.expectEqual(1270.5, parsed_single.proof_kib);

    try std.testing.expectError(error.NoProofSize, parse_report("  proving time : 1 s" ++
        "      peak memory 1 GiB\n"));
}

test "bench_site: describes this machine" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const context: Context = .{
        .arena = arena.allocator(),
        .io = std.testing.io,
        .arguments = .{ .bench_prove = "bench-prove" },
    };
    const result = try machine(&context);
    try std.testing.expect(result.cpu.len > 0);
    try std.testing.expect(result.cores >= 1);
    try std.testing.expect(result.threads >= result.cores);
    try std.testing.expect(result.memory_gib >= 1);
}
