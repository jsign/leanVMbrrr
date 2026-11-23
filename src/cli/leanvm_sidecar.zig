//! The `leanvm-sidecar` binary: proves and verifies for one machine's clients over a Unix
//! socket. `bins/leanvm-sidecar/README.md` says how to run it and specifies the protocol.
//!
//! Its flags are upstream's, and `--guest`, a recorded compilation of the guest to load instead of
//! compiling the guest's source, which the build embeds and the binary compiles at startup.
//!
//! Upstream: `bins/leanvm-sidecar/src/main.rs`, and `build.rs` for `--version`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const server_file = @import("../sidecar/server.zig");
const aggregator_file = @import("../sidecar/aggregator.zig");
const assert = stdx.assert;
const linux = std.os.linux;
const Aggregator = aggregator_file.Aggregator;
const Server = server_file.Server(Aggregator);
const sidecar_path_bytes_max = @import("../sidecar/unix_stream.zig").path_bytes_max;

/// The bindings' release this sidecar ships with. Upstream: the `[workspace.package]` version of
/// `bindings/Cargo.toml` at the pin, which `build.rs` reads.
pub const release = "0.16.0";
/// What `--version` prints. Upstream: clap's `<name> <version>`, the version from `build.rs`.
pub const version_text = "leanvm-sidecar " ++ release ++ " (" ++ aggregator_file.prover ++
    " prover)\n";
/// The exit status of a command line that does not parse, as clap's.
pub const status_usage = 2;
/// The longest line written about a failure.
const message_bytes_max = 1024;

pub const Arguments = struct {
    /// The Unix socket to listen on. It appears once the sidecar is ready.
    socket: []const u8,
    /// Thread count (0: one per core).
    threads: u32 = 0,
    /// Exit when standard input closes: a program that launches the sidecar through a pipe
    /// stops it by exiting, however it exits.
    exit_with_stdin: bool = false,
    /// A recorded compilation of the guest, loaded instead of compiling the embedded source.
    guest: ?[]const u8 = null,
};

pub const Command = union(enum) {
    run: Arguments,
    version,
    help,
};

/// Why a command line does not parse, and the argument at fault.
pub const Usage = union(enum) {
    missing_socket,
    unknown: []const u8,
    missing_value: []const u8,
    repeated: []const u8,
    invalid_threads: []const u8,

    pub fn write(usage: Usage, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        // A flag at fault is one the parser knows, so it starts with its dashes.
        if (usage == .missing_value) assert(std.mem.startsWith(u8, usage.missing_value, "--"));
        if (usage == .repeated) assert(std.mem.startsWith(u8, usage.repeated, "--"));
        switch (usage) {
            .missing_socket => try writer.writeAll("error: the following required arguments " ++
                "were not provided:\n  --socket <SOCKET>\n"),
            .unknown => |argument| try writer.print("error: unexpected argument '{s}' found\n", .{
                argument,
            }),
            .missing_value => |flag| try writer.print(
                "error: a value is required for '{s}' but none was supplied\n",
                .{flag},
            ),
            .repeated => |flag| try writer.print(
                "error: the argument '{s}' cannot be used multiple times\n",
                .{flag},
            ),
            .invalid_threads => |value| try writer.print("error: invalid value '{s}' for " ++
                "'--threads <THREADS>': not a thread count\n", .{value}),
        }
        try writer.writeAll("\nUsage: leanvm-sidecar --socket <SOCKET>\n\n" ++
            "For more information, try '--help'.\n");
    }
};

/// What `--help` prints: clap's text for upstream's flags, and `--guest`.
pub const help_text =
    \\Usage: leanvm-sidecar [OPTIONS] --socket <SOCKET>
    \\
    \\Options:
    \\      --socket <SOCKET>    The Unix socket to listen on. It appears once the sidecar is ready
    \\      --threads <THREADS>  Thread count (0: one per core) [default: 0]
    \\      --exit-with-stdin    Exit when standard input closes: a program that launches the
    \\                           sidecar through a pipe stops it by exiting, however it exits
    \\      --guest <GUEST>      Load this recorded compilation of the guest, such as the
    \\                           repository's program.bin, instead of compiling the guest's
    \\                           source at startup
    \\  -h, --help               Print help
    \\  -V, --version            Print version
    \\
;

/// The command `argv` asks for, `--version` and `--help` as soon as they come, as clap reads
/// them. `--flag value` and `--flag=value` both give a value. Upstream: `Cli::parse`.
pub fn parse(
    argv: []const []const u8,
    usage: *Usage,
) error{Usage}!Command {
    var socket: ?[]const u8 = null;
    var guest: ?[]const u8 = null;
    var arguments: Arguments = .{ .socket = "" };
    var index: u32 = if (argv.len > 0) 1 else 0;
    // Each round takes at least one argument.
    for (0..argv.len) |_| {
        if (index >= argv.len) break;
        const argument = argv[index];
        index += 1;
        if (eql(argument, "--version") or eql(argument, "-V")) return .version;
        if (eql(argument, "--help") or eql(argument, "-h")) return .help;
        if (eql(argument, "--exit-with-stdin")) {
            if (arguments.exit_with_stdin) return fail(usage, .{ .repeated = argument });
            arguments.exit_with_stdin = true;
            continue;
        }
        const flag, const inline_value = split_flag(argument);
        const value = inline_value orelse value: {
            if (!is_value_flag(flag)) return fail(usage, .{ .unknown = argument });
            if (index >= argv.len) return fail(usage, .{ .missing_value = flag });
            index += 1;
            break :value argv[index - 1];
        };
        if (eql(flag, "--socket")) {
            if (socket != null) return fail(usage, .{ .repeated = flag });
            socket = value;
        } else if (eql(flag, "--guest")) {
            if (guest != null) return fail(usage, .{ .repeated = flag });
            guest = value;
        } else if (eql(flag, "--threads")) {
            arguments.threads = std.fmt.parseInt(u32, value, 10) catch {
                return fail(usage, .{ .invalid_threads = value });
            };
        } else return fail(usage, .{ .unknown = argument });
    }
    arguments.socket = socket orelse return fail(usage, .missing_socket);
    arguments.guest = guest;
    assert(index >= argv.len);
    assert(arguments.socket.len == 0 or socket != null);
    return .{ .run = arguments };
}

fn fail(usage: *Usage, why: Usage) error{Usage} {
    usage.* = why;
    assert(std.meta.activeTag(usage.*) == std.meta.activeTag(why));
    return error.Usage;
}

fn eql(argument: []const u8, comptime expected: []const u8) bool {
    comptime assert(expected.len >= 2);
    comptime assert(expected[0] == '-');
    return std.mem.eql(u8, argument, expected);
}

fn is_value_flag(flag: []const u8) bool {
    const result = eql(flag, "--socket") or eql(flag, "--threads") or eql(flag, "--guest");
    assert(!result or std.mem.startsWith(u8, flag, "--"));
    assert(!result or flag.len >= "--guest".len);
    return result;
}

/// `--flag=value` as the flag and its value, any other argument as itself and no value.
fn split_flag(argument: []const u8) struct { []const u8, ?[]const u8 } {
    if (!std.mem.startsWith(u8, argument, "--")) return .{ argument, null };
    const equals = std.mem.indexOfScalar(u8, argument, '=') orelse return .{ argument, null };
    assert(equals >= 2);
    assert(equals < argument.len);
    return .{ argument[0..equals], argument[equals + 1 ..] };
}

/// The binary's entry point, which the root in `src/` calls with the guest's source.
/// Upstream: `main`.
pub fn main(init: std.process.Init, guest_source: []const u8) u8 {
    assert(guest_source.len > 0);
    // A write to a closed pipe or socket fails rather than kill the process, as in every Rust
    // program, so that a client that hangs up, or a closed log, never stops the sidecar.
    signal_ignore(.PIPE);
    // The CPUs the process may run on, before the prover's pool pins this thread to one core:
    // the server's own threads run on them.
    var affinity: linux.cpu_set_t = @splat(0);
    const got = linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &affinity);
    const affinity_known = linux.errno(got) == .SUCCESS;
    const argv = init.minimal.args.toSlice(init.arena.allocator()) catch return 1;
    var usage: Usage = undefined;
    const command = parse(argv, &usage) catch {
        var buffer: [message_bytes_max]u8 = undefined;
        var writer: std.Io.Writer = .fixed(&buffer);
        usage.write(&writer) catch {};
        write_all(2, writer.buffered());
        return status_usage;
    };
    switch (command) {
        .version => write_all(1, version_text),
        .help => write_all(1, help_text),
        .run => |*arguments| return run(&init, .{
            .arguments = arguments,
            .guest_source = guest_source,
            .affinity = if (affinity_known) affinity else null,
        }),
    }
    return 0;
}

/// Claims the socket, takes the prover's memory and warms up, then serves until the process
/// ends. Returns only on a failure before serving, which a second sidecar on the same socket
/// gets before it starts anything.
fn run(init: *const std.process.Init, context: struct {
    arguments: *const Arguments,
    guest_source: []const u8,
    affinity: ?linux.cpu_set_t,
}) u8 {
    const arguments = context.arguments;
    const affinity = context.affinity;
    assert(context.guest_source.len > 0);
    if (affinity) |*set| assert(std.mem.indexOfNone(usize, set, &.{0}) != null);
    if (arguments.exit_with_stdin) {
        const thread = std.Thread.spawn(.{}, exit_with_stdin, .{}) catch {
            return fail_with(arguments.socket, "cannot watch standard input", .{});
        };
        thread.detach();
    }
    var failure: server_file.Failure = undefined;
    const claim = server_file.claim(arguments.socket, &failure) catch {
        return fail_server(arguments.socket, &failure);
    };
    assert(claim.lock_fd >= 0);
    assert(claim.path.ptr == arguments.socket.ptr);
    const allocator = init.arena.allocator();
    const prover = allocator.create(Aggregator) catch {
        return fail_with(arguments.socket, "out of memory", .{});
    };
    prover.init(&.{
        .io = init.io,
        .allocator = allocator,
        .scratch = init.gpa,
        .guest_path = arguments.guest,
        .guest_source = context.guest_source,
        .threads = arguments.threads,
    }) catch |err| return fail_prover(arguments, prover, err);
    assert(prover.pool.worker_count >= 1);
    if (arguments.guest == null) {
        assert(prover.guest_compile_ns > 0);
        server_file.log(2, "compiled the guest in {d} ms", .{
            prover.guest_compile_ns / std.time.ns_per_ms,
        });
    }
    prover.warm_up() catch |err| return fail_prover(arguments, prover, err);
    assert(prover.arena.used == 0);
    const server = allocator.create(Server) catch {
        return fail_with(arguments.socket, "out of memory", .{});
    };
    const options: server_file.Options = .{ .affinity = affinity };
    server.init(prover, .{ .claim = &claim, .options = options }, &failure) catch {
        return fail_server(arguments.socket, &failure);
    };
    server.serve(&failure) catch return fail_server(arguments.socket, &failure);
}

/// Reads standard input until it ends, then exits. Upstream: the thread `main` starts for
/// `--exit-with-stdin`.
pub fn exit_with_stdin() noreturn {
    drain(0);
    std.process.exit(0);
}

/// Returns once `fd` ends or fails, its bytes discarded. Upstream: `io::copy` into `io::sink`.
/// A pipe may carry any number of bytes, so the writer bounds this loop.
pub fn drain(fd: i32) void {
    assert(fd >= 0);
    var buffer: [4096]u8 = undefined;
    while (true) {
        const count = linux.read(fd, &buffer, buffer.len);
        switch (linux.errno(count)) {
            .SUCCESS => if (count == 0) return,
            .INTR => continue,
            else => return,
        }
        assert(count <= buffer.len);
    }
}

fn fail_server(socket: []const u8, failure: *const server_file.Failure) u8 {
    var buffer: [message_bytes_max]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    failure.write(socket, &writer) catch {};
    assert(writer.end <= buffer.len);
    assert(writer.end > 0);
    return fail_with(socket, "{s}", .{writer.buffered()});
}

fn fail_prover(
    arguments: *const Arguments,
    prover: *const Aggregator,
    err: aggregator_file.Error,
) u8 {
    const socket = arguments.socket;
    const guest = arguments.guest orelse "";
    // The socket was claimed before the prover started, so its path fits.
    assert(socket.len < sidecar_path_bytes_max);
    return switch (err) {
        error.GuestUnreadable => fail_with(socket, "cannot read the guest {s}", .{guest}),
        error.GuestInvalid => fail_with(socket, "{s} is not a guest's compilation", .{guest}),
        error.GuestCompileFailed => fail_with(socket, "the guest does not compile: {s}", .{
            prover.compile_message[0..prover.compile_message_length],
        }),
        error.TooManyThreads => fail_with(socket, "at most {d} threads", .{
            @import("../parallel/pool.zig").workers_max,
        }),
        error.CpusUnavailable => fail_with(socket, "cannot read the CPUs it may run on", .{}),
        error.OutOfMemory => fail_with(socket, "out of memory for the prover", .{}),
        error.WarmUpFailed => fail_with(socket, "the warm-up's proofs failed", .{}),
    };
}

/// `leanvm-sidecar: <socket>: <message>` on standard error, and the exit status of a failure.
fn fail_with(socket: []const u8, comptime format: []const u8, arguments: anytype) u8 {
    comptime assert(format.len > 0);
    var buffer: [message_bytes_max]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    writer.print("leanvm-sidecar: {s}: " ++ format ++ "\n", .{socket} ++ arguments) catch {};
    write_all(2, writer.buffered());
    assert(writer.end <= buffer.len);
    return 1;
}

/// Writes every byte, ignoring errors: a closed standard stream loses the text, nothing more.
fn write_all(fd: i32, bytes: []const u8) void {
    assert(fd >= 0);
    var rest = bytes;
    // Each write moves at least one byte, or ends the loop.
    for (0..bytes.len + 1) |_| {
        if (rest.len == 0) return;
        const written = linux.write(fd, rest.ptr, rest.len);
        if (linux.errno(written) != .SUCCESS or written == 0) return;
        rest = rest[written..];
    }
    assert(rest.len == 0);
}

fn signal_ignore(signal: linux.SIG) void {
    assert(signal != .KILL);
    const action: linux.Sigaction = .{
        .handler = .{ .handler = linux.SIG.IGN },
        .mask = linux.sigemptyset(),
        .flags = 0,
    };
    const result = linux.sigaction(signal, &action, null);
    assert(linux.errno(result) == .SUCCESS);
}

const testing = std.testing;

fn expect_usage(expected: []const u8, argv: []const []const u8) !void {
    assert(argv.len > 0);
    assert(expected.len > 0);
    var usage: Usage = undefined;
    try testing.expectError(error.Usage, parse(argv, &usage));
    var buffer: [message_bytes_max]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try usage.write(&writer);
    try testing.expect(std.mem.startsWith(u8, writer.buffered(), expected));
}

test "sidecar server: the flags parse as upstream's" {
    var usage: Usage = undefined;
    const run_command = try parse(&.{ "leanvm-sidecar", "--socket", "/s.sock" }, &usage);
    try testing.expectEqualStrings("/s.sock", run_command.run.socket);
    try testing.expectEqual(0, run_command.run.threads);
    try testing.expect(!run_command.run.exit_with_stdin);
    try testing.expect(run_command.run.guest == null);
    const all = try parse(&.{
        "leanvm-sidecar", "--threads=3", "--exit-with-stdin",
        "--guest",        "other.bin",   "--socket=/t.sock",
    }, &usage);
    try testing.expectEqualStrings("/t.sock", all.run.socket);
    try testing.expectEqual(3, all.run.threads);
    try testing.expect(all.run.exit_with_stdin);
    try testing.expectEqualStrings("other.bin", all.run.guest.?);
    try expect_usage("error: the following required", &.{"leanvm-sidecar"});
    try expect_usage("error: unexpected argument '--port'", &.{ "x", "--port", "1" });
    try expect_usage("error: a value is required for '--socket'", &.{ "x", "--socket" });
    try expect_usage("error: invalid value '-1'", &.{ "x", "--socket", "s", "--threads", "-1" });
    try expect_usage("error: the argument '--socket'", &.{ "x", "--socket", "a", "--socket=b" });
}

test "sidecar server: --version prints the release and the prover" {
    var usage: Usage = undefined;
    try testing.expectEqual(Command.version, try parse(&.{ "x", "--version" }, &usage));
    // As clap, it answers before checking the rest.
    try testing.expectEqual(Command.version, try parse(&.{ "x", "-V", "--bogus" }, &usage));
    try testing.expectEqual(Command.help, try parse(&.{ "x", "--help" }, &usage));
    // Upstream's binary at the pin prints the same line.
    try testing.expectEqualStrings("leanvm-sidecar 0.16.0 (stable prover)\n", version_text);
}

test "sidecar server: draining standard input returns once it closes" {
    var pipe: [2]i32 = undefined;
    try testing.expectEqual(.SUCCESS, linux.errno(linux.pipe2(&pipe, .{ .CLOEXEC = true })));
    defer _ = linux.close(pipe[0]);
    const thread = try std.Thread.spawn(.{}, drain, .{pipe[0]});
    write_all(pipe[1], "bytes the sidecar never reads");
    _ = linux.close(pipe[1]);
    // It returns, so the binary's watcher exits.
    thread.join();
}
