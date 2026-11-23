//! The server's own paths, as upstream's tests drive its binary: each test forks a process that
//! serves a scripted backend on a socket of its own, talks to it as a client in any language
//! would, and kills it. The scripted backend proves nothing, so these run in every build mode:
//! the socket's lock, the connection limit, malformed and oversized requests, the queue's order
//! and the requests it drops, verifying beside proving, and the exit when standard input closes.
//! A release build also checks the aggregator on upstream's recorded aggregates. The binary's
//! proofs are checked against upstream's sidecar by running upstream's own tests on it.
//!
//! Test-only. Upstream: `bins/leanvm-sidecar/tests/sidecar.rs`, and the tests of
//! `crates/sidecar/src/server.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const vectors = @import("../testing/vectors.zig");
const sidecar = @import("sidecar.zig");
const wire = @import("wire.zig");
const wire_server = @import("wire_server.zig");
const server_file = @import("server.zig");
const aggregator_file = @import("aggregator.zig");
const cli = @import("../cli/leanvm_sidecar.zig");
const assert = stdx.assert;
const linux = std.os.linux;
const testing = std.testing;
const Atomic = std.atomic.Value;
const AggregateClaims = schemes.claims.AggregateClaims;
const IoError = sidecar.IoError;
const UnixStream = sidecar.UnixStream;
const Rejection = sidecar.Rejection;
const Answer = aggregator_file.Answer;

const connections_max = server_file.connections_max;
/// What the scripted backend's proofs are.
const fake_proof = "fake proof";
/// How long a test waits for the server to answer, in polls of `poll_ns`.
const polls_max = 2000;
const poll_ns = 10 * std.time.ns_per_ms;
/// The longest response a test reads.
const response_bytes_max = 4096;

/// What the scripted backend says it did, in memory the forked process shares with the test.
const Shared = extern struct {
    /// Aggregations it was asked to prove, then their rates in the order it took them.
    entered: Atomic(u32),
    rates: [connections_max]u8,
};

/// Proves nothing: an aggregation is refused at rate 0 and otherwise proven by `fake_proof`, and
/// a proof is valid if it is `fake_proof`. With a gate, each aggregation waits for a byte on it
/// first, so that a test holds the prover.
const Fake = struct {
    pub const prover_name = "fake";

    gate: i32,
    shared: *Shared,

    pub fn aggregate(fake: *Fake, request: *const wire_server.Request, target: []u8) Answer {
        assert(target.len >= response_bytes_max);
        assert(request.children_count <= wire_server.recursions_max);
        const entered = fake.shared.entered.load(.seq_cst);
        if (entered < connections_max) fake.shared.rates[entered] = request.log_inv_rate;
        fake.shared.entered.store(entered + 1, .seq_cst);
        if (fake.gate >= 0) gate_pass(fake.gate);
        const outcome: wire_server.Outcome = if (request.log_inv_rate == 0) .{ .rejected = .{
            .rejection = .invalid_input,
            .message = "log_inv_rate out of range",
        } } else .{ .ok = .{ .claims = .empty, .proof = fake_proof } };
        return .{
            .frame = wire_server.encode_response(&outcome, target),
            .rejected = if (outcome == .rejected) outcome.rejected else null,
        };
    }

    pub fn verify(
        fake: *Fake,
        slot: u32,
        claims: *const AggregateClaims,
        proof: []const u8,
    ) bool {
        assert(slot < connections_max);
        assert(fake.shared.entered.load(.seq_cst) <= 1 << 16);
        return claims.equal(&AggregateClaims.empty) and std.mem.eql(u8, proof, fake_proof);
    }
};

fn gate_pass(gate: i32) void {
    assert(gate >= 0);
    assert(gate != 0);
    var byte: [1]u8 = undefined;
    for (0..1 << 16) |_| {
        const count = linux.read(gate, &byte, 1);
        if (linux.errno(count) != .INTR) break;
    }
}

/// The forked process's server and backend: a fork's copy of these globals is its own.
var child_server: server_file.Server(Fake) = undefined;
var child_fake: Fake = undefined;

/// A sidecar process serving the scripted backend, on a socket in a directory of its own under
/// `.zig-cache/tmp`, its log beside the socket.
const Process = struct {
    tmp: testing.TmpDir,
    path_buffer: [64]u8,
    path: []const u8,
    log_path_buffer: [64]u8,
    log_path: [:0]const u8,
    pid: i32,
    reaped: bool,
    stdin_write: i32,
    gate_write: i32,
    shared: *Shared,

    const Setup = struct {
        gated: bool = false,
        exit_with_stdin: bool = false,
    };

    /// Forks the sidecar and connects to it once it serves: that first connection is the
    /// returned stream, its hello read, as upstream's `start` returns its client.
    fn start(process: *Process, setup: Setup) !UnixStream {
        process.tmp = testing.tmpDir(.{});
        errdefer process.tmp.cleanup();
        process.path = try std.fmt.bufPrint(&process.path_buffer, ".zig-cache/tmp/{s}/s.sock", .{
            &process.tmp.sub_path,
        });
        process.log_path = try std.mem.printSentinel(
            &process.log_path_buffer,
            ".zig-cache/tmp/{s}/log",
            .{&process.tmp.sub_path},
            0,
        );
        process.shared = try shared_map();
        errdefer _ = linux.munmap(@ptrCast(process.shared), std.heap.page_size_min);
        const stdin = try pipe();
        errdefer _ = linux.close(stdin[1]);
        const gate = try pipe();
        errdefer _ = linux.close(gate[1]);
        process.stdin_write = stdin[1];
        process.gate_write = gate[1];
        process.reaped = false;
        const forked = linux.fork();
        try testing.expectEqual(.SUCCESS, linux.errno(forked));
        if (forked == 0) {
            child_run(process, .{ .setup = setup, .stdin = stdin[0], .gate = gate[0] });
        }
        process.pid = @intCast(forked);
        errdefer process.kill();
        _ = linux.close(stdin[0]);
        _ = linux.close(gate[0]);
        assert(process.pid > 0);
        assert(process.path.len < 108);
        return process.connect_when_serving();
    }

    fn kill(process: *Process) void {
        assert(process.pid > 0);
        assert(!process.reaped);
        _ = linux.kill(process.pid, .KILL);
        var status: u32 = 0;
        _ = linux.waitpid(process.pid, @ptrCast(&status), 0);
        process.reaped = true;
    }

    fn connect_when_serving(process: *const Process) !UnixStream {
        assert(process.pid > 0);
        assert(process.path.len > 0);
        for (0..polls_max) |_| {
            if (connect_hello(process.path)) |stream| return stream else |_| {}
            sleep(poll_ns);
        }
        return error.NeverServed;
    }

    fn stop(process: *Process) void {
        assert(process.pid > 0);
        if (!process.reaped) process.kill();
        assert(process.reaped);
        _ = linux.close(process.stdin_write);
        _ = linux.close(process.gate_write);
        _ = linux.munmap(@ptrCast(process.shared), std.heap.page_size_min);
        process.tmp.cleanup();
        process.* = undefined;
    }

    /// The process's exit status once it exits, null if it still runs after the polls.
    fn exited(process: *Process) ?u32 {
        assert(!process.reaped);
        assert(process.pid > 0);
        for (0..polls_max) |_| {
            var status: u32 = 0;
            const waited = linux.waitpid(process.pid, @ptrCast(&status), linux.W.NOHANG);
            if (waited == process.pid) {
                process.reaped = true;
                return status;
            }
            sleep(poll_ns);
        }
        return null;
    }

    /// Whether the log holds `line`, a whole line.
    fn logged(process: *const Process, line: []const u8) !bool {
        assert(line.len > 0);
        var buffer: [1 << 14]u8 = undefined;
        const log = try process.tmp.dir.readFile(testing.io, "log", &buffer);
        assert(log.len <= buffer.len);
        var lines = std.mem.splitScalar(u8, log, '\n');
        for (0..buffer.len) |_| {
            const next = lines.next() orelse return false;
            if (std.mem.eql(u8, next, line)) return true;
        }
        return false;
    }
};

/// The forked process: it serves until the test kills it, or until its standard input closes.
fn child_run(process: *const Process, child: struct {
    setup: Process.Setup,
    stdin: i32,
    gate: i32,
}) noreturn {
    assert(child.stdin >= 0);
    assert(child.gate >= 0);
    // Should the test process die, so does its sidecar.
    _ = linux.prctl(@backingInt(linux.PR.SET_PDEATHSIG), @backingInt(linux.SIG.KILL), 0, 0, 0);
    const flags: linux.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true };
    const log_fd = linux.openat(linux.AT.FDCWD, process.log_path, flags, 0o600);
    if (linux.errno(log_fd) != .SUCCESS) linux.exit_group(2);
    // A panic's message goes to the log too, and the sidecar reads the test's pipe, never the
    // test runner's.
    _ = linux.dup2(@intCast(log_fd), 2);
    _ = linux.dup2(child.stdin, 0);
    // The pipes' writing ends are the test's: with a copy here, they would never end.
    _ = linux.close(process.stdin_write);
    _ = linux.close(process.gate_write);
    if (child.setup.exit_with_stdin) {
        const watcher = std.Thread.spawn(.{}, cli.exit_with_stdin, .{}) catch linux.exit_group(3);
        watcher.detach();
    }
    child_fake = .{ .gate = if (child.setup.gated) child.gate else -1, .shared = process.shared };
    var failure: server_file.Failure = undefined;
    const claim = server_file.claim(process.path, &failure) catch linux.exit_group(4);
    child_server.init(&child_fake, .{ .claim = &claim, .options = .{} }, &failure) catch
        linux.exit_group(5);
    child_server.serve(&failure) catch linux.exit_group(6);
}

fn shared_map() !*Shared {
    const protection: linux.PROT = .{ .READ = true, .WRITE = true };
    const flags: linux.MAP = .{ .TYPE = .SHARED, .ANONYMOUS = true };
    const mapped = linux.mmap(null, std.heap.page_size_min, protection, flags, -1, 0);
    try testing.expectEqual(.SUCCESS, linux.errno(mapped));
    const shared: *Shared = @ptrFromInt(mapped);
    assert(@sizeOf(Shared) <= std.heap.page_size_min);
    // A fresh anonymous mapping is zeros.
    assert(shared.entered.load(.seq_cst) == 0);
    return shared;
}

fn pipe() ![2]i32 {
    var result: [2]i32 = undefined;
    try testing.expectEqual(.SUCCESS, linux.errno(linux.pipe2(&result, .{ .CLOEXEC = true })));
    assert(result[0] >= 0);
    assert(result[1] >= 0);
    return result;
}

fn sleep(nanoseconds: u64) void {
    assert(nanoseconds > 0);
    assert(nanoseconds < std.time.ns_per_s);
    const duration: linux.timespec = .{ .sec = 0, .nsec = @intCast(nanoseconds) };
    _ = linux.nanosleep(&duration, null);
}

/// Connects and reads the hello, which must be the scripted backend's.
fn connect_hello(path: []const u8) !UnixStream {
    assert(path.len > 0);
    var io_error: IoError = undefined;
    const stream = try UnixStream.connect(path, &io_error);
    errdefer stream.close();
    var buffer: [response_bytes_max]u8 = undefined;
    const incoming = try wire.read_frame(stream, buffer.len, &buffer, &io_error);
    if (incoming != .body) return error.NoHello;
    const hello = wire.decode_hello(incoming.body) orelse return error.NoHello;
    try testing.expectEqualStrings(Fake.prover_name, hello.prover);
    try testing.expectEqual(wire_server.request_bytes_max, hello.max_request);
    assert(stream.fd >= 0);
    return stream;
}

/// Sends `body` as one frame.
fn send(stream: UnixStream, body: []const u8) !void {
    assert(stream.fd >= 0);
    assert(body.len <= wire_server.request_bytes_max);
    var length: [wire.length_bytes]u8 = undefined;
    std.mem.writeInt(u64, &length, body.len, .little);
    var io_error: IoError = undefined;
    try stream.write_all(&length, &io_error);
    try stream.write_all(body, &io_error);
}

/// The next response's body, in `buffer`.
fn receive(stream: UnixStream, buffer: *[response_bytes_max]u8) ![]const u8 {
    assert(stream.fd >= 0);
    var io_error: IoError = undefined;
    const incoming = try wire.read_frame(stream, buffer.len, buffer, &io_error);
    if (incoming != .body) return error.NoResponse;
    assert(incoming.body.len <= buffer.len);
    return incoming.body;
}

fn expect_rejected(stream: UnixStream, rejection: Rejection, message: []const u8) !void {
    assert(message.len > 0);
    assert(stream.fd >= 0);
    var buffer: [response_bytes_max]u8 = undefined;
    const response = wire.decode_response(try receive(stream, &buffer)) orelse {
        return error.Undecodable;
    };
    try testing.expectEqual(rejection, response.rejected.rejection);
    try testing.expectEqualStrings(message, response.rejected.message);
}

fn expect_proven(stream: UnixStream) !void {
    assert(stream.fd >= 0);
    var buffer: [response_bytes_max]u8 = undefined;
    const response = wire.decode_response(try receive(stream, &buffer)) orelse {
        return error.Undecodable;
    };
    try testing.expect(response.ok.claims.equal(&AggregateClaims.empty));
    try testing.expectEqualStrings(fake_proof, response.ok.proof);
}

fn expect_verdict(stream: UnixStream, expected: bool) !void {
    assert(stream.fd >= 0);
    var buffer: [response_bytes_max]u8 = undefined;
    const response = wire.decode_verdict(try receive(stream, &buffer)) orelse {
        return error.Undecodable;
    };
    try testing.expectEqual(expected, response.ok);
}

/// Sends an aggregation of nothing, of `children` empty children and `blobs` zero blobs.
fn send_aggregate(stream: UnixStream, request: struct {
    log_inv_rate: u8,
    children: u32 = 0,
    blobs: u32 = 0,
}) !void {
    assert(request.children <= 2 * connections_max);
    assert(request.blobs <= 2 * wire_server.da_rows_max);
    const gpa = testing.allocator;
    const children = try gpa.alloc(wire.Proven, request.children);
    defer gpa.free(children);
    @memset(children, .{ .claims = .empty, .proof = &.{} });
    const blobs = try gpa.alloc(wire.Blob, request.blobs);
    defer gpa.free(blobs);
    @memset(std.mem.sliceAsBytes(blobs), 0);
    const aggregate: wire.AggregateRequest = .{
        .children = children,
        .raw_lean_xmss = &.{},
        .raw_lean_sphincs = &.{},
        .blobs = blobs,
        .output = .all,
        .log_inv_rate = request.log_inv_rate,
    };
    const frame = try gpa.alloc(u8, wire.aggregate_request_bytes(&aggregate));
    defer gpa.free(frame);
    var io_error: IoError = undefined;
    try stream.write_all(wire.encode_request(&aggregate, frame), &io_error);
}

fn send_verify(stream: UnixStream, proof: []const u8) !void {
    assert(proof.len <= 64);
    assert(stream.fd >= 0);
    var frame: [128]u8 = undefined;
    var io_error: IoError = undefined;
    try stream.write_all(wire.encode_verify(&AggregateClaims.empty, proof, &frame), &io_error);
}

// Upstream: the end of `sidecar_end_to_end`, and `lock` and `remove_stale`, which the binary's
// second run and restart exercise there.
test "sidecar server: one sidecar per socket, and a stale socket is replaced" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buffer: [64]u8 = undefined;
    const path = try std.mem.printSentinel(
        &path_buffer,
        ".zig-cache/tmp/{s}/s.sock",
        .{&tmp.sub_path},
        0,
    );
    var failure: server_file.Failure = undefined;
    const first = try server_file.claim(path, &failure);
    try testing.expectError(error.Failed, server_file.claim(path, &failure));
    try expect_failure("another sidecar serves ", path, &failure);
    _ = linux.close(first.lock_fd);

    // Something else listens on the socket: it is left alone.
    const listener = try listen(path);
    try testing.expectError(error.Failed, server_file.claim(path, &failure));
    try expect_failure("something else listens on ", path, &failure);
    _ = linux.close(listener);
    // Nothing listens now: the socket is stale, and the next sidecar removes it.
    const restarted = try server_file.claim(path, &failure);
    var status: linux.Statx = undefined;
    const found = linux.statx(linux.AT.FDCWD, path, 0, .{ .TYPE = true }, &status);
    try testing.expectEqual(.NOENT, linux.errno(found));
    _ = linux.close(restarted.lock_fd);

    // A file that is not a socket is not removed.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "s.sock", .data = "a file" });
    try testing.expectError(error.Failed, server_file.claim(path, &failure));
    try testing.expectEqual(server_file.Failure.not_socket, failure);
    const long: [108]u8 = @splat('a');
    try testing.expectError(error.Failed, server_file.claim(&long, &failure));
    try expect_failure("path must be shorter than SUN_LEN", "", &failure);
}

fn expect_failure(
    prefix: []const u8,
    path: []const u8,
    failure: *const server_file.Failure,
) !void {
    assert(prefix.len > 0);
    assert(path.len < 108);
    var buffer: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try failure.write(path, &writer);
    var expected_buffer: [256]u8 = undefined;
    const expected = try std.fmt.bufPrint(&expected_buffer, "{s}{s}", .{ prefix, path });
    try testing.expectEqualStrings(expected, writer.buffered());
}

/// A socket listening at `path`, which is not a sidecar.
fn listen(path: [:0]const u8) !i32 {
    assert(path.len < 108);
    const made = linux.socket(linux.AF.UNIX, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
    try testing.expectEqual(.SUCCESS, linux.errno(made));
    const fd: i32 = @intCast(made);
    var address: linux.sockaddr.un = .{ .path = @splat(0) };
    @memcpy(address.path[0..path.len], path);
    const bound = linux.bind(fd, @ptrCast(&address), @sizeOf(linux.sockaddr.un));
    try testing.expectEqual(.SUCCESS, linux.errno(bound));
    try testing.expectEqual(.SUCCESS, linux.errno(linux.listen(fd, 1)));
    assert(fd >= 0);
    return fd;
}

// Upstream: "Three connections are open: a 17th fails at once, and one more connects once
// another closes", in `sidecar_end_to_end`.
test "sidecar server: 16 connections at once, and a 17th is closed before its hello" {
    var process: Process = undefined;
    const first = try process.start(.{});
    defer process.stop();
    var open: [connections_max]UnixStream = undefined;
    open[0] = first;
    var open_count: u32 = 1;
    defer for (open[0..open_count]) |stream| stream.close();
    for (open[1..]) |*stream| {
        stream.* = try connect_hello(process.path);
        open_count += 1;
    }
    try testing.expectError(error.NoHello, connect_hello(process.path));
    open_count -= 1;
    open[open_count].close();
    for (0..polls_max + 1) |poll| {
        try testing.expect(poll < polls_max);
        open[open_count] = connect_hello(process.path) catch {
            sleep(poll_ns);
            continue;
        };
        open_count += 1;
        break;
    }
    try testing.expectEqual(connections_max, open_count);
    try testing.expect(try process.logged("a connection refused: 16 open"));
}

// Upstream: "Refusals leave the connection in step" and the unknown operation of
// `sidecar_end_to_end`, and `requests_round_trip_and_truncations_are_refused`.
test "sidecar server: refusals leave the connection usable" {
    var process: Process = undefined;
    const stream = try process.start(.{});
    defer process.stop();
    defer stream.close();
    for (0..2) |_| {
        try send(stream, &.{7});
        try expect_rejected(stream, .malformed, "unknown operation 7");
    }
    try send(stream, &.{});
    try expect_rejected(stream, .malformed, "malformed request: empty");
    try send(stream, &([_]u8{ wire.operation_verify, 0 } ++ @as([8]u8, @splat(0))));
    try expect_rejected(stream, .malformed, "malformed request: claims");
    try send_aggregate(stream, .{ .log_inv_rate = 1, .children = 17 });
    try expect_rejected(stream, .invalid_input, "more than MAX_RECURSIONS children");
    try send_aggregate(stream, .{ .log_inv_rate = 1, .blobs = 33 });
    try expect_rejected(stream, .invalid_input, "33 blobs: expected 1 to 32");
    try send_aggregate(stream, .{ .log_inv_rate = 0 });
    try expect_rejected(stream, .invalid_input, "log_inv_rate out of range");
    try send_verify(stream, fake_proof);
    try expect_verdict(stream, true);
    try send_verify(stream, "another proof");
    try expect_verdict(stream, false);
    try send_aggregate(stream, .{ .log_inv_rate = 1, .blobs = 1 });
    try expect_proven(stream);
    try testing.expect(try process.logged("a request refused (Malformed): unknown operation 7"));
    try testing.expect(try process.logged("a request refused (InvalidInput): " ++
        "more than MAX_RECURSIONS children"));
    try testing.expect(try process.logged("0 children, 0 leanXMSS, 0 leanSPHINCS, 0 blobs, " ++
        "rate 0: refused (InvalidInput): log_inv_rate out of range"));
    try testing.expect(try process.logged("0 children, 0 leanXMSS, 0 leanSPHINCS, 1 blobs, " ++
        "rate 1: proven"));
}

test "sidecar server: a request over the max request is refused unread, and closes" {
    var process: Process = undefined;
    const stream = try process.start(.{});
    defer process.stop();
    defer stream.close();
    var length: [wire.length_bytes]u8 = undefined;
    std.mem.writeInt(u64, &length, wire_server.request_bytes_max + 1, .little);
    var io_error: IoError = undefined;
    try stream.write_all(&length, &io_error);
    const message = "a request of 67108865 bytes, the sidecar takes at most 67108864";
    try expect_rejected(stream, .malformed, message);
    var buffer: [response_bytes_max]u8 = undefined;
    try testing.expectError(error.NoResponse, receive(stream, &buffer));
    try testing.expect(try process.logged("a request refused (Malformed): " ++ message));
}

// The README: "Requests are proven one at a time, in the order they arrive. Closing the
// connection drops a request whose proof has not started", and verify "answered without
// waiting for proofs in progress".
test "sidecar server: proven in order, verified meanwhile, and dropped once its client hangs up" {
    var process: Process = undefined;
    const first = try process.start(.{ .gated = true });
    defer process.stop();
    defer first.close();
    try send_aggregate(first, .{ .log_inv_rate = 1 });
    try wait_entered(process.shared, 1);
    // The prover holds the first request: a verification on another connection is answered.
    const verifying = try connect_hello(process.path);
    defer verifying.close();
    try send_verify(verifying, fake_proof);
    try expect_verdict(verifying, true);
    // Queued behind it, then its client hangs up.
    const hung_up = try connect_hello(process.path);
    try send_aggregate(hung_up, .{ .log_inv_rate = 2 });
    sleep(100 * std.time.ns_per_ms);
    hung_up.close();
    var later: [2]UnixStream = undefined;
    for (&later, [_]u8{ 3, 4 }) |*stream, rate| {
        stream.* = try connect_hello(process.path);
        try send_aggregate(stream.*, .{ .log_inv_rate = rate });
        sleep(100 * std.time.ns_per_ms);
    }
    defer for (later) |stream| stream.close();
    const gate: [3]u8 = @splat(0);
    const written = linux.write(process.gate_write, &gate, gate.len);
    try testing.expectEqual(gate.len, written);
    try expect_proven(first);
    for (later) |stream| try expect_proven(stream);
    try testing.expectEqual(3, process.shared.entered.load(.seq_cst));
    try testing.expectEqualSlices(u8, &.{ 1, 3, 4 }, process.shared.rates[0..3]);
    try testing.expect(try process.logged("0 children, 0 leanXMSS, 0 leanSPHINCS, 0 blobs, " ++
        "rate 2: dropped, its client hung up"));
}

fn wait_entered(shared: *const Shared, count: u32) !void {
    assert(count > 0);
    assert(count <= connections_max);
    for (0..polls_max) |_| {
        if (shared.entered.load(.seq_cst) >= count) return;
        sleep(poll_ns);
    }
    return error.NeverEntered;
}

// Upstream: `--exit-with-stdin`, which `lpq_sidecar_start` launches the binary with.
test "sidecar server: --exit-with-stdin exits once standard input closes" {
    var process: Process = undefined;
    const stream = try process.start(.{ .exit_with_stdin = true });
    defer process.stop();
    defer stream.close();
    _ = linux.close(process.stdin_write);
    process.stdin_write = try pipe_spare();
    const status = process.exited() orelse return error.NeverExited;
    try testing.expect(linux.W.IFEXITED(status));
    try testing.expectEqual(0, linux.W.EXITSTATUS(status));
    // Its connections close with it.
    var buffer: [response_bytes_max]u8 = undefined;
    try testing.expectError(error.NoResponse, receive(stream, &buffer));
}

/// A descriptor for `stop` to close in place of one a test closed itself.
fn pipe_spare() !i32 {
    const ends = try pipe();
    assert(ends[0] >= 0);
    _ = linux.close(ends[0]);
    assert(ends[1] >= 0);
    return ends[1];
}

test "sidecar server: the client speaks to the server" {
    const storage = try testing.allocator.alloc(u8, sidecar.client.storage_bytes);
    defer testing.allocator.free(storage);
    var process: Process = undefined;
    const first = try process.start(.{});
    defer process.stop();
    defer first.close();
    var failure: sidecar.Failure = undefined;
    var connected = try sidecar.Client.connect(process.path, storage, &failure);
    defer connected.client.close();
    try testing.expectEqualStrings(Fake.prover_name, connected.hello.prover);
    try testing.expectEqual(wire_server.request_bytes_max, connected.client.max_request);
    const proven = try connected.client.aggregate(&.{
        .children = &.{},
        .raw_lean_xmss = &.{},
        .raw_lean_sphincs = &.{},
        .blobs = &.{},
        .output = .all,
        .log_inv_rate = 2,
    }, &failure);
    try testing.expectEqualStrings(fake_proof, proven.proof);
    try testing.expect(try connected.client.verify(&AggregateClaims.empty, fake_proof, &failure));
}

/// `output.bin` of a workload: the claims' bytes and the aggregate's, each after its length.
fn output_parts(bytes: []const u8) [2][]const u8 {
    assert(bytes.len > 8);
    var parts: [2][]const u8 = undefined;
    var rest = bytes;
    for (&parts) |*part| {
        const length = std.mem.readInt(u32, rest[0..4], .little);
        part.* = rest[4..][0..length];
        rest = rest[4 + length ..];
    }
    assert(rest.len == 0);
    return parts;
}

/// The response's rejection, after the aggregator answered the request `frame` encodes.
fn aggregate_rejected(
    prover: *aggregator_file.Aggregator,
    frame: []const u8,
    target: []u8,
) !wire.Rejected {
    assert(frame.len > wire.length_bytes);
    assert(target.len >= response_bytes_max);
    var call: wire_server.Call = undefined;
    try testing.expectEqual(null, wire_server.decode_request(frame[wire.length_bytes..], &call));
    const answer = prover.aggregate(&call.aggregate, target);
    const response = wire.decode_response(answer.frame[wire.length_bytes..]).?;
    try testing.expectEqual(response.rejected.rejection, answer.rejected.?.rejection);
    return response.rejected;
}

// Proving is a release build's: Debug's field arithmetic is too slow for the guest. The arena is
// small, so that a request is refused as one too large for the memory, before it proves.
test "sidecar server: the aggregator verifies upstream's aggregates and refuses past its memory" {
    if (builtin.mode == .debug) return error.SkipZigTest;
    const gpa = testing.allocator;
    var memory: std.heap.ArenaAllocator = .init(gpa);
    defer memory.deinit();
    const prover = try gpa.create(aggregator_file.Aggregator);
    defer gpa.destroy(prover);
    // The pool pins this thread to a core: the tests after this one run where they ran before.
    var affinity: linux.cpu_set_t = @splat(0);
    const got = linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &affinity);
    try testing.expectEqual(.SUCCESS, linux.errno(got));
    defer linux.sched_setaffinity(0, &affinity) catch {};
    try prover.init(&.{
        .io = testing.io,
        .allocator = memory.allocator(),
        .scratch = gpa,
        .guest_path = "vectors/generated/workloads/guest/program.bin",
        .threads = 2,
        .arena_bytes = 64 << 20,
    });
    defer prover.deinit();
    const output = try vectors.read(gpa, "generated/workloads/recursion2/output.bin");
    defer gpa.free(output);
    const claims_bytes, const proof = output_parts(output);
    const claims = AggregateClaims.from_bytes(claims_bytes).?;
    try testing.expect(prover.verify(0, &claims, proof));
    try testing.expect(!prover.verify(1, &AggregateClaims.empty, proof));
    try testing.expect(!prover.verify(2, &claims, proof[0 .. proof.len - 1]));
    const tampered = try gpa.dupe(u8, proof);
    defer gpa.free(tampered);
    tampered[tampered.len / 2] ^= 1;
    try testing.expect(!prover.verify(15, &claims, tampered));

    const target = try gpa.alloc(u8, aggregator_file.response_bytes_max);
    defer gpa.free(target);
    const child: wire.Proven = .{ .claims = claims, .proof = proof[0..100] };
    const blob: [1]wire.Blob = .{@splat(0)};
    var request: wire.AggregateRequest = .{
        .children = (&child)[0..1],
        .raw_lean_xmss = &.{},
        .raw_lean_sphincs = &.{},
        .blobs = &.{},
        .output = .all,
        .log_inv_rate = 1,
    };
    // Room for the longest request here: the child, or the blob.
    const child_bytes = wire.aggregate_request_bytes(&request);
    request.blobs = &blob;
    const frame = try gpa.alloc(u8, @max(child_bytes, wire.aggregate_request_bytes(&request)));
    defer gpa.free(frame);
    request.blobs = &.{};
    var rejected = try aggregate_rejected(prover, wire.encode_request(&request, frame), target);
    try testing.expectEqual(Rejection.invalid_child, rejected.rejection);
    try testing.expectEqualStrings("child 0's proof does not decode", rejected.message);
    request.children = &.{};
    request.log_inv_rate = 5;
    rejected = try aggregate_rejected(prover, wire.encode_request(&request, frame), target);
    try testing.expectEqualStrings("log_inv_rate out of range", rejected.message);
    request.log_inv_rate = 1;
    request.blobs = &blob;
    rejected = try aggregate_rejected(prover, wire.encode_request(&request, frame), target);
    try testing.expectEqual(Rejection.proving_failed, rejected.rejection);
    try testing.expectEqualStrings("proving failed", rejected.message);
}
