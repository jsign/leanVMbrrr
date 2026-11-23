//! The sidecar's server. A thread per connection reads and decodes requests and verifies proofs,
//! and the thread that calls `serve`, the one that started the prover's pool, proves the
//! aggregations one at a time, in the order they arrive.
//!
//! Everything is taken at startup. The `connections_max` connections each have a slot: a thread,
//! started once, and the storage of one request, which its response is then written over. The
//! accept thread hands a connection to a free slot, and closes it at once when none is free, so
//! that its client fails rather than wait. A slot queues an aggregation by taking a ticket, and
//! the prover takes the tickets in order, so requests are proven in the order they arrive.
//!
//! The server is generic over what proves and verifies, as upstream's is over its prover: the
//! binary runs the aggregation (`aggregator.zig`), and the tests a scripted one.
//!
//! Upstream: `crates/sidecar/src/server.rs` (`serve`, `lock`, `remove_stale`, `prove_forever`,
//! `hung_up`, `accept`, `Slot`, `connection`, `log`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const schemes = @import("../schemes/schemes.zig");
const sidecar = @import("sidecar.zig");
const wire = @import("wire.zig");
const wire_server = @import("wire_server.zig");
const aggregator = @import("aggregator.zig");
const assert = stdx.assert;
const linux = std.os.linux;
const Atomic = std.atomic.Value;
const AggregateClaims = schemes.claims.AggregateClaims;
const IoError = sidecar.IoError;
const UnixStream = sidecar.UnixStream;
const Answer = aggregator.Answer;

/// The longest request body taken. Upstream: `MAX_REQUEST`.
pub const request_bytes_max = wire_server.request_bytes_max;
/// The most connections served at once; another is closed before its hello, so its client fails
/// rather than wait. With `request_bytes_max`, it bounds the memory requests hold, queued ones
/// included: each connection has at most one. Upstream: `MAX_CONNECTIONS`.
pub const connections_max = wire_server.connections_max;
/// Connections the kernel keeps waiting to be accepted.
const backlog = 128;
/// How long accepting waits after an error, out of file descriptors say, rather than spin.
/// Upstream: the 100 ms of `accept`.
const accept_retry_ns = 100 * std.time.ns_per_ms;
/// The longest line logged: a request's summary and a refusal's message fit.
const log_line_bytes_max = 512;
/// The longest refusal message the server formats.
const message_bytes_max = 128;
/// The longest hello: the tag and a prover's name.
const hello_bytes_max = 64;
/// The longest socket path, as `sockaddr_un` takes it, and its lock's.
const path_bytes_max = sidecar.unix_stream.path_bytes_max;
const lock_suffix = ".lock";

comptime {
    // A response is written over its request's storage: the largest, an aggregate's claims and
    // its proof, fits.
    assert(aggregator.response_bytes_max <= request_bytes_max);
    assert(wire.length_bytes + 1 + 8 + message_bytes_max <= request_bytes_max);
    assert(connections_max == 16);
}

/// Why the server could not start serving. Upstream: the `io::Error` of `serve`.
pub const Failure = union(enum) {
    io: IoError,
    /// Another sidecar holds the socket's lock.
    another_sidecar,
    /// Something that is not a socket is at the socket's path.
    not_socket,
    /// Something that is not ours listens on the socket.
    something_listens,

    /// Upstream: the `Display` of each error, which `main` prints after the socket's path.
    pub fn write(
        failure: *const Failure,
        socket: []const u8,
        writer: *std.Io.Writer,
    ) std.Io.Writer.Error!void {
        // A server fails before any connection, so never as a client does.
        assert(failure.* != .io or failure.io != .closed_before_hello);
        assert(failure.* != .io or failure.io != .unexpected_eof);
        switch (failure.*) {
            .io => |io_error| try io_error.write(writer),
            .another_sidecar => {
                try writer.writeAll("another sidecar serves ");
                try sidecar.write_lossy(socket, writer);
            },
            .not_socket => {
                try sidecar.write_lossy(socket, writer);
                try writer.writeAll(" is not a socket");
            },
            .something_listens => {
                try writer.writeAll("something else listens on ");
                try sidecar.write_lossy(socket, writer);
            },
        }
    }
};

/// The socket's path, owned by this process: its lock is held until the process ends.
pub const Claim = struct {
    path: []const u8,
    lock_fd: i32,
};

/// Checks the socket's path, locks `<socket>.lock`, so that one sidecar at a time owns the
/// socket, and removes a stale socket a sidecar that stopped left. A second sidecar on the same
/// socket fails here, before it starts anything. Upstream: the first lines of `serve`.
pub fn claim(socket: []const u8, failure: *Failure) error{Failed}!Claim {
    var path_buffer: [path_bytes_max]u8 = undefined;
    const path = try path_z(socket, &path_buffer, failure);
    const lock_fd = try lock(socket, failure);
    errdefer _ = linux.close(lock_fd);
    try remove_stale(socket, path, failure);
    assert(lock_fd >= 0);
    assert(path[socket.len] == 0);
    return .{ .path = socket, .lock_fd = lock_fd };
}

/// `path` with a NUL, as `sockaddr_un` takes it. Upstream: `SocketAddr::from_pathname`.
fn path_z(
    path: []const u8,
    buffer: *[path_bytes_max]u8,
    failure: *Failure,
) error{Failed}![:0]const u8 {
    if (std.mem.indexOfScalar(u8, path, 0) != null) {
        failure.* = .{ .io = .path_interior_nul };
        return error.Failed;
    }
    if (path.len >= path_bytes_max) {
        failure.* = .{ .io = .path_too_long };
        return error.Failed;
    }
    @memcpy(buffer[0..path.len], path);
    buffer[path.len] = 0;
    assert(path.len < buffer.len);
    assert(std.mem.indexOfScalar(u8, buffer, 0) == path.len);
    return buffer[0..path.len :0];
}

/// Locks `<socket>.lock`, which the process holds until it ends. A symlink or a FIFO there is
/// refused rather than followed or waited on. Upstream: `lock`.
fn lock(socket: []const u8, failure: *Failure) error{Failed}!i32 {
    assert(socket.len < path_bytes_max);
    var buffer: [path_bytes_max + lock_suffix.len]u8 = undefined;
    assert(socket.len + lock_suffix.len < buffer.len);
    @memcpy(buffer[0..socket.len], socket);
    @memcpy(buffer[socket.len..][0..lock_suffix.len], lock_suffix);
    buffer[socket.len + lock_suffix.len] = 0;
    const path: [*:0]const u8 = buffer[0 .. socket.len + lock_suffix.len :0];
    const flags: linux.O = .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .CLOEXEC = true,
        .NOFOLLOW = true,
        .NONBLOCK = true,
    };
    const opened = linux.openat(linux.AT.FDCWD, path, flags, 0o666);
    if (system_failed(linux.errno(opened), failure)) return error.Failed;
    const fd: i32 = @intCast(opened);
    errdefer _ = linux.close(fd);
    const locked = linux.flock(fd, std.posix.LOCK.EX | std.posix.LOCK.NB);
    if (linux.errno(locked) == .AGAIN) {
        failure.* = .another_sidecar;
        return error.Failed;
    }
    if (system_failed(linux.errno(locked), failure)) return error.Failed;
    assert(fd >= 0);
    return fd;
}

/// Removes the socket a sidecar that stopped left, and nothing else: not another file, nor a
/// socket something listens on. Holding the lock, no other sidecar binds meanwhile.
/// Upstream: `remove_stale`.
fn remove_stale(socket: []const u8, path: [*:0]const u8, failure: *Failure) error{Failed}!void {
    assert(socket.len < path_bytes_max);
    var status: linux.Statx = undefined;
    const flags = linux.AT.SYMLINK_NOFOLLOW;
    const found = linux.statx(linux.AT.FDCWD, path, flags, .{ .TYPE = true }, &status);
    if (linux.errno(found) == .NOENT) return;
    if (system_failed(linux.errno(found), failure)) return error.Failed;
    if (!linux.S.ISSOCK(status.mode)) {
        failure.* = .not_socket;
        return error.Failed;
    }
    // Only a refused connection says nothing listens: one we may not open can be another
    // program's.
    var io_error: IoError = undefined;
    if (UnixStream.connect(socket, &io_error)) |stream| {
        stream.close();
        failure.* = .something_listens;
        return error.Failed;
    } else |_| {}
    const refused = switch (io_error) {
        .os => |code| code == @backingInt(linux.E.CONNREFUSED),
        else => false,
    };
    if (!refused) {
        failure.* = .{ .io = io_error };
        return error.Failed;
    }
    const removed = linux.unlinkat(linux.AT.FDCWD, path, 0);
    if (system_failed(linux.errno(removed), failure)) return error.Failed;
    assert(io_error == .os);
}

/// Whether a raw system call failed, and if so, why, in `failure`.
fn system_failed(errno: linux.E, failure: *Failure) bool {
    if (errno == .SUCCESS) return false;
    assert(@backingInt(errno) > 0);
    failure.* = .{ .io = .from_errno(errno) };
    assert(failure.* == .io);
    return true;
}

/// Writes a line to the log, ignoring I/O errors, so that a closed or full log never stops the
/// server. One write per line, so that the threads' lines do not interleave. Upstream: `log`.
pub fn log(fd: i32, comptime format: []const u8, arguments: anytype) void {
    assert(fd >= 0);
    var buffer: [log_line_bytes_max]u8 = undefined;
    var writer: std.Io.Writer = .fixed(buffer[0 .. buffer.len - 1]);
    // A line too long is cut, not lost.
    writer.print(format, arguments) catch {};
    const length = writer.end;
    buffer[length] = '\n';
    assert(length < buffer.len);
    _ = linux.write(fd, &buffer, length + 1);
}

/// `prefix`, then an I/O error as Rust displays it.
fn log_io(fd: i32, comptime prefix: []const u8, io_error: IoError) void {
    assert(prefix.len > 0);
    assert(fd >= 0);
    var buffer: [message_bytes_max]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    io_error.write(&writer) catch {};
    log(fd, prefix ++ "{s}", .{writer.buffered()});
}

/// What a slot's request is waiting for.
const Job = enum(u32) {
    /// No aggregation is queued.
    idle,
    /// Queued, or being proven.
    queued,
    /// Proven or refused: the response is in the slot's storage.
    answered,
    /// Dropped unproven, its client having hung up.
    dropped,
};

/// One of the `connections_max` connections: a thread, and the storage of its request.
const Slot = struct {
    index: u32,
    /// Whether it holds a connection: the accept thread takes a free one, its thread frees it.
    open: Atomic(u32),
    fd: i32,
    job: Atomic(Job),
    /// The aggregation's place in the queue.
    ticket: u64,
    call: wire_server.Call,
    /// The aggregation's response, once answered, in `storage`.
    response: []const u8,
    /// A request's body, which its response is then written over.
    storage: []u8,
    thread: std.Thread,
};

pub const Options = struct {
    /// Where the log goes: standard error.
    log_fd: i32 = 2,
    /// The CPUs the server's own threads run on, null to inherit the serving thread's: the
    /// prover's pool pins that thread to one core, and verifying runs beside proving.
    affinity: ?linux.cpu_set_t = null,
};

/// The server over `Backend`, which proves on the serving thread and verifies on the connections'
/// threads: `aggregate(backend, request, target) Answer`, `verify(backend, slot, claims, proof)
/// bool`, and its `prover_name`.
pub fn Server(comptime Backend: type) type {
    return struct {
        const ServerType = @This();

        backend: *Backend,
        socket: []const u8,
        listener: i32,
        log_fd: i32,
        affinity: ?linux.cpu_set_t,
        hello: []const u8,
        hello_buffer: [hello_bytes_max]u8,
        slots: [connections_max]Slot,
        /// The tickets taken so far: the next aggregation queued takes the next one.
        tickets: Atomic(u64),
        /// Bumped whenever an aggregation is queued, so that the prover waits on it.
        queued: Atomic(u32),
        storage: []align(std.heap.page_size_min) u8,
        accept_thread: std.Thread,

        /// Takes the slots' storage and binds the socket, which then appears: call it once
        /// the backend is ready to prove. It holds pointers into itself: it is initialized in
        /// place and not moved.
        pub fn init(
            target: *ServerType,
            backend: *Backend,
            setup: struct { claim: *const Claim, options: Options },
            failure: *Failure,
        ) error{Failed}!void {
            target.backend = backend;
            target.socket = setup.claim.path;
            target.log_fd = setup.options.log_fd;
            target.affinity = setup.options.affinity;
            target.tickets = .init(0);
            target.queued = .init(0);
            target.hello = wire_server.encode_hello(&.{
                .max_request = request_bytes_max,
                .tag = constants.tag,
                .prover = Backend.prover_name,
            }, &target.hello_buffer);
            target.storage = try storage_map(connections_max * request_bytes_max, failure);
            errdefer _ = linux.munmap(target.storage.ptr, target.storage.len);
            for (&target.slots, 0..) |*slot, index| {
                slot.* = .{
                    .index = @intCast(index),
                    .open = .init(0),
                    .fd = -1,
                    .job = .init(.idle),
                    .ticket = 0,
                    .call = undefined,
                    .response = &.{},
                    .storage = target.storage[index * request_bytes_max ..][0..request_bytes_max],
                    .thread = undefined,
                };
            }
            target.listener = try bind(setup.claim.path, failure);
            assert(target.listener >= 0);
            assert(target.hello.len <= hello_bytes_max);
        }

        /// Starts the connections' threads and the accept thread, then proves on the calling
        /// thread until the process ends. Call it from the main thread: a panic while proving,
        /// a bug, then ends the process. Upstream: the end of `serve`.
        pub fn serve(server: *ServerType, failure: *Failure) error{Failed}!noreturn {
            assert(server.listener >= 0);
            assert(server.tickets.load(.acquire) == 0);
            for (&server.slots) |*slot| {
                slot.thread = std.Thread.spawn(.{}, connection_forever, .{ server, slot }) catch {
                    failure.* = .{ .io = .from_errno(.AGAIN) };
                    return error.Failed;
                };
            }
            server.accept_thread = std.Thread.spawn(.{}, accept_forever, .{server}) catch {
                failure.* = .{ .io = .from_errno(.AGAIN) };
                return error.Failed;
            };
            log(server.log_fd, "serving {s} with the {s} prover", .{
                server.socket,
                Backend.prover_name,
            });
            server.prove_forever();
        }

        /// Proves the queued aggregations in the order they were queued. It cannot end by
        /// design, which its type asserts: it serves until the process ends.
        /// Upstream: `prove_forever`.
        fn prove_forever(server: *ServerType) noreturn {
            var next: u64 = 0;
            while (true) {
                const slot = server.take(next);
                assert(slot.ticket == next);
                next += 1;
                server.prove(slot);
            }
        }

        /// The slot that holds ticket `ticket`, once it is queued.
        fn take(server: *ServerType, ticket: u64) *Slot {
            // Every ticket before this one was proven: it is the next to be taken, or taken.
            assert(ticket <= server.tickets.load(.acquire));
            // A ticket is taken just before its slot queues: it is never long to wait for.
            while (true) {
                const generation = server.queued.load(.acquire);
                for (&server.slots) |*slot| {
                    if (slot.job.load(.acquire) != .queued) continue;
                    if (slot.ticket == ticket) return slot;
                }
                futex_wait(&server.queued, generation);
            }
        }

        fn prove(server: *ServerType, slot: *Slot) void {
            assert(slot.job.load(.acquire) == .queued);
            assert(slot.call == .aggregate);
            const request = &slot.call.aggregate;
            var summary_buffer: [log_line_bytes_max]u8 = undefined;
            const summary = std.fmt.bufPrint(&summary_buffer, "{d} children, {d} leanXMSS, " ++
                "{d} leanSPHINCS, {d} blobs, rate {d}", .{
                request.children_count,
                request.raw_lean_xmss.len,
                request.raw_lean_sphincs.len,
                request.blobs.len,
                request.log_inv_rate,
            }) catch unreachable;
            if (hung_up(slot.fd)) {
                log(server.log_fd, "{s}: dropped, its client hung up", .{summary});
                return finish(slot, .dropped);
            }
            const answer = server.backend.aggregate(request, slot.storage);
            if (answer.rejected) |rejected| {
                log(server.log_fd, "{s}: refused ({s}): {s}", .{
                    summary,
                    rejected.rejection.debug_name(),
                    rejected.message,
                });
            } else {
                log(server.log_fd, "{s}: proven", .{summary});
            }
            slot.response = answer.frame;
            finish(slot, .answered);
        }

        /// Accepts connections and hands each to a free slot. It cannot end by design, which
        /// its type asserts: it serves until the process ends. Upstream: `accept`.
        fn accept_forever(server: *ServerType) noreturn {
            assert(server.listener >= 0);
            server.unpin();
            while (true) {
                const flags = linux.SOCK.CLOEXEC;
                const accepted = linux.accept4(server.listener, null, null, flags);
                const errno = linux.errno(accepted);
                if (errno == .INTR) continue;
                if (errno != .SUCCESS) {
                    log_io(server.log_fd, "accept: ", .from_errno(errno));
                    sleep(accept_retry_ns);
                    continue;
                }
                const fd: i32 = @intCast(accepted);
                const slot = server.slot_free() orelse {
                    log(server.log_fd, "a connection refused: {d} open", .{connections_max});
                    _ = linux.close(fd);
                    continue;
                };
                assert(slot.fd == -1);
                slot.fd = fd;
                slot.open.store(1, .release);
                futex_wake(&slot.open);
            }
        }

        /// Moves the calling thread off the core the serving thread is pinned to.
        fn unpin(server: *const ServerType) void {
            assert(server.listener >= 0);
            const set = &(server.affinity orelse return);
            assert(std.mem.indexOfNone(usize, set, &.{0}) != null);
            // Like pinning, a performance hint: a container may forbid it.
            linux.sched_setaffinity(0, set) catch {};
        }

        fn slot_free(server: *ServerType) ?*Slot {
            for (&server.slots) |*slot| {
                if (slot.open.load(.acquire) == 1) continue;
                assert(slot.job.load(.acquire) == .idle);
                return slot;
            }
            return null;
        }

        /// A slot's thread: each connection handed to it, served until its client closes it.
        /// It cannot end by design, which its type asserts.
        fn connection_forever(server: *ServerType, slot: *Slot) noreturn {
            server.unpin();
            while (true) {
                if (slot.open.load(.acquire) == 0) {
                    futex_wait(&slot.open, 0);
                    continue;
                }
                assert(slot.fd >= 0);
                server.connection(slot);
                assert(slot.job.load(.acquire) == .idle);
                _ = linux.close(slot.fd);
                slot.fd = -1;
                slot.open.store(0, .release);
            }
        }

        /// Serves one connection: its hello, then each request in turn, until the client closes
        /// it. A client may send any number of requests, so the client bounds this loop.
        /// Upstream: `connection`.
        fn connection(server: *ServerType, slot: *Slot) void {
            assert(slot.fd >= 0);
            assert(slot.open.load(.acquire) == 1);
            const stream: UnixStream = .{ .fd = slot.fd };
            var io_error: IoError = undefined;
            stream.write_all(server.hello, &io_error) catch return;
            while (true) {
                const response = server.respond(slot, stream) orelse return;
                stream.write_all(response, &io_error) catch return;
            }
        }

        /// Reads, answers and returns the next request's response, null once the connection
        /// is to close.
        fn respond(server: *ServerType, slot: *Slot, stream: UnixStream) ?[]const u8 {
            assert(slot.job.load(.acquire) == .idle);
            var io_error: IoError = undefined;
            const storage = slot.storage;
            assert(storage.len == request_bytes_max);
            const incoming = wire.read_frame(stream, request_bytes_max, storage, &io_error) catch
                return null;
            const body = switch (incoming) {
                .body => |body| body,
                .end => return null,
                // The body is left unread, so the stream is lost: say why, and close.
                .too_large => |length| {
                    var message_buffer: [message_bytes_max]u8 = undefined;
                    const message = std.fmt.bufPrint(&message_buffer, "a request of {d} bytes, " ++
                        "the sidecar takes at most {d}", .{ length, request_bytes_max }) catch
                        unreachable;
                    log(server.log_fd, "a request refused (Malformed): {s}", .{message});
                    const frame = refusal_frame(.malformed, message, slot.storage);
                    stream.write_all(frame, &io_error) catch {};
                    return null;
                },
            };
            if (wire_server.decode_request(body, &slot.call)) |refusal| {
                var message_buffer: [message_bytes_max]u8 = undefined;
                var writer: std.Io.Writer = .fixed(&message_buffer);
                refusal.write(&writer) catch unreachable;
                const message = writer.buffered();
                const rejection = refusal.rejection();
                log(server.log_fd, "a request refused ({s}): {s}", .{
                    rejection.debug_name(),
                    message,
                });
                return refusal_frame(rejection, message, slot.storage);
            }
            return switch (slot.call) {
                .aggregate => server.queue_and_wait(slot),
                // Here rather than behind the proofs: it is fast, and on one thread.
                .verify => |*proven| verdict: {
                    const valid = server.backend.verify(slot.index, &proven.claims, proven.proof);
                    break :verdict wire_server.encode_verdict(valid, slot.storage[0..10]);
                },
            };
        }

        /// Queues the slot's aggregation and waits for its response, null if it was dropped.
        fn queue_and_wait(server: *ServerType, slot: *Slot) ?[]const u8 {
            assert(slot.call == .aggregate);
            assert(slot.job.load(.acquire) == .idle);
            slot.ticket = server.tickets.fetchAdd(1, .monotonic);
            slot.job.store(.queued, .release);
            _ = server.queued.fetchAdd(1, .release);
            futex_wake(&server.queued);
            // The prover answers every queued request: this ends once it has.
            while (slot.job.load(.acquire) == .queued) {
                futex_wait(@ptrCast(&slot.job), @backingInt(Job.queued));
            }
            const job = slot.job.load(.acquire);
            slot.job.store(.idle, .release);
            // No response: the prover dropped the request, its client having hung up.
            if (job == .dropped) return null;
            assert(job == .answered);
            return slot.response;
        }
    };
}

/// A refusal's response, written to `target`.
fn refusal_frame(rejection: sidecar.Rejection, message: []const u8, target: []u8) []const u8 {
    assert(message.len <= message_bytes_max);
    assert(rejection != .invalid_signature);
    const outcome: wire_server.Outcome = .{
        .rejected = .{ .rejection = rejection, .message = message },
    };
    return wire_server.encode_response(&outcome, target);
}

/// The prover is done with the slot's job: the slot's thread takes it from here.
fn finish(slot: *Slot, job: Job) void {
    assert(job == .answered or job == .dropped);
    assert(slot.job.load(.acquire) == .queued);
    slot.job.store(job, .release);
    futex_wake(@ptrCast(&slot.job));
}

/// Whether the client closed its connection, so no longer waits for the request it sent: one
/// that timed out, say. A client that only shut down its writing half reads the same, as the
/// protocol says. Nothing else reads the stream meanwhile, its slot's thread waiting on the
/// outcome. Upstream: `hung_up`.
fn hung_up(fd: i32) bool {
    assert(fd >= 0);
    var byte: u8 = 0;
    // Peeking leaves the stream as it is.
    const flags = linux.MSG.PEEK | linux.MSG.DONTWAIT;
    const received = linux.recvfrom(fd, @ptrCast(&byte), 1, flags, null, null);
    assert(linux.errno(received) != .SUCCESS or received <= 1);
    return switch (linux.errno(received)) {
        .SUCCESS => received == 0,
        .AGAIN, .INTR => false,
        else => true,
    };
}

/// Binds a listening socket at `path`, which then appears. Upstream: `UnixListener::bind`.
fn bind(path: []const u8, failure: *Failure) error{Failed}!i32 {
    assert(path.len < path_bytes_max);
    const made = linux.socket(linux.AF.UNIX, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
    if (system_failed(linux.errno(made), failure)) return error.Failed;
    const fd: i32 = @intCast(made);
    errdefer _ = linux.close(fd);
    var address: linux.sockaddr.un = .{ .path = @splat(0) };
    @memcpy(address.path[0..path.len], path);
    const address_bytes: u32 = @intCast(@offsetOf(linux.sockaddr.un, "path") + path.len + 1);
    const bound = linux.bind(fd, @ptrCast(&address), address_bytes);
    if (system_failed(linux.errno(bound), failure)) return error.Failed;
    if (system_failed(linux.errno(linux.listen(fd, backlog)), failure)) return error.Failed;
    assert(fd >= 0);
    return fd;
}

/// Maps `bytes` of private memory, which pages in as it is first written.
fn storage_map(bytes: u64, failure: *Failure) error{Failed}![]align(std.heap.page_size_min) u8 {
    assert(bytes > 0);
    assert(bytes % std.heap.page_size_min == 0);
    const protection: linux.PROT = .{ .READ = true, .WRITE = true };
    const flags: linux.MAP = .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true };
    const mapped = linux.mmap(null, @intCast(bytes), protection, flags, -1, 0);
    if (system_failed(linux.errno(mapped), failure)) return error.Failed;
    const pointer: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(mapped);
    assert(mapped != 0);
    return pointer[0..@intCast(bytes)];
}

fn sleep(nanoseconds: u64) void {
    assert(nanoseconds > 0);
    assert(nanoseconds < std.time.ns_per_s);
    const duration: linux.timespec = .{ .sec = 0, .nsec = @intCast(nanoseconds) };
    _ = linux.nanosleep(&duration, null);
}

fn futex_wait(word: *const Atomic(u32), expected: u32) void {
    // A spurious return is fine: every caller rechecks the word in a loop.
    assert(@intFromPtr(word) % @alignOf(u32) == 0);
    assert(@sizeOf(@TypeOf(word.*)) == @sizeOf(u32));
    _ = linux.futex_4arg(&word.raw, .{ .cmd = .WAIT, .private = true }, expected, null);
}

fn futex_wake(word: *const Atomic(u32)) void {
    assert(@intFromPtr(word) % @alignOf(u32) == 0);
    assert(@sizeOf(@TypeOf(word.*)) == @sizeOf(u32));
    _ = linux.futex_3arg(&word.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
}
