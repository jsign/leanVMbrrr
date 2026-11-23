//! Launching a sidecar: `lpq_sidecar_start` runs the `leanvm-sidecar` executable on a socket in a
//! private directory, with its log beside the socket, waits until it has warmed up and listens,
//! and connects. Closing the handle, or the launching process exiting, stops it.
//!
//! Upstream's facade does this with Rust's `std::process::Command` and `std::path::absolute`.
//! Here the same steps are Linux system calls: a fork that only rearranges its descriptors and
//! executes the binary, the binary's PATH lookup done before the fork, and every error kept with
//! its errno, so the messages read as upstream's.
//!
//! Upstream: `bindings/rust/src/aggregate.rs` (`Sidecar::launch`, `open_log`, `absolute`,
//! `log_tail`), and the parts of Rust's `std::process` and `std::path::absolute` it uses.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const sidecar = @import("../sidecar/sidecar.zig");
const boundary = @import("boundary.zig");
const errors = @import("errors.zig");
const aggregate = @import("aggregate.zig");
const assert = stdx.assert;
const linux = std.os.linux;
const Client = sidecar.Client;
const Error = boundary.Error;
const IoError = sidecar.IoError;
const Sidecar = aggregate.Sidecar;

/// How long `start` waits for a sidecar to warm up and listen. Upstream: `STARTUP_TIMEOUT`.
pub const startup_timeout_ns: u64 = 600 * std.time.ns_per_s;
/// How long `start` waits between two attempts to connect.
const poll_interval_ns: u64 = 100 * std.time.ns_per_ms;
/// Each attempt but the last sleeps `poll_interval_ns`, so this many outlast the timeout.
const polls_max = startup_timeout_ns / poll_interval_ns + 2;
/// The end of the log an error quotes. Upstream: the 2000 of `log_tail`.
const log_tail_bytes = 2000;
/// The longest path the system resolves. Upstream: none, but the system refuses longer ones.
const path_bytes_max = 4096;
/// The most directories PATH lists that a lookup tries.
const path_entries_max = 1024;

comptime {
    assert(polls_max * poll_interval_ns > startup_timeout_ns);
    assert(log_tail_bytes < boundary.last_error_bytes_max / 4);
}

/// A sidecar this library launched, and the process that launched it: a forked child inherits
/// the handle but must not stop its parent's sidecar. Upstream: `Owned`.
pub const Process = struct {
    pid: i32,
    /// The write end of the sidecar's standard input. It runs with `--exit-with-stdin`, so it
    /// exits when this closes, which the launching process's exit does however it exits.
    stdin: i32,
    owner: i32,
    /// Its wait status, once reaped.
    status: ?u32,

    /// Kills and reaps it, unless it was reaped already. Upstream: `Child::kill`, `Child::wait`.
    pub fn stop(process: *Process) void {
        assert(process.pid > 0);
        assert(process.owner == linux.getpid());
        if (process.status != null) return;
        _ = linux.kill(process.pid, .KILL);
        var status: u32 = 0;
        for (0..interrupts_max) |_| {
            const waited = linux.waitpid(process.pid, @ptrCast(&status), 0);
            if (linux.errno(waited) == .INTR) continue;
            if (linux.errno(waited) == .SUCCESS) process.status = status;
            break;
        }
    }

    /// Closes its standard input. Upstream: dropping `Owned`, which drops `_stdin`.
    pub fn release(process: *Process) void {
        assert(process.stdin >= 0);
        assert(process.pid > 0);
        _ = linux.close(process.stdin);
        process.* = undefined;
    }

    /// Its wait status if it has exited, null if it runs, without waiting.
    /// Upstream: `Child::try_wait`.
    fn exited(process: *Process, io_error: *IoError) error{Io}!?u32 {
        assert(process.pid > 0);
        if (process.status) |status| return status;
        var status: u32 = 0;
        const waited = linux.waitpid(process.pid, @ptrCast(&status), linux.W.NOHANG);
        const errno = linux.errno(waited);
        if (errno != .SUCCESS) {
            io_error.* = .from_errno(errno);
            return error.Io;
        }
        if (waited == 0) return null;
        assert(waited == process.pid);
        process.status = status;
        return status;
    }
};

/// Signals arrive at most this often during one call before we give up retrying.
const interrupts_max = 1 << 16;

/// `path` made absolute, so a reconnection after the process changes directory finds the same
/// socket. The caller frees it. Upstream: `absolute`, over `std::path::absolute`, which keeps
/// `..` and a trailing slash and drops `.` and repeated slashes.
pub fn absolute(path: []const u8, comptime what: []const u8) error{Failed}![]u8 {
    if (path.len == 0) return errors.sidecar("the {s} path is empty", .{what});
    var base_buffer: [path_bytes_max]u8 = undefined;
    // POSIX lets two leading slashes mean something else, and three mean one.
    const base: []const u8 = if (path[0] != '/')
        try current_directory(path, &base_buffer)
    else if (std.mem.startsWith(u8, path, "//") and !std.mem.startsWith(u8, path, "///"))
        "//"
    else
        "/";
    assert(base.len > 0);
    const capacity = base.len + path.len + 1;
    const target = boundary.allocator.alloc(u8, capacity) catch {
        return boundary.out_of_memory(capacity);
    };
    defer boundary.allocator.free(target);
    @memcpy(target[0..base.len], base);
    var length: u64 = base.len;
    var segments = std.mem.splitScalar(u8, path, '/');
    for (0..path.len + 1) |_| {
        const segment = segments.next() orelse break;
        if (segment.len == 0 or std.mem.eql(u8, segment, ".")) continue;
        if (target[@intCast(length - 1)] != '/') {
            target[@intCast(length)] = '/';
            length += 1;
        }
        @memcpy(target[@intCast(length)..][0..segment.len], segment);
        length += segment.len;
    }
    if (path[path.len - 1] == '/' and target[@intCast(length - 1)] != '/') {
        target[@intCast(length)] = '/';
        length += 1;
    }
    assert(length <= capacity);
    return boundary.allocator.dupe(u8, target[0..@intCast(length)]) catch {
        return boundary.out_of_memory(length);
    };
}

/// The current directory, which a relative `path` is resolved against.
fn current_directory(path: []const u8, buffer: *[path_bytes_max]u8) error{Failed}![]const u8 {
    assert(path.len > 0);
    const result = linux.getcwd(buffer, buffer.len);
    const errno = linux.errno(result);
    if (errno != .SUCCESS) {
        var message: boundary.Message = .init();
        message.print("leanVM sidecar: cannot resolve ", .{});
        sidecar.write_lossy(path, &message.writer) catch {};
        message.print(": ", .{});
        IoError.from_errno(errno).write(&message.writer) catch {};
        return message.finish();
    }
    // The system call returns the length with the NUL.
    assert(result >= 2);
    assert(buffer[0] == '/');
    return buffer[0 .. result - 1];
}

/// How many components Rust's `Path::components` finds in `path`: a root, a leading `.`, and
/// every other segment but `.`.
fn components_count(path: []const u8) u64 {
    var result: u64 = 0;
    if (std.mem.startsWith(u8, path, "/")) {
        result += 1;
    } else if (std.mem.eql(u8, path, ".") or std.mem.startsWith(u8, path, "./")) {
        result += 1;
    }
    var segments = std.mem.splitScalar(u8, path, '/');
    for (0..path.len + 1) |_| {
        const segment = segments.next() orelse break;
        if (segment.len == 0 or std.mem.eql(u8, segment, ".")) continue;
        result += 1;
    }
    assert(result <= path.len);
    return result;
}

/// Launches the sidecar at `binary` on the socket at `path` with `threads` threads, waits until
/// it listens, and connects. Upstream: `lpq_sidecar_start`, over `Sidecar::start` and `launch`.
pub fn start(
    binary_data: ?[*]const u8,
    binary_length: u64,
    path_data: ?[*]const u8,
    path_length: u64,
    threads: u64,
    out: ?*?*Sidecar.Opaque,
) Error!void {
    const binary_argument = try boundary.bytes(binary_data, binary_length, "path");
    const path = try boundary.bytes(path_data, path_length, "path");
    const socket = try absolute(path, "socket");
    const binary = binary_path(binary_argument) catch |err| {
        boundary.allocator.free(socket);
        return err;
    };
    defer boundary.allocator.free(binary);
    // The handle owns the socket path from here on, even when it fails.
    const handle = try Sidecar.create(socket);
    // Destroying the handle stops the sidecar it launched.
    errdefer handle.destroy();
    try refuse_if_listening(handle);
    const log = try open_log(socket);
    defer boundary.allocator.free(log.path);
    handle.process = spawn(.{ .binary = binary, .socket = socket, .threads = threads }, log.fd);
    _ = linux.close(log.fd);
    if (handle.process == null) {
        var message: boundary.Message = .init();
        message.print("leanVM sidecar: cannot run ", .{});
        sidecar.write_lossy(binary, &message.writer) catch {};
        message.print(": ", .{});
        spawn_error.write(&message.writer) catch {};
        return message.finish();
    }
    try wait_until_listening(handle, binary, log.path);
    assert(handle.client != null);
    assert(handle.socket.ptr == socket.ptr);
    try boundary.put_handle(Sidecar, out, handle, "sidecar");
}

/// The binary to run: a bare name, looked up on PATH, or a path, made absolute. The caller frees
/// it.
fn binary_path(binary: []const u8) error{Failed}![]u8 {
    if (components_count(binary) > 1) return absolute(binary, "binary");
    if (binary.len == 0) return errors.sidecar("the binary path is empty", .{});
    assert(binary.len > 0);
    assert(components_count(binary) <= 1);
    return boundary.allocator.dupe(u8, binary) catch return boundary.out_of_memory(binary.len);
}

/// Fails if a sidecar already listens on the handle's socket.
fn refuse_if_listening(handle: *Sidecar) error{Failed}!void {
    assert(handle.client == null);
    assert(handle.process == null);
    var failure: sidecar.Failure = undefined;
    var connection = Client.connect(handle.socket, handle.storage, &failure) catch return;
    connection.client.close();
    var message: boundary.Message = .init();
    message.print("leanVM sidecar: a sidecar already listens on ", .{});
    sidecar.write_lossy(handle.socket, &message.writer) catch {};
    message.print(": connect to it instead", .{});
    return message.finish();
}

/// Makes sure the socket's directory is private, creating it if missing, and opens the sidecar's
/// log next to the socket. The caller frees the path and closes the file. Upstream: `open_log`.
fn open_log(socket: []const u8) error{Failed}!struct { path: []u8, fd: i32 } {
    assert(socket[0] == '/');
    const directory = parent(socket);
    assert(directory.len > 0);
    var directory_z: [path_bytes_max]u8 = undefined;
    const directory_path = try path_z(directory, &directory_z);
    var io_error: IoError = undefined;
    if (!exists(directory_path)) {
        create_directories(directory_path, &io_error) catch {
            return path_failure("cannot create ", directory, &io_error);
        };
    }
    const mode = directory_mode(directory_path, &io_error) catch {
        return path_failure("cannot read ", directory, &io_error);
    };
    if (mode & 0o077 != 0) {
        var message: boundary.Message = .init();
        message.print("leanVM sidecar: ", .{});
        sidecar.write_lossy(directory, &message.writer) catch {};
        message.print(" is open to other users (mode {o}): make it private (chmod 700), or " ++
            "anyone able to write to it could put a fake sidecar there", .{mode & 0o777});
        return message.finish();
    }
    const log_path = std.mem.concat(boundary.allocator, u8, &.{ socket, ".log" }) catch {
        return boundary.out_of_memory(socket.len + 4);
    };
    errdefer boundary.allocator.free(log_path);
    assert(log_path.len == socket.len + ".log".len);
    var log_z: [path_bytes_max]u8 = undefined;
    const flags: linux.O = .{ .ACCMODE = .WRONLY, .APPEND = true, .CREAT = true, .CLOEXEC = true };
    const opened = linux.openat(linux.AT.FDCWD, try path_z(log_path, &log_z), flags, 0o600);
    if (linux.errno(opened) != .SUCCESS) {
        io_error = .from_errno(linux.errno(opened));
        return path_failure("cannot open ", log_path, &io_error);
    }
    return .{ .path = log_path, .fd = @intCast(opened) };
}

/// `leanVM sidecar: <what><path>: <io_error>`.
fn path_failure(
    comptime what: []const u8,
    path: []const u8,
    io_error: *const IoError,
) error{Failed} {
    comptime assert(what.len > 0);
    assert(io_error.* == .os);
    var message: boundary.Message = .init();
    message.print("leanVM sidecar: " ++ what, .{});
    sidecar.write_lossy(path, &message.writer) catch {};
    message.print(": ", .{});
    io_error.write(&message.writer) catch {};
    return message.finish();
}

/// The directory of an absolute path. Upstream: `socket.parent().unwrap_or("/")`.
fn parent(path: []const u8) []const u8 {
    assert(path.len > 0);
    assert(path[0] == '/');
    const trimmed = std.mem.trimEnd(u8, path, "/");
    const slash = std.mem.lastIndexOfScalar(u8, trimmed, '/') orelse return "/";
    const result = std.mem.trimEnd(u8, trimmed[0..slash], "/");
    if (result.len == 0) return "/";
    return result;
}

/// `path` with a NUL, in `buffer`.
fn path_z(path: []const u8, buffer: *[path_bytes_max]u8) error{Failed}![*:0]const u8 {
    if (path.len >= buffer.len or std.mem.indexOfScalar(u8, path, 0) != null) {
        const io_error: IoError = .from_errno(if (path.len >= buffer.len) .NAMETOOLONG else .INVAL);
        return path_failure("cannot use ", path, &io_error);
    }
    assert(path.len < buffer.len);
    @memcpy(buffer[0..path.len], path);
    buffer[path.len] = 0;
    assert(std.mem.indexOfScalar(u8, buffer[0 .. path.len + 1], 0) == path.len);
    return buffer[0..path.len :0];
}

/// Whether `path` names something, following symbolic links. Upstream: `Path::exists`.
fn exists(path: [*:0]const u8) bool {
    assert(path[0] != 0);
    var status: linux.Statx = undefined;
    const result = linux.statx(linux.AT.FDCWD, path, 0, .{ .MODE = true }, &status);
    return linux.errno(result) == .SUCCESS;
}

/// The permission bits of a directory. Upstream: `metadata(directory).permissions().mode()`.
fn directory_mode(path: [*:0]const u8, io_error: *IoError) error{Io}!u32 {
    assert(path[0] != 0);
    var status: linux.Statx = undefined;
    const result = linux.statx(linux.AT.FDCWD, path, 0, .{ .MODE = true }, &status);
    const errno = linux.errno(result);
    if (errno != .SUCCESS) {
        io_error.* = .from_errno(errno);
        return error.Io;
    }
    return status.mode;
}

/// Creates a directory and its missing parents, each private (mode 0700, less the umask).
/// Upstream: `DirBuilder::new().recursive(true).mode(0o700).create`.
fn create_directories(path: [*:0]const u8, io_error: *IoError) error{Io}!void {
    const full = std.mem.span(path);
    assert(full.len > 0);
    var buffer: [path_bytes_max]u8 = undefined;
    // Each prefix that ends before a slash, then the whole path.
    for (1..full.len + 1) |end| {
        if (end < full.len and full[end] != '/') continue;
        if (full[end - 1] == '/') continue;
        @memcpy(buffer[0..end], full[0..end]);
        buffer[end] = 0;
        const prefix: [*:0]const u8 = buffer[0..end :0];
        const made = linux.mkdirat(linux.AT.FDCWD, prefix, 0o700);
        const errno = linux.errno(made);
        if (errno == .SUCCESS) continue;
        if (errno == .EXIST and directory_mode(prefix, io_error) catch null != null) continue;
        io_error.* = .from_errno(errno);
        return error.Io;
    }
    assert(exists(path));
}

/// Why the last `spawn` failed. Set before `spawn` returns null.
threadlocal var spawn_error: IoError = undefined;

const Arguments = struct {
    binary: []const u8,
    socket: []const u8,
    threads: u64,
};

/// Runs `binary --socket <socket> --threads <threads> --exit-with-stdin`, its standard input a
/// pipe, its standard output discarded and its standard error the log, in a process group of its
/// own, so that a terminal's Ctrl-C does not reach it. Null, with `spawn_error`, if it cannot run.
/// Upstream: `Command::spawn`.
fn spawn(arguments: Arguments, log_fd: i32) ?Process {
    assert(arguments.binary.len > 0);
    assert(log_fd >= 0);
    var strings: ExecStrings = undefined;
    strings.init(arguments) catch |err| {
        spawn_error = switch (err) {
            error.NameTooLong => .from_errno(.NAMETOOLONG),
            error.NotFound => .from_errno(.NOENT),
            error.InteriorNul => .from_errno(.INVAL),
        };
        return null;
    };
    var pipes: [2][2]i32 = undefined;
    const null_flags: linux.O = .{ .ACCMODE = .RDWR, .CLOEXEC = true };
    const null_fd = linux.openat(linux.AT.FDCWD, "/dev/null", null_flags, 0);
    if (failed(linux.errno(null_fd))) return null;
    defer _ = linux.close(@intCast(null_fd));
    for (&pipes, 0..) |*pipe, made| {
        if (failed(linux.errno(linux.pipe2(pipe, .{ .CLOEXEC = true })))) {
            for (pipes[0..made]) |opened| close_pair(opened);
            return null;
        }
    }
    const stdin_pipe = pipes[0];
    const report_pipe = pipes[1];
    const forked = linux.fork();
    if (failed(linux.errno(forked))) {
        close_pair(stdin_pipe);
        close_pair(report_pipe);
        return null;
    }
    if (forked == 0) {
        execute(&strings, .{ stdin_pipe[0], @intCast(null_fd), log_fd }, report_pipe[1]);
    }
    const pid: i32 = @intCast(forked);
    _ = linux.close(stdin_pipe[0]);
    _ = linux.close(report_pipe[1]);
    defer _ = linux.close(report_pipe[0]);
    if (exec_failure(report_pipe[0])) |errno| {
        spawn_error = .{ .os = errno };
        _ = linux.close(stdin_pipe[1]);
        var status: u32 = 0;
        _ = linux.waitpid(pid, @ptrCast(&status), 0);
        return null;
    }
    return .{ .pid = pid, .stdin = stdin_pipe[1], .owner = linux.getpid(), .status = null };
}

fn close_pair(pair: [2]i32) void {
    assert(pair[0] >= 0);
    assert(pair[1] >= 0);
    _ = linux.close(pair[0]);
    _ = linux.close(pair[1]);
}

/// Whether a raw system call failed, its errno given, and if so, why, in `spawn_error`.
fn failed(errno: linux.E) bool {
    if (errno == .SUCCESS) return false;
    spawn_error = .from_errno(errno);
    assert(spawn_error == .os);
    return true;
}

/// The errno the child reports if it could not execute, read until the pipe closes: it closes on
/// a successful `execve`, which closes every descriptor marked close-on-exec.
fn exec_failure(report_fd: i32) ?u16 {
    assert(report_fd >= 0);
    var report: [4]u8 = undefined;
    var got: u32 = 0;
    for (0..interrupts_max) |_| {
        const count = linux.read(report_fd, report[got..].ptr, report.len - got);
        if (linux.errno(count) == .INTR) continue;
        if (linux.errno(count) != .SUCCESS or count == 0) break;
        got += @intCast(count);
        if (got == report.len) break;
    }
    if (got < report.len) return null;
    const errno = std.mem.readInt(u32, &report, .little);
    assert(errno > 0);
    return @intCast(errno);
}

/// What `execve` takes, made before the fork: the child only rearranges descriptors and executes.
const ExecStrings = struct {
    /// The file to run.
    path: [path_bytes_max]u8,
    /// The name it was given, its `argv[0]`, as Rust passes it.
    name: [path_bytes_max]u8,
    socket: [path_bytes_max]u8,
    threads: [24]u8,
    argv: [6:null]?[*:0]const u8,
    path_z: [*:0]const u8,
    environment: [*:null]const ?[*:0]const u8,

    fn init(strings: *ExecStrings, arguments: Arguments) SpawnError!void {
        if (std.mem.indexOfScalar(u8, arguments.binary, 0) != null) return error.InteriorNul;
        if (std.mem.indexOfScalar(u8, arguments.socket, 0) != null) return error.InteriorNul;
        strings.environment = environment();
        const path = try executable_path(arguments.binary, strings.environment, &strings.path);
        const name = std.mem.printSentinel(&strings.name, "{s}", .{arguments.binary}, 0) catch {
            return error.NameTooLong;
        };
        const socket = std.mem.printSentinel(&strings.socket, "{s}", .{arguments.socket}, 0) catch {
            return error.NameTooLong;
        };
        // Twenty digits print any `u64`.
        const threads_count = arguments.threads;
        const threads = std.mem.printSentinel(&strings.threads, "{d}", .{threads_count}, 0) catch
            unreachable;
        strings.argv = .{ name, "--socket", socket, "--threads", threads, "--exit-with-stdin" };
        strings.path_z = path;
        assert(strings.argv[0] != null);
        assert(strings.argv.len == 6);
    }
};

const SpawnError = error{ NameTooLong, NotFound, InteriorNul };

/// The file `execve` runs: `binary` if it names a path, otherwise the first executable file named
/// so in a directory PATH lists, as `execvp` searches. Upstream: Rust's lookup of a bare program.
fn executable_path(
    binary: []const u8,
    environment_block: [*:null]const ?[*:0]const u8,
    buffer: *[path_bytes_max]u8,
) error{ NameTooLong, NotFound }![*:0]const u8 {
    assert(binary.len > 0);
    if (std.mem.indexOfScalar(u8, binary, '/') != null) {
        const result = std.mem.printSentinel(buffer, "{s}", .{binary}, 0) catch {
            return error.NameTooLong;
        };
        return result.ptr;
    }
    const path_variable = environment_variable(environment_block, "PATH") orelse "/bin:/usr/bin";
    var directories = std.mem.splitScalar(u8, path_variable, ':');
    for (0..path_entries_max) |_| {
        const directory = directories.next() orelse break;
        const prefix = if (directory.len == 0) "." else directory;
        const candidate = std.mem.printSentinel(buffer, "{s}/{s}", .{ prefix, binary }, 0) catch {
            continue;
        };
        const accessible = linux.faccessat(linux.AT.FDCWD, candidate, linux.X_OK, 0);
        if (linux.errno(accessible) != .SUCCESS) continue;
        if (!is_regular_file(candidate)) continue;
        return candidate.ptr;
    }
    return error.NotFound;
}

fn is_regular_file(path: [*:0]const u8) bool {
    assert(path[0] != 0);
    var status: linux.Statx = undefined;
    const result = linux.statx(linux.AT.FDCWD, path, 0, .{ .TYPE = true }, &status);
    if (linux.errno(result) != .SUCCESS) return false;
    return status.mode & linux.S.IFMT == linux.S.IFREG;
}

/// The value of an environment variable, null if it is not set.
fn environment_variable(
    environment_block: [*:null]const ?[*:0]const u8,
    comptime name: []const u8,
) ?[]const u8 {
    comptime assert(name.len > 0);
    comptime assert(std.mem.indexOfScalar(u8, name, '=') == null);
    var index: u64 = 0;
    for (0..1 << 20) |_| {
        const entry = std.mem.span(environment_block[@intCast(index)] orelse return null);
        index += 1;
        if (std.mem.startsWith(u8, entry, name ++ "=")) return entry[name.len + 1 ..];
    }
    return null;
}

const empty_environment = [_:null]?[*:0]const u8{};

/// This process's environment, which the sidecar inherits, as Rust's `Command` passes it on.
fn environment() [*:null]const ?[*:0]const u8 {
    if (builtin.link_libc) return @ptrCast(std.c.environ);
    if (builtin.is_test) return std.testing.environ.block.slice.ptr;
    return &empty_environment;
}

/// The child's side of `spawn`: standard input, output and error moved into place, a process
/// group of its own, the signal mask cleared and `SIGPIPE` restored, as Rust's `Command` resets
/// them, then the binary. On a failure it reports the errno and exits.
fn execute(strings: *const ExecStrings, standard: [3]i32, report_fd: i32) noreturn {
    assert(strings.argv[0] != null);
    assert(report_fd >= 0);
    for (standard, 0..) |fd, target| {
        // A descriptor already in place keeps its close-on-exec flag through `dup2`: clear it.
        const moved = if (fd == target)
            linux.fcntl(fd, linux.F.SETFD, 0)
        else
            linux.dup2(fd, @intCast(target));
        if (linux.errno(moved) != .SUCCESS) report_and_exit(report_fd, linux.errno(moved));
    }
    _ = linux.setpgid(0, 0);
    const empty_mask = std.mem.zeroes(linux.sigset_t);
    _ = linux.sigprocmask(linux.SIG.SETMASK, &empty_mask, null);
    const default_action: linux.Sigaction = .{
        .handler = .{ .handler = linux.SIG.DFL },
        .mask = empty_mask,
        .flags = 0,
    };
    _ = linux.sigaction(.PIPE, &default_action, null);
    const executed = linux.execve(strings.path_z, &strings.argv, strings.environment);
    report_and_exit(report_fd, linux.errno(executed));
}

fn report_and_exit(report_fd: i32, errno: linux.E) noreturn {
    assert(errno != .SUCCESS);
    assert(report_fd >= 0);
    var report: [4]u8 = undefined;
    std.mem.writeInt(u32, &report, @backingInt(errno), .little);
    _ = linux.write(report_fd, &report, report.len);
    linux.exit_group(127);
}

/// Waits until the launched sidecar listens, and connects to it. Upstream: the loop of `launch`.
fn wait_until_listening(
    handle: *Sidecar,
    binary: []const u8,
    log_path: []const u8,
) error{Failed}!void {
    assert(handle.process != null);
    assert(handle.client == null);
    const deadline = now_ns() + startup_timeout_ns;
    var failure: sidecar.Failure = undefined;
    for (0..polls_max) |poll| {
        try check_running(handle, binary, log_path, true);
        var connection = Client.connect(handle.socket, handle.storage, &failure) catch {
            const retry = poll + 1 < polls_max and now_ns() < deadline;
            if (failure == .io and retry) {
                sleep_ns(poll_interval_ns);
                continue;
            }
            var message: boundary.Message = .init();
            message.print("leanVM sidecar: ", .{});
            failure.write(&message.writer) catch {};
            message.print("; its log ends: ", .{});
            write_log_tail(log_path, &message.writer);
            return message.finish();
        };
        // Another sidecar may have taken the socket while ours failed to lock it.
        sleep_ns(poll_interval_ns);
        check_running(handle, binary, log_path, false) catch |err| {
            connection.client.close();
            return err;
        };
        handle.connected(&connection) catch |err| {
            connection.client.close();
            return err;
        };
        return;
    }
    unreachable;
}

/// Fails if the launched sidecar has exited: before listening, quoting its log, or, after a
/// connection, because another sidecar serves the socket. A wait that fails counts as an exit,
/// its error in place of the status, as upstream's.
fn check_running(
    handle: *Sidecar,
    binary: []const u8,
    log_path: []const u8,
    comptime before_listening: bool,
) error{Failed}!void {
    assert(handle.process != null);
    assert(binary.len > 0);
    var io_error: IoError = undefined;
    const exit: union(enum) { status: u32, wait_failed: IoError } =
        if (handle.process.?.exited(&io_error)) |exited|
            .{ .status = exited orelse return }
        else |_|
            .{ .wait_failed = io_error };
    var message: boundary.Message = .init();
    message.print("leanVM sidecar: ", .{});
    sidecar.write_lossy(binary, &message.writer) catch {};
    message.print(" exited (", .{});
    switch (exit) {
        .status => |status| write_exit_status(status, &message.writer) catch {},
        .wait_failed => |wait_error| wait_error.write(&message.writer) catch {},
    }
    if (before_listening) {
        message.print(") before listening: ", .{});
        write_log_tail(log_path, &message.writer);
    } else {
        message.print("): another sidecar serves ", .{});
        sidecar.write_lossy(handle.socket, &message.writer) catch {};
    }
    return message.finish();
}

/// A wait status as Rust's `ExitStatus` displays it.
fn write_exit_status(status: u32, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    // A wait status is 16 bits: the exit code or the stop signal above the termination signal.
    assert(status <= 0xffff);
    const signal = status & 0x7f;
    assert(signal <= 0x7f);
    if (signal == 0) return writer.print("exit status: {d}", .{(status >> 8) & 0xff});
    if (signal == 0x7f) {
        const stopped = (status >> 8) & 0xff;
        return writer.print("stopped (not terminated) by signal: {d}{s}", .{
            stopped, signal_name(stopped),
        });
    }
    try writer.print("signal: {d}{s}", .{ signal, signal_name(signal) });
    if (status & 0x80 != 0) try writer.writeAll(" (core dumped)");
}

/// Linux's signals, 1 to 31, and 0.
const signal_names_count = 32;

/// Rust's ` (SIGNAME)` for Linux's signals, empty for another.
fn signal_name(signal: u32) []const u8 {
    const names = [_][]const u8{
        "",           " (SIGHUP)",    " (SIGINT)",  " (SIGQUIT)",  " (SIGILL)",
        " (SIGTRAP)", " (SIGABRT)",   " (SIGBUS)",  " (SIGFPE)",   " (SIGKILL)",
        " (SIGUSR1)", " (SIGSEGV)",   " (SIGUSR2)", " (SIGPIPE)",  " (SIGALRM)",
        " (SIGTERM)", " (SIGSTKFLT)", " (SIGCHLD)", " (SIGCONT)",  " (SIGSTOP)",
        " (SIGTSTP)", " (SIGTTIN)",   " (SIGTTOU)", " (SIGURG)",   " (SIGXCPU)",
        " (SIGXFSZ)", " (SIGVTALRM)", " (SIGPROF)", " (SIGWINCH)", " (SIGIO)",
        " (SIGPWR)",  " (SIGSYS)",
    };
    comptime assert(names.len == signal_names_count);
    if (signal >= names.len) return "";
    return names[signal];
}

/// The end of a sidecar's log, to quote in an error: its last bytes, invalid UTF-8 replaced and
/// white space trimmed. Upstream: `log_tail`.
fn write_log_tail(log_path: []const u8, writer: *std.Io.Writer) void {
    assert(log_path.len > 0);
    var tail: [log_tail_bytes]u8 = undefined;
    const bytes = read_tail(log_path, &tail);
    assert(bytes.len <= log_tail_bytes);
    var text_buffer: [3 * log_tail_bytes]u8 = undefined;
    var text: std.Io.Writer = .fixed(&text_buffer);
    sidecar.write_lossy(bytes, &text) catch unreachable;
    writer.writeAll(trim_white_space(text.buffered())) catch {};
}

/// The last bytes of a file, empty if it cannot be read.
fn read_tail(path: []const u8, target: *[log_tail_bytes]u8) []const u8 {
    var path_buffer: [path_bytes_max]u8 = undefined;
    const path_terminated = path_z(path, &path_buffer) catch return &.{};
    const opened = linux.openat(linux.AT.FDCWD, path_terminated, .{ .CLOEXEC = true }, 0);
    if (linux.errno(opened) != .SUCCESS) return &.{};
    const fd: i32 = @intCast(opened);
    defer _ = linux.close(fd);
    var status: linux.Statx = undefined;
    const stated = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &status);
    if (linux.errno(stated) != .SUCCESS) return &.{};
    const length = @min(status.size, log_tail_bytes);
    const offset: i64 = @intCast(status.size - length);
    const count = linux.pread(fd, target, @intCast(length), offset);
    if (linux.errno(count) != .SUCCESS) return &.{};
    assert(count <= length);
    return target[0..count];
}

/// `text` without the white space at either end, as Rust's `str::trim` takes it off: every
/// character Unicode gives the White_Space property.
fn trim_white_space(text: []const u8) []const u8 {
    var first: u64 = 0;
    var last: u64 = text.len;
    for (0..text.len) |_| {
        const width = white_space_width(text[@intCast(first)..@intCast(last)], .front);
        if (width == 0) break;
        first += width;
    }
    for (0..text.len) |_| {
        const width = white_space_width(text[@intCast(first)..@intCast(last)], .back);
        if (width == 0) break;
        last -= width;
    }
    assert(first <= last);
    assert(last <= text.len);
    return text[@intCast(first)..@intCast(last)];
}

/// The bytes of the white-space character at one end of valid UTF-8 `text`, 0 if there is none.
fn white_space_width(text: []const u8, end: enum { front, back }) u64 {
    if (text.len == 0) return 0;
    var width: u64 = 1;
    if (end == .back) {
        // Back up over continuation bytes to the character's first byte.
        for (0..3) |_| {
            if (width == text.len or text[text.len - width] & 0xc0 != 0x80) break;
            width += 1;
        }
    } else {
        width = std.unicode.utf8ByteSequenceLength(text[0]) catch return 0;
    }
    if (width > text.len) return 0;
    const character = if (end == .front) text[0..@intCast(width)] else text[text.len - width ..];
    const code_point = std.unicode.utf8Decode(character) catch return 0;
    assert(width >= 1);
    assert(width <= 4);
    const white = switch (code_point) {
        0x09...0x0d, 0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a => true,
        0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
    return if (white) width else 0;
}

fn now_ns() u64 {
    var now: linux.timespec = undefined;
    const result = linux.clock_gettime(.MONOTONIC, &now);
    assert(linux.errno(result) == .SUCCESS);
    assert(now.nsec < std.time.ns_per_s);
    return @as(u64, @intCast(now.sec)) * std.time.ns_per_s + @as(u64, @intCast(now.nsec));
}

fn sleep_ns(duration: u64) void {
    assert(duration < std.time.ns_per_s);
    assert(duration > 0);
    const request: linux.timespec = .{ .sec = 0, .nsec = @intCast(duration) };
    // A signal may cut the sleep short, and the caller only polls, so that is fine.
    _ = linux.nanosleep(&request, null);
}

const testing = std.testing;

test "c abi: paths are made absolute as Rust makes them" {
    const cases = [_][2][]const u8{
        .{ "/a/b", "/a/b" },
        .{ "/a//b/./c/", "/a/b/c/" },
        .{ "/a/../b", "/a/../b" },
        .{ "//a", "//a" },
        .{ "///a", "/a" },
        .{ "/", "/" },
    };
    for (cases) |case| {
        const result = try absolute(case[0], "socket");
        defer boundary.allocator.free(result);
        try testing.expectEqualStrings(case[1], result);
    }
    var cwd_buffer: [path_bytes_max]u8 = undefined;
    const cwd = try current_directory("x", &cwd_buffer);
    const relative = try absolute("./x/./y", "socket");
    defer boundary.allocator.free(relative);
    try testing.expect(std.mem.startsWith(u8, relative, cwd));
    try testing.expect(std.mem.endsWith(u8, relative, "/x/y"));
    try testing.expectError(error.Failed, absolute("", "socket"));
    try testing.expectEqualStrings(
        "leanVM sidecar: the socket path is empty",
        boundary.last_error(),
    );
}

test "c abi: a binary is a bare name when Rust finds one component" {
    try testing.expectEqual(1, components_count("leanvm-sidecar"));
    try testing.expectEqual(1, components_count("leanvm-sidecar/"));
    try testing.expectEqual(2, components_count("./leanvm-sidecar"));
    try testing.expectEqual(2, components_count("/leanvm-sidecar"));
    try testing.expectEqual(3, components_count("../bin/leanvm-sidecar"));
    try testing.expectEqual(0, components_count(""));
}

test "c abi: directories, exit statuses and logs read as Rust's" {
    try testing.expectEqualStrings("/a", parent("/a/b"));
    try testing.expectEqualStrings("/", parent("/b"));
    try testing.expectEqualStrings("/a", parent("/a/b/"));
    var buffer: [128]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try write_exit_status(1 << 8, &writer);
    try writer.writeAll("|");
    try write_exit_status(9, &writer);
    try writer.writeAll("|");
    try write_exit_status(0x80 | 11, &writer);
    try testing.expectEqualStrings(
        "exit status: 1|signal: 9 (SIGKILL)|signal: 11 (SIGSEGV) (core dumped)",
        writer.buffered(),
    );
    try testing.expectEqualStrings("a b", trim_white_space(" \n\u{3000}a b\u{a0}\t"));
    try testing.expectEqualStrings("", trim_white_space(" \r\n"));
}
