//! `zig build vectors:check` hashes every file under `vectors/` against `vectors/manifest.zon`.
//!
//! `zig build vectors:generate` rebuilds `vectors/generated/` from upstream at the pinned commit
//! and rewrites the manifest. It needs git, cargo and bash, because upstream's exporter is a bash
//! script that builds upstream's Rust prover. Nothing else in this repository needs them.
//!
//! `zig build vectors:manifest` rewrites the manifest from the files on disk, after one exporter
//! was run by hand.

const std = @import("std");
const build_options = @import("build_options");
const stdx = @import("stdx");
const assert = stdx.assert;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// The upstream commit every generated vector comes from. `README.md` names the same one.
const upstream_commit = "68b4844b5e35571670eccc33059ba85110ba8289";
const upstream_path = ".upstream/leanVM";
const exporter_path = upstream_path ++ "/formal/lean_vm/scripts/export-rust.sh";
const scratch_path = ".zig-cache/vectors-scratch";
const manifest_name = "manifest.zon";

const files_max = 1 << 14;
const exporters_max = 64;
/// GitHub rejects files over 100 MB, so no vector is larger.
const file_bytes_max = 100 * 1000 * 1000;

/// What we keep of each case upstream's exporter writes. It also writes the proof unpruned
/// (`stream.bin`, `merkle_phases.bin`), which `proof.wire` already holds, and its own wall time.
const case_files = [_][]const u8{
    "bytecode.bin", "public_input.bin", "proof.wire", "memory.bin", "trace.txt",
};

const Entry = struct {
    path: []const u8,
    bytes: u64,
    sha256: []const u8,

    fn less_than(_: void, a: Entry, b: Entry) bool {
        assert(a.path.len > 0);
        assert(b.path.len > 0);
        return std.mem.lessThan(u8, a.path, b.path);
    }
};

const Manifest = struct {
    upstream_commit: []const u8,
    files: []const Entry,
};

const Context = struct {
    arena: std.mem.Allocator,
    io: Io,
    vectors: Io.Dir,
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const arguments = try init.minimal.args.toSlice(arena);
    if (arguments.len != 2) usage();
    assert(arguments[1].len > 0);

    const cwd = Io.Dir.cwd();
    var vectors = try cwd.openDir(init.io, build_options.vectors_path, .{ .iterate = true });
    defer vectors.close(init.io);

    const context: Context = .{ .arena = arena, .io = init.io, .vectors = vectors };
    if (std.mem.eql(u8, arguments[1], "check")) return check(&context);
    if (std.mem.eql(u8, arguments[1], "generate")) return generate(&context);
    if (std.mem.eql(u8, arguments[1], "manifest")) return write_manifest(&context);
    usage();
}

fn usage() noreturn {
    std.debug.print("usage: vectors check|generate|manifest\n", .{});
    std.process.exit(2);
}

fn check(context: *const Context) !void {
    const source = try context.vectors.readFileAllocOptions(
        context.io,
        manifest_name,
        context.arena,
        .limited(file_bytes_max),
        .of(u8),
        0,
    );
    assert(source.len > 0);
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    const manifest = try std.zon.parse.fromSlice(Manifest, .{
        .gpa = context.arena,
        .arena = context.arena,
        .source = source,
        .diagnostics = &diagnostics,
    });
    const found = try scan(context);

    var mismatches: u32 = 0;
    if (!std.mem.eql(u8, manifest.upstream_commit, upstream_commit)) {
        std.debug.print("the manifest pins upstream at {s}\n", .{manifest.upstream_commit});
        mismatches += 1;
    }
    mismatches += compare(manifest.files, found);
    if (mismatches > 0) {
        std.debug.print("{d} mismatches against vectors/{s}\n", .{ mismatches, manifest_name });
        std.process.exit(1);
    }
    assert(manifest.files.len == found.len);
    std.debug.print("{d} vectors match the manifest\n", .{found.len});
}

/// Walks both sorted lists once, and reports what is missing, unlisted or different.
fn compare(listed: []const Entry, found: []const Entry) u32 {
    var mismatches: u32 = 0;
    var listed_index: u32 = 0;
    var found_index: u32 = 0;
    while (listed_index < listed.len or found_index < found.len) {
        assert(listed_index + found_index < 2 * files_max);
        const order: std.math.Order = if (listed_index == listed.len)
            .gt
        else if (found_index == found.len)
            .lt
        else
            std.mem.order(u8, listed[listed_index].path, found[found_index].path);
        switch (order) {
            .lt => {
                std.debug.print("missing: {s}\n", .{listed[listed_index].path});
                mismatches += 1;
                listed_index += 1;
            },
            .gt => {
                std.debug.print("not in the manifest: {s}\n", .{found[found_index].path});
                mismatches += 1;
                found_index += 1;
            },
            .eq => {
                const a = listed[listed_index];
                const b = found[found_index];
                assert(a.sha256.len == 2 * Sha256.digest_length);
                assert(b.sha256.len == 2 * Sha256.digest_length);
                if (a.bytes != b.bytes or !std.mem.eql(u8, a.sha256, b.sha256)) {
                    std.debug.print("changed: {s}\n", .{a.path});
                    mismatches += 1;
                }
                listed_index += 1;
                found_index += 1;
            },
        }
    }
    assert(listed_index == listed.len);
    assert(found_index == found.len);
    return mismatches;
}

/// Every file under `vectors/` but the manifest, hashed, sorted by path.
fn scan(context: *const Context) ![]Entry {
    var entries: std.ArrayList(Entry) = .empty;
    var walker = try context.vectors.walk(context.arena);
    defer walker.deinit();

    while (try walker.next(context.io)) |entry| {
        if (entry.kind != .file) continue;
        if (std.mem.eql(u8, entry.path, manifest_name)) continue;
        assert(entries.items.len < files_max);

        const bytes = try entry.dir.readFileAlloc(
            context.io,
            entry.basename,
            context.arena,
            .limited(file_bytes_max),
        );
        var digest: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(bytes, &digest, .{});
        try entries.append(context.arena, .{
            .path = try context.arena.dupe(u8, entry.path),
            .bytes = bytes.len,
            .sha256 = try context.arena.dupe(u8, &std.fmt.bytesToHex(digest, .lower)),
        });
        context.arena.free(bytes);
    }
    std.mem.sort(Entry, entries.items, {}, Entry.less_than);
    assert(entries.items.len > 0);
    assert(entries.items.len <= files_max);
    return entries.items;
}

fn generate(context: *const Context) !void {
    const head = try run_captured(context, &.{ "git", "-C", upstream_path, "rev-parse", "HEAD" });
    assert(upstream_commit.len == 40);
    if (!std.mem.eql(u8, std.mem.trim(u8, head, " \n"), upstream_commit)) {
        std.process.fatal("{s} is not at {s}, see README.md", .{
            upstream_path, upstream_commit,
        });
    }

    const cwd = Io.Dir.cwd();
    try cwd.deleteTree(context.io, scratch_path);
    try context.vectors.deleteTree(context.io, "generated");

    // Upstream's own exporter: the Rust prover's proofs, with the execution each one proves.
    try run(context, .inherit, &.{ "bash", exporter_path, "traces", scratch_path ++ "/fixtures" });
    try run(context, .inherit, &.{
        "bash", exporter_path, "traces", scratch_path ++ "/corpus", "--corpus",
    });
    try keep_cases(context, "fixtures");
    try keep_cases(context, "corpus");

    // Our exporters, for the layers upstream has no vectors for.
    try run_exporters(context);

    try cwd.deleteTree(context.io, scratch_path);
    try write_manifest(context);
}

/// Copies the kept files of every case of `set` from the scratch directory into the vectors.
fn keep_cases(context: *const Context, comptime set: []const u8) !void {
    const io = context.io;
    var source = try Io.Dir.cwd().openDir(io, scratch_path ++ "/" ++ set, .{ .iterate = true });
    defer source.close(io);

    try context.vectors.createDirPath(io, "generated/" ++ set);
    var target = try context.vectors.openDir(io, "generated/" ++ set, .{});
    defer target.close(io);

    var cases: u32 = 0;
    var iterator = source.iterate();
    while (try iterator.next(io)) |entry| {
        if (entry.kind != .directory) continue;
        assert(cases < files_max);
        try target.createDirPath(io, entry.name);
        for (case_files) |name| {
            const path = try std.fs.path.join(context.arena, &.{ entry.name, name });
            try source.copyFile(path, target, path, io, .{});
        }
        cases += 1;
    }
    assert(cases > 0);
    std.debug.print("{s}: {d} cases\n", .{ set, cases });
}

/// Runs every exporter of `oracle/src/bin/`: `<name>.rs` writes `vectors/generated/<name>/`.
/// The files named `bench_*` measure and write no vectors, so they are skipped. They run in the
/// order of their names, whatever order the directory lists them in: `zkdsl` reads what `vm`
/// writes.
fn run_exporters(context: *const Context) !void {
    const io = context.io;
    var bins = try Io.Dir.cwd().openDir(io, "oracle/src/bin", .{ .iterate = true });
    defer bins.close(io);

    var names: [exporters_max][]const u8 = undefined;
    var exporters: u32 = 0;
    var iterator = bins.iterate();
    while (try iterator.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".rs")) continue;
        if (std.mem.startsWith(u8, entry.name, "bench_")) continue;
        if (exporters == exporters_max) {
            std.process.fatal("more than {d} exporters", .{exporters_max});
        }
        names[exporters] = try context.arena.dupe(u8, entry.name[0 .. entry.name.len - ".rs".len]);
        exporters += 1;
    }
    assert(exporters > 0);
    std.mem.sort([]const u8, names[0..exporters], {}, name_less_than);
    for (names[0..exporters]) |name| {
        const target = try std.fs.path.join(context.arena, &.{
            "..", build_options.vectors_path, "generated", name,
        });
        try run(context, .{ .path = "oracle" }, &.{
            "cargo", "run", "--release", "--quiet", "--bin", name, "--", target,
        });
    }
    assert(exporters <= exporters_max);
}

fn name_less_than(_: void, a: []const u8, b: []const u8) bool {
    assert(a.len > 0);
    assert(b.len > 0);
    return std.mem.lessThan(u8, a, b);
}

fn write_manifest(context: *const Context) !void {
    const manifest: Manifest = .{ .upstream_commit = upstream_commit, .files = try scan(context) };
    assert(manifest.files.len > 0);
    assert(manifest.files.len <= files_max);

    var writer: Io.Writer.Allocating = .init(context.arena);
    try std.zon.stringify.serialize(manifest, .{}, &writer.writer);
    try writer.writer.writeByte('\n');
    try context.vectors.writeFile(context.io, .{
        .sub_path = manifest_name,
        .data = writer.written(),
    });
    std.debug.print("vectors/{s}: {d} files\n", .{ manifest_name, manifest.files.len });
}

fn run(context: *const Context, cwd: std.process.Child.Cwd, argv: []const []const u8) !void {
    assert(argv.len > 0);
    std.debug.print("$ {s}\n", .{try std.mem.join(context.arena, " ", argv)});
    var child = try std.process.spawn(context.io, .{ .argv = argv, .cwd = cwd });
    const term = try child.wait(context.io);
    if (!term.success()) std.process.fatal("{s} failed", .{argv[0]});
    assert(term.exited == 0);
}

fn run_captured(context: *const Context, argv: []const []const u8) ![]const u8 {
    assert(argv.len > 0);
    const result = try std.process.run(context.arena, context.io, .{ .argv = argv });
    if (!result.term.success()) {
        std.process.fatal("{s} failed: {s}", .{ argv[0], result.stderr });
    }
    assert(result.term.exited == 0);
    return result.stdout;
}
