const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    // Tests default to Debug. Anything we ship or measure is built with -Doptimize=ReleaseSafe:
    // safety comes before performance, so assertions stay on.
    const optimize = b.standardOptimizeOption(.{});

    const options = b.addOptions();
    // Tests and tools read vectors and sources from the checkout, never from the install prefix.
    // The paths are relative to the build root, which every run step takes as its directory.
    options.addOption([]const u8, "vectors_path", "vectors");
    options.addOption([]const u8, "source_path", "src");

    // `-Dsubsystem=verifier` tests `src/verifier.zig` and what it imports, and nothing else: a
    // file of another subsystem that does not parse yet cannot break the build.
    const subsystem = b.option(
        []const u8,
        "subsystem",
        "Test one subsystem: src/<name>.zig is the root (default: leanvm, which is everything)",
    ) orelse "leanvm";
    const leanvm = b.addModule("leanvm", .{
        .root_source_file = b.path(b.fmt("src/{s}.zig", .{subsystem})),
        .target = target,
        .optimize = optimize,
    });
    // One module for the options: a file belongs to exactly one module.
    const options_module = options.createModule();
    leanvm.addImport("build_options", options_module);

    const test_filters = b.option(
        []const []const u8,
        "test-filter",
        "Run only the tests whose name contains this text",
    ) orelse &.{};

    const tests = b.addTest(.{ .root_module = leanvm, .filters = test_filters });
    const tests_run = b.addRunArtifact(tests);
    tests_run.setCwd(b.path("."));
    // Tests read the vectors at run time, which the build cache does not see: always run them.
    tests_run.has_side_effects = true;
    const test_step = b.step("test", "Run the unit tests, the vector tests and tidy");
    test_step.dependOn(&tests_run.step);

    // Tidy is a root of its own: it reads the sources as text, so it runs whatever state they
    // are in.
    const tidy_module = b.createModule(.{
        .root_source_file = b.path("src/tidy.zig"),
        .target = target,
        .optimize = optimize,
    });
    tidy_module.addImport("build_options", options_module);
    const tidy = b.addTest(.{ .root_module = tidy_module });
    const tidy_run = b.addRunArtifact(tidy);
    tidy_run.setCwd(b.path("."));
    // Tidy reads the sources at run time, which the build cache does not see: always run it.
    tidy_run.has_side_effects = true;
    const tidy_step = b.step("tidy", "Check the sources against the style rules");
    tidy_step.dependOn(&tidy_run.step);

    build_vectors(b, .{ .target = target, .options = options_module });
    build_bench_kernels(b, .{ .options = options_module });
    const bench_prove = build_bench_prove(b, .{ .options = options_module });
    build_bench_site(b, .{ .bench_prove = bench_prove, .test_step = test_step });
    build_bench_keccak_gkr(b, .{ .options = options_module });
    build_bench_pcs(b, .{ .options = options_module });
    build_bench_execute(b, .{ .options = options_module });
    build_native(b, .{ .target = target });
    build_sidecar(b);
}

/// `bench:kernels` measures the kernels of `src/kernels/` in isolation, and installs the binary
/// so that it can be pinned to a core. `oracle/src/bin/bench_kernels.rs` measures upstream's
/// the same way.
fn build_bench_kernels(b: *std.Build, context: struct {
    options: *std.Build.Module,
}) void {
    // `src/bench.zig` is a thin root over `src/bench/kernels.zig`, which imports the kernels
    // by path. The binary is always built for this machine's CPU, whatever `-Dtarget` and
    // `-Dcpu` say: upstream's side is built with `target-cpu=native`.
    const module = b.createModule(.{
        .root_source_file = b.path("src/bench.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    });
    module.addImport("build_options", context.options);
    const bench = b.addExecutable(.{ .name = "bench-kernels", .root_module = module });

    const run = b.addRunArtifact(bench);
    run.setCwd(b.path("."));
    run.addPassthruArgs();
    const step = b.step("bench:kernels", "Measure the kernels in isolation (-- [check] [filter])");
    step.dependOn(&b.addInstallArtifact(bench, .{}).step);
    step.dependOn(&run.step);
}

/// `bench:prove` proves one of upstream's benchmark workloads as upstream's `leanvm-bench`
/// does, and prints upstream's report lines and each stage next to upstream's.
fn build_bench_prove(b: *std.Build, context: struct {
    options: *std.Build.Module,
}) *std.Build.Step.Compile {
    // `src/bench_prove.zig` is a thin root over `src/bench/prove.zig`, which imports the prover
    // by path. Built for this machine's CPU, as `bench:kernels` is, and as upstream's is.
    const module = b.createModule(.{
        .root_source_file = b.path("src/bench_prove.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    });
    module.addImport("build_options", context.options);
    const bench = b.addExecutable(.{ .name = "bench-prove", .root_module = module });

    const run = b.addRunArtifact(bench);
    run.setCwd(b.path("."));
    run.addPassthruArgs();
    // The vectors are read at run time, and every run is a measurement: never cached.
    run.has_side_effects = true;
    const step = b.step(
        "bench:prove",
        "Prove a benchmark workload (-- <workload> [--threads n] [--repeat k] [--cooldown s])",
    );
    step.dependOn(&b.addInstallArtifact(bench, .{}).step);
    step.dependOn(&run.step);
    return bench;
}

/// `bench:site` measures the two benchmarks of `site/index.html` with upstream's `leanvm-bench`
/// and our `bench-prove` back to back, and writes `site/benchmarks.json`.
fn build_bench_site(b: *std.Build, context: struct {
    bench_prove: *std.Build.Step.Compile,
    test_step: *std.Build.Step,
}) void {
    const module = b.createModule(.{
        .root_source_file = b.path("src/scripts/bench_site.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    // The tool takes `stdx` alone: it runs the benchmarks, it does not link them.
    module.addImport("stdx", b.createModule(.{
        .root_source_file = b.path("src/stdx.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    }));
    const tool = b.addExecutable(.{ .name = "bench-site", .root_module = module });
    // Its report parser has tests of its own, outside the `leanvm` module.
    context.test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);

    const run = b.addRunArtifact(tool);
    run.setCwd(b.path("."));
    run.addArtifactArg(context.bench_prove);
    run.addPassthruArgs();
    // Every run is a measurement: never cached.
    run.has_side_effects = true;
    const step = b.step(
        "bench:site",
        "Measure site/index.html's benchmarks against upstream (-- [--repeat k] [--cooldown s])",
    );
    step.dependOn(&run.step);
}

/// `bench:execute` measures the interpreter alone on the benchmark workloads
/// (`src/bench/execute.zig`).
fn build_bench_execute(b: *std.Build, context: struct {
    options: *std.Build.Module,
}) void {
    const module = b.createModule(.{
        .root_source_file = b.path("src/bench_execute.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    });
    module.addImport("build_options", context.options);
    const bench = b.addExecutable(.{ .name = "bench-execute", .root_module = module });
    const run = b.addRunArtifact(bench);
    run.setCwd(b.path("."));
    run.addPassthruArgs();
    run.has_side_effects = true;
    const step = b.step("bench:execute", "Run the interpreter alone (-- [workload] [--repeat k])");
    step.dependOn(&b.addInstallArtifact(bench, .{}).step);
    step.dependOn(&run.step);
}

/// `bench:pcs` measures `commit` and `open` alone, on a synthetic stack of a workload's shape
/// (`src/bench/pcs.zig`).
fn build_bench_pcs(b: *std.Build, context: struct {
    options: *std.Build.Module,
}) void {
    const module = b.createModule(.{
        .root_source_file = b.path("src/bench_pcs.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    });
    module.addImport("build_options", context.options);
    const bench = b.addExecutable(.{ .name = "bench-pcs", .root_module = module });
    const run = b.addRunArtifact(bench);
    run.setCwd(b.path("."));
    run.addPassthruArgs();
    run.has_side_effects = true;
    const step = b.step("bench:pcs", "Measure commit and open (-- [--log-n n] [--threads t])");
    step.dependOn(&b.addInstallArtifact(bench, .{}).step);
    step.dependOn(&run.step);
}

/// `bench:keccak-gkr` measures the Keccak reduction alone on a batch of random permutations, as
/// upstream's `hash_batch` benchmark does, with the time of each of its parts.
fn build_bench_keccak_gkr(b: *std.Build, context: struct {
    options: *std.Build.Module,
}) void {
    // `src/bench_keccak_gkr.zig` is a thin root over `src/bench/keccak_gkr.zig`. Built for this
    // machine's CPU, as `bench:prove` is.
    const module = b.createModule(.{
        .root_source_file = b.path("src/bench_keccak_gkr.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    });
    module.addImport("build_options", context.options);
    const bench = b.addExecutable(.{ .name = "bench-keccak-gkr", .root_module = module });
    const run = b.addRunArtifact(bench);
    run.setCwd(b.path("."));
    run.addPassthruArgs();
    run.has_side_effects = true;
    const step = b.step(
        "bench:keccak-gkr",
        "Prove a batch of Keccak permutations (-- [n_log] [--threads n] [--repeat k])",
    );
    step.dependOn(&b.addInstallArtifact(bench, .{}).step);
    step.dependOn(&run.step);
}

/// `vectors:check` hashes every vector against `vectors/manifest.zon`.
/// `vectors:generate` rebuilds the generated vectors from upstream at the pin, and needs cargo.
/// `vectors:manifest` rewrites the manifest from the vectors on disk.
fn build_vectors(b: *std.Build, context: struct {
    target: std.Build.ResolvedTarget,
    options: *std.Build.Module,
}) void {
    const module = b.createModule(.{
        .root_source_file = b.path("src/scripts/vectors.zig"),
        .target = context.target,
        .optimize = .ReleaseSafe,
    });
    module.addImport("build_options", context.options);
    // The tool takes `stdx` alone, so it builds whatever state the rest of the tree is in.
    module.addImport("stdx", b.createModule(.{
        .root_source_file = b.path("src/stdx.zig"),
        .target = context.target,
        .optimize = .ReleaseSafe,
    }));
    const tool = b.addExecutable(.{ .name = "vectors", .root_module = module });

    const check_run = b.addRunArtifact(tool);
    check_run.setCwd(b.path("."));
    check_run.addArg("check");
    const check_step = b.step("vectors:check", "Hash every vector against the manifest");
    check_step.dependOn(&check_run.step);

    const generate_run = b.addRunArtifact(tool);
    generate_run.setCwd(b.path("."));
    generate_run.addArg("generate");
    const generate_step = b.step(
        "vectors:generate",
        "Rebuild the generated vectors from upstream at the pin (needs cargo)",
    );
    generate_step.dependOn(&generate_run.step);

    const manifest_run = b.addRunArtifact(tool);
    manifest_run.setCwd(b.path("."));
    manifest_run.addArg("manifest");
    const manifest_step = b.step(
        "vectors:manifest",
        "Rewrite the manifest from the vectors on disk",
    );
    manifest_step.dependOn(&manifest_run.step);
}

/// `lib:native` builds `liblean_pq_native.a`, the `lpq_*` C ABI of `include/lean_pq_native.h`,
/// and installs it with the header. It is ReleaseSafe unless `-Dnative-optimize` says otherwise.
/// `test:binding-zig` and `test:binding-go` run upstream's Zig and Go bindings' tests against it.
/// Their aggregating tests need a running sidecar, as upstream's do: set `LEANVM_SIDECAR_SOCKET`
/// to its socket and `LEANVM_SIDECAR_BIN` to a `leanvm-sidecar` executable.
fn build_native(b: *std.Build, context: struct {
    target: std.Build.ResolvedTarget,
}) void {
    const optimize = b.option(
        std.builtin.Optimize,
        "native-optimize",
        "Optimize mode of liblean_pq_native.a and its binding tests (default: safe)",
    ) orelse .safe;
    // The roots sit in `src/`, because `src/c_abi/c_abi.zig` imports files across `src/` and a
    // module cannot import above its root's directory.
    const library_root = b.path("src/lean_pq_native.zig");
    const library = b.addLibrary(.{
        .name = "lean_pq_native",
        .linkage = .static,
        .root_module = b.createModule(.{
            .root_source_file = library_root,
            .target = context.target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    // A C program links the archive alone, so it carries the compiler's runtime.
    library.bundle_compiler_rt = true;
    const native_step = b.step("lib:native", "Build liblean_pq_native.a, the lpq_* C ABI");
    native_step.dependOn(&b.addInstallArtifact(library, .{}).step);
    native_step.dependOn(&b.addInstallHeaderFile(
        b.path("include/lean_pq_native.h"),
        "lean_pq_native.h",
    ).step);

    // Upstream's Zig binding, which Zig 0.17 compiles once `binding_shim` has rewritten it.
    const upstream_zig = ".upstream/leanVM/bindings/zig/";
    const shim = b.addExecutable(.{ .name = "binding_shim", .root_module = b.createModule(.{
        .root_source_file = b.path("src/binding_shim.zig"),
        .target = b.graph.host,
    }) });
    const shim_library = b.addRunArtifact(shim);
    shim_library.addFileArg(b.path(upstream_zig ++ "src/lean_pq.zig"));
    const lean_pq_source = shim_library.addOutputFileArg("lean_pq.zig");
    const shim_tests = b.addRunArtifact(shim);
    shim_tests.addFileArg(b.path(upstream_zig ++ "src/lean_pq_test.zig"));
    const lean_pq_test_source = shim_tests.addOutputFileArg("lean_pq_test.zig");
    const header = b.addTranslateC(.{
        .root_source_file = b.path(upstream_zig ++ "include/lean_pq_native.h"),
        .target = context.target,
        .optimize = optimize,
        .link_libc = true,
    });
    const lean_pq = b.createModule(.{
        .root_source_file = lean_pq_source,
        .target = context.target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "lean_pq_native_h", .module = header.createModule() }},
    });
    lean_pq.linkLibrary(library);
    const zig_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = lean_pq_test_source,
        .target = context.target,
        .optimize = optimize,
        .imports = &.{.{ .name = "lean_pq", .module = lean_pq }},
    }) });
    const zig_tests_run = b.addRunArtifact(zig_tests);
    // The tests talk to a sidecar, which the build cache does not see: always run them.
    zig_tests_run.has_side_effects = true;
    b.step("test:binding-zig", "Run upstream's Zig binding tests against liblean_pq_native.a")
        .dependOn(&zig_tests_run.step);

    // Upstream's Go binding, with cgo linking the archive from where it was built. The binding
    // links `-L${SRCDIR}/internal/native/linux_amd64`, which only a release package fills.
    const go = b.option([]const u8, "go", "The go executable (default: go)") orelse "go";
    const go_tests = b.addSystemCommand(&.{ "env", "CGO_ENABLED=1" });
    go_tests.addPrefixedDirectoryArg("CGO_LDFLAGS=-L", library.getEmittedBinDirectory());
    go_tests.addArgs(&.{ go, "test", "-count=1", "-v", "./..." });
    go_tests.setCwd(b.path(".upstream/leanVM/bindings/go"));
    go_tests.has_side_effects = true;
    b.step("test:binding-go", "Run upstream's Go binding tests against liblean_pq_native.a")
        .dependOn(&go_tests.step);
}

/// `leanvm-sidecar` builds and installs the sidecar binary, which proves and verifies for the
/// bindings over a Unix socket. It is ReleaseSafe unless `-Dsidecar-optimize` says otherwise,
/// and always built for this machine's CPU, as upstream's is run where it is built.
fn build_sidecar(b: *std.Build) void {
    const optimize = b.option(
        std.builtin.Optimize,
        "sidecar-optimize",
        "Optimize mode of leanvm-sidecar (default: safe)",
    ) orelse .safe;
    // `src/leanvm_sidecar.zig` is a thin root over `src/cli/leanvm_sidecar.zig`, which imports
    // the sidecar and the prover by path.
    const module = b.createModule(.{
        .root_source_file = b.path("src/leanvm_sidecar.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    // The guest's source is compiled at startup, so it is embedded: the binary runs from any
    // directory, and nothing else is read.
    module.addAnonymousImport("guest_source", .{
        .root_source_file = b.path("guests/lean_ethereum.py"),
    });
    const sidecar = b.addExecutable(.{ .name = "leanvm-sidecar", .root_module = module });
    b.step("leanvm-sidecar", "Build and install the leanvm-sidecar binary")
        .dependOn(&b.addInstallArtifact(sidecar, .{}).step);
}
