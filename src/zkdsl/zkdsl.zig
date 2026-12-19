//! The zkDSL compiler: zkDSL source (`crates/zkdsl_compiler/zkDSL.md`) to a `CompiledProgram`,
//! byte for byte as upstream's compiler gives it.
//!
//! The compiler runs in storage its caller provides, sized from `Limits`: nothing is allocated
//! after `Compiler.init`, and a program larger than a limit is refused with `error.LimitExceeded`
//! and the limit's name. A program upstream refuses is `error.Failed`, with upstream's message.
//! Upstream recurses over expressions and statements; every walk here is a loop over an explicit
//! stack with a named maximum depth.
//!
//! Upstream: `crates/zkdsl_compiler/src/lib.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const ast = @import("ast.zig");
const map_file = @import("map.zig");
const context_file = @import("context.zig");
const parse_expr_file = @import("parse_expr.zig");
const parser_file = @import("parser.zig");
const walks_file = @import("walks.zig");
const subst_file = @import("subst.zig");
const lower = @import("lower.zig");
const compile_file = @import("compile.zig");
const isa = @import("../isa/isa.zig");
pub const dump = @import("dump.zig");
const budget_file = @import("budget.zig");
const assert = stdx.assert;

pub const Error = context_file.Error;
pub const Replacement = parser_file.Replacement;
pub const Ast = ast.Ast;

/// The sizes of everything the compiler holds. The defaults fit the aggregation guest
/// (`guests/lean_ethereum.py`) with room to spare.
pub const Limits = struct {
    /// The source after its placeholders and constants are substituted, and every line rewritten.
    text_bytes_max: u32 = 1 << 20,
    lines_max: u32 = 1 << 14,
    /// Expression and statement nodes: the parser's, and every copy an `unroll`, a `Const`
    /// specialization or an `@inline` expansion substitutes.
    exprs_max: u32 = 8 << 20,
    stmts_max: u32 = 3 << 20,
    /// The contents of every list of nodes.
    items_max: u32 = 8 << 20,
    params_max: u32 = 1 << 14,
    shapes_max: u32 = 1 << 14,
    const_values_max: u32 = 1 << 16,
    names_max: u32 = 1 << 14,
    name_bytes_max: u32 = 1 << 18,
    /// Pending operands, segments and arguments of the expression being parsed.
    parse_spans_max: u32 = 1 << 12,
    /// The pure walks' explicit stacks, and the names they collect.
    walk_stack_max: u32 = 1 << 12,
    walk_names_max: u32 = 1 << 14,
    /// Placeholders and global constants.
    replacements_max: u32 = 1 << 10,
    /// Lowered instructions, every function's, and the hints they carry.
    code_max: u32 = 1 << 20,
    hints_max: u32 = 1 << 17,
    opt_cells_max: u32 = 1 << 18,
    /// The bytecode, padded to a power of two: the aggregation's largest guest.
    program_max: u32 = 1 << 20,
    program_names_max: u32 = 1 << 10,
    /// What one function's scope holds: names and cached cells, and the writes it can undo.
    scope_entries_max: u32 = 1 << 14,
    scope_journal_max: u32 = 1 << 14,
    heap_sizes_max: u32 = 1 << 10,
    jump_slots_max: u32 = 1 << 15,
    /// One function's branches and the arms it enters, and its `return`s.
    branches_max: u32 = 1 << 16,
    /// The frame sizes of every dispatched call's arms.
    arm_sizes_max: u32 = isa.dump.arm_sizes_max,
    /// The lowering's scratch lists: hints waiting for an instruction, call arguments, return
    /// cells, message cells, an `unroll`'s copies.
    lower_scratch_max: u32 = 1 << 14,
};

/// Everything the compiler holds. It is large, and initialized in place.
pub const Compiler = struct {
    context: context_file.Context,
    parser: parser_file.Parser,
    walks: walks_file.Walks,
    subst: subst_file.Subst,
    lowerer: lower.Lowerer,
    output: compile_file.Output,
    limits: Limits,

    /// The bytes of storage `init` takes for `limits`.
    pub fn storage_bytes(limits: Limits) u64 {
        assert(limits.program_max >= 2);
        var budget: budget_file.Budget = .{};
        budget_file.parse_bytes(&budget, limits);
        budget_file.lower_bytes(&budget, limits);
        assert(budget.bytes > 0);
        return budget.bytes;
    }

    /// Lay the compiler out in `storage`, which takes at least `storage_bytes(limits)` bytes
    /// and outlives it.
    pub fn init(target: *Compiler, storage: []u8, limits: Limits) error{OutOfMemory}!void {
        if (storage.len < storage_bytes(limits)) return error.OutOfMemory;
        var fixed: std.heap.FixedBufferAllocator = .init(storage);
        try target.init_allocator(fixed.allocator(), limits);
        assert(fixed.end_index <= storage.len);
        // The budget counts each array's alignment padding at its most.
        assert(storage_bytes(limits) - fixed.end_index < 1 << 12);
    }

    fn init_allocator(
        target: *Compiler,
        allocator: std.mem.Allocator,
        limits: Limits,
    ) error{OutOfMemory}!void {
        target.limits = limits;
        const context = &target.context;
        context.exhausted = .{};
        context.message_len = 0;
        const exhausted = &context.exhausted;
        try init_nodes(&context.nodes, allocator, limits, exhausted);
        try context.symbols.init(allocator, .{
            .count_max = limits.names_max,
            .bytes_max = limits.name_bytes_max,
            .exhausted = exhausted,
        });
        try stack_init(
            &context.walk,
            allocator,
            limits.walk_stack_max,
            "walk_stack_max",
            exhausted,
        );
        try stack_init(
            &context.walk_values,
            allocator,
            limits.walk_stack_max,
            "walk_stack_max",
            exhausted,
        );
        try target.walks.init(allocator, .{
            .stack_max = limits.walk_stack_max,
            .names_max = limits.walk_names_max,
            .exhausted = exhausted,
        });
        try target.subst.init(
            allocator,
            .{ .count_max = limits.walk_stack_max, .exhausted = exhausted },
        );
        try init_parser(&target.parser, allocator, limits, exhausted);
        target.parser.walks = &target.walks;
        target.parser.subst = &target.subst;
        try init_lowering(target, allocator, limits);
        context.intern_names() catch return error.OutOfMemory;
        assert(context.nodes.exprs.count == 0);
        assert(target.parser.frames.count == 0);
    }

    /// Forget every program: the arenas are empty again.
    pub fn reset(compiler: *Compiler) void {
        const context = &compiler.context;
        inline for (.{ "exprs", "stmts", "items", "params", "shapes", "values" }) |name| {
            @field(context.nodes, name).truncate(0);
        }
        context.exhausted = .{};
        context.message_len = 0;
        compiler.walks.reset();
        compiler.parser.bytes.truncate(0);
        compiler.parser.frames.truncate(0);
        compiler.parser.stmts.truncate(0);
        inline for (.{ "frames", "spans", "ops", "results" }) |name| {
            @field(compiler.parser.expr, name).truncate(0);
        }
        context.walk.truncate(0);
        context.walk_values.truncate(0);
        inline for (.{ "tasks", "lists", "pairs" }) |name| @field(compiler.walks, name).truncate(0);
        inline for (.{
            "tasks",
            "frames",
            "values",
        }) |name| @field(compiler.subst, name).truncate(0);
        const lowerer = &compiler.lowerer;
        inline for (.{
            "frames",
            "offs",
            "bindings",
            "cells",
            "syms",
            "pending",
            "inline_calls",
            "rebound",
            "next_frame_copies",
        }) |name| {
            @field(lowerer, name).truncate(0);
        }
        lowerer.eval.tasks.truncate(0);
        lowerer.eval.values.truncate(0);
        lowerer.scope.clear();
        lowerer.zero_cells.clear();
        assert(context.nodes.exprs.count == 0);
        assert(compiler.walks.tasks.count == 0);
    }

    /// The message of the last `error.Failed`, or the exhausted limit of the last
    /// `error.LimitExceeded`.
    pub fn message(compiler: *const Compiler) []const u8 {
        assert(compiler.context.message_len <= compiler.context.message.len);
        if (compiler.context.exhausted.limit) |limit| return limit;
        const result = compiler.context.message_text();
        assert(result.len <= context_file.message_bytes_max);
        return result;
    }
};

fn init_lowering(
    target: *Compiler,
    allocator: std.mem.Allocator,
    limits: Limits,
) error{OutOfMemory}!void {
    try target.lowerer.init(allocator, .{
        .context = &target.context,
        .walks = &target.walks,
        .subst = &target.subst,
        .limits = .{
            .code_max = limits.code_max,
            .hints_max = limits.hints_max,
            .scope_entries_max = limits.scope_entries_max,
            .scope_journal_max = limits.scope_journal_max,
            .heap_sizes_max = limits.heap_sizes_max,
            .slots_max = limits.jump_slots_max,
            .scratch_max = limits.lower_scratch_max,
            .branches_max = limits.branches_max,
        },
    });
    const output = &target.output;
    output.ops = try allocator.alloc(isa.Op, limits.program_max);
    output.hints = try allocator.alloc(isa.RHint, limits.hints_max);
    output.hint_starts = try allocator.alloc(u32, limits.program_max + 1);
    output.names = try allocator.alloc([]const u8, limits.program_names_max);
    output.arm_sizes = try allocator.alloc(u32, limits.arm_sizes_max);
    output.entries = try allocator.alloc(u32, lower.queue_max);
    try stack_init(
        &output.lowered,
        allocator,
        lower.queue_max,
        "queue_max",
        &target.context.exhausted,
    );
    try output.opt.init(
        allocator,
        .{ .code_max = limits.code_max, .opt_cells_max = limits.opt_cells_max },
        &target.context.exhausted,
    );
    assert(output.ops.len == limits.program_max);
    assert(output.lowered.count == 0);
}

fn stack_init(
    stack: anytype,
    allocator: std.mem.Allocator,
    count_max: u32,
    limit: []const u8,
    exhausted: *map_file.Exhausted,
) error{OutOfMemory}!void {
    try stack.init(allocator, .{ .count_max = count_max, .limit = limit, .exhausted = exhausted });
    assert(stack.count == 0);
    assert(stack.items.len == count_max);
}

fn init_nodes(
    nodes: *ast.Nodes,
    allocator: std.mem.Allocator,
    limits: Limits,
    exhausted: *map_file.Exhausted,
) error{OutOfMemory}!void {
    try stack_init(&nodes.exprs, allocator, limits.exprs_max, "exprs_max", exhausted);
    try stack_init(&nodes.stmts, allocator, limits.stmts_max, "stmts_max", exhausted);
    try stack_init(&nodes.items, allocator, limits.items_max, "items_max", exhausted);
    try stack_init(&nodes.params, allocator, limits.params_max, "params_max", exhausted);
    try stack_init(&nodes.shapes, allocator, limits.shapes_max, "shapes_max", exhausted);
    try stack_init(
        &nodes.values,
        allocator,
        limits.const_values_max,
        "const_values_max",
        exhausted,
    );
    // A walk marks a visited node by its index's top bit.
    assert(limits.exprs_max < 1 << 31);
    assert(limits.stmts_max < 1 << 31);
}

fn init_parser(
    parser: *parser_file.Parser,
    allocator: std.mem.Allocator,
    limits: Limits,
    exhausted: *map_file.Exhausted,
) error{OutOfMemory}!void {
    assert(parser.at <= parser.lines.count);
    try parser.expr.init(
        allocator,
        .{ .spans_max = limits.parse_spans_max, .exhausted = exhausted },
    );
    try stack_init(&parser.bytes, allocator, limits.text_bytes_max, "text_bytes_max", exhausted);
    try stack_init(&parser.lines, allocator, limits.lines_max, "lines_max", exhausted);
    try stack_init(
        &parser.frames,
        allocator,
        parser_file.block_depth_max,
        "block_depth_max",
        exhausted,
    );
    try stack_init(&parser.stmts, allocator, limits.walk_stack_max, "walk_stack_max", exhausted);
    try stack_init(&parser.funcs, allocator, parser_file.funcs_max, "funcs_max", exhausted);
    try stack_init(
        &parser.const_arrays,
        allocator,
        parser_file.funcs_max,
        "const_arrays_max",
        exhausted,
    );
    try stack_init(
        &parser.replacement_values,
        allocator,
        limits.replacements_max,
        "replacements_max",
        exhausted,
    );
    try parser.replacement_of.init(allocator, .{
        .count_max = limits.replacements_max,
        .limit = "replacements_max",
        .exhausted = exhausted,
    });
    parser.at = 0;
    assert(parser.lines.count == 0);
}

/// Parse zkDSL source, placeholders substituted first. Upstream: `parse_with_replacements`
/// (`parse` is this with no replacement).
pub fn parse(compiler: *Compiler, source: []const u8, replacements: []const Replacement) Error!Ast {
    const result = try parser_file.parse(&compiler.context, &compiler.parser, source, replacements);
    assert(result.funcs.len <= parser_file.funcs_max);
    assert(compiler.parser.frames.count == 0);
    return result;
}

/// Compile a parsed program. The result's slices live in the compiler's storage until the next
/// compile. Upstream: `compile`, which panics where this returns `error.Failed`.
pub fn compile(compiler: *Compiler, program: Ast) Error!isa.CompiledProgram {
    const result = try compile_file.compile(&compiler.lowerer, &compiler.output, program);
    assert(std.math.isPowerOfTwo(result.prog.len));
    assert(compiler.lowerer.frames.count == 0);
    return result;
}

/// `v` as the zkDSL integer literal whose bits spell its limbs. Upstream: `word_literal`.
pub fn word_literal(value: @import("../field.zig").E, buffer: *[64]u8) []const u8 {
    assert(buffer.len == 64);
    const result = @import("text.zig").word_decimal(value, buffer);
    assert(result.len > 0);
    return result;
}

/// A compile-time constant expression to its field element. Upstream: `parse_const`.
pub fn parse_const(compiler: *Compiler, source: []const u8) Error!@import("../field.zig").E {
    assert(compiler.context.message_len <= compiler.context.message.len);
    assert(compiler.lowerer.frames.count <= compiler.lowerer.frames.items.len);
    return parse_expr_file.parse_const(&compiler.context, &compiler.parser.expr, source);
}

test {
    _ = @import("map.zig");
    _ = @import("text.zig");
    _ = @import("tests.zig");
    // The guest's placeholders, the guest and the end-to-end proofs import the prover and the
    // aggregation, and a test build takes every test of every file it imports: theirs come along.
    // So they run in a release build, where proving is fast, and a Debug run stays the compiler's.
    if (builtin.mode != .debug) {
        _ = @import("prove_test.zig");
        _ = @import("../aggregation/placeholders.zig");
        _ = @import("../aggregation/unified_guest.zig");
    }
}

/// One limit's use: the most its storage held, and what it holds at most.
pub const Usage = struct { name: []const u8, peak: u64, max: u64 };

/// The peak use of every limit since `init`, into `target`, and the count written: what sizing
/// the limits needs.
pub fn usage(compiler: *const Compiler, target: []Usage) u32 {
    const parsing = parse_usage(compiler);
    const lowering = lower_usage(compiler);
    var count: u32 = 0;
    for (parsing ++ lowering) |entry| {
        if (count == target.len) break;
        target[count] = entry;
        count += 1;
    }
    assert(count <= parsing.len + lowering.len);
    assert(count <= target.len);
    return count;
}

fn parse_usage(compiler: *const Compiler) [18]Usage {
    assert(compiler.context.message_len <= compiler.context.message.len);
    const c = &compiler.context;
    const p = &compiler.parser;
    const result = [_]Usage{
        stack_usage("text_bytes_max", &p.bytes),
        stack_usage("lines_max", &p.lines),
        stack_usage("exprs_max", &c.nodes.exprs),
        stack_usage("stmts_max", &c.nodes.stmts),
        stack_usage("items_max", &c.nodes.items),
        stack_usage("params_max", &c.nodes.params),
        stack_usage("shapes_max", &c.nodes.shapes),
        stack_usage("const_values_max", &c.nodes.values),
        stack_usage("names_max", &c.symbols.spans),
        stack_usage("name_bytes_max", &c.symbols.bytes),
        stack_usage("expr_depth_max", &p.expr.frames),
        stack_usage("parse_spans_max", &p.expr.spans),
        stack_usage("block_depth_max", &p.frames),
        stack_usage("walk_stack_max (walk)", &c.walk),
        stack_usage("walk_stack_max (tasks)", &compiler.walks.tasks),
        stack_usage("walk_stack_max (lists)", &compiler.walks.lists),
        stack_usage("walk_stack_max (subst)", &compiler.subst.frames),
        .{
            .name = "walk_names_max",
            .peak = compiler.walks.sets.peak,
            .max = compiler.walks.sets.count_max,
        },
    };
    assert(result.len == 18);
    assert(c.nodes.exprs.peak <= c.nodes.exprs.items.len);
    return result;
}

fn lower_usage(compiler: *const Compiler) [20]Usage {
    const l = &compiler.lowerer;
    assert(l.frames.peak <= lower.lower_depth_max);
    const result = [_]Usage{
        stack_usage("queue_max", &l.queue),
        stack_usage("code_max", &l.code),
        stack_usage("hints_max", &l.hints),
        stack_usage("jump_slots_max", &l.slots),
        stack_usage("lower_depth_max", &l.frames),
        stack_usage("lower_scratch_max (offs)", &l.offs),
        stack_usage("lower_scratch_max (bindings)", &l.bindings),
        stack_usage("lower_scratch_max (cells)", &l.cells),
        stack_usage("lower_scratch_max (syms)", &l.syms),
        stack_usage("lower_scratch_max (eval)", &l.eval.tasks),
        .{ .name = "heap_sizes_max", .peak = l.heap_sizes.peak, .max = l.heap_sizes.count_max },
        .{
            .name = "scope_entries_max (names)",
            .peak = l.scope.names.map.peak,
            .max = l.scope.names.map.count_max,
        },
        .{
            .name = "scope_entries_max (pure)",
            .peak = l.scope.pure_cells.map.peak,
            .max = l.scope.pure_cells.map.count_max,
        },
        .{
            .name = "scope_entries_max (loads)",
            .peak = l.scope.load_cells.map.peak,
            .max = l.scope.load_cells.map.count_max,
        },
        .{
            .name = "scope_entries_max (consts)",
            .peak = l.scope.const_cells.map.peak,
            .max = l.scope.const_cells.map.count_max,
        },
        .{
            .name = "scope_journal_max (names)",
            .peak = l.scope.names.journal_peak,
            .max = l.scope.names.journal.len,
        },
        .{
            .name = "scope_journal_max (pure)",
            .peak = l.scope.pure_cells.journal_peak,
            .max = l.scope.pure_cells.journal.len,
        },
        .{
            .name = "scope_journal_max (loads)",
            .peak = l.scope.load_cells.journal_peak,
            .max = l.scope.load_cells.journal.len,
        },
        .{
            .name = "scope_journal_max (consts)",
            .peak = l.scope.const_cells.journal_peak,
            .max = l.scope.const_cells.journal.len,
        },
        stack_usage("scope_journal_max (mats)", &l.scope.mat_entries),
    };
    assert(result.len == 20);
    return result;
}

fn stack_usage(name: []const u8, stack: anytype) Usage {
    assert(stack.peak <= stack.items.len);
    assert(name.len > 0);
    return .{ .name = name, .peak = stack.peak, .max = stack.items.len };
}
