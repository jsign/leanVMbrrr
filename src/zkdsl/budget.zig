//! The bytes the compiler's storage takes for given limits: every array `Compiler.init` carves,
//! counted with the alignment it may pad to. A test checks that `init` fits in exactly this many
//! bytes, so the count cannot drift from what `init` allocates.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const map_file = @import("map.zig");
const scope_file = @import("scope.zig");
const symbols_file = @import("symbols.zig");
const walks_file = @import("walks.zig");
const subst_file = @import("subst.zig");
const parse_expr_file = @import("parse_expr.zig");
const parser_file = @import("parser.zig");
const lower = @import("lower.zig");
const eval_file = @import("lower_eval.zig");
const frames_file = @import("lower_frames.zig");
const compile_file = @import("compile.zig");
const hoist = @import("hoist.zig");
const opt_file = @import("opt.zig");
const assert = stdx.assert;

pub const Budget = struct {
    bytes: u64 = 0,

    pub fn array(budget: *Budget, comptime T: type, count: u64) void {
        assert(budget.bytes < 1 << 48);
        const before = budget.bytes;
        budget.bytes += count * @sizeOf(T) + @alignOf(T);
        assert(budget.bytes >= before);
    }

    pub fn map(budget: *Budget, comptime Key: type, comptime Value: type, count_max: u32) void {
        assert(budget.bytes < 1 << 48);
        const slots = map_file.Map(Key, Value).slots_for(count_max);
        budget.array(Key, slots);
        budget.array(Value, slots);
        budget.array(bool, slots);
        assert(slots >= 2 * count_max);
    }

    pub const JournaledOptions = struct { count_max: u32, journal_max: u32 };

    pub fn journaled(
        budget: *Budget,
        comptime Key: type,
        comptime Value: type,
        options: JournaledOptions,
    ) void {
        assert(budget.bytes < 1 << 48);
        budget.map(Key, Value, options.count_max);
        budget.array(map_file.Journaled(Key, Value).Undo, options.journal_max);
        assert(options.journal_max > 0);
    }
};

/// The parser's part: nodes, names, the walks and the parser's own stacks.
pub fn parse_bytes(budget: *Budget, limits: anytype) void {
    assert(budget.bytes < 1 << 48);
    budget.array(ast.Expr, limits.exprs_max);
    budget.array(ast.Stmt, limits.stmts_max);
    budget.array(u32, limits.items_max);
    budget.array(ast.Param, limits.params_max);
    budget.array(ast.Shape, limits.shapes_max);
    budget.array(field.E, limits.const_values_max);
    budget.array(u8, limits.name_bytes_max);
    budget.array(symbols_file.Span, limits.names_max);
    budget.array(u32, std.math.ceilPowerOfTwoAssert(u32, limits.names_max * 2));
    budget.array(u32, limits.walk_stack_max);
    budget.array(?u128, limits.walk_stack_max);
    budget.array(walks_file.Task, limits.walk_stack_max);
    budget.array(ast.List, limits.walk_stack_max);
    budget.array([2]ast.ExprId, limits.walk_stack_max);
    budget.map(u64, void, limits.walk_names_max);
    budget.array(subst_file.ListTask, limits.walk_stack_max);
    budget.array(subst_file.ExprFrame, limits.walk_stack_max);
    budget.array(u32, limits.walk_stack_max);
    budget.array(parse_expr_file.Frame, parse_expr_file.expr_depth_max);
    budget.array(parse_expr_file.Span, limits.parse_spans_max);
    budget.array(u8, limits.parse_spans_max);
    budget.array(u32, limits.parse_spans_max);
    budget.array(u8, limits.text_bytes_max);
    budget.array(parser_file.Line, limits.lines_max);
    budget.array(parser_file.Frame, parser_file.block_depth_max);
    budget.array(u32, limits.walk_stack_max);
    budget.array(ast.Func, parser_file.funcs_max);
    budget.array(ast.ConstArray, parser_file.funcs_max);
    budget.array([]const u8, limits.replacements_max);
    budget.map(u64, u32, limits.replacements_max);
}

/// The lowering's part, and the compiled program's.
pub fn lower_bytes(budget: *Budget, limits: anytype) void {
    assert(budget.bytes < 1 << 48);
    inline for (.{ "defs", "queued" }) |_| budget.map(u64, u32, lower.queue_max);
    budget.map(u64, ast.List, lower.queue_max);
    budget.map(u64, lower.LoopBound, lower.queue_max);
    budget.map(u64, u128, limits.heap_sizes_max);
    budget.map(u64, void, limits.scope_entries_max);
    budget.map(u64, u32, @intCast(lower.fold_max + 1));
    budget.array(ast.Func, lower.queue_max);
    budget.array(ir.KVal, limits.jump_slots_max);
    budget.array(lower.SharedTable, limits.jump_slots_max);
    budget.array(ir.LInstr, limits.code_max);
    budget.array(ir.Hint, limits.hints_max);
    budget.array(ir.Hint, limits.lower_scratch_max);
    budget.array(ast.Sym, lower.lower_depth_max);
    budget.array(ast.Sym, limits.lower_scratch_max);
    budget.array(u32, limits.lower_scratch_max);
    budget.array(frames_file.Frame, lower.lower_depth_max);
    budget.array(ir.Off, limits.lower_scratch_max);
    budget.array(scope_file.Binding, limits.lower_scratch_max);
    budget.array(lower.SpongeCell, limits.lower_scratch_max);
    budget.array(ast.Sym, limits.lower_scratch_max);
    budget.array(eval_file.Task, limits.lower_scratch_max);
    budget.array(eval_file.Known, limits.lower_scratch_max);
    hoist_bytes(budget, limits);
    const scope: Budget.JournaledOptions = .{
        .count_max = limits.scope_entries_max,
        .journal_max = limits.scope_journal_max,
    };
    budget.journaled(u64, scope_file.Bound, scope);
    budget.journaled(u128, ir.Off, scope);
    budget.journaled(u64, ir.Off, scope);
    budget.journaled(field.E, ir.Off, scope);
    budget.journaled(u64, u32, scope);
    budget.array(scope_file.MatEntry, limits.scope_journal_max);
    budget.array(isa.Op, limits.program_max);
    budget.array(isa.RHint, limits.hints_max);
    budget.array(u32, @as(u64, limits.program_max) + 1);
    budget.array([]const u8, limits.program_names_max);
    budget.array(u32, limits.arm_sizes_max);
    budget.array(u32, lower.queue_max);
    budget.array(compile_file.Lowered, lower.queue_max);
    opt_bytes(budget, limits);
}

fn opt_bytes(budget: *Budget, limits: anytype) void {
    assert(budget.bytes < 1 << 48);
    budget.array(bool, limits.code_max);
    budget.array(bool, @as(u64, limits.code_max) + 1);
    budget.array(u32, @as(u64, limits.code_max) + 1);
    budget.array(u32, @as(u64, limits.code_max) + 1);
    budget.array(u32, limits.opt_cells_max);
    budget.array(bool, limits.opt_cells_max);
    budget.array(bool, limits.opt_cells_max);
    budget.array(u32, limits.opt_cells_max);
    budget.array(opt_file.RefEntry, 4 * @as(u64, limits.code_max));
    assert(limits.opt_cells_max > 0);
}

/// The reservations' sites and the branches they lie in (`hoist.zig`).
fn hoist_bytes(budget: *Budget, limits: anytype) void {
    assert(budget.bytes < 1 << 48);
    budget.array(hoist.PathNode, limits.branches_max);
    budget.array(u32, limits.code_max);
    budget.array(hoist.Branch, limits.branches_max);
    budget.array(u32, limits.branches_max);
    budget.array(u32, limits.branches_max);
    budget.array(u8, limits.branches_max);
    budget.array(hoist.Reservation, limits.hints_max);
    budget.array(ir.Hint, limits.hints_max);
    budget.map(u64, hoist.Site, limits.hints_max);
    assert(limits.branches_max > 0);
}
