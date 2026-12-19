//! The lowering's machine: the frames, the loop that runs them, and how a frame calls another
//! and returns. A frame's step either finishes it (its result in a register of the lowerer, read
//! by the frame below) or pushes a child and returns, to resume when the child finishes. No step
//! calls another step: the loop in `run` is the only driver, and `frames` the only stack.
//!
//! Upstream: the recursion of `crates/zkdsl_compiler/src/lower.rs` and `lower/*.rs`, as frames.

const std = @import("std");
const stdx = @import("../stdx.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const lower = @import("lower.zig");
const scope_file = @import("scope.zig");
const exprs = @import("lower_exprs.zig");
const stmts = @import("lower_stmts.zig");
const calls = @import("lower_calls.zig");
const builtins = @import("lower_builtins.zig");
const hoist = @import("hoist.zig");
const assert = stdx.assert;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const Off = ir.Off;
const Binding = scope_file.Binding;

pub const Frame = union(enum) {
    stmt: stmts.Stmt,
    block: stmts.Block,
    /// After a scoped child: anchor a pending hint, leave its arm, and revert the scope.
    /// Upstream: `scoped`.
    scoped_end: scope_file.Mark,
    if_: stmts.If,
    unroll: stmts.Unroll,
    for_: stmts.For,
    assert_ne: stmts.AssertNe,
    assert_lt: stmts.AssertLt,
    range_check: stmts.RangeCheck,
    expr: exprs.Expr,
    expr_into: exprs.ExprInto,
    let_binding: exprs.LetBinding,
    pow_expr: exprs.PowExpr,
    heap_addr: exprs.HeapAddr,
    heap_base: exprs.HeapBase,
    array_ptr: exprs.ArrayPtr,
    cell_run: exprs.CellRun,
    call: calls.Call,
    call_into: calls.CallInto,
    try_inline: calls.TryInline,
    lower_call: calls.LowerCall,
    return_into: calls.ReturnInto,
    lower_return: calls.LowerReturn,
    match_: calls.Match,
    dispatched_call: calls.DispatchedCall,
    builtin: builtins.Builtin,
    keccak: builtins.Keccak,
    keccak_cells: builtins.KeccakCells,
    keccak_row: builtins.KeccakRow,
    value_slot: builtins.ValueSlot,
    sponge_cells: builtins.SpongeCells,
    state_run: builtins.StateRun,
    keccak_out: builtins.KeccakOutFrame,
    bits_dest: builtins.BitsDest,
    hint_witness: builtins.HintWitness,
};

/// Run `initial` and everything it pushes to completion.
pub fn run(l: *Lowerer, initial: Frame) Error!void {
    assert(l.code.count >= l.code_start);
    const base = l.frames.count;
    try l.frames.push(initial);
    while (l.frames.count > base) {
        const frame = l.frames.top();
        try step(l, frame);
    }
    assert(l.frames.count == base);
}

fn step(l: *Lowerer, frame: *Frame) Error!void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    switch (frame.*) {
        .stmt => |*f| try stmts.stmt_step(l, f),
        .block => |*f| try stmts.block_step(l, f),
        .scoped_end => |mark| {
            // A hint pending at the end of a branch must not attach past the join.
            if (l.pending.count > 0) try l.anchor();
            hoist.leave_arm(l);
            l.scope.restore(mark);
            finish(l);
        },
        .if_ => |*f| try stmts.if_step(l, f),
        .unroll => |*f| try stmts.unroll_step(l, f),
        .for_ => |*f| try stmts.for_step(l, f),
        .assert_ne => |*f| try stmts.assert_ne_step(l, f),
        .assert_lt => |*f| try stmts.assert_lt_step(l, f),
        .range_check => |*f| try stmts.range_check_step(l, f),
        .expr => |*f| try exprs.expr_step(l, f),
        .expr_into => |*f| try exprs.expr_into_step(l, f),
        .let_binding => |*f| try exprs.let_binding_step(l, f),
        .pow_expr => |*f| try exprs.pow_expr_step(l, f),
        .heap_addr => |*f| try exprs.heap_addr_step(l, f),
        .heap_base => |*f| try exprs.heap_base_step(l, f),
        .array_ptr => |*f| try exprs.array_ptr_step(l, f),
        .cell_run => |*f| try exprs.cell_run_step(l, f),
        else => try step_calls(l, frame),
    }
}

fn step_calls(l: *Lowerer, frame: *Frame) Error!void {
    assert(l.code.count >= l.code_start);
    switch (frame.*) {
        .call => |*f| try calls.call_step(l, f),
        .call_into => |*f| try calls.call_into_step(l, f),
        .try_inline => |*f| try calls.try_inline_step(l, f),
        .lower_call => |*f| try calls.lower_call_step(l, f),
        .return_into => |*f| try calls.return_into_step(l, f),
        .lower_return => |*f| try calls.lower_return_step(l, f),
        .match_ => |*f| try calls.match_step(l, f),
        .dispatched_call => |*f| try calls.dispatched_call_step(l, f),
        .builtin => |*f| try builtins.builtin_step(l, f),
        .keccak => |*f| try builtins.keccak_step(l, f),
        .keccak_cells => |*f| try builtins.keccak_cells_step(l, f),
        .keccak_row => |*f| try builtins.keccak_row_step(l, f),
        .value_slot => |*f| try builtins.value_slot_step(l, f),
        .sponge_cells => |*f| try builtins.sponge_cells_step(l, f),
        .state_run => |*f| try builtins.state_run_step(l, f),
        .keccak_out => |*f| try builtins.keccak_out_step(l, f),
        .bits_dest => |*f| try builtins.bits_dest_step(l, f),
        .hint_witness => |*f| try builtins.hint_witness_step(l, f),
        else => unreachable,
    }
    assert(l.frames.count <= l.frames.items.len);
}

/// Call `child`: the current frame resumes when it finishes.
pub fn push(l: *Lowerer, child: Frame) Error!void {
    assert(l.code.count >= l.code_start);
    const before = l.frames.count;
    try l.frames.push(child);
    assert(l.frames.count == before + 1);
}

/// An arm of a branch: upstream's `(branch, arm)`.
pub const Arm = struct { branch: u32, index: u32 };

/// Call `child` in an arm of a branch, with a branch-local scope. Upstream: `scoped`.
pub fn push_scoped(l: *Lowerer, arm: Arm, child: Frame) Error!void {
    assert(l.code.count >= l.code_start);
    try l.frames.push(.{ .scoped_end = l.scope.mark() });
    try hoist.enter_arm(l, .{ .branch = arm.branch, .index = arm.index });
    try l.frames.push(child);
    assert(l.frames.count >= 2);
}

/// The current frame becomes `next`: a tail call.
pub fn replace(l: *Lowerer, next: Frame) Error!void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count > 0);
    l.frames.top().* = next;
}

pub fn finish(l: *Lowerer) void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count > 0);
    _ = l.frames.pop();
}

pub fn ret_off(l: *Lowerer, o: Off) Error!void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    l.r_off = o;
    finish(l);
}

pub fn ret_binding(l: *Lowerer, b: Binding) Error!void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    l.r_binding = b;
    finish(l);
}

pub fn ret_pair(l: *Lowerer, pair: Lowerer.Pair) Error!void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    l.r_pair = pair;
    finish(l);
}

pub fn ret_run(l: *Lowerer, run_value: ir.CellRun) Error!void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    l.r_run = run_value;
    finish(l);
}

pub fn ret_list(l: *Lowerer, list: ast.List) Error!void {
    assert(list.start + list.len <= l.context.nodes.items.count);
    assert(l.code.count >= l.code_start);
    l.r_list = list;
    finish(l);
}

/// What parameter `i` is bound to on entry. Upstream: `param_binding`.
pub fn param_binding(l: *Lowerer, params: ast.List, i: u32) Error!Binding {
    assert(l.code.count >= l.code_start);
    const list = l.context.nodes.param_list(params);
    assert(i < list.len);
    const off = try param_offset(l, list, i);
    return switch (list[i].shape) {
        .stack_buf => |n| .{ .stack = .{ .base = off, .size = n } },
        .scalar => .{ .scalar = off },
    };
}

/// `Abi::arg` over parameters: two return cells, then the earlier parameters' cells.
pub fn param_offset(l: *Lowerer, params: []const ast.Param, i: u32) Error!Off {
    assert(l.code.count >= l.code_start);
    var width: u64 = 0;
    for (params[0..i]) |param| width += param.shape.cells();
    assert(i <= params.len);
    return lower.Abi.fit(l.context, 2 + width);
}

/// `Abi::arg_cells` over parameters.
pub fn param_cells(l: *Lowerer, params: []const ast.Param) Error!u32 {
    assert(l.code.count >= l.code_start);
    var width: u64 = 0;
    for (params) |param| width += param.shape.cells();
    assert(width <= @as(u64, params.len) << 32);
    return lower.Abi.fit(l.context, width);
}

/// Queue a function to lower. Upstream: `queue.push`.
pub fn queue_push(l: *Lowerer, func: ast.Func) Error!void {
    assert(l.code.count >= l.code_start);
    const index = l.queue.count;
    try l.queue.push(func);
    try l.queued.put(func.name, index);
    assert(l.queued.get(func.name).? == index);
}
