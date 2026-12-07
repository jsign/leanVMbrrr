//! `targets = match(log(x), ...)`: a dispatch through a jump table in `main`'s frame. When every
//! arm calls one function with the same runtime arguments, the call is fused: one callee frame,
//! the table holding the callees' entries. Otherwise each arm is lowered in place, and the table
//! holds the arms' first instructions; back-to-back matches of an `unroll` chain, each arm of one
//! ending in the next one's dispatch.
//!
//! Upstream: `lower_match`, `lower_match_dispatch` of `crates/zkdsl_compiler/src/lower.rs` and
//! `lower_dispatched_call` of `lower/call.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const lower = @import("lower.zig");
const walks_file = @import("walks.zig");
const frames = @import("lower_frames.zig");
const calls = @import("lower_calls.zig");
const builtins = @import("lower_builtins.zig");
const hoist = @import("hoist.zig");
const assert = stdx.assert;
const E = field.E;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const Abi = lower.Abi;
const ExprId = ast.ExprId;
const Sym = ast.Sym;
const List = ast.List;
const Off = ir.Off;

pub const Match = struct {
    targets: List,
    x: ExprId,
    arms: List,
    state: enum { start, x, arm } = .start,
    saved_next: ?lower.ChainNext = null,
    saved_in: ?lower.ChainIn = null,
    entered: bool = false,
    before: u32 = 0,
    xo: Off = 0,
    rcells: List = .{},
    next: ?lower.ChainNext = null,
    sfp: Off = 0,
    one: Off = 0,
    join: Off = 0,
    jset: u32 = 0,
    first: u32 = 0,
    next_first: ?u32 = null,
    /// The cell every arm's jump into the next match's dispatch goes through: one arm runs, so
    /// it is written once.
    next_entry: ?Off = null,
    branch: u32 = 0,
    arms_base: Off = 0,
    arms_end: Off = 0,
    j: u32 = 0,
};

pub fn match_step(l: *Lowerer, f: *Match) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => return match_start(l, f),
        .x => {
            f.xo = l.r_off;
            return match_targets(l, f);
        },
        .arm => {
            try hoist.enter_arm(l, .{ .branch = f.branch, .index = f.j });
            if (f.next != null and f.next_first != null) {
                try l.table_jump_via(f.next_entry.?, .{
                    .xo = f.next.?.xo,
                    .first = f.next_first.?,
                    .one = f.one,
                    .of = f.sfp,
                });
            } else if (f.j + 1 != f.arms.len) {
                try l.emit(.{ .jump = .{ .oc = f.one, .od = f.join, .of = f.sfp } });
            }
            hoist.leave_arm(l);
            f.arms_end = @max(f.arms_end, l.next);
            // The next arm may reuse these cells for something other than a `HeapBuf`.
            l.heap_sizes.retain(f.arms_base, keep_below);
            f.j += 1;
            return match_arm(l, f);
        },
    }
}

fn keep_below(arms_base: Off, key: u64, _: u128) bool {
    assert(key <= std.math.maxInt(u32));
    assert(arms_base <= std.math.maxInt(u32));
    return key < arms_base;
}

fn match_start(l: *Lowerer, f: *Match) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    for (l.list(f.arms)) |arm| {
        const node = l.expr(arm);
        if (node != .call) continue;
        const def = l.def_of(node.call.name) orelse continue;
        if (def.inline_) continue;
        for (l.context.nodes.shape_list(def.return_shapes)) |shape| {
            if (shape == .stack_buf) {
                return l.fail(
                    "a normal function's StackBuf return cannot cross a match join; bind it " ++
                        "with `let`",
                    .{},
                );
            }
        }
    }
    if (try fused(l, f)) return;
    // A chained match is entered from the previous one's arms: nothing may be emitted above them.
    f.saved_next = l.chain_next;
    f.saved_in = l.chain_in;
    l.chain_next = null;
    l.chain_in = null;
    f.entered = f.saved_in != null;
    f.before = l.here();
    if (f.entered) return match_targets(l, f);
    f.state = .x;
    return frames.push(l, .{ .expr = .{ .e = f.x } });
}

/// Fuse the arms into one dispatched call when every arm calls a function with the same
/// runtime arguments: true when it did.
fn fused(l: *Lowerer, f: *Match) Error!bool {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    for (l.list(f.arms)) |arm| {
        const node = l.expr(arm);
        if (node != .call) return false;
        const def = l.def_of(node.call.name) orelse return false;
        if (def.inline_) return false;
    }
    // Specialize every arm, in order: each queues its specialization.
    const start = l.syms.count;
    defer l.syms.truncate(start);
    for (l.list(f.arms)) |arm| {
        const call = l.expr(arm).call;
        const specialized = try calls.specialize(l, call.name, call.args);
        _ = try l.syms.append_slice(
            &.{ specialized.callee, specialized.args.start, specialized.args.len },
        );
    }
    const entries = l.syms.slice(start, l.syms.count - start);
    const rt0: List = .{ .start = entries[1], .len = entries[2] };
    var index: u32 = 3;
    while (index < entries.len) : (index += 3) {
        const rt: List = .{ .start = entries[index + 1], .len = entries[index + 2] };
        if (!try lists_equal(l, rt, rt0)) return false;
    }
    const callees_start = l.offs.count;
    defer l.offs.truncate(callees_start);
    index = 0;
    while (index < entries.len) : (index += 3) try l.offs.push(entries[index]);
    const callees = try l.context.nodes.add_list(
        l.offs.slice(callees_start, l.offs.count - callees_start),
    );
    try frames.replace(
        l,
        .{
            .dispatched_call = .{
                .targets = f.targets,
                .x = f.x,
                .callees = callees,
                .rt_args = rt0,
            },
        },
    );
    return true;
}

fn lists_equal(l: *Lowerer, a: List, b: List) Error!bool {
    assert(l.code.count >= l.code_start);
    if (a.len != b.len) return false;
    for (l.list(a), l.list(b)) |x, y| {
        if (!try walks_file.expr_equal(l.context, l.walks, x, y)) return false;
    }
    assert(a.len == b.len);
    return true;
}

fn match_targets(l: *Lowerer, f: *Match) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    f.rcells = try calls.ret_targets(l, f.targets);
    // `@inline` arms are mostly hash walks: the padding run and a two-to-one hash's closing lane
    // are set once above the dispatch.
    if (!f.entered and l.all_inline(f.arms)) {
        _ = try builtins.keccak_pad_run(l);
        _ = try l.const_cell(builtins.two_to_one_close);
    }
    if (f.entered and l.here() != f.before) return l.context.fail(
        "a chained match emitted code above its arms",
        .{},
    );
    l.chain_next = f.saved_next;
    l.chain_in = f.saved_in;
    f.branch = try hoist.new_branch(l, f.arms.len);
    return match_dispatch(l, f);
}

/// The dispatch: read slot `x` of the match's table and jump there. Upstream:
/// `lower_match_dispatch`.
fn match_dispatch(l: *Lowerer, f: *Match) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    f.next = l.chain_next;
    const entered = l.chain_in;
    l.chain_next = null;
    l.chain_in = null;
    const before = l.here();
    // Hoisted on purpose: these SETs must dominate the join.
    f.sfp = try l.self_fp();
    f.one = try l.one();
    const n = f.arms.len;
    if (entered) |chain| {
        f.join = chain.join;
        f.jset = chain.jset;
        f.first = chain.first;
    } else {
        f.join = try l.fresh();
        f.jset = l.here();
        try l.set(f.join, .{ .local = 0 });
        f.first = l.slots.count;
        for (0..n) |_| try l.slots.push(.{ .at = .{ .name = l.fn_name, .index = 0 } });
        try l.table_jump(f.xo, f.first, f.one, f.sfp);
    }
    if (entered != null and l.here() != before) return l.context.fail(
        "a chained match emitted code above its arms",
        .{},
    );
    f.next_first = null;
    if (f.next) |next| {
        f.next_first = l.slots.count;
        for (0..next.n) |_| try l.slots.push(.{ .at = .{ .name = l.fn_name, .index = 0 } });
    }
    f.next_entry = if (f.next != null) try l.fresh() else null;
    // One arm runs, so the arms allocate their locals over the same cells.
    f.arms_base = l.next;
    f.arms_end = f.arms_base;
    f.j = 0;
    return match_arm(l, f);
}

fn match_arm(l: *Lowerer, f: *Match) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (f.j == f.arms.len) {
        l.next = f.arms_end;
        if (f.next_first) |first| {
            l.chain_in = .{ .first = first, .join = f.join, .jset = f.jset };
        } else {
            l.patch_local(f.jset, l.here());
        }
        try calls.bind_targets(l, f.targets, f.rcells);
        l.offs.truncate(f.rcells.start);
        return frames.finish(l);
    }
    l.next = f.arms_base;
    l.slots.items[f.first + f.j] = .{ .at = .{ .name = l.fn_name, .index = l.here() } };
    const arm = l.list(f.arms)[f.j];
    f.state = .arm;
    const scoped: frames.Arm = .{ .branch = f.branch, .index = f.j };
    if (f.rcells.len == 1) {
        return frames.push_scoped(
            l,
            scoped,
            .{ .expr_into = .{ .e = arm, .dst = l.offs.items[f.rcells.start] } },
        );
    }
    const node = l.expr(arm);
    if (node != .call) return l.fail(
        "a multi-target match arm must be a function call, got `{s}`",
        .{try l.debug(0, arm)},
    );
    return frames.push_scoped(
        l,
        scoped,
        .{ .call_into = .{ .callee = node.call.name, .args = node.call.args, .dsts = f.rcells } },
    );
}

/// A fused dispatch: one callee frame, the table of the callees' entries. Upstream:
/// `lower_dispatched_call`.
pub const DispatchedCall = struct {
    targets: List,
    x: ExprId,
    /// The callees, a list of symbols.
    callees: List,
    rt_args: List,
    state: enum { start, x, arg } = .start,
    rcells: List = .{},
    xo: Off = 0,
    index: u32 = 0,
};

pub fn dispatched_call_step(l: *Lowerer, f: *DispatchedCall) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {
            try dispatched_checks(l, f);
            f.rcells = try calls.ret_targets(l, f.targets);
            f.index = 0;
            // The selector runs first, as in an unfused match.
            f.state = .x;
            return frames.push(l, .{ .expr = .{ .e = f.x } });
        },
        .x => f.xo = l.r_off,
        .arg => {
            try l.offs.push(l.r_off);
            f.index += 1;
        },
    }
    if (f.index < f.rt_args.len) {
        f.state = .arg;
        return frames.push(l, .{ .expr = .{ .e = l.list(f.rt_args)[f.index] } });
    }
    return dispatched_emit(l, f, f.xo);
}

fn param_shapes_equal(l: *Lowerer, a: *const ast.Func, b: *const ast.Func) bool {
    assert(l.code.count >= l.code_start);
    const pa = l.context.nodes.param_list(a.params);
    const pb = l.context.nodes.param_list(b.params);
    if (pa.len != pb.len) return false;
    for (pa, pb) |x, y| {
        if (!x.shape.equal(y.shape)) return false;
    }
    assert(pa.len == pb.len);
    return true;
}

fn dispatched_checks(l: *Lowerer, f: *DispatchedCall) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const callees = l.list(f.callees);
    const shared: ?*const ast.Func = for (callees) |c| {
        if (l.callee_def(c)) |def| break def;
    } else null;
    if (shared) |s| {
        for (callees) |c| {
            const def = l.callee_def(c) orelse continue;
            if (!param_shapes_equal(l, def, s)) {
                return l.fail(
                    "`{s}` does not take the same parameter shapes as the other arms of this " ++
                        "dispatch",
                    .{l.text(c)},
                );
            }
        }
        for (l.context.nodes.param_list(s.params), 0..) |param, i| {
            if (param.shape == .scalar) continue;
            return l.fail("a `match` arm cannot pass a `StackBuf` parameter (parameter {d} of " ++
                "`{s}`): the fused " ++
                "dispatch writes one cell per argument. Give the arms `Const` arguments so each " ++
                "specializes " ++
                "into its own call instead of fusing", .{
                i,
                if (callees.len > 0) l.text(callees[0]) else "?",
            });
        }
    }
    for (callees) |callee| {
        const def = l.callee_def(callee) orelse continue;
        const want = def.params.len;
        if (want != f.rt_args.len) {
            const plural = if (want == 1) "argument" else "arguments";
            return l.fail(
                "`{s}` takes {d} {s}, dispatched call passes {d}",
                .{ l.text(callee), want, plural, f.rt_args.len },
            );
        }
        const shapes = l.context.nodes.shape_list(def.return_shapes);
        if (shapes.len != f.targets.len) {
            return l.fail(
                "`{s}` returns {d} values, dispatched call binds {d}",
                .{ l.text(callee), shapes.len, f.targets.len },
            );
        }
        for (shapes) |shape| {
            if (shape != .scalar) return l.fail(
                "`{s}`: a multi-cell StackBuf return cannot cross a dispatched join",
                .{l.text(callee)},
            );
        }
    }
}

fn dispatched_emit(l: *Lowerer, f: *DispatchedCall, xo: Off) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const one = try l.one();
    const nfp = try l.fresh();
    try hoist.reserve(l, .{ .alloc_arm = .{ .ptr = nfp, .sel = xo, .callees = f.callees } });
    const args_start = f.rcells.start + f.rcells.len;
    for (l.offs.slice(args_start, f.rt_args.len), 0..) |ao, i| {
        try l.deref(nfp, try Abi.arg_scalar(l.context, @intCast(i)), ao, .cell);
    }
    try l.deref(nfp, Abi.ret_fp, 0, .fp);
    const join_cell = try l.fresh();
    const join_set = l.here();
    try l.set(join_cell, .{ .local = 0 });
    try l.deref(nfp, Abi.ret_pc, join_cell, .cell);
    const first = try shared_table(l, f.callees);
    try l.table_jump(xo, first, one, nfp);
    // Join: read the return values, written by whichever callee ran.
    l.patch_local(join_set, l.here());
    for (l.offs.slice(f.rcells.start, f.rcells.len), 0..) |r, i| {
        try l.deref(nfp, try Abi.ret(l.context, f.rt_args.len, @intCast(i)), r, .cell);
    }
    try calls.bind_targets(l, f.targets, f.rcells);
    l.offs.truncate(f.rcells.start);
    return frames.finish(l);
}

/// The table of `callees`' entries, shared by every call to the same ones.
fn shared_table(l: *Lowerer, callees: List) Error!u32 {
    assert(callees.start + callees.len <= l.context.nodes.items.count);
    const names = l.list(callees);
    for (l.shared.used()) |table| {
        if (std.mem.eql(u32, l.list(table.callees), names)) return table.first;
    }
    for (names) |c| try l.slots.push(.{ .entry = c });
    const first = l.slots.count - callees.len;
    try l.shared.push(.{ .callees = callees, .first = first });
    assert(first + callees.len == l.slots.count);
    return first;
}
