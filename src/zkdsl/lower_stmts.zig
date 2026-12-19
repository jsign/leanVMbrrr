//! Lowering statements: each a frame of the lowering's machine. A block of statements is a frame
//! that runs them in order, `if` and `unroll` frames that run blocks, and `for` the frame that
//! turns a loop into a tail-recursive helper function.
//!
//! Upstream: `stmt`, `lower_if`, `lower_assert_ne`, `lower_assert_lt`, `range_check`,
//! `lower_for`, `settle_loop_captures` and `free_cell` of `crates/zkdsl_compiler/src/lower.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const lower = @import("lower.zig");
const scope_file = @import("scope.zig");
const walks_file = @import("walks.zig");
const subst_file = @import("subst.zig");
const eval_file = @import("lower_eval.zig");
const frames = @import("lower_frames.zig");
const hoist = @import("hoist.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const ExprId = ast.ExprId;
const StmtId = ast.StmtId;
const Sym = ast.Sym;
const List = ast.List;
const Off = ir.Off;
const Known = eval_file.Known;

/// Run a list of statements in order. Upstream: the loops over `body` in `branch`, the folded
/// `if`, `try_inline` and `lower_func`.
pub const Block = struct { list: List, index: u32 = 0 };

pub fn block_step(l: *Lowerer, f: *Block) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (f.index == f.list.len) return frames.finish(l);
    const id = l.list(f.list)[f.index];
    f.index += 1;
    return frames.push(l, .{ .stmt = .{ .id = id } });
}

/// One statement. Upstream: `stmt`.
pub const Stmt = struct {
    id: StmtId,
    state: enum {
        start,
        list_element,
        let_bound,
        tuple,
        eq_a,
        eq_b,
        print,
        store_value,
        store_addr,
        call_if_a,
        call_if_b,
    } = .start,
    tail: bool = false,
    known: Known = .{},
    base: Off = 0,
    index: u32 = 0,
    la: Off = 0,
};

pub fn stmt_step(l: *Lowerer, f: *Stmt) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const kind = l.context.nodes.stmt(f.id).kind;
    switch (f.state) {
        .start => return stmt_start(l, f),
        .list_element => {
            const let = kind.let;
            const elements = l.list(l.expr(let.value).list_lit);
            f.index += 1;
            if (f.index < elements.len) {
                return frames.push(
                    l,
                    .{ .expr_into = .{ .e = elements[f.index], .dst = f.base + f.index } },
                );
            }
            try l.rebind(
                let.name,
                .{ .stack = .{ .base = f.base, .size = @intCast(elements.len) } },
            );
            return frames.finish(l);
        },
        .let_bound => {
            const let = kind.let;
            try l.rebind(let.name, l.r_binding);
            // The integer reading rides beside whichever value binding was chosen.
            if (f.known.int) |k| try l.set_int(let.name, k);
            return frames.finish(l);
        },
        .tuple => {
            const names = l.list(kind.let_tuple.names);
            const bound = l.bindings.items[l.r_list.start..][0..l.r_list.len];
            for (names, 0..) |name, index| {
                if (index >= bound.len) break;
                try l.rebind(name, bound[index]);
            }
            l.bindings.truncate(l.r_list.start);
            return frames.finish(l);
        },
        else => return stmt_resume(l, f, kind),
    }
}

fn stmt_resume(l: *Lowerer, f: *Stmt, kind: ast.StmtKind) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .eq_a => {
            f.la = l.r_off;
            f.state = .eq_b;
            return frames.push(l, .{ .expr = .{ .e = kind.assert_eq.b } });
        },
        .eq_b => {
            try l.copy(f.la, l.r_off);
            return frames.finish(l);
        },
        .print => {
            try l.pending.push(
                .{ .resolved = .{ .print = .{ .label = kind.print.label, .cell = l.r_off } } },
            );
            try l.anchor();
            return frames.finish(l);
        },
        .store_value => {
            f.la = l.r_off;
            f.state = .store_addr;
            return frames.push(
                l,
                .{ .heap_addr = .{ .arr = kind.store.arr, .idx = kind.store.idx, .span = 1 } },
            );
        },
        .store_addr => {
            try l.deref(l.r_pair.ptr, l.r_pair.o2, f.la, .cell);
            return frames.finish(l);
        },
        .call_if_a => {
            f.la = l.r_off;
            f.state = .call_if_b;
            return frames.push(l, .{ .expr = .{ .e = kind.call_if_ne.rhs } });
        },
        .call_if_b => {
            const x = try l.pure(.xor, f.la, l.r_off);
            const c = kind.call_if_ne;
            return frames.replace(l, .{ .lower_call = .{
                .callee = c.callee,
                .args = c.args,
                .cond = x,
                .dsts = List.empty,
                .tail = f.tail,
            } });
        },
        else => unreachable,
    }
}

fn stmt_start(l: *Lowerer, f: *Stmt) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const stmt = l.context.nodes.stmt(f.id);
    // A chained `match`, entered from the arms of the one before, starts where its chain does.
    if (l.path == hoist.root_node and l.chain_in == null) {
        l.stmt_start = .{ .instruction = l.here(), .hint = l.pending.count };
    }
    f.tail = l.tail_call;
    l.tail_call = false;
    l.cur_line = stmt.line;
    l.let_name = if (stmt.kind == .let) stmt.kind.let.name else null;
    switch (stmt.kind) {
        .let => |let| return let_start(l, f, let.name, let.value),
        .let_tuple => |tuple| {
            f.state = .tuple;
            const n_ret = tuple.names.len;
            return frames.push(
                l,
                .{ .call = .{ .callee = tuple.callee, .args = tuple.args, .n_ret = n_ret } },
            );
        },
        .assert_eq => |pair| {
            f.state = .eq_a;
            return frames.push(l, .{ .expr = .{ .e = pair.a } });
        },
        .let_hint_witness => |h| {
            const dst = try l.fresh();
            const hint: isa.RHint = .{
                .witness_stack = .{ .name = h.stream, .base = dst, .len = 1 },
            };
            try l.pending.push(.{ .resolved = hint });
            try l.rebind(h.name, .{ .scalar = dst });
            return frames.finish(l);
        },
        .print => |p| {
            f.state = .print;
            return frames.push(l, .{ .expr = .{ .e = p.value } });
        },
        .store => |s| {
            // A frame write places the value in the cell; a heap write lowers the value first.
            if (try l.frame_cell(s.arr, s.idx)) |c| {
                if (try eval_file.try_field_const(l, s.value)) |v| {
                    if (v.equal(E.zero)) try l.zero_cells.put(c, {});
                }
                return frames.replace(l, .{ .expr_into = .{ .e = s.value, .dst = c } });
            }
            f.state = .store_value;
            return frames.push(l, .{ .expr = .{ .e = s.value } });
        },
        .call_if_ne => |c| {
            if (c.callee == l.fn_name) try settle_loop_captures(l, c.args);
            f.state = .call_if_a;
            return frames.push(l, .{ .expr = .{ .e = c.lhs } });
        },
        else => return frames.replace(l, stmt_frame(stmt.kind)),
    }
}

/// The frame a statement hands its whole lowering to.
fn stmt_frame(kind: ast.StmtKind) frames.Frame {
    const result: frames.Frame = switch (kind) {
        .assert_ne => |pair| .{ .assert_ne = .{ .a = pair.a, .b = pair.b } },
        .assert_lt => |lt| .{ .assert_lt = .{ .e = lt.value, .bound = lt.bound } },
        .hint_witness => |h| .{ .hint_witness = .{ .dest = h.dest, .name = h.name } },
        .if_ => |i| .{ .if_ = .{
            .lhs = i.lhs,
            .rhs = i.rhs,
            .then = i.then,
            .els = i.els,
            .eq = i.eq,
            .force_const = i.force_const,
        } },
        .match_ => |m| .{ .match_ = .{ .targets = m.targets, .x = m.x, .arms = m.arms } },
        .call => |c| .{ .builtin = .{ .callee = c.callee, .args = c.args } },
        .return_ => |values| .{ .lower_return = .{ .exprs = values } },
        .for_ => |loop| .{ .for_ = .{
            .variable = loop.variable,
            .lo = loop.lo,
            .hi = loop.hi,
            .body = loop.body,
        } },
        .unroll => |u| .{
            .unroll = .{ .variable = u.variable, .lo = u.lo, .hi = u.hi, .body = u.body },
        },
        else => unreachable,
    };
    assert(result != .stmt);
    assert(result != .block);
    return result;
}

fn let_start(l: *Lowerer, f: *Stmt, name: Sym, value: ExprId) Error!void {
    assert(name < l.context.symbols.spans.count);
    assert(value < l.context.nodes.exprs.count);
    switch (l.expr(value)) {
        .stack_buf => |n| {
            const base = try l.alloc_stack(n);
            try l.rebind(name, .{ .stack = .{ .base = base, .size = n } });
            return frames.finish(l);
        },
        .list_lit => |elements| {
            // Elements are lowered before `name` rebinds, so they may read its old binding.
            f.base = try l.alloc_stack(elements.len);
            if (elements.len == 0) {
                try l.rebind(name, .{ .stack = .{ .base = f.base, .size = 0 } });
                return frames.finish(l);
            }
            f.index = 0;
            f.state = .list_element;
            return frames.push(l, .{ .expr_into = .{ .e = l.list(elements)[0], .dst = f.base } });
        },
        .call => |c| if (c.name == l.context.names.addr) {
            const ga = try l.stack_addr(c.args);
            try l.rebind(name, .{ .gaddr = ga });
            return frames.finish(l);
        },
        else => {},
    }
    // `name`'s old binding stays visible while the right side is lowered.
    f.known = try eval_file.eval(l, value);
    f.state = .let_bound;
    return frames.push(l, .{ .let_binding = .{ .e = value, .known = f.known } });
}

/// Before a loop helper's self-call: bind each capture back to the parameter it arrived in, and
/// note one the body rebound. Upstream: `settle_loop_captures`.
fn settle_loop_captures(l: *Lowerer, args: List) Error!void {
    assert(args.start + args.len <= l.context.nodes.items.count);
    const params = l.context.nodes.param_list(l.params);
    const arguments = l.list(args);
    for (params, 0..) |param, index| {
        if (index >= arguments.len) break;
        const arg = l.expr(arguments[index]);
        // The counter is passed on advanced, not by its name.
        if (arg != .variable or arg.variable != param.name) continue;
        const arrived = try frames.param_binding(l, l.params, @intCast(index));
        const kept = if (l.scope.bound(param.name)) |b| switch (arrived) {
            .scalar => |a| b.value == .scalar and b.value.scalar == a,
            .stack => |a| b.value == .stack and
                b.value.stack.base == a.base and b.value.stack.size == a.size,
            else => false,
        } else false;
        if (kept) continue;
        try l.rebound.push(param.name);
        try l.scope.put_name(param.name, .{ .value = arrived, .int = null });
    }
    assert(l.rebound.count <= l.rebound.items.len);
}

/// `if`/`else`. Upstream: `lower_if`.
pub const If = struct {
    lhs: ExprId,
    rhs: ExprId,
    then: List,
    els: List,
    eq: bool,
    force_const: bool,
    state: enum { start, x_a, x_b, x_one, after_a, after_b } = .start,
    la: Off = 0,
    sfp: Off = 0,
    one: Off = 0,
    bset: u32 = 0,
    eset: u32 = 0,
    b_block: List = .{},
    branch: u32 = 0,
};

pub fn if_step(l: *Lowerer, f: *If) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => return if_start(l, f),
        .x_a => {
            f.la = l.r_off;
            f.state = .x_b;
            return frames.push(l, .{ .expr = .{ .e = f.rhs } });
        },
        .x_b => return if_dispatch(l, f, try l.pure(.xor, f.la, l.r_off)),
        .x_one => return if_dispatch(l, f, l.r_off),
        .after_a => {
            if (f.b_block.len == 0) {
                l.patch_local(f.bset, l.here());
                return frames.finish(l);
            }
            try hoist.enter_arm(l, .{ .branch = f.branch, .index = 0 });
            const edest = try l.fresh();
            f.eset = l.here();
            try l.set(edest, .{ .local = 0 });
            try l.emit(.{ .jump = .{ .oc = f.one, .od = edest, .of = f.sfp } });
            hoist.leave_arm(l);
            l.patch_local(f.bset, l.here());
            f.state = .after_b;
            return frames.push_scoped(
                l,
                .{ .branch = f.branch, .index = 1 },
                .{ .block = .{ .list = f.b_block } },
            );
        },
        .after_b => {
            l.patch_local(f.eset, l.here());
            return frames.finish(l);
        },
    }
}

fn if_start(l: *Lowerer, f: *If) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    // A folded condition emits no test and no jump, and its arm's bindings persist.
    const a = try eval_file.eval(l, f.lhs);
    const b = try eval_file.eval(l, f.rhs);
    if (a.int != null and b.int != null) {
        if (!f.force_const) {
            for ([2]ExprId{ f.lhs, f.rhs }, [2]Known{ a, b }) |e, known| {
                const d = known.diverging_readings() orelse continue;
                return l.fail("`{s}` reads as the integer {d} where a condition folds, and as " ++
                    "the field element " ++
                    "0x{x}:0x{x}:0x{x} where a value is wanted, so this branch would be decided " ++
                    "by one reading and " ++
                    "its body run under the other. Write `if const(...)` to decide it " ++
                    "with integer " ++
                    "arithmetic, or spell the operand so the two agree.", .{
                    try l.debug(0, e),
                    d.n,
                    d.f.c2,
                    d.f.c1,
                    d.f.c0,
                });
            }
        }
        const taken = (a.int.? == b.int.?) == f.eq;
        return frames.replace(l, .{ .block = .{ .list = if (taken) f.then else f.els } });
    }
    if (f.force_const) {
        if (a.field != null and b.field != null) {
            const taken = a.field.?.equal(b.field.?) == f.eq;
            return frames.replace(l, .{ .block = .{ .list = if (taken) f.then else f.els } });
        }
        return l.fail("`if const(...)` asks for a compile-time decision, but this condition is " ++
            "not one: both " ++
            "sides must be compile-time constants", .{});
    }
    // `x != 0` needs no XOR: the cell itself is the JUMP's nonzero test.
    if (eval_file.try_lit(l, f.rhs) == @as(?u64, 0)) {
        f.state = .x_one;
        return frames.push(l, .{ .expr = .{ .e = f.lhs } });
    }
    if (eval_file.try_lit(l, f.lhs) == @as(?u64, 0)) {
        f.state = .x_one;
        return frames.push(l, .{ .expr = .{ .e = f.rhs } });
    }
    f.state = .x_a;
    return frames.push(l, .{ .expr = .{ .e = f.lhs } });
}

fn if_dispatch(l: *Lowerer, f: *If, x: Off) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    // Hoisted on purpose: these SETs must dominate the join.
    f.sfp = try l.self_fp();
    f.one = try l.one();
    const a_block = if (f.eq) f.then else f.els;
    f.b_block = if (f.eq) f.els else f.then;
    const bdest = try l.fresh();
    f.bset = l.here();
    try l.set(bdest, .{ .local = 0 });
    try l.emit(.{ .jump = .{ .oc = x, .od = bdest, .of = f.sfp } });
    f.branch = try hoist.new_branch(l, 2);
    f.state = .after_a;
    return frames.push_scoped(
        l,
        .{ .branch = f.branch, .index = 0 },
        .{ .block = .{ .list = a_block } },
    );
}

/// `assert a != b`. Upstream: `lower_assert_ne`.
pub const AssertNe = struct {
    a: ExprId,
    b: ExprId,
    state: enum { start, a, b } = .start,
    la: Off = 0,
};

pub fn assert_ne_step(l: *Lowerer, f: *AssertNe) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {
            const x = l.expr(f.a);
            const y = l.expr(f.b);
            if (x == .lit and y == .lit) {
                if (x.lit.get() == y.lit.get()) {
                    return l.fail(
                        "assert a != b: sides are the compile-time-equal literal {d}",
                        .{x.lit.get()},
                    );
                }
                return frames.finish(l);
            }
            f.state = .a;
            return frames.push(l, .{ .expr = .{ .e = f.a } });
        },
        .a => {
            f.la = l.r_off;
            f.state = .b;
            return frames.push(l, .{ .expr = .{ .e = f.b } });
        },
        .b => {
            const x = try l.pure(.xor, f.la, l.r_off);
            const inv = try l.fresh();
            try l.pending.push(.{ .resolved = .{ .inverse = .{ .value = x, .dst = inv } } });
            const p = try l.fresh();
            try l.emit(.{ .mul = .{ .a = x, .b = inv, .c = p } });
            try l.set_const(p, E.one);
            return frames.finish(l);
        },
    }
}

/// `assert log x < bound`. Upstream: `lower_assert_lt`.
pub const AssertLt = struct {
    e: ExprId,
    bound: ast.Bound,
    state: enum { start, bound_cell } = .start,
};

pub fn assert_lt_step(l: *Lowerer, f: *AssertLt) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (f.state == .bound_cell) {
        const inv = try l.const_cell(E.from_k(K.generator.invert()));
        // Interned: the MUL that first writes `Y * g^-1` pins it.
        const kcell = try l.pure(.mul, l.r_off, inv);
        return frames.replace(l, .{ .range_check = .{ .e = f.e, .kcell = kcell } });
    }
    switch (f.bound) {
        .constant => |k| {
            if (k < 1) return l.fail("range-check bound GEN ** 0 names the empty set", .{});
            if (k > 1 << 30) return l.fail(
                "range-check bound GEN ** {d} exceeds 2^30 (the largest memory size)",
                .{k},
            );
            const kcell = try l.bound_cell(k);
            return frames.replace(l, .{ .range_check = .{ .e = f.e, .kcell = kcell } });
        },
        .runtime => |b| {
            if (try eval_file.try_field_const(l, b) != null) {
                return l.fail("a compile-time range-check bound must be written as `log GEN ** " ++
                    "k` or an integer, " ++
                    "so that its cap applies", .{});
            }
            // A bound `c * g^j`, `j >= 1`, has `c * g^(j-1)` as its target.
            if (try eval_file.gaddr_of(l, b)) |ga| {
                if (ga.base != null and ga.exp >= 1 and ga.run == null) {
                    var lower_ga = ga;
                    lower_ga.exp -= 1;
                    const kcell = try l.materialize(lower_ga);
                    return frames.replace(l, .{ .range_check = .{ .e = f.e, .kcell = kcell } });
                }
            }
            f.state = .bound_cell;
            return frames.push(l, .{ .expr = .{ .e = b } });
        },
    }
}

/// The three instructions of a range check. Upstream: `range_check`.
pub const RangeCheck = struct {
    e: ExprId,
    kcell: Off,
    state: enum { start, x } = .start,
};

pub fn range_check_step(l: *Lowerer, f: *RangeCheck) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (f.state == .start) {
        f.state = .x;
        return frames.push(l, .{ .expr = .{ .e = f.e } });
    }
    const x = l.r_off;
    const y = try l.fresh();
    const t1 = try l.fresh();
    const t2 = try l.fresh();
    try l.deref(x, 0, t1, .cell);
    try l.emit(.{ .solve = .{ .x = y, .b = x, .c = f.kcell } });
    try l.deref(y, 0, t2, .cell);
    return frames.finish(l);
}

/// `for i in unroll(a, b)`: the body once per integer, the counter substituted.
pub const Unroll = struct {
    variable: Sym,
    lo: ExprId,
    hi: ExprId,
    body: List,
    copies: List = .{},
    index: u32 = 0,
    started: bool = false,
};

/// The most statement copies one `unroll` expands to. Upstream: `MAX_UNROLL_COPIES`.
pub const unroll_copies_max = 1 << 20;

pub fn unroll_step(l: *Lowerer, f: *Unroll) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (!f.started) {
        f.started = true;
        const lo = try eval_file.try_const_index(l, f.lo) orelse
            return l.fail(
                "unroll bounds must be compile-time integers, got `{s}`",
                .{try l.debug(0, f.lo)},
            );
        const hi = try eval_file.try_const_index(l, f.hi) orelse
            return l.fail(
                "unroll bounds must be compile-time integers, got `{s}`",
                .{try l.debug(0, f.hi)},
            );
        if (lo > hi) return l.fail("unroll(a, b) needs a <= b, got ({d}, {d})", .{ lo, hi });
        if (hi - lo > unroll_copies_max) {
            return l.fail(
                "unroll expands to at most {d} copies, got {d}",
                .{ unroll_copies_max, hi - lo },
            );
        }
        f.copies = try expand_copies(l, f, lo, hi);
    }
    if (f.index == f.copies.len) return frames.finish(l);
    const copies = l.list(f.copies);
    const id = copies[f.index];
    f.index += 1;
    // Back-to-back dispatches chain: each arm of one enters the next.
    if (f.index < copies.len) try detect_chain(l, id, copies[f.index]);
    return frames.push(l, .{ .stmt = .{ .id = id } });
}

/// Every copy of the body, end to end. Upstream: the `flat_map` of `subst_stmts`.
fn expand_copies(l: *Lowerer, f: *const Unroll, lo: u32, hi: u32) Error!List {
    assert(l.frames.count > 0);
    const count = @as(u64, hi - lo) * f.body.len;
    if (count > unroll_copies_max) return l.context.exhausted.fail("unroll_copies_max");
    const start = l.syms.count;
    defer l.syms.truncate(start);
    var j = lo;
    while (j < hi) : (j += 1) {
        const literal = try l.context.nodes.lit(j);
        const copy = try subst_file.subst_all(
            l.context,
            l.subst,
            f.body,
            &.{.{ .name = f.variable, .to = literal }},
        );
        _ = try l.syms.append_slice(l.list(copy));
    }
    const result = try l.context.nodes.add_list(l.syms.slice(start, l.syms.count - start));
    assert(result.len == count);
    return result;
}

fn detect_chain(l: *Lowerer, id: StmtId, next_id: StmtId) Error!void {
    assert(id < l.context.nodes.stmts.count);
    assert(next_id < l.context.nodes.stmts.count);
    const s = l.context.nodes.stmt(id).kind;
    const next = l.context.nodes.stmt(next_id).kind;
    if (s != .match_ or next != .match_) return;
    if (!l.all_inline(s.match_.arms) or !l.all_inline(next.match_.arms)) return;
    const xo = try free_cell(l, next.match_.x, s.match_.targets) orelse return;
    l.chain_next = .{ .xo = xo, .n = next.match_.arms.len };
}

/// The frame cell `e` names, if reading it emits nothing and names nothing `targets` rebinds.
/// Upstream: `free_cell`.
fn free_cell(l: *Lowerer, e: ExprId, targets: List) Error!?Off {
    assert(e < l.context.nodes.exprs.count);
    assert(targets.start + targets.len <= l.context.nodes.items.count);
    const start = l.syms.count;
    defer l.syms.truncate(start);
    try walks_file.free_vars_expr(l.context, l.walks, e, &l.syms);
    for (l.syms.slice(start, l.syms.count - start)) |name| {
        for (l.list(targets)) |target| {
            const t = l.expr(target);
            if (t == .variable and t.variable == name) return null;
        }
    }
    switch (l.expr(e)) {
        .variable => |name| {
            const b = l.scope.bound(name) orelse return null;
            return if (b.value == .scalar) b.value.scalar else null;
        },
        .index => |pair| {
            const k = try eval_file.try_const_index(l, pair.b);
            const base = l.expr(pair.a);
            if (base != .variable or k == null) return null;
            const run = l.scope.stack(base.variable) orelse return null;
            return if (k.? < run.stack.size) run.stack.base + k.? else null;
        },
        else => return null,
    }
}

/// `for i in mul_range(g^lo, stop)`: a tail-recursive helper. Upstream: `lower_for`.
pub const For = struct {
    variable: Sym,
    lo: u64,
    hi: ast.Bound,
    body: List,
    state: enum { start, entry_bound, called, done } = .start,
    loop_name: Sym = 0,
    captures: List = .{},
    entry_bound: ExprId = 0,
};

pub fn for_step(l: *Lowerer, f: *For) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => return @import("lower_loops.zig").for_start(l, f),
        .entry_bound => return @import("lower_loops.zig").for_enter(l, f),
        .called => {
            l.bindings.truncate(l.r_list.start);
            return frames.finish(l);
        },
        .done => return frames.finish(l),
    }
}
