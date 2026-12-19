//! Lowering: each function's statements to `LInstr`s with frame offsets, jump targets backpatched.
//!
//! Upstream lowers by recursion: a statement lowers its expressions, an expression its operands,
//! a call its arguments, and an `@inline` callee's statements lower inside the caller's
//! expression. Here every such step is a frame on one explicit stack (`frames`, at most
//! `lower_depth_max`), each a small state machine that pushes its child and resumes when the
//! child finishes, its result in a register. The frames run in upstream's order, so cells are
//! allocated, instructions emitted and helpers named in upstream's order.
//!
//! This file holds the lowering's state and the steps that emit without lowering anything else
//! (upstream's helpers: `fresh`, `emit`, `pure`, `const_cell`, `self_fp`, `materialize`, ...).
//!
//! Upstream: `crates/zkdsl_compiler/src/lower.rs` (`FnLower` and its helpers).

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const fold = @import("fold.zig");
const map_file = @import("map.zig");
const scope_file = @import("scope.zig");
const walks_file = @import("walks.zig");
const subst_file = @import("subst.zig");
const context_file = @import("context.zig");
const parse_expr_file = @import("parse_expr.zig");
const eval_file = @import("lower_eval.zig");
const frames_file = @import("lower_frames.zig");
const hoist = @import("hoist.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Context = context_file.Context;
pub const Error = context_file.Error;
const ExprId = ast.ExprId;
const StmtId = ast.StmtId;
const Sym = ast.Sym;
const List = ast.List;
const Off = ir.Off;
const Binding = scope_file.Binding;
const GAddr = scope_file.GAddr;
const PureOp = scope_file.PureOp;

/// The deepest the lowering nests: statements in blocks, expressions in operands, calls in
/// arguments, `@inline` bodies in their callers.
pub const lower_depth_max = 1024;

/// Cap on a `beta`-folded exponent, inclusive. Upstream: `FOLD_MAX`.
pub const fold_max: u128 = 1 << 16;

/// The most functions one compile queues: upstream refuses a specialization past 10,000.
pub const queue_max = 16384;

/// A loop helper whose run of frames is reserved whole: its first counter exponent, and its
/// last when constant.
pub const LoopBound = struct { lo: u64, hi: ?u64 };

/// The next `match` of a chain. Upstream: `ChainNext`.
pub const ChainNext = struct { xo: Off, n: u32 };
/// What a chained `match` inherits. Upstream: `ChainIn`.
pub const ChainIn = struct { first: u32, join: Off, jset: u32 };

/// Each dispatched call's callees share one table. Upstream: `JumpTables::shared`, an entry.
pub const SharedTable = struct { callees: List, first: u32 };

/// Where a `keccak` writes. Upstream: `KeccakOut`.
pub const KeccakOut = struct {
    run: Off,
    cells: u32,
    heap: ?struct { ptr: Off, lo: u32 },
};

/// One message cell of a `keccak` block. Upstream: `SpongeCell`.
pub const SpongeCell = union(enum) { zero, constant: E, cell: Off };

/// The sizes of the lowering's storage.
pub const Limits = struct {
    code_max: u32,
    hints_max: u32,
    scope_entries_max: u32,
    scope_journal_max: u32,
    heap_sizes_max: u32,
    slots_max: u32,
    scratch_max: u32,
    branches_max: u32,
};

pub const Lowerer = struct {
    context: *Context,
    walks: *walks_file.Walks,
    subst: *subst_file.Subst,

    // The whole compile's state.
    /// The program's functions by name: their index in `funcs`.
    defs: map_file.Map(u64, u32),
    funcs: []const ast.Func,
    /// Constant arrays by name: their values.
    const_arrays: map_file.Map(u64, List),
    /// The functions to lower, `main` first: the program's, then loop helpers and
    /// specializations as lowering queues them. Upstream: `queue`.
    queue: ast.Stack(ast.Func),
    /// Queued names: their index in `queue`.
    queued: map_file.Map(u64, u32),
    loop_bounds: map_file.Map(u64, LoopBound),
    loop_counter: u32,
    /// The jump tables' slots, and the shared ones. Upstream: `JumpTables`.
    slots: ast.Stack(ir.KVal),
    shared: ast.Stack(SharedTable),
    /// Every function's lowered code, end to end, and the hints it carries.
    code: ast.Stack(ir.LInstr),
    hints: ast.Stack(ir.Hint),
    /// `g^k` for `k <= fold_max`, to `k`. Upstream: `small_gpow`'s search, as a table.
    small_gpows: map_file.Map(u64, u32),

    // The function being lowered. Upstream: `FnLower`.
    scope: scope_file.Scope,
    next: Off,
    arg_cells: u32,
    return_shapes: List,
    is_main: bool,
    fn_name: Sym,
    params: List,
    /// The index in `code` of the function's first instruction.
    code_start: u32,
    heap_sizes: map_file.Map(u64, u128),
    /// Frame cells a literal-zero store wrote (`sb[k] = 0`). Upstream: `zero_cells`.
    zero_cells: map_file.Map(u64, void),
    cur_line: u32,
    pending: ast.Stack(ir.Hint),
    chain_next: ?ChainNext,
    chain_in: ?ChainIn,
    inline_calls: ast.Stack(Sym),
    tail_call: bool,
    rebound: ast.Stack(Sym),

    // Where the function's reservations sit, for `hoist`. Upstream: `reservations`, `let_name`,
    // `path`, `code_path`, `branches`, `stmt_start` and `returns` of `FnLower`.
    /// The arm holding the code being emitted, a node of `paths`: the root outside every branch.
    path: u32,
    /// The arms this function entered, the root first.
    paths: ast.Stack(hoist.PathNode),
    /// The arm of each instruction of this function, by its index from `code_start`.
    code_paths: ast.Stack(u32),
    branches: ast.Stack(hoist.Branch),
    arm_nodes: ast.Stack(u32),
    /// Where the statement being lowered at depth `0` starts, or the chain of `match`es it ends.
    stmt_start: hoist.Position,
    /// The index of each `return` jump.
    returns: ast.Stack(u32),
    /// Copies into the next loop frame: their target offsets wait past this frame's end.
    next_frame_copies: ast.Stack(u32),
    /// An `addr()` names a frame cell by its offset, so the frame keeps its layout.
    addr_taken: bool,
    keep: u32,
    rets_start: u32,
    rets_end: u32,
    /// The name the statement being lowered binds, for a `HeapBuf`'s diagnostics.
    let_name: ?Sym,
    /// Where each frame and `HeapBuf` reservation sits, by pointer cell.
    reservations: map_file.Map(u64, hoist.Site),
    hoist_sites: ast.Stack(hoist.Reservation),
    hoist_hints: ast.Stack(ir.Hint),
    hoist_flags: ast.Stack(u8),

    // The machine: frames, the registers a finished frame leaves its result in, and the scratch
    // lists frames build (each frame's lists sit above its parent's).
    frames: ast.Stack(frames_file.Frame),
    r_off: Off,
    r_binding: Binding,
    r_pair: Pair,
    r_run: ir.CellRun,
    r_bool: bool,
    r_opt: ?Off,
    r_out: KeccakOut,
    r_bits: isa.BitsDest,
    /// A finished frame's list result: its first entry in the scratch stack its kind uses.
    r_list: List,
    offs: ast.Stack(Off),
    bindings: ast.Stack(Binding),
    cells: ast.Stack(SpongeCell),
    syms: ast.Stack(Sym),
    eval: eval_file.Stacks,
    debug_buffers: [2][2048]u8,

    pub const Pair = struct { ptr: Off, o2: u32 };

    pub fn init(
        target: *Lowerer,
        allocator: std.mem.Allocator,
        options: struct {
            context: *Context,
            walks: *walks_file.Walks,
            subst: *subst_file.Subst,
            limits: Limits,
        },
    ) error{OutOfMemory}!void {
        const limits = options.limits;
        const exhausted = &options.context.exhausted;
        target.context = options.context;
        target.walks = options.walks;
        target.subst = options.subst;
        try init_maps(target, allocator, limits, exhausted);
        try stack(&target.queue, allocator, queue_max, "queue_max", exhausted);
        try stack(&target.slots, allocator, limits.slots_max, "jump_slots_max", exhausted);
        try stack(&target.shared, allocator, limits.slots_max, "jump_slots_max", exhausted);
        try stack(&target.code, allocator, limits.code_max, "code_max", exhausted);
        try stack(&target.hints, allocator, limits.hints_max, "hints_max", exhausted);
        try stack(&target.pending, allocator, limits.scratch_max, "lower_scratch_max", exhausted);
        try stack(&target.inline_calls, allocator, lower_depth_max, "lower_depth_max", exhausted);
        try stack(&target.rebound, allocator, limits.scratch_max, "lower_scratch_max", exhausted);
        try stack(
            &target.next_frame_copies,
            allocator,
            limits.scratch_max,
            "lower_scratch_max",
            exhausted,
        );
        try init_hoist(target, allocator, limits, exhausted);
        try stack(&target.frames, allocator, lower_depth_max, "lower_depth_max", exhausted);
        try stack(&target.offs, allocator, limits.scratch_max, "lower_scratch_max", exhausted);
        try stack(&target.bindings, allocator, limits.scratch_max, "lower_scratch_max", exhausted);
        try stack(&target.cells, allocator, limits.scratch_max, "lower_scratch_max", exhausted);
        try stack(&target.syms, allocator, limits.scratch_max, "lower_scratch_max", exhausted);
        try target.eval.init(allocator, limits.scratch_max, exhausted);
        try target.scope.init(allocator, .{
            .entries_max = limits.scope_entries_max,
            .journal_max = limits.scope_journal_max,
        }, exhausted);
        try init_small_gpows(target);
        target.code_start = 0;
        target.next = 0;
        target.loop_counter = 0;
        target.chain_next = null;
        target.chain_in = null;
        target.tail_call = false;
        target.addr_taken = false;
        target.keep = 0;
        target.rets_start = 0;
        target.rets_end = 0;
        target.cur_line = 0;
        assert(target.frames.count == 0);
        assert(target.code.count == 0);
    }

    fn init_maps(
        target: *Lowerer,
        allocator: std.mem.Allocator,
        limits: Limits,
        exhausted: *map_file.Exhausted,
    ) error{OutOfMemory}!void {
        try target.defs.init(
            allocator,
            .{ .count_max = queue_max, .limit = "funcs_max", .exhausted = exhausted },
        );
        try target.const_arrays.init(
            allocator,
            .{ .count_max = queue_max, .limit = "const_arrays_max", .exhausted = exhausted },
        );
        try target.queued.init(
            allocator,
            .{ .count_max = queue_max, .limit = "queue_max", .exhausted = exhausted },
        );
        try target.loop_bounds.init(
            allocator,
            .{ .count_max = queue_max, .limit = "queue_max", .exhausted = exhausted },
        );
        try target.heap_sizes.init(
            allocator,
            .{
                .count_max = limits.heap_sizes_max,
                .limit = "heap_sizes_max",
                .exhausted = exhausted,
            },
        );
        try target.zero_cells.init(
            allocator,
            .{
                .count_max = limits.scope_entries_max,
                .limit = "scope_cells_max",
                .exhausted = exhausted,
            },
        );
        try target.small_gpows.init(
            allocator,
            .{ .count_max = @intCast(fold_max + 1), .limit = "fold_max", .exhausted = exhausted },
        );
        assert(target.defs.count == 0);
        assert(target.queued.count == 0);
    }

    fn init_hoist(
        target: *Lowerer,
        allocator: std.mem.Allocator,
        limits: Limits,
        exhausted: *map_file.Exhausted,
    ) error{OutOfMemory}!void {
        const branches_max = limits.branches_max;
        try stack(&target.paths, allocator, branches_max, "branches_max", exhausted);
        try stack(&target.code_paths, allocator, limits.code_max, "code_max", exhausted);
        try stack(&target.branches, allocator, branches_max, "branches_max", exhausted);
        try stack(&target.arm_nodes, allocator, branches_max, "branches_max", exhausted);
        try stack(&target.returns, allocator, branches_max, "branches_max", exhausted);
        try stack(&target.hoist_flags, allocator, branches_max, "branches_max", exhausted);
        try stack(&target.hoist_sites, allocator, limits.hints_max, "hints_max", exhausted);
        try stack(&target.hoist_hints, allocator, limits.hints_max, "hints_max", exhausted);
        try target.reservations.init(
            allocator,
            .{ .count_max = limits.hints_max, .limit = "hints_max", .exhausted = exhausted },
        );
        target.path = hoist.root_node;
        target.stmt_start = .{ .instruction = 0, .hint = 0 };
        target.let_name = null;
        assert(target.paths.count == 0);
        assert(target.reservations.count == 0);
    }

    /// Forget the branches and reservations of the function lowered before: the root arm only.
    pub fn hoist_reset(l: *Lowerer) Error!void {
        l.paths.truncate(0);
        try l.paths.push(.{ .parent = hoist.root_node, .branch = 0, .arm = 0, .depth = 0 });
        l.path = hoist.root_node;
        l.code_paths.truncate(0);
        l.branches.truncate(0);
        l.arm_nodes.truncate(0);
        l.returns.truncate(0);
        l.reservations.clear();
        l.stmt_start = .{ .instruction = 0, .hint = 0 };
        l.let_name = null;
        assert(l.paths.count == 1);
        assert(l.code_paths.count == 0);
    }

    fn init_small_gpows(target: *Lowerer) error{OutOfMemory}!void {
        var power = K.one;
        var k: u32 = 0;
        while (k <= fold_max) : (k += 1) {
            // `g` has order 2^64 - 1, so the first 2^16 + 1 powers are distinct.
            target.small_gpows.put(power.word, k) catch return error.OutOfMemory;
            power = power.multiply(K.generator);
        }
        assert(target.small_gpows.count == fold_max + 1);
        assert(target.small_gpows.get(2).? == 1);
    }

    fn stack(
        target: anytype,
        allocator: std.mem.Allocator,
        count_max: u32,
        limit: []const u8,
        exhausted: *map_file.Exhausted,
    ) error{OutOfMemory}!void {
        try target.init(
            allocator,
            .{ .count_max = count_max, .limit = limit, .exhausted = exhausted },
        );
        assert(target.count == 0);
        assert(target.items.len == count_max);
    }

    // Diagnostics.

    /// Fail with a diagnostic naming the line and the function being lowered, and the inline
    /// chain. Upstream: `FnLower::fail`.
    pub fn fail(l: *Lowerer, comptime format: []const u8, arguments: anytype) Error {
        assert(l.code.count >= l.code_start);
        const context = l.context;
        var writer: std.Io.Writer = .fixed(&context.message);
        const name = context.text(l.fn_name);
        const main = l.fn_name == context.names.main;
        if (l.cur_line == 0) {
            if (!main) writer.print("in {s}: ", .{name}) catch {};
        } else if (main) {
            writer.print("line {d}: ", .{l.cur_line}) catch {};
        } else {
            writer.print("line {d} in {s}: ", .{ l.cur_line, name }) catch {};
        }
        writer.print(format, arguments) catch {};
        if (l.inline_calls.count > 0) {
            writer.writeAll(" (inlined through ") catch {};
            for (l.inline_calls.used(), 0..) |callee, index| {
                if (index > 0) writer.writeAll(" -> ") catch {};
                writer.writeAll(context.text(callee)) catch {};
            }
            writer.writeAll(")") catch {};
        }
        context.message_len = @intCast(writer.end);
        assert(context.message_len <= context_file.message_bytes_max);
        return error.Failed;
    }

    /// The Debug text of `id`, into buffer `which` (a message quotes at most two).
    pub fn debug(l: *Lowerer, which: u1, id: ExprId) Error![]const u8 {
        assert(id < l.context.nodes.exprs.count);
        const result = try fold.debug_text(l.context, &l.debug_buffers[which], id);
        assert(result.len <= l.debug_buffers[which].len);
        return result;
    }

    pub fn text(l: *const Lowerer, sym: Sym) []const u8 {
        assert(sym < l.context.symbols.spans.count);
        assert(l.code.count >= l.code_start);
        return l.context.text(sym);
    }

    pub fn expr(l: *const Lowerer, id: ExprId) ast.Expr {
        assert(id < l.context.nodes.exprs.count);
        assert(l.code.count >= l.code_start);
        return l.context.nodes.expr(id);
    }

    pub fn list(l: *const Lowerer, run: List) []const u32 {
        assert(run.start + run.len <= l.context.nodes.items.count);
        assert(l.code.count >= l.code_start);
        return l.context.nodes.list(run);
    }

    // Cells and instructions.

    pub fn fresh(l: *Lowerer) Error!Off {
        assert(l.code.count >= l.code_start);
        assert(l.frames.count <= lower_depth_max);
        return l.alloc_stack(1);
    }

    /// `n` consecutive fresh frame cells. Upstream: `alloc_stack`.
    pub fn alloc_stack(l: *Lowerer, n: u32) Error!Off {
        const base = l.next;
        l.next = std.math.add(
            u32,
            base,
            n,
        ) catch return l.fail("the frame outgrows 2^32 cells", .{});
        assert(l.next >= base);
        assert(l.next - base == n);
        return base;
    }

    pub fn emit(l: *Lowerer, op: ir.LOp) Error!void {
        const start = l.hints.count;
        _ = try l.hints.append_slice(l.pending.used());
        const count = l.pending.count;
        l.pending.truncate(0);
        try l.code.push(
            .{ .op = op, .line = l.cur_line, .hints_start = start, .hints_count = count },
        );
        try l.code_paths.push(l.path);
        assert(l.code_paths.count == l.here());
        assert(l.pending.count == 0);
        assert(l.code.count > l.code_start);
    }

    /// The index of the next instruction in this function. Upstream: `self.code.len()`.
    pub fn here(l: *const Lowerer) u32 {
        assert(l.code.count >= l.code_start);
        assert(l.code.count <= l.code.items.len);
        return l.code.count - l.code_start;
    }

    pub fn set(l: *Lowerer, o: Off, k: ir.KVal) Error!void {
        assert(l.code.count >= l.code_start);
        try l.emit(.{ .set = .{ .o = o, .k = k } });
        assert(l.code.count > 0);
    }

    pub fn set_const(l: *Lowerer, o: Off, value: E) Error!void {
        assert(l.code.count >= l.code_start);
        try l.set(o, .{ .constant = value });
        assert(l.code.count > 0);
    }

    pub fn deref(l: *Lowerer, o1: Off, o2: u32, o3: Off, mode: isa.DerefMode) Error!void {
        assert(l.code.count >= l.code_start);
        try l.emit(.{ .deref = .{ .o1 = o1, .o2 = o2, .o3 = o3, .mode = mode } });
        if (mode == .cell) {
            const key = scope_file.Scope.load_key(o1, o2);
            if (l.scope.load_cells.get(key) == null) try l.scope.load_cells.put(key, o3);
        }
        assert(l.code.count > 0);
    }

    /// A no-op to hang a pending hint on. Upstream: `anchor`.
    pub fn anchor(l: *Lowerer) Error!void {
        assert(l.code.count >= l.code_start);
        const o = try l.fresh();
        try l.set_const(o, E.zero);
        assert(l.pending.count == 0);
    }

    /// The cell holding `a op b`, computed once per scope. Upstream: `pure`.
    pub fn pure(l: *Lowerer, op: PureOp, a: Off, b: Off) Error!Off {
        assert(l.code.count >= l.code_start);
        if (op == .mul) {
            if (l.scope.const_cells.get(scope_file.Scope.const_key(E.one))) |one_cell| {
                if (a == one_cell) return b;
                if (b == one_cell) return a;
            }
        }
        const key = scope_file.Scope.pure_key(op, a, b);
        if (l.scope.pure_cells.get(key)) |o| return o;
        const o = try l.fresh();
        const operands: isa.Op.Ternary = .{ .a = a, .b = b, .c = o };
        try l.emit(switch (op) {
            .xor => .{ .xor = operands },
            .mul => .{ .mul = operands },
        });
        try l.scope.pure_cells.put(key, o);
        assert(l.scope.pure_cells.get(key).? == o);
        return o;
    }

    /// A cell holding `value`, shared within the scope. Upstream: `const_cell`.
    pub fn const_cell(l: *Lowerer, value: E) Error!Off {
        assert(l.code.count >= l.code_start);
        const key = scope_file.Scope.const_key(value);
        if (l.scope.const_cells.get(key)) |o| return o;
        const o = try l.fresh();
        try l.set_const(o, value);
        try l.scope.const_cells.put(key, o);
        assert(l.scope.const_cells.get(key).? == o);
        return o;
    }

    pub fn one(l: *Lowerer) Error!Off {
        assert(l.code.count >= l.code_start);
        assert(l.frames.count <= lower_depth_max);
        return l.const_cell(E.one);
    }

    pub fn zero(l: *Lowerer) Error!Off {
        assert(l.code.count >= l.code_start);
        assert(l.frames.count <= lower_depth_max);
        return l.const_cell(E.zero);
    }

    /// Cell `off` of the next loop frame `= src`, `one` holding 1. Upstream: `copy_next_frame`.
    pub fn copy_next_frame(
        l: *Lowerer,
        options: struct { src: Off, one: Off, off: Off },
    ) Error!void {
        assert(l.code.count >= l.code_start);
        try l.next_frame_copies.push(l.here());
        try l.emit(.{ .copy = .{ .src = options.src, .one = options.one, .dst = options.off } });
        assert(l.next_frame_copies.count > 0);
    }

    /// `dst = src`: multiply by one. Upstream: `copy`.
    pub fn copy(l: *Lowerer, src: Off, dst: Off) Error!void {
        assert(l.code.count >= l.code_start);
        const o = try l.one();
        try l.emit(.{ .copy = .{ .src = src, .one = o, .dst = dst } });
        assert(l.code.count > 0);
    }

    /// Jump to the halt sentinel with `fp = g^0`. Upstream: `halt`.
    pub fn halt(l: *Lowerer) Error!void {
        assert(l.code.count >= l.code_start);
        const o = try l.one();
        const dest = try l.fresh();
        try l.set(dest, .end_sentinel);
        try l.emit(.{ .jump = .{ .oc = o, .od = dest, .of = o } });
        assert(l.is_main);
    }

    /// A cell holding this function's own `fp`. Upstream: `self_fp`.
    pub fn self_fp(l: *Lowerer) Error!Off {
        assert(l.code.count >= l.code_start);
        if (l.is_main) return l.one();
        if (l.scope.self_fp_off) |o| return o;
        // The ISA has no fp-read, so a `DEREF`-fp writes `fp` through a hinted address, that of
        // the cell itself, and a `DEREF`-cell reads it back through the same address into the
        // cell, which pins the cell to `fp` whatever address the hint gave.
        const q = try l.fresh();
        const o = try l.fresh();
        try l.pending.push(.{ .resolved = .{ .cell_address = .{ .ptr = q, .cell = o } } });
        try l.deref(q, 0, 0, .fp);
        try l.deref(q, 0, o, .cell);
        l.scope.self_fp_off = o;
        assert(o == q + 1);
        return o;
    }

    /// Point the `KVal::Local` of the `SET` at `set_index` at instruction `target`.
    pub fn patch_local(l: *Lowerer, set_index: u32, target: u32) void {
        const instruction = &l.code.items[l.code_start + set_index];
        assert(instruction.op == .set);
        assert(instruction.op.set.k == .local);
        instruction.op.set.k = .{ .local = target };
    }

    /// The cell holding `g^(k-1)`. Upstream: `bound_cell`.
    pub fn bound_cell(l: *Lowerer, k: u64) Error!Off {
        assert(l.code.count >= l.code_start);
        assert(k >= 1);
        return l.const_cell(E.from_k(parse_expr_file.k_pow(K.generator, k - 1)));
    }

    /// Jump through slot `x` of the table at `first`. Upstream: `table_jump`.
    pub fn table_jump(l: *Lowerer, xo: Off, first: u32, one_cell: Off, of: Off) Error!void {
        assert(l.code.count >= l.code_start);
        const entry = try l.fresh();
        return l.table_jump_via(entry, .{ .xo = xo, .first = first, .one = one_cell, .of = of });
    }

    /// `table_jump` through the given `entry` cell. Upstream: `table_jump_via`.
    pub fn table_jump_via(l: *Lowerer, entry: Off, jump: struct {
        xo: Off,
        first: u32,
        one: Off,
        of: Off,
    }) Error!void {
        assert(l.code.count >= l.code_start);
        const xo = jump.xo;
        const first = jump.first;
        const one_cell = jump.one;
        const of = jump.of;
        try l.emit(.{ .slot = .{ .x = xo, .first = first, .dst = entry } });
        try l.emit(.{ .jump = .{ .oc = one_cell, .od = entry, .of = of } });
        assert(first < l.slots.count or l.slots.count == 0);
    }

    // Names.

    /// A constant array's name is reserved. Upstream: `check_not_reserved`.
    pub fn check_not_reserved(l: *Lowerer, name: Sym) Error!void {
        assert(l.code.count >= l.code_start);
        if (l.const_arrays.contains(name)) {
            return l.fail("`{s}` is a top-level constant array, so the name is reserved: rename " ++
                "the local or parameter (zkDSL.md \u{a7}Global constants)", .{l.text(name)});
        }
        assert(name < l.context.symbols.spans.count);
    }

    /// Replace the binding, clearing its integer reading. Upstream: `rebind`.
    pub fn rebind(l: *Lowerer, name: Sym, b: Binding) Error!void {
        assert(name < l.context.symbols.spans.count);
        try l.check_not_reserved(name);
        try l.scope.put_name(name, .{ .value = b, .int = null });
        assert(l.scope.bound(name).?.int == null);
    }

    /// Upstream: `Scope::set_int`.
    pub fn set_int(l: *Lowerer, name: Sym, k: u128) Error!void {
        assert(name < l.context.symbols.spans.count);
        var b = l.scope.bound(name) orelse return;
        b.int = k;
        try l.scope.put_name(name, b);
        assert(l.scope.int(name).? == k);
    }

    /// If `e` names a `StackBuf` variable, its run. Upstream: `stack_of`.
    pub fn stack_of(l: *const Lowerer, e: ExprId) ?struct { base: Off, size: u32 } {
        assert(e < l.context.nodes.exprs.count);
        const node = l.expr(e);
        if (node != .variable) return null;
        const b = l.scope.stack(node.variable) orelse return null;
        assert(b == .stack);
        return .{ .base = b.stack.base, .size = b.stack.size };
    }

    /// A read of a name nothing binds. Upstream: `unbound`.
    pub fn unbound(l: *Lowerer, v: Sym) Error {
        assert(v < l.context.symbols.spans.count);
        assert(l.code.count >= l.code_start);
        const name = l.text(v);
        if (std.mem.startsWith(u8, l.text(l.fn_name), "__loop")) {
            return l.fail("unbound variable `{s}` in a `for` loop body. If `{s}` names a value " ++
                "from " ++
                "outside the loop that this body also assigns to, the loop cannot carry it: the " ++
                "helper threads its captures in, not out. Assign to a new name inside the body, " ++
                "or carry state through a `HeapBuf`.", .{ name, name });
        }
        return l.fail("unbound variable `{s}`", .{name});
    }

    /// Upstream: `check_bound`.
    pub fn check_bound(l: *Lowerer, e: ExprId) Error!void {
        assert(e < l.context.nodes.exprs.count);
        assert(l.code.count >= l.code_start);
        const node = l.expr(e);
        if (node != .variable) return;
        if (l.scope.bound(node.variable) == null and !l.const_arrays.contains(node.variable)) {
            return l.unbound(node.variable);
        }
    }

    /// The function `callee` names: the program's first, then the queue's. Upstream: `callee_def`.
    pub fn callee_def(l: *const Lowerer, callee: Sym) ?*const ast.Func {
        assert(callee < l.context.symbols.spans.count);
        if (l.defs.get(callee)) |index| return &l.funcs[index];
        const index = l.queued.get(callee) orelse return null;
        assert(index < l.queue.count);
        return &l.queue.items[index];
    }

    pub fn def_of(l: *const Lowerer, callee: Sym) ?*const ast.Func {
        assert(callee < l.context.symbols.spans.count);
        const index = l.defs.get(callee) orelse return null;
        assert(index < l.funcs.len);
        return &l.funcs[index];
    }

    /// Whether `e` is a call of an `@inline` function.
    pub fn is_inline_call(l: *const Lowerer, e: ExprId) bool {
        assert(e < l.context.nodes.exprs.count);
        assert(l.code.count >= l.code_start);
        const node = l.expr(e);
        if (node != .call) return false;
        const def = l.def_of(node.call.name) orelse return false;
        return def.inline_;
    }

    /// Whether every arm is an `@inline` call. Upstream: `all_inline`.
    pub fn all_inline(l: *const Lowerer, arms: List) bool {
        assert(arms.start + arms.len <= l.context.nodes.items.count);
        for (l.list(arms)) |arm| {
            if (!l.is_inline_call(arm)) return false;
        }
        assert(arms.len < 1 << 31);
        return true;
    }

    // Addresses.

    /// Realize a `GAddr` into a cell. Upstream: `materialize`.
    pub fn materialize(l: *Lowerer, ga: GAddr) Error!Off {
        assert(l.code.count >= l.code_start);
        const base = ga.base orelse return l.const_cell(gpow_e(ga.exp));
        if (ga.exp == 0) return base;
        var cursor = l.scope.first_mat(base);
        while (cursor) |index| : (cursor = l.scope.next_mat(index)) {
            const entry = l.scope.mat(index);
            if (entry.exp == ga.exp) return entry.cell;
        }
        // Step from the nearest materialized step below whose distance is a constant already
        // set, unless `g^exp` itself is set; failing that, the direct product.
        var source: Off = base;
        var source_exp: u128 = 0;
        if (!l.has_const(gpow_e(ga.exp))) {
            var best: ?u128 = null;
            cursor = l.scope.first_mat(base);
            while (cursor) |index| : (cursor = l.scope.next_mat(index)) {
                const entry = l.scope.mat(index);
                if (entry.exp >= ga.exp or !l.has_const(gpow_e(ga.exp - entry.exp))) continue;
                if (best != null and entry.exp <= best.?) continue;
                best = entry.exp;
                source = entry.cell;
                source_exp = entry.exp;
            }
        }
        const k = try l.const_cell(gpow_e(ga.exp - source_exp));
        const o = try l.pure(.mul, source, k);
        try l.scope.push_mat(base, ga.exp, o);
        assert(source_exp < ga.exp);
        return o;
    }

    fn has_const(l: *const Lowerer, value: E) bool {
        assert(l.code.count >= l.code_start);
        assert(l.frames.count <= lower_depth_max);
        return l.scope.const_cells.get(scope_file.Scope.const_key(value)) != null;
    }

    /// The one cell holding a value bound as `b`. Upstream: `binding_cell`.
    pub fn binding_cell(l: *Lowerer, b: Binding) Error!Off {
        assert(l.code.count >= l.code_start);
        assert(l.frames.count <= lower_depth_max);
        return switch (b) {
            .scalar => |o| o,
            .gaddr => |ga| l.materialize(ga),
            .fconst => |c| l.const_cell(c),
            .stack => |s| if (s.size == 1) s.base else l.fail("a multi-cell StackBuf return " ++
                "needs a " ++
                "`let` binding, not a match join or an expression use", .{}),
        };
    }

    /// `addr(sb)`. Upstream: `stack_addr`.
    pub fn stack_addr(l: *Lowerer, args: List) Error!GAddr {
        assert(args.start + args.len <= l.context.nodes.items.count);
        assert(l.code.count >= l.code_start);
        if (args.len != 1) return l.fail("addr(buf) takes one StackBuf", .{});
        const arg = l.list(args)[0];
        try l.check_bound(arg);
        const run = l.stack_of(arg) orelse
            return l.fail(
                "addr() names a frame run, so it takes a StackBuf, got `{s}`",
                .{try l.debug(0, arg)},
            );
        const fp = try l.self_fp();
        l.addr_taken = true;
        return .{ .base = fp, .exp = run.base, .run = .{ .start = run.base, .len = run.size } };
    }

    /// The frame cell `arr[idx]` names, bounds-checked, or null for a heap access.
    /// Upstream: `frame_cell`.
    pub fn frame_cell(l: *Lowerer, arr: ExprId, idx: ExprId) Error!?Off {
        assert(arr < l.context.nodes.exprs.count);
        const run = l.stack_of(arr) orelse return null;
        const k = try eval_file.const_index(l, idx);
        if (k >= run.size) return l.fail(
            "index {d} out of bounds (StackBuf size {d})",
            .{ k, run.size },
        );
        assert(k < run.size);
        return run.base + k;
    }

    /// What `e` aliases with no instruction. Upstream: `alias_of`.
    pub fn alias_of(l: *Lowerer, e: ExprId) Error!?Binding {
        assert(e < l.context.nodes.exprs.count);
        assert(l.code.count >= l.code_start);
        if (l.stack_of(e)) |run| return .{ .stack = .{ .base = run.base, .size = run.size } };
        const known = try eval_file.eval(l, e);
        const ga = known.addr orelse return null;
        return .{ .gaddr = ga };
    }
};

/// `g^k` as a word.
pub fn gpow_e(k: u128) E {
    assert(K.generator.word == 2);
    assert(@sizeOf(E) == 24);
    return E.from_k(parse_expr_file.k_pow(K.generator, k));
}

/// The word whose bits are `n`'s. Upstream: `word`.
pub fn word(n: u128) E {
    assert(@sizeOf(E) == 24);
    const result: E = .{ .c0 = @truncate(n), .c1 = @truncate(n >> 64), .c2 = 0 };
    assert(@as(u128, result.c1) << 64 | result.c0 == n);
    return result;
}

/// The integer a word's bits spell, or null when `c2` is nonzero. Upstream: `int`.
pub fn int_of(value: E) ?u128 {
    assert(@sizeOf(E) == 24);
    if (value.c2 != 0) return null;
    const result = @as(u128, value.c1) << 64 | value.c0;
    assert(word(result).equal(value));
    return result;
}

/// The frame layout every call agrees on. Upstream: `Abi`.
pub const Abi = struct {
    pub const ret_pc: Off = 0;
    pub const ret_fp: Off = 1;

    /// An offset or width that fits, `maxInt` refused too. Upstream: `Abi::fit`.
    pub fn fit(context: *Context, cells: u64) Error!Off {
        assert(context.message_len <= context.message.len);
        assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
        if (cells < std.math.maxInt(u32)) return @intCast(cells);
        return context.fail("a call's arguments and returns outgrow 2^32 frame cells", .{});
    }

    pub fn width(shapes: []const ast.Shape) u64 {
        assert(shapes.len < 1 << 32);
        var total: u64 = 0;
        for (shapes) |shape| total += shape.cells();
        assert(total <= @as(u64, shapes.len) << 32);
        return total;
    }

    pub fn arg(context: *Context, shapes: []const ast.Shape, i: u32) Error!Off {
        assert(context.message_len <= context.message.len);
        assert(i <= shapes.len);
        return fit(context, 2 + width(shapes[0..i]));
    }

    /// `Abi::arg` over `count` scalar parameters.
    pub fn arg_scalar(context: *Context, i: u32) Error!Off {
        assert(context.message_len <= context.message.len);
        assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
        return fit(context, 2 + @as(u64, i));
    }

    pub fn arg_cells(context: *Context, shapes: []const ast.Shape) Error!u32 {
        assert(context.message_len <= context.message.len);
        assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
        return fit(context, width(shapes));
    }

    pub fn ret(context: *Context, arg_cell_count: u32, i: u32) Error!Off {
        assert(context.message_len <= context.message.len);
        assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
        return fit(context, 2 + @as(u64, arg_cell_count) + i);
    }

    pub fn end(context: *Context, arg_cell_count: u32, ret_cells: u32) Error!Off {
        assert(context.message_len <= context.message.len);
        assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
        return ret(context, arg_cell_count, ret_cells);
    }
};
