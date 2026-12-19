//! Compiling an `Ast`: lower `main` and then every function the queue holds, loop helpers and
//! specializations included; lay the jump tables out at pc 0; assign entry addresses; resolve
//! every instruction and hint; pad to a power of two with the halt sentinel in the last slot.
//!
//! Upstream: `compile` and `resolve` of `crates/zkdsl_compiler/src/lib.rs`, and `lower_func` of
//! `lower.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const lower = @import("lower.zig");
const walks_file = @import("walks.zig");
const frames = @import("lower_frames.zig");
const parse_expr_file = @import("parse_expr.zig");
const hoist = @import("hoist.zig");
const opt_file = @import("opt.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const Abi = lower.Abi;
const Sym = ast.Sym;
const List = ast.List;
const Off = ir.Off;

/// One lowered function. Upstream: `Lowered`.
pub const Lowered = struct {
    name: Sym,
    code_start: u32,
    code_len: u32,
    frame_size: u32,
    keep: u32,
    rets_start: u32,
    rets_end: u32,
    fixed: bool,

    pub fn caller_writes(low: *const Lowered, x: Off) bool {
        assert(low.rets_start <= low.rets_end);
        assert(low.rets_end <= low.keep);
        return x < low.keep and !(x >= low.rets_start and x < low.rets_end);
    }
};

/// Where the compiled program lands, sized by the caller.
pub const Output = struct {
    ops: []isa.Op,
    hints: []isa.RHint,
    hint_starts: []u32,
    names: [][]const u8,
    /// The frame sizes of the `alloc_arm` hints' arms.
    arm_sizes: []u32,
    lowered: ast.Stack(Lowered),
    /// Each lowered function's entry pc, by its index in `lowered`.
    entries: []u32,
    opt: opt_file.Scratch,
};

/// Compile `program` into `output`. Upstream: `compile`.
pub fn compile(l: *Lowerer, output: *Output, program: ast.Ast) Error!isa.CompiledProgram {
    // A compile that failed may have left its frames and lists.
    const stacks = .{
        "frames",  "offs",         "bindings",          "cells", "syms", "pending",
        "rebound", "inline_calls", "next_frame_copies",
    };
    inline for (stacks) |name| {
        @field(l, name).truncate(0);
    }
    l.code_start = 0;
    l.code.truncate(0);
    assert(l.frames.count == 0);
    assert(output.lowered.items.len == lower.queue_max);
    try setup(l, output, program);
    try opt_file.optimize(l, output);
    const main = &output.lowered.items[0];
    // The tables sit past `main`'s own cells; one `SET` per slot writes them at pc 0.
    const tables_base = main.frame_size;
    const table_code = l.slots.count;
    if (table_code > 0) main.frame_size += table_code;
    // Entry program counters.
    var pc: u32 = table_code;
    for (output.lowered.used(), 0..) |lowered, index| {
        output.entries[index] = pc;
        pc += lowered.code_len;
    }
    const total = pc;
    // The sentinel needs a slot of its own past all real code.
    const bytecode_size = std.math.ceilPowerOfTwo(u64, @as(u64, total) + 1) catch unreachable;
    if (bytecode_size > output.ops.len) return l.context.exhausted.fail("code_max");
    const sentinel: u32 = @intCast(bytecode_size - 1);
    var assembler: Assembler = .{
        .l = l,
        .output = output,
        .sentinel = sentinel,
        .tables_base = tables_base,
    };
    output.hint_starts[0] = 0;
    try assembler.tables(main.frame_size);
    for (output.lowered.used(), 0..) |lowered, index| try assembler.function(
        lowered,
        output.entries[index],
    );
    assert(assembler.pc == total);
    for (output.ops[total..bytecode_size]) |*op| op.* = .{ .set = .{ .o = 0, .k = E.zero } };
    const padding_starts = output.hint_starts[total + 1 .. bytecode_size + 1];
    for (padding_starts) |*start| start.* = assembler.hints_count;
    return .{
        .prog = output.ops[0..@intCast(bytecode_size)],
        .main_frame = main.frame_size,
        .hints = output.hints[0..assembler.hints_count],
        .hint_starts = output.hint_starts[0..@intCast(bytecode_size + 1)],
        .names = output.names[0..assembler.names_count],
    };
}

/// Check `main`, seed the queue and the name tables, and lower every queued function.
fn setup(l: *Lowerer, output: *Output, program: ast.Ast) Error!void {
    const names = l.context.names;
    var main_index: ?u32 = null;
    for (program.funcs, 0..) |func, index| {
        if (func.name == names.main) {
            main_index = @intCast(index);
            break;
        }
    }
    const main = program.funcs[
        main_index orelse return l.context.fail(
            "program needs a `main`",
            .{},
        )
    ];
    if (main.params.len > 0) return l.context.fail(
        "`main` takes no parameters: it has no caller, so nothing writes them",
        .{},
    );
    if (main.inline_) return l.context.fail("main cannot be `@inline`", .{});
    l.funcs = program.funcs;
    l.defs.clear();
    l.const_arrays.clear();
    l.queued.clear();
    l.loop_bounds.clear();
    l.queue.truncate(0);
    l.slots.truncate(0);
    l.shared.truncate(0);
    l.code.truncate(0);
    l.code_start = 0;
    l.hints.truncate(0);
    l.loop_counter = 0;
    output.lowered.truncate(0);
    try frames.queue_push(l, main);
    for (program.funcs, 0..) |func, index| {
        try l.defs.put(func.name, @intCast(index));
        if (func.name != names.main) try frames.queue_push(l, func);
    }
    for (program.const_arrays) |array| try l.const_arrays.put(array.name, array.values);
    var index: u32 = 0;
    while (index < l.queue.count) : (index += 1) {
        const func = l.queue.items[index];
        // A template is lowered per specialization, an `@inline` function at its call sites.
        if (l.context.nodes.has_const_params(&func) or func.inline_) continue;
        try output.lowered.push(try lower_func(l, func));
    }
    assert(output.lowered.count > 0);
    assert(output.lowered.items[0].name == names.main);
}

/// Lower one function. A pass that finds a loop helper's capture rebound in its own body is
/// abandoned, and the function lowered again with that capture unbound. Upstream: `lower_func`.
fn lower_func(l: *Lowerer, func: ast.Func) Error!Lowered {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    const own_start = l.syms.count;
    defer l.syms.truncate(own_start);
    for (0..queue_passes_max) |_| {
        const queued = l.queue.count;
        const slots = l.slots.count;
        const code_start = l.code.count;
        const hints_start = l.hints.count;
        try begin_function(l, func, own_start);
        try lower_body(l, func);
        // A next-frame copy's target sits past this frame's end.
        for (l.next_frame_copies.used()) |idx| {
            const dst = &l.code.items[code_start + idx].op.copy.dst;
            dst.* = std.math.add(
                u32,
                l.next,
                dst.*,
            ) catch return l.context.fail("frame offset overflow", .{});
        }
        // A pass that is abandoned below reports nothing of its own.
        const hoisted = hoist.hoist_heap_bufs(l);
        const settled = l.syms.count;
        for (l.rebound.used()) |name| {
            if (std.mem.indexOfScalar(
                Sym,
                l.syms.slice(own_start, l.syms.count - own_start),
                name,
            ) == null) {
                try l.syms.push(name);
            }
        }
        if (l.syms.count == settled) {
            try hoisted;
            try hoist.hoist_past_first_branch(l);
            return .{
                .name = func.name,
                .code_start = code_start,
                .code_len = l.code.count - code_start,
                .frame_size = l.next,
                .keep = l.keep,
                .rets_start = l.rets_start,
                .rets_end = l.rets_end,
                .fixed = l.addr_taken,
            };
        }
        // The pass is abandoned, and everything it left for later goes with it.
        for (l.queue.items[queued..l.queue.count]) |left| {
            _ = l.loop_bounds.remove(left.name);
            _ = l.queued.remove(left.name);
        }
        l.queue.truncate(queued);
        l.slots.truncate(slots);
        var kept: u32 = 0;
        for (l.shared.used()) |table| {
            if (table.first >= slots) continue;
            l.shared.items[kept] = table;
            kept += 1;
        }
        l.shared.truncate(kept);
        l.code.truncate(code_start);
        l.hints.truncate(hints_start);
    }
    return l.context.exhausted.fail("lower_passes_max");
}

/// The most passes one function's lowering takes: each new pass unbinds at least one more name.
const queue_passes_max = 1024;

fn begin_function(l: *Lowerer, func: ast.Func, own_start: u32) Error!void {
    assert(l.code.count >= l.code_start);
    const nodes = &l.context.nodes;
    const params = nodes.param_list(func.params);
    l.scope.clear();
    l.heap_sizes.clear();
    l.zero_cells.clear();
    l.pending.truncate(0);
    l.rebound.truncate(0);
    l.inline_calls.truncate(0);
    l.next_frame_copies.truncate(0);
    l.addr_taken = false;
    l.chain_next = null;
    l.chain_in = null;
    l.tail_call = false;
    l.cur_line = 0;
    // Its loop numbers are the function's own, so an abandoned pass leaves them.
    l.loop_counter = 0;
    try l.hoist_reset();
    l.fn_name = func.name;
    l.params = func.params;
    l.return_shapes = func.return_shapes;
    l.is_main = func.name == l.context.names.main;
    l.code_start = l.code.count;
    const own = l.syms.slice(own_start, l.syms.count - own_start);
    for (params, 0..) |param, i| {
        if (l.const_arrays.contains(param.name)) {
            return l.context.fail("`{s}`: parameter `{s}` collides with a top-level constant " ++
                "array, whose name is " ++
                "reserved (zkDSL.md \u{a7}Global constants)", .{
                l.text(func.name),
                l.text(param.name),
            });
        }
        if (std.mem.indexOfScalar(Sym, own, param.name) != null) continue;
        try l.scope.put_name(
            param.name,
            .{ .value = try frames.param_binding(l, func.params, @intCast(i)), .int = null },
        );
    }
    // The frame: return pc and frame pointer, the arguments, the return area, then locals.
    const ret_cells = try Abi.fit(l.context, Abi.width(nodes.shape_list(func.return_shapes)));
    l.arg_cells = try frames.param_cells(l, params);
    const abi_end = try Abi.end(l.context, l.arg_cells, ret_cells);
    // A loop's caller writes the callee's own fp just past its arguments.
    const loop_frame = l.loop_bounds.contains(func.name);
    l.scope.self_fp_off = if (loop_frame) abi_end else null;
    l.keep = abi_end + @intFromBool(loop_frame);
    l.rets_start = try Abi.ret(l.context, l.arg_cells, 0);
    l.rets_end = abi_end;
    l.next = abi_end + @intFromBool(loop_frame);
    assert(l.next >= 2);
}

fn lower_body(l: *Lowerer, func: ast.Func) Error!void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    const body = l.list(func.body);
    if (l.is_main) {
        // `main` halts at its end, so a `return` anywhere else would read as an early exit.
        for (body, 0..) |id, i| {
            const stmt = l.context.nodes.stmt(id);
            const trailing = i + 1 == body.len and stmt.kind == .return_;
            const single: List = .{ .start = func.body.start + @as(u32, @intCast(i)), .len = 1 };
            if (!trailing and try walks_file.returns_in(
                l.context,
                l.walks,
                single,
                .not_into_loops,
            )) {
                return l.context.fail(
                    "line {d}: `return` in `main` is allowed only as its last statement",
                    .{stmt.line},
                );
            }
            if (stmt.kind == .return_ and stmt.kind.return_.len > 0) {
                return l.context.fail(
                    "line {d}: `return` in `main` takes no value: `main` has no caller, so " ++
                        "the value would never be computed. Bind it first, or call it as a " ++
                        "statement",
                    .{stmt.line},
                );
            }
        }
    }
    for (body, 0..) |id, i| {
        // Tail position: a conditional call followed only by a bare `return`, in a function that
        // returns nothing.
        const stmt = l.context.nodes.stmt(id);
        const next_empty_return = i + 1 < body.len and blk: {
            const next = l.context.nodes.stmt(body[i + 1]).kind;
            break :blk next == .return_ and next.return_.len == 0;
        };
        const returns_nothing = !l.is_main and func.return_shapes.len == 0;
        l.tail_call = returns_nothing and stmt.kind == .call_if_ne and next_empty_return;
        try frames.run(l, .{ .stmt = .{ .id = id } });
    }
    if (l.is_main) return l.halt();
    const last: ?*const ast.Stmt = if (body.len > 0)
        l.context.nodes.stmt(body[body.len - 1])
    else
        null;
    const ends_in_return = last != null and last.?.kind == .return_;
    if (ends_in_return) return;
    // A function must never fall off its end: the implicit bare return.
    const line = if (body.len > 0) l.context.nodes.stmt(body[body.len - 1]).line else 0;
    const ret = try l.context.nodes.add_stmt(.{ .line = line, .kind = .{ .return_ = List.empty } });
    try frames.run(l, .{ .stmt = .{ .id = ret } });
}

/// Resolution: entries, frame sizes and the sentinel into each instruction and hint.
const Assembler = struct {
    l: *Lowerer,
    output: *Output,
    sentinel: u32,
    tables_base: u32,
    pc: u32 = 0,
    hints_count: u32 = 0,
    names_count: u32 = 0,
    arm_sizes_count: u32 = 0,

    /// One `SET` per jump-table slot, in `main`'s frame, before `main`.
    fn tables(assembler: *Assembler, frame_size: u32) Error!void {
        assert(assembler.pc <= assembler.output.ops.len);
        for (assembler.l.slots.used(), 0..) |slot, k| {
            const o = assembler.tables_base + @as(u32, @intCast(k));
            const value = try assembler.kval(slot, .{ .pc0 = 0, .frame_size = frame_size });
            try assembler.put(.{ .set = .{ .o = o, .k = value } });
        }
        assert(assembler.pc == assembler.l.slots.count);
    }

    fn put(assembler: *Assembler, op: isa.Op) Error!void {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.pc < assembler.output.ops.len);
        assembler.output.ops[assembler.pc] = op;
        assembler.pc += 1;
        assembler.output.hint_starts[assembler.pc] = assembler.hints_count;
    }

    fn function(assembler: *Assembler, lowered: Lowered, entry: u32) Error!void {
        assert(entry == assembler.pc);
        const l = assembler.l;
        for (l.code.items[lowered.code_start..][0..lowered.code_len]) |instruction| {
            assert(assembler.output.hint_starts[assembler.pc] == assembler.hints_count);
            for (l.hints.items[instruction.hints_start..][0..instruction.hints_count]) |pending| {
                try assembler.hint(pending, lowered.frame_size);
            }
            const op = try assembler.resolve(
                instruction.op,
                .{ .pc0 = entry, .frame_size = lowered.frame_size },
            );
            try assembler.put(op);
        }
    }

    const Where = struct { pc0: u32, frame_size: u32 };

    fn kval(assembler: *Assembler, k: ir.KVal, where: Where) Error!E {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        return switch (k) {
            .frame_size => gpow(where.frame_size),
            .constant => |c| c,
            .entry => |name| gpow(try assembler.entry_of(name)),
            .end_sentinel => gpow(assembler.sentinel),
            .local => |i| gpow(where.pc0 + i),
            .at => |at| gpow(try assembler.entry_of(at.name) + at.index),
        };
    }

    fn gpow(k: u64) E {
        assert(K.generator.word == 2);
        assert(@sizeOf(E) == 24);
        return E.from_k(parse_expr_file.k_pow(K.generator, k));
    }

    fn index_of(assembler: *Assembler, name: Sym) Error!u32 {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        for (assembler.output.lowered.used(), 0..) |lowered, index| {
            if (lowered.name == name) return @intCast(index);
        }
        return assembler.l.context.fail("no entry found for key", .{});
    }

    fn entry_of(assembler: *Assembler, name: Sym) Error!u32 {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        return assembler.output.entries[try assembler.index_of(name)];
    }

    fn frame_size_of(assembler: *Assembler, name: Sym) Error!u32 {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        return assembler.output.lowered.items[try assembler.index_of(name)].frame_size;
    }

    fn resolve(assembler: *Assembler, op: ir.LOp, where: Where) Error!isa.Op {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        return switch (op) {
            .set => |s| .{ .set = .{ .o = s.o, .k = try assembler.kval(s.k, where) } },
            .xor => |t| .{ .xor = t },
            .mul => |t| .{ .mul = t },
            .copy => |c| .{ .mul = .{ .a = c.src, .b = c.one, .c = c.dst } },
            // The known operand first: a range check's `MUL K = x*y` is the shape its proof reads.
            .solve => |s| .{ .mul = .{ .a = s.b, .b = s.x, .c = s.c } },
            .deref => |d| .{ .deref = d },
            .slot => |s| .{
                .deref = .{
                    .o1 = s.x,
                    .o2 = assembler.tables_base + s.first,
                    .o3 = s.dst,
                    .mode = .cell,
                },
            },
            .jump => |j| .{ .jump = j },
            .keccak => |k| .{ .keccak = k },
        };
    }

    fn hint(assembler: *Assembler, h: ir.Hint, frame_size: u32) Error!void {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        const resolved: isa.RHint = switch (h) {
            .next_frame_address => .{ .frame_address = .{ .offset = frame_size } },
            .alloc_loop_frames => |a| try assembler.loop_frames(a),
            .alloc_frame => |a| .{
                .alloc = .{ .ptr = a.ptr, .size = try assembler.frame_size_of(a.callee) },
            },
            .alloc_arm => |a| try assembler.arm(a),
            .alloc_buffer => |a| .{ .alloc = .{ .ptr = a.ptr, .size = a.size } },
            .alloc_buffer_dyn => |a| .{ .alloc_dyn = .{ .ptr = a.ptr, .size = a.size } },
            .resolved => |r| try assembler.named(r),
        };
        if (assembler.hints_count == assembler.output.hints.len) {
            return assembler.l.context.exhausted.fail("hints_max");
        }
        assembler.output.hints[assembler.hints_count] = resolved;
        assembler.hints_count += 1;
    }

    fn loop_frames(assembler: *Assembler, a: anytype) Error!isa.RHint {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        const size = try assembler.frame_size_of(a.callee);
        switch (a.count) {
            .constant => |n| {
                const overflow = "loop frames overflow";
                const frames_count = std.math.cast(u32, n) orelse
                    return assembler.l.context.fail(overflow, .{});
                const body = std.math.mul(u32, size, frames_count) catch
                    return assembler.l.context.fail(overflow, .{});
                const total = std.math.add(u32, body, a.tail) catch
                    return assembler.l.context.fail(overflow, .{});
                return .{ .alloc = .{ .ptr = a.ptr, .size = total } };
            },
            .bound => |b| return .{ .alloc_frames = .{
                .ptr = a.ptr,
                .size = size,
                .end = b.cell,
                .start_inverse = parse_expr_file.k_pow(K.generator, b.start).invert(),
                .tail = a.tail,
            } },
        }
    }

    /// A dispatched call's frame: one size an arm, in the arms' order.
    fn arm(assembler: *Assembler, a: anytype) Error!isa.RHint {
        assert(assembler.pc <= assembler.output.ops.len);
        const callees = assembler.l.list(a.callees);
        assert(callees.len >= 1);
        const first = assembler.arm_sizes_count;
        if (assembler.output.arm_sizes.len - first < callees.len) {
            return assembler.l.context.exhausted.fail("arm_sizes_max");
        }
        for (callees, assembler.output.arm_sizes[first..][0..callees.len]) |callee, *size| {
            size.* = try assembler.frame_size_of(callee);
        }
        assembler.arm_sizes_count += @intCast(callees.len);
        const sizes = assembler.output.arm_sizes[first..assembler.arm_sizes_count];
        return .{ .alloc_arm = .{ .ptr = a.ptr, .sel = a.sel, .sizes = sizes } };
    }

    /// A witness stream's or print label's symbol as its index among the program's names.
    fn named(assembler: *Assembler, r: isa.RHint) Error!isa.RHint {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        var result = r;
        switch (result) {
            .witness_stack => |*w| w.name = try assembler.name_index(w.name),
            .witness_heap => |*w| w.name = try assembler.name_index(w.name),
            .print => |*p| p.label = try assembler.name_index(p.label),
            else => {},
        }
        return result;
    }

    fn name_index(assembler: *Assembler, sym: Sym) Error!u32 {
        assert(assembler.pc <= assembler.output.ops.len);
        assert(assembler.hints_count <= assembler.output.hints.len);
        const text = assembler.l.text(sym);
        for (assembler.output.names[0..assembler.names_count], 0..) |name, index| {
            if (std.mem.eql(u8, name, text)) return @intCast(index);
        }
        if (assembler.names_count == assembler.output.names.len) {
            return assembler.l.context.exhausted.fail("program_names_max");
        }
        assembler.output.names[assembler.names_count] = text;
        assembler.names_count += 1;
        return assembler.names_count - 1;
    }
};
