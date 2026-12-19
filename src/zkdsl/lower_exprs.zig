//! Lowering an expression to a cell, into a given cell, or to a binding, and the addressing it
//! needs: each a frame of the lowering's machine, which pushes a frame for each operand it lowers
//! and resumes when that one finishes.
//!
//! Upstream: `expr`, `expr_into`, `let_binding`, `pow_expr` of `crates/zkdsl_compiler/src/lower.rs`
//! and `lower/mem.rs` (`cell_run`, `heap_addr`, `heap_base`, `array_ptr`, `check_heap_bound`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const lower = @import("lower.zig");
const scope_file = @import("scope.zig");
const walks_file = @import("walks.zig");
const eval_file = @import("lower_eval.zig");
const frames = @import("lower_frames.zig");
const hoist = @import("hoist.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const ExprId = ast.ExprId;
const List = ast.List;
const Off = ir.Off;
const Binding = scope_file.Binding;
const Known = eval_file.Known;

/// Upstream: `expr`.
pub const Expr = struct {
    e: ExprId,
    state: enum {
        start,
        add_a,
        add_b,
        mul_a,
        mul_b,
        div_a,
        div_b,
        call,
        log2_bits,
        heap_dyn,
        index_addr,
    } = .start,
    la: Off = 0,
    nbits: u32 = 0,
    floor: u32 = 0,
    /// The name the statement binds, which evaluating a `HeapBuf`'s size may change.
    let_name: ?ast.Sym = null,
};

pub fn expr_step(l: *Lowerer, f: *Expr) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => return expr_start(l, f),
        .add_a, .mul_a, .div_a => {
            f.la = l.r_off;
            const pair = pair_of(l, f.e);
            f.state = switch (f.state) {
                .add_a => .add_b,
                .mul_a => .mul_b,
                else => .div_b,
            };
            return frames.push(l, .{ .expr = .{ .e = pair.b } });
        },
        .add_b => return frames.ret_off(l, try l.pure(.xor, f.la, l.r_off)),
        .mul_b => return frames.ret_off(l, try l.pure(.mul, f.la, l.r_off)),
        .div_b => {
            const q = try l.fresh();
            try l.emit(.{ .solve = .{ .x = q, .b = l.r_off, .c = f.la } });
            return frames.ret_off(l, q);
        },
        .call => {
            const b = l.bindings.items[l.r_list.start];
            l.bindings.truncate(l.r_list.start);
            return frames.ret_off(l, try l.binding_cell(b));
        },
        .log2_bits => {
            const dst = try l.fresh();
            try l.pending.push(
                .{
                    .resolved = .{
                        .log2_ceil = .{
                            .bits = l.r_bits,
                            .dst = dst,
                            .nbits = f.nbits,
                            .floor = f.floor,
                        },
                    },
                },
            );
            return frames.ret_off(l, dst);
        },
        .heap_dyn => {
            l.let_name = f.let_name;
            const arr = try l.fresh();
            try hoist.reserve(l, .{ .alloc_buffer_dyn = .{ .ptr = arr, .size = l.r_off } });
            return frames.ret_off(l, arr);
        },
        .index_addr => return frames.ret_off(l, try load(l, l.r_pair)),
    }
}

fn pair_of(l: *const Lowerer, e: ExprId) ast.Pair {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    return switch (l.expr(e)) {
        .add, .mul, .field_div => |pair| pair,
        else => unreachable,
    };
}

/// A heap read: the cell a dominating load already holds, or a fresh one `DEREF`ed.
fn load(l: *Lowerer, pair: Lowerer.Pair) Error!Off {
    assert(l.code.count >= l.code_start);
    if (l.scope.load_cells.get(scope_file.Scope.load_key(pair.ptr, pair.o2))) |cell| return cell;
    const dst = try l.fresh();
    try l.deref(pair.ptr, pair.o2, dst, .cell);
    assert(dst < l.next);
    return dst;
}

fn expr_start(l: *Lowerer, f: *Expr) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const e = f.e;
    // A wholly compile-time expression is one pooled `SET`.
    if (try eval_file.try_field_const(l, e)) |v| return frames.ret_off(l, try l.const_cell(v));
    switch (l.expr(e)) {
        .lit, .wide_lit, .gen, .gpow => unreachable,
        .gen_pow => |x| {
            const k = try eval_file.gpow_exp(l, x);
            return frames.ret_off(l, try l.const_cell(lower.gpow_e(k)));
        },
        .pow => |pair| return frames.replace(l, .{ .pow_expr = .{ .b = pair.a, .x = pair.b } }),
        .variable => |name| return expr_variable(l, name),
        .add => |pair| {
            if (try eval_file.add_identity(
                l,
                pair.a,
                pair.b,
            )) |x| return frames.replace(l, .{ .expr = .{ .e = x } });
            f.state = .add_a;
            return frames.push(l, .{ .expr = .{ .e = pair.a } });
        },
        .mul => |pair| {
            if (try eval_file.mul_identity(
                l,
                pair.a,
                pair.b,
            )) |x| return frames.replace(l, .{ .expr = .{ .e = x } });
            // `x * g^k` steps from a `x * g^j` already in a cell.
            if (try eval_file.gaddr_of(l, e)) |ga| {
                if (ga.base != null) return frames.ret_off(l, try l.materialize(ga));
            }
            f.state = .mul_a;
            return frames.push(l, .{ .expr = .{ .e = pair.a } });
        },
        .field_div => |pair| {
            f.state = .div_a;
            return frames.push(l, .{ .expr = .{ .e = pair.a } });
        },
        .call => return expr_call(l, f),
        .heap_buf => |n| {
            const arr = try l.fresh();
            try l.heap_sizes.put(arr, n);
            // Allocate before the next instruction reads the pointer.
            try hoist.reserve(l, .{ .alloc_buffer = .{ .ptr = arr, .size = n } });
            return frames.ret_off(l, arr);
        },
        .heap_buf_dyn => |x| {
            // Evaluate the size first (its cell must be written when the alloc hint fires),
            // then allocate before the pointer is read.
            f.let_name = l.let_name;
            f.state = .heap_dyn;
            return frames.push(l, .{ .expr = .{ .e = x } });
        },
        .index => |pair| {
            if (try l.frame_cell(pair.a, pair.b)) |c| return frames.ret_off(l, c);
            f.state = .index_addr;
            return frames.push(l, .{ .heap_addr = .{ .arr = pair.a, .idx = pair.b, .span = 1 } });
        },
        .stack_buf, .sub, .div, .mod, .slice, .list_lit, .list_comp => return not_a_value(l, e),
    }
}

fn expr_variable(l: *Lowerer, name: ast.Sym) Error!void {
    assert(l.code.count >= l.code_start);
    const b = l.scope.bound(name) orelse return l.unbound(name);
    assert(name < l.context.symbols.spans.count);
    return switch (b.value) {
        .stack => l.fail(
            "StackBuf `{s}` used as a scalar; index it (`{s}[k]`) or pass it to keccak",
            .{ l.text(name), l.text(name) },
        ),
        .gaddr => |ga| frames.ret_off(l, try l.materialize(ga)),
        .scalar => |o| frames.ret_off(l, o),
        .fconst => l.unbound(name),
    };
}

/// The expressions that name no value. Upstream: the last arms of `expr`.
fn not_a_value(l: *Lowerer, e: ExprId) Error {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    return switch (l.expr(e)) {
        .stack_buf => l.fail("StackBuf(n) must be bound to a name: `x = StackBuf(n)`", .{}),
        .sub, .div, .mod => l.fail("`-`, `//`, `%` are compile-time only (field " ++
            "subtraction is `+`); use " ++
            "them in an index, a bound, or a `Const` argument, got `{s}`", .{try l.debug(0, e)}),
        .slice => l.fail("a slice is not a scalar; it is only a keccak operand", .{}),
        .list_lit => l.fail("a list literal must be bound to a name: `x = [a, b]`", .{}),
        .list_comp => l.fail("a list comprehension is only a keccak_cells argument", .{}),
        else => unreachable,
    };
}

fn expr_call(l: *Lowerer, f: *Expr) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const call = l.expr(f.e).call;
    const args = l.list(call.args);
    const names = l.context.names;
    if (call.name == names.const_) {
        if (args.len != 1) return l.fail("const(...) takes one expression, got {d}", .{args.len});
        return l.fail(
            "const(...) asks for a compile-time integer, and `{s}` is not one",
            .{try l.debug(0, args[0])},
        );
    }
    if (call.name == names.addr) {
        const ga = try l.stack_addr(call.args);
        return frames.ret_off(l, try l.materialize(ga));
    }
    if (call.name == names.hint_log2_ceil) {
        if (args.len != 3) {
            return l.fail(
                "hint_log2_ceil takes three arguments, `(bits, nbits, floor)`, got {d}",
                .{args.len},
            );
        }
        const nbits = try eval_file.const_index(l, args[1]);
        if (nbits > 128) return l.fail("hint_log2_ceil reads at most 128 bits, got {d}", .{nbits});
        f.floor = try eval_file.const_index(l, args[2]);
        f.nbits = nbits;
        f.state = .log2_bits;
        return frames.push(
            l,
            .{ .bits_dest = .{ .e = args[0], .nbits = nbits, .what = call.name } },
        );
    }
    f.state = .call;
    return frames.push(l, .{ .call = .{ .callee = call.name, .args = call.args, .n_ret = 1 } });
}

/// `base ** e`, `e` a compile-time exponent. Upstream: `pow_expr`.
pub const PowExpr = struct {
    b: ExprId,
    x: ExprId,
    state: enum { start, zero, base } = .start,
    k: u32 = 0,
};

pub fn pow_expr_step(l: *Lowerer, f: *PowExpr) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {
            f.k = try eval_file.try_const_index(l, f.x) orelse {
                if (try eval_file.try_const_int(
                    l,
                    f.x,
                )) |n| return l.fail("`**` exponent {d} does not fit in 32 bits", .{n});
                return l.fail(
                    "`**` exponent must be a compile-time integer, got `{s}`",
                    .{try l.debug(0, f.x)},
                );
            };
            if (try eval_file.try_field_const(l, f.b)) |bc| {
                return frames.ret_off(l, try l.const_cell(eval_file.field_pow(bc, f.k)));
            }
            // A zero exponent still runs the base: a call in it may assert or pop a witness.
            f.state = if (f.k == 0) .zero else .base;
            return frames.push(l, .{ .expr = .{ .e = f.b } });
        },
        .zero => return frames.ret_off(l, try l.one()),
        .base => {
            const base = l.r_off;
            const high: u5 = @intCast(std.math.log2_int(u32, f.k));
            var acc = base;
            var bit: u5 = high;
            while (bit > 0) {
                bit -= 1;
                acc = try l.pure(.mul, acc, acc);
                if ((f.k >> bit) & 1 == 1) acc = try l.pure(.mul, acc, base);
            }
            return frames.ret_off(l, acc);
        },
    }
}

/// Lower `e` into the cell `dst`. Upstream: `expr_into`.
pub const ExprInto = struct {
    e: ExprId,
    dst: Off,
    state: enum { start, index, pow, add_a, add_b, mul_a, mul_b, call, copy } = .start,
    la: Off = 0,
    dsts_start: u32 = 0,
};

pub fn expr_into_step(l: *Lowerer, f: *ExprInto) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => return expr_into_start(l, f),
        .index => {
            try l.deref(l.r_pair.ptr, l.r_pair.o2, f.dst, .cell);
            return frames.finish(l);
        },
        .pow, .copy => {
            try l.copy(l.r_off, f.dst);
            return frames.finish(l);
        },
        .add_a, .mul_a => {
            f.la = l.r_off;
            const pair = pair_of(l, f.e);
            f.state = if (f.state == .add_a) .add_b else .mul_b;
            return frames.push(l, .{ .expr = .{ .e = pair.b } });
        },
        .add_b => {
            try l.emit(.{ .xor = .{ .a = f.la, .b = l.r_off, .c = f.dst } });
            return frames.finish(l);
        },
        .mul_b => {
            try l.emit(.{ .mul = .{ .a = f.la, .b = l.r_off, .c = f.dst } });
            return frames.finish(l);
        },
        .call => {
            l.offs.truncate(f.dsts_start);
            return frames.finish(l);
        },
    }
}

fn expr_into_start(l: *Lowerer, f: *ExprInto) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const e = f.e;
    if (try eval_file.try_field_const(l, e)) |v| {
        try l.set_const(f.dst, v);
        return frames.finish(l);
    }
    switch (l.expr(e)) {
        .index => |pair| {
            if (try l.frame_cell(pair.a, pair.b)) |c| {
                try l.copy(c, f.dst);
                return frames.finish(l);
            }
            f.state = .index;
            return frames.push(l, .{ .heap_addr = .{ .arr = pair.a, .idx = pair.b, .span = 1 } });
        },
        .pow => |pair| {
            f.state = .pow;
            return frames.push(l, .{ .pow_expr = .{ .b = pair.a, .x = pair.b } });
        },
        .add => |pair| {
            if (try eval_file.add_identity(
                l,
                pair.a,
                pair.b,
            )) |x| return frames.replace(l, .{ .expr_into = .{ .e = x, .dst = f.dst } });
            f.state = .add_a;
            return frames.push(l, .{ .expr = .{ .e = pair.a } });
        },
        .mul => |pair| {
            if (try eval_file.mul_identity(
                l,
                pair.a,
                pair.b,
            )) |x| return frames.replace(l, .{ .expr_into = .{ .e = x, .dst = f.dst } });
            f.state = .mul_a;
            return frames.push(l, .{ .expr = .{ .e = pair.a } });
        },
        .call => |call| if (l.defs.contains(call.name)) {
            f.dsts_start = l.offs.count;
            try l.offs.push(f.dst);
            f.state = .call;
            return frames.push(
                l,
                .{
                    .call_into = .{
                        .callee = call.name,
                        .args = call.args,
                        .dsts = .{ .start = f.dsts_start, .len = 1 },
                    },
                },
            );
        },
        else => {},
    }
    f.state = .copy;
    return frames.push(l, .{ .expr = .{ .e = e } });
}

/// What `name = e` binds `name` to. Upstream: `let_binding`.
pub const LetBinding = struct {
    e: ExprId,
    known: Known,
    state: enum { start, call, expr } = .start,
};

pub fn let_binding_step(l: *Lowerer, f: *LetBinding) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {
            if (try l.alias_of(f.e)) |b| return frames.ret_binding(l, b);
            if (f.known.field) |c| return frames.ret_binding(l, .{ .fconst = c });
            if (f.known.int) |k| return frames.ret_binding(l, .{ .fconst = lower.word(k) });
            const node = l.expr(f.e);
            if (node == .call and l.defs.contains(node.call.name)) {
                f.state = .call;
                return frames.push(
                    l,
                    .{ .call = .{ .callee = node.call.name, .args = node.call.args, .n_ret = 1 } },
                );
            }
            f.state = .expr;
            return frames.push(l, .{ .expr = .{ .e = f.e } });
        },
        .call => {
            const b = l.bindings.items[l.r_list.start];
            l.bindings.truncate(l.r_list.start);
            return frames.ret_binding(l, b);
        },
        .expr => return frames.ret_binding(l, .{ .scalar = l.r_off }),
    }
}

/// Address `arr[idx]`, the first of `span` cells, as `(base cell, beta)`. Upstream:
/// `heap_addr_span`.
pub const HeapAddr = struct {
    arr: ExprId,
    idx: ExprId,
    span: u128,
};

pub fn heap_addr_step(l: *Lowerer, f: *HeapAddr) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    // A buffer nothing binds is the error, whatever its index reads as.
    try l.check_bound(f.arr);
    const known = try eval_file.eval(l, f.idx);
    const idx_node = l.expr(f.idx);
    const element = idx_node == .index and blk: {
        const arr = l.expr(idx_node.index.a);
        break :blk arr == .variable and l.const_arrays.contains(arr.variable);
    };
    const plain_int = known.int != null and known.int.? != 1 and !element;
    if (plain_int or known.addr == null) {
        if (known.field) |c| return heap_index_constant(l, f, known, c, plain_int);
    }
    if (known.addr) |ga| {
        if (ga.base == null) return frames.replace(
            l,
            .{ .heap_base = .{ .arr = f.arr, .extra = ga.exp, .span = f.span } },
        );
        // A runtime index with a constant shift folds the whole constant part into `beta`.
        if (try eval_file.gaddr_of(l, f.arr)) |arr_ga| {
            if (arr_ga.base) |ab| {
                const total = std.math.add(u128, arr_ga.exp, ga.exp) catch std.math.maxInt(u128);
                if (total <= lower.fold_max) {
                    const ptr = try l.pure(.mul, ab, ga.base.?);
                    return frames.ret_pair(l, .{ .ptr = ptr, .o2 = @intCast(total) });
                }
            }
        }
    }
    return frames.replace(l, .{ .array_ptr = .{ .arr = f.arr, .idx = f.idx } });
}

/// A constant index the address tracking does not follow.
fn heap_index_constant(l: *Lowerer, f: *HeapAddr, known: Known, c: E, plain_int: bool) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (known.diverging_readings()) |d| {
        return l.fail("heap index reads as the integer {d} but as the field constant " ++
            "0x{x}:0x{x}:0x{x}, so it " ++
            "would name two different cells. Write `buf[GEN ** k]` for cell k", .{
            d.n,
            c.c2,
            c.c1,
            c.c0,
        });
    }
    if (eval_file.small_gpow(l, c)) |k| {
        if (plain_int) {
            return l.fail("heap index is a plain integer naming cell {d}, while the slice " ++
                "`buf[n:n + 1]` " ++
                "reads the same number as cell n. Write `buf[GEN ** {d}]` and say " ++
                "which you mean", .{
                k,
                k,
            });
        }
        return frames.replace(l, .{ .heap_base = .{ .arr = f.arr, .extra = k, .span = f.span } });
    }
    return l.fail("heap index folds to the field constant 0x{x}:0x{x}:0x{x}, which is not a " ++
        "g-power up to " ++
        "g^{d}, so it names no heap cell (did an integer index leak in from a " ++
        "StackBuf conversion?)", .{
        c.c2,
        c.c1,
        c.c0,
        lower.fold_max,
    });
}

/// Address `arr * g^extra`, bounds-checked. Upstream: `heap_base`.
pub const HeapBase = struct {
    arr: ExprId,
    extra: u128,
    span: u128,
    state: enum { start, expr } = .start,
};

pub fn heap_base_step(l: *Lowerer, f: *HeapBase) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {
            try check_heap_bound(l, f.arr, f.extra, f.span);
            if (try eval_file.gaddr_of(l, f.arr)) |ga| {
                if (ga.base) |base| {
                    if (std.math.add(u128, ga.exp, f.extra)) |exp| {
                        if (exp <= lower.fold_max) {
                            if (ga.run != null) {
                                if (l.scope.find_mat(base, ga.exp)) |own| {
                                    return frames.ret_pair(
                                        l,
                                        .{ .ptr = own, .o2 = @intCast(f.extra) },
                                    );
                                }
                            }
                            return frames.ret_pair(l, .{ .ptr = base, .o2 = @intCast(exp) });
                        }
                    } else |_| {}
                }
            }
            f.state = .expr;
            return frames.push(l, .{ .expr = .{ .e = f.arr } });
        },
        .expr => {
            const a = l.r_off;
            if (f.extra == 0) return frames.ret_pair(l, .{ .ptr = a, .o2 = 0 });
            const k = try l.const_cell(lower.gpow_e(f.extra));
            return frames.ret_pair(l, .{ .ptr = try l.pure(.mul, a, k), .o2 = 0 });
        },
    }
}

/// Upstream: `check_heap_bound`.
pub fn check_heap_bound(l: *Lowerer, arr: ExprId, extra: u128, span: u128) Error!void {
    assert(arr < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const ga = try eval_file.gaddr_of(l, arr) orelse return;
    const base = ga.base orelse return;
    const exp = ga.exp +| extra;
    const end = exp +| span;
    if (ga.run) |run| {
        const start: u128 = run.start;
        const len: u128 = run.len;
        if (exp < start or end > start + len) {
            const off = exp -| start;
            if (span == 1) return l.fail(
                "frame index {d} out of bounds for the StackBuf({d}) named by `addr`",
                .{ off, len },
            );
            return l.fail(
                "frame slice {d}:{d} out of bounds for the StackBuf({d}) named by `addr`",
                .{ off, off +| span, len },
            );
        }
        return;
    }
    const size = l.heap_sizes.get(base) orelse return;
    if (end <= size) return;
    const name = smallest_name_of(l, base);
    if (span == 1) return l.fail(
        "heap index {d} out of bounds for `{s}` (HeapBuf size {d})",
        .{ exp, name, size },
    );
    return l.fail(
        "heap slice {d}:{d} out of bounds for `{s}` (HeapBuf size {d})",
        .{ exp, end, name, size },
    );
}

/// The first name, alphabetically, bound to the scalar cell `base`, or `?`.
fn smallest_name_of(l: *Lowerer, base: Off) []const u8 {
    assert(l.code.count >= l.code_start);
    var result: ?[]const u8 = null;
    const map = &l.scope.names.map;
    for (map.used, 0..) |used, slot| {
        if (!used) continue;
        const key = map.keys[slot];
        if (key >> 32 != l.scope.depth) continue;
        const value = map.values[slot].value;
        if (value != .scalar or value.scalar != base) continue;
        const name = l.text(@truncate(key));
        if (result == null or std.mem.order(u8, name, result.?) == .lt) result = name;
    }
    assert(map.used.len == map.keys.len);
    return result orelse "?";
}

/// The fallback of `heap_addr`: a constant g-power factor of the index rides `beta`. Upstream:
/// `array_ptr`.
pub const ArrayPtr = struct {
    arr: ExprId,
    idx: ExprId,
    state: enum { start, factor_arr, factor_r, plain_arr, plain_idx } = .start,
    r: ExprId = 0,
    k: u32 = 0,
    la: Off = 0,
};

pub fn array_ptr_step(l: *Lowerer, f: *ArrayPtr) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {
            const idx = l.expr(f.idx);
            if (idx == .mul) {
                const options = [2][2]ExprId{
                    .{ idx.mul.a, idx.mul.b },
                    .{ idx.mul.b, idx.mul.a },
                };
                for (options) |option| {
                    if (try eval_file.const_gpow(l, option[0])) |k| {
                        f.r = option[1];
                        f.k = k;
                        f.state = .factor_arr;
                        return frames.push(l, .{ .expr = .{ .e = f.arr } });
                    }
                }
            }
            f.state = .plain_arr;
            return frames.push(l, .{ .expr = .{ .e = f.arr } });
        },
        .factor_arr, .plain_arr => {
            f.la = l.r_off;
            const next = if (f.state == .factor_arr) f.r else f.idx;
            f.state = if (f.state == .factor_arr) .factor_r else .plain_idx;
            return frames.push(l, .{ .expr = .{ .e = next } });
        },
        .factor_r => return frames.ret_pair(
            l,
            .{ .ptr = try l.pure(.mul, f.la, l.r_off), .o2 = f.k },
        ),
        .plain_idx => return frames.ret_pair(
            l,
            .{ .ptr = try l.pure(.mul, f.la, l.r_off), .o2 = 0 },
        ),
    }
}

/// The run of consecutive cells an expression names. Upstream: `cell_run`.
pub const CellRun = struct {
    e: ExprId,
    state: enum { start, heap } = .start,
    len: u32 = 0,
};

pub fn cell_run_step(l: *Lowerer, f: *CellRun) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (f.state == .heap) {
        return frames.ret_run(
            l,
            .{ .heap = .{ .ptr = l.r_pair.ptr, .lo = l.r_pair.o2, .len = f.len } },
        );
    }
    switch (l.expr(f.e)) {
        .variable => {
            try l.check_bound(f.e);
            const run = l.stack_of(f.e) orelse return l.fail("only a StackBuf names a run of " ++
                "cells unsliced, " ++
                "got `{s}`; slice a HeapBuf instead: `buf[lo:lo + k]`", .{try l.debug(0, f.e)});
            return frames.ret_run(l, .{ .stack = .{ .base = run.base, .len = run.size } });
        },
        .slice => |s| return cell_run_slice(l, f, s.base, s.lo, s.hi),
        else => return l.fail(
            "expected a StackBuf, a StackBuf slice, or a HeapBuf slice, got `{s}`",
            .{try l.debug(0, f.e)},
        ),
    }
}

fn cell_run_slice(l: *Lowerer, f: *CellRun, arr: ExprId, lo_e: ExprId, hi_e: ExprId) Error!void {
    assert(arr < l.context.nodes.exprs.count);
    assert(lo_e < l.context.nodes.exprs.count);
    const lo_k = try eval_file.try_const_index(l, lo_e);
    const hi_k = try eval_file.try_const_index(l, hi_e);
    if (lo_k != null and hi_k != null) {
        const lo = lo_k.?;
        const hi = hi_k.?;
        if (lo >= hi) return l.fail("empty slice {d}:{d}", .{ lo, hi });
        const len = hi - lo;
        if (l.stack_of(arr)) |run| {
            if (hi > run.size) return l.fail(
                "slice {d}:{d} out of bounds (StackBuf size {d})",
                .{ lo, hi, run.size },
            );
            return frames.ret_run(l, .{ .stack = .{ .base = run.base + lo, .len = len } });
        }
        f.state = .heap;
        f.len = len;
        return frames.push(l, .{ .heap_base = .{ .arr = arr, .extra = lo, .span = len } });
    }
    if (l.stack_of(arr) != null) {
        return l.fail(
            "a StackBuf slice needs compile-time bounds (frame offsets are baked into " ++
                "the bytecode)",
            .{},
        );
    }
    const k = try walks_file.plus_k(l.context, l.walks, lo_e, hi_e) orelse
        return l.fail(
            "a runtime slice must be `buf[i:i + k]`, got `{s}:{s}`",
            .{ try l.debug(0, lo_e), try l.debug(1, hi_e) },
        );
    const len = std.math.cast(
        u32,
        k,
    ) orelse return l.fail("slice length {d} does not fit in u32", .{k});
    if (len == 0) {
        return l.fail(
            "a runtime slice `{s}:{s}` has length 0, so it names no cell",
            .{ try l.debug(0, lo_e), try l.debug(1, hi_e) },
        );
    }
    f.state = .heap;
    f.len = len;
    return frames.push(l, .{ .heap_addr = .{ .arr = arr, .idx = lo_e, .span = len } });
}
