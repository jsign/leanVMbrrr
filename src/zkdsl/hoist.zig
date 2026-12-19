//! A run's reservations in the order of the proof's memory model
//! (`formal/lean_vm/LeanVM/Guest/Memory/Alloc.lean`): each call instance's frame, then its
//! `HeapBuf`s in the order it allocates them, then its callees' subtrees. The interpreter
//! reserves in execution order, so a `HeapBuf` some run allocates after a call would land past
//! that callee's subtree. Here its hint moves to just before the function's first call, which
//! changes no instruction: every `HeapBuf` pointer is a fresh cell only its hint writes. A buffer
//! whose size is not known there, that not every run reaches, or that would pass one some run
//! allocates before it (in the branch holding the call), is a compile error.
//!
//! Control flow inside a function only runs forward (a loop is a function of its own), so code
//! order is execution order, and two instructions in different arms of one branch never run
//! together.
//!
//! Upstream walks the arms' paths as vectors, and finds the cells written on every run by
//! recursion over the branches. Here a path is a node of a tree of arms (`PathNode`), and the
//! cells written on every run are found for one cell at a time, bottom-up over the branches: a
//! branch nested in another was numbered after it.
//!
//! Upstream: `crates/zkdsl_compiler/src/lower/hoist.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const lower = @import("lower.zig");
const eval_file = @import("lower_eval.zig");
const assert = stdx.assert;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const Sym = ast.Sym;
const Off = ir.Off;

/// An arm a function entered: the arm holding it (node 0, the function's top level, holds the
/// outermost), its branch and its index among the branch's arms. Upstream: an element of `path`.
pub const PathNode = struct { parent: u32, branch: u32, arm: u32, depth: u32 };

/// A branch: an `if` (two arms, one may be empty) or a `match`, numbered in order. Its arms'
/// nodes are `arm_nodes[arm_nodes_start..][0..arms]`, `no_node` for an arm not entered.
pub const Branch = struct { arms: u32, parent: u32, arm_nodes_start: u32 };

pub const no_node = std.math.maxInt(u32);
pub const root_node = 0;

/// Where a frame or `HeapBuf` reservation was queued (`reserve`). The arms of a `match` share
/// cells, so two reservations may share a pointer cell, but then also their site.
pub const Site = struct {
    /// Where the statement at depth `0` holding it starts.
    stmt_start: Position,
    /// The source line of its statement.
    line: u32,
    /// The name its statement binds.
    name: ?Sym,
};

/// A reservation in code order: its instruction (from the function's first), its index among
/// that instruction's hints, its pointer cell, and whether it is a callee's frame.
pub const Reservation = struct { instruction: u32, hint: u32, ptr: Off, frame: bool, late: bool };

pub const Position = struct { instruction: u32, hint: u32 };

fn before(a: Position, b: Position) bool {
    assert(a.instruction < 1 << 31);
    assert(b.instruction < 1 << 31);
    return a.instruction < b.instruction or (a.instruction == b.instruction and a.hint < b.hint);
}

fn position(r: *const Reservation) Position {
    assert(r.instruction < 1 << 31);
    assert(r.hint < 1 << 31);
    return .{ .instruction = r.instruction, .hint = r.hint };
}

/// Queue a reservation, noting its site. Upstream: `reserve`.
pub fn reserve(l: *Lowerer, hint: ir.Hint) Error!void {
    const ptr = (reservation(hint) orelse unreachable).ptr;
    try l.reservations.put(ptr, .{
        .stmt_start = l.stmt_start,
        .line = l.cur_line,
        .name = l.let_name,
    });
    try l.pending.push(hint);
    assert(l.reservations.contains(ptr));
}

/// Number a new branch of `arms` arms, held by the arm being lowered. Upstream: `new_branch`.
pub fn new_branch(l: *Lowerer, arms: u32) Error!u32 {
    assert(arms >= 1);
    const start = try l.arm_nodes.reserve(arms);
    @memset(l.arm_nodes.slice(start, arms), no_node);
    try l.branches.push(.{ .arms = arms, .parent = l.path, .arm_nodes_start = start });
    assert(l.branches.count >= 1);
    return l.branches.count - 1;
}

/// Enter arm `arm` of `branch`: the code emitted until `leave_arm` lies in it.
/// Upstream: `scoped`'s `self.path.push(arm)`.
pub fn enter_arm(l: *Lowerer, arm: struct { branch: u32, index: u32 }) Error!void {
    const branch = l.branches.items[arm.branch];
    assert(arm.index < branch.arms);
    assert(branch.parent == l.path);
    const existing = l.arm_nodes.items[branch.arm_nodes_start + arm.index];
    if (existing != no_node) {
        assert(l.paths.items[existing].parent == l.path);
        l.path = existing;
        return;
    }
    const node = l.paths.count;
    try l.paths.push(.{
        .parent = l.path,
        .branch = arm.branch,
        .arm = arm.index,
        .depth = l.paths.items[l.path].depth + 1,
    });
    l.arm_nodes.items[branch.arm_nodes_start + arm.index] = node;
    l.path = node;
}

/// Leave the arm being lowered. Upstream: `scoped`'s `self.path.pop()`.
pub fn leave_arm(l: *Lowerer) void {
    assert(l.path != root_node);
    l.path = l.paths.items[l.path].parent;
    assert(l.path < l.paths.count);
}

/// The reservation a hint is, if it is one: its pointer cell, and whether it is a callee's frame
/// rather than a `HeapBuf`. Upstream: `reservation`.
fn reservation(h: ir.Hint) ?struct { ptr: Off, frame: bool } {
    return switch (h) {
        .alloc_frame => |a| .{ .ptr = a.ptr, .frame = true },
        .alloc_loop_frames => |a| .{ .ptr = a.ptr, .frame = true },
        .alloc_arm => |a| .{ .ptr = a.ptr, .frame = true },
        .alloc_buffer => |a| .{ .ptr = a.ptr, .frame = false },
        .alloc_buffer_dyn => |a| .{ .ptr = a.ptr, .frame = false },
        else => null,
    };
}

fn hints_of(l: *const Lowerer, instruction: u32) []ir.Hint {
    const code = l.code.items[l.code_start + instruction];
    assert(instruction < l.here());
    assert(code.hints_start + code.hints_count <= l.hints.count);
    return l.hints.items[code.hints_start..][0..code.hints_count];
}

/// Move the `HeapBuf` reservations that some run reaches after a call to just before this
/// function's first call, keeping their order. A failure names one that cannot move: in a
/// branch, past a `return`, sized by a cell not written by then, or passing one that stays.
/// Upstream: `hoist_heap_bufs`.
pub fn hoist_heap_bufs(l: *Lowerer) Error!void {
    assert(l.code_paths.count == l.here());
    try collect(l);
    const sites = l.hoist_sites.used();
    var lates: u32 = 0;
    for (sites) |*site| {
        if (site.frame) continue;
        for (sites) |*frame| {
            if (!frame.frame or !before(position(frame), position(site))) continue;
            if (!runs_on_to(l, frame.instruction, site.instruction)) continue;
            site.late = true;
            lates += 1;
            break;
        }
    }
    if (lates == 0) return;
    const first = for (sites) |*site| {
        if (site.frame) break site;
    } else unreachable;
    const first_site = l.reservations.get(first.ptr).?;
    // The first call's reservation, or the start of the statement whose branch holds it.
    const at: Position = if (l.code_paths.items[first.instruction] == root_node)
        position(first)
    else
        first_site.stmt_start;
    assert(l.code_paths.items[at.instruction] == root_node);
    try check_passes(l, at, first_site);
    try check_sized(l, at, first_site);
    try reorder(l, at);
    assert(lates <= sites.len);
}

/// Move the `HeapBuf` reservations at depth 0 past the function's first branch to just before its
/// jump, keeping their order, where their size is known there and they pass no `HeapBuf` that
/// stays. Best effort: one that cannot move stays. Upstream: `hoist_past_first_branch`.
pub fn hoist_past_first_branch(l: *Lowerer) Error!void {
    assert(l.code_paths.count == l.here());
    const k = for (l.code_paths.items[0..l.here()], 0..) |path_node, index| {
        if (path_node != root_node) break @as(u32, @intCast(index));
    } else return;
    const b: u32 = blk: {
        var index = k;
        while (index > 0) {
            index -= 1;
            if (l.code.items[l.code_start + index].op == .jump) break :blk index;
        }
        return;
    };
    try collect(l);
    const at: Position = .{ .instruction = b, .hint = 0 };
    var moved: u32 = 0;
    for (l.hoist_sites.used()) |*site| {
        if (site.instruction <= b or site.frame) continue;
        if (l.code_paths.items[site.instruction] != root_node or
            returns_between(l, b, site.instruction)) break;
        const sized = try sized_by(l, site, at) orelse break;
        hints_of(l, site.instruction)[site.hint] = sized;
        site.late = true;
        moved += 1;
    }
    if (moved > 0) try reorder(l, at);
    assert(l.code_paths.items[b] == root_node);
}

/// Each reservation of the function, in code order.
fn collect(l: *Lowerer) Error!void {
    l.hoist_sites.truncate(0);
    var instruction: u32 = 0;
    while (instruction < l.here()) : (instruction += 1) {
        for (hints_of(l, instruction), 0..) |h, index| {
            const r = reservation(h) orelse continue;
            try l.hoist_sites.push(.{
                .instruction = instruction,
                .hint = @intCast(index),
                .ptr = r.ptr,
                .frame = r.frame,
                .late = false,
            });
        }
    }
    assert(l.hoist_sites.count <= l.hints.count);
}

/// A `HeapBuf` that stays between `at` and one that moves would follow it on a run reaching both.
fn check_passes(l: *Lowerer, at: Position, first: Site) Error!void {
    const sites = l.hoist_sites.used();
    for (sites) |*late| {
        if (!late.late) continue;
        const stay = for (sites) |*site| {
            if (site.frame or site.late) continue;
            if (before(position(site), at) or !before(position(site), position(late))) continue;
            if (runs_on_to(l, site.instruction, late.instruction)) break site;
        } else continue;
        const moved = l.reservations.get(late.ptr).?;
        const stays = l.reservations.get(stay.ptr).?;
        return l.context.fail("line {d}: `HeapBuf` `{s}` in `{s}` follows the function's first " ++
            "call (line {d}), so it is allocated before the statement holding that call, which " ++
            "would put it ahead of `HeapBuf` `{s}` (line {d}): allocate `{s}` before that " ++
            "statement, or move the code from it on into a function of its own", .{
            moved.line,
            site_name(l, moved),
            l.text(l.fn_name),
            first.line,
            site_name(l, stays),
            stays.line,
            site_name(l, stays),
        });
    }
    assert(sites.len <= l.hints.count);
}

fn site_name(l: *const Lowerer, site: Site) []const u8 {
    const name = site.name orelse return "?";
    assert(name < l.context.symbols.spans.count);
    return l.text(name);
}

/// Every late `HeapBuf` is reached on every run, and its size known at `at`: a runtime size
/// written before it, or a constant `g^k`.
fn check_sized(l: *Lowerer, at: Position, first: Site) Error!void {
    for (l.hoist_sites.used()) |*late| {
        if (!late.late) continue;
        const reached = l.code_paths.items[late.instruction] == root_node and
            !returns_between(l, at.instruction, late.instruction);
        const sized = try sized_by(l, late, at);
        if (!reached or sized == null) {
            const site = l.reservations.get(late.ptr).?;
            return l.context.fail("line {d}: `HeapBuf` `{s}` in `{s}` follows the function's " ++
                "first call (line {d}): it must be allocated on every path, its size computed " ++
                "before that call", .{
                site.line,
                site_name(l, site),
                l.text(l.fn_name),
                first.line,
            });
        }
        hints_of(l, late.instruction)[late.hint] = sized.?;
    }
    assert(at.instruction < l.here());
}

fn sized_by(l: *Lowerer, site: *const Reservation, at: Position) Error!?ir.Hint {
    const hint = hints_of(l, site.instruction)[site.hint];
    assert(at.instruction <= l.here());
    assert(site.instruction < l.here());
    return switch (hint) {
        .alloc_buffer_dyn => |a| if (try written_at(l, at, a.size))
            hint
        else if (constant_exponent(l, a.size, site.instruction)) |k|
            .{ .alloc_buffer = .{ .ptr = a.ptr, .size = k } }
        else
            null,
        else => hint,
    };
}

/// Whether a `return` lies in `from..to`.
fn returns_between(l: *const Lowerer, from: u32, to: u32) bool {
    assert(from <= l.here());
    assert(to <= l.here());
    for (l.returns.used()) |r| {
        if (from <= r and r < to) return true;
    }
    return false;
}

/// Move the late hints, in order, to `at`: the function's hints are one run, in code order, so
/// the run is rewritten in place. A late hint lies past `at`, so it is read before its
/// instruction's run is rewritten.
fn reorder(l: *Lowerer, at: Position) Error!void {
    const count = l.here();
    const first = l.code.items[l.code_start].hints_start;
    var expected = first;
    for (l.code.items[l.code_start..][0..count]) |code| {
        assert(code.hints_start == expected);
        expected += code.hints_count;
    }
    assert(expected == l.hints.count);
    const sites = l.hoist_sites.used();
    l.hoist_hints.truncate(0);
    var cursor: u32 = 0;
    var instruction: u32 = 0;
    while (instruction < count) : (instruction += 1) {
        const start = l.hoist_hints.count;
        for (hints_of(l, instruction), 0..) |h, index| {
            if (instruction == at.instruction and index == at.hint) try push_lates(l);
            const here: Position = .{ .instruction = instruction, .hint = @intCast(index) };
            while (cursor < sites.len and before(position(&sites[cursor]), here)) cursor += 1;
            const late = cursor < sites.len and sites[cursor].late and
                sites[cursor].instruction == instruction and sites[cursor].hint == index;
            if (!late) try l.hoist_hints.push(h);
        }
        const code = &l.code.items[l.code_start + instruction];
        if (instruction == at.instruction and at.hint == code.hints_count) try push_lates(l);
        code.hints_count = l.hoist_hints.count - start;
        code.hints_start = first + start;
    }
    const total = l.hoist_hints.count;
    assert(first + total == l.hints.count);
    @memcpy(l.hints.items[first..][0..total], l.hoist_hints.used());
}

fn push_lates(l: *Lowerer) Error!void {
    for (l.hoist_sites.used()) |*site| {
        if (site.late) try l.hoist_hints.push(hints_of(l, site.instruction)[site.hint]);
    }
    assert(l.hoist_hints.count <= l.hints.count);
}

/// Whether some run executes instruction `a`, then goes on to instruction `b`: they are in no two
/// arms of one branch, and no `return` that every run through `a` takes lies between them.
/// Upstream: `runs_on_to`.
fn runs_on_to(l: *const Lowerer, a: u32, b: u32) bool {
    const path_a = l.code_paths.items[a];
    if (apart(l, path_a, l.code_paths.items[b])) return false;
    for (l.returns.used()) |r| {
        if (a <= r and r < b and holds(l, l.code_paths.items[r], path_a)) return false;
    }
    assert(a <= l.here());
    return true;
}

/// Whether the paths to `a` and `b` first differ in two arms of one branch.
fn apart(l: *const Lowerer, a: u32, b: u32) bool {
    const nodes = l.paths.items;
    var x = a;
    var y = b;
    while (nodes[x].depth > nodes[y].depth) x = nodes[x].parent;
    while (nodes[y].depth > nodes[x].depth) y = nodes[y].parent;
    // One path leads on from the other.
    if (x == y) return false;
    // The depth bounds the climb.
    while (nodes[x].parent != nodes[y].parent) {
        assert(nodes[x].depth > 0);
        x = nodes[x].parent;
        y = nodes[y].parent;
    }
    assert(x != y);
    return nodes[x].branch == nodes[y].branch;
}

/// Whether the path to `outer` is a prefix of the path to `inner`.
fn holds(l: *const Lowerer, outer: u32, inner: u32) bool {
    const nodes = l.paths.items;
    var x = inner;
    while (nodes[x].depth > nodes[outer].depth) x = nodes[x].parent;
    assert(nodes[x].depth <= nodes[outer].depth);
    return x == outer;
}

/// Whether every run reaching `at` has written `cell`: an argument, a cell a hint at `at` before
/// the late one writes, or one the code before `at` writes on every run. Upstream: the `written`
/// set of `hoist_heap_bufs`.
fn written_at(l: *Lowerer, at: Position, cell: Off) Error!bool {
    if (cell >= 2 and cell < 2 + l.arg_cells) return true;
    for (hints_of(l, at.instruction)[0..at.hint]) |h| {
        if (hint_writes(h, cell)) return true;
    }
    assert(at.instruction < l.here());
    return written_on_every_run(l, at.instruction, cell);
}

const flag_present = 1;
const flag_writes = 2;

/// Whether every run through `code[0..end]` writes `cell`: an instruction outside every branch
/// does, or every arm of a branch there does. Upstream: `written_in`, for one cell.
fn written_on_every_run(l: *Lowerer, end: u32, cell: Off) Error!bool {
    const nodes = l.paths.items[0..l.paths.count];
    l.hoist_flags.truncate(0);
    _ = try l.hoist_flags.reserve(l.paths.count);
    const flags = l.hoist_flags.used();
    @memset(flags, 0);
    var top = false;
    var instruction: u32 = 0;
    while (instruction < end) : (instruction += 1) {
        const node = l.code_paths.items[instruction];
        var up = node;
        while (up != root_node and (flags[up] & flag_present) == 0) : (up = nodes[up].parent) {
            flags[up] |= flag_present;
        }
        if (!writes(l, instruction, cell)) continue;
        if (node == root_node) top = true else flags[node] |= flag_writes;
    }
    // A branch was numbered after the one holding it, so its arms are settled first.
    var branch = l.branches.count;
    while (branch > 0) {
        branch -= 1;
        const b = l.branches.items[branch];
        const arms = l.arm_nodes.slice(b.arm_nodes_start, b.arms);
        const every = for (arms) |node| {
            if (node == no_node or flags[node] != (flag_present | flag_writes)) break false;
        } else true;
        if (!every) continue;
        if (b.parent == root_node) top = true else flags[b.parent] |= flag_writes;
    }
    assert(l.branches.count <= l.paths.count);
    return top;
}

/// Whether instruction `instruction` or a hint on it leaves `cell` written. Upstream: `touched`
/// and `hint_writes`.
fn writes(l: *const Lowerer, instruction: u32, cell: Off) bool {
    for (hints_of(l, instruction)) |h| {
        if (hint_writes(h, cell)) return true;
    }
    return touched(l.code.items[l.code_start + instruction].op, cell);
}

/// Whether `cell` is written once the instruction has run: one it writes on every run, or one it
/// reads, which both executors require written (an unwritten read fails in the Lean executor, and
/// in the Rust one is a read of zero that writes it). A `MUL` back-solves at most one operand, so
/// its three cells are written. A `DEREF` of mode `Cell` writes its frame cell only if its other
/// side is written, and a slot's destination is not counted for the same reason. A `JUMP` at depth
/// `0` may be a branch's exit, which not every run reaches, so its cells are not counted.
/// Upstream: `touched`.
fn touched(op: ir.LOp, cell: Off) bool {
    return switch (op) {
        .set => |s| s.o == cell,
        .xor, .mul => |t| t.a == cell or t.b == cell or t.c == cell,
        .solve => |s| s.x == cell or s.b == cell or s.c == cell,
        .copy => |c| c.src == cell or c.one == cell or c.dst == cell,
        .deref => |d| d.o1 == cell,
        .slot => |s| s.x == cell,
        .jump => false,
        .keccak => |k| cell >= k.out and cell - k.out < k.flags.written(),
    };
}

/// Whether a hint writes frame cell `cell`, of those a `HeapBuf` size may be.
/// Upstream: `hint_writes`.
fn hint_writes(h: ir.Hint, cell: Off) bool {
    const resolved = switch (h) {
        .resolved => |r| r,
        else => return false,
    };
    const run: struct { base: u32, len: u32 } = switch (resolved) {
        .witness_stack => |w| .{ .base = w.base, .len = w.len },
        .field_limbs => |f| .{ .base = f.base, .len = f.len },
        .log2_ceil => |c| .{ .base = c.dst, .len = 1 },
        .inverse => |i| .{ .base = i.dst, .len = 1 },
        .bit_decompose => |b| switch (b.bits) {
            .stack => |base| .{ .base = base, .len = b.nbits },
            .heap => return false,
        },
        .bit_decompose_exp => |b| switch (b.bits) {
            .stack => |base| .{ .base = base, .len = b.nbits },
            .heap => return false,
        },
        .digit_decompose_exp => |d| switch (d.dst) {
            .stack => |base| .{ .base = base, .len = d.ndigits },
            .heap => return false,
        },
        .windows_exp => |w| switch (w.dest) {
            .stack => |base| .{ .base = base + w.at, .len = w.count },
            .heap => return false,
        },
        else => return false,
    };
    return cell >= run.base and cell - run.base < run.len;
}

/// The `k` with `g^k` in `cell` by a `SET` at depth `0` before instruction `end`, if the first
/// constant `SET` to it there is a small g-power. Upstream: `constant_exponent`.
fn constant_exponent(l: *const Lowerer, cell: Off, end: u32) ?u32 {
    var instruction: u32 = 0;
    const value = while (instruction < end) : (instruction += 1) {
        if (l.code_paths.items[instruction] != root_node) continue;
        const op = l.code.items[l.code_start + instruction].op;
        if (op != .set or op.set.o != cell or op.set.k != .constant) continue;
        break op.set.k.constant;
    } else return null;
    const k = eval_file.small_gpow(l, value) orelse return null;
    assert(k <= lower.fold_max);
    return @intCast(k);
}
