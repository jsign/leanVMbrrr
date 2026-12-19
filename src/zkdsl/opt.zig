//! Copy removal and frame compaction over lowered code, before resolution.
//!
//! Upstream: crates/zkdsl_compiler/src/opt.rs.

const std = @import("std");
const stdx = @import("../stdx.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const map_file = @import("map.zig");
const lower = @import("lower.zig");
const compile_file = @import("compile.zig");
const assert = stdx.assert;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const Lowered = compile_file.Lowered;
const LInstr = ir.LInstr;
const LOp = ir.LOp;
const Hint = ir.Hint;
const Off = ir.Off;

const no_ref = std.math.maxInt(u32);
const instr_max: u32 = 1 << 29;

pub const Limits = struct {
    code_max: u32,
    opt_cells_max: u32,
};

/// How an instruction names a cell. Upstream: `Role`.
pub const Role = enum(u3) { dest, use, deref_val, run, out_run };

pub const VisitRole = union(enum) {
    dest,
    use,
    deref_val,
    run: u32,
    out_run: u32,
};

pub const RefEntry = struct {
    instr_and_role: u32,
    next: u32,

    pub fn init(instr_idx: u32, r: Role, next_idx: u32) RefEntry {
        assert(instr_idx < instr_max);
        assert(@backingInt(r) <= @backingInt(Role.out_run));
        return .{
            .instr_and_role = (instr_idx << 3) | @as(u32, @backingInt(r)),
            .next = next_idx,
        };
    }

    pub fn instr(entry: RefEntry) u32 {
        assert((entry.instr_and_role >> 3) < instr_max);
        assert((entry.instr_and_role & 7) <= @backingInt(Role.out_run));
        return entry.instr_and_role >> 3;
    }

    pub fn role(entry: RefEntry) Role {
        assert((entry.instr_and_role & 7) <= @backingInt(Role.out_run));
        assert((entry.instr_and_role >> 3) < instr_max);
        return @fromBackingInt(@intCast(@as(u3, @truncate(entry.instr_and_role & 7))));
    }
};

/// Preallocated scratch buffers used across functions by the optimizer.
pub const Scratch = struct {
    dead: []bool,
    is_block_start: []bool,
    blocks: []u32,
    remap: []u32,
    head: []u32,
    hinted: []bool,
    touched: []bool,
    cell_map: []u32,
    entries: ast.Stack(RefEntry),

    pub fn init(
        target: *Scratch,
        allocator: std.mem.Allocator,
        limits: Limits,
        exhausted: *map_file.Exhausted,
    ) error{OutOfMemory}!void {
        assert(limits.code_max > 0);
        assert(limits.opt_cells_max > 0);
        target.dead = try allocator.alloc(bool, limits.code_max);
        target.is_block_start = try allocator.alloc(bool, @as(u64, limits.code_max) + 1);
        target.blocks = try allocator.alloc(u32, @as(u64, limits.code_max) + 1);
        target.remap = try allocator.alloc(u32, @as(u64, limits.code_max) + 1);
        target.head = try allocator.alloc(u32, limits.opt_cells_max);
        target.hinted = try allocator.alloc(bool, limits.opt_cells_max);
        target.touched = try allocator.alloc(bool, limits.opt_cells_max);
        target.cell_map = try allocator.alloc(u32, limits.opt_cells_max);
        try target.entries.init(allocator, .{
            .count_max = 4 * limits.code_max,
            .limit = "opt_refs_max",
            .exhausted = exhausted,
        });
        assert(target.entries.items.len == 4 * limits.code_max);
    }
};

/// Remove copies and compact frames, adjusting jump-table `at` indices as code shrinks.
/// Upstream: `optimize`.
pub fn optimize(l: *Lowerer, output: *compile_file.Output) Error!void {
    assert(l.code.count <= l.code.items.len);
    assert(output.lowered.count <= output.lowered.items.len);
    for (output.lowered.used()) |*low| {
        const code = l.code.items[low.code_start..][0..low.code_len];
        if (low.fixed) {
            store_next_frame_copies(code, low.frame_size, null);
        } else {
            try optimize_fn(&output.opt, l, low, code);
        }
    }
}

fn optimize_fn(scratch: *Scratch, l: *Lowerer, low: *Lowered, code: []LInstr) Error!void {
    assert(code.len <= scratch.dead.len);
    assert(code.len < instr_max);
    const dead = scratch.dead[0..code.len];
    @memset(dead, false);
    const blocks = build_block_starts(scratch, l, low.name, code);
    for (0..code.len + 1) |_| {
        if (!try remove_copies(scratch, l, low, code, dead, blocks)) break;
    } else unreachable;
    store_next_frame_copies(code, low.frame_size, dead);
    drop_dead(scratch, l, low, code, dead);
    try compact(scratch, l, low, code[0..low.code_len]);
}

fn build_block_starts(
    scratch: *Scratch,
    l: *const Lowerer,
    fn_name: ast.Sym,
    code: []const LInstr,
) []const u32 {
    const flags = scratch.is_block_start[0 .. code.len + 1];
    @memset(flags, false);
    flags[0] = true;
    for (l.slots.used()) |slot| {
        if (slot == .at and slot.at.name == fn_name) {
            assert(slot.at.index <= code.len);
            flags[slot.at.index] = true;
        }
    }
    for (code, 0..) |ins, index| {
        switch (ins.op) {
            .set => |s| if (s.k == .local) {
                assert(s.k.local <= code.len);
                flags[s.k.local] = true;
            },
            .jump => flags[index + 1] = true,
            else => {},
        }
    }
    var count: u32 = 0;
    for (flags, 0..) |is_start, index| {
        if (!is_start) continue;
        scratch.blocks[count] = @intCast(index);
        count += 1;
    }
    assert(count >= 1);
    return scratch.blocks[0..count];
}

fn block_end(blocks: []const u32, instr_idx: u32, len: u32) u32 {
    assert(blocks.len >= 1);
    assert(instr_idx < len);
    var lo: u32 = 0;
    var hi: u32 = @intCast(blocks.len);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (blocks[mid] <= instr_idx) lo = mid + 1 else hi = mid;
    }
    return if (lo < blocks.len) blocks[lo] else len;
}

fn remove_copies(
    scratch: *Scratch,
    l: *Lowerer,
    low: *const Lowered,
    code: []LInstr,
    dead: []bool,
    blocks: []const u32,
) Error!bool {
    assert(dead.len == code.len);
    const fs = low.frame_size;
    const cap = try build_refs(scratch, l, fs, code, dead);
    @memset(scratch.touched[0..cap], false);
    var any = false;
    var i: u32 = 0;
    while (i < code.len) : (i += 1) {
        if (dead[i] or code[i].hints_count != 0 or code[i].op != .copy) continue;
        const s = code[i].op.copy.src;
        const d = code[i].op.copy.dst;
        if (s == d or scratch.touched[s] or scratch.touched[d]) continue;
        if (writers(scratch, d, false) != 1) continue;
        const from, const to = copy_rewrite(scratch, low, blocks, .{
            .i = i,
            .len = @intCast(code.len),
            .s = s,
            .d = d,
        }) orelse continue;
        try rename_cell(scratch, code, from, to);
        dead[i] = true;
        scratch.touched[s] = true;
        scratch.touched[d] = true;
        any = true;
    }
    return any;
}

const RewriteChoice = struct { i: u32, len: u32, s: Off, d: Off };

fn copy_rewrite(
    scratch: *const Scratch,
    low: *const Lowered,
    blocks: []const u32,
    choice: RewriteChoice,
) ?[2]Off {
    assert(choice.i < choice.len);
    assert(blocks.len >= 1);
    const s = choice.s;
    const d = choice.d;
    const end = block_end(blocks, choice.i, choice.len);
    const prop = !is_pinned(scratch, low, d) and d < low.frame_size and
        can_propagate(scratch, d, choice.i, end);
    if (prop) return .{ d, s };
    const retarget = !scratch.hinted[d] and !low.caller_writes(d) and
        can_retarget_dest(scratch, d, choice.i) and writers(scratch, s, true) == 1 and
        !is_pinned(scratch, low, s) and s < low.frame_size;
    if (retarget) return .{ s, d };
    return null;
}

fn is_pinned(scratch: *const Scratch, low: *const Lowered, cell: Off) bool {
    assert(cell < scratch.head.len);
    assert(scratch.hinted.len == scratch.head.len);
    return cell < low.keep or scratch.hinted[cell] or in_run(scratch, cell);
}

fn in_run(scratch: *const Scratch, cell: Off) bool {
    assert(cell < scratch.head.len);
    assert(scratch.entries.count <= scratch.entries.items.len);
    var cur = scratch.head[cell];
    while (cur != no_ref) {
        const e = scratch.entries.items[cur];
        const r = e.role();
        if (r == .run or r == .out_run) return true;
        cur = e.next;
    }
    return false;
}

fn writers(scratch: *const Scratch, cell: Off, deref: bool) u32 {
    assert(cell < scratch.head.len);
    assert(scratch.entries.count <= scratch.entries.items.len);
    var count: u32 = 0;
    var cur = scratch.head[cell];
    while (cur != no_ref) {
        const e = scratch.entries.items[cur];
        const r = e.role();
        if (r == .dest or r == .out_run or (deref and r == .deref_val)) count += 1;
        cur = e.next;
    }
    return count;
}

fn can_propagate(scratch: *const Scratch, cell: Off, copy_idx: u32, end: u32) bool {
    assert(cell < scratch.head.len);
    assert(copy_idx < end);
    var cur = scratch.head[cell];
    while (cur != no_ref) {
        const e = scratch.entries.items[cur];
        const j = e.instr();
        const r = e.role();
        if (j != copy_idx) {
            if (j <= copy_idx or j >= end) return false;
            if (r != .use and r != .deref_val) return false;
        }
        cur = e.next;
    }
    return true;
}

fn can_retarget_dest(scratch: *const Scratch, cell: Off, copy_idx: u32) bool {
    assert(cell < scratch.head.len);
    assert(copy_idx < instr_max);
    var cur = scratch.head[cell];
    while (cur != no_ref) {
        const e = scratch.entries.items[cur];
        if (e.instr() != copy_idx and e.role() != .run) return false;
        cur = e.next;
    }
    return true;
}

fn rename_cell(scratch: *const Scratch, code: []LInstr, from: Off, to: Off) Error!void {
    assert(from != to);
    assert(from < scratch.head.len);
    const RenameCtx = struct {
        from: Off,
        to: Off,
        fn on_op(self: @This(), cell: *Off, _: VisitRole) Error!void {
            assert(self.from != self.to);
            if (cell.* == self.from) cell.* = self.to;
        }
    };
    const rctx: RenameCtx = .{ .from = from, .to = to };
    var cur = scratch.head[from];
    while (cur != no_ref) {
        const e = scratch.entries.items[cur];
        try visit_op(&code[e.instr()].op, rctx, RenameCtx.on_op);
        cur = e.next;
    }
}

fn store_next_frame_copies(code: []LInstr, frame_size: u32, dead: ?[]const bool) void {
    assert(frame_size >= 2);
    assert(dead == null or dead.?.len == code.len);
    const n: u32 = @intCast(code.len);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (dead != null and dead.?[i]) continue;
        const copy_op = switch (code[i].op) {
            .copy => |c| c,
            else => continue,
        };
        if (copy_op.dst < frame_size) continue;
        var j = i + 1;
        while (j < n) : (j += 1) {
            if (dead != null and dead.?[j]) continue;
            if (code[j].op == .copy and code[j].op.copy.dst >= frame_size) continue;
            break;
        }
        if (j < n and code[j].op == .jump) {
            code[i].op = .{ .deref = .{
                .o1 = code[j].op.jump.of,
                .o2 = copy_op.dst - frame_size,
                .o3 = copy_op.src,
                .mode = .cell,
            } };
        }
    }
}

fn drop_dead(
    scratch: *Scratch,
    l: *Lowerer,
    low: *Lowered,
    code: []LInstr,
    dead: []const bool,
) void {
    assert(dead.len == code.len);
    const has_dead = for (dead) |d| {
        if (d) break true;
    } else false;
    if (!has_dead) return;
    var k: u32 = 0;
    for (dead, 0..) |d, i| {
        scratch.remap[i] = k;
        if (!d) {
            code[k] = code[i];
            k += 1;
        }
    }
    scratch.remap[code.len] = k;
    for (code[0..k]) |*ins| {
        if (ins.op == .set and ins.op.set.k == .local) {
            ins.op.set.k = .{ .local = scratch.remap[ins.op.set.k.local] };
        }
    }
    for (l.slots.used()) |*slot| {
        if (slot.* == .at and slot.at.name == low.name) {
            slot.at.index = scratch.remap[slot.at.index];
        }
    }
    low.code_len = k;
    assert(k < code.len);
}

fn compact(scratch: *Scratch, l: *Lowerer, low: *Lowered, code: []LInstr) Error!void {
    assert(low.keep <= low.frame_size);
    const fs = low.frame_size;
    _ = try build_refs(scratch, l, fs, code, null);
    var next: u32 = 0;
    var c: u32 = 0;
    while (c < fs) : (c += 1) {
        if (c < low.keep or scratch.head[c] != no_ref or scratch.hinted[c]) {
            scratch.cell_map[c] = next;
            next += 1;
        }
    }
    const RemapCtx = struct {
        map: []const u32,
        fs: u32,
        next: u32,
        fn on_cell(self: @This(), cell: *Off) Error!void {
            assert(self.next <= self.fs);
            cell.* = if (cell.* < self.fs) self.map[cell.*] else self.next + (cell.* - self.fs);
        }
        fn on_op(self: @This(), cell: *Off, _: VisitRole) Error!void {
            try self.on_cell(cell);
        }
        fn on_hint(self: @This(), cell: *Off, _: u32) Error!void {
            try self.on_cell(cell);
        }
    };
    const rctx: RemapCtx = .{ .map = scratch.cell_map, .fs = fs, .next = next };
    for (code) |*ins| {
        for (l.hints.items[ins.hints_start..][0..ins.hints_count]) |*h| {
            try visit_hint(h, rctx, RemapCtx.on_hint);
        }
        try visit_op(&ins.op, rctx, RemapCtx.on_op);
    }
    low.frame_size = next;
    assert(next <= fs);
}

fn build_refs(
    scratch: *Scratch,
    l: *Lowerer,
    frame_size: u32,
    code: []LInstr,
    dead: ?[]const bool,
) Error!u32 {
    assert(dead == null or dead.?.len == code.len);
    const CapCtx = struct {
        cap: *u32,
        fn on_op(self: @This(), cell: *Off, r: VisitRole) Error!void {
            const len: u32 = switch (r) {
                .run => |n| n,
                .out_run => |n| n,
                else => 1,
            };
            const end = cell.* +| @max(len, 1);
            if (end > self.cap.*) self.cap.* = end;
        }
        fn on_hint(self: @This(), cell: *Off, len: u32) Error!void {
            const end = cell.* +| @max(len, 1);
            if (end > self.cap.*) self.cap.* = end;
        }
    };
    var cap = frame_size;
    const cap_ctx: CapCtx = .{ .cap = &cap };
    for (code, 0..) |*ins, i| {
        if (dead != null and dead.?[i]) continue;
        for (l.hints.items[ins.hints_start..][0..ins.hints_count]) |*h| {
            try visit_hint(h, cap_ctx, CapCtx.on_hint);
        }
        try visit_op(&ins.op, cap_ctx, CapCtx.on_op);
    }
    if (cap > scratch.head.len) return l.context.exhausted.fail("opt_cells_max");
    @memset(scratch.head[0..cap], no_ref);
    @memset(scratch.hinted[0..cap], false);
    scratch.entries.truncate(0);
    try fill_refs(scratch, l, code, dead);
    return cap;
}

fn fill_refs(
    scratch: *Scratch,
    l: *Lowerer,
    code: []LInstr,
    dead: ?[]const bool,
) Error!void {
    assert(dead == null or dead.?.len == code.len);
    const FillCtx = struct {
        scratch: *Scratch,
        instr_idx: u32,
        fn on_op(self: @This(), cell: *Off, vr: VisitRole) Error!void {
            switch (vr) {
                .run => |n| try push_run_refs(self.scratch, self.instr_idx, cell.*, n, .run),
                .out_run => |n| try push_run_refs(
                    self.scratch,
                    self.instr_idx,
                    cell.*,
                    n,
                    .out_run,
                ),
                .dest => try push_ref(self.scratch, cell.*, self.instr_idx, .dest),
                .use => try push_ref(self.scratch, cell.*, self.instr_idx, .use),
                .deref_val => try push_ref(self.scratch, cell.*, self.instr_idx, .deref_val),
            }
        }
        fn on_hint(self: @This(), cell: *Off, len: u32) Error!void {
            const end = cell.* + @max(len, 1);
            @memset(self.scratch.hinted[cell.*..end], true);
        }
    };
    var i: u32 = 0;
    while (i < code.len) : (i += 1) {
        if (dead != null and dead.?[i]) continue;
        const ins = &code[i];
        const ctx: FillCtx = .{ .scratch = scratch, .instr_idx = i };
        for (l.hints.items[ins.hints_start..][0..ins.hints_count]) |*h| {
            try visit_hint(h, ctx, FillCtx.on_hint);
        }
        try visit_op(&ins.op, ctx, FillCtx.on_op);
    }
    assert(scratch.entries.count <= scratch.entries.items.len);
}

fn push_ref(scratch: *Scratch, cell: Off, instr_idx: u32, r: Role) Error!void {
    assert(cell < scratch.head.len);
    const idx = scratch.entries.count;
    try scratch.entries.push(RefEntry.init(instr_idx, r, scratch.head[cell]));
    scratch.head[cell] = idx;
}

fn push_run_refs(scratch: *Scratch, instr_idx: u32, base: Off, len: u32, r: Role) Error!void {
    assert(r == .run or r == .out_run);
    assert(base + len <= scratch.head.len);
    var c = base;
    while (c < base + len) : (c += 1) try push_ref(scratch, c, instr_idx, r);
}

fn visit_op(
    op: *LOp,
    ctx: anytype,
    comptime cb: fn (@TypeOf(ctx), *Off, VisitRole) Error!void,
) Error!void {
    assert(@intFromPtr(op) != 0);
    switch (op.*) {
        .set => |*s| try cb(ctx, &s.o, .dest),
        .xor, .mul => |*t| {
            try cb(ctx, &t.a, .use);
            try cb(ctx, &t.b, .use);
            try cb(ctx, &t.c, .dest);
        },
        .copy => |*c| {
            try cb(ctx, &c.src, .use);
            try cb(ctx, &c.one, .use);
            try cb(ctx, &c.dst, .dest);
        },
        .solve => |*s| {
            try cb(ctx, &s.x, .dest);
            try cb(ctx, &s.b, .use);
            try cb(ctx, &s.c, .use);
        },
        .deref => |*d| {
            try cb(ctx, &d.o1, .use);
            if (d.mode == .cell) try cb(ctx, &d.o3, .deref_val);
        },
        .jump => |*j| {
            try cb(ctx, &j.oc, .use);
            try cb(ctx, &j.od, .use);
            try cb(ctx, &j.of, .use);
        },
        .slot => |*s| {
            try cb(ctx, &s.x, .use);
            try cb(ctx, &s.dst, .dest);
        },
        .keccak => |*k| try visit_keccak(k, ctx, cb),
    }
    assert(@intFromPtr(op) != 0);
}

fn visit_keccak(
    k: *isa.Op.Keccak,
    ctx: anytype,
    comptime cb: fn (@TypeOf(ctx), *Off, VisitRole) Error!void,
) Error!void {
    assert(k.m.len == 4);
    for (&k.m) |*x| try cb(ctx, x, .use);
    try cb(ctx, &k.tail, .{ .run = 4 });
    try cb(ctx, &k.b8, .use);
    try cb(ctx, &k.cap, .{ .run = isa.cap_cells });
    for (&k.x) |*slot| try cb(ctx, slot, .{ .run = 2 });
    const written = k.flags.written();
    try cb(ctx, &k.out, .{ .out_run = written });
    assert(written <= isa.state_cells);
}

fn visit_bits(
    b: *isa.BitsDest,
    len: u32,
    ctx: anytype,
    comptime cb: fn (@TypeOf(ctx), *Off, u32) Error!void,
) Error!void {
    assert(@intFromPtr(b) != 0);
    assert(len < instr_max);
    switch (b.*) {
        .stack => |*base| try cb(ctx, base, len),
        .heap => |*ptr| try cb(ctx, ptr, 1),
    }
}

fn visit_hint(
    h: *Hint,
    ctx: anytype,
    comptime cb: fn (@TypeOf(ctx), *Off, u32) Error!void,
) Error!void {
    assert(@intFromPtr(h) != 0);
    switch (h.*) {
        .next_frame_address => {},
        .alloc_loop_frames => |*a| {
            try cb(ctx, &a.ptr, 1);
            if (a.count == .bound) try cb(ctx, &a.count.bound.cell, 1);
        },
        .alloc_frame => |*a| try cb(ctx, &a.ptr, 1),
        .alloc_buffer => |*a| try cb(ctx, &a.ptr, 1),
        .alloc_arm => |*a| {
            try cb(ctx, &a.ptr, 1);
            try cb(ctx, &a.sel, 1);
        },
        .alloc_buffer_dyn => |*a| {
            try cb(ctx, &a.ptr, 1);
            try cb(ctx, &a.size, 1);
        },
        .resolved => |*r| try visit_resolved_hint(r, ctx, cb),
    }
    assert(@intFromPtr(h) != 0);
}

fn visit_resolved_hint(
    r: *isa.RHint,
    ctx: anytype,
    comptime cb: fn (@TypeOf(ctx), *Off, u32) Error!void,
) Error!void {
    assert(@intFromPtr(r) != 0);
    switch (r.*) {
        .frame_address => unreachable,
        .alloc_frames => |*a| {
            try cb(ctx, &a.ptr, 1);
            try cb(ctx, &a.end, 1);
        },
        .alloc => |*a| try cb(ctx, &a.ptr, 1),
        .cell_address => |*c| {
            try cb(ctx, &c.ptr, 1);
            try cb(ctx, &c.cell, 1);
        },
        .alloc_dyn => |*a| {
            try cb(ctx, &a.ptr, 1);
            try cb(ctx, &a.size, 1);
        },
        .alloc_arm => |*a| {
            try cb(ctx, &a.ptr, 1);
            try cb(ctx, &a.sel, 1);
        },
        .witness_stack => |*w| try cb(ctx, &w.base, w.len),
        .witness_heap => |*w| try cb(ctx, &w.ptr, 1),
        .log2_ceil => |*c| {
            try visit_bits(&c.bits, c.nbits, ctx, cb);
            try cb(ctx, &c.dst, 1);
        },
        inline .bit_decompose, .bit_decompose_exp => |*b| {
            try cb(ctx, &b.value, 1);
            try visit_bits(&b.bits, b.nbits, ctx, cb);
        },
        .digit_decompose_exp => |*d| {
            try cb(ctx, &d.value, 1);
            try visit_bits(&d.dst, d.ndigits, ctx, cb);
            if (d.start_cell != null) try cb(ctx, &d.start_cell.?, 1);
        },
        .windows_exp => |*w| {
            try cb(ctx, &w.value, 1);
            try visit_bits(&w.dest, w.at + w.count, ctx, cb);
        },
        .field_limbs => |*f| {
            try cb(ctx, &f.value, 1);
            try cb(ctx, &f.base, f.len);
        },
        .inverse => |*i| {
            try cb(ctx, &i.value, 1);
            try cb(ctx, &i.dst, 1);
        },
        .print => |*p| try cb(ctx, &p.cell, 1),
    }
    assert(@intFromPtr(r) != 0);
}
