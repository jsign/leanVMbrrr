//! Which logical CPUs the pool pins its workers to: one per physical core.
//!
//! Two hardware threads of one core share its execution units, so a second worker there adds
//! little to a prover whose kernels already fill them, and it halves the cache each one sees.
//!
//! Upstream: `crates/experimental_prover/parallel/src/topology.rs`, which counts the physical
//! cores of `Cpus_allowed_list` but does not pin to them.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const assert = stdx.assert;
const linux = std.os.linux;

/// The kernel's affinity mask holds this many CPUs.
pub const cpus_max = linux.CPU_SETSIZE * 8;
const path_bytes_max = 96;
const list_bytes_max = 256;

comptime {
    assert(builtin.os.tag == .linux);
    assert(cpus_max == 1024);
}

/// One hardware thread of each physical core this process may run on, the lowest-numbered one
/// it is allowed, ascending, written to `target`. With more cores than `target` holds, the first
/// ones are returned.
pub fn physical_cpus(io: std.Io, target: []u32) ![]u32 {
    assert(target.len > 0);
    var allowed: linux.cpu_set_t = @splat(0);
    if (linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &allowed) != 0) {
        return error.AffinityUnavailable;
    }

    var count: u32 = 0;
    for (0..cpus_max) |cpu_index| {
        const cpu: u32 = @intCast(cpu_index);
        if (count == target.len) break;
        if (!is_allowed(&allowed, cpu)) continue;
        if (try first_allowed_sibling(io, &allowed, cpu) != cpu) continue;
        target[count] = cpu;
        count += 1;
    }
    if (count == 0) return error.NoCpu;
    assert(count <= target.len);
    return target[0..count];
}

fn is_allowed(allowed: *const linux.cpu_set_t, cpu: u32) bool {
    assert(cpu < cpus_max);
    const word_bits = @bitSizeOf(@TypeOf(allowed[0]));
    assert(cpu / word_bits < allowed.len);
    return (allowed[cpu / word_bits] >> @intCast(cpu % word_bits)) & 1 == 1;
}

/// The lowest-numbered allowed hardware thread of `cpu`'s core, from sysfs. `cpu` is allowed, so
/// there is one.
fn first_allowed_sibling(io: std.Io, allowed: *const linux.cpu_set_t, cpu: u32) !u32 {
    assert(cpu < cpus_max);
    assert(is_allowed(allowed, cpu));
    var path_buffer: [path_bytes_max]u8 = undefined;
    const path = std.fmt.bufPrint(
        &path_buffer,
        "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list",
        .{cpu},
    ) catch unreachable;

    var list_buffer: [list_bytes_max]u8 = undefined;
    const list = try std.Io.Dir.cwd().readFile(io, path, &list_buffer);
    const first = try first_allowed_in_list(allowed, std.mem.trim(u8, list, " \n"));
    // The list names `cpu` itself, which is allowed.
    if (first > cpu) return error.SiblingListMalformed;
    return first;
}

/// The lowest allowed CPU of a sysfs list such as `0,8`, `0-1` or `0-1,8-9`.
fn first_allowed_in_list(allowed: *const linux.cpu_set_t, list: []const u8) !u32 {
    assert(list.len <= list_bytes_max);
    var first: u32 = cpus_max;
    var ranges = std.mem.splitScalar(u8, list, ',');
    while (ranges.next()) |range| {
        const dash = std.mem.indexOfScalar(u8, range, '-');
        const low_text = if (dash) |index| range[0..index] else range;
        const high_text = if (dash) |index| range[index + 1 ..] else range;
        const low = std.fmt.parseInt(u32, low_text, 10) catch return error.SiblingListMalformed;
        const high = std.fmt.parseInt(u32, high_text, 10) catch return error.SiblingListMalformed;
        if (low > high or high >= cpus_max) return error.SiblingListMalformed;
        for (low..high + 1) |sibling_index| {
            const sibling: u32 = @intCast(sibling_index);
            if (is_allowed(allowed, sibling)) first = @min(first, sibling);
        }
    }
    if (first == cpus_max) return error.SiblingListMalformed;
    assert(first < cpus_max);
    return first;
}

test "topology: one CPU per core, each the first allowed thread of its core" {
    var buffer: [cpus_max]u32 = undefined;
    const cpus = try physical_cpus(std.testing.io, &buffer);
    try std.testing.expect(cpus.len >= 1);
    try std.testing.expect(cpus.len <= try std.Thread.getCpuCount());
    for (cpus, 0..) |cpu, index| {
        if (index > 0) try std.testing.expect(cpus[index - 1] < cpu);
    }

    // A short buffer takes the first cores.
    var short: [1]u32 = undefined;
    const first = try physical_cpus(std.testing.io, &short);
    try std.testing.expectEqual(cpus[0], first[0]);
}

test "topology: the sibling list is read in every form sysfs writes" {
    const all: linux.cpu_set_t = @splat(~@as(@TypeOf(@as(linux.cpu_set_t, undefined)[0]), 0));
    try std.testing.expectEqual(0, try first_allowed_in_list(&all, "0,8"));
    try std.testing.expectEqual(4, try first_allowed_in_list(&all, "4-5"));
    try std.testing.expectEqual(2, try first_allowed_in_list(&all, "2-3,10-11"));
    try std.testing.expectEqual(7, try first_allowed_in_list(&all, "7"));

    // Only CPUs 8 to 15 allowed: the second thread of each core stands for it.
    var upper: linux.cpu_set_t = @splat(0);
    upper[0] = 0xFF00;
    try std.testing.expectEqual(12, try first_allowed_in_list(&upper, "4,12"));
    try std.testing.expectEqual(9, try first_allowed_in_list(&upper, "1-2,9-10"));
    try std.testing.expectError(error.SiblingListMalformed, first_allowed_in_list(&upper, "4"));
    try std.testing.expectError(error.SiblingListMalformed, first_allowed_in_list(&all, "x"));
    try std.testing.expectError(error.SiblingListMalformed, first_allowed_in_list(&all, "5-4"));
    try std.testing.expectError(error.SiblingListMalformed, first_allowed_in_list(&all, "0-4096"));
}
