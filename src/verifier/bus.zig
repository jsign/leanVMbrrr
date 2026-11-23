//! Bus balance and decomposition, then the table sumcheck.
//!
//! Upstream: `crates/verifier/src/bus.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const sponge = @import("../sponge.zig");
const layout_file = @import("layout.zig");
const multilinear = @import("multilinear.zig");
const transcript_file = @import("transcript.zig");
const keccak_gkr = @import("keccak_gkr.zig");
const verifier = @import("verifier.zig");
const Bytecode = @import("bytecode.zig").Bytecode;
const assert = stdx.assert;
const E = field.E;
const Layout = layout_file.Layout;
const BusBlock = layout_file.BusBlock;
const BlockForm = layout_file.BlockForm;
const Form = layout_file.Form;
const Placement = multilinear.Placement;
const Transcript = transcript_file.Transcript;
const sumcheck = transcript_file.sumcheck;
const grinding_bits = sponge.grinding_bits;
const Error = verifier.Error;

const bus_bits = constants.bus_bits;
const bus_slots = constants.bus_slots;
const tables_count = layout_file.tables_count;
/// The trees the bus GKR batches, in its order: push, pull, then the count tree, weighing the
/// count alone at `beta = 0`. Upstream: N_TREES.
pub const trees_count = constants.bus_trees_count;

/// The blocks no table owns, stacked first on the push and pull sides: boundary state, memory,
/// bytecode.
const framework_blocks_count = 3;
/// The deepest leaf cube of a side: every block at the largest size a proof announces.
pub const depth_max = constants.table_log_max +
    stdx.log2_ceil(framework_blocks_count + layout_file.push_blocks_count);
/// The most variables the point of the stacked bytecode has: an instruction, then a tuple slot.
pub const bytecode_point_max = constants.bytecode_log_max + bus_bits;
/// The claims a walk makes on columns: the four framework columns at the bus point, every
/// table column at its table's point, the two public-input lines, and the Keccak reduction's
/// committed outputs.
pub const column_claims_max = 4 + layout_file.table_columns_count + 2 + 1;

comptime {
    assert(trees_count == 3);
    assert(depth_max == 36);
    assert(depth_max < 64);
    assert(constants.memory_log_max <= constants.table_log_max);
    assert(constants.bytecode_log_max <= constants.table_log_max);
    // A GKR round is `eq` times a product of four lines, degree five, and grinds for it. In the
    // last layer its challenge is also a coordinate of zeta, which the table sumcheck's
    // zerocheck reads, one more: six, as many bits.
    assert(grinding_bits(4 + 1 + 1) == grinding_bits(4 + 1));
    // The zerocheck reads at least zeta's first two coordinates, the last layer's `y`.
    assert(constants.keccak_steps_log_min >= 2);
    // A table sumcheck round is degree three and grinds for it. A challenge that is also a
    // coordinate of the KECCAK table's point, at which the Keccak reduction pins the committed
    // middle states, adds one: four, as many bits.
    assert(grinding_bits(3 + 1) == grinding_bits(3));
}

/// The grind before the fingerprint `(weights, beta)`: unequal push and pull multisets pass the
/// product check with probability at most `2^mu / |E|`, `mu` the push depth.
pub fn bus_grinding_bits(mu: u32) u32 {
    assert(mu < 128);
    const result = grinding_bits(@as(u128, 1) << @intCast(mu));
    assert(result <= mu);
    return result;
}

/// The scalars the bus reads at a push depth of `depth`: the fingerprint's grind, the GKR (two
/// roots, then per layer its rounds, every tree's children and the grinds), the four framework
/// columns, then the bytecode's share, its sumcheck and the evaluation it ends on.
pub fn stream_scalars(depth: u32) u32 {
    assert(depth >= 1);
    assert(depth <= depth_max);
    var scalars: u32 = transcript_file.grind_scalars(bus_grinding_bits(depth)) + 2;
    var layer = depth;
    for (0..depth_max) |_| {
        if (layer == 0) break;
        const step: u32 = if (layer % 2 == 1) 1 else 2;
        const children = @as(u32, 1) << @intCast(step);
        scalars += transcript_file.grind_scalars(grinding_bits(trees_count - 1));
        scalars += transcript_file.sumcheck_scalars(.{
            .rounds = depth - layer,
            .count = children + 1,
            .eq_factor = true,
        });
        scalars += trees_count * children;
        const last = layer == step;
        scalars += transcript_file.grind_scalars(grinding_bits(step << @intFromBool(last)));
        layer -= step;
    }
    assert(layer == 0);
    const share = transcript_file.sumcheck_scalars(.{
        .rounds = bus_bits,
        .count = 3,
        .eq_factor = false,
    });
    return scalars + 4 + 1 + share + 1;
}

/// The count tree's root, and the trees' leaf values at the point the GKR ends on.
const GrandProducts = struct { count: E, values: [trees_count]E };

/// The batched GKR over the trees. The stream: the push and pull trees' one root, then the count
/// root; then each layer from the root down: a grind and the combiner, the sumcheck rounds (each
/// its coefficients, its grind and its challenge), every tree's children, a grind and `y`. Leaves
/// the point zeta in `memory.point`.
fn verify_gkr_grand_products(
    memory: *Memory,
    depth: u32,
    transcript: *Transcript,
    diagnostics: *verifier.Diagnostics,
) Error!GrandProducts {
    assert(depth <= depth_max);
    const shared = try transcript.next_scalar();
    const count = try transcript.next_scalar();
    var values = [trees_count]E{ shared, shared, count };
    memory.point_count = 0;

    var layer = depth;
    // A layer takes at least one level.
    for (0..depth_max) |_| {
        if (layer == 0) break;
        // Two levels a step. An odd depth starts with one.
        const step: u32 = if (layer % 2 == 1) 1 else 2;
        const options: GkrLayer = .{ .step = step, .last = layer == step };
        gkr_layer(memory, transcript, options, &values) catch |err| {
            if (err == error.GkrLayer) diagnostics.gkr_layer = layer;
            return err;
        };
        // The layer wrote its point beside the one it read.
        memory.point_count += step;
        @memcpy(memory.point[0..memory.point_count], memory.point_next[0..memory.point_count]);
        layer -= step;
    }
    assert(layer == 0);
    assert(memory.point_count == depth);
    return .{ .count = count, .values = values };
}

/// How many levels a layer takes, and whether it is the last, which ends on the leaves.
const GkrLayer = struct { step: u32, last: bool };

/// One layer: the trees' claims `values` at `memory.point` become their children's at the point
/// written to `memory.point_next`, `y` then the sumcheck's `x`.
fn gkr_layer(
    memory: *Memory,
    transcript: *Transcript,
    options: GkrLayer,
    values: *[trees_count]E,
) Error!void {
    const step = options.step;
    assert(step == 1 or step == 2);
    assert(memory.point_count + step <= depth_max);
    const children_count = @as(u32, 1) << @intCast(step);
    // The combiner batches the trees' claims, degree `trees_count - 1` in it.
    try transcript.grind_check(grinding_bits(trees_count - 1));
    const combiner = transcript.sample();
    var claim = multilinear.poly_eval(values, combiner);
    // The product is degree `2^step`, so one more coefficient than that per round.
    const point = memory.point[0..memory.point_count];
    const next = memory.point_next[0 .. memory.point_count + step];
    claim = try sumcheck(
        transcript,
        .{ .claim = claim, .count = children_count + 1, .equalities = point },
        next[step..],
    );

    var children: [trees_count][4]E = undefined;
    for (&children) |*child| try transcript.next_scalars(child[0..children_count]);
    if (transcript.checked) {
        var products: [trees_count]E = undefined;
        for (&products, &children) |*product, *child| {
            product.* = E.one;
            for (child[0..children_count]) |value| product.* = product.multiply(value);
        }
        if (!claim.equal(multilinear.poly_eval(&products, combiner))) return error.GkrLayer;
    }

    // `y`: each child's multilinear is degree `step` in it. The last layer's are zeta's first
    // coordinates, which the table sumcheck's zerocheck also reads, `step` more.
    try transcript.grind_check(grinding_bits(step << @intFromBool(options.last)));
    const y = next[0..step];
    transcript.samples(y);
    var scratch: [4]E = undefined;
    for (values, &children) |*value, *child| {
        value.* = try multilinear.multilinear_eval(
            E,
            .{ .mle = child[0..children_count], .point = y, .scratch = &scratch },
        );
    }
}

/// Where a side's blocks sit in the stacked leaf cube. Split by kind because framework
/// coordinates are public, so the verifier evaluates their fingerprints outright, while a
/// table's stay symbolic until its sumcheck.
const BusLayout = struct {
    /// The log of the padded cube, so how many layers the side's GKR walks.
    depth: u32,
    /// The blocks no table owns, stacked first (none on the count side).
    framework: [framework_blocks_count]Placement,
    framework_count: u32,
    /// One per block a table owns, in the side's own block order.
    tables: [layout_file.push_blocks_count]Placement,
    tables_count: u32,
};

fn bus_layout(target: *BusLayout, framework_log_rows: []const u32, blocks: []const BusBlock) void {
    assert(framework_log_rows.len <= framework_blocks_count);
    assert(blocks.len <= layout_file.push_blocks_count);
    var sizes: [framework_blocks_count + layout_file.push_blocks_count]u32 = undefined;
    var offsets: [framework_blocks_count + layout_file.push_blocks_count]u64 = undefined;
    const count = framework_log_rows.len + blocks.len;
    assert(count >= 1);
    @memcpy(sizes[0..framework_log_rows.len], framework_log_rows);
    for (sizes[framework_log_rows.len..count], blocks) |*size, *block| size.* = block.log_rows;
    target.depth = multilinear.stack_offsets(sizes[0..count], offsets[0..count]);
    target.framework_count = @intCast(framework_log_rows.len);
    target.tables_count = @intCast(blocks.len);
    for (sizes[0..count], offsets[0..count], 0..) |size, offset, index| {
        const placement: Placement = .{ .variables = size, .index = offset };
        if (index < framework_log_rows.len) {
            target.framework[index] = placement;
        } else {
            target.tables[index - framework_log_rows.len] = placement;
        }
    }
    assert(target.depth <= depth_max);
}

pub const ColumnClaim = struct {
    column: u32,
    point: []const E,
    value: E,

    /// Null for a column nothing commits, whose claim never reaches the stack.
    pub fn on_stack(claim: *const ColumnClaim, layout: *const Layout) ?verifier.StackClaim {
        assert(claim.column < layout_file.columns_count);
        const placement = layout.placements[claim.column] orelse return null;
        assert(placement.variables == claim.point.len);
        return .{
            .weight = .{ .placed = .{ .placement = placement, .point = claim.point } },
            .value = claim.value,
        };
    }
};

/// The claims of a walk, in the order it makes them. Their points live in the walk's memory.
pub const ColumnClaims = struct {
    items: [column_claims_max]ColumnClaim,
    count: u32,

    pub fn push(claims: *ColumnClaims, claim: ColumnClaim) void {
        assert(claims.count < column_claims_max);
        assert(claim.column < layout_file.columns_count);
        assert(claim.point.len <= keccak_gkr.opening_point_max);
        claims.items[claims.count] = claim;
        claims.count += 1;
    }

    pub fn slice(claims: *const ColumnClaims) []const ColumnClaim {
        assert(claims.count <= column_claims_max);
        return claims.items[0..claims.count];
    }
};

/// What the bus works in, and what it leaves for the rest of the walk: the GKR point, the
/// bytecode's point, each table's forms and totals, then the tables' point and evaluations.
/// Upstream: `BusResult` and `TableEvaluations`.
pub const Memory = struct {
    push_layout: BusLayout,
    pull_layout: BusLayout,
    count_layout: BusLayout,
    /// The fingerprint: a weight per tuple slot.
    weights: [bus_slots]E,
    /// The GKR point zeta, which the table sumcheck reuses, and the buffer a layer writes the
    /// next one in.
    point: [depth_max]E,
    point_next: [depth_max]E,
    point_count: u32,
    /// Where the bytecode sumcheck leaves the stacked bytecode: zeta's low coordinates, then
    /// its point.
    bytecode_point: [bytecode_point_max]E,
    bytecode_point_count: u32,
    /// `forms[table][tree]`, a coefficient per monomial of the table.
    forms: [tables_count][trees_count][layout_file.monomials_max]E,
    /// What the tables owe each tree, derived.
    totals: [trees_count]E,
    /// The table sumcheck's point, a prefix of which is each table's, and every table's
    /// columns there, table after table.
    table_point: [constants.table_log_max]E,
    table_point_count: u32,
    evaluations: [layout_file.table_columns_count]E,

    pub fn point_slice(memory: *const Memory) []const E {
        assert(memory.point_count <= depth_max);
        return memory.point[0..memory.point_count];
    }

    pub fn bytecode_point_slice(memory: *const Memory) []const E {
        assert(memory.bytecode_point_count <= bytecode_point_max);
        return memory.bytecode_point[0..memory.bytecode_point_count];
    }

    /// A table's point: the low coordinates of the sumcheck's, as many as its height.
    pub fn table_point_slice(memory: *const Memory, log_height: u32) []const E {
        assert(log_height <= memory.table_point_count);
        return memory.table_point[0..log_height];
    }

    /// A table's columns at its point.
    pub fn table_evaluations(memory: *const Memory, opcode: u32) []const E {
        assert(opcode < tables_count);
        const base = layout_file.global_column_bases[opcode] - layout_file.global_columns_count;
        return memory.evaluations[base..][0..layout_file.table_widths[opcode]];
    }

    fn form(memory: *Memory, table: u32, tree: u32) Form {
        assert(table < tables_count);
        assert(tree < trees_count);
        const monomials = layout_file.tables[table].monomials;
        return .{
            .monomials = monomials,
            .coefficients = memory.forms[table][tree][0..monomials.len],
        };
    }
};

/// What the bus reads beside the layout and the transcript.
pub const Context = struct {
    claims: *ColumnClaims,
    bytecode_scratch: Bytecode.Scratch,
    diagnostics: *verifier.Diagnostics,
};

/// The framework blocks' committed columns at zeta, and what the fingerprints are made of.
const Framework = struct {
    memory: [2]E,
    memory_final: E,
    bytecode_final: E,
    memory_index: E,
    bytecode_index: E,
    bytecode_share: E,
    beta: E,
};

/// The bus, in stream order: the grind and the fingerprint `(weights, beta)`, a weight per tuple
/// slot; the batched GKR; the framework blocks' committed columns at zeta; the bytecode's share
/// and its sumcheck. Leaves in `memory` the point, the bytecode's point, the forms and the
/// totals, and appends its claims.
pub fn verify_bus_balance(
    memory: *Memory,
    layout: *const Layout,
    transcript: *Transcript,
    context: Context,
) Error!void {
    // State, memory, bytecode.
    const framework_log_rows = [framework_blocks_count]u32{
        0,
        layout.log_memory,
        layout.log_bytecode,
    };
    // The bus makes the walk's first claims.
    assert(context.claims.count == 0);
    bus_layout(&memory.push_layout, &framework_log_rows, &layout.push);
    bus_layout(&memory.pull_layout, &framework_log_rows, &layout.pull);
    bus_layout(&memory.count_layout, &.{}, &layout.count);
    const depth = memory.push_layout.depth;
    assert(memory.pull_layout.depth == depth);
    // The announced sizes' caps keep the depth far below this.
    if (depth >= 64) return error.AnnouncedTableSizes;

    try transcript.grind_check(bus_grinding_bits(depth));
    transcript.samples(&memory.weights);
    var framework: Framework = undefined;
    framework.beta = transcript.sample();
    const products = try verify_gkr_grand_products(memory, depth, transcript, context.diagnostics);
    if (transcript.checked) {
        if (products.count.equal(E.zero)) return error.BusCountZero;
    }

    // The framework blocks' committed columns, in the order the trees first name them: the
    // memory image on push, then each array's final count on pull.
    const point = memory.point_slice();
    assert(point.len == depth);
    // Each array's block is one of the side's, so the point covers it.
    assert(layout.log_memory <= depth);
    assert(layout.log_bytecode <= depth);
    const memory_low = point[0..layout.log_memory];
    const bytecode_low = point[0..layout.log_bytecode];
    try transcript.next_scalars(&framework.memory);
    framework.memory_final = try transcript.next_scalar();
    framework.bytecode_final = try transcript.next_scalar();
    const claims = context.claims;
    for ([2]u32{ layout_file.memory_0, layout_file.memory_1 }, framework.memory) |column, value| {
        claims.push(.{ .column = column, .point = memory_low, .value = value });
    }
    claims.push(.{
        .column = layout_file.memory_final_counters,
        .point = memory_low,
        .value = framework.memory_final,
    });
    claims.push(.{
        .column = layout_file.bytecode_final_counters,
        .point = bytecode_low,
        .value = framework.bytecode_final,
    });
    framework.memory_index = multilinear.index_mle(memory_low);
    framework.bytecode_index = multilinear.index_mle(bytecode_low);
    framework.bytecode_share = try verify_bytecode_share(memory, layout, transcript, context);

    memory.forms = @splat(@splat(@splat(E.zero)));
    for (0..trees_count) |tree| {
        memory.totals[tree] = side_total(memory, layout, &framework, .{
            .tree = @intCast(tree),
            .tree_value = products.values[tree],
        });
    }
}

/// The program's share of a bytecode leaf, `sum_x weights[x] P(bytecode_low, x)` over the stacked
/// bytecode's slots, then a sumcheck over `x`, its low bit first, down to one evaluation of `P`,
/// the claim an aggregate defers. A replay leaves the one pass over the table out. Returns the
/// share.
fn verify_bytecode_share(
    memory: *Memory,
    layout: *const Layout,
    transcript: *Transcript,
    context: Context,
) Error!E {
    assert(memory.point_count >= layout.log_bytecode);
    assert(layout.log_bytecode + bus_bits <= bytecode_point_max);
    const bytecode_share = try transcript.next_scalar();
    memory.bytecode_point_count = layout.log_bytecode + bus_bits;
    const bytecode_point = memory.bytecode_point[0..memory.bytecode_point_count];
    const slot_point = bytecode_point[layout.log_bytecode..];
    const claim = try sumcheck(
        transcript,
        .{ .claim = bytecode_share, .count = 3, .equalities = null },
        slot_point,
    );
    const bytecode_value = try transcript.next_scalar();
    @memcpy(bytecode_point[0..layout.log_bytecode], memory.point[0..layout.log_bytecode]);
    if (transcript.checked) {
        var slots: [bus_slots]E = undefined;
        multilinear.eq_kernel(slot_point, &slots);
        const share = multilinear.dot(&slots, &memory.weights).multiply(bytecode_value);
        if (!claim.equal(share)) return error.BytecodeShare;
        const value = try layout.bytecode.evaluate(bytecode_point, context.bytecode_scratch);
        if (!value.equal(bytecode_value)) return error.BytecodeValue;
    }
    return bytecode_share;
}

/// The three framework tuples of a side, each its coordinates weighted by the slots' weights;
/// slots past the ones named are zero. A side differs only here: push seeds each array at count
/// one, pull finalizes it with the committed final count and ends at the last pc. Both
/// boundaries sit in frame 0.
fn framework_fingerprints(
    weights: *const [bus_slots]E,
    framework: *const Framework,
    side: struct { pc: E, memory_count: E, bytecode_count: E },
) [framework_blocks_count]E {
    const state = [3]E{ layout_file.sep_state, side.pc, layout_file.gpow(0) };
    const memory = [5]E{
        layout_file.sep_mem,
        framework.memory_index,
        side.memory_count,
        framework.memory[0],
        framework.memory[1],
    };
    const bytecode = [3]E{
        layout_file.sep_bytecode,
        framework.bytecode_index,
        side.bytecode_count,
    };
    assert(state[2].equal(E.one));
    return .{
        multilinear.dot(weights[0..3], &state),
        multilinear.dot(weights[0..5], &memory),
        multilinear.dot(weights[0..3], &bytecode).add(framework.bytecode_share),
    };
}

/// One bus tree: what the tables' forms owe it, which is the GKR value, less the framework and
/// the padding. The tree's blocks accumulate into the forms their tables' sumcheck settles.
fn side_total(
    memory: *Memory,
    layout: *const Layout,
    framework: *const Framework,
    side: struct { tree: u32, tree_value: E },
) E {
    assert(side.tree < trees_count);
    const point = memory.point_slice();
    assert(point.len == memory.push_layout.depth);
    const one = [1]E{E.one};
    // The execution ends at the bytecode's last instruction.
    const final_pc = layout_file.gpow((@as(u64, 1) << @intCast(layout.log_bytecode)) - 1);
    var fingerprints: [framework_blocks_count]E = undefined;
    // The count channel owns no framework block and weighs its count alone, at beta = 0.
    var weights: []const E = &memory.weights;
    var beta = framework.beta;
    var blocks: []const BusBlock = &layout.push;
    var side_layout: *const BusLayout = &memory.push_layout;
    switch (side.tree) {
        0 => fingerprints = framework_fingerprints(&memory.weights, framework, .{
            .pc = layout_file.gpow(0),
            .memory_count = E.one,
            .bytecode_count = E.one,
        }),
        1 => {
            fingerprints = framework_fingerprints(&memory.weights, framework, .{
                .pc = final_pc,
                .memory_count = framework.memory_final,
                .bytecode_count = framework.bytecode_final,
            });
            blocks = &layout.pull;
            side_layout = &memory.pull_layout;
        },
        else => {
            weights = &one;
            beta = E.zero;
            blocks = &layout.count;
            side_layout = &memory.count_layout;
        },
    }

    // The framework blocks' fingerprints are known, and the leaves outside every block hold 1.
    var known = E.zero;
    var selectors = E.zero;
    for (side_layout.framework[0..side_layout.framework_count], 0..) |placement, index| {
        const selector = placement.eq_above(point);
        known = known.add(selector.multiply(beta.add(fingerprints[index])));
        selectors = selectors.add(selector);
    }
    const tables = blocks_total(memory, .{
        .tree = side.tree,
        .blocks = blocks,
        .placements = side_layout.tables[0..side_layout.tables_count],
        .weights = weights,
        .beta = beta,
    });
    const ones_padding = selectors.add(tables.selectors).add(E.one);
    return side.tree_value.add(known).add(ones_padding).add(tables.padding_rows);
}

/// A table's blocks stay symbolic: they accumulate into the form its sumcheck settles over its
/// own columns. That form is summed over the padding rows too, whose leaves hold 1 instead: the
/// difference is public, and returned with the sum of the blocks' selectors.
fn blocks_total(memory: *Memory, side: struct {
    tree: u32,
    blocks: []const BusBlock,
    placements: []const Placement,
    weights: []const E,
    beta: E,
}) struct { selectors: E, padding_rows: E } {
    assert(side.blocks.len == side.placements.len);
    assert(side.weights.len == 1 or side.weights.len == bus_slots);
    const point = memory.point_slice();
    var selectors = E.zero;
    var padding_rows = E.zero;
    for (side.placements, side.blocks) |placement, *block| {
        assert(block.owner < tables_count);
        assert(block.log_rows == placement.variables);
        assert(block.coordinates.len <= side.weights.len);
        const selector = placement.eq_above(point);
        const table = &layout_file.tables[block.owner];
        var block_form: BlockForm = undefined;
        block_form.constant(side.beta);
        for (block.coordinates, 0..) |coordinate, slot| {
            // The fingerprint, one tuple slot at a time.
            block_form.add_scaled(coordinate, side.weights[slot]);
        }
        const form = memory.form(block.owner, side.tree);
        form.add_scaled(block_form.slice(), selector);
        const weight = multilinear.padding_weight(point[0..block.log_rows], block.rows);
        const padding = block_form.evaluate(table.monomials, table.padding).add(E.one);
        padding_rows = padding_rows.add(selector.multiply(weight).multiply(padding));
        selectors = selectors.add(selector);
    }
    return .{ .selectors = selectors, .padding_rows = padding_rows };
}

/// The scalars the table sumcheck reads when the tallest table has `2^log_height` rows: its
/// rounds, then every table's columns at its point.
pub fn table_stream_scalars(log_height: u32) u32 {
    assert(log_height <= constants.table_log_max);
    const rounds = transcript_file.sumcheck_scalars(.{
        .rounds = log_height,
        .count = 4,
        .eq_factor = false,
    });
    const result = rounds + layout_file.table_columns_count;
    assert(result >= layout_file.table_columns_count);
    return result;
}

pub const TableSumcheck = struct {
    constraint_powers: []const E,
    form_powers: []const E,
    target: E,
};

/// One batched sumcheck over all the tables, at the bus point. Leaves the tables' point and
/// every table's columns there in `memory`.
pub fn table_sumcheck(
    memory: *Memory,
    layout: *const Layout,
    transcript: *Transcript,
    options: TableSumcheck,
) Error!void {
    assert(options.constraint_powers.len == layout_file.constraints_count);
    assert(options.form_powers.len == trees_count);
    var n_rounds: u32 = 0;
    for (layout.table_log_heights) |height| n_rounds = @max(n_rounds, height);
    // Every table has blocks on the push side, so the bus point covers the tallest.
    assert(n_rounds <= memory.point_count);
    var challenges_buffer: [constants.table_log_max]E = undefined;
    const challenges = challenges_buffer[0..n_rounds];
    const claim = try sumcheck(
        transcript,
        .{ .claim = options.target, .count = 4, .equalities = null },
        challenges,
    );
    memory.table_point_count = n_rounds;
    const point = memory.table_point[0..n_rounds];
    for (point, 0..) |*coordinate, variable| coordinate.* = challenges[n_rounds - 1 - variable];
    var weights: [tables_count]E = @splat(E.one);
    for (point, memory.point[0..n_rounds], 0..) |challenge, equality_coordinate, variable| {
        const equality = E.one.add(equality_coordinate).add(challenge);
        for (&weights, layout.table_log_heights) |*weight, height| {
            weight.* = weight.multiply(if (height > variable) equality else challenge);
        }
    }

    try transcript.next_scalars(&memory.evaluations);
    if (transcript.checked) {
        var terminal = E.zero;
        var cursor: u32 = 0;
        for (&layout_file.tables, weights) |*table, weight| {
            const evaluations = memory.table_evaluations(table.opcode);
            const n_constraints = table.n_constraints();
            var constraints_buffer: [layout_file.constraints_max]E = undefined;
            const constraints = constraints_buffer[0..n_constraints];
            table.constraints(evaluations, constraints);
            const powers = options.constraint_powers[cursor..][0..n_constraints];
            var summand = multilinear.dot(powers, constraints);
            for (options.form_powers, 0..) |power, tree| {
                const form = memory.form(table.opcode, @intCast(tree));
                summand = summand.add(power.multiply(form.evaluate(evaluations)));
            }
            terminal = terminal.add(weight.multiply(summand));
            cursor += n_constraints;
        }
        assert(cursor == layout_file.constraints_count);
        if (!terminal.equal(claim)) return error.TableSumcheckTerminal;
    }
}

test "verifier: the bus grinds for the push depth" {
    try std.testing.expectEqual(0, bus_grinding_bits(3));
    try std.testing.expectEqual(1, bus_grinding_bits(4));
    try std.testing.expectEqual(23, bus_grinding_bits(26));
    try std.testing.expectEqual(depth_max - 3, bus_grinding_bits(depth_max));
}

test "verifier: a side's layout stacks the framework first, largest block first" {
    var blocks: [3]BusBlock = undefined;
    for (&blocks, [_]u32{ 2, 5, 2 }) |*block, log_rows| {
        block.* = .{ .log_rows = log_rows, .rows = 1, .coordinates = &.{}, .owner = 0 };
    }
    var side: BusLayout = undefined;
    bus_layout(&side, &.{ 0, 4, 3 }, &blocks);
    // 32 + 16 + 8 + 4 + 4 + 1 leaves.
    try std.testing.expectEqual(7, side.depth);
    try std.testing.expectEqual(3, side.framework_count);
    try std.testing.expectEqual(3, side.tables_count);
    try std.testing.expectEqual(64, side.framework[0].index);
    try std.testing.expectEqual(32, side.framework[1].index);
    try std.testing.expectEqual(48, side.framework[2].index);
    try std.testing.expectEqual(56, side.tables[0].index);
    try std.testing.expectEqual(0, side.tables[1].index);
    try std.testing.expectEqual(60, side.tables[2].index);
    try std.testing.expectEqual(2, side.tables[2].variables);
}
