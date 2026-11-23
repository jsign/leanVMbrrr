//! The deferred claim on the stacked bytecode and the sumcheck that batches it.
//!
//! Upstream: `crates/aggregation/src/deferred.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge_file = @import("../sponge.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_bytecode = @import("../verifier/bytecode.zig");
const eq = @import("../prover/eq.zig");
const stable = @import("../prover/stable.zig");
const aggregation = @import("aggregation.zig");
const cells = @import("cells.zig");
const guest_file = @import("guest.zig");
const assert = stdx.assert;
const E = field.E;
const Sponge = sponge_file.Sponge;
const Guest = guest_file.Guest;

const block = guest_file.block;
const block_vars = guest_file.block_vars;
const bytecode_vars_max = guest_file.bytecode_vars_max;

/// The label the batch's transcript is seeded with. Upstream: `RECURSION_AGG_LABEL`.
pub const recursion_aggregation_label = "leanvm/recursion-aggregation/v1";
/// The grind before the batching challenge, whose powers weigh at most `2 max_recursions`
/// claims. Upstream: `BATCH_LAM_GRIND_BITS`.
pub const batch_lambda_grind_bits = sponge_file.grinding_bits(2 * aggregation.max_recursions - 1);
/// The most claims a batch takes: each child's fresh one and its carried one.
pub const batch_claims_max = 2 * aggregation.max_recursions;
/// The batch's messages at most: the grind's nonce, then two words a round.
pub const batch_messages_max = 1 + 2 * bytecode_vars_max;
/// A grind of `bits` gives up after `2^(bits + grind_overshoot_log)` nonces, which it never
/// reaches: the chance is `exp(-2^grind_overshoot_log)`. Upstream's search is unbounded.
const grind_overshoot_log = 10;
/// A round's message is of degree two in its challenge.
const round_grind_bits = sponge_file.grinding_bits(2);

comptime {
    assert(batch_lambda_grind_bits == 2);
    assert(round_grind_bits == 0);
}

/// The claim on the stacked bytecode that a node defers rather than evaluating in the guest: one
/// point and value. Only the point is transmitted; the value is derived from it on receipt, so a
/// prover that lies about a value changes the statement its proof has to satisfy rather than the
/// claim anyone checks. Upstream: `DeferredBytecodeClaim`.
pub const DeferredClaim = struct {
    point: [bytecode_vars_max]E,
    point_count: u32,
    value: E,

    pub fn point_slice(claim: *const DeferredClaim) []const E {
        assert(claim.point_count > block_vars);
        assert(claim.point_count <= bytecode_vars_max);
        return claim.point[0..claim.point_count];
    }

    fn set_point(claim: *DeferredClaim, point: []const E) void {
        assert(point.len > block_vars);
        assert(point.len <= bytecode_vars_max);
        claim.point_count = @intCast(point.len);
        @memcpy(claim.point[0..point.len], point);
    }

    /// What a leaf defers: the all-zeros point, where the value is just the table's first entry.
    /// Upstream: `leaf`.
    pub fn leaf(target: *DeferredClaim, guest: *const Guest) void {
        target.point_count = guest.bytecode_vars;
        @memset(target.point[0..guest.bytecode_vars], E.zero);
        target.value = .{ .c0 = guest.stacked_bytecode()[0], .c1 = 0 };
        assert(is_zero(target.point_slice()));
    }

    /// The claim at `point`, its value read off the point's `bytecode_sums`. Upstream:
    /// `from_sums`.
    pub fn from_sums(target: *DeferredClaim, point: []const E, sums: *const [block]E) void {
        target.set_point(point);
        target.value = bytecode_value(sums, point);
    }

    /// The claim at `point`, a point of `bytecode_vars` coordinates, evaluated by the verifier:
    /// what a received aggregate is checked with. A point of the wrong length is an error.
    /// Upstream: `recompute`.
    pub fn recompute(
        target: *DeferredClaim,
        guest: *const Guest,
        point: []const E,
        scratch: verifier_bytecode.Bytecode.Scratch,
    ) !void {
        if (point.len != guest.bytecode_vars) return error.MultilinearSize;
        target.set_point(point);
        // Every leaf defers the all-zeros point, where the bytecode polynomial is just its
        // table's first entry: a leaf is the aggregate people verify most, and the general path
        // is a pass over the whole table.
        if (is_zero(point)) {
            target.value = .{ .c0 = guest.stacked_bytecode()[0], .c1 = 0 };
        } else {
            target.value = try guest.program.bytecode.evaluate(point, scratch);
        }
    }

    /// The cells the statement digest absorbs, in the guest's `defer_stmt` order: the point, then
    /// the value. Upstream: `cells`.
    pub fn cells_count(claim: *const DeferredClaim) u32 {
        assert(claim.point_count <= bytecode_vars_max);
        assert(claim.point_count > 0);
        return claim.point_count + 1;
    }

    pub fn cells_write(claim: *const DeferredClaim, target: []E) void {
        assert(target.len == claim.cells_count());
        @memcpy(target[0..claim.point_count], claim.point_slice());
        target[claim.point_count] = claim.value;
    }
};

fn is_zero(point: []const E) bool {
    assert(point.len <= bytecode_vars_max);
    for (point) |coordinate| {
        if (!coordinate.equal(E.zero)) return false;
    }
    return true;
}

/// Per claim point, the stacked bytecode with the point's weight on all but the low `block_vars`
/// variables summed out: `G(low) = sum_r eq(point[block_vars..], r) * row_r[low]`, over rows `r`
/// of `block` entries. The weight `eq(point, .)` is a product of a factor on the low variables
/// and one on the rest, so the batch's low rounds run on these, and a point's value is read off
/// its own (`bytecode_value`). Upstream: `bytecode_sums`, one point at a time.
pub fn bytecode_sums(
    resources: eq.Resources,
    guest: *const Guest,
    point: []const E,
    target: *[block]E,
) void {
    assert(point.len == guest.bytecode_vars);
    const table = guest.stacked_bytecode();
    // A leaf's claim weighs the first row alone.
    if (is_zero(point)) {
        for (target, table[0..block]) |*sum, word| sum.* = .{ .c0 = word, .c1 = 0 };
        return;
    }
    const arena = resources.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const high = arena.push(E, @as(u64, 1) << @intCast(point.len - block_vars));
    multilinear.eq_table_serial(point[block_vars..], high);
    const live = high[@intCast(guest.rows.start)..@intCast(guest.rows.end)];
    stable.combine_rows(resources, guest.live_table(), live, target);
    assert(high.len * block == table.len);
}

/// The bytes `bytecode_sums` pushes for a guest, on `worker_count` workers.
pub fn bytecode_sums_arena_bytes(guest: *const Guest, worker_count: u32) u64 {
    const high = eq.bytes_of(E, @as(u64, 1) << @intCast(guest.bytecode_vars - block_vars));
    const result = high + stable.combine_rows_arena_bytes(block, worker_count);
    assert(result > high);
    assert(guest.bytecode_vars > block_vars);
    return result;
}

/// The bytes `aggregate_deferred_claims` pushes for `claims_count` claims.
pub fn batch_arena_bytes(guest: *const Guest, claims_count: u64) u64 {
    assert(claims_count <= batch_claims_max);
    const rows_count = guest.stacked_bytecode().len / block;
    const result = eq.bytes_of([block]E, claims_count) + 3 * eq.bytes_of(E, rows_count);
    assert(result > 0);
    return result;
}

/// The stacked bytecode at `point`, from its `bytecode_sums`. Upstream: `bytecode_value`.
pub fn bytecode_value(sums: *const [block]E, point: []const E) E {
    assert(point.len > block_vars);
    var low: [block]E = undefined;
    multilinear.eq_table_serial(point[0..block_vars], &low);
    var result = E.zero;
    for (low, sums) |weight, sum| result = result.add(weight.multiply(sum));
    assert(low.len == block);
    return result;
}

/// The batch's transcript and the claim it reduces to: what `aggregate_deferred_claims` hands
/// the guest (`bc_sumcheck_msgs`, `bc_star_hint`) and the node defers.
pub const Batch = struct {
    /// The grind's nonce, then each round's two words.
    messages: [batch_messages_max]E,
    messages_count: u32,
    reduced: DeferredClaim,

    pub fn messages_slice(batch: *const Batch) []const E {
        assert(batch.messages_count <= batch_messages_max);
        assert(batch.messages_count > 0);
        return batch.messages[0..batch.messages_count];
    }

    fn message_push(batch: *Batch, value: E) void {
        assert(batch.messages_count < batch_messages_max);
        batch.messages[batch.messages_count] = value;
        batch.messages_count += 1;
    }
};

/// What a batch takes: each child brings its public input and two claims, the fresh one its
/// verification raised and the one it deferred, child by child in that order, with their
/// `bytecode_sums`, which the batch folds in place.
pub const BatchInput = struct {
    public_inputs: []const [2]E,
    claims: []const DeferredClaim,
    sums: [][block]E,
};

/// Mirror the guest's `aggregate_claims` transcript and prove the batching sumcheck over the
/// stacked bytecode. A child's fresh claim is batched with its carried one at every child count,
/// one included. Upstream: `aggregate_deferred_claims`.
pub fn aggregate_deferred_claims(
    target: *Batch,
    resources: eq.Resources,
    guest: *const Guest,
    input: *const BatchInput,
) void {
    assert(input.claims.len == 2 * input.public_inputs.len);
    assert(input.sums.len == input.claims.len);
    assert(input.claims.len <= batch_claims_max);
    var transcript: Sponge = undefined;
    transcript.init(.{
        .fiat_shamir_iv = keccak.keccak256(recursion_aggregation_label),
        .public_input = keccak.Digest.zero,
    });
    observe_children(&transcript, input);
    // Powers of one challenge: child i's fresh claim takes lam^(2i), its carried one
    // lam^(2i + 1). The batch's grinds are short, so they search on the calling thread.
    const nonce = grind(&transcript, batch_lambda_grind_bits).?;
    const lambda = transcript.sample();
    var powers: [batch_claims_max]E = undefined;
    field.powers(lambda, powers[0..input.claims.len]);
    target.messages_count = 0;
    target.message_push(.{ .c0 = nonce, .c1 = 0 });
    var state: Rounds = .{ .transcript = &transcript, .batch = target, .claim = E.zero };
    for (powers[0..input.claims.len], input.claims) |power, *claim| {
        state.claim = state.claim.add(power.multiply(claim.value));
    }
    const arena = resources.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const low_weights = arena.push([block]E, input.claims.len);
    for (low_weights, input.claims, powers[0..input.claims.len]) |*weights, *claim, power| {
        multilinear.eq_table_serial(claim.point_slice()[0..block_vars], weights);
        for (weights) |*weight| weight.* = power.multiply(weight.*);
    }
    low_rounds(&state, .{ .sums = input.sums, .low_weights = low_weights });
    high_rounds(&state, resources, guest, .{ .claims = input.claims, .low_weights = low_weights });
    assert(state.batch.reduced.point_count == guest.bytecode_vars);
    assert(target.messages_count == 1 + 2 * guest.bytecode_vars);
}

/// The count and each child's words, padded with zeros to whole rates, so that the guest's loop
/// over the children finds every child starting the same way.
fn observe_children(transcript: *Sponge, input: *const BatchInput) void {
    transcript.observe(cells.count(input.public_inputs.len));
    observe_padding(transcript, 1);
    for (input.public_inputs, 0..) |public_input, child| {
        var words: [2 + 2 * (bytecode_vars_max + 1)]E = undefined;
        words[0..2].* = public_input;
        var count: u32 = 2;
        for (input.claims[2 * child ..][0..2]) |*claim| {
            claim.cells_write(words[count..][0..claim.cells_count()]);
            count += claim.cells_count();
        }
        for (words[0..count]) |word| transcript.observe(word);
        observe_padding(transcript, count);
    }
    assert(input.public_inputs.len <= aggregation.max_recursions);
    assert(transcript.ground == null);
}

fn observe_padding(transcript: *Sponge, observed: u64) void {
    const rate = sponge_file.rate_scalars;
    const padding = stdx.div_ceil(observed, rate) * rate - observed;
    assert(padding < rate);
    for (0..padding) |_| transcript.observe(E.zero);
}

/// The smallest nonce whose permutation leaves the low `bits` bits of its output's third lane
/// zero, absorbed: the grind upstream's `Sequential` search runs. Null for a grind of no bits.
fn grind(transcript: *Sponge, bits: u32) ?u64 {
    if (bits == 0) return null;
    assert(bits + grind_overshoot_log < 64);
    const template = transcript.grind_template();
    const nonces_max = @as(u64, 1) << @intCast(bits + grind_overshoot_log);
    for (0..nonces_max) |nonce| {
        if (!sponge_file.grind_holds(template.proof_of_work(nonce), bits)) continue;
        const proof_of_work = transcript.absorb_nonce(.{ .c0 = nonce, .c1 = 0 });
        assert(sponge_file.grind_holds(proof_of_work, bits));
        return nonce;
    }
    @panic("no grinding nonce");
}

/// A batch's sumcheck as it goes: its transcript, its messages and challenges, and the running
/// claim.
const Rounds = struct {
    transcript: *Sponge,
    batch: *Batch,
    claim: E,

    /// One round of a batching sumcheck, in the transcript order the guest mirrors word for
    /// word: observe `(g1, g_inf)`, grind for the round's degree two, squeeze the fold challenge,
    /// record the two words, and advance the running claim through the compressed round
    /// polynomial. Returns the challenge. Upstream: `absorb_round`.
    fn absorb(rounds: *Rounds, message: RoundMessage) E {
        rounds.transcript.observe(message.g1);
        rounds.transcript.observe(message.g_infinity);
        assert(grind(rounds.transcript, round_grind_bits) == null);
        const challenge = rounds.transcript.sample();
        rounds.batch.message_push(message.g1);
        rounds.batch.message_push(message.g_infinity);
        const reduced = &rounds.batch.reduced;
        assert(reduced.point_count < bytecode_vars_max);
        reduced.point[reduced.point_count] = challenge;
        reduced.point_count += 1;
        const g0 = rounds.claim.add(message.g1);
        const c1 = g0.add(message.g1).add(message.g_infinity);
        rounds.claim = message.g_infinity.multiply(challenge).add(c1).multiply(challenge).add(g0);
        return challenge;
    }
};

/// The low rounds, on each claim's sums against its `eq` on the low rows, scaled by its power.
fn low_rounds(rounds: *Rounds, tables: struct { sums: [][block]E, low_weights: [][block]E }) void {
    const sums = tables.sums;
    const low_weights = tables.low_weights;
    assert(sums.len == low_weights.len);
    rounds.batch.reduced.point_count = 0;
    var length: u64 = block;
    for (0..block_vars) |_| {
        var message: RoundMessage = .{ .g1 = E.zero, .g_infinity = E.zero };
        for (sums, low_weights) |*claim_sums, *weights| {
            const end: usize = @intCast(length);
            const part = round_message(.{ .u = claim_sums[0..end], .m = weights[0..end] });
            message.g1 = message.g1.add(part.g1);
            message.g_infinity = message.g_infinity.add(part.g_infinity);
        }
        const challenge = rounds.absorb(message);
        for (sums, low_weights) |*claim_sums, *weights| {
            fold_low(claim_sums[0..@intCast(length)], challenge);
            fold_low(weights[0..@intCast(length)], challenge);
        }
        length /= 2;
    }
    assert(length == 1);
    assert(rounds.batch.reduced.point_count == block_vars);
}

/// The rest: every row against the low challenges, zero outside the populated ones, and each
/// claim's `eq` on the rows, scaled by what its low rows left.
fn high_rounds(rounds: *Rounds, resources: eq.Resources, guest: *const Guest, input: struct {
    claims: []const DeferredClaim,
    low_weights: []const [block]E,
}) void {
    const arena = resources.arena;
    const rows_count = guest.stacked_bytecode().len / block;
    const rows = arena.push(E, rows_count);
    const weights = arena.push(E, rows_count);
    const high = arena.push(E, rows_count);
    @memset(rows, E.zero);
    @memset(weights, E.zero);
    var low_eq: [block]E = undefined;
    multilinear.eq_table_serial(rounds.batch.reduced.point[0..block_vars], &low_eq);
    const live = rows[@intCast(guest.rows.start)..@intCast(guest.rows.end)];
    stable.dot_rows(resources.pool, guest.live_table(), &low_eq, live);
    for (input.claims, input.low_weights) |*claim, *low_weight| {
        multilinear.eq_table_serial(claim.point_slice()[block_vars..], high);
        for (weights, high) |*weight, value| weight.* = weight.add(low_weight[0].multiply(value));
    }
    var length: u64 = rows_count;
    for (block_vars..guest.bytecode_vars) |_| {
        const end: usize = @intCast(length);
        const message = round_message(.{ .u = rows[0..end], .m = weights[0..end] });
        const challenge = rounds.absorb(message);
        fold_low(rows[0..@intCast(length)], challenge);
        fold_low(weights[0..@intCast(length)], challenge);
        length /= 2;
    }
    assert(length == 1);
    const value = rows[0];
    // Every claim's value is the bytecode's evaluation.
    assert(rounds.claim.equal(value.multiply(weights[0])));
    rounds.batch.reduced.value = value;
}

const RoundMessage = struct { g1: E, g_infinity: E };

/// Compressed product-sumcheck round message of `u * m`: `(g1, g_inf)`, with `g0` recovered from
/// the running claim. Upstream: `round_msg`.
fn round_message(tables: struct { u: []const E, m: []const E }) RoundMessage {
    const u = tables.u;
    const m = tables.m;
    assert(u.len == m.len);
    assert(u.len % 2 == 0);
    var result: RoundMessage = .{ .g1 = E.zero, .g_infinity = E.zero };
    for (0..u.len / 2) |i| {
        const u_low = u[2 * i];
        const u_high = u[2 * i + 1];
        const m_low = m[2 * i];
        const m_high = m[2 * i + 1];
        result.g1 = result.g1.add(u_high.multiply(m_high));
        const sum = u_low.add(u_high).multiply(m_low.add(m_high));
        result.g_infinity = result.g_infinity.add(sum);
    }
    return result;
}

/// The table with its lowest variable bound at `challenge`, into its first half. Upstream:
/// `fold_lsb`.
fn fold_low(table: []E, challenge: E) void {
    assert(table.len % 2 == 0);
    assert(table.len >= 2);
    for (0..table.len / 2) |i| {
        table[i] = multilinear.interp(.{
            .low = table[2 * i],
            .high = table[2 * i + 1],
            .at = challenge,
        });
    }
}
