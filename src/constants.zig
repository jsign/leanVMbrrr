//! The protocol's constants and limits, which the verifier and the prover share.
//!
//! A proof announces its sizes, and every one of them is checked against a limit here before it
//! sizes anything. The limits also bound the verifier's memory: see `verifier.Memory`.
//!
//! Upstream: `crates/verifier/src/layout.rs`, `whir.rs`, `wire.rs`, `bus.rs` and `lib.rs`.

const std = @import("std");
const stdx = @import("stdx.zig");
const keccak = @import("keccak.zig");
const assert = stdx.assert;

/// The proof system's version, which leads the preimage of the Fiat-Shamir IV so that no two
/// versions share a transcript. Any change to the constraint system bumps it by hand.
pub const tag = "leanvm-v1"; // Upstream: TAG.

/// The bus communicates tuples of `2^bus_bits` field elements.
pub const bus_bits = 4; // Upstream: BUS_BITS.
pub const bus_slots = 1 << bus_bits;
/// The trees the bus GKR batches, in its order: push, pull, then the count tree.
pub const bus_trees_count = 3; // Upstream: N_TREES.

/// The bits of an element of K, and so the slices a ring switch takes.
pub const k_bits = 64; // Upstream: K_BITS.

/// The Keccak reduction commits a step's state every `keccak_depth` rounds but the output.
pub const keccak_depth = 12; // Upstream: KECCAK_DEPTH.
/// The reduction is sized for at least one block of 512 steps.
pub const keccak_steps_log_min = 9; // Upstream: KECCAK_MIN_STEPS_LOG.

/// Every size a proof announces or commits is at most `2^30`: a table's rows, the memory, the
/// bytecode and the stack.
pub const table_log_max = 30; // Upstream: MAX_TABLE_LOG.
/// The least memory a proof announces, as a log: the public input's two cells.
pub const memory_log_min = 1; // Upstream: MIN_LOG_MEMORY.
pub const memory_log_max = 30; // Upstream: MAX_LOG_MEMORY.
/// The largest bytecode, as a log of its instructions.
pub const bytecode_log_max = 30; // Upstream: MAX_LOG_BYTECODE.
/// The PCS's least stack, as a log.
pub const stack_log_min = 16; // Upstream: MIN_STACKED_LOG.
pub const stack_log_max = 30; // Upstream: MAX_STACKED_LOG.

/// The smallest `log_inv_rate` a proof can use, its code rate being `2^-log_inv_rate`.
pub const log_inv_rate_min = 1; // Upstream: MIN_LOG_INV_RATE.
/// The largest `log_inv_rate` a proof can use.
pub const log_inv_rate_max = 4; // Upstream: MAX_LOG_INV_RATE.
/// Level 0's fold count, which is also the log of the lanes a level-0 leaf holds.
pub const folding_factor_initial = 6; // Upstream: INITIAL_FOLDING_FACTOR.
/// Every later level's fold count.
pub const folding_factor_subsequent = 4; // Upstream: SUBSEQUENT_FOLDING_FACTOR.
/// Bits the domain shrinks by after level 0's fold.
pub const rs_domain_reduction_factor_initial = 3; // Upstream: RS_DOMAIN_INITIAL_REDUCTION_FACTOR.
/// Bits the domain shrinks by after every later fold.
/// Upstream: RS_DOMAIN_SUBSEQUENT_REDUCTION_FACTOR.
pub const rs_domain_reduction_factor_subsequent = 1;
/// Folding stops once at most this many variables remain: the final level is sent in clear.
pub const residual_log_max = 5; // Upstream: RESIDUAL_MAX_LOG.

/// Before each level's query message: its positions and, below the final level, the next
/// level's lambda.
pub const query_grinding_bits: u32 = 17; // Upstream: QUERY_GRINDING_BITS.
/// Before each fold round's `(alpha, beta)`.
pub const fold_grinding_bits: u32 = 7; // Upstream: FOLD_GRINDING_BITS.
/// Before level 0's batching challenges: the stacked opening's map challenges and lambda.
pub const batch_grinding_bits: u32 = 13; // Upstream: BATCH_GRINDING_BITS.
/// Before every commitment's OOD point.
pub const ood_grinding_bits: u32 = 15; // Upstream: OOD_GRINDING_BITS.

/// The most phases a proof, queries a phase, leaf words and tree height may have: at least the
/// protocol's own, and few enough that hostile bytes unprune to a bounded size.
pub const phases_max = 8; // Upstream: MAX_PHASES.
pub const queries_max = 256; // Upstream: MAX_QUERIES.
pub const leaf_words_max = 64; // Upstream: MAX_LEAF_WORDS.
pub const height_max = 32; // Upstream: MAX_HEIGHT.

/// The stacked opening's batching is accounted for up to this many claims, the ring-switched one
/// included.
pub const stacked_claims_max = 512; // Upstream: MAX_STACKED_CLAIMS.

/// The most levels an opening has: level 0, then one per `folding_factor_subsequent` variables
/// while more than `residual_log_max` remain.
pub const whir_levels_max = 1 + stdx.div_ceil(
    stack_log_max - folding_factor_initial - residual_log_max,
    folding_factor_subsequent,
);
/// The most variables a level keeps after its folds, which is level 0's.
pub const whir_message_log_max = stack_log_max - folding_factor_initial;

comptime {
    // Every window is a window.
    assert(memory_log_min <= memory_log_max);
    assert(stack_log_min <= stack_log_max);
    assert(log_inv_rate_min <= log_inv_rate_max);
    assert(log_inv_rate_min >= 1);

    // The Keccak reduction's segments divide the permutation, and a pack of sixteen steps fits
    // the smallest table.
    assert(keccak.rounds % keccak_depth == 0);
    assert(keccak_steps_log_min >= 4);
    assert(keccak_steps_log_min <= table_log_max);

    // The ladder: the smallest stack folds past level 0, and a level's rate never shrinks.
    assert(stack_log_min > folding_factor_initial + residual_log_max);
    assert(folding_factor_subsequent <= folding_factor_initial);
    assert(rs_domain_reduction_factor_initial <= folding_factor_initial);
    assert(rs_domain_reduction_factor_subsequent <= folding_factor_subsequent);
    assert(residual_log_max < folding_factor_initial + folding_factor_subsequent);
    assert(whir_levels_max == 6);

    // What the protocol opens fits the wire format: a phase per level, level 0's leaf of one word
    // a lane and a deeper level's of two, and level 0's tree, the tallest.
    assert(whir_levels_max <= phases_max);
    assert(1 << folding_factor_initial <= leaf_words_max);
    assert(2 << folding_factor_subsequent <= leaf_words_max);
    assert(whir_message_log_max + log_inv_rate_max <= height_max);
    // A position travels as a `u32`.
    assert(height_max <= 32);

    // A grind checks the low bits of one lane.
    assert(query_grinding_bits < 64);
    assert(fold_grinding_bits < 64);
    assert(batch_grinding_bits < 64);
    assert(ood_grinding_bits < 64);

    assert(bus_slots == 16);
    assert(k_bits == @bitSizeOf(u64));
}
