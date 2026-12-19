//! Recursive aggregation of signature claims and LeanDA blobs.
//!
//! One bytecode (`guests/lean_ethereum.py`) serves every node of an aggregation tree. A node
//! verifies leanXMSS and leanSPHINCS signatures and the proofs of children of this same bytecode,
//! and by default publishes the sorted deduplicated union of their claims. A claim of either
//! scheme is a `(pubkey, message)` pair. Coverage carries the security claim: a write-once slot
//! per declared claim, written once by each raw signature and each child claim, plus a final
//! count, so that every declared claim is backed by a real signature or a verified child. The
//! slots are one contiguous region per scheme, so the one range check a write needs also keeps a
//! signature off the other scheme's claims.
//!
//! The stacked bytecode is too big to evaluate in the guest, so each node exports one deferred
//! claim on it, and batches its children's carried claims with the fresh ones their
//! verifications raise. Only the root's is discharged natively, by `AggregateProof.verify`.
//!
//! The guest is compiled by upstream's compiler and recorded (`vectors/generated/workloads/
//! guest/program.bin`): `Guest` loads it, which is what upstream's `unified_guest` compiles.
//! Its constants, the placeholders upstream's `placeholders.rs` and `claim_pool.rs` compute, are
//! baked into it.
//!
//! Nothing here allocates. A node's claims, deferred claim and proof live in the `Aggregate` the
//! caller owns, its witness and scratch on the arena, and the proof's stream and Merkle paths in
//! the prover's memory the caller hands in. Every count has a named limit.
//!
//! Upstream: `crates/aggregation/src/lib.rs`, `error.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const assert = stdx.assert;

pub const cells = @import("cells.zig");
pub const statement = @import("statement.zig");
pub const hints = @import("hints.zig");
pub const signatures = @import("signatures.zig");
pub const coverage = @import("coverage.zig");
pub const deferred = @import("deferred.zig");
pub const child = @import("child.zig");
pub const guest = @import("guest.zig");
pub const proof = @import("proof.zig");
pub const node = @import("node.zig");

pub const lean_xmss = schemes.lean_xmss;
pub const lean_sphincs = schemes.lean_sphincs;
pub const AggregateClaims = schemes.claims.AggregateClaims;
pub const OutputClaims = schemes.claims.OutputClaims;
pub const LeanXmssClaim = schemes.claims.LeanXmssClaim;
pub const LeanSphincsClaim = schemes.claims.LeanSphincsClaim;
pub const Guest = guest.Guest;
pub const AggregateProof = proof.AggregateProof;
pub const Aggregate = node.Aggregate;
pub const Options = node.Options;
pub const aggregate = node.aggregate;
pub const build_witness = node.build_witness;
pub const prove_witness = node.prove_witness;
pub const witness_arena_bytes = node.witness_arena_bytes;

/// The most child proofs one `aggregate` call takes. Upstream: `MAX_RECURSIONS`.
pub const max_recursions = 16;
/// The most claims of one scheme a node's coverage walk takes: its raw signatures, after their
/// repeats are dropped, and every child's claims of that scheme. It bounds the claims a node
/// publishes too. Upstream has no such bound.
pub const claims_max = 1 << 16;

/// Bumped when old proofs or signatures stop verifying. Upstream: `PROTOCOL_VERSION`.
pub const protocol_version: u32 = 12;

/// Why `aggregate` made no proof. Upstream: `AggregateError`, whose `InvalidInput` carries a
/// message, which `Aggregate.reason` holds here.
pub const Error = error{
    /// The request is inconsistent: too many children or claims, a rate out of range, nothing
    /// to publish, or `OutputClaims.only` asking for a claim or DA root the inputs do not cover.
    InvalidInput,
    /// A raw signature is invalid. Only some are caught here; the others make proving fail.
    InvalidSignature,
    /// A child is invalid. Only some are caught here; the others make proving fail.
    InvalidChild,
    /// No proof was made: an input that passed the checks above is invalid (a forged signature
    /// or child), or the node is too large for one proof or for the memory it was given.
    ProvingFailed,
};

/// A raw leanXMSS signature and the claim it signs. Upstream: a tuple of `raw_lean_xmss`.
pub const RawLeanXmss = struct {
    public_key: lean_xmss.PublicKey,
    message: lean_xmss.Message,
    signature: lean_xmss.Signature,

    pub fn claim(raw: *const RawLeanXmss) LeanXmssClaim {
        const result: LeanXmssClaim = .{ .public_key = raw.public_key, .message = raw.message };
        assert(std.mem.eql(u8, &result.message, &raw.message));
        assert(result.public_key.equal(&raw.public_key));
        return result;
    }
};

/// A raw leanSPHINCS signature and the claim it signs. Upstream: a tuple of `raw_lean_sphincs`.
pub const RawLeanSphincs = struct {
    public_key: lean_sphincs.PublicKey,
    message: lean_sphincs.Message,
    signature: lean_sphincs.Signature,

    pub fn claim(raw: *const RawLeanSphincs) LeanSphincsClaim {
        const result: LeanSphincsClaim = .{ .public_key = raw.public_key, .message = raw.message };
        assert(std.mem.eql(u8, &result.message, &raw.message));
        assert(result.public_key.equal(&raw.public_key));
        return result;
    }
};

/// A child: an aggregate's claims and its proof, which the node verifies in its guest.
pub const Child = struct {
    claims: AggregateClaims,
    proof: *const AggregateProof,
};

comptime {
    assert(max_recursions >= 1);
    assert(claims_max <= std.math.maxInt(u32));
}

test {
    _ = cells;
    _ = statement;
    _ = hints;
    _ = signatures;
    _ = coverage;
    _ = deferred;
    _ = child;
    _ = guest;
    _ = proof;
    _ = node;
    _ = @import("tests.zig");
}
