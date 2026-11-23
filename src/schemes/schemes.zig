//! leanXMSS, leanSPHINCS, the VRF tree, and the claims an aggregate proof attests.
//!
//! Everything here is deterministic from a seed, and nothing allocates: keys, trees and scratch
//! space live in storage the caller owns.
//!
//! Upstream: `crates/lean_xmss`, `crates/lean_sphincs`, `crates/lean_vrf`, `crates/claims`.

pub const lean_xmss = @import("lean_xmss.zig");
pub const lean_sphincs = @import("lean_sphincs.zig");
pub const lean_vrf = @import("lean_vrf.zig");
pub const claims = @import("claims.zig");

test {
    _ = lean_xmss;
    _ = lean_xmss.hash;
    _ = lean_xmss.wots;
    _ = lean_xmss.tree;
    _ = lean_sphincs;
    _ = lean_sphincs.hash;
    _ = lean_sphincs.wots;
    _ = lean_sphincs.fors;
    _ = lean_vrf;
    _ = claims;
    // The reader of the EthLib cases, which the tests of the two signature schemes drive.
    _ = @import("../testing/yaml_subset.zig");
}
