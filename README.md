# leanVMbrrr

This is a port of [leanVM](https://github.com/leanEthereum/leanVM) to Zig, written in [Tiger Style](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md). It has no dependencies.

Upstream is pinned at `fdb317982286422300def1519931e090a5a3d32b`. The prover gives the same proof bytes as upstream at that commit, and the verifier the same verdicts. Any difference from upstream's behavior is a bug here.

It's a work in progress. We're still optimizing, and we update the numbers below as we go.

## What is ported

- The native verifier.
- The prover: the interpreter, the witness, the stacked WHIR commitment, the bus GKR, the constraint sumcheck and the Keccak GKR.
- leanXMSS, leanSPHINCS and the VRF tree.
- Recursive aggregation and the blobs' commitments.
- The zkDSL compiler, which compiles the aggregation guest.
- `leanvm-sidecar`, and `liblean_pq_native.a` with the `lpq_*` C ABI. Upstream's Zig and Go binding tests pass against both.

## Performance

At one worker we prove 4% to 12% faster than upstream on every workload. At 8 workers our mean is 3% to 13% lower on four of the five and the same on blobs32, though only the xmss1400 gap is larger than the run-to-run intervals. We use less memory on xmss1400 and sphincs500, and more on blobs32 and fibonacci2m.

[jsign.github.io/leanVMbrrr](https://jsign.github.io/leanVMbrrr/) compares the two provers on leanvm.org's benchmarks, aggregation and recursion 16 to 1, at 4, 8 and all workers.

We last measured on 2026-11-22, on an AMD Ryzen 7 3800XT (Zen 2, 8 cores, with AVX2 and PCLMULQDQ and without AVX-512) running Linux.

Upstream's side is its experimental prover, `leanvm-bench` at the pinned commit, built with upstream's own flags (`target-cpu=native`, thin LTO). Our side is `zig build bench:prove`, which builds ReleaseFast for the host CPU. For each workload the two ran back to back, with 3 measured passes at 8 workers and 1 at one worker, after a discarded warm-up. Every proof of ours matched upstream's bytes.

These are upstream's workloads, with the `leanvm-bench` arguments that run each:

| Name | Workload |
| --- | --- |
| xmss1400 | `aggregate --xmss 1400 --log-inv-rate 2` |
| sphincs500 | `aggregate --sphincs 500 --log-inv-rate 1` |
| blobs32 | `aggregate --blobs 32 --log-inv-rate 1` |
| recursion2 | `recursion --n 2 --xmss-per-leaf 1400 --leaf-log-inv-rate 2 --log-inv-rate 1` |
| fibonacci2m | `fibonacci --n 2000000 --log-inv-rate 1` |

Proving time in seconds, at 8 workers:

| Workload | Ours | Upstream | Ours against upstream |
| --- | --- | --- | --- |
| xmss1400 | 2.683 ± 1.5% | 3.063 ± 7.8% | 12% faster |
| sphincs500 | 3.148 ± 1.1% | 3.241 ± 2.5% | 3% faster |
| blobs32 | 2.496 ± 5.0% | 2.475 ± 5.7% | the same within noise |
| recursion2 | 0.420 ± 20.2% | 0.480 ± 7.9% | 13% faster, within a wide interval |
| fibonacci2m | 1.000 ± 2.3% | 1.085 ± 14.1% | 8% faster |

Proving time in seconds, at one worker:

| Workload | Ours | Upstream | Ours against upstream |
| --- | --- | --- | --- |
| xmss1400 | 16.414 | 17.939 | 8% faster |
| sphincs500 | 17.704 | 19.358 | 9% faster |
| blobs32 | 12.875 | 13.669 | 6% faster |
| recursion2 | 1.956 | 2.229 | 12% faster |
| fibonacci2m | 5.170 | 5.369 | 4% faster |

Peak memory in GiB, at 8 workers:

| Workload | Ours | Upstream | Ours against upstream |
| --- | --- | --- | --- |
| xmss1400 | 1.995 | 3.037 | 34% less |
| sphincs500 | 3.046 | 4.095 | 26% less |
| blobs32 | 3.223 | 2.734 | 18% more |
| recursion2 | 0.866 | 0.870 | the same |
| fibonacci2m | 1.995 | 1.720 | 16% more |

Verifying the Fibonacci proof takes 3.4 ms against upstream's 7.6 ms.

The sidecar and the library are built ReleaseSafe, which keeps Zig's runtime checks on. On xmss1400 at 8 workers that build proves about 4% slower than the ReleaseFast one measured above.

## Building and testing

You need Zig 0.17.0. The only configuration we test is Linux on x86-64 with AVX2 and PCLMULQDQ.

```bash
zig build test                              # every test and the style rules (Debug)
zig build test -Doptimize=ReleaseSafe       # the same, plus the tests that prove whole workloads
zig build test -Dtest-filter=verifier       # the tests whose name contains "verifier"
zig build vectors:check                     # every vector against vectors/manifest.zon
zig build bench:prove -- xmss1400           # prove a workload and compare its bytes with upstream's
zig build bench:site                        # site/benchmarks.json: the page's benchmarks, ours against upstream
zig build leanvm-sidecar                    # zig-out/bin/leanvm-sidecar, the prover behind the bindings
zig build lib:native                        # zig-out/lib/liblean_pq_native.a, for include/lean_pq_native.h
```

`zig build test:binding-zig` and `zig build test:binding-go` run upstream's binding tests on our library. They need the checkout of upstream described below and a running sidecar: start `leanvm-sidecar --socket <path>`, and set `LEANVM_SIDECAR_SOCKET` to that path and `LEANVM_SIDECAR_BIN` to the binary.

## Test vectors

The tests compare our outputs with upstream's. `vectors/upstream/` holds upstream's own files unchanged, and `vectors/generated/` holds what upstream's code computed, written by the exporters in `oracle/`. `oracle/` is the only Rust in the repo, and nothing at run time depends on it.

Regenerating the vectors needs cargo and a checkout of upstream at the pin in `.upstream/leanVM`:

```bash
mkdir -p .upstream/leanVM && cd .upstream/leanVM && git init -q
git remote add origin https://github.com/leanEthereum/leanVM
git fetch -q --depth 1 origin fdb317982286422300def1519931e090a5a3d32b && git checkout -q FETCH_HEAD
```

Then `zig build vectors:generate` rewrites `vectors/generated/` and the manifest, which takes minutes.
