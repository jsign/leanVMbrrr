//! The six benchmark workloads, as programs, witnesses and proofs: what our prover is measured
//! on, without going through the aggregation.
//!
//!     cargo run --release --bin workloads -- <output directory> [name]
//!
//! The aggregation workloads run upstream's own `aggregation::aggregate` on the inputs upstream's
//! benchmark builds (`bench/src/benchmark.rs`), on a prover that records what it is asked to prove
//! before it proves it with upstream's stable tree. Fibonacci compiles the program
//! `bench/src/fibonacci.rs` builds. A run proves what the benchmark measures: the leaf for the
//! aggregation workloads, the node over its leaves for `recursion2` and `recursion16`.
//!
//! The formats are `src/bin/vm.rs`'s. Every number is little-endian.
//!
//! - `guest/program.bin`: the aggregation guest, `aggregation::unified_guest`, which every
//!   aggregation workload runs.
//! - `<name>/program.bin`, for `fibonacci2m` only: its own program.
//! - `<name>/streams.bin` and `<name>/public_input.bin`: the witness streams and the public input.
//! - `<name>/proof.wire`: the stable prover's proof, `Proof::to_bytes`.
//! - `<name>/run.bin`: the rate (`u32`), then `Stats`: the cycles, the six table heights, the
//!   committed words and the memory used (`u64` each).
//! - `<name>/inputs.bin`, for the aggregation workloads: what `aggregate` was called with, so the
//!   aggregation's port can be checked against `streams.bin`. The rate (`u32`); the leanXMSS count
//!   (`u32`) and per signature its public key, message and signature, as their `to_bytes`; the
//!   leanSPHINCS count and signatures the same way; the blob count (`u32`) and each blob's
//!   symbols (`u128` each); then the child count (`u32`) and per child its claims' and its
//!   proof's `to_bytes`, each after its length (`u32`).
//! - `<name>/output.bin`, for the aggregation workloads: what that `aggregate` returned, the
//!   claims' `to_bytes` then the `AggregateProof`'s `to_bytes`, each after its length (`u32`).
//!
//! `[name]` writes one workload: `xmss1400`, `sphincs500`, `blobs32`, `recursion2`,
//! `recursion16` or `fibonacci2m`.

// The writers of `program.bin`, `streams.bin` and `public_input.bin`.
#[path = "../dump.rs"]
mod dump;

use aggregation::{AggregateClaims, AggregateProof, OutputClaims, aggregate, signers_cache};

use isa::{Program, Prover, Stats};
use rand::{Rng, SeedableRng, rngs::StdRng};
use stable_lean_vm_core::StableProver;
use stable_primitives::field::F128;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use verifier::{E, K};

/// What one `prove` call was asked, and what it gave.
struct Recorded {
    program: Vec<u8>,
    streams: Vec<u8>,
    public_input: Vec<u8>,
    run: Vec<u8>,
    proof: Vec<u8>,
}

/// Every call, in order. A workload keeps the last: the leaves of a recursion come first.
static RECORDED: Mutex<Vec<Recorded>> = Mutex::new(Vec::new());

/// The inputs of the last `aggregate` a workload ran.
static INPUTS: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// What the last `aggregate` a workload ran returned: `output.bin`.
static OUTPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());

type RawLeanXmss = (lean_xmss::LeanXmssPublicKey, lean_xmss::Message, lean_xmss::LeanXmssSignature);
type RawLeanSphincs = (
    lean_sphincs::LeanSphincsPublicKey,
    lean_sphincs::Message,
    lean_sphincs::LeanSphincsSignature,
);

/// `aggregate`, with its inputs written down first.
fn aggregate_recorded(
    children: &[(AggregateClaims, AggregateProof)],
    xmss: Vec<RawLeanXmss>,
    sphincs: Vec<RawLeanSphincs>,
    blobs: &[lean_da::Blob],
    log_inv_rate: usize,
) -> (AggregateClaims, AggregateProof) {
    let mut out = Vec::new();
    dump::put_u32(&mut out, u32::try_from(log_inv_rate).unwrap());
    dump::put_u32(&mut out, u32::try_from(xmss.len()).unwrap());
    for (key, message, signature) in &xmss {
        out.extend(key.to_bytes());
        out.extend(message);
        out.extend(signature.to_bytes());
    }
    dump::put_u32(&mut out, u32::try_from(sphincs.len()).unwrap());
    for (key, message, signature) in &sphincs {
        out.extend(key.to_bytes());
        out.extend(message);
        out.extend(signature.to_bytes());
    }
    dump::put_u32(&mut out, u32::try_from(blobs.len()).unwrap());
    for symbol in blobs.iter().flatten() {
        out.extend(symbol.to_le_bytes());
    }
    dump::put_u32(&mut out, u32::try_from(children.len()).unwrap());
    for (claims, proof) in children {
        for part in [claims.to_bytes(), proof.to_bytes()] {
            dump::put_u32(&mut out, u32::try_from(part.len()).unwrap());
            out.extend(part);
        }
    }
    *INPUTS.lock().unwrap() = out;
    let (claims, proof, _) =
        aggregate::<Recording>(children, xmss, sphincs, matrix(blobs).as_ref(), OutputClaims::All, log_inv_rate)
            .expect("aggregates");
    let mut output = Vec::new();
    for part in [claims.to_bytes(), proof.to_bytes()] {
        dump::put_u32(&mut output, u32::try_from(part.len()).unwrap());
        output.extend(part);
    }
    *OUTPUT.lock().unwrap() = output;
    (claims, proof)
}

/// Upstream's stable prover, which writes down each statement it proves.
struct Recording;

fn to_f128(value: E) -> F128 {
    F128::new(value.c0, value.c1)
}

fn run_bytes(log_inv_rate: usize, stats: &Stats) -> Vec<u8> {
    let mut out = Vec::new();
    dump::put_u32(&mut out, u32::try_from(log_inv_rate).unwrap());
    dump::put_u64(&mut out, stats.cycles as u64);
    for height in stats.table_heights {
        dump::put_u64(&mut out, height as u64);
    }
    dump::put_u64(&mut out, stats.total_committed as u64);
    dump::put_u64(&mut out, stats.memory_used as u64);
    out
}

impl Prover for Recording {
    const NAME: &'static str = "recording";

    fn init() {
        StableProver::init()
    }

    fn set_num_threads(n: usize) {
        StableProver::set_num_threads(n)
    }

    fn prove(
        program: &Program,
        witness: &[(String, Vec<Vec<E>>)],
        public_input: [E; 2],
        log_inv_rate: usize,
    ) -> Result<(verifier::Proof, Stats), String> {
        let (proof, stats) = StableProver::prove(program, witness, public_input, log_inv_rate)?;
        let streams: Vec<(String, Vec<Vec<F128>>)> = witness
            .iter()
            .map(|(name, entries)| {
                let entries = entries.iter().map(|e| e.iter().copied().map(to_f128).collect());
                (name.clone(), entries.collect())
            })
            .collect();
        RECORDED.lock().unwrap().push(Recorded {
            program: dump::program_bytes(program),
            streams: dump::streams_bytes(&streams),
            public_input: dump::public_input_bytes(&public_input.map(to_f128)),
            run: run_bytes(log_inv_rate, &stats),
            proof: proof.to_bytes(),
        });
        Ok((proof, stats))
    }

    fn map_collect<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        StableProver::map_collect(n, f)
    }

    fn combine_rows(rows: &[u64], weights: &[E]) -> Vec<E> {
        StableProver::combine_rows(rows, weights)
    }

    fn dot_rows(rows: &[u64], weights: &[E]) -> Vec<E> {
        StableProver::dot_rows(rows, weights)
    }
}

/// `bench/src/benchmark.rs`, lines 11 to 15: the blobs of a leaf.
fn blobs(n: usize, seed: u64) -> Vec<lean_da::Blob> {
    let mut rng = StdRng::seed_from_u64(seed);
    let symbols: Vec<u128> = (0..n * lean_da::BLOB_SYMBOLS).map(|_| rng.random()).collect();
    symbols.as_chunks().0.to_vec()
}

/// `bench/src/benchmark.rs`, lines 66 to 68: the blobs' matrix, `None` for no blobs.
fn matrix(blobs: &[lean_da::Blob]) -> Option<lean_da::BlobMatrix> {
    (!blobs.is_empty()).then(|| lean_da::BlobMatrix::build(blobs).expect("at most DA_MAX_ROWS blobs"))
}

/// One leaf, as `run_aggregation` proves it (`bench/src/benchmark.rs`, lines 84 to 150).
fn leaf(n_xmss: usize, n_sphincs: usize, n_blobs: usize, seed: u64, log_inv_rate: usize) -> (AggregateClaims, AggregateProof) {
    let xmss = if n_xmss == 0 { Vec::new() } else { signers_cache::get_signers::<Recording>(n_xmss) };
    let sphincs = if n_sphincs == 0 {
        Vec::new()
    } else {
        signers_cache::get_lean_sphincs_signers::<Recording>(n_sphincs)
    };
    let blobs = blobs(n_blobs, seed);
    let (claims, proof) = aggregate_recorded(&[], xmss, sphincs, &blobs, log_inv_rate);
    assert!(proof.verify(&claims), "the leaf verifies");
    (claims, proof)
}

/// The node of `run_recursion` over `n` leaves of 1,400 leanXMSS signatures at rate 2, as
/// `write_leaves` builds them (`bench/src/benchmark.rs`, lines 237 to 267): leaf `k` takes signers
/// `1400 k..1400 (k + 1)` and the blobs of seed `k`, none here. The node is at rate 1.
fn recursion(n: usize) {
    let all = signers_cache::get_signers::<Recording>(n * 1400);
    let mut children = Vec::new();
    for k in 0..n {
        let signers = all[k * 1400..(k + 1) * 1400].to_vec();
        let blobs = blobs(0, k as u64);
        children.push(aggregate_recorded(&[], signers, vec![], &blobs, 2));
    }
    let (claims, proof) = aggregate_recorded(&children, vec![], vec![], &[], 1);
    assert!(proof.verify(&claims), "the node verifies");
}

/// `bench/src/fibonacci.rs`, lines 60 to 105, verbatim but for its comments: the program and its
/// public input.
fn fibonacci_program(fib_n: usize) -> (String, [E; 2]) {
    const UNROLL: usize = 1000;
    assert!(
        fib_n >= UNROLL && fib_n.is_multiple_of(UNROLL),
        "fib_n must be a positive multiple of {UNROLL}"
    );
    let blocks = fib_n / UNROLL;

    let (mut previous, mut current) = (K(1), K(2));
    for _ in 1..=fib_n {
        let next = previous * current;
        previous = current;
        current = next;
    }
    let public_input = [E::from(previous), E::new(0, 0)];

    let mut body = String::from("        b = x * x\n        f0 = buff[b]\n        f1 = buff[b * GEN]\n");
    for j in 2..=UNROLL + 1 {
        body.push_str(&format!("        f{j} = f{} * f{}\n", j - 2, j - 1));
    }
    body.push_str(&format!("        buff[b * GEN ** 2] = f{UNROLL}\n"));
    body.push_str(&format!("        buff[b * GEN ** 3] = f{}\n", UNROLL + 1));

    let publish = format!("    p = 1\n    p[1] = buff[GEN ** {}]\n", 2 * blocks);

    let src = format!(
        "def main():\n\
        \x20   buff = HeapBuf({size})\n\
        \x20   buff[1] = 1\n\
        \x20   buff[GEN] = GEN\n\
        \x20   for x in mul_range(1, GEN ** {blocks}):\n\
        {body}\
        {publish}\
        \x20   return\n",
        size = 2 * blocks + 2,
    );
    (src, public_input)
}

/// As `run_fibonacci` proves it, at N = 2,000,000 and rate 1/2.
fn fibonacci2m() {
    let (source, public_input) = fibonacci_program(2_000_000);
    let program = Program::from(zkdsl_compiler::compile(&zkdsl_compiler::parse(&source).unwrap()));
    let (proof, _) = Recording::prove(&program, &[], public_input, 1).expect("the Fibonacci program proves");
    let input = verifier::Digest::from_halves(public_input[0], public_input[1]).0;
    verifier::verify_execution(program.bytecode(), &input, &proof).expect("the Fibonacci proof verifies");
}

fn write(directory: &Path, file: &str, bytes: &[u8]) {
    fs::create_dir_all(directory).expect("create the directory");
    fs::write(directory.join(file), bytes).expect("write the vector");
    println!("{} ({} bytes)", directory.join(file).display(), bytes.len());
}

/// Writes the last recorded call as workload `name`, and the guest once.
fn write_workload(root: &Path, name: &str) {
    let recorded = RECORDED.lock().unwrap().pop().expect("the workload proved something");
    RECORDED.lock().unwrap().clear();
    let directory = root.join(name);
    if name == "fibonacci2m" {
        write(&directory, "program.bin", &recorded.program);
    } else {
        let guest = dump::program_bytes(aggregation::unified_guest());
        assert!(recorded.program == guest, "an aggregation proves the unified guest");
        write(&root.join("guest"), "program.bin", &guest);
        write(&directory, "inputs.bin", &INPUTS.lock().unwrap());
        write(&directory, "output.bin", &OUTPUT.lock().unwrap());
    }
    write(&directory, "streams.bin", &recorded.streams);
    write(&directory, "public_input.bin", &recorded.public_input);
    write(&directory, "run.bin", &recorded.run);
    write(&directory, "proof.wire", &recorded.proof);
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let (root, only) = match arguments.as_slice() {
        [_, root] => (Path::new(root), None),
        [_, root, name] => (Path::new(root), Some(name.as_str())),
        _ => {
            eprintln!("usage: workloads <output directory> [name]");
            std::process::exit(2);
        }
    };
    Recording::init();
    let workloads: [(&str, fn()); 6] = [
        ("xmss1400", || drop(leaf(1400, 0, 0, 0, 2))),
        ("sphincs500", || drop(leaf(0, 500, 0, 0, 1))),
        ("blobs32", || drop(leaf(0, 0, 32, 0, 1))),
        ("recursion2", || recursion(2)),
        ("recursion16", || recursion(16)),
        ("fibonacci2m", fibonacci2m),
    ];
    for (name, run) in workloads {
        if only.is_some_and(|only| only != name) {
            continue;
        }
        run();
        write_workload(root, name);
    }
}
