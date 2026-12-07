//! Proofs of upstream's stable prover (`stable_lean_vm_core::cpu::prove`), and the values its
//! stages hand on, which the proof's stream does not show: what `src/prover/` is checked against
//! beside the fixtures' and the corpus's proofs. The stages are reached through the overlay of
//! `build.rs`, as the `vm` exporter reaches the witness.
//!
//!     cargo run --release --bin prove -- <output directory>
//!     cargo run --release --bin prove -- --time <loop steps> <log_inv_rate> <threads> <passes>
//!
//! The second form writes nothing: it proves the chain program of
//! `crates/stable_prover/lean_vm_core/tests/verifiers/fixture.rs` at `loop steps` steps, once to
//! warm up and then `passes` times on a pool of `threads`, and prints the mean wall time of a
//! proof and of each stage, upstream's stable prover's numbers beside ours.
//!
//! Every number is little-endian. An `E` is its two limbs, `c0` then `c1`.
//!
//! `runs/<name>/` holds the programs of upstream's `cpu/mod.rs` tests that prove: each a
//! hand-assembled program at `TEST_LOG_INV_RATE`. Each directory holds `program.bin`,
//! `streams.bin` and `public_input.bin` (as `src/bin/vm.rs`'s header documents them), the proof
//! (`proof.wire`, `Proof::to_bytes`), and `stats.bin`, the `Stats` the proof came with: the
//! cycles, the six table heights, the committed words and the memory used (`u64` each).
//!
//! `stages/<case>/stages.bin` holds, for a few small cases of `vectors/generated/fixtures` and
//! `vectors/generated/corpus` (a case is `<program>-rate<r>`, its program in
//! `vectors/generated/vm/programs/<program>/`):
//!
//! - the bus: the point `zeta` (a count `u32`, then `E` each), then the boundary blocks' column
//!   claims, a count (`u32`), each its column (`u32`), its point's length (`u32`, a prefix of
//!   `zeta`) and its value (`E`);
//! - the table sumcheck: the point `chi` (a count `u32`, then `E` each), then per table its log
//!   height (`u32`) and its columns' values there (a count `u32`, then `E` each);
//! - the Keccak reduction's output claim: the instance point (a count `u32`, then `E` each), then
//!   the 25 lanes (`E` each);
//! - the opening's claims, in the order that feeds the batch's weights, the OOD sample's not
//!   among them: a count (`u32`), each its offset in the stack (`u64`), then its point (a count
//!   `u32`, then `E` each); then the ring-switched claim: its offset (`u64`) and its point (a
//!   count `u32`, then `E` each).

include!(concat!(env!("OUT_DIR"), "/vm_core.rs"));

// The names upstream's crates take for the stable tree's, in the extern prelude, as `build.rs`'s
// copy and the fixture expect them.
extern crate fiat_shamir_prover as fiat_shamir;
extern crate stable_keccak_gkr as keccak_gkr;
extern crate stable_lean_vm_core as lean_vm_core;
extern crate stable_parallel as parallel;
extern crate stable_pcs as pcs;
extern crate stable_primitives as primitives;

// The chain program, from the test that defines it, as `formal/lean_vm/scripts/export-rust.sh`
// includes it.
#[allow(dead_code)]
#[path = "../../../.upstream/leanVM/crates/stable_prover/lean_vm_core/tests/verifiers/fixture.rs"]
mod fixture;

#[path = "../dump.rs"]
mod dump;
use dump::*;
use isa::{CompiledProgram, Op, OutCells, Program};
use primitives::field::{F64, F128, g_pow};
use primitives::transcript::ProverState;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};
use verifier::layout::{GLOBAL_COLUMN_BASES, MEMORY_0, MEMORY_1, TABLE_WIDTHS};
use vm_core::cpu::{self, KeccakLane, QKECCAK, Stats, keccak_value};
use vm_core::{constraints, leaf, tables};

/// A program, its witness streams and its public input.
type Case = (Program, Vec<(String, Vec<Vec<F128>>)>, [F128; 2]);

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    if arguments.get(1).map(String::as_str) == Some("--time") {
        let [_, _, steps, rate, threads, passes] = arguments.as_slice() else {
            panic!("usage: prove --time <loop steps> <log_inv_rate> <threads> <passes>");
        };
        let parse = |text: &String| text.parse::<usize>().expect("a count");
        return time(parse(steps), parse(rate), parse(threads), parse(passes));
    }
    let [_, directory] = arguments.as_slice() else {
        panic!("usage: prove <output directory>");
    };
    let out = Path::new(directory);
    for (name, case) in runs() {
        export_run(&out.join("runs").join(name), &case);
    }
    // Two chains, the smallest program of each set, at the rates their cases take.
    for (name, steps, rate) in [("chain4-rate1", 4, 1), ("chain16-rate2", 16, 2)] {
        let (program, public_input) = fixture::chain(steps);
        let (proof, stages) = prove_staged(&program, &[], public_input, rate);
        let directory = out.join("stages").join(name);
        fs::create_dir_all(&directory).expect("create the case's directory");
        write(&directory, "stages.bin", &stages);
        println!("{name}: {} proof bytes, {} stage bytes", proof.len(), stages.len());
    }
}

fn write(directory: &Path, file: &str, bytes: &[u8]) {
    fs::write(directory.join(file), bytes).unwrap_or_else(|e| panic!("write {file}: {e}"));
}

/// A run of `runs()`: its inputs, upstream's proof of it and the stats that came with it.
fn export_run(directory: &Path, (program, witness, public_input): &Case) {
    fs::create_dir_all(directory).expect("create the run's directory");
    write(directory, "program.bin", &program_bytes(program));
    write(directory, "streams.bin", &streams_bytes(witness));
    write(directory, "public_input.bin", &public_input_bytes(public_input));
    let (proof, stats) =
        cpu::prove(program, witness, *public_input, vm_core::pcs::TEST_LOG_INV_RATE).expect("the run proves");
    cpu::verify(program, public_input, &proof).expect("upstream's proof verifies");
    write(directory, "proof.bin", &proof);
    let mut bytes = Vec::new();
    put_u64(&mut bytes, stats.cycles as u64);
    stats.table_heights.iter().for_each(|&n| put_u64(&mut bytes, n as u64));
    put_u64(&mut bytes, stats.total_committed as u64);
    put_u64(&mut bytes, stats.memory_used as u64);
    write(directory, "stats.bin", &bytes);
    println!(
        "{}: {} cycles, {} words committed",
        directory.file_name().unwrap().to_string_lossy(),
        stats.cycles,
        stats.total_committed
    );
}

/// `SET` of a prover word. Upstream: `cpu/mod.rs`, lines 349-352.
fn set(o: u32, k: F128) -> Op {
    Op::Set { o, k: cpu::to_scalar(&k) }
}

/// A K-embedded immediate. Upstream: `cpu/mod.rs`, lines 354-357.
fn w(x: u64) -> F128 {
    F128::new(x, 0)
}

/// A hand-assembled program, started at `(pc, fp) = (0, 0)`. Upstream: `cpu/mod.rs`, lines
/// 359-372.
fn from_bytecode(prog: Vec<Op>, main_frame: u32) -> Program {
    Program::from(CompiledProgram {
        prog,
        hints: Default::default(),
        main_frame,
        fn_ranges: Vec::new(),
        src_lines: Vec::new(),
    })
}

/// Two KECCAK rows, the second reading the first's output. Upstream: `cpu/mod.rs`'s
/// `keccak_program`, lines 374-419.
fn keccak_program(a: F128, b: F128, tail: [F128; 4], b8: F128) -> Program {
    let mut prog = vec![set(2, a), set(3, b)];
    for (i, &t) in tail.iter().enumerate() {
        prog.push(set(4 + i as u32, t));
    }
    prog.push(set(8, b8));
    for c in 0..4u32 {
        prog.push(set(9 + c, F128::ZERO));
    }
    prog.push(Op::Keccak {
        m: [2, 3, 2, 3],
        tail: 4,
        b8: 8,
        cap: 9,
        out: 13,
        in_odd: false,
        out_odd: true,
        out_cells: OutCells::All,
    });
    prog.push(Op::Keccak {
        m: [13, 14, 15, 16],
        tail: 17,
        b8: 21,
        cap: 22,
        out: 26,
        in_odd: true,
        out_odd: false,
        out_cells: OutCells::All,
    });
    for k in 0..2u32 {
        prog.push(set(39 + k, F128::ONE));
    }
    prog.push(Op::Xor { a: 0, b: 0, c: 0 }); // sentinel
    assert_eq!(prog.len(), 16);
    from_bytecode(prog, 64)
}

/// Two KECCAK rows that write part of their output. Upstream: `cpu/mod.rs`'s
/// `partial_keccak_program`, lines 421-445.
fn partial_keccak_program() -> Program {
    let mut prog = vec![set(2, w(3)), set(3, w(4))];
    for c in 4..13u32 {
        prog.push(set(c, w(u64::from(c))));
    }
    for (out, out_cells) in [(13, OutCells::One), (26, OutCells::Two)] {
        prog.push(Op::Keccak {
            m: [2, 3, 2, 3],
            tail: 4,
            b8: 8,
            cap: 9,
            out,
            in_odd: false,
            out_odd: false,
            out_cells,
        });
    }
    prog.push(Op::Xor { a: 13, b: 27, c: 40 });
    prog.push(set(41, F128::ONE));
    prog.push(Op::Xor { a: 0, b: 0, c: 0 }); // sentinel
    assert_eq!(prog.len(), 16);
    from_bytecode(prog, 64)
}

/// The program of `halts_in_the_final_state`, the JUMP in its last slot. Upstream: `cpu/mod.rs`,
/// lines 506-524.
fn halting_program() -> Program {
    let (last_pc, other_fp) = (F128::from(g_pow(7)), F128::from(g_pow(1)));
    let fill = Op::Xor { a: 0, b: 0, c: 0 };
    let code = vec![
        set(2, F128::ONE),
        set(3, last_pc),
        set(4, other_fp),
        Op::Jump { oc: 2, od: 3, of: 4 },
        fill,
        fill,
        fill,
        Op::Jump { oc: 1, od: 2, of: 1 },
    ];
    from_bytecode(code, 8)
}

/// The programs `cpu/mod.rs`'s tests prove, with the public input each proves on.
fn runs() -> Vec<(&'static str, Case)> {
    let pi = [w(7), w(11)];
    let a = F128::new(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);
    let b = F128::new(0xdead_beef_cafe_babe, 0x0bad_f00d_0bad_f00d);
    let pad = F128::new(primitives::hash::PAD_FIRST as u64, 0);
    let end = F128::new(primitives::hash::END_BIT, 0x5555);
    let both = keccak_program(a, b, [pad, F128::ZERO, F128::ZERO, F128::ZERO], end);
    vec![
        ("keccak-writes-only-requested-cells", (partial_keccak_program(), vec![], pi)),
        ("keccak-permutes-in-both-layouts", (both, vec![], pi)),
        ("halts-in-the-final-state", (halting_program(), vec![], pi)),
    ]
}

/// `cpu::prove`, copied from `cpu/mod.rs` (lines 134-221) with its helpers, which the overlay
/// cannot reach (`airs`, `finish_claims`, `keccak_output_claim`, `pi_point`, `slot_claim`,
/// `announce_public`, lines 31-38, 103-130 and 231-310): the same stages in the same order, the
/// values they hand on written down as `stages.bin` lays them out. Returns the proof and those
/// bytes.
fn prove_staged(
    program: &Program,
    witness: &[(String, Vec<Vec<F128>>)],
    public_input: [F128; 2],
    log_inv_rate: usize,
) -> (Vec<u8>, Vec<u8>) {
    let exec = cpu::execute(program, witness, public_input).expect("the case runs");
    assert!(exec.unconstrained_reads.is_empty());
    let log_mem = exec.mem.len().trailing_zeros() as usize;
    let layout = cpu::layout_of(program.prog.len().trailing_zeros() as usize, log_mem, exec.trace.row_counts());
    let mut w = cpu::build(program, &exec, layout);
    drop(exec);
    let mut ps = ProverState::new(
        verifier::Digest(program.bytecode().fiat_shamir_iv()).words(),
        verifier::Digest(cpu::public_input_bytes(&public_input)).words(),
    );
    ps.add_scalar(F128::new(log_mem as u64, 0));
    for n in w.layout.rows {
        ps.add_scalar(F128::new(n as u64, 0));
    }
    ps.add_scalar(F128::new(log_inv_rate as u64, 0));
    let committed = vm_core::pcs::commit(&mut ps, &w.q, w.layout.shape.mu, log_inv_rate);
    let mut out = Vec::new();
    let (bus, table_claims) = {
        let l = &w.layout;
        let cols = w.columns();
        let bus = leaf::prove_balance([&l.push, &l.pull, &l.count], &cols, program.stacked_bytecode(), &mut ps);
        ps.grind(verifier::grinding_bits(cpu::n_xi_powers() as u128 - 1));
        let xi = ps.sample();
        let table_claims = constraints::prove(&airs(&l.taus, &bus, &cols, xi), &bus.point, &mut ps);
        (bus, table_claims)
    };
    drop(std::mem::take(&mut w.virt));
    put_points(&mut out, &bus.point);
    put_u32(&mut out, bus.claims.len() as u32);
    for claim in &bus.claims {
        put_u32(&mut out, claim.col as u32);
        put_u32(&mut out, claim.point.len() as u32);
        put_e(&mut out, claim.value);
    }
    let chi = &table_claims.iter().max_by_key(|c| c.chi.len()).unwrap().chi;
    put_points(&mut out, chi);
    for claims in &table_claims {
        put_u32(&mut out, claims.chi.len() as u32);
        put_points(&mut out, &claims.evals);
    }
    let r_pi = ps.sample();
    let mut slots = finish_claims(&w.layout, bus.claims, &table_claims, r_pi);
    let qkeccak_place = w.layout.placements[QKECCAK];
    let (offset, n_vars) = (qkeccak_place.offset, qkeccak_place.n_vars);
    let claims = &table_claims[verifier::layout::OP_KECCAK];
    let output = keccak_gkr::OutputClaim {
        instance: claims.chi.clone(),
        lanes: std::array::from_fn(|l| claims.evals[tables::keccakt::V_OUT + l]),
    };
    put_points(&mut out, &output.instance);
    output.lanes.iter().for_each(|&lane| put_e(&mut out, lane));
    let openings = w.keccak_reduction.prove(&mut ps, &w.q[offset..][..1 << n_vars], &output);
    let (ring, outputs) = openings.into_pcs_claims(offset);
    slots.extend(outputs);
    put_u32(&mut out, slots.len() as u32);
    for claim in &slots {
        put_u64(&mut out, claim.offset as u64);
        put_points(&mut out, &claim.low_point);
    }
    put_u64(&mut out, ring.offset as u64);
    put_points(&mut out, &ring.points[0]);
    vm_core::pcs::open(&mut ps, committed, w.q, &slots, &ring);
    (ps.into_proof(), out)
}

fn put_points(out: &mut Vec<u8>, point: &[F128]) {
    put_u32(out, point.len() as u32);
    point.iter().for_each(|&coordinate| put_e(out, coordinate));
}

/// Upstream: `cpu/mod.rs`'s `airs`, lines 103-130.
fn airs<'a>(
    taus: &[usize; tables::N_TABLES],
    bus: &leaf::BusProof,
    cols: &'a [&'a [F64]],
    xi: F128,
) -> Vec<constraints::Air<'a>> {
    let base = cpu::xi_form_base();
    let pows = primitives::field::powers(xi, cpu::n_xi_powers());
    let offsets = constraints::xi_offsets(tables::tables().iter().map(|t| t.n_constraints()));
    tables::tables()
        .iter()
        .zip(taus)
        .enumerate()
        .map(|(t, (&table, &tau))| {
            let identities = table.constraint(&pows[offsets[t]..][..table.n_constraints()]);
            let bus_forms = (0..verifier::N_BUS_TREES).map(|s| bus.forms[s][t].scaled(pows[base + s]));
            constraints::Air {
                tau,
                cols: &cols[GLOBAL_COLUMN_BASES[t]..][..TABLE_WIDTHS[t]],
                form: constraints::Form::sum(bus_forms.chain([identities])),
            }
        })
        .collect()
}

/// Upstream: `cpu/mod.rs`'s `finish_claims` and `pi_point`, lines 231-271.
fn finish_claims(
    l: &cpu::Layout,
    bus_claims: Vec<leaf::ColumnClaim>,
    table_claims: &[constraints::Claims],
    r_pi: F128,
) -> Vec<vm_core::pcs::StackClaim> {
    let bus = bus_claims.into_iter().map(|c| (c.col, c.point));
    let tables = (0..tables::N_TABLES).flat_map(|t| {
        (GLOBAL_COLUMN_BASES[t]..GLOBAL_COLUMN_BASES[t] + TABLE_WIDTHS[t])
            .filter(|&col| !matches!(keccak_value(col), Some(KeccakLane::Output(_))))
            .map(move |col| (col, table_claims[t].chi.clone()))
    });
    let mut point = vec![F128::ZERO; l.placements[MEMORY_0].n_vars];
    point[0] = r_pi;
    let pi = [MEMORY_0, MEMORY_1].map(|col| (col, point.clone()));
    (bus.chain(tables).chain(pi))
        .map(|(col, point)| slot_claim(l, col, point))
        .collect()
}

/// Upstream: `cpu/mod.rs`'s `slot_claim`, lines 293-310.
fn slot_claim(l: &cpu::Layout, col: usize, point: Vec<F128>) -> vm_core::pcs::StackClaim {
    let offset = match keccak_value(col) {
        Some(KeccakLane::Slot(slot)) => l.placements[QKECCAK].offset + (slot << point.len()),
        _ => l.placements[col].offset,
    };
    vm_core::pcs::StackClaim {
        offset,
        low_point: point,
    }
}

/// The mean time of upstream's stable prover on the chain program, and of each of its stages,
/// from the spans `stage!` opens, on a pool of `threads`.
fn time(steps: usize, rate: usize, threads: usize, passes: usize) {
    parallel::set_num_threads(threads);
    parallel::init();
    let (program, public_input) = fixture::chain(steps);
    let stages = std::sync::Arc::new(std::sync::Mutex::new(HashMap::<String, Duration>::new()));
    let subscriber = StageTimes {
        stages: stages.clone(),
        open: Default::default(),
        entered: Default::default(),
    };
    tracing::subscriber::with_default(subscriber, || {
        let _ = cpu::prove(&program, &[], public_input, rate).expect("the chain proves");
        stages.lock().unwrap().clear();
        let start = Instant::now();
        let mut stats: Option<Stats> = None;
        for _ in 0..passes {
            let (_, run) = cpu::prove(&program, &[], public_input, rate).expect("the chain proves");
            stats = Some(run);
        }
        let mean = start.elapsed() / passes as u32;
        let stats = stats.unwrap();
        println!(
            "upstream stable: chain{steps} at rate {rate}, {threads} threads: {} us a proof ({} cycles)",
            mean.as_micros(),
            stats.cycles
        );
        let stages = stages.lock().unwrap();
        for name in STAGES {
            let total = stages.get(name).copied().unwrap_or_default();
            println!("  {name}: {} us", (total / passes as u32).as_micros());
        }
    });
}

/// The spans of `stage!`, upstream's stages. A span of one of these names inside another is not
/// a stage: the opening commits its deeper levels in a span named `Commit`.
const STAGES: [&str; 7] = [
    "Execute program",
    "Build witness",
    "Commit",
    "Prove bus",
    "Prove constraints",
    "Keccak reduction",
    "PCS open",
];

/// A `tracing` subscriber that adds up the time spent in each stage, outermost spans only.
struct StageTimes {
    stages: std::sync::Arc<std::sync::Mutex<HashMap<String, Duration>>>,
    open: std::sync::Mutex<HashMap<u64, (String, Instant)>>,
    /// The stage spans entered and not yet exited, outermost first.
    entered: std::sync::Mutex<Vec<u64>>,
}

impl tracing::Subscriber for StageTimes {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.open
            .lock()
            .unwrap()
            .insert(id, (span.metadata().name().to_string(), Instant::now()));
        tracing::span::Id::from_u64(id)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, _: &tracing::Event<'_>) {}

    fn enter(&self, span: &tracing::span::Id) {
        if let Some(entry) = self.open.lock().unwrap().get_mut(&span.into_u64()) {
            if STAGES.contains(&entry.0.as_str()) {
                self.entered.lock().unwrap().push(span.into_u64());
            }
            entry.1 = Instant::now();
        }
    }

    fn exit(&self, span: &tracing::span::Id) {
        let id = span.into_u64();
        let mut entered = self.entered.lock().unwrap();
        let outermost = entered.first() == Some(&id);
        if entered.last() == Some(&id) {
            entered.pop();
        }
        if !outermost {
            return;
        }
        if let Some((name, start)) = self.open.lock().unwrap().get(&id) {
            *self.stages.lock().unwrap().entry(name.clone()).or_default() += start.elapsed();
        }
    }
}
