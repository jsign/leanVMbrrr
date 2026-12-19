//! Proofs of upstream's prover (`lean_vm_core::cpu::prove`), and the values its stages hand on,
//! which the proof's stream does not show: what `src/prover/` is checked against beside the
//! fixtures' and the corpus's proofs. The stages are reached through the overlay of `build.rs`.
//!
//!     cargo run --release --bin prove -- <output directory>
//!     cargo run --release --bin prove -- --time <loop steps> <log_inv_rate> <threads> <passes>
//!
//! Every number is little-endian. An `E` is its three limbs, `c0`, `c1`, then `c2`.
//!
//! `runs/<name>/` holds the programs of upstream's `cpu/mod.rs` tests that prove: each a
//! hand-assembled program at `TEST_LOG_INV_RATE`. Each directory holds `program.bin`,
//! `streams.bin` and `public_input.bin`, `proof.bin`, and `stats.bin`.
//!
//! `stages/<case>/stages.bin` holds, for a few small cases of `vectors/generated/fixtures` and
//! `vectors/generated/corpus`:
//!
//! - the bus: the point `zeta` (a count `u32`, then `E` each), then the boundary blocks' column
//!   claims, a count (`u32`), each its column (`u32`), its point's length (`u32`, a prefix of
//!   `zeta`) and its value (`E`);
//! - the table sumcheck: the point `chi` (a count `u32`, then `E` each), then per table its log
//!   height (`u32`) and its columns' values there (a count `u32`, then `E` each);
//! - the Keccak reduction's output claim: the instance point (a count `u32`, then `E` each), then
//!   the claimed `value` (`E`);
//! - the opening's claims, in the order that feeds the batch's weights (the OOD sample's not among
//!   them): a count (`u32`), each its offset in the stack (`u64`), its point (a count `u32`, then
//!   `E` each) and its value (`E`); then the ring-switched claim: its offset (`u64`), its point
//!   (a count `u32`, then `E` each), and its 64 slice values (`E` each).

include!(concat!(env!("OUT_DIR"), "/vm_core.rs"));

#[allow(dead_code)]
#[path = "../../../.upstream/leanVM/crates/prover/lean_vm_core/tests/verifiers/fixture.rs"]
mod fixture;

#[path = "../dump.rs"]
mod dump;
use dump::*;
use fiat_shamir_prover::ProverState;
use isa::{CompiledProgram, KeccakFlags, Op, Program};
use primitives::field::{F64, F192, g_pow};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};
use verifier::layout::{
    GLOBAL_COLUMN_BASES, KeccakColumn, MEMORY_0, MEMORY_1, MEMORY_2, N_COLUMNS, NUM_GLOBAL_COLUMNS, TABLE_WIDTHS,
    block_kappa_sources, keccak_column,
};
use verifier::{n_xi_powers, xi_form_base, xi_offsets};
use vm_core::cpu::{self, QKECCAK, Stats, from_scalar, to_scalar};
use vm_core::{constraints, leaf, tables};

type Case = (Program, Vec<(String, Vec<Vec<F192>>)>, [F192; 2]);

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

fn set(o: u32, k: F192) -> Op {
    Op::Set { o, k: to_scalar(&k) }
}

fn w(x: u64) -> F192 {
    F192::new(x, 0, 0)
}

fn from_bytecode(prog: Vec<Op>, main_frame: u32) -> Program {
    Program::from(CompiledProgram {
        prog,
        hints: Default::default(),
        main_frame,
        fn_ranges: Vec::new(),
        src_lines: Vec::new(),
    })
}

fn limb(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn cells_of(bytes: &[u8]) -> Vec<F192> {
    bytes.chunks(16).map(|c| F192::new(limb(c, 0), limb(c, 8), 0)).collect()
}

fn keccak_op(m: [u32; 4], tail: u32, b8: u32, cap: u32, out: u32, flags: KeccakFlags) -> Op {
    Op::Keccak {
        m,
        tail,
        b8,
        cap,
        out,
        x: [19, 21],
        flags,
    }
}

fn sponge_program() -> Program {
    use primitives::hash::{PAD_FIRST, PAD_LAST};
    let msg: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
    let mut padded = msg;
    padded.resize(272, 0);
    padded[200] ^= PAD_FIRST;
    padded[271] ^= PAD_LAST;
    let cells = cells_of(&padded);
    let mut prog: Vec<Op> = cells
        .into_iter()
        .enumerate()
        .map(|(i, c)| set(2 + i as u32, c))
        .collect();
    prog.extend((19..23).map(|c| set(c, F192::ZERO)));
    let flags = KeccakFlags::default();
    let first = KeccakFlags {
        state: true,
        out_odd: true,
        ..flags
    };
    prog.push(keccak_op([2, 3, 4, 5], 6, 10, 19, 30, first));
    prog.extend((0..9).map(|c| Op::Xor {
        a: 30 + c,
        b: 10 + c,
        c: 50 + c,
    }));
    let second = KeccakFlags {
        in_odd: true,
        two: true,
        ..flags
    };
    prog.push(keccak_op([50, 51, 52, 53], 54, 58, 39, 60, second));
    let duplex = KeccakFlags { state: true, ..flags };
    prog.push(keccak_op([2, 3, 4, 5], 6, 38, 39, 62, duplex));
    while prog.len() < 63 {
        prog.push(set(100 + prog.len() as u32, F192::ONE));
    }
    prog.push(Op::Xor { a: 0, b: 0, c: 0 });
    from_bytecode(prog, 200)
}

fn th(input: &[u8]) -> [u8; 20] {
    primitives::hash::hash(input)[..20].try_into().unwrap()
}

fn padded(msg: &[u8]) -> [u8; 144] {
    let mut b = [0u8; 144];
    b[..msg.len()].copy_from_slice(msg);
    b[msg.len()] ^= primitives::hash::PAD_FIRST;
    b[primitives::hash::RATE - 1] ^= primitives::hash::PAD_LAST;
    b
}

fn message_cells(block: &[u8; 144], fill: u64) -> [F192; 9] {
    std::array::from_fn(|c| match c {
        8 => F192::new(limb(block, 128), fill, 0),
        c => F192::new(limb(block, 16 * c), limb(block, 16 * c + 8), 0),
    })
}

fn val_message_cells(block: &[u8; 144], fill: u64) -> [F192; 9] {
    let mut b = *block;
    b[42..82].fill(0);
    message_cells(&b, fill)
}

fn slot(v: &[u8]) -> Vec<F192> {
    let mut b = [0u8; 32];
    b[..v.len()].copy_from_slice(v);
    cells_of(&b)
}

fn value_and_placed_program() -> Program {
    let bytes = |n: usize, seed: u32| -> Vec<u8> { (0..n as u32).map(|i| (i * seed + 5) as u8).collect() };
    let prefix = |tag: u8| [&bytes(41, 13)[..], &[tag]].concat();
    let (x0, sib, around) = (bytes(20, 29), bytes(20, 31), bytes(48, 37));
    let s1 = th(&[&prefix(1)[..], &x0].concat());
    let s2 = th(&[&prefix(2)[..], &s1].concat());
    let even_msg = bytes(120, 41);
    let even = th(&even_msg);
    let step = |tag: u8, x: &[u8]| val_message_cells(&padded(&[&prefix(tag)[..], x].concat()), 0x5a5a);
    let (c1, c2) = (step(1, &x0), step(2, &s1));
    let c3 = val_message_cells(&padded(&[&prefix(3)[..], &sib, &s2].concat()), 0x5a5a);
    let c4 = message_cells(&padded(&even_msg), 0xdead);
    let mut at14 = around;
    at14[14..34].copy_from_slice(&even);
    let mut prog: Vec<Op> = (12..20).map(|c| set(c, F192::ZERO)).collect();
    for (cells, at) in [(&c1, 120), (&c2, 140), (&c3, 160), (&c4, 180)] {
        prog.extend(cells.iter().zip(at..).map(|(&c, o)| set(o, c)));
    }
    let slots = [
        (slot(&x0), 40),
        (slot(&[0x01]), 42),
        (slot(&sib), 50),
        (cells_of(&at14), 100),
    ];
    for (cells, at) in slots {
        prog.extend(cells.into_iter().zip(at..).map(|(c, o)| set(o, c)));
    }
    let row = |at: u32, x: [u32; 2], out, flags| Op::Keccak {
        m: [at, at + 1, at + 2, at + 3],
        tail: at + 4,
        b8: at + 8,
        cap: 12,
        out,
        x,
        flags,
    };
    let placed = |val, place| KeccakFlags {
        val,
        place: Some(place),
        ..Default::default()
    };
    prog.extend([
        row(120, [40, 42], 46, placed(true, 0)),
        row(140, [46, 42], 60, placed(true, 0)),
        row(160, [50, 60], 82, placed(true, 6)),
        row(180, [16, 18], 100, placed(false, 14)),
    ]);
    while prog.len() < 63 {
        prog.push(set(200 + prog.len() as u32, F192::ONE));
    }
    prog.push(Op::Xor { a: 0, b: 0, c: 0 });
    from_bytecode(prog, 400)
}

fn halting_program() -> Program {
    let (last_pc, other_fp) = (F192::from(g_pow(7)), F192::from(g_pow(1)));
    let fill = Op::Xor { a: 0, b: 0, c: 0 };
    let code = vec![
        set(2, F192::ONE),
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

fn runs() -> Vec<(&'static str, Case)> {
    let pi = [w(7), w(11)];
    vec![
        ("keccak-rows-hash-through-memory", (sponge_program(), vec![], pi)),
        ("value-and-placed-rows", (value_and_placed_program(), vec![], pi)),
        ("halts-in-the-final-state", (halting_program(), vec![], pi)),
    ]
}

/// Upstream: `crates/prover/lean_vm_core/src/cpu/mod.rs`, lines 199-313 (`prove_execution`),
/// recording intermediate stage values to `stages.bin`.
fn prove_staged(
    program: &Program,
    witness: &[(String, Vec<Vec<F192>>)],
    public_input: [F192; 2],
    log_inv_rate: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut keccak_blocks = vm_core::keccak::Blocks::default();
    let exec = vm_core::cpu::execute::execute_with(program, witness, public_input, &mut keccak_blocks.0)
        .expect("the case runs");
    assert!(exec.unconstrained_reads.is_empty());
    let log_mem = exec.mem.len().trailing_zeros() as usize;
    let log_bytecode = program.prog.len().trailing_zeros() as usize;
    let layout = cpu::layout_of(log_bytecode, log_mem, exec.rows());
    let mut w = cpu::build(program, &exec, layout, keccak_blocks);
    drop(exec);
    let mut ps = ProverState::new(
        verifier::Digest(program.bytecode().fiat_shamir_iv()).words(),
        verifier::Digest(cpu::public_input_bytes(&public_input)).words(),
    );
    ps.add_scalar(F192::new(log_mem as u64, 0, 0));
    for n in w.layout.rows {
        ps.add_scalar(F192::new(n as u64, 0, 0));
    }
    ps.add_scalar(F192::new(log_inv_rate as u64, 0, 0));
    let committed = vm_core::pcs::commit(&mut ps, &w.q, w.layout.shape, log_inv_rate);
    let mut out = Vec::new();
    let owners = block_owners(
        log_bytecode,
        [w.layout.push.len(), w.layout.pull.len(), w.layout.count.len()],
    );
    let spans: Vec<(usize, usize)> = GLOBAL_COLUMN_BASES.into_iter().zip(TABLE_WIDTHS).collect();
    let (bus, table_claims) = {
        let l = &w.layout;
        let cols = w.columns();
        let bus = leaf::prove_balance(
            &l.push,
            &l.pull,
            &l.count,
            &cols,
            program.stacked_bytecode(),
            &owners,
            &spans,
            &mut ps,
        );
        let verifier_tables = verifier::layout::tables();
        let xi = ps.sample();
        let table_claims = constraints::prove(
            &airs(&l.taus, &bus, &cols, &spans, &verifier_tables, xi),
            &bus.point,
            &mut ps,
        );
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
    let output = keccak_output_claim(&mut ps, &table_claims);
    let slots = finish_claims(&w.layout, bus.claims, &table_claims, r_pi, public_input);
    put_points(&mut out, &output.instance);
    put_e(&mut out, output.value);
    let (offset, n_vars) = w.layout.window(QKECCAK);
    let opening = w.keccak_reduction.prove(&mut ps, &w.q[offset..][..1 << n_vars], &output);
    let ring = opening.into_pcs_claims(offset);
    put_u32(&mut out, slots.len() as u32);
    for claim in &slots {
        let vm_core::pcs::StackClaim::Point {
            offset,
            low_point,
            value,
        } = claim;
        put_u64(&mut out, *offset as u64);
        put_points(&mut out, low_point);
        put_e(&mut out, *value);
    }
    put_u64(&mut out, ring.offset as u64);
    put_points(&mut out, &ring.claims[0].suffix_point);
    let slices = ring.claims[0].s_hat_v.as_ref().expect("s_hat_v present");
    assert_eq!(slices.len(), 64);
    for &slice in slices {
        put_e(&mut out, slice);
    }
    vm_core::pcs::open(&mut ps, committed, w.q, &slots, &ring);
    (ps.into_proof(), out)
}

fn put_points(out: &mut Vec<u8>, point: &[F192]) {
    put_u32(out, point.len() as u32);
    point.iter().for_each(|&coordinate| put_e(out, coordinate));
}

fn block_owners(log_bytecode: usize, sides: [usize; 3]) -> [Vec<Option<(usize, usize)>>; 3] {
    let src = block_kappa_sources(log_bytecode);
    let mut it = src
        .into_iter()
        .map(|(source, _)| source.checked_sub(2).map(|t| (t, GLOBAL_COLUMN_BASES[t])));
    sides.map(|n| it.by_ref().take(n).collect())
}

fn airs<'a>(
    taus: &[usize; tables::N_TABLES],
    bus: &leaf::BusProof,
    cols: &'a [&'a [F64]],
    spans: &[(usize, usize)],
    verifier_tables: &[verifier::layout::Table],
    xi: F192,
) -> Vec<constraints::Air<'a>> {
    let base = xi_form_base(verifier_tables);
    let pows = primitives::field::powers(xi, n_xi_powers(verifier_tables));
    let offsets = xi_offsets(verifier_tables);
    tables::tables()
        .iter()
        .zip(taus.iter().zip(spans))
        .enumerate()
        .map(|(t, (&table, (&tau, &(start, n))))| {
            let identities = table.constraint(&pows[offsets[t]..][..verifier_tables[t].n_constraints()]);
            let bus_forms = (0..verifier::N_BUS_TREES).map(|s| bus.forms[s][t].scaled(pows[base + s]));
            constraints::Air {
                tau,
                cols: &cols[start..start + n],
                form: leaf::BusForm::sum(bus_forms.chain([identities])),
            }
        })
        .collect()
}

fn keccak_output_claim(ps: &mut ProverState, table_claims: &[constraints::Claims]) -> keccak_gkr::OutputClaim {
    use verifier::keccak::{INPUT_WORDS, OUTPUT_WORDS};
    let claims = &table_claims[verifier::layout::OP_KECCAK];
    let weights = primitives::multilinear::eq_table(&ps.sample_vec(verifier::KECCAK_WORD_BITS));
    let (out, input) = (
        &weights[..OUTPUT_WORDS],
        &weights[verifier::KECCAK_INPUT_BASE..][..INPUT_WORDS],
    );
    let out_evals = &claims.evals[tables::keccakt::V_OUT..][..OUTPUT_WORDS];
    let scalars = |words: &[F192], weights: fn(&[verifier::E]) -> Vec<verifier::E>| -> Vec<F192> {
        let words: Vec<_> = words.iter().map(to_scalar).collect();
        weights(&words).into_iter().map(from_scalar).collect()
    };
    keccak_gkr::OutputClaim {
        instance: claims.chi.clone(),
        weights: scalars(out, verifier::keccak::output_weights),
        value: out.iter().zip(out_evals).map(|(&w, &v)| w * v).sum(),
        block_weights: scalars(input, verifier::keccak::input_weights),
    }
}

fn finish_claims(
    l: &cpu::Layout,
    bus_claims: Vec<leaf::ColumnClaim>,
    table_claims: &[constraints::Claims],
    r_pi: F192,
    public_input: [F192; 2],
) -> Vec<vm_core::pcs::StackClaim> {
    let mut claims = bus_claims;
    claims.reserve(N_COLUMNS - NUM_GLOBAL_COLUMNS);
    for (t, table) in tables::tables().iter().enumerate() {
        for c in 0..table.n_committed_columns() {
            let col = GLOBAL_COLUMN_BASES[t] + c;
            if keccak_column(col).is_some_and(KeccakColumn::is_virtual) {
                continue;
            }
            claims.push(leaf::ColumnClaim {
                col,
                point: table_claims[t].chi.clone(),
                value: table_claims[t].evals[c],
            });
        }
    }
    let [a, b] = public_input;
    let limbs = [(a.c0, b.c0), (a.c1, b.c1), (a.c2, b.c2)];
    let mut point = vec![F192::ZERO; l.window(MEMORY_0).1];
    point[0] = r_pi;
    for col in [MEMORY_0, MEMORY_1, MEMORY_2] {
        let (x, y) = limbs[col - MEMORY_0];
        claims.push(leaf::ColumnClaim {
            col,
            point: point.clone(),
            value: primitives::multilinear::interp_k(F64(x), F64(y), r_pi),
        });
    }
    claims
        .into_iter()
        .map(|c| {
            if let Some(KeccakColumn::Slot(slot)) = keccak_column(c.col) {
                return vm_core::pcs::StackClaim::Point {
                    offset: l.window(QKECCAK).0 + (slot << c.point.len()),
                    low_point: c.point,
                    value: c.value,
                };
            }
            vm_core::pcs::StackClaim::Point {
                offset: l.window(c.col).0,
                low_point: c.point,
                value: c.value,
            }
        })
        .collect()
}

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
            "upstream prover: chain{steps} at rate {rate}, {threads} threads: {} us a proof ({} cycles)",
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

const STAGES: [&str; 7] = [
    "Execute program",
    "Build witness",
    "Commit",
    "Prove bus",
    "Prove constraints",
    "Keccak reduction",
    "PCS open",
];

struct StageTimes {
    stages: std::sync::Arc<std::sync::Mutex<HashMap<String, Duration>>>,
    open: std::sync::Mutex<HashMap<u64, (String, Instant)>>,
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
