//! Compiled programs, their runs and their witnesses, as upstream's stable prover computes them:
//! `zkdsl_compiler::compile`, `cpu::execute`, `cpu::layout_of` and the private `cpu::build`, which
//! the overlay of `build.rs` reaches.
//!
//!     cargo run --release --bin vm -- <output directory>
//!
//! Every number is little-endian. An `E` is its two limbs, `c0` then `c1`. A string is its byte
//! count (`u32`), then its bytes.
//!
//! `programs/<name>/` holds the programs of `formal/lean_vm/scripts/export-rust.sh`, the source of
//! `vectors/generated/fixtures` and `vectors/generated/corpus`: the chain of
//! `crates/stable_prover/lean_vm_core/tests/verifiers/fixture.rs` at 4, 16, 300, 1000 and 5000
//! loop steps, and every program of `crates/zkdsl_compiler/tests/programs` that declares its public
//! input, named as the script names them (`hash_slices.py` is `hash-slices`). A case of those sets
//! is a program at a rate, `<name>-rate<r>`, and the rate changes neither the run nor the witness.
//! Each directory holds:
//!
//! - `program.bin`, the `CompiledProgram`, as below.
//! - `streams.bin`, the witness streams, as below.
//! - `public_input.bin`, the two halves of the public input, `E` each.
//! - `execution.bin`, upstream's `Execution`: the cycles, `mem_used` and the memory's length
//!   (`u64` each), the six row counts in table order (`u64` each), then the count of
//!   `unconstrained_reads` (`u64`) and the cells (`u32` each).
//! - `layout.bin`, upstream's `layout_of` at the run's sizes: `log_bytecode` and `log_mem` (`u32`
//!   each), the six row counts (`u64` each), the six table logs (`u32` each), the stack shape's
//!   `mu` and lanes (`u32` each), its `committed_len` and the layout's `committed_size` (`u64`
//!   each), the column count (`u32`), then per column its placement's `n_vars` (`u32`, all ones for
//!   a virtual column) and `offset` (`u64`). Then `col_kappa_sources(log_bytecode)`: per column
//!   the source (`u32`, all ones for none) and the adjustment (`u32`). Then
//!   `block_kappa_sources(log_bytecode)`: the count (`u32`), then each pair as two `u32`.
//! - `digests.bin`, the witness `build` makes: the words of the stack `q` (`u64`) and the
//!   Keccak-256 of their bytes, then the words of the virtual columns (`u64`), the `KECCAK` output
//!   lanes in column order, and the Keccak-256 of their bytes, then the column count (`u32`) and
//!   per column the Keccak-256 of its words as `Witness::columns` views them.
//! - `stack.bin`, the stack `q` itself, `u64` each, for the programs whose stack has at most
//!   `STACK_WORDS_WRITTEN_MAX` words.
//!
//! `runs/<name>/` holds runs of upstream's interpreter that pin known answers and faults: the
//! programs of upstream's interpreter tests (`crates/stable_prover/lean_vm_core/src/cpu/mod.rs`) and
//! of the zkDSL suite tests that execute (`crates/zkdsl_compiler/tests/suite/`), each named after
//! its test, and programs written here to reach every `Fault` and every hint. Each directory holds
//! `program.bin`, `streams.bin` and `public_input.bin`, as above, and `outcome.bin`: a `u32`, 0 for
//! a run and 1 for a fault. A run continues as `execution.bin` does, then the Keccak-256 of its
//! memory image, 16 bytes per cell. A fault continues with the `pc` (`u32`), the kind (`u32`), then
//! the fields of every kind in one record: a cell (`u32`), three `E` (`had`, `new`, `value`), a
//! word of `K` (`u64`), a frame pointer (`u32`) and a string. The kinds, in `Fault`'s order:
//! 0 `Conflict` (cell, had, new, the hint's name or empty), 1 `WildPointer` (value),
//! 2 `NotInK` (the string is `what`, value), 3 `NotAGPower` (`what`, the word), 4
//! `BackSolveThroughZero`, 5 `Witness` (the message), 6 `OutOfMemory`, 7 `HaltOutsideMain` (fp),
//! 8 `StepLimit`. The fields a kind does not name are zero.
//!
//! `program.bin`: the instruction count (a power of two), `main_frame`, the hint count, the name
//! count (`u32` each); the names, each a string; the instructions, each twelve `u32`; the hints,
//! each twelve `u32`, by pc, and in their order at one pc; then the arm sizes the `AllocArm` hints
//! index, their count and the sizes (`u32` each). `fn_ranges` and `src_lines` are debug data and
//! are not written.
//!
//! An instruction is its opcode, then its operands, the rest zero:
//! 0 `Xor` and 1 `Mul`: `a`, `b`, `c`. 2 `Set`: `o`, then `k` as four `u32`, the low half of `c0`
//! first. 3 `Deref`: `o1`, `o2`, `o3`, `mode` (0 `Cell`, 1 `Pc`, 2 `Fp`). 4 `Jump`: `oc`, `od`,
//! `of`. 5 `Keccak`: `m[0..4]`, `tail`, `b8`, `cap`, `out`, `in_odd`, `out_odd`, `out_cells` (0
//! `One`, 1 `Two`, 2 `All`).
//!
//! A hint is its pc, its kind in `RHint`'s order, then its fields, the rest zero. A `BitsDest` is
//! two fields, its kind (0 `Stack`, 1 `Heap`) and its offset. A name is its index among the names.
//! 0 `FrameAddress`: `offset`. 1 `AllocFrames`: `ptr`, `size`, `end`, `start_inverse` as two
//! `u32` (low first), `tail`. 2 `Alloc`: `ptr`, `size`. 3 `AllocDyn`: `ptr`, `size`. 4 `AllocArm`: `ptr`,
//! `sel`, the count of `sizes` and the index of the first among the arm sizes. 5 `CellAddress`:
//! `ptr`, `cell`. 6 `WitnessStack`: name, `base`, `len`. 7 `WitnessHeap`: name, `ptr`, `lo`,
//! `len`. 8 `Log2Ceil`: `bits`, `dst`, `nbits`, `floor`. 9 `BitDecompose`: `value`, `bits`,
//! `nbits`. 10 `BitDecomposeExp`: `value`, `bits`, `nbits`. 11 `DigitDecomposeExp`: `value`,
//! `dst`, `nbits`, `ndigits`, `digit_bits`, `start`, whether `start_cell` is given (0 or 1),
//! `start_cell`. 12 `WindowsExp`: `value`, `dest`, `at`, `start`, `width`, `count`.
//! 13 `FieldLimbs`: `value`, `base`, `len`. 14 `Inverse`: `value`, `dst`. 15 `Print`: the label's
//! name, `cell`.
//!
//! `streams.bin`: the stream count (`u32`), then per stream its name (a string), its entry count
//! (`u32`), and per entry its value count (`u32`) and values (`E` each).

include!(concat!(env!("OUT_DIR"), "/vm_core.rs"));

// The names upstream's crates take for the stable tree's, in the extern prelude, as `build.rs`'s
// copy and the two test files below expect them.
extern crate fiat_shamir_prover as fiat_shamir;
extern crate stable_keccak_gkr as keccak_gkr;
extern crate stable_lean_vm_core as lean_vm_core;
extern crate stable_parallel as parallel;
extern crate stable_pcs as pcs;
extern crate stable_primitives as primitives;

// The chain program and the suite's header readers, from the tests that define them, as
// `formal/lean_vm/scripts/export-rust.sh` includes them.
#[allow(dead_code)]
#[path = "../../../.upstream/leanVM/crates/stable_prover/lean_vm_core/tests/verifiers/fixture.rs"]
mod fixture;
#[allow(dead_code, unused_imports)]
#[path = "../../../.upstream/leanVM/crates/zkdsl_compiler/tests/suite/py_source.rs"]
mod py_source;

// The formats of `program.bin`, `streams.bin` and `public_input.bin`, which the `workloads`
// exporter writes too.
#[path = "../dump.rs"]
mod dump;
use dump::*;
use isa::{CompiledProgram, DerefMode, Op, OutCells, Program, RHint};
use primitives::field::{F64, F128, g_pow};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use vm_core::cpu::{self, ExecError, Execution, Fault};

/// Above this the stack is pinned by its digests alone, so the vectors stay small.
const STACK_WORDS_WRITTEN_MAX: usize = 1 << 16;

/// A program, its witness streams and its public input.
type Case = (Program, Vec<(String, Vec<Vec<F128>>)>, [F128; 2]);

/// The run's sizes and reads, as `execution.bin` and a run's `outcome.bin` hold them.
fn execution_bytes(out: &mut Vec<u8>, exec: &Execution) {
    put_u64(out, exec.cycles as u64);
    put_u64(out, exec.mem_used as u64);
    put_u64(out, exec.mem.len() as u64);
    exec.rows().iter().for_each(|&n| put_u64(out, n as u64));
    put_u64(out, exec.unconstrained_reads.len() as u64);
    exec.unconstrained_reads.iter().for_each(|&c| put_u32(out, c));
}

fn memory_digest(exec: &Execution) -> [u8; 32] {
    let mut image = Vec::with_capacity(16 * exec.mem.len());
    for i in 0..exec.mem.len() {
        let word = exec.mem.word(i);
        image.extend(word.c0.to_le_bytes());
        image.extend(word.c1.to_le_bytes());
    }
    keccak256::hash(&image)
}

fn words_digest(words: &[F64]) -> [u8; 32] {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.0.to_le_bytes()).collect();
    keccak256::hash(&bytes)
}

const NONE: u32 = u32::MAX;

fn layout_bytes(program: &Program, layout: &cpu::Layout, log_mem: usize) -> Vec<u8> {
    let log_bytecode = program.prog.len().trailing_zeros() as usize;
    let mut out = Vec::new();
    put_u32(&mut out, log_bytecode as u32);
    put_u32(&mut out, log_mem as u32);
    layout.rows.iter().for_each(|&n| put_u64(&mut out, n as u64));
    layout.taus.iter().for_each(|&t| put_u32(&mut out, t as u32));
    put_u32(&mut out, layout.shape.mu as u32);
    put_u32(&mut out, layout.shape.n_lanes as u32);
    put_u64(&mut out, layout.shape.committed_len() as u64);
    put_u64(&mut out, layout.committed_size() as u64);
    put_u32(&mut out, layout.placements.len() as u32);
    for placement in &layout.placements {
        let n_vars = if placement.n_vars == usize::MAX { NONE } else { placement.n_vars as u32 };
        put_u32(&mut out, n_vars);
        put_u64(&mut out, placement.offset as u64);
    }
    for source in cpu::col_kappa_sources(log_bytecode) {
        let (source, adjustment) = source.map_or((NONE, 0), |(s, a)| (s as u32, a as u32));
        put_u32(&mut out, source);
        put_u32(&mut out, adjustment);
    }
    let blocks = cpu::block_kappa_sources(log_bytecode);
    put_u32(&mut out, blocks.len() as u32);
    for (source, adjustment) in blocks {
        put_u32(&mut out, source as u32);
        put_u32(&mut out, adjustment as u32);
    }
    out
}

fn write(directory: &Path, file: &str, bytes: &[u8]) {
    fs::write(directory.join(file), bytes).unwrap_or_else(|e| panic!("write {file}: {e}"));
}

/// A program of `programs/`: its run, layout and witness.
fn export_program(directory: &Path, (program, witness, public_input): &Case) {
    fs::create_dir_all(directory).expect("create the program's directory");
    write(directory, "program.bin", &program_bytes(program));
    write(directory, "streams.bin", &streams_bytes(witness));
    write(directory, "public_input.bin", &public_input_bytes(public_input));
    let start = std::time::Instant::now();
    let exec = cpu::execute(program, witness, *public_input).expect("the program runs");
    let execute_seconds = start.elapsed().as_secs_f64();
    let mut execution = Vec::new();
    execution_bytes(&mut execution, &exec);
    write(directory, "execution.bin", &execution);

    let log_mem = exec.mem.len().trailing_zeros() as usize;
    let log_bytecode = program.prog.len().trailing_zeros() as usize;
    let layout = cpu::layout_of(log_bytecode, log_mem, exec.rows());
    write(directory, "layout.bin", &layout_bytes(program, &layout, log_mem));

    let built = cpu::build(program, &exec, layout);
    let mut digests = Vec::new();
    put_u64(&mut digests, built.q.len() as u64);
    digests.extend(words_digest(&built.q));
    let virtual_words: Vec<F64> = built.virt.iter().flat_map(|(_, words)| words.iter().copied()).collect();
    put_u64(&mut digests, virtual_words.len() as u64);
    digests.extend(words_digest(&virtual_words));
    let columns = built.columns();
    put_u32(&mut digests, columns.len() as u32);
    columns.iter().for_each(|column| digests.extend(words_digest(column)));
    write(directory, "digests.bin", &digests);
    if built.q.len() <= STACK_WORDS_WRITTEN_MAX {
        let stack: Vec<u8> = built.q.iter().flat_map(|w| w.0.to_le_bytes()).collect();
        write(directory, "stack.bin", &stack);
    }
    println!(
        "{}: 2^{log_bytecode} instructions, {} cycles in {:.0} us, 2^{log_mem} cells, 2^{} stack, {} words committed",
        directory.file_name().unwrap().to_string_lossy(),
        exec.cycles,
        execute_seconds * 1e6,
        built.layout.shape.mu,
        built.q.len()
    );
}

fn fault_bytes(out: &mut Vec<u8>, error: &ExecError) {
    put_u32(out, error.pc);
    let (mut cell, mut had, mut new, mut value, mut word, mut fp) = (0, F128::ZERO, F128::ZERO, F128::ZERO, 0, 0);
    let mut text = String::new();
    let kind = match &error.fault {
        Fault::Conflict {
            cell: c,
            had: h,
            new: n,
            hint,
        } => {
            (cell, had, new) = (*c, *h, *n);
            text = hint.unwrap_or("").to_string();
            0
        }
        Fault::WildPointer { value: v } => {
            value = *v;
            1
        }
        Fault::NotInK { what, value: v } => {
            (text, value) = (what.to_string(), *v);
            2
        }
        Fault::NotAGPower { what, value: v } => {
            (text, word) = (what.to_string(), v.0);
            3
        }
        Fault::BackSolveThroughZero => 4,
        Fault::Witness(message) => {
            text = message.clone();
            5
        }
        Fault::OutOfMemory => 6,
        Fault::HaltOutsideMain { fp: f } => {
            fp = *f;
            7
        }
        Fault::StepLimit => 8,
    };
    put_u32(out, kind);
    put_u32(out, cell);
    put_e(out, had);
    put_e(out, new);
    put_e(out, value);
    put_u64(out, word);
    put_u32(out, fp);
    put_string(out, &text);
}

/// A run of `runs/`: the program, its inputs and what upstream's interpreter makes of them.
fn export_run(root: &Path, name: &str, (program, witness, public_input): &Case) {
    let directory = root.join(name);
    fs::create_dir_all(&directory).expect("create the run's directory");
    write(&directory, "program.bin", &program_bytes(program));
    write(&directory, "streams.bin", &streams_bytes(witness));
    write(&directory, "public_input.bin", &public_input_bytes(public_input));
    let mut outcome = Vec::new();
    match cpu::execute(program, witness, *public_input) {
        Ok(exec) => {
            put_u32(&mut outcome, 0);
            execution_bytes(&mut outcome, &exec);
            outcome.extend(memory_digest(&exec));
            println!("runs/{name}: {} cycles", exec.cycles);
        }
        Err(error) => {
            put_u32(&mut outcome, 1);
            fault_bytes(&mut outcome, &error);
            println!("runs/{name}: {error}");
        }
    }
    write(&directory, "outcome.bin", &outcome);
}

/// A program of crates/zkdsl_compiler/tests/programs with its `# public_input:` and `# witness`
/// annotations; `None` for a program without a declared public input.
fn suite_program(path: &Path) -> Option<Case> {
    let source = fs::read_to_string(path).expect("read suite program");
    let public_input = py_source::public_input(&source)?;
    let program = Program::from(zkdsl_compiler::compile(&zkdsl_compiler::parse(&source).expect("parse")));
    Some((program, py_source::witness(&source), public_input))
}

fn chain_case(steps: usize) -> Case {
    let (program, public_input) = fixture::chain(steps);
    (program, Vec::new(), public_input)
}

/// The programs of the fixtures and of the corpus, each once.
fn programs(checkout: &Path) -> Vec<(String, Case)> {
    let directory = checkout.join("crates/zkdsl_compiler/tests/programs");
    let mut paths: Vec<_> = fs::read_dir(&directory)
        .expect("suite programs")
        .map(|entry| entry.expect("directory entry").path())
        .filter(|path| path.extension().is_some_and(|x| x == "py"))
        .collect();
    paths.sort();
    let mut programs = Vec::new();
    for path in paths {
        if let Some(case) = suite_program(&path) {
            let name = path.file_stem().unwrap().to_string_lossy().replace('_', "-");
            programs.push((name, case));
        }
    }
    for steps in [4usize, 16, 300, 1000, 5000] {
        programs.push((format!("chain{steps}"), chain_case(steps)));
    }
    programs
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, directory] = arguments.as_slice() else {
        panic!("usage: vm <output directory>");
    };
    let out = Path::new(directory);
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.upstream/leanVM");
    for (name, case) in programs(&checkout) {
        export_program(&out.join("programs").join(name), &case);
    }
    let runs_root = out.join("runs");
    for (name, case) in runs::all() {
        export_run(&runs_root, &name, &case);
    }
}

/// The runs: upstream's interpreter tests, the suite tests that execute, and programs that reach
/// each fault and each hint.
mod runs {
    use super::*;

    fn w(x: u64) -> F128 {
        F128::new(x, 0)
    }

    fn g(k: usize) -> F128 {
        F128::from(g_pow(k))
    }

    /// `SET` of a prover word.
    fn set(o: u32, k: F128) -> Op {
        Op::Set {
            o,
            k: verifier::E::new(k.c0, k.c1),
        }
    }

    const FILL: Op = Op::Xor { a: 0, b: 0, c: 0 };

    /// A hand-assembled program, as `cpu/mod.rs`'s tests build one: no debug information, started
    /// at `(pc, fp) = (0, 0)`, padded with `FILL` to a power of two, the last slot the halt.
    fn assembled(mut prog: Vec<Op>, main_frame: u32, hints: Vec<(u32, RHint)>) -> Program {
        let len = (prog.len() + 1).next_power_of_two();
        prog.resize(len, FILL);
        let mut map: HashMap<u32, Vec<RHint>> = HashMap::new();
        for (pc, hint) in hints {
            map.entry(pc).or_default().push(hint);
        }
        Program::from(CompiledProgram {
            prog,
            hints: map,
            main_frame,
            fn_ranges: Vec::new(),
            src_lines: Vec::new(),
        })
    }

    fn compiled(source: &str) -> Program {
        let ast = zkdsl_compiler::parse(source).unwrap_or_else(|e| panic!("parse: {e}\n{source}"));
        Program::from(zkdsl_compiler::compile(&ast))
    }

    fn stream(name: &str, entries: Vec<Vec<F128>>) -> (String, Vec<Vec<F128>>) {
        (name.to_string(), entries)
    }

    /// `cpu/mod.rs`'s `keccak_program`: two KECCAK rows, the second reading the first's output.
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
        assembled(prog, 64, Vec::new())
    }

    /// `cpu/mod.rs`'s `partial_keccak_program`.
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
        assembled(prog, 64, Vec::new())
    }

    /// `cpu/mod.rs`'s `halts_in_the_final_state`, with `last` in the last slot.
    fn halting_program(last: Op) -> Program {
        let code = vec![
            set(2, F128::ONE),
            set(3, g(7)),
            set(4, g(1)),
            Op::Jump { oc: 2, od: 3, of: 4 },
            FILL,
            FILL,
            FILL,
            last,
        ];
        Program::from(CompiledProgram {
            prog: code,
            hints: HashMap::new(),
            main_frame: 8,
            fn_ranges: Vec::new(),
            src_lines: Vec::new(),
        })
    }

    fn interpreter_tests(runs: &mut Vec<(String, Case)>) {
        let pi = [w(7), w(11)];
        runs.push(("keccak-writes-only-requested-cells".into(), (partial_keccak_program(), vec![], pi)));
        let a = F128::new(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);
        let b = F128::new(0xdead_beef_cafe_babe, 0x0bad_f00d_0bad_f00d);
        let pad = F128::new(primitives::hash::PAD_FIRST as u64, 0);
        let end = F128::new(primitives::hash::END_BIT, 0x5555);
        let program = keccak_program(a, b, [pad, F128::ZERO, F128::ZERO, F128::ZERO], end);
        runs.push(("keccak-permutes-in-both-layouts".into(), (program, vec![], pi)));
        let jumping = halting_program(Op::Jump { oc: 1, od: 2, of: 1 });
        runs.push(("halts-in-the-final-state".into(), (jumping, vec![], pi)));
        let falling = halting_program(set(5, F128::ONE));
        runs.push(("halt-outside-main".into(), (falling, vec![], pi)));
        let x = F128::new(0x0123_4567_89ab_cdef, 0xfeed_face_dead_beef);
        let y = F128::new(0x9999_aaaa_bbbb_cccc, 0x1357_9bdf_2468_ace0);
        let program = assembled(vec![set(2, x), set(3, y), Op::Mul { a: 2, b: 3, c: 4 }], 5, vec![]);
        runs.push(("mul-128bit-word".into(), (program, vec![], [w(1), w(2)])));
    }

    /// Programs written here, each reaching one fault or one corner of the machine.
    fn machine_corners(runs: &mut Vec<(String, Case)>) {
        let zero = [F128::ZERO; 2];
        let deref = |o1, o2, o3, mode| Op::Deref { o1, o2, o3, mode };
        let mut add = |name: &str, program: Program, witness: Vec<(String, Vec<Vec<F128>>)>| {
            runs.push((name.to_string(), (program, witness, zero)));
        };
        add("conflict", assembled(vec![set(2, w(1)), set(2, w(2))], 8, vec![]), vec![]);
        let inverse = RHint::Inverse { value: 2, dst: 3 };
        add("conflict-in-a-hint", assembled(vec![set(3, w(7)), set(2, w(5))], 8, vec![(1, inverse)]), vec![]);
        let wild = vec![set(2, w(3)), deref(2, 0, 3, DerefMode::Cell)];
        add("wild-pointer", assembled(wild, 8, vec![]), vec![]);
        let high = vec![set(2, F128::new(2, 1)), deref(2, 0, 3, DerefMode::Cell)];
        add("wild-pointer-outside-k", assembled(high, 8, vec![]), vec![]);
        let far = vec![set(2, g(1 << 28)), deref(2, 0, 3, DerefMode::Cell)];
        add("wild-pointer-past-the-cells", assembled(far, 8, vec![]), vec![]);
        let condition = vec![set(2, F128::new(0, 1)), Op::Jump { oc: 2, od: 2, of: 2 }];
        add("jump-condition-outside-k", assembled(condition, 8, vec![]), vec![]);
        let target = vec![set(2, w(1)), set(3, w(3)), Op::Jump { oc: 2, od: 3, of: 2 }];
        add("jump-target-not-a-g-power", assembled(target, 8, vec![]), vec![]);
        let past = vec![set(2, w(1)), set(3, g(4)), Op::Jump { oc: 2, od: 3, of: 2 }];
        add("jump-target-past-the-bytecode", assembled(past, 8, vec![]), vec![]);
        let frame = vec![set(2, w(1)), set(3, g(1)), set(4, w(6)), Op::Jump { oc: 2, od: 3, of: 4 }];
        add("jump-frame-not-a-g-power", assembled(frame, 8, vec![]), vec![]);
        let solve = vec![set(4, w(6)), set(2, w(3)), Op::Mul { a: 2, b: 3, c: 4 }];
        add("mul-back-solves", assembled(solve.clone(), 8, vec![]), vec![]);
        let swapped = vec![set(4, w(6)), set(3, w(3)), Op::Mul { a: 2, b: 3, c: 4 }];
        add("mul-back-solves-the-first-operand", assembled(swapped, 8, vec![]), vec![]);
        let through_zero = vec![set(4, w(1)), set(2, F128::ZERO), Op::Mul { a: 2, b: 3, c: 4 }];
        add("mul-back-solve-through-zero", assembled(through_zero, 8, vec![]), vec![]);
        add("unconstrained-reads", assembled(vec![Op::Xor { a: 2, b: 3, c: 4 }, set(5, w(1))], 8, vec![]), vec![]);
        let link = vec![set(2, w(1)), deref(2, 10, 11, DerefMode::Cell), set(11, w(42))];
        add("deref-links-two-unwritten-cells", assembled(link, 16, vec![]), vec![]);
        let chain = vec![
            set(2, w(1)),
            deref(2, 10, 11, DerefMode::Cell),
            deref(2, 12, 11, DerefMode::Cell),
            deref(2, 13, 10, DerefMode::Cell),
            set(12, w(9)),
        ];
        add("deref-links-carry-a-write", assembled(chain, 16, vec![]), vec![]);
        let clash = vec![
            set(2, w(1)),
            deref(2, 10, 11, DerefMode::Cell),
            set(10, w(7)),
            set(11, w(8)),
        ];
        add("deref-link-conflict", assembled(clash, 16, vec![]), vec![]);
        let modes = vec![set(2, w(1)), deref(2, 5, 6, DerefMode::Pc), deref(2, 7, 6, DerefMode::Fp)];
        add("deref-stores-pc-and-fp", assembled(modes, 8, vec![]), vec![]);
        let touch = vec![set(2, w(1)), deref(2, 9, 10, DerefMode::Cell)];
        add("deref-touch-leaves-both-unwritten", assembled(touch, 16, vec![]), vec![]);

        let pop = |pc| (pc, RHint::WitnessStack { name: "w".into(), base: 4, len: 2 });
        let popping = || assembled(vec![set(2, w(0)), set(3, w(0))], 8, vec![pop(0)]);
        let entry = |values: &[u64]| values.iter().map(|&v| w(v)).collect::<Vec<_>>();
        add("witness-stream-missing", popping(), vec![]);
        add("witness-entry-too-long", popping(), vec![stream("w", vec![entry(&[1, 2, 3])])]);
        add("witness-stream-pops", popping(), vec![stream("w", vec![entry(&[1, 2])])]);
        let twice = assembled(vec![set(2, w(0)), set(3, w(0))], 8, vec![pop(0), pop(1)]);
        add("witness-stream-exhausted", twice, vec![stream("w", vec![entry(&[1, 2])])]);
        let duplicate = vec![stream("w", vec![entry(&[1, 2])]), stream("w", vec![entry(&[1, 2])])];
        add("witness-stream-given-twice", popping(), duplicate);
        let heap = |pc| (pc, RHint::WitnessHeap { name: "h".into(), ptr: 2, lo: 3, len: 2 });
        let heap_program = assembled(vec![set(2, g(20)), set(3, w(0))], 32, vec![heap(1)]);
        add("witness-heap", heap_program, vec![stream("h", vec![entry(&[5, 6])])]);

        add("main-frame-past-the-cells", assembled(vec![set(2, w(1))], 1 << 28, vec![]), vec![]);
        let alloc = (0, RHint::Alloc { ptr: 2, size: 1 << 28 });
        add("alloc-past-the-cells", assembled(vec![set(3, w(1))], 8, vec![alloc]), vec![]);
        let allocs = vec![
            (0, RHint::Alloc { ptr: 2, size: 5 }),
            (0, RHint::Alloc { ptr: 3, size: 3 }),
            (1, RHint::AllocDyn { ptr: 4, size: 5 }),
        ];
        let alloc_program = assembled(vec![set(5, g(6)), set(6, w(0))], 8, allocs);
        add("alloc-reserves-in-order", alloc_program, vec![]);
        // A pointer cell takes one base: a second reservation into it conflicts.
        let twice = vec![(0, RHint::Alloc { ptr: 2, size: 5 }), (1, RHint::Alloc { ptr: 2, size: 7 })];
        add("alloc-twice-conflicts", assembled(vec![set(5, w(0)), set(6, w(0))], 8, twice), vec![]);
        let frames = RHint::AllocFrames {
            ptr: 2,
            size: 4,
            end: 3,
            start_inverse: verifier::K(g_pow(1).0).inv(),
            tail: 0,
        };
        let frames_program = assembled(vec![set(3, g(6)), set(4, w(0))], 8, vec![(1, frames)]);
        add("alloc-frames", frames_program, vec![]);
        let frames_tail = RHint::AllocFrames {
            ptr: 2,
            size: 4,
            end: 3,
            start_inverse: verifier::K(g_pow(1).0).inv(),
            tail: 2,
        };
        let frames_tail_program = assembled(vec![set(3, g(6)), set(4, w(0))], 8, vec![(1, frames_tail)]);
        add("alloc-frames-tail", frames_tail_program, vec![]);
        let arm = |pc| (pc, RHint::AllocArm { ptr: 2, sel: 3, sizes: vec![3, 9, 4] });
        let arm_program = |k| assembled(vec![set(3, g(k)), set(4, w(0)), set(5, w(0))], 8, vec![arm(1), (2, RHint::Alloc { ptr: 4, size: 2 })]);
        add("alloc-arm", arm_program(1), vec![]);
        add("alloc-arm-selector-past-the-sizes", arm_program(3), vec![]);
        let not_in_k = assembled(vec![set(3, F128::new(1, 1)), set(4, w(0))], 8, vec![arm(1)]);
        add("alloc-arm-selector-outside-k", not_in_k, vec![]);
        // The address of cell 5, written to cell 2, then a `DEREF` through it reads cell 5 back.
        let address = (0, RHint::CellAddress { ptr: 2, cell: 5 });
        let addressing = vec![set(5, w(9)), deref(2, 0, 6, DerefMode::Cell)];
        add("cell-address", assembled(addressing, 8, vec![address]), vec![]);
        // `g^-3`, no address, times `g^10`: the cell at `g^7`.
        let product = vec![set(2, F128::from(g_pow(3).inv())), set(7, w(5)), deref(2, 10, 3, DerefMode::Cell)];
        add("deref-through-the-product", assembled(product, 16, vec![]), vec![]);
        let print = RHint::Print { label: "x".into(), cell: 2 };
        let address = RHint::FrameAddress { offset: 40 };
        let printing = assembled(vec![set(2, w(3)), set(3, w(4))], 8, vec![(1, print), (1, address)]);
        add("print-and-frame-address", printing, vec![]);
    }

    fn inline_returns(runs: &mut Vec<(String, Case)>) {
        const STEP: &str = "
@inline
def step(cursor, acc):
    x = cursor[GEN ** 0]
    y = acc * x
    return y, x, cursor * GEN

@inline
def word(a, b, j: Const):
    w = a
    if const(j == 1):
        w = b
    return w

def main():
    public = 1
    seed = public[1]
    b = HeapBuf(2)
    for i in unroll(0, 2):
        b[GEN ** i] = seed * GEN ** i
    cur = b
    acc = seed
    for i in unroll(0, 2):
        BODY
    out = HeapBuf(3)
    out[1] = acc
    out[GEN] = x
    out[GEN ** 2] = WORD
    return
";
        let call = STEP
            .replace("BODY", "acc, x, cur = step(cur, acc)")
            .replace("WORD", "word(acc, x, 1)");
        let in_place = STEP
            .replace("BODY", "x = cur[GEN ** 0]\n        acc = acc * x\n        cur = cur * GEN")
            .replace("WORD", "x");
        let public = [F128::from(F64(0x1234_5678)), F128::ZERO];
        runs.push(("inline-returns-call".into(), (compiled(&call), vec![], public)));
        runs.push(("inline-returns-in-place".into(), (compiled(&in_place), vec![], public)));

        let src = |body: &str| {
            format!(
                "@inline\ndef scale(x, k):\n    return x * k\n\n@inline\ndef prod(a, b):\n    return a * b\n\n\
                 def main():\n    public = 1\n    w = public[1]\n    s = StackBuf(1)\n    {body}\n    out = HeapBuf(2)\n    \
                 out[1] = y\n    out[GEN] = s[0]\n    return\n"
            )
        };
        let call = compiled(&src("y = w * scale(2, 3)\n    s[0] = prod(w, w)"));
        let in_place = compiled(&src("y = w * 6\n    s[0] = w * w"));
        runs.push(("constant-arguments-call".into(), (call, vec![], public)));
        runs.push(("constant-arguments-in-place".into(), (in_place, vec![], public)));
    }

    /// `inline_returns.rs`'s `inlined_calls_compute_what_real_calls_do`: each case, inlined and
    /// called, on each of its runs.
    fn inlined_calls(runs: &mut Vec<(String, Case)>) {
        const PRELUDE: &str = "
C = [GEN ** 2]

@inline
def five():
    return 5

@inline
def scale(x, k):
    return x * k + 0

@inline
def prod(a, b):
    return a * b

@inline
def first(s: StackBuf(1)):
    return s[0]

@inline
def sq(x):
    x = x * x
    return x

@inline
def rd(b, i):
    return b[i]

@inline
def pick(a, b, k: Const):
    r = five()
    if const(k == 1):
        r = b
    if const(k == 2):
        r = prod(a, b)
    return r

@inline
def pair(a, b, k: Const):
    return pick(a, b, k), a

@inline  # in both builds: only an inlined `StackBuf` return crosses a join
def run(s: StackBuf(1), t: StackBuf(1), k: Const):
    if const(k == 0):
        t = s
    return t
";
        let n = |v: u64| F64(v);
        let words = |v: &[F64]| v.iter().map(|&x| F128::from(x)).collect::<Vec<_>>();
        let pi = |a: F64, b: F64| [F128::from(a), F128::from(b)];
        let gk = |k: u128| F64::G.pow(k);
        let (a, b) = (n(3), n(5));
        let cases = [
            (
                "a-constant-return",
                "w = hint_witness(\"w\")\n    assert five() == w\n    assert w == five()\n    y = five()\n    \
                 p[1] = y\n    p[GEN] = w",
                vec![(words(&[n(5)]), pi(n(5), n(5))), (words(&[n(6)]), pi(n(5), n(6)))],
            ),
            (
                "a-constant-argument",
                "w = hint_witness(\"w\")\n    y = scale(w, 1)\n    s = StackBuf(1)\n    s[0] = scale(w, 1)\n    \
                 p[1] = y\n    p[GEN] = s[0] * scale(w, GEN)",
                vec![(words(&[n(7)]), pi(n(7), n(7) * n(7) * gk(1)))],
            ),
            (
                "a-constant-argument-takes-its-field-reading",
                "w = hint_witness(\"w\")\n    k = 7 - 2\n    p[1] = scale(w, 3 + 5) * k\n    p[GEN] = scale(w, 3 * 3)",
                vec![
                    (words(&[n(7)]), pi(n(7) * n(6) * n(5), n(7) * n(5))),
                    (words(&[n(7)]), pi(n(7) * n(8) * n(5), n(7) * n(9))),
                ],
            ),
            (
                "a-product-the-caller-computes-too",
                "a = hint_witness(\"w\")\n    b = hint_witness(\"w\")\n    c = hint_witness(\"w\")\n    \
                 assert prod(a, b) == c\n    assert a * b == c\n    y = prod(a, b)\n    p[1] = y\n    p[GEN] = a * b",
                vec![
                    (words(&[a, b, a * b]), pi(a * b, a * b)),
                    (words(&[a, b, n(6)]), pi(a * b, a * b)),
                ],
            ),
            (
                "a-returned-cell-is-still-write-once",
                "w = hint_witness(\"w\")\n    sb = StackBuf(1)\n    sb[0] = w\n    y = first(sb)\n    sb[0] = 9\n    \
                 p[1] = y\n    p[GEN] = first(sb)",
                vec![(words(&[n(9)]), pi(n(9), n(9))), (words(&[n(8)]), pi(n(8), n(8)))],
            ),
            (
                "match-joins",
                "x = hint_witness(\"w\")\n    a = hint_witness(\"w\")\n    b = hint_witness(\"w\")\n    \
                 assert log(x) < 3\n    u, v = match(log(x), range(0, 3), lambda i: pair(a, b, i))\n    \
                 r = match(log(x), range(0, 3), lambda i: pick(a, b, i))\n    s = [a]\n    t = [b]\n    \
                 q = match(log(x), range(0, 3), lambda i: run(s, t, i))\n    p[1] = u * v\n    p[GEN] = r * q",
                vec![
                    (words(&[gk(0), a, b]), pi(n(5) * a, n(5) * a)),
                    (words(&[gk(1), a, b]), pi(b * a, b * b)),
                    (words(&[gk(2), a, b]), pi(a * b * a, a * b * b)),
                    (words(&[gk(1), a, b]), pi(n(5) * a, n(5) * a)),
                ],
            ),
            (
                "a-g-power-and-a-constant-array-index",
                "w = hint_witness(\"w\")\n    b = HeapBuf(4)\n    b[GEN ** 2] = w\n    p[1] = rd(b, GEN ** 2)\n    \
                 p[GEN] = rd(b, C[0])",
                vec![(words(&[n(7)]), pi(n(7), n(7)))],
            ),
            (
                "a-nested-call-shadowing-its-argument",
                "x = hint_witness(\"w\")\n    y = sq(sq(x))\n    p[1] = y\n    p[GEN] = x",
                vec![(words(&[a]), pi(a * a * a * a, a))],
            ),
        ];
        for (name, main, case_runs) in cases {
            let src = format!("{PRELUDE}\ndef main():\n    p = GEN ** 0\n    {main}\n    return\n");
            let called = src.replace("@inline\n", "");
            for (index, (values, public)) in case_runs.into_iter().enumerate() {
                let witness = vec![stream("w", values.iter().map(|&x| vec![x]).collect())];
                for (build, program) in [("inlined", compiled(&src)), ("called", compiled(&called))] {
                    let run_name = format!("inlined-calls-{name}-{index}-{build}");
                    runs.push((run_name, (program, witness.clone(), public)));
                }
            }
        }
    }

    fn transcript_step(runs: &mut Vec<(String, Case)>) {
        use primitives::hash::{STATE_LANES, keccak_f};
        const SRC: &str = r#"
from snark_lib import *

Y = 18446744073709551616

@inline
def challenge_from_state(state):
    return state[0]

@inline
def fs_pack(rate, k: Const, x, tag):
    rate[2 * k] = x
    rate[2 * k + 1] = Y * tag
    return

def main():
    seed = [CAP_0, CAP_1, CAP_2, CAP_3, CAP_4]
    rate = StackBuf(2)
    fs_pack(rate, 0, X_LIT, 1)
    sp = StackBuf(13)
    keccak(rate[0:2], [0, 0], sp, cap=seed)
    first = challenge_from_state(sp)
    nxt = StackBuf(13)
    keccak([0, 0], [0, 0], nxt, cap=sp)
    second = challenge_from_state(nxt)
    p = GEN ** 0
    p[1] = first
    p[GEN] = second
    return
"#;
        let duplex = |state: &mut [u64; STATE_LANES], rate: &[u64]| {
            state[..16].fill(0);
            state[..rate.len()].copy_from_slice(rate);
            keccak_f(state);
            F128::new(state[0], state[1])
        };
        let literal = |x: F128| zkdsl_compiler::f128_literal(verifier::E::new(x.c0, x.c1));
        let mut state: [u64; STATE_LANES] = std::array::from_fn(|i| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1));
        keccak_f(&mut state);
        let cap: [F128; 5] = std::array::from_fn(|c| match c {
            0 => F128::new(state[16], 0),
            _ => F128::new(state[15 + 2 * c], state[16 + 2 * c]),
        });
        let mut src = SRC.replace("X_LIT", &literal(F128::new(5, 6)));
        for (c, x) in cap.into_iter().enumerate() {
            src = src.replace(&format!("CAP_{c}"), &literal(x));
        }
        let first = duplex(&mut state, &[5, 6, 0, 1]);
        let second = duplex(&mut state, &[]);
        let wrong = second + F128::new(1, 0);
        runs.push(("transcript-step".into(), (compiled(&src), vec![], [first, second])));
        runs.push(("transcript-step-wrong".into(), (compiled(&src), vec![], [first, wrong])));
    }

    fn range_checks(runs: &mut Vec<(String, Case)>) {
        for k in [65536, 65537] {
            let src = format!(
                "def main():\n    x = GEN ** 0\n    assert log x < {k}\n    p = 1\n    p[1] = x\n    p[GEN] = x\n    return\n"
            );
            runs.push((format!("range-check-complement-{k}"), (compiled(&src), vec![], [g(0); 2])));
        }
        let looped = "def main():\n    for i in mul_range(1, GEN ** 6):\n        assert log i < log GEN ** 6\n    \
                      p = 1\n    p[1] = 5\n    p[GEN] = 7\n    return\n";
        runs.push(("range-check-in-loop".into(), (compiled(looped), vec![], [w(5), w(7)])));
        let past = "def main():\n    x = GEN ** 5\n    assert log x < 268435472\n    return\n";
        runs.push(("range-check-bound-past-the-prover".into(), (compiled(past), vec![], [F128::ZERO; 2])));
        let hinted = "def main():\n    nb = StackBuf(1)\n    hint_witness(nb[0:1], \"n\")\n    n = nb[0]\n    \
                      assert_gpow(n)\n    x = GEN ** 3\n    assert log x < log n\n    p = 1\n    p[1] = x\n    p[GEN] = x\n    return\n";
        let witness = vec![stream("n", vec![vec![g(5000)]])];
        runs.push(("range-check-hinted-g-power".into(), (compiled(hinted), witness, [g(3); 2])));
        let runtime = "def main():\n    nb = StackBuf(1)\n    hint_witness(nb[0:1], \"n\")\n    n = nb[0]\n    \
                       assert log n < 64\n    x = GEN ** 5\n    assert log x < log n\n    assert log 1 < log n\n    \
                       p = 1\n    p[1] = x\n    p[GEN] = n\n    return\n";
        let witness = vec![stream("n", vec![vec![g(6)]])];
        runs.push(("range-check-runtime-bound".into(), (compiled(runtime), witness.clone(), [g(5), g(6)])));
        let low = vec![stream("n", vec![vec![g(5)]])];
        runs.push(("range-check-runtime-bound-fails".into(), (compiled(runtime), low, [g(5), g(5)])));
    }

    fn bit_hints(runs: &mut Vec<(String, Case)>) {
        let log2 = |floor: u32| {
            format!(
                "def main():\n    bits = HeapBuf(GEN ** 8)\n    hint_witness(bits[0:8], \"bits\")\n    \
                 g_mu = hint_log2_ceil(bits, 8, {floor})\n    p = 1\n    p[1] = g_mu\n    p[GEN] = 1\n    return\n"
            )
        };
        let bits_of = |v: u128| (0..8).map(|j| F128::from(F64(((v >> j) & 1) as u64))).collect::<Vec<_>>();
        let log2_ceil_of = |v: u128| if v <= 1 { 0 } else { (128 - (v - 1).leading_zeros()) as usize };
        for v in [1u128, 2, 3, 5, 8, 200] {
            let witness = vec![stream("bits", vec![bits_of(v)])];
            let want = [g(log2_ceil_of(v)), w(1)];
            runs.push((format!("log2-ceil-{v}"), (compiled(&log2(0)), witness, want)));
        }
        for (v, mu) in [(2u128, 5usize), (64, 6), (200, 8)] {
            let witness = vec![stream("bits", vec![bits_of(v)])];
            runs.push((format!("log2-ceil-{v}-floor-5"), (compiled(&log2(5)), witness, [g(mu), w(1)])));
        }
        const V: u64 = 0b1011_0110;
        let decompose = |decl: &str, idx: &str| {
            format!(
                "def main():\n    bits = {decl}\n    hint_decompose_bits(bits, {V}, 8)\n    acc = 0\n    \
                 for i in unroll(0, 8):\n        b = bits[{idx}]\n        bits[{idx}] = b * b\n        acc += b * (2 ** i)\n    \
                 assert acc == {V}\n    p = 1\n    p[1] = acc\n    p[GEN] = 1\n    return\n"
            )
        };
        let want = [w(V), w(1)];
        let heap = compiled(&decompose("HeapBuf(GEN ** 8)", "GEN ** i"));
        runs.push(("decompose-bits-heap".into(), (heap, vec![], want)));
        runs.push(("decompose-bits-stack".into(), (compiled(&decompose("StackBuf(8)", "i")), vec![], want)));
        let sharing = "def main():\n    src = StackBuf(4)\n    hint_witness(src, \"bits\")\n    bits = StackBuf(4)\n    \
                       for i in unroll(0, 4):\n        dup = src[i] * src[i]\n        bits[i] = src[i] * src[i]\n        \
                       assert dup == bits[i]\n    g_mu = hint_log2_ceil(bits, 4, 0)\n    p = 1\n    p[1] = g_mu\n    \
                       p[GEN] = 1\n    return\n";
        let bits: Vec<F128> = [1u64, 1, 0, 1].iter().map(|&b| w(b)).collect();
        runs.push(("log2-ceil-stack-run".into(), (compiled(sharing), vec![stream("bits", vec![bits])], [g(4), w(1)])));
        let probe = "def main():\n    w = StackBuf(1)\n    hint_witness(w, \"v\")\n    out = probe(w[0])\n    p = 1\n    \
                     p[1] = out\n    p[GEN] = 1\n    return\n\ndef probe(v):\n    bits = StackBuf(8)\n    \
                     hint_decompose_bits(bits, v, 8)\n    ptr = addr(bits)\n    acc = 0\n    for i in unroll(0, 8):\n        \
                     b = bits[i]\n        bits[i] = b * b\n        acc += b * (2 ** i)\n    assert acc == v\n    total = 0\n    \
                     for i in unroll(0, 8):\n        total += ptr[GEN ** i] * (2 ** i)\n    assert total == v\n    \
                     for x in mul_range(1, GEN ** 8):\n        chk = ptr[x]\n        assert chk * chk == chk\n    \
                     assert addr(bits) == ptr\n    return total\n";
        runs.push(("addr-names-the-frame-run".into(), (compiled(probe), vec![stream("v", vec![vec![w(V)]])], want)));
        let exponent = "def main():\n    bits = StackBuf(8)\n    hint_decompose_bits_exponent(bits, GEN ** 37, 8)\n    \
                        acc = 0\n    for i in unroll(0, 8):\n        acc += bits[i] * (2 ** i)\n    assert acc == 37\n    \
                        return\n";
        runs.push(("decompose-bits-exponent".into(), (compiled(exponent), vec![], [F128::ZERO; 2])));
        let windows = "def main():\n    d = StackBuf(5)\n    hint_windows_exponent(d, 4660, 0, 4, 4, 1)\n    \
                       assert d[1] == GEN ** 4\n    assert d[2] == GEN ** 3\n    assert d[3] == GEN ** 2\n    \
                       assert d[4] == GEN ** 1\n    return\n";
        runs.push(("windows-exponent".into(), (compiled(windows), vec![], [F128::ZERO; 2])));
        let digits = |start: &str| {
            format!(
                "def main():\n    d = StackBuf(4)\n    hint_decompose_digits_exponent(d, GEN ** 4660, 16, 4, 4, {start})\n    \
                 x = d[0]\n    y = d[1]\n    p = 1\n    p[1] = x\n    p[GEN] = y\n    return\n"
            )
        };
        runs.push(("decompose-digits-exponent".into(), (compiled(&digits("0")), vec![], [g(4), g(3)])));
        let runtime = digits("GEN ** 4").replace("def main():\n", "def main():\n    s = GEN ** 4\n");
        let runtime = runtime.replace("4, 4, GEN ** 4)", "4, 4, s)");
        runs.push(("decompose-digits-exponent-runtime-start".into(), (compiled(&runtime), vec![], [g(3), g(2)])));
        let limbs = "def main():\n    l = StackBuf(2)\n    v = 18446744073709551616 * 7 + 5\n    \
                     hint_f128_limbs(l, v)\n    assert l[0] == 5\n    assert l[1] == 7\n    return\n";
        runs.push(("f128-limbs".into(), (compiled(limbs), vec![], [F128::ZERO; 2])));
    }

    fn statements(runs: &mut Vec<(String, Case)>) {
        let zero = [F128::ZERO; 2];
        let div = "def main():\n    a = GEN ** 20\n    b = GEN ** 7\n    q = a / b\n    r = 1 / b\n    p = 1\n    \
                   p[1] = q * b\n    p[GEN] = r * b\n    return\n";
        runs.push(("field-division".into(), (compiled(div), vec![], [g(20), w(1)])));
        let pack = "@inline\ndef pack64x2(a, b):\n    assert_in_k(a, b)\n    return a + 18446744073709551616 * b\n\n\
                    def main():\n    ab = StackBuf(2)\n    hint_witness(ab, \"ab\")\n    packed = pack64x2(ab[0], ab[1])\n    \
                    p = 1\n    p[1] = packed\n    p[GEN] = packed\n    return\n";
        let witness = vec![stream("ab", vec![vec![w(5), w(7)]])];
        let packed = F128::new(5, 7);
        runs.push(("pack64x2".into(), (compiled(pack), witness, [packed, packed])));
        let print = "def main():\n    x = 5\n    y = x * GEN\n    print(y)\n    print(\"the product\", y * y)\n    \
                     b = HeapBuf(2)\n    b[1] = 3\n    print(b[1])\n    p = 1\n    p[1] = y\n    p[GEN] = b[1]\n    return\n";
        runs.push(("print".into(), (compiled(print), vec![], [F128::from(F64(5) * g_pow(1)), w(3)])));
        let ne = "def main():\n    x = GEN ** 5\n    y = GEN ** 7\n    z = x * y\n    assert z != x\n    assert z != y\n    \
                  p = 1\n    p[1] = z\n    p[GEN] = x\n    return\n";
        runs.push(("assert-not-equal".into(), (compiled(ne), vec![], [g(12), g(5)])));
        let ne_fails = "def main():\n    ab = StackBuf(2)\n    hint_witness(ab, \"ab\")\n    assert ab[0] != ab[1]\n    \
                        return\n";
        let same = vec![stream("ab", vec![vec![w(9), w(9)]])];
        runs.push(("assert-not-equal-fails".into(), (compiled(ne_fails), same, zero)));
        let ne_loop = "def main():\n    c = GEN ** 9\n    for i in mul_range(1, GEN ** 6):\n        assert i != c\n    \
                       p = 1\n    p[1] = 5\n    p[GEN] = 7\n    return\n";
        runs.push(("assert-not-equal-in-loop".into(), (compiled(ne_loop), vec![], [w(5), w(7)])));
        let failed = "\ndef main():\n    x = GEN ** 3\n\n    assert x == GEN ** 4\n    return\n";
        runs.push(("a-failed-assert".into(), (compiled(failed), vec![], zero)));
        let inline = "\n@inline\ndef idf(x):\n    y = x * x\n    return y\n\n\ndef main():\n    hb = HeapBuf(4)\n    \
                      hb[GEN] = GEN ** 3\n    a = hb[GEN]\n    assert idf(a) == GEN\n    return\n";
        runs.push(("a-failed-assert-in-an-inline-call".into(), (compiled(inline), vec![], zero)));
        let shadowed = "def main():\n    sa = StackBuf(2)\n    sa[0] = GEN\n    sa[1] = GEN ** 2\n    hb = HeapBuf(8)\n    \
                        for i in mul_range(1, GEN ** 3):\n        if i == GEN:\n            sa = StackBuf(2)\n            \
                        sa[0] = GEN ** 5\n            assert sa[0] == GEN ** 5\n        else:\n            hb[i] = GEN ** 7\n    \
                        assert sa[0] == GEN\n    return\n";
        runs.push(("a-shadowed-stack-buf".into(), (compiled(shadowed), vec![], zero)));
        let folded = "def main():\n    hb = HeapBuf(64)\n    w = HeapBuf(16)\n    for i in mul_range(1, GEN ** 3):\n        \
                      if 1 == 1:\n            w = StackBuf(2)\n            w[0] = i\n            w[1] = i * GEN\n        \
                      hb[i] = w[1]\n    assert hb[1] == GEN\n    return\n";
        runs.push(("a-folded-branch".into(), (compiled(folded), vec![], zero)));
        let head = "@inline\ndef add(acc, k: Const):\n    return acc * GEN ** (k + 1)\n\ndef main():\n    xs = StackBuf(3)\n    \
                    xs[0] = GEN ** 1\n    xs[1] = GEN ** 3\n    xs[2] = GEN ** 0\n    acc = GEN\n";
        let tail = "    p = 1\n    p[1] = acc\n    p[GEN] = 0\n    return\n";
        let step = |p: usize| format!("acc = match(log(xs[{p}]), range(0, 4), lambda k: add(acc * GEN ** {p}, k))\n");
        let chained = format!(
            "{head}    for p in unroll(0, 3):\n        {}{tail}",
            step(0).replace("[0]", "[p]").replace("** 0", "** p")
        );
        let unchained = format!("{head}    {}    {}    {}{tail}", step(0), step(1), step(2));
        let want = [g(11), F128::ZERO];
        runs.push(("chained-matches".into(), (compiled(&chained), vec![], want)));
        runs.push(("chained-matches-wrong".into(), (compiled(&chained), vec![], [g(10), F128::ZERO])));
        runs.push(("unchained-matches".into(), (compiled(&unchained), vec![], want)));
    }

    pub(super) fn all() -> Vec<(String, Case)> {
        let mut runs = Vec::new();
        interpreter_tests(&mut runs);
        machine_corners(&mut runs);
        inline_returns(&mut runs);
        inlined_calls(&mut runs);
        transcript_step(&mut runs);
        range_checks(&mut runs);
        bit_hints(&mut runs);
        statements(&mut runs);
        let mut names: Vec<&String> = runs.iter().map(|(name, _)| name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), runs.len(), "every run has a name of its own");
        runs
    }
}
