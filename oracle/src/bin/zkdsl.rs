//! What upstream's zkDSL compiler computes, for the Zig port of the compiler (`src/zkdsl/`) and of
//! the guest's placeholders (`src/aggregation/placeholders.zig`): `zkdsl_compiler::{parse,
//! compile, parse_const, parse_with_replacements}` and `aggregation::unified_guest`.
//!
//!     cargo run --release --bin zkdsl -- <output directory>
//!
//! Every number is little-endian. The formats of `program.bin` are `src/bin/vm.rs`'s.
//!
//! - `guest/placeholders.txt`: the placeholder map `unified_guest` compiled the guest with, at its
//!   fixed point, one `NAME = value` line per placeholder in name order, as upstream's
//!   `DBG_PLACEHOLDERS` writes it. `guest/log_bytecode.txt` holds that fixed point's log size.
//! - `guest/fn_ranges.txt` and `programs/<name>/fn_ranges.txt`: the compiled functions, one
//!   `name entry length` line each in the order they were lowered, for the guest and for each
//!   program of `crates/zkdsl_compiler/tests/programs`, named as `vm` names it.
//! - `programs/identities/program.bin`: the one program of that directory that declares no public
//!   input, which `vm` therefore leaves out.
//! - `cases/<name>/`: the compiler's own test cases (`crates/zkdsl_compiler/tests/suite`) and the
//!   zkDSL runs of `vm`, as `zkdsl_cases.rs` lists them. `source.py` is the program, and
//!   `replacements.txt`, when present, the placeholders it is parsed with, one `NAME = value`
//!   line each in name order, with a value's `\` written `\\` and its newline `\n` (upstream's tests
//!   feed a value with a newline to see it rejected). `kind.txt` names the entry point: `parse`
//!   (`parse` then `compile`), `replacements` (`parse_with_replacements` then `compile`) or
//!   `parse_const`.
//!   `outcome.txt` is `ok`, `parse_error` or `compile_error`. An `ok` case holds its compiled
//!   program in `program.bin`, or names the `vm` run's `program.bin` that holds it in
//!   `program_in.txt` (a path under `vectors/generated/`), or, for `parse_const`, the value as
//!   a literal in `value.txt`. An error's message is in `error.txt`: a parse error's text or a
//!   compile panic's payload.

#[path = "../dump.rs"]
mod dump;
#[path = "../zkdsl_cases.rs"]
mod zkdsl_cases;

use isa::CompiledProgram;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn write(directory: &Path, file: &str, bytes: &[u8]) {
    fs::create_dir_all(directory).unwrap_or_else(|e| panic!("create {}: {e}", directory.display()));
    fs::write(directory.join(file), bytes).unwrap_or_else(|e| panic!("write {file}: {e}"));
}

fn fn_ranges(program: &CompiledProgram) -> String {
    program
        .fn_ranges
        .iter()
        .map(|(name, entry, length)| format!("{name} {entry} {length}\n"))
        .collect()
}

/// The guest at its fixed point, with the placeholder map it was compiled with.
fn guest(out: &Path) {
    let directory = out.join("guest");
    fs::create_dir_all(&directory).expect("create guest/");
    let placeholders = directory.join("placeholders.txt");
    // SAFETY: the exporter is one thread, and nothing else reads the environment meanwhile.
    unsafe { std::env::set_var("DBG_PLACEHOLDERS", &placeholders) };
    let program = aggregation::unified_guest();
    unsafe { std::env::remove_var("DBG_PLACEHOLDERS") };
    let log_bytecode = program.prog.len().trailing_zeros();
    write(&directory, "log_bytecode.txt", format!("{log_bytecode}\n").as_bytes());
    write(&directory, "fn_ranges.txt", fn_ranges(program).as_bytes());
    println!("guest: 2^{log_bytecode} instructions, {} functions", program.fn_ranges.len());
}

/// The programs of `crates/zkdsl_compiler/tests/programs`.
fn programs(out: &Path) {
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.upstream/leanVM");
    let directory = checkout.join("crates/zkdsl_compiler/tests/programs");
    let mut paths: Vec<_> = fs::read_dir(&directory)
        .expect("suite programs")
        .map(|entry| entry.expect("directory entry").path())
        .filter(|path| path.extension().is_some_and(|x| x == "py"))
        .collect();
    paths.sort();
    for path in paths {
        let source = fs::read_to_string(&path).expect("read a suite program");
        let name = path.file_stem().unwrap().to_string_lossy().replace('_', "-");
        let program = zkdsl_compiler::compile(&zkdsl_compiler::parse(&source).expect("parse"));
        let target = out.join("programs").join(&name);
        write(&target, "fn_ranges.txt", fn_ranges(&program).as_bytes());
        if name == "identities" {
            write(&target, "program.bin", &dump::program_bytes(&program));
        }
    }
}

/// The text of a panic's payload.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_string()
    } else {
        "<a panic without a message>".to_string()
    }
}

/// What a case gave: `ok` with its program, or an error and its message.
enum Outcome {
    Ok(Option<CompiledProgram>, String),
    ParseError(String),
    CompileError(String),
}

fn run(case: &zkdsl_cases::Case) -> Outcome {
    let replacements: BTreeMap<String, String> = case
        .replacements
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let parsed = match case.kind {
        zkdsl_cases::Kind::ParseConst => {
            return match zkdsl_compiler::parse_const(&case.source) {
                Ok(value) => Outcome::Ok(None, zkdsl_compiler::word_literal(value)),
                Err(error) => Outcome::ParseError(error),
            };
        }
        zkdsl_cases::Kind::Parse => zkdsl_compiler::parse(&case.source),
        zkdsl_cases::Kind::Replacements => {
            zkdsl_compiler::parse_with_replacements(&case.source, &replacements)
        }
    };
    let ast = match parsed {
        Ok(ast) => ast,
        Err(error) => return Outcome::ParseError(error),
    };
    // A compile panic is an outcome here, its message in `error.txt`: silence the hook for it
    // alone, so that an exporter failure still reports itself.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let compiled = std::panic::catch_unwind(|| zkdsl_compiler::compile(&ast));
    std::panic::set_hook(hook);
    match compiled {
        Ok(program) => Outcome::Ok(Some(program), String::new()),
        Err(payload) => Outcome::CompileError(panic_text(payload.as_ref())),
    }
}

/// One case: what parsing and compiling `case.source` gives, checked against what upstream's
/// test expects of it.
fn case(out: &Path, case: &zkdsl_cases::Case) {
    let directory = out.join("cases").join(&case.name);
    write(&directory, "source.py", case.source.as_bytes());
    let kind = match case.kind {
        zkdsl_cases::Kind::Parse => "parse",
        zkdsl_cases::Kind::Replacements => "replacements",
        zkdsl_cases::Kind::ParseConst => "parse_const",
    };
    write(&directory, "kind.txt", format!("{kind}\n").as_bytes());
    if matches!(case.kind, zkdsl_cases::Kind::Replacements) {
        let sorted: BTreeMap<&str, &str> =
            case.replacements.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let escaped = |v: &str| v.replace('\\', "\\\\").replace('\n', "\\n");
        let text: String = sorted.iter().map(|(k, v)| format!("{k} = {}\n", escaped(v))).collect();
        write(&directory, "replacements.txt", text.as_bytes());
    }
    let outcome = run(case);
    let name = &case.name;
    match (&outcome, &case.expect) {
        (Outcome::Ok(..), zkdsl_cases::Expect::Ok) => {}
        (Outcome::ParseError(e), zkdsl_cases::Expect::ParseError(want))
        | (Outcome::CompileError(e), zkdsl_cases::Expect::CompileError(want)) => {
            assert!(e.contains(want), "{name}: the error `{e}` does not contain `{want}`");
        }
        (Outcome::Ok(..), _) => panic!("{name}: upstream's test expects an error, it compiled"),
        (Outcome::ParseError(e) | Outcome::CompileError(e), _) => {
            panic!("{name}: an unexpected error: {e}")
        }
    }
    match outcome {
        Outcome::Ok(program, value) => {
            write(&directory, "outcome.txt", b"ok\n");
            match (program, &case.program_in) {
                (Some(program), Some(path)) => {
                    let recorded = out.join("..").join(path);
                    let bytes = fs::read(&recorded)
                        .unwrap_or_else(|e| panic!("{name}: read {}: {e}", recorded.display()));
                    assert!(bytes == dump::program_bytes(&program), "{name}: differs from {path}");
                    write(&directory, "program_in.txt", format!("{path}\n").as_bytes());
                }
                (Some(program), None) => {
                    write(&directory, "program.bin", &dump::program_bytes(&program));
                }
                (None, _) => write(&directory, "value.txt", format!("{value}\n").as_bytes()),
            }
        }
        Outcome::ParseError(error) => {
            write(&directory, "outcome.txt", b"parse_error\n");
            write(&directory, "error.txt", error.as_bytes());
        }
        Outcome::CompileError(error) => {
            write(&directory, "outcome.txt", b"compile_error\n");
            write(&directory, "error.txt", error.as_bytes());
        }
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, directory] = arguments.as_slice() else {
        panic!("usage: zkdsl <output directory>");
    };
    let out = Path::new(directory);
    guest(out);
    programs(out);
    // A case removed from the list must not linger from an earlier run.
    let _ = fs::remove_dir_all(out.join("cases"));
    let cases = zkdsl_cases::all();
    let mut names = std::collections::HashSet::new();
    for c in &cases {
        assert!(names.insert(c.name.clone()), "case {} is listed twice", c.name);
        case(out, c);
    }
    println!("{} cases", cases.len());
}
