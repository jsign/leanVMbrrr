//! The zkDSL cases `src/bin/zkdsl.rs` compiles: the programs of upstream's compiler tests
//! (`crates/zkdsl_compiler/tests/suite/`), accepted and rejected, and the zkDSL runs of
//! `src/bin/vm.rs`. Each is copied from its test, which its comment names.
//!
//! A source a test builds with `format!` or `replace` is built here by the same code, copied with
//! the helpers and constants it needs. `determinism.rs` and `py_source.rs`'s `all_py_programs` only
//! read `tests/programs/`, whose programs `zkdsl.rs` compiles on its own, so they add no case.

use fiat_shamir_prover::FiatShamirState;
use primitives::field::F192;

/// The entry point a case goes through.
pub enum Kind {
    /// `parse`, then `compile`.
    Parse,
    /// `parse_with_replacements` with the case's `replacements`, then `compile`.
    Replacements,
    /// `parse_const`.
    ParseConst,
}

/// What upstream's test says of the case, which the exporter checks the outcome against.
pub enum Expect {
    /// It parses and compiles (for `ParseConst`: it evaluates).
    Ok,
    /// `parse` (or `parse_with_replacements`, or `parse_const`) fails, its message containing the
    /// text (empty when the test checks no text).
    ParseError(&'static str),
    /// It parses, and `compile` panics, the message containing the text (empty when the test
    /// checks no text).
    CompileError(&'static str),
}

pub struct Case {
    /// Unique, kebab-case: `<test module>-<test function>[-<variant>]`, or `vm-<run name>`.
    pub name: String,
    pub source: String,
    pub kind: Kind,
    /// For `Kind::Replacements`: the placeholders, `(NAME, value)`.
    pub replacements: Vec<(String, String)>,
    pub expect: Expect,
    /// A `program.bin` under `vectors/generated/` that already holds this case's compiled
    /// program (a run of `vm`), which the exporter checks instead of writing it again.
    pub program_in: Option<String>,
}

fn parse(name: &str, source: &str, expect: Expect) -> Case {
    Case {
        name: name.to_string(),
        source: source.to_string(),
        kind: Kind::Parse,
        replacements: Vec::new(),
        expect,
        program_in: None,
    }
}

fn replacements(name: &str, source: &str, pairs: &[(&str, &str)], expect: Expect) -> Case {
    Case {
        kind: Kind::Replacements,
        replacements: pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        ..parse(name, source, expect)
    }
}

fn parse_const(name: &str, source: &str, expect: Expect) -> Case {
    Case {
        kind: Kind::ParseConst,
        ..parse(name, source, expect)
    }
}

/// The program of the `vm` run `run`, which `vm` wrote to its `program.bin`.
fn vm(run: &str, source: &str) -> Case {
    Case {
        program_in: Some(format!("vm/runs/{run}/program.bin")),
        ..parse(&format!("vm-{run}"), source, Expect::Ok)
    }
}

/// `tests/suite/common/mod.rs`'s `word_literal`, where `lean_vm_core::cpu::to_scalar(&x)` is
/// `E::new(x.c0, x.c1, x.c2)`.
fn word_literal(x: F192) -> String {
    zkdsl_compiler::word_literal(verifier::E::new(x.c0, x.c1, x.c2))
}

pub fn all() -> Vec<Case> {
    let mut cases = Vec::new();
    assert_ne(&mut cases);
    const_placeholder(&mut cases);
    const_placeholder_transparent(&mut cases);
    disassemble(&mut cases);
    field_div(&mut cases);
    hint_log2_ceil(&mut cases);
    inline_expr(&mut cases);
    inline_returns(&mut cases);
    layout(&mut cases);
    loop_frames(&mut cases);
    miscompiles(&mut cases);
    pack64x2(&mut cases);
    print_debug(&mut cases);
    py_source(&mut cases);
    range_check(&mut cases);
    sharing(&mut cases);
    stack_bits(&mut cases);
    stack_buf_keccak(&mut cases);
    stack_buf_keccak_options(&mut cases);
    stack_buf_runs(&mut cases);
    stack_buf_inline(&mut cases);
    stack_buf_bounds(&mut cases);
    statements_names(&mut cases);
    statements_stream_names(&mut cases);
    statements_bindings(&mut cases);
    statements_hints(&mut cases);
    statements_loops(&mut cases);
    statements_branches(&mut cases);
    statements_scopes(&mut cases);
    statements_matches(&mut cases);
    transcript_helpers(&mut cases);
    vm_proofs(&mut cases);
    vm_inline_returns(&mut cases);
    vm_range_checks(&mut cases);
    vm_bit_hints(&mut cases);
    vm_statements(&mut cases);
    cases
}

fn assert_ne(cases: &mut Vec<Case>) {
    // assert_ne.rs, assert_ne_end_to_end
    cases.push(parse(
        "assert-ne-assert-ne-end-to-end",
        "\
def main():
    x = GEN ** 5
    y = GEN ** 7
    z = x * y
    assert z != x
    assert z != y
    p = 1
    p[1] = z
    p[GEN] = x
    return
",
        Expect::Ok,
    ));
    // assert_ne.rs, assert_ne_in_loop
    cases.push(parse(
        "assert-ne-assert-ne-in-loop",
        "\
def main():
    c = GEN ** 9
    for i in mul_range(1, GEN ** 6):
        assert i != c
    p = 1
    p[1] = 5
    p[GEN] = 7
    return
",
        Expect::Ok,
    ));
    // assert_ne.rs, assert_ne_compile_time_equal_rejected
    cases.push(parse(
        "assert-ne-assert-ne-compile-time-equal-rejected",
        "def main():\n    assert 5 != 5\n    return\n",
        Expect::CompileError("compile-time-equal"),
    ));
    // assert_ne.rs, assert_ne_emits_no_jump: the body with the check and without it.
    let body = |extra: &str| {
        format!(
            "\
def main():
    x = GEN ** 5
    y = GEN ** 7
{extra}    p = 1
    p[1] = x
    p[GEN] = y
    return
"
        )
    };
    let name = "assert-ne-assert-ne-emits-no-jump";
    cases.push(parse(&format!("{name}-with"), &body("    assert x != y\n"), Expect::Ok));
    cases.push(parse(&format!("{name}-without"), &body(""), Expect::Ok));
}

fn const_placeholder(cases: &mut Vec<Case>) {
    // const_placeholder.rs, const_inlines_like_literal: the constant and the value inline.
    cases.push(parse(
        "const-placeholder-const-inlines-like-literal-const",
        "\
N = 5

def main():
    a = StackBuf(N)
    a[0] = N
    a[1] = N + 2
    assert a[0] == 5
    return
",
        Expect::Ok,
    ));
    cases.push(parse(
        "const-placeholder-const-inlines-like-literal-inlined",
        "\
def main():
    a = StackBuf(5)
    a[0] = 5
    a[1] = 5 + 2
    assert a[0] == 5
    return
",
        Expect::Ok,
    ));
    // const_placeholder.rs, const_in_literal_only_positions
    cases.push(parse(
        "const-placeholder-const-in-literal-only-positions-const",
        "\
LEN = 3
BOUND = 8

def main():
    x = GEN ** LEN
    assert log x < BOUND
    return
",
        Expect::Ok,
    ));
    cases.push(parse(
        "const-placeholder-const-in-literal-only-positions-inlined",
        "\
def main():
    x = GEN ** 3
    assert log x < 8
    return
",
        Expect::Ok,
    ));
    // const_placeholder.rs, a_global_constant_may_be_a_g_power
    for (tag, decl) in [("power", "GEN ** 2"), ("product", "GEN * GEN"), ("power-70", "GEN ** 70")] {
        let src = format!(
            "STEP = {decl}

def main():
    p = GEN ** 0
    p[1] = STEP
    p[GEN] = GEN ** 0
    return
"
        );
        let name = format!("const-placeholder-a-global-constant-may-be-a-g-power-{tag}");
        cases.push(parse(&name, &src, Expect::Ok));
    }
    // const_placeholder.rs, const_parameter_accepts_a_full_width_named_literal
    cases.push(parse(
        "const-placeholder-const-parameter-accepts-a-full-width-named-literal",
        "\
def echo(k: Const):
    return k

def main():
    wide = 18446744073709551617
    p = 1
    p[1] = echo(wide)
    return
",
        Expect::Ok,
    ));
    // const_placeholder.rs, const_chains
    cases.push(parse(
        "const-placeholder-const-chains-const",
        "\
A = 4
B = A

def main():
    p = StackBuf(A)
    q = StackBuf(B)
    return
",
        Expect::Ok,
    ));
    cases.push(parse(
        "const-placeholder-const-chains-inlined",
        "\
def main():
    p = StackBuf(4)
    q = StackBuf(4)
    return
",
        Expect::Ok,
    ));
    // const_placeholder.rs, const_integer_arithmetic_derivations: templated, and concrete.
    cases.push(replacements(
        "const-placeholder-const-integer-arithmetic-derivations-templated",
        "\
V = V_PLACEHOLDER
W = W_PLACEHOLDER
LOG_LIFETIME = LOG_LIFETIME_PLACEHOLDER
CHAIN_STEPS = W - 1
N_TWEAK_WORDS = 2 + CHAIN_STEPS * V + LOG_LIFETIME
N_TWEAK_BLOCKS = N_TWEAK_WORDS / 2
FIXED_BLOCKS = 1 + N_TWEAK_BLOCKS + LOG_LIFETIME / 2
FIXED_BYTES = FIXED_BLOCKS * 32
N_SIGS_BOUND = 2 ** 16

def main():
    a = StackBuf(N_TWEAK_WORDS)
    x = GEN ** FIXED_BYTES
    assert log x < N_SIGS_BOUND
    for i in unroll(0, N_TWEAK_BLOCKS):
        assert a[0] == W
    return
",
        &[("V_PLACEHOLDER", "42"), ("W_PLACEHOLDER", "8"), ("LOG_LIFETIME_PLACEHOLDER", "32")],
        Expect::Ok,
    ));
    cases.push(parse(
        "const-placeholder-const-integer-arithmetic-derivations-concrete",
        "\
def main():
    a = StackBuf(328)
    x = GEN ** 5792
    assert log x < 65536
    for i in unroll(0, 164):
        assert a[0] == 8
    return
",
        Expect::Ok,
    ));
    // const_placeholder.rs, placeholder_fills_constant: templated, and concrete.
    cases.push(replacements(
        "const-placeholder-placeholder-fills-constant-templated",
        "\
V = V_PLACEHOLDER

def main():
    a = StackBuf(V)
    a[0] = V
    assert a[0] == 7
    return
",
        &[("V_PLACEHOLDER", "7")],
        Expect::Ok,
    ));
    cases.push(parse(
        "const-placeholder-placeholder-fills-constant-concrete",
        "\
def main():
    a = StackBuf(7)
    a[0] = 7
    assert a[0] == 7
    return
",
        Expect::Ok,
    ));
    // const_placeholder.rs, placeholder_is_identifier_bounded: with the placeholder, and without.
    let src = "\
def main():
    FOOBAR = 1
    x = FOOBAR
    assert x == 1
    return
";
    let name = "const-placeholder-placeholder-is-identifier-bounded";
    cases.push(replacements(&format!("{name}-replaced"), src, &[("FOO", "999")], Expect::Ok));
    cases.push(parse(&format!("{name}-plain"), src, Expect::Ok));
    // const_placeholder.rs, errors
    let unfilled = "\
V = V_PLACEHOLDER

def main():
    return
";
    cases.push(parse("const-placeholder-errors-unfilled", unfilled, Expect::ParseError("V_PLACEHOLDER")));
    let dup = "\
N = 1
N = 2

def main():
    return
";
    cases.push(parse("const-placeholder-errors-declared-twice", dup, Expect::ParseError("")));
    let junk = "\
1 + 1

def main():
    return
";
    cases.push(parse("const-placeholder-errors-junk", junk, Expect::ParseError("")));
}

fn const_placeholder_transparent(cases: &mut Vec<Case>) {
    // const_placeholder.rs, const_is_transparent_where_the_reading_is_already_integer
    let name = "const-placeholder-const-is-transparent-where-the-reading-is-already-integer";
    let src = |b: &str| format!("def main():\n    {b}\n    return\n");
    for (tag, wrapped, bare) in [
        ("stack-buf", "s = StackBuf(const(2 + 2))", "s = StackBuf(4)"),
        ("heap-buf", "h = HeapBuf(const(2 + 2))", "h = HeapBuf(4)"),
        ("exponent", "x = GEN ** const(1 + 1)", "x = GEN ** 2"),
    ] {
        cases.push(parse(&format!("{name}-{tag}-wrapped"), &src(wrapped), Expect::Ok));
        cases.push(parse(&format!("{name}-{tag}-bare"), &src(bare), Expect::Ok));
    }
    let bound = |b: &str| format!("def main():\n    v = GEN ** 2\n    assert log v < {b}\n    return\n");
    cases.push(parse(&format!("{name}-bound-wrapped"), &bound("const(4 + 4)"), Expect::Ok));
    cases.push(parse(&format!("{name}-bound-bare"), &bound("8"), Expect::Ok));
    let count = |b: &str| format!("def main():\n    for i in unroll(0, {b}):\n        v = 1\n    return\n");
    cases.push(parse(&format!("{name}-count-wrapped"), &count("const(1 + 1)"), Expect::Ok));
    cases.push(parse(&format!("{name}-count-sum"), &count("1 + 1"), Expect::Ok));
    cases.push(parse(&format!("{name}-count-literal"), &count("2"), Expect::Ok));
    cases.push(parse(
        &format!("{name}-global-wrapped"),
        "N = const(3 + 1)\n\ndef main():\n    s = StackBuf(N)\n    return\n",
        Expect::Ok,
    ));
    cases.push(parse(
        &format!("{name}-global-bare"),
        "N = 4\n\ndef main():\n    s = StackBuf(N)\n    return\n",
        Expect::Ok,
    ));
    for (tag, b) in [("zero-bare", "0"), ("zero-wrapped", "const(0)")] {
        cases.push(parse(&format!("{name}-{tag}"), &bound(b), Expect::CompileError("empty set")));
    }
}

fn disassemble(cases: &mut Vec<Case>) {
    // disassemble.rs, disassemble_covers_every_opcode
    cases.push(parse(
        "disassemble-disassemble-covers-every-opcode",
        "\
@inline
def pack64x2(a, b):
    assert_in_k(a, b)
    return a + 18446744073709551616 * b

def main():
    buff = HeapBuf(6)
    buff[1] = 1
    buff[GEN] = GEN
    for i in mul_range(1, GEN ** 4):
        buff[i * GEN ** 2] = buff[i] * buff[i * GEN]
    h = StackBuf(2)
    h[0] = 5
    h[1] = 7
    d = StackBuf(2)
    keccak(h, h, d)
    packed = pack64x2(5, 7)
    p = 1
    p[1] = buff[GEN ** 4] + packed
    p[GEN] = d[0]
    return
",
        Expect::Ok,
    ));
}

fn field_div(cases: &mut Vec<Case>) {
    // field_div.rs, field_div_end_to_end
    cases.push(parse(
        "field-div-field-div-end-to-end",
        "\
def main():
    a = GEN ** 20
    b = GEN ** 7
    q = a / b
    r = 1 / b
    p = 1
    p[1] = q * b
    p[GEN] = r * b
    return
",
        Expect::Ok,
    ));
    // field_div.rs, field_div_vs_floordiv
    cases.push(parse(
        "field-div-field-div-vs-floordiv",
        "\
def main():
    x = GEN ** 6
    q = x / (GEN ** 2)
    z = GEN ** (6 // 2)
    p = 1
    p[1] = q
    p[GEN] = z
    return
",
        Expect::Ok,
    ));
}

fn hint_log2_ceil(cases: &mut Vec<Case>) {
    // hint_log2_ceil.rs, log2_ceil_advice_computes_the_log
    cases.push(parse(
        "hint-log2-ceil-log2-ceil-advice-computes-the-log",
        "\
def main():
    bits = HeapBuf(GEN ** 8)
    hint_witness(bits[0:8], \"bits\")
    g_mu = hint_log2_ceil(bits, 8, 0)
    p = 1
    p[1] = g_mu
    p[GEN] = 1
    return
",
        Expect::Ok,
    ));
    // hint_log2_ceil.rs, log2_ceil_advice_floor
    cases.push(parse(
        "hint-log2-ceil-log2-ceil-advice-floor",
        "\
def main():
    bits = HeapBuf(GEN ** 8)
    hint_witness(bits[0:8], \"bits\")
    g_mu = hint_log2_ceil(bits, 8, 5)
    p = 1
    p[1] = g_mu
    p[GEN] = 1
    return
",
        Expect::Ok,
    ));
}

fn inline_expr(cases: &mut Vec<Case>) {
    // inline_expr.rs, inline_call_in_expression_positions
    cases.push(parse(
        "inline-expr-inline-call-in-expression-positions",
        "\
@inline
def wprod(ch, n: Const, idx: Const):
    # eq-tensor weight of compile-time idx over ch[0..n)
    w = GEN ** 0
    for c in unroll(0, n):
        cv = ch[GEN ** c]
        if (idx // (2 ** c)) % 2 == 1:
            w *= cv
        else:
            w *= (1 + cv)
    return w

def main():
    b = HeapBuf(4)
    b[1] = 3
    b[GEN] = 5
    x = wprod(b, 2, 2)
    y = 7 * wprod(b, 2, 1)
    out = HeapBuf(2)
    out[1] = wprod(b, 2, 3)
    p = 1
    p[1] = x
    p[GEN] = y + out[1]
    return
",
        Expect::Ok,
    ));
}

/// `inline_returns.rs`'s `STEP`, lines 6 to 35. `vm.rs`'s copy is the same text.
const INLINE_RETURNS_STEP: &str = r#"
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
"#;

/// `inline_returns.rs`'s `PRELUDE`, lines 63 to 110. `vm.rs`'s copy is the same text.
const INLINE_RETURNS_PRELUDE: &str = "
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

/// The `main` bodies of `inline_returns.rs`'s `inlined_calls_compute_what_real_calls_do`, lines
/// 121 to 181, named as `vm.rs` names them.
const INLINE_RETURNS_MAINS: [(&str, &str); 8] = [
    (
        "a-constant-return",
        "w = hint_witness(\"w\")\n    assert five() == w\n    assert w == five()\n    y = five()\n    \
         p[1] = y\n    p[GEN] = w",
    ),
    (
        "a-constant-argument",
        "w = hint_witness(\"w\")\n    y = scale(w, 1)\n    s = StackBuf(1)\n    s[0] = scale(w, 1)\n    \
         p[1] = y\n    p[GEN] = s[0] * scale(w, GEN)",
    ),
    (
        "a-constant-argument-takes-its-field-reading",
        "w = hint_witness(\"w\")\n    k = 7 - 2\n    p[1] = scale(w, 3 + 5) * k\n    p[GEN] = scale(w, 3 * 3)",
    ),
    (
        "a-product-the-caller-computes-too",
        "a = hint_witness(\"w\")\n    b = hint_witness(\"w\")\n    c = hint_witness(\"w\")\n    \
         assert prod(a, b) == c\n    assert a * b == c\n    y = prod(a, b)\n    p[1] = y\n    p[GEN] = a * b",
    ),
    (
        "a-returned-cell-is-still-write-once",
        "w = hint_witness(\"w\")\n    sb = StackBuf(1)\n    sb[0] = w\n    y = first(sb)\n    sb[0] = 9\n    \
         p[1] = y\n    p[GEN] = first(sb)",
    ),
    (
        "match-joins",
        "x = hint_witness(\"w\")\n    a = hint_witness(\"w\")\n    b = hint_witness(\"w\")\n    \
         assert log(x) < 3\n    u, v = match(log(x), range(0, 3), lambda i: pair(a, b, i))\n    \
         r = match(log(x), range(0, 3), lambda i: pick(a, b, i))\n    s = [a]\n    t = [b]\n    \
         q = match(log(x), range(0, 3), lambda i: run(s, t, i))\n    p[1] = u * v\n    p[GEN] = r * q",
    ),
    (
        "a-g-power-and-a-constant-array-index",
        "w = hint_witness(\"w\")\n    b = HeapBuf(4)\n    b[GEN ** 2] = w\n    p[1] = rd(b, GEN ** 2)\n    \
         p[GEN] = rd(b, C[0])",
    ),
    (
        "a-nested-call-shadowing-its-argument",
        "x = hint_witness(\"w\")\n    y = sq(sq(x))\n    p[1] = y\n    p[GEN] = x",
    ),
];

/// `inline_returns.rs`'s `inlined_calls_compute_what_real_calls_do` (and `vm.rs`'s
/// `inlined_calls`): a program with its `@inline` functions expanded, and as real calls.
fn inline_returns_builds(main: &str) -> [(&'static str, String); 2] {
    let src = format!("{INLINE_RETURNS_PRELUDE}\ndef main():\n    p = GEN ** 0\n    {main}\n    return\n");
    let called = src.replace("@inline\n", "");
    [("inlined", src), ("called", called)]
}

/// `inline_returns.rs`'s `constant_arguments_and_destinations_cost_nothing` (and `vm.rs`'s
/// `inline_returns`): its program around `body`.
fn inline_returns_constant_arguments(body: &str) -> String {
    format!(
        "@inline\ndef scale(x, k):\n    return x * k\n\n@inline\ndef prod(a, b):\n    return a * b\n\n\
         def main():\n    public = 1\n    w = public[1]\n    s = StackBuf(1)\n    {body}\n    out = HeapBuf(2)\n    \
         out[1] = y\n    out[GEN] = s[0]\n    return\n"
    )
}

fn inline_returns(cases: &mut Vec<Case>) {
    // inline_returns.rs, inlined_returns_cost_nothing_over_the_body: the call, and the body.
    let call = INLINE_RETURNS_STEP
        .replace("BODY", "acc, x, cur = step(cur, acc)")
        .replace("WORD", "word(acc, x, 1)");
    let in_place = INLINE_RETURNS_STEP
        .replace(
            "BODY",
            "x = cur[GEN ** 0]\n        acc = acc * x\n        cur = cur * GEN",
        )
        .replace("WORD", "x");
    let name = "inline-returns-inlined-returns-cost-nothing-over-the-body";
    cases.push(parse(&format!("{name}-call"), &call, Expect::Ok));
    cases.push(parse(&format!("{name}-in-place"), &in_place, Expect::Ok));
    // inline_returns.rs, inlined_calls_compute_what_real_calls_do
    let name = "inline-returns-inlined-calls-compute-what-real-calls-do";
    for (tag, main) in INLINE_RETURNS_MAINS {
        for (build, src) in inline_returns_builds(main) {
            cases.push(parse(&format!("{name}-{tag}-{build}"), &src, Expect::Ok));
        }
    }
    // inline_returns.rs, constant_arguments_and_destinations_cost_nothing
    let name = "inline-returns-constant-arguments-and-destinations-cost-nothing";
    let call = inline_returns_constant_arguments("y = w * scale(2, 3)\n    s[0] = prod(w, w)");
    let in_place = inline_returns_constant_arguments("y = w * 6\n    s[0] = w * w");
    cases.push(parse(&format!("{name}-call"), &call, Expect::Ok));
    cases.push(parse(&format!("{name}-in-place"), &in_place, Expect::Ok));
}

fn layout(cases: &mut Vec<Case>) {
    // layout.rs, heap_buf_after_a_call_precedes_the_callee_frame
    let source = r#"
def square(x):
    return x * x

def main():
    public = 1
    y = square(public[1])
    buf = HeapBuf(2)
    buf[1] = y
    assert buf[1] == public[GEN]
    return
"#;
    cases.push(parse("layout-heap-buf-after-a-call-precedes-the-callee-frame", source, Expect::Ok));
    // layout.rs, heap_buf_around_a_call_in_a_branch
    let head = "def sq(x):\n    return x * x\n\n@inline\ndef arm(v, k: Const, c: Const):\n    y = v * GEN ** k\n    if const(c == 1):\n        y = sq(v)\n    return y\n\n";
    let main = "def main():\n    public = 1\n    f(public[1], public[GEN])\n    return\n";
    for (i, body) in [
        "def f(a, s):\n    if a == 1:\n        buf = HeapBuf(2)\n        buf[1] = a\n        b = sq(a)\n    return\n",
        "def f(a, s):\n    if a == 1:\n        b = sq(a)\n    else:\n        buf = HeapBuf(2)\n        buf[1] = a\n    return\n",
        "def f(a, s):\n    t = StackBuf(1)\n    t[0] = s\n    for i in unroll(0, 2):\n        r = match(log(t[0]), range(0, 2), lambda j: arm(a, j, i))\n    buf = HeapBuf(2)\n    buf[1] = r\n    return\n",
        "def f(a, s):\n    n = match(log(s), range(0, 2), lambda j: arm(GEN, j + 1, 0))\n    b = sq(a)\n    buf = HeapBuf(n)\n    buf[1] = b\n    return\n",
        "def f(a, s):\n    d = StackBuf(1)\n    hint_decompose_digits_exponent(d, GEN ** 2, 2, 1, 2, 0)\n    b = sq(a)\n    buf = HeapBuf(d[0])\n    buf[1] = b\n    return\n",
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("layout-heap-buf-around-a-call-in-a-branch-{i}");
        cases.push(parse(&name, &format!("{head}{body}\n{main}"), Expect::Ok));
    }
    // layout.rs, heap_bufs_keep_their_order_before_the_callee_frame
    let head = "def sq(x):\n    return x * x\n\n";
    let main = "def main():\n    public = 1\n    f(public[1])\n    return\n";
    for (i, body) in [
        "def f(a):\n    x = HeapBuf(11)\n    x[1] = a\n    b = sq(a)\n    y = HeapBuf(13)\n    y[1] = b\n    return\n",
        "def f(a):\n    x = HeapBuf(11)\n    x[1] = a\n    if a == 1:\n        b = sq(a)\n    y = HeapBuf(13)\n    y[1] = a\n    return\n",
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("layout-heap-bufs-keep-their-order-before-the-callee-frame-{i}");
        cases.push(parse(&name, &format!("{head}{body}\n{main}"), Expect::Ok));
    }
    // layout.rs, heap_buf_passing_one_that_stays_fails
    let late = "    late = HeapBuf(2)\n    late[1] = a\n    return\n";
    for (i, body) in [
        "def f(a):\n    if a == 1:\n        early = HeapBuf(2)\n        early[1] = a\n        b = sq(a)\n",
        "def f(a):\n    if a == 1:\n        b = sq(a)\n    else:\n        early = HeapBuf(2)\n        early[1] = a\n",
        "def f(a):\n    if a == 1:\n        b = sq(a)\n        return\n    early = HeapBuf(2)\n    early[1] = a\n    c = sq(a)\n",
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("layout-heap-buf-passing-one-that-stays-fails-{i}");
        let source = format!("{head}{body}{late}\n{main}");
        cases.push(parse(&name, &source, Expect::CompileError("ahead of `HeapBuf` `early`")));
    }
    // layout.rs, heap_buf_not_sized_before_the_first_call_fails
    for (i, source) in [
        "def square(x):\n    return x * x\n\ndef main():\n    n = square(GEN)\n    late = HeapBuf(n)\n    late[1] = 1\n    return\n",
        "def setbuf(b):\n    b[1] = GEN * GEN\n    return\n\ndef main():\n    buf = HeapBuf(2)\n    n = buf[1]\n    setbuf(buf)\n    late = HeapBuf(n)\n    late[1] = 1\n    return\n",
        "def square(x):\n    return x * x\n\ndef main():\n    public = 1\n    n = public[1]\n    if n != 1:\n        late = HeapBuf(square(n))\n        late[1] = 1\n    return\n",
        "def square(x):\n    return x * x\n\ndef main():\n    public = 1\n    n = public[1]\n    if n != 1:\n        m = square(n)\n    if n != 3:\n        late = HeapBuf(2)\n        late[1] = 1\n    return\n",
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("layout-heap-buf-not-sized-before-the-first-call-fails-{i}");
        cases.push(parse(&name, source, Expect::CompileError("computed before")));
    }
}

fn statements_stream_names(cases: &mut Vec<Case>) {
    // statements.rs, a_stream_name_has_no_whitespace
    for (i, source) in [
        "def main():\n    x = hint_witness(\"a b\")\n    return\n",
        "def main():\n    rb = StackBuf(1)\n    hint_witness(rb[0:1], \"\")\n    return\n",
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("statements-a-stream-name-has-no-whitespace-{i}");
        cases.push(parse(&name, source, Expect::ParseError("no whitespace")));
    }
}

fn loop_frames(cases: &mut Vec<Case>) {
    // loop_frames.rs, loop_frames_preserve_escaped_cells_and_nested_allocations
    cases.push(parse(
        "loop-frames-loop-frames-preserve-escaped-cells-and-nested-allocations",
        r#"
def make_heap(x):
    h = HeapBuf(2)
    h[1] = x
    h[GEN] = x * x
    return h

def run(stop):
    saved = HeapBuf(GEN ** 12)
    heaps = HeapBuf(GEN ** 12)
    nested = HeapBuf(GEN ** 36)
    sums = HeapBuf(GEN ** 13)
    sums[GEN ** 2] = 0
    for x in mul_range(GEN ** 2, stop):
        pair = [x, x * x]
        saved[x] = addr(pair)
        heaps[x] = make_heap(x)
        for y in mul_range(1, GEN ** 3):
            local = [x, y]
            nested[x ** 3 * y] = addr(local)
        sums[x * GEN] = sums[x] + x
    for x in mul_range(GEN ** 2, stop):
        p = saved[x]
        h = heaps[x]
        assert p[1] == x
        assert p[GEN] == x * x
        assert h[1] == x
        assert h[GEN] == x * x
        for y in mul_range(1, GEN ** 3):
            q = nested[x ** 3 * y]
            assert q[1] == x
            assert q[GEN] == y
    return sums[stop]

def main():
    public = 1
    result = run(public[GEN])
    assert result == public[1]
    return
"#,
        Expect::Ok,
    ));
    // loop_frames.rs, early_return_does_not_reserve_the_unused_range
    cases.push(parse(
        "loop-frames-early-return-does-not-reserve-the-unused-range",
        r#"
def main():
    out = HeapBuf(1)
    for x in mul_range(1, GEN ** 4294967296):
        if x == 1:
            out[1] = 7
            return
    public = 1
    assert public[1] == out[1]
    return
"#,
        Expect::Ok,
    ));
    // loop_frames.rs, runtime_frame_count_uses_the_distance_from_the_start
    cases.push(parse(
        "loop-frames-runtime-frame-count-uses-the-distance-from-the-start",
        r#"
def main():
    public = 1
    out = HeapBuf(2)
    for x in mul_range(GEN ** 65535, public[GEN]):
        if x == GEN ** 65535:
            out[1] = x
        else:
            out[GEN] = x
    assert out[GEN] == public[1]
    return
"#,
        Expect::Ok,
    ));
    // loop_frames.rs, rebound_counter_keeps_incremental_frames
    let source = r#"
def bump(x):
    if x == 1:
        return GEN ** 5
    if x == GEN ** 6:
        return 1
    return x

def main():
    public = 1
    seen = HeapBuf(7)
    for x in mul_range(1, STOP):
        seen[x] = x
        x = bump(x)
    assert seen[GEN ** 6] == GEN ** 6
    assert seen[GEN] == GEN
    return
"#;
    for (tag, bound) in [("constant", "GEN ** 2"), ("runtime", "public[GEN]")] {
        let name = format!("loop-frames-rebound-counter-keeps-incremental-frames-{tag}");
        cases.push(parse(&name, &source.replace("STOP", bound), Expect::Ok));
    }
    // loop_frames.rs, a_fixed_frame_loop_stores_its_copies
    for (tag, captured) in [("one", "a * x"), ("two", "(a + b) * x")] {
        for iterations in [2usize, 3] {
            let src = format!(
                r#"
def run(a, b):
    out = HeapBuf(GEN ** 4)
    for x in mul_range(1, GEN ** {iterations}):
        pair = StackBuf(2)
        pair[0] = x
        pair[1] = {captured}
        p = addr(pair)
        out[x] = p[GEN]
    return out[1]

def main():
    public = 1
    public[1] = run(public[1], public[GEN])
    return
"#
            );
            cases.push(parse(
                &format!("loop-frames-a-fixed-frame-loop-stores-its-copies-{tag}-{iterations}"),
                &src,
                Expect::Ok,
            ));
        }
    }
}

fn miscompiles(cases: &mut Vec<Case>) {
    // miscompiles.rs, ambiguous_programs_are_rejected_when_parsed
    let name = "miscompiles-ambiguous-programs-are-rejected-when-parsed";
    let main = "\n\ndef main():\n    r = f(3)\n    return\n";
    let rejected: [(&str, String, &'static str); 10] = [
        (
            "log-times-two",
            "def main():\n    x = GEN ** 5\n    assert log(x) * 2 < 8\n    return\n".to_string(),
            "put the whole operand inside `log(…)`",
        ),
        (
            "log-times-gen",
            "def main():\n    r = match(log(GEN) * GEN, range(0, 2), lambda i: i)\n    return\n".into(),
            "put the whole operand inside `log(…)`",
        ),
        (
            "lambda-parameter",
            "K = 2\n\ndef f(a):\n    return a\n\ndef main():\n    r = match(log(GEN), range(0, 2), lambda K: f(K))\n    return\n"
                .into(),
            "lambda parameter",
        ),
        (
            "const-parameter-in-if",
            format!("def f(k: Const):\n    if const(k == 3):\n        k = 9\n    return k{main}"),
            "Const parameter",
        ),
        (
            "const-parameter-in-unroll",
            format!("def f(k: Const):\n    for j in unroll(0, 1):\n        k = 9\n    return k{main}"),
            "Const parameter",
        ),
        (
            "unroll-counter",
            "def main():\n    for i in unroll(0, 1):\n        if const(i == 0):\n            i = 7\n        print(i)\n    return\n"
                .into(),
            "`unroll` counter",
        ),
        (
            "heap-buf-past-u32",
            "def main():\n    b = HeapBuf(4294967300)\n    return\n".into(),
            "does not fit in u32",
        ),
        ("def-backwards", "def f)(:\n    return\n".into(), "needs `)` after `(`"),
        ("gen-constant", "GEN = 3\n\ndef main():\n    return\n".into(), "builtin"),
        (
            "constant-overflows",
            "X = 340282366920938463463374607431768211455 + 1\n\ndef main():\n    return\n".into(),
            "overflows",
        ),
    ];
    for (tag, src, want) in rejected {
        cases.push(parse(&format!("{name}-{tag}"), &src, Expect::ParseError(want)));
    }
    // miscompiles.rs, ill_formed_calls_are_rejected_when_lowered
    let name = "miscompiles-ill-formed-calls-are-rejected-when-lowered";
    for (tag, src, want) in [
        (
            "call-main",
            "def f():\n    main()\n    return\n\ndef main():\n    f()\n    return\n",
            "`main` is the entry point",
        ),
        (
            "stack-buf-width",
            "@inline\ndef f(s: StackBuf(2)):\n    return s[0]\n\ndef main():\n    t = StackBuf(3)\n    t[0] = 1\n    r = f(t)\n    return\n",
            "is a StackBuf(2), got a StackBuf(3)",
        ),
        (
            "decompose-41-bits",
            "def main():\n    b = StackBuf(41)\n    hint_decompose_bits_exponent(b, GEN, 41)\n    return\n",
            "at most 40 bits",
        ),
        (
            "windows-wrap",
            "def main():\n    b = StackBuf(1)\n    hint_windows_exponent(b, GEN, 0, 1, 2, 4294967295)\n    return\n",
            "its StackBuf destination has 1",
        ),
        (
            "state-and-len",
            "def main():\n    s = StackBuf(13)\n    keccak_cells([0, 0], s, final=0)\n    t = StackBuf(4)\n    o = StackBuf(13)\n    keccak([0, 0], [0, 0], o, tail=t, state=s, len=64)\n    return\n",
            "takes no len=",
        ),
    ] {
        cases.push(parse(&format!("{name}-{tag}"), src, Expect::CompileError(want)));
    }
    // miscompiles.rs, programs_compile_as_written
    let name = "miscompiles-programs-compile-as-written";
    for (tag, src) in [
        (
            "wide-integers",
            "def main():\n    if const(8589934592 + 8589934592 == 17179869184):\n        x = 1\n    else:\n        assert GEN == 1\n    return\n",
        ),
        (
            "stream-name",
            "SEED = 8\n\ndef main():\n    s = StackBuf(1)\n    hint_witness(s, \"SEED\")\n    assert s[0] == 8\n    return\n",
        ),
        (
            "builtin-arms",
            "def main():\n    r = match(log(GEN), range(0, 2), lambda j: const(36893488147419103233))\n    assert r == 36893488147419103233\n    return\n",
        ),
        (
            "call-in-bound",
            "def stop():\n    s = hint_witness(\"stop\")\n    assert log(s) < 8\n    return s\n\ndef main():\n    for i in mul_range(1, stop()):\n        x = i\n    return\n",
        ),
        (
            "builtin-store",
            "def main():\n    bits = StackBuf(4)\n    out = StackBuf(1)\n    out[0] = hint_log2_ceil(bits, 4, 0)\n    return\n",
        ),
    ] {
        cases.push(parse(&format!("{name}-{tag}"), src, Expect::Ok));
    }
    // miscompiles.rs, nested_return_in_main_is_rejected
    cases.push(parse(
        "miscompiles-nested-return-in-main-is-rejected",
        "def main():\n    x = 1\n    if x == 1:\n        return\n    assert x == 2\n    return\n",
        Expect::CompileError("`return` in `main` is allowed only as its last statement"),
    ));
    // miscompiles.rs, parameter_of_main_is_rejected
    cases.push(parse(
        "miscompiles-parameter-of-main-is-rejected",
        "def main(x):\n    assert x == 5\n    return\n",
        Expect::CompileError("`main` takes no parameters"),
    ));
    // miscompiles.rs, empty_constant_array_element_is_rejected
    for (tag, list) in [("mid", "[1, , 3]"), ("lead", "[, 1]"), ("double-trail", "[1, 3,,]"), ("only-comma", "[,]")] {
        cases.push(parse(
            &format!("miscompiles-empty-constant-array-{tag}"),
            &format!("A = {list}\n\ndef main():\n    return\n"),
            Expect::ParseError("empty element"),
        ));
    }
    cases.push(replacements(
        "miscompiles-empty-constant-array-placeholder",
        "Z = [1, Z1_PLACEHOLDER, 3]\n\ndef main():\n    return\n",
        &[("Z1_PLACEHOLDER", "")],
        Expect::ParseError("empty element"),
    ));
    for (tag, list) in [("empty", "[]"), ("spaces", "[ ]"), ("trailing-comma", "[1, 3,]")] {
        cases.push(parse(
            &format!("miscompiles-constant-array-ok-{tag}"),
            &format!("A = {list}\n\ndef main():\n    return\n"),
            Expect::Ok,
        ));
    }
    // miscompiles.rs, zero_power_evaluates_its_base
    cases.push(parse(
        "miscompiles-zero-power-evaluates-its-base",
        "def one():\n    x = hint_witness(\"x\")\n    assert x == 1\n    return x\n\ndef main():\n    y = one() ** 0\n    return\n",
        Expect::Ok,
    ));
    // miscompiles.rs, valued_return_in_main_is_rejected
    let check = "def check(v):\n    assert v == 1\n    return v\n\n";
    for (tag, src) in [
        (
            "call",
            format!("{check}def main():\n    x = hint_witness(\"x\")\n    return check(x)\n"),
        ),
        (
            "div",
            "def main():\n    x = hint_witness(\"x\")\n    return 1 / (x + 2)\n".to_string(),
        ),
        ("const", "def main():\n    return 0\n".to_string()),
    ] {
        cases.push(parse(
            &format!("miscompiles-valued-return-in-main-is-rejected-{tag}"),
            &src,
            Expect::CompileError("`return` in `main` takes no value"),
        ));
    }
    // miscompiles.rs, copy_removal_keeps_every_path
    for (tag, src) in [
        (
            "honest-0",
            "def f(c, y, w, v):\n    x = StackBuf(1)\n    if c == 0:\n        x[0] = 1\n    else:\n        x[0] = y\n    z = x[0] * w\n    assert z == v\n    return 0\n\ndef main():\n    r = f(GEN, GEN ** 3, GEN ** 5, GEN ** 8)\n    return\n",
        ),
        (
            "honest-1",
            "def f(x, c, a, b):\n    r = match(log(c), range(0, 2), lambda i: g(x, a, b, i))\n    return r\n\n@inline\ndef g(x, a, b, i: Const):\n    if const(i == 0):\n        t = a * b\n        assert t == x\n        y = 0\n    else:\n        u = a + b\n        y = u * u\n    return y\n\ndef main():\n    r = f(GEN ** 2, GEN, GEN ** 3, GEN ** 4)\n    return\n",
        ),
        (
            "honest-2",
            "def f(a, v, c):\n    t = a * a\n    if c == 0:\n        assert t == v\n    return 0\n\ndef main():\n    r = f(GEN, GEN ** 5, GEN)\n    return\n",
        ),
        (
            "honest-3",
            "def f(c, a, b, p):\n    r = match(log(c), range(0, 2), lambda i: g(a, b, p, i))\n    return r\n\n@inline\ndef g(a, b, p, i: Const):\n    if const(i == 0):\n        t = a * b\n        s = StackBuf(1)\n        s[0] = t\n        if p == 0:\n            print(a)\n        else:\n            print(b)\n        y = t * s[0]\n    else:\n        t2 = a + b\n        s2 = StackBuf(1)\n        s2[0] = t2\n        if p == 0:\n            print(b)\n        else:\n            print(a)\n        y = p * b\n    return y\n\ndef main():\n    r = f(GEN ** 0, GEN ** 3, GEN ** 4, GEN)\n    assert r == GEN ** 14\n    return\n",
        ),
        (
            "failing",
            "def f(a, b):\n    v = a * b\n    if a == GEN:\n        return 0\n    assert a + b == v\n    return v\n\ndef main():\n    r = f(GEN ** 2, GEN ** 3)\n    return\n",
        ),
    ] {
        cases.push(parse(&format!("miscompiles-copy-removal-keeps-every-path-{tag}"), src, Expect::Ok));
    }
    // miscompiles.rs, fused_match_evaluates_its_selector_first
    let head = "@inline\ndef sel(saved):\n    first = HeapBuf(1)\n    saved[1] = first\n    return GEN\n\n@inline\ndef arg():\n    second = HeapBuf(1)\n    return second\n\ndef f(p, i: Const):\n    return p * GEN ** (10 * i)\n\ndef main():\n    saved = HeapBuf(1)\n";
    for (tag, arms) in [
        ("fused", "range(0, 2), lambda i: f(arg(), i)"),
        ("split", "range(0, 1), lambda i: f(arg(), i), range(1, 2), lambda i: f(arg() * 1, i)"),
    ] {
        let src =
            format!("{head}    r = match(log(sel(saved)), {arms})\n    assert r == saved[1] * GEN ** 11\n    return\n");
        cases.push(parse(
            &format!("miscompiles-fused-match-evaluates-its-selector-first-{tag}"),
            &src,
            Expect::Ok,
        ));
    }
    // miscompiles.rs, source_python_reads_otherwise_is_rejected
    for (tag, src, want) in [
        ("cr-comment", "def main():\n    x = hint_witness(\"x\")  # note\r    assert x == 1\n    return\n", "control character '\\r'"),
        ("crlf-cr", "def main():\r\n    x = hint_witness(\"x\")  # note\r    assert x == 1\r\n    return\r\n", "control character '\\r'"),
        ("ff", "def main():\n    x = hint_witness(\"x\")\n    p = GEN ** 0\n    if x == 1:\n        p[1] = 7\n   \x0c    assert x == 2\n    return\n", "control character '\\u{c}'"),
        ("vt", "def main():\n    x = hint_witness(\"x\")\n\x0b   assert x == 1\n    return\n", "control character '\\u{b}'"),
        ("nul", "def main():\n    x = hint_witness(\"x\")\n    assert x == 1  # \0\n    return\n", "control character '\\0'"),
        ("nfkc-1", "def main():\n    x = hint_witness(\"x\")\n    \u{1d431} = 5\n    p = GEN ** 0\n    p[1] = x\n    return\n", "non-ASCII"),
        ("nfkc-2", "def main():\n    \u{ff58} = hint_witness(\"x\")\n    return\n", "non-ASCII"),
        ("nfkc-print", "def main():\n    x = hint_witness(\"x\")\n    print(\"#\", \u{1d431})\n    return\n", "non-ASCII"),
        ("tab-indent", "def main():\n\tx = hint_witness(\"x\")\n\tif x == 1:\n        p = GEN ** 0\n        p[1] = 7\n\tassert x == 2\n\treturn\n", "a tab in the indentation"),
    ] {
        cases.push(parse(
            &format!("miscompiles-source-python-reads-otherwise-is-rejected-{tag}"),
            src,
            Expect::ParseError(want),
        ));
    }
    cases.push(parse(
        "miscompiles-source-python-reads-otherwise-accepted",
        "def main():\r\n    x =\thint_witness(\"x\")  # r\u{e9}sum\u{e9}\r\n\t# a tab-indented comment\r\n    print(\"\u{e9}\", x)\r\n    return\r\n",
        Expect::Ok,
    ));
    // miscompiles.rs, binding_named_gen_is_rejected
    let gen_main = "def main():\n    x = hint_witness(\"x\")\n";
    for (tag, src, want) in [
        ("assign", format!("{gen_main}    GEN = x\n    assert GEN == 2\n    return\n"), "`GEN` is the generator"),
        ("param", format!("def check(GEN):\n    assert GEN == 2\n    return\n\n{gen_main}    check(x)\n    return\n"), "`GEN` is the generator"),
        ("unroll", format!("{gen_main}    for GEN in unroll(0, 2):\n        assert x != GEN\n    return\n"), "`GEN` is the generator"),
        ("lambda", format!("{gen_main}    r = match(log(x), range(0, 2), lambda GEN: GEN)\n    return\n"), "`GEN` is the generator"),
        ("comp", format!("{gen_main}    out = StackBuf(2)\n    keccak_cells([GEN for GEN in unroll(0, 2)], out)\n    return\n"), "comprehension"),
        ("tuple", format!("{gen_main}    GEN, y = f(x)\n    return\n"), "`GEN` is the generator"),
    ] {
        cases.push(parse(
            &format!("miscompiles-binding-named-gen-is-rejected-{tag}"),
            &src,
            Expect::ParseError(want),
        ));
    }
    cases.push(parse(
        "miscompiles-binding-named-gen-accepted",
        &format!("{gen_main}    gen = x\n    GEN_X = x\n    assert gen == GEN_X\n    return\n"),
        Expect::Ok,
    ));
    // miscompiles.rs, def_named_like_a_constant_is_rejected
    for (tag, src, want) in [
        ("const", format!("f = 3\n\ndef f(a):\n    return a\n\n{gen_main}    y = f(x)\n    assert y == f\n    return\n"), "reserved"),
        ("array", format!("A = [3]\n\ndef A(a):\n    return a\n\n{gen_main}    y = A(x)\n    assert y == A[0]\n    return\n"), "reserved"),
        ("generic", format!("def f[T](a):\n    return a\n\n{gen_main}    return\n"), "plain identifier"),
    ] {
        cases.push(parse(
            &format!("miscompiles-def-named-like-a-constant-is-rejected-{tag}"),
            &src,
            Expect::ParseError(want),
        ));
    }
    // miscompiles.rs, string_syntax_python_reads_otherwise_is_rejected
    for (tag, src) in [
        ("escape-0", format!("{gen_main}    y = hint_witness(\"y\\\")  # \"); assert x == 1\n    return\n")),
        ("escape-1", format!("{gen_main}    print(\"x\\\", x)  # \"); assert x == 1\n    return\n")),
        ("triple", format!("{gen_main}    y = hint_witness(\"\"\"y\")  # \"\"\"); assert x == 1\n    return\n")),
        ("fstring-0", format!("{gen_main}    print(\"x\"f\"{{check(x)}}\", x)\n    return\n")),
        ("fstring-1", format!("{gen_main}    y = hint_witness(\"y\" f\"{{check(x)}}\")\n    return\n")),
        ("concat", format!("{gen_main}    print(\"a\"\"b\", x)\n    return\n")),
        ("ann-dq", format!("def check(v) -> \"\"\":\n    v = 1  # \"\"\":\n    assert v == 1\n    return\n\n{gen_main}    check(x)\n    return\n")),
        ("ann-sq", format!("def check(v) -> ''':\n    v = 1  # ''':\n    assert v == 1\n    return\n\n{gen_main}    check(x)\n    return\n")),
    ] {
        cases.push(parse(
            &format!("miscompiles-string-syntax-python-reads-otherwise-is-rejected-{tag}"),
            &src,
            Expect::ParseError("Python"),
        ));
    }
    cases.push(parse(
        "miscompiles-string-syntax-accepted",
        &format!("{gen_main}    print(\"x # it's\", x)  # a \"quote\", a 'quote', a \\ and \"\"\"\n    return\n"),
        Expect::Ok,
    ));
}

fn pack64x2(cases: &mut Vec<Case>) {
    // pack64x2.rs, pack64x2_proves_and_verifies
    cases.push(parse(
        "pack64x2-pack64x2-proves-and-verifies",
        "\
@inline
def pack64x2(a, b):
    assert_in_k(a, b)
    return a + 18446744073709551616 * b

def main():
    ab = StackBuf(2)
    hint_witness(ab, \"ab\")
    packed = pack64x2(ab[0], ab[1])
    p = 1
    p[1] = packed
    p[GEN] = packed
    return
",
        Expect::Ok,
    ));
}

fn print_debug(cases: &mut Vec<Case>) {
    // print_debug.rs, print_is_constraint_free
    cases.push(parse(
        "print-debug-print-is-constraint-free",
        "\
def main():
    x = 5
    y = x * GEN
    print(y)
    print(\"the product\", y * y)
    b = HeapBuf(2)
    b[1] = 3
    print(b[1])
    p = 1
    p[1] = y
    p[GEN] = b[1]
    return
",
        Expect::Ok,
    ));
}

fn py_source(cases: &mut Vec<Case>) {
    // py_source.rs, snark_lib_import_forms
    for (tag, import) in [
        ("import", "import snark_lib"),
        ("from", "from snark_lib import *"),
        ("comment", "from  snark_lib  import  *  # tooling"),
    ] {
        let src = format!("{import}\ndef main():\n    return\n");
        cases.push(parse(&format!("py-source-snark-lib-import-forms-{tag}"), &src, Expect::Ok));
    }
    // py_source.rs, snark_lib_import_holds_nothing_else
    let import_main = "def main():\n    p = GEN ** 0\n    x = p[1]\n";
    for (tag, src) in [
        ("inline-stmt", format!("{import_main}    from snark_lib import GEN; assert x == 0\n    return\n")),
        ("nested", format!("{import_main}    from snark_lib import *\n    return\n")),
        ("top-semi", "from snark_lib import *; assert 1 == 0\ndef main():\n    return\n".to_string()),
        ("specific", "from snark_lib import GEN\ndef main():\n    return\n".to_string()),
        ("alias", "import snark_lib as s\ndef main():\n    return\n".to_string()),
    ] {
        cases.push(parse(
            &format!("py-source-snark-lib-import-holds-nothing-else-{tag}"),
            &src,
            Expect::ParseError("the `snark_lib` import must be"),
        ));
    }
    // py_source.rs, other_imports_rejected
    for (tag, import) in [("import", "import math"), ("from", "from utils import *")] {
        let src = format!("{import}\ndef main():\n    return\n");
        let want = Expect::ParseError("file imports are not supported");
        cases.push(parse(&format!("py-source-other-imports-rejected-{tag}"), &src, want));
    }
}

fn range_check(cases: &mut Vec<Case>) {
    // range_check.rs, range_check_end_to_end
    cases.push(parse(
        "range-check-range-check-end-to-end",
        "\
def main():
    x = GEN ** 5
    assert log x < log GEN ** 8
    y = GEN ** 7
    assert log y < 8
    assert log 1 < log GEN ** 8
    z = x * y
    assert log z < 13
    p = 1
    p[1] = z
    p[GEN] = x
    return
",
        Expect::Ok,
    ));
    // range_check.rs, range_check_unwritten_cells
    cases.push(parse(
        "range-check-range-check-unwritten-cells",
        "\
def main():
    x = GEN ** 300
    assert log x < 400
    p = 1
    p[1] = x
    p[GEN] = x
    return
",
        Expect::Ok,
    ));
    // range_check.rs, range_check_complement_sizes_the_memory
    for k in [65536, 65537] {
        let src = format!(
            "def main():\n    x = GEN ** 0\n    assert log x < {k}\n    p = 1\n    p[1] = x\n    p[GEN] = x\n    return\n"
        );
        let name = format!("range-check-range-check-complement-sizes-the-memory-{k}");
        cases.push(parse(&name, &src, Expect::Ok));
    }
    // range_check.rs, range_check_in_loop
    cases.push(parse(
        "range-check-range-check-in-loop",
        "\
def main():
    for i in mul_range(1, GEN ** 6):
        assert log i < log GEN ** 6
    p = 1
    p[1] = 5
    p[GEN] = 7
    return
",
        Expect::Ok,
    ));
    // range_check.rs, range_check_empty_bound_rejected
    cases.push(parse(
        "range-check-range-check-empty-bound-rejected",
        "def main():\n    x = 1\n    assert log x < 0\n    return\n",
        Expect::CompileError("names the empty set"),
    ));
    // range_check.rs, range_check_bound_past_the_prover_is_an_error
    cases.push(parse(
        "range-check-range-check-bound-past-the-prover-is-an-error",
        "def main():\n    x = GEN ** 5\n    assert log x < 268435472\n    return\n",
        Expect::Ok,
    ));
    // range_check.rs, hinted_gpow_past_the_run_proves
    cases.push(parse(
        "range-check-hinted-gpow-past-the-run-proves",
        "\
def main():
    nb = StackBuf(1)
    hint_witness(nb[0:1], \"n\")
    n = nb[0]
    assert_gpow(n)
    x = GEN ** 3
    assert log x < log n
    p = 1
    p[1] = x
    p[GEN] = x
    return
",
        Expect::Ok,
    ));
    // range_check.rs, range_check_bound_too_big_rejected
    cases.push(parse(
        "range-check-range-check-bound-too-big-rejected",
        "def main():\n    x = 1\n    assert log x < 1073741825\n    return\n",
        Expect::CompileError("exceeds 2^30"),
    ));
    // range_check.rs, range_check_without_log_rejected
    cases.push(parse(
        "range-check-range-check-without-log-rejected",
        "def main():\n    x = 1\n    assert x < 8\n    return\n",
        Expect::ParseError("compares logs"),
    ));
    // range_check.rs, range_check_runtime_bound
    cases.push(parse(
        "range-check-range-check-runtime-bound",
        "\
def main():
    nb = StackBuf(1)
    hint_witness(nb[0:1], \"n\")
    n = nb[0]
    assert log n < 64
    x = GEN ** 5
    assert log x < log n
    assert log 1 < log n
    p = 1
    p[1] = x
    p[GEN] = n
    return
",
        Expect::Ok,
    ));
    // range_check.rs, range_check_folded_non_gpower_bound_rejected
    cases.push(parse(
        "range-check-range-check-folded-non-gpower-bound-rejected",
        "def main():\n    x = GEN ** 3\n    assert log x < log 5\n    return\n",
        Expect::ParseError("must be a power of GEN"),
    ));
}

fn sharing(cases: &mut Vec<Case>) {
    // sharing.rs, duplicate_constant_in_a_return_slot_survives
    cases.push(parse(
        "sharing-duplicate-constant-in-a-return-slot-survives",
        "\
def tag(x):
    # `marker` is the same constant the flag below returns, and it is computed
    # first, so the flag's `SET` is a textual duplicate of it.
    marker = 7
    return x * marker, 7

def main():
    v, flag = tag(GEN ** 3)
    p = 1
    p[1] = v
    p[GEN] = flag
    return
",
        Expect::Ok,
    ));
    // sharing.rs, duplicate_argument_value_survives
    cases.push(parse(
        "sharing-duplicate-argument-value-survives",
        "\
def add_both(a, b):
    return a + b

def main():
    k = GEN ** 5
    # Both arguments are the same expression, and the sum is computed here too,
    # so every operand the call needs has a duplicate in this frame.
    local = k + k
    s = add_both(k, k)
    p = 1
    p[1] = s + local
    return
",
        Expect::Ok,
    ));
    // sharing.rs, duplicates_are_not_folded_across_a_branch
    cases.push(parse(
        "sharing-duplicates-are-not-folded-across-a-branch",
        "\
def main():
    x = GEN ** 3
    r = HeapBuf(2)
    # The same constant in both arms, and the else arm is the one that runs.
    if x == GEN ** 5:
        r[1] = GEN ** 4
    else:
        r[1] = GEN ** 4
    p = 1
    p[1] = r[1]
    p[GEN] = x
    return
",
        Expect::Ok,
    ));
    // sharing.rs, assert_survives_a_duplicated_comparison, through `duplicated_comparison(9)`
    // (lines 111 to 129).
    let second = 9;
    let duplicated_comparison = format!(
        "\
def main():
    hb = HeapBuf(2)
    hb[1] = GEN ** 9
    hb[GEN] = GEN ** {second}
    a = hb[1]
    b = hb[GEN]
    # The same XOR the assert needs, as a live value.
    diff = a + b
    assert a == b
    p = 1
    p[1] = diff
    p[GEN] = a
    return
"
    );
    let name = "sharing-assert-survives-a-duplicated-comparison";
    cases.push(parse(name, &duplicated_comparison, Expect::Ok));
    // sharing.rs, trailing_branch_hint_stays_in_its_branch
    cases.push(parse(
        "sharing-trailing-branch-hint-stays-in-its-branch",
        "\
def main():
    flag = StackBuf(1)
    hint_witness(flag, \"flag\")
    data = StackBuf(1)
    if flag[0] == 1:
        print(\"anchor\", flag[0])
        hint_witness(data, \"data\")
    p = 1
    p[1] = flag[0]
    p[GEN] = 0
    return
",
        Expect::Ok,
    ));
    // sharing.rs, a_sponge_state_run_is_neither_rewritten_nor_dropped
    cases.push(parse(
        "sharing-a-sponge-state-run-is-neither-rewritten-nor-dropped",
        "\
def main():
    hb = HeapBuf(4)
    hb[1] = GEN ** 11
    hb[GEN] = GEN ** 22
    hb[GEN ** 2] = GEN ** 33
    hb[GEN ** 3] = GEN ** 44
    x = hb[1]
    y = hb[GEN]
    z = hb[GEN ** 2]
    w = hb[GEN ** 3]
    t = StackBuf(13)
    s = StackBuf(13)
    for k in unroll(0, 12):
        t[k] = x
        s[k] = x
    t[12] = z
    s[12] = w
    o1 = StackBuf(2)
    keccak_cells([y, y, y, y], o1, state=t)
    o2 = StackBuf(2)
    keccak_cells([y, y, y, y], o2, state=s)
    assert o1[0] != o2[0]
    p = 1
    p[1] = x
    p[GEN] = y
    return
",
        Expect::Ok,
    ));
    // sharing.rs, cached_loads_do_not_cross_branches_or_erase_stores
    cases.push(parse(
        "sharing-cached-loads-do-not-cross-branches-or-erase-stores",
        r#"
def main():
    h = HeapBuf(3)
    hint_witness(h[0:3], "values")
    public = 1
    if public[1] == 0:
        a = h[1] + h[GEN]
    else:
        b = h[1] + h[GEN]
    h[GEN ** 2] = h[1]
    assert h[GEN ** 2] == h[1]
    h[1] = public[GEN]
    return
"#,
        Expect::Ok,
    ));
    sharing_cached(cases);
}

fn sharing_cached(cases: &mut Vec<Case>) {
    // sharing.rs, cached_loads_see_linked_equalities_before_use
    let source = r#"
def fill(h):
    value = hint_witness("value")
    h[1] = value
    return

def main():
    h = HeapBuf(1)
    TOUCH
    FILL
    out = StackBuf(2)
    out[0] = h[1] * h[1]
    out[1] = h[1]
    public = 1
    assert public[1] == out[0]
    assert public[GEN] == out[1]
    return
"#;
    let name = "sharing-cached-loads-see-linked-equalities-before-use";
    for (touch_tag, touch) in [("log", "assert log(h) < 1024"), ("load", "early = StackBuf(1)\n    early[0] = h[1]")] {
        for (fill_tag, fill) in [("hint", "hint_witness(h[0:1], \"value\")"), ("call", "fill(h)")] {
            let source = source.replace("TOUCH", touch).replace("FILL", fill);
            cases.push(parse(&format!("{name}-{touch_tag}-{fill_tag}"), &source, Expect::Ok));
        }
    }
    // sharing.rs, a_load_before_its_store_sees_the_store
    cases.push(parse(
        "sharing-a-load-before-its-store-sees-the-store",
        "\
def main():
    h = HeapBuf(1)
    x = h[1]
    h[1] = GEN ** 3
    public = 1
    assert public[1] == x * GEN
    return
",
        Expect::Ok,
    ));
    // sharing.rs, a_load_of_an_unwritten_heap_cell_is_an_unconstrained_read
    cases.push(parse(
        "sharing-a-load-of-an-unwritten-heap-cell-is-an-unconstrained-read",
        "\
def main():
    h = HeapBuf(2)
    x = h[1]
    public = 1
    public[1] = x * GEN
    return
",
        Expect::Ok,
    ));
    // sharing.rs, cached_copies_see_later_stores
    let source = r#"
def square(h):
    return h[GEN] * h[GEN]

def main():
    h = HeapBuf(2)
    early = StackBuf(1)
    other = StackBuf(1)
    early[0] = h[GEN]
    value = hint_witness("value")
    FILL_DEST
    DEST[0] = h[GEN]
    result = square(h)
    public = 1
    assert public[1] == result
    return
"#;
    let name = "sharing-cached-copies-see-later-stores";
    for (tag, dest, fill) in [
        ("early", "early", "early[0] = value"),
        ("other", "other", "other[0] = value"),
        ("other-then-heap", "other", "other[0] = h[GEN]\n    h[GEN] = value"),
    ] {
        let source = source.replace("FILL_DEST", fill).replace("DEST", dest);
        cases.push(parse(&format!("{name}-{tag}"), &source, Expect::Ok));
    }
}

fn stack_bits(cases: &mut Vec<Case>) {
    // stack_bits.rs, `V`, line 10.
    const V: u64 = 0b1011_0110;
    // stack_bits.rs, a_frame_bit_buffer_costs_no_deref: the heap run, and the frame run.
    let src = |decl: &str, idx: &str| {
        format!(
            "\
def main():
    bits = {decl}
    hint_decompose_bits(bits, {V}, 8)
    acc = 0
    for i in unroll(0, 8):
        b = bits[{idx}]
        bits[{idx}] = b * b
        acc += b * (2 ** i)
    assert acc == {V}
    p = 1
    p[1] = acc
    p[GEN] = 1
    return
"
        )
    };
    let name = "stack-bits-a-frame-bit-buffer-costs-no-deref";
    cases.push(parse(&format!("{name}-heap"), &src("HeapBuf(GEN ** 8)", "GEN ** i"), Expect::Ok));
    cases.push(parse(&format!("{name}-stack"), &src("StackBuf(8)", "i"), Expect::Ok));
    // stack_bits.rs, a_stack_bit_run_survives_cell_sharing
    cases.push(parse(
        "stack-bits-a-stack-bit-run-survives-cell-sharing",
        "\
def main():
    src = StackBuf(4)
    hint_witness(src, \"bits\")
    bits = StackBuf(4)
    for i in unroll(0, 4):
        dup = src[i] * src[i]
        bits[i] = src[i] * src[i]
        assert dup == bits[i]
    g_mu = hint_log2_ceil(bits, 4, 0)
    p = 1
    p[1] = g_mu
    p[GEN] = 1
    return
",
        Expect::Ok,
    ));
    // stack_bits.rs, addr_names_the_frame_run
    cases.push(parse(
        "stack-bits-addr-names-the-frame-run",
        "\
def main():
    w = StackBuf(1)
    hint_witness(w, \"v\")
    out = probe(w[0])
    p = 1
    p[1] = out
    p[GEN] = 1
    return

def probe(v):
    bits = StackBuf(8)
    hint_decompose_bits(bits, v, 8)
    ptr = addr(bits)
    acc = 0
    for i in unroll(0, 8):
        b = bits[i]
        bits[i] = b * b
        acc += b * (2 ** i)
    assert acc == v
    total = 0
    for i in unroll(0, 8):
        total += ptr[GEN ** i] * (2 ** i)
    assert total == v
    for x in mul_range(1, GEN ** 8):
        chk = ptr[x]
        assert chk * chk == chk
    assert addr(bits) == ptr
    return total
",
        Expect::Ok,
    ));
    // stack_bits.rs, addr_pointers_are_bounds_checked
    cases.push(parse(
        "stack-bits-addr-pointers-are-bounds-checked",
        "\
def main():
    b = StackBuf(2)
    p = addr(b)
    p[GEN ** 40] = GEN ** 3
    return
",
        Expect::CompileError("out of bounds"),
    ));
    // stack_bits.rs, a_stored_frame_pointer_is_read_through_its_cell
    cases.push(parse(
        "stack-bits-a-stored-frame-pointer-is-read-through-its-cell",
        "\
def main():
    w = StackBuf(1)
    hint_witness(w, \"v\")
    out = probe(w[0])
    p = 1
    p[1] = out
    p[GEN] = 1
    return

def probe(v):
    run = StackBuf(2)
    run[0] = v
    run[1] = v * v
    ptr = addr(run)
    keep = HeapBuf(1)
    keep[1] = ptr
    return ptr[GEN]
",
        Expect::Ok,
    ));
}

/// `stack_buf.rs`'s `hash_cells`, lines 19 to 25.
fn hash_cells(bytes: &[u8]) -> [F192; 2] {
    let d = primitives::hash::hash(bytes);
    let word = |o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
    [F192::new(word(0), word(8), 0), F192::new(word(16), word(24), 0)]
}

/// `stack_buf.rs`'s `scalar_cells`, lines 27 to 33.
fn scalar_cells(values: impl IntoIterator<Item = u64>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| v.to_le_bytes().into_iter().chain(0u64.to_le_bytes()))
        .collect()
}

fn stack_buf_keccak(cases: &mut Vec<Case>) {
    // stack_buf.rs, stack_buf_keccak_self_hash
    cases.push(parse(
        "stack-buf-stack-buf-keccak-self-hash",
        "\
def main():
    a = StackBuf(2)
    a[0] = 5
    a[1] = 7
    c = StackBuf(2)
    keccak(a, a, c)
    p = 1
    p[1] = c[0]
    p[GEN] = c[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, keccak_two_blocks
    cases.push(parse(
        "stack-buf-keccak-two-blocks",
        "\
def main():
    pair = StackBuf(17)
    for k in unroll(0, 17):
        pair[k] = const(k + 1)
    st = StackBuf(13)
    keccak_cells(pair, st, final=0)
    out = StackBuf(2)
    keccak_cells([18, 19], out, state=st)
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, keccak_full_final_block
    let src = "\
def main():
    m = StackBuf(9)
    for k in unroll(0, 9):
        m[k] = const(k + 1)
    one = StackBuf(2)
    keccak_cells(m, one, len=135)
    two = StackBuf(2)
    keccak_cells(m, two, len=136)
    assert two[0] == TWO_0
    assert two[1] == TWO_1
    p = 1
    p[1] = one[0]
    p[GEN] = one[1]
    return
";
    let bytes = scalar_cells(1..=9);
    let two = hash_cells(&bytes[..136]);
    let src = src
        .replace("TWO_0", &word_literal(two[0]))
        .replace("TWO_1", &word_literal(two[1]));
    cases.push(parse("stack-buf-keccak-full-final-block", &src, Expect::Ok));
    // stack_buf.rs, keccak_pad_inside_a_word
    cases.push(parse(
        "stack-buf-keccak-pad-inside-a-word",
        "\
def main():
    ctr = 305419896
    out = StackBuf(2)
    keccak([1, 2], [3, ctr], out, len=52)
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, keccak_cells_hashes_the_run
    let src = "\
def main():
    run = StackBuf(20)
    for k in unroll(0, 20):
        run[k] = const(k + 1)
    out = StackBuf(2)
    keccak_cells(run, out)
    hb = HeapBuf(16)
    for k in unroll(0, 16):
        hb[GEN ** k] = const(k + 1)
    heap_out = StackBuf(2)
    keccak_cells(hb[0:16], heap_out)
    assert heap_out[0] == HEAP_0
    assert heap_out[1] == HEAP_1
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
";
    let heap = hash_cells(&scalar_cells(1..=16));
    let src = src
        .replace("HEAP_0", &word_literal(heap[0]))
        .replace("HEAP_1", &word_literal(heap[1]));
    cases.push(parse("stack-buf-keccak-cells-hashes-the-run", &src, Expect::Ok));
    // stack_buf.rs, keccak_cells_of_a_comprehension
    cases.push(parse(
        "stack-buf-keccak-cells-of-a-comprehension",
        "\
def main():
    run = StackBuf(40)
    for k in unroll(0, 40):
        run[k] = const(k + 1)
    out = StackBuf(2)
    keccak_cells([run[2 * k] for k in unroll(0, 20)], out)
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, keccak_state_through_the_heap
    cases.push(parse(
        "stack-buf-keccak-state-through-the-heap",
        "\
def main():
    pair = StackBuf(17)
    for k in unroll(0, 17):
        pair[k] = const(k + 1)
    chain = HeapBuf(13)
    keccak_cells(pair, chain[0:13], final=0)
    out = StackBuf(2)
    keccak_cells([18, 19], out, state=chain[0:13])
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, keccak_pad_run_after_runtime_branch
    cases.push(parse(
        "stack-buf-keccak-pad-run-after-runtime-branch",
        "\
def main():
    flag = StackBuf(1)
    hint_witness(flag, \"flag\")
    a = [1, 2, 3, 4]
    if flag[0] == 1:
        ignored = StackBuf(2)
        keccak(a[0:2], a[2:4], ignored)
    out = StackBuf(2)
    keccak(a[0:2], a[2:4], out)
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, keccak_pad_run_in_both_runtime_branches
    cases.push(parse(
        "stack-buf-keccak-pad-run-in-both-runtime-branches",
        "\
def main():
    flag = StackBuf(1)
    hint_witness(flag, \"flag\")
    a = [1, 2, 3, 4]
    out = StackBuf(2)
    if flag[0] == 1:
        keccak(a[0:2], a[2:4], out)
    else:
        keccak(a[0:2], a[2:4], out)
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
",
        Expect::Ok,
    ));
}

fn stack_buf_keccak_options(cases: &mut Vec<Case>) {
    // stack_buf.rs, keccak_len_past_the_cells_is_rejected
    cases.push(parse(
        "stack-buf-keccak-len-past-the-cells-is-rejected",
        "def main():\n    out = StackBuf(2)\n    keccak([1, 2], [3, 4], out, tail=[5, 6, 7, 8], len=129)\n    return\n",
        Expect::CompileError("keccak len= 129 is past the 128 bytes of its 8 cells"),
    ));
    // stack_buf.rs, keccak_cell_past_len_is_rejected
    cases.push(parse(
        "stack-buf-keccak-cell-past-len-is-rejected",
        "def main():\n    out = StackBuf(2)\n    keccak([1, 2], [3, 4], out, len=40)\n    return\n",
        Expect::CompileError("keccak len= 40 ends before message cell 3, which is not a literal 0"),
    ));
    // stack_buf.rs, keccak_cells_non_final_len_is_rejected
    cases.push(parse(
        "stack-buf-keccak-cells-non-final-len-is-rejected",
        "def main():\n    out = StackBuf(13)\n    keccak_cells([1, 2], out, final=0, len=16)\n    return\n",
        Expect::CompileError("keccak_cells final=0 absorbs whole cells: it takes no len="),
    ));
    // stack_buf.rs, keccak_short_state_is_rejected
    cases.push(parse(
        "stack-buf-keccak-short-state-is-rejected",
        "def main():\n    st = [1, 2]\n    out = StackBuf(2)\n    keccak_cells([1, 2], out, state=st)\n    return\n",
        Expect::CompileError("a keccak state is a 13-cell run, or a pointer to one"),
    ));
    // stack_buf.rs, keccak_row_continues_a_state
    cases.push(parse(
        "stack-buf-keccak-row-continues-a-state",
        "\
def main():
    st = StackBuf(13)
    keccak_row([1, 2, 3, 4, 5, 6, 7, 8, 9], st, state=1, out_odd=1)
    m = StackBuf(9)
    for k in unroll(0, 9):
        m[k] = st[k] + const(k + 10)
    out = StackBuf(2)
    keccak_row([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]], out, cap=st[9:13], odd=1, two=1)
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, keccak_row_invalid_flags_are_rejected
    for (tag, flags) in [
        ("val-only", "val=1"),
        ("state-place", "state=1, place=0"),
        ("state-two", "state=1, two=1"),
        ("odd-val", "odd=1, val=1, state=1"),
        ("out-odd-two", "out_odd=1, two=1"),
    ] {
        cases.push(parse(
            &format!("stack-buf-keccak-row-invalid-flags-{tag}"),
            &format!("def main():\n    out = StackBuf(13)\n    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out, {flags})\n    return\n"),
            Expect::CompileError("combine as no bytecode word may"),
        ));
    }
    // stack_buf.rs, keccak_row_place_14_writes_three_cells
    let place14 = |out: &str, x0: &str| {
        format!("def main():\n    s = StackBuf(4)\n    out = StackBuf(3)\n    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], {out}, x0={x0}, x1=[1, 0], val=1, place=14)\n    return\n")
    };
    cases.push(parse("stack-buf-keccak-row-place-14-ok", &place14("out", "s[0:2]"), Expect::Ok));
    cases.push(parse(
        "stack-buf-keccak-row-place-14-short-out",
        &place14("out[0:2]", "s[0:2]"),
        Expect::CompileError("write a 3-cell out, got 2 cells"),
    ));
    cases.push(parse(
        "stack-buf-keccak-row-place-14-overlap",
        &place14("s[0:3]", "s[2:4]"),
        Expect::CompileError("a keccak writes a cell it reads"),
    ));
    // stack_buf.rs, keccak_row_reads_that_must_be_zero
    let reads_zero = |cell3: &str, cell4: &str| {
        format!("def main():\n    s = StackBuf(2)\n    z = StackBuf(4)\n    z[0] = 0\n    z[1] = 5\n    out = StackBuf(2)\n    keccak_row([1, 2, 3, {cell3}, {cell4}, z[1], z[2], z[3], 0], out, x0=s, val=1, place=0)\n    return\n")
    };
    cases.push(parse("stack-buf-keccak-row-reads-zero-ok-0", &reads_zero("0", "z[0]"), Expect::Ok));
    cases.push(parse("stack-buf-keccak-row-reads-zero-ok-1", &reads_zero("z[0]", "0"), Expect::Ok));
    for (tag, c3, c4, msg) in [
        ("s0", "s[0]", "0", "reads message cell 3 as value bytes"),
        ("z1", "0", "z[1]", "reads message cell 4 as value bytes"),
        ("one", "1", "0", "reads message cell 3 as value bytes"),
    ] {
        cases.push(parse(
            &format!("stack-buf-keccak-row-reads-zero-bad-{tag}"),
            &reads_zero(c3, c4),
            Expect::CompileError(msg),
        ));
    }
    for (tag, slot) in [("x0", "x0=s"), ("x1", "x1=[0, 0]")] {
        cases.push(parse(
            &format!("stack-buf-keccak-row-slot-without-val-{tag}"),
            &format!("def main():\n    s = StackBuf(2)\n    out = StackBuf(2)\n    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out, {slot}, two=1)\n    return\n"),
            Expect::CompileError("is read only under val=1"),
        ));
    }
    // stack_buf.rs, keccak_row_out_longer_than_written_is_rejected
    cases.push(parse(
        "stack-buf-keccak-row-out-longer-than-written",
        "def main():\n    out = StackBuf(3)\n    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out, two=1)\n    return\n",
        Expect::CompileError("keccak_row's flags write a 2-cell out, got 3 cells"),
    ));
    // stack_buf.rs, keccak_out_over_its_reads_is_rejected
    for (tag, src) in [
        ("state", "def main():\n    s = StackBuf(13)\n    keccak_cells([0, 0], s, final=0)\n    keccak([0, 0], [0, 0], s, state=s)\n    return\n"),
        ("cap", "def main():\n    t = StackBuf(13)\n    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], t, cap=t[9:13], state=1)\n    return\n"),
        ("x1", "def main():\n    t = StackBuf(3)\n    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], t[0:2], x1=t[1:3], val=1, two=1)\n    return\n"),
    ] {
        cases.push(parse(
            &format!("stack-buf-keccak-out-over-reads-{tag}"),
            src,
            Expect::CompileError("a keccak writes a cell it reads"),
        ));
    }
    // statements.rs, a_literal_reaches_the_top_limb
    let top_limb_src = "\
Y2 = 340282366920938463463374607431768211456

def main():
    y = 18446744073709551616
    assert Y2 == y * y
    p = GEN ** 0
    p[1] = Y2
    p[GEN] = 6277101735386680763835789423207666416102355444464034512895
    return
";
    cases.push(parse("statements-a-literal-reaches-the-top-limb", top_limb_src, Expect::Ok));
    cases.push(parse(
        "statements-a-literal-past-192-bits",
        &top_limb_src.replace("512895", "512896"),
        Expect::ParseError("spells no word"),
    ));
}

fn stack_buf_runs(cases: &mut Vec<Case>) {
    // stack_buf.rs, stack_buf_indexing
    cases.push(parse(
        "stack-buf-stack-buf-indexing",
        "\
def main():
    sa = StackBuf(3)
    sa[0] = 3
    sa[1] = 4
    sa[2] = sa[0] + sa[1]
    p = 1
    p[1] = sa[2]
    p[GEN] = sa[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, normal_function_returns_stackbuf
    cases.push(parse(
        "stack-buf-normal-function-returns-stackbuf",
        "\
def main():
    out = forward(5)
    p = 1
    p[1] = out[0] + out[1]
    p[GEN] = out[2]
    return

def forward(v):
    out = make(v)
    return out

def make(v):
    out = StackBuf(3)
    out[0] = v
    out[1] = v + 3
    out[2] = 11
    return out
",
        Expect::Ok,
    ));
    // stack_buf.rs, normal_function_returns_stackbuf_and_scalar
    cases.push(parse(
        "stack-buf-normal-function-returns-stackbuf-and-scalar",
        "\
def main():
    out, x = make(9)
    p = 1
    p[1] = out[0] + out[1]
    p[GEN] = x
    return

def make(v):
    out = [v, 6]
    return out, v + 1
",
        Expect::Ok,
    ));
    // stack_buf.rs, normal_function_returns_heapbuf_pointer
    cases.push(parse(
        "stack-buf-normal-function-returns-heapbuf-pointer",
        "\
def main():
    out = make()
    p = 1
    p[1] = out[1]
    p[GEN] = out[GEN]
    return

def make():
    out = HeapBuf(2)
    out[1] = 17
    out[GEN] = 23
    return out
",
        Expect::Ok,
    ));
    // stack_buf.rs, stack_buf_index_overflow_rejected
    cases.push(parse(
        "stack-buf-stack-buf-index-overflow-rejected",
        "def main():\n    sa = StackBuf(2)\n    x = sa[4294967296]\n    return\n",
        Expect::CompileError("does not fit in u32"),
    ));
    // stack_buf.rs, stack_buf_rebind_to_scalar
    cases.push(parse(
        "stack-buf-stack-buf-rebind-to-scalar",
        "def main():\n    x = StackBuf(2)\n    x = 5\n    p = 1\n    p[1] = x\n    p[GEN] = x\n    return\n",
        Expect::Ok,
    ));
    // stack_buf.rs, stack_buf_loop_capture
    cases.push(parse(
        "stack-buf-stack-buf-loop-capture",
        "def main():\n    h = StackBuf(2)\n    h[0] = 5\n    h[1] = 7\n    for i in mul_range(1, GEN ** 4):\n        p = 1\n        p[1] = h[0]\n        p[GEN] = h[1]\n    return\n",
        Expect::Ok,
    ));
}

fn stack_buf_inline(cases: &mut Vec<Case>) {
    // stack_buf.rs, inline_returns_stackbuf_and_scalar
    cases.push(parse(
        "stack-buf-inline-returns-stackbuf-and-scalar",
        "\
def main():
    s = StackBuf(2)
    s[0] = 5
    s[1] = 7
    s, x = step(s, 9)
    s, y = step(s, x)
    p = 1
    p[1] = s[0]
    p[GEN] = s[1]
    return

@inline
def step(state, v):
    tg = StackBuf(2)
    tg[0] = v
    tg[1] = 3
    nb = StackBuf(2)
    keccak(state, tg, nb)
    return nb, v
",
        Expect::Ok,
    ));
    // stack_buf.rs, branch_writes_survive_unrolled_tuple_return
    cases.push(parse(
        "stack-buf-branch-writes-survive-unrolled-tuple-return",
        "\
def main():
    public = GEN ** 0
    flag = public[1]
    a = [5, 7]
    b = [13, 17]
    for i in unroll(0, 1):
        a, b = select_pair(flag, a, b)
    assert a[0] == 13
    assert a[1] == 17
    assert b[0] == 5
    assert b[1] == 7
    return

@inline
def select_pair(flag, a, b):
    first = StackBuf(2)
    second = StackBuf(2)
    if flag == 0:
        first[0] = a[0]
        first[1] = a[1]
        second[0] = b[0]
        second[1] = b[1]
    else:
        first[0] = b[0]
        first[1] = b[1]
        second[0] = a[0]
        second[1] = a[1]
    return first, second
",
        Expect::Ok,
    ));
    // stack_buf.rs, inline_returns_advanced_cursor
    cases.push(parse(
        "stack-buf-inline-returns-advanced-cursor",
        "\
def main():
    hb = HeapBuf(4)
    hb[1] = 10
    hb[GEN] = 20
    hb[GEN ** 2] = 30
    fs = StackBuf(2)
    fs[0] = 1
    fs[1] = 2
    cur = hb
    fs, a, cur = step(fs, cur)
    fs, b, cur = step(fs, cur)
    v = cur[GEN ** 0]
    p = 1
    p[1] = a + b
    p[GEN] = v
    return

@inline
def step(state, cursor):
    x = cursor[GEN ** 0]
    tg = StackBuf(2)
    tg[0] = x
    tg[1] = 3
    nb = StackBuf(2)
    keccak(state, tg, nb)
    return nb, x, cursor * GEN
",
        Expect::Ok,
    ));
    // stack_buf.rs, stack_buf_list_literal
    cases.push(parse(
        "stack-buf-stack-buf-list-literal",
        "\
def main():
    s = [5, 7]
    s = [s[1], s[0]]
    t = [s[0] + s[1], 3]
    out = StackBuf(2)
    keccak(s, t, out)
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, stack_buf_list_literal_as_value_rejected
    cases.push(parse(
        "stack-buf-stack-buf-list-literal-as-value-rejected",
        "def main():\n    x = 1 + [2, 3]\n    assert x == x\n    return\n",
        Expect::CompileError("a list literal must be bound to a name"),
    ));
}

fn stack_buf_bounds(cases: &mut Vec<Case>) {
    // The `should_panic` tests of stack_buf.rs lines 614 to 698, each a compile error.
    for (test, src, want) in [
        // stack_buf.rs, heap_index_oob_rejected
        (
            "heap-index-oob-rejected",
            "def main():\n    hb = HeapBuf(8)\n    x = hb[GEN ** 8]\n    assert x == x\n    return\n",
            "heap index 8 out of bounds for `hb` (HeapBuf size 8)",
        ),
        // stack_buf.rs, heap_alias_index_oob_rejected
        (
            "heap-alias-index-oob-rejected",
            "def main():\n    hb = HeapBuf(8)\n    row = hb * GEN ** 6\n    x = row[GEN ** 3]\n    assert x == x\n    return\n",
            "heap index 9 out of bounds for `hb` (HeapBuf size 8)",
        ),
        // stack_buf.rs, heap_hint_slice_oob_rejected
        (
            "heap-hint-slice-oob-rejected",
            "def main():\n    hb = HeapBuf(8)\n    hint_witness(hb[0:9], \"w\")\n    x = hb[GEN ** 0]\n    assert x == x\n    return\n",
            "heap slice 0:9 out of bounds for `hb` (HeapBuf size 8)",
        ),
        // stack_buf.rs, heap_keccak_slice_oob_rejected
        (
            "heap-keccak-slice-oob-rejected",
            "def main():\n    hb = HeapBuf(8)\n    hb[GEN ** 7] = 5\n    out = StackBuf(2)\n    keccak(hb[7:9], hb[7:9], out)\n    return\n",
            "heap slice 7:9 out of bounds for `hb` (HeapBuf size 8)",
        ),
        // stack_buf.rs, heap_index_exponent_overflow_rejected
        (
            "heap-index-exponent-overflow-rejected",
            "def main():\n    hb = HeapBuf(8)\n    hb[GEN ** 340282366920938463463374607431768211455] = 5\n    return\n",
            "heap index 340282366920938463463374607431768211455 out of bounds for `hb` (HeapBuf size 8)",
        ),
        // stack_buf.rs, heap_alias_exponent_overflow_rejected
        (
            "heap-alias-exponent-overflow-rejected",
            "def main():\n    hb = HeapBuf(8)\n    row = hb * GEN ** 340282366920938463463374607431768211455\n    row[GEN ** 2] = 5\n    return\n",
            "out of bounds for `hb` (HeapBuf size 8)",
        ),
        // stack_buf.rs, stack_buf_param_area_overflow_rejected
        (
            "stack-buf-param-area-overflow-rejected",
            "def wide(s: StackBuf(4294967295), i):\n    return i\n\ndef main():\n    return\n",
            "a call's arguments and returns outgrow 2^32 frame cells",
        ),
        // stack_buf.rs, integer_heap_index_is_rejected
        (
            "integer-heap-index-is-rejected",
            "\
def main():
    b = HeapBuf(4)
    b[1] = 3
    b[GEN] = 5
    x = 0
    for k in unroll(0, 2):
        p = 1
        p[GEN ** k] = b[k]
    return
",
            "not a g-power",
        ),
    ] {
        cases.push(parse(&format!("stack-buf-{test}"), src, Expect::CompileError(want)));
    }
    // stack_buf.rs, heap_index_boundary_ok
    cases.push(parse(
        "stack-buf-heap-index-boundary-ok",
        "def main():\n    hb = HeapBuf(8)\n    hb[GEN ** 7] = 5\n    row = hb * GEN ** 4\n    y = row[GEN ** 3]\n    assert y == 5\n    return\n",
        Expect::Ok,
    ));
    // stack_buf.rs, a_store_into_a_run_parameter_asserts
    cases.push(parse(
        "stack-buf-a-store-into-a-run-parameter-asserts",
        "\
def pin(s: StackBuf(2)):
    s[0] = GEN ** 5
    s[1] = GEN ** 6
    return GEN ** 0

def main():
    b = StackBuf(2)
    hint_witness(b, \"adv\")
    z = pin(b)
    p = GEN ** 0
    p[1] = b[0]
    p[GEN] = b[1]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, a_stack_buf_can_be_passed_as_well_as_returned: the swap, then the two
    // mismatched calls.
    let name = "stack-buf-a-stack-buf-can-be-passed-as-well-as-returned";
    cases.push(parse(
        &format!("{name}-swap"),
        "\
def swap(s: StackBuf(2)):
    t = StackBuf(2)
    t[0] = s[1]
    t[1] = s[0]
    return t

def main():
    b = StackBuf(2)
    b[0] = GEN ** 1
    b[1] = GEN ** 2
    r = swap(b)
    p = GEN ** 0
    p[1] = r[0]
    p[GEN] = r[1]
    return
",
        Expect::Ok,
    ));
    for (tag, arg, want) in [
        ("wider", "b = StackBuf(3)\n    b[0] = GEN ** 1\n    r = f(b)", "got a StackBuf(3)"),
        ("scalar", "r = f(GEN ** 1)", "pass one"),
    ] {
        let src = format!(
            "def f(s: StackBuf(2)):\n    return s[0]\n\ndef main():\n    {arg}\n    p = GEN ** 0\n    p[1] = r\n    p[GEN] = GEN ** 0\n    return\n"
        );
        cases.push(parse(&format!("{name}-{tag}"), &src, Expect::CompileError(want)));
    }
    // stack_buf.rs, a_literal_power_of_two_is_a_g_power
    cases.push(parse(
        "stack-buf-a-literal-power-of-two-is-a-g-power",
        "\
def main():
    hb = HeapBuf(8)
    hb[GEN * GEN] = GEN ** 5
    p = GEN ** 0
    p[1] = hb[GEN * 2]
    p[GEN] = hb[GEN ** 2]
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, an_integer_heap_index_is_rejected_however_it_is_spelled
    let name = "stack-buf-an-integer-heap-index-is-rejected-however-it-is-spelled";
    for (tag, idx) in [
        ("literal", "4"),
        ("product", "2 * 2"),
        ("power", "2 ** 2"),
        ("const", "const(4)"),
        ("len", "len(A)"),
        ("element", "2 * A[1]"),
    ] {
        let src = format!("A = [1, 2, 3, 5]\n\ndef main():\n    hb = HeapBuf(8)\n    hb[{idx}] = 7\n    return\n");
        let want = Expect::CompileError("is a plain integer naming cell 2");
        cases.push(parse(&format!("{name}-{tag}"), &src, want));
    }
    cases.push(parse(
        &format!("{name}-g-power-array"),
        "\
OFFS = [GEN ** 2, GEN ** 5]

def main():
    hb = HeapBuf(8)
    for k in unroll(0, len(OFFS)):
        hb[OFFS[k]] = 7 + k
    assert hb[GEN ** 2] == 7
    assert hb[GEN ** 5] == 6
    return
",
        Expect::Ok,
    ));
    // stack_buf.rs, heap_buf_runtime_size_beyond_the_g_power_table
    cases.push(parse(
        "stack-buf-heap-buf-runtime-size-beyond-the-g-power-table",
        "\
def main():
    public = 1
    n = public[1]
    i = public[GEN]
    buf = HeapBuf(n)
    buf[i] = 7
    return
",
        Expect::Ok,
    ));
}

fn statements_names(cases: &mut Vec<Case>) {
    // statements.rs, a_constant_may_not_be_reused_as_a_parameter
    cases.push(parse(
        "statements-a-constant-may-not-be-reused-as-a-parameter",
        "\
V = 8

def scale(V):
    return V * 2

def main():
    p = GEN ** 0
    p[1] = scale(3)
    p[GEN] = scale(3)
    return
",
        Expect::ParseError("not a valid parameter name"),
    ));
    // statements.rs, an_unsupported_compound_assignment_is_rejected
    let body = |stmt: &str| {
        format!(
            "\
def main():
    x = 4
    {stmt}
    p = GEN ** 0
    p[1] = x
    p[GEN] = x
    return
"
        )
    };
    let name = "statements-an-unsupported-compound-assignment-is-rejected";
    for (tag, stmt, want) in [
        ("divide", "x /= 2", "`/=` is not supported"),
        ("power", "x **= 2", "`**=` is not supported"),
    ] {
        cases.push(parse(&format!("{name}-{tag}"), &body(stmt), Expect::ParseError(want)));
    }
    let ok = body("x += 1\n    x *= 2\n    x //= 2\n    x %= 3\n    x -= 1");
    cases.push(parse(&format!("{name}-supported"), &ok, Expect::Ok));
    // statements.rs, a_bare_comparison_is_rejected
    let body = |stmt: &str| {
        format!(
            "\
def main():
    x = 4
    y = 5
    {stmt}
    p = GEN ** 0
    p[1] = x
    p[GEN] = x
    return
"
        )
    };
    let name = "statements-a-bare-comparison-is-rejected";
    for (tag, stmt) in [
        ("not-equal", "x != y"),
        ("equal", "x == y"),
        ("at-most", "x <= y"),
        ("at-least", "x >= y"),
        ("less", "x < y"),
        ("greater", "x > y"),
    ] {
        let want = Expect::ParseError("is a comparison, not a statement");
        cases.push(parse(&format!("{name}-{tag}"), &body(stmt), want));
    }
    // statements.rs, a_self_referential_stack_store_terminates
    let name = "statements-a-self-referential-stack-store-terminates";
    for (tag, tail) in [
        ("one-store", "    s[0] = s[0]\n"),
        ("two-stores", "    s[0] = s[1]\n    s[1] = s[0]\n"),
    ] {
        let src = format!(
            "\
def main():
    s = StackBuf(2)
{tail}    p = 1
    p[1] = s[0]
    p[GEN] = s[0]
    return
"
        );
        cases.push(parse(&format!("{name}-{tag}"), &src, Expect::Ok));
    }
    cases.push(parse(
        &format!("{name}-swap"),
        "\
def main():
    s = StackBuf(2)
    s[0] = 5
    s[1] = 7
    s = [s[1], s[0]]
    p = 1
    p[1] = s[0]
    p[GEN] = s[1]
    return
",
        Expect::Ok,
    ));
    // statements.rs, a_loop_bound_must_be_reachable
    let src = "\
def main():
    hb = HeapBuf(8)
    hb[1] = 1
    for i in mul_range(1, 10):
        hb[i * GEN] = hb[i]
    return
";
    let name = "statements-a-loop-bound-must-be-reachable";
    cases.push(parse(&format!("{name}-ten"), src, Expect::ParseError("is not a power of GEN")));
    let ok = src.replace("mul_range(1, 10)", "mul_range(1, 16)");
    cases.push(parse(&format!("{name}-sixteen"), &ok, Expect::Ok));
}

fn statements_bindings(cases: &mut Vec<Case>) {
    // statements.rs, a_branch_local_rebinding_does_not_hide_the_outer_binding
    cases.push(parse(
        "statements-a-branch-local-rebinding-does-not-hide-the-outer-binding",
        "\
def main():
    hb = HeapBuf(8)
    w = GEN ** 3
    for i in mul_range(1, GEN ** 4):
        if i == GEN:
            w = GEN
            hb[i * GEN] = w
        else:
            hb[i * GEN] = w
    p = GEN ** 0
    p[1] = hb[GEN ** 2]
    p[GEN] = hb[GEN ** 3]
    return
",
        Expect::Ok,
    ));
    // statements.rs, a_binding_that_never_runs_does_not_hide_the_outer_binding
    let name = "statements-a-binding-that-never-runs-does-not-hide-the-outer-binding";
    for (shape, outer, inner, read) in [("scalar", "GEN ** 3", "GEN", "w"), ("run", "[GEN ** 3, 7]", "[GEN, 9]", "w[0]")] {
        for (block, dead) in [
            ("const-if", "if const(1 == 2):"),
            ("if", "if 1 == 2:"),
            ("unroll", "for k in unroll(0, 0):"),
        ] {
            let src = format!(
                "def main():\n    hb = HeapBuf(2)\n    w = {outer}\n    for i in mul_range(1, GEN ** 2):\n        {dead}\n            w = {inner}\n        hb[i] = {read}\n    assert hb[GEN] == GEN ** 3\n    return\n"
            );
            cases.push(parse(&format!("{name}-{shape}-{block}"), &src, Expect::Ok));
        }
    }
    cases.push(parse(
        &format!("{name}-not-captured"),
        "\
def main():
    s = StackBuf(2)
    hb = HeapBuf(2)
    for i in mul_range(1, GEN ** 2):
        if const(0 == 1):
            if i == 1:
                s = StackBuf(2)
                keccak([1, 2], [3, 4], s)
        for k in unroll(0, 0):
            hb[i] = s[0]
        hb[i] = 5
    keccak([1, 2], [3, 4], s)
    return
",
        Expect::Ok,
    ));
    // statements.rs, a_power_of_two_literal_is_a_g_power_only_below_two_to_the_64
    cases.push(parse(
        "statements-a-power-of-two-literal-is-a-g-power-only-below-two-to-the-64",
        "\
Y_TOWER = 18446744073709551616

def main():
    yt = Y_TOWER
    a = yt * GEN
    b = Y_TOWER * GEN
    assert a == b
    p = GEN ** 0
    p[1] = a
    p[GEN] = b
    return
",
        Expect::Ok,
    ));
    // statements.rs, an_operator_missing_an_operand_says_so
    let name = "statements-an-operator-missing-an-operand-says-so";
    for (tag, src, want) in [
        ("minus", "-3 + 5", "`-` has no left operand"),
        ("plus", "1 +", "`+` has no right operand"),
        ("times", "* 2", "`*` has no left operand"),
        ("floor-division", "4 // ", "`//` has no right operand"),
    ] {
        cases.push(parse_const(&format!("{name}-{tag}"), src, Expect::ParseError(want)));
    }
    // statements.rs, one_hinted_value_needs_no_buffer: the buffer, the scalar hint, and the loop.
    let body = |bind: &str| {
        format!(
            "def main():
{bind}    assert log m < 8
    p = GEN ** 0
    p[1] = m
    p[GEN] = GEN ** 0
    return
"
        )
    };
    let name = "statements-one-hinted-value-needs-no-buffer";
    let old = body("    mb = StackBuf(1)\n    hint_witness(mb[0:1], \"m\")\n    m = mb[0]\n");
    let new = body("    m = hint_witness(\"m\")\n");
    cases.push(parse(&format!("{name}-buffer"), &old, Expect::Ok));
    cases.push(parse(&format!("{name}-scalar"), &new, Expect::Ok));
    cases.push(parse(
        &format!("{name}-loop"),
        "\
def main():
    hb = HeapBuf(4)
    for i in mul_range(1, 8):
        w = hint_witness(\"w\")
        hb[i] = w
    p = GEN ** 0
    p[1] = hb[GEN]
    p[GEN] = GEN ** 0
    return
",
        Expect::Ok,
    ));
}

fn statements_hints(cases: &mut Vec<Case>) {
    // statements.rs, a_hint_call_spans_its_whole_line
    let stmt = "\
def main():
    rb = StackBuf(1)
    hint_witness(rb[0:1], \"a\") * f(\"b\")
    return
";
    let expr = "\
def main():
    m = hint_witness(\"a\") * f(\"b\")
    return
";
    let name = "statements-a-hint-call-spans-its-whole-line";
    for (tag, src) in [("statement", stmt), ("expression", expr)] {
        let want = Expect::ParseError("cannot parse expression");
        cases.push(parse(&format!("{name}-{tag}"), src, want));
    }
    // statements.rs, the_scalar_hint_binds_like_any_other_binder
    let name = "statements-the-scalar-hint-binds-like-any-other-binder";
    let tail = "    p = GEN ** 0\n    p[1] = r\n    p[GEN] = GEN ** 0\n    return\n";
    let inlined = format!(
        "@inline\ndef pick():\n    m = hint_witness(\"m\")\n    return m\n\ndef main():\n    r = pick()\n{tail}"
    );
    cases.push(parse(&format!("{name}-inlined"), &inlined, Expect::Ok));
    cases.push(parse(
        &format!("{name}-shadowed"),
        "\
def main():
    sb = StackBuf(2)
    sb[0] = GEN ** 1
    sb[1] = GEN ** 2
    hb = HeapBuf(4)
    for i in mul_range(1, 4):
        if i == i:
            sb = hint_witness(\"w\")
            hb[i] = sb
    p = GEN ** 0
    p[1] = sb[0]
    p[GEN] = GEN ** 0
    return
",
        Expect::Ok,
    ));
    let rebound = format!(
        "def pick():\n    s = StackBuf(2)\n    s[0] = GEN ** 1\n    s[1] = GEN ** 2\n    s = hint_witness(\"m\")\n    return s\n\ndef main():\n    r = pick()\n{tail}"
    );
    cases.push(parse(&format!("{name}-rebound"), &rebound, Expect::Ok));
    // statements.rs, a_bit_decomposition_cannot_overrun_its_heap_destination
    let prog = |decl: &str, dest: &str| {
        format!(
            "def main():
    hb = HeapBuf({decl})
    v = GEN ** 5
    hint_decompose_bits_exponent({dest}, v, 8)
    p = GEN ** 0
    p[1] = hb[1]
    p[GEN] = GEN ** 0
    return
"
        )
    };
    let name = "statements-a-bit-decomposition-cannot-overrun-its-heap-destination";
    for (tag, decl, dest, want) in [("buffer", "2", "hb", "0:8"), ("alias", "8", "hb * GEN ** 4", "4:12")] {
        let src = prog(decl, dest);
        cases.push(parse(&format!("{name}-{tag}-overrun"), &src, Expect::CompileError(want)));
    }
    cases.push(parse(&format!("{name}-buffer"), &prog("8", "hb"), Expect::Ok));
    cases.push(parse(&format!("{name}-alias"), &prog("16", "hb * GEN ** 4"), Expect::Ok));
    // statements.rs, a_program_names_what_it_means
    let name = "statements-a-program-names-what-it-means";
    let tail = "    p = GEN ** 0\n    p[1] = GEN ** 0\n    p[GEN] = GEN ** 0\n    return\n";
    let dup = format!("def f(a):\n    return a\n\ndef f(a):\n    return a\n\ndef main():\n{tail}");
    cases.push(parse(&format!("{name}-defined-twice"), &dup, Expect::ParseError("defined twice")));
    let reserved = format!("def f__L1(a):\n    return a\n\ndef main():\n{tail}");
    cases.push(parse(&format!("{name}-reserved-function"), &reserved, Expect::ParseError("reserved")));
    for (tag, reserved) in [
        ("reserved-variable", format!("def main():\n    __next0 = 5\n{tail}")),
        (
            "reserved-call",
            format!("def f(a, k: Const):\n    return a\n\ndef main():\n    x = f__L1(GEN)\n{tail}"),
        ),
        ("reserved-constant", format!("__A = 5\n\ndef main():\n{tail}")),
    ] {
        cases.push(parse(&format!("{name}-{tag}"), &reserved, Expect::ParseError("reserved")));
    }
    for (tag, callee) in [("unknown", "nosuchfn(1)"), ("assert-in-k", "assert_in_k(GEN ** 1, GEN ** 1)")] {
        let src = format!("def main():\n    x = {callee}\n{tail}");
        cases.push(parse(&format!("{name}-{tag}"), &src, Expect::CompileError("no function named")));
    }
    cases.push(parse(
        &format!("{name}-captured"),
        "\
def main():
    c = 5
    hb = HeapBuf(4)
    for i in mul_range(1, 4):
        hb[i] = c
    p = GEN ** 0
    p[1] = hb[GEN]
    p[GEN] = GEN ** 0
    return
",
        Expect::Ok,
    ));
}

fn statements_loops(cases: &mut Vec<Case>) {
    // statements.rs, a_program_cannot_reach_a_cell_it_does_not_own
    let name = "statements-a-program-cannot-reach-a-cell-it-does-not-own";
    let tail = "    p = GEN ** 0\n    p[1] = GEN ** 0\n    p[GEN] = GEN ** 0\n    return\n";
    let rejected: [(&str, String, &'static str); 6] = [
        (
            "store",
            format!("def main():\n    a = StackBuf(2)\n    b = StackBuf(2)\n    c = StackBuf(2)\n    c[0] = a[2]\n{tail}"),
            "index 2 out of bounds (StackBuf size 2)",
        ),
        (
            "list",
            format!("def main():\n    a = StackBuf(2)\n    b = StackBuf(2)\n    lst = [a[2], a[3]]\n{tail}"),
            "index 2 out of bounds (StackBuf size 2)",
        ),
        (
            "too-few-arguments",
            format!("def check(a, b):\n    assert a == b\n    return\n\ndef main():\n    check(0)\n{tail}"),
            "`check` takes 2 arguments, got 1",
        ),
        (
            "too-many-arguments",
            format!("def one(a):\n    return a\n\ndef main():\n    r = one(GEN ** 1, GEN ** 2)\n{tail}"),
            "`one` takes 1 argument, got 2",
        ),
        (
            "slice-span",
            format!(
                "def main():\n    hb = HeapBuf(2)\n    nxt = HeapBuf(2)\n    hint_witness(hb[GEN ** 1:GEN ** 1 + 2], \"w\")\n{tail}"
            ),
            "heap slice 1:3 out of bounds",
        ),
        (
            "slice-field-start",
            format!(
                "def main():\n    hb = HeapBuf(8)\n    hint_witness(hb[(GEN ** 2) ** 3:(GEN ** 2) ** 3 + 4], \"w\")\n{tail}"
            ),
            "heap slice 6:10 out of bounds",
        ),
    ];
    for (tag, src, want) in rejected {
        cases.push(parse(&format!("{name}-{tag}"), &src, Expect::CompileError(want)));
    }
    cases.push(parse(
        &format!("{name}-in-bounds"),
        "\
def main():
    hb = HeapBuf(4)
    hint_witness(hb[GEN ** 1:GEN ** 1 + 2], \"w\")
    p = GEN ** 0
    p[1] = hb[GEN]
    p[GEN] = GEN ** 0
    return
",
        Expect::Ok,
    ));
    // statements.rs, a_loop_that_cannot_carry_a_value_says_so
    let name = "statements-a-loop-that-cannot-carry-a-value-says-so";
    cases.push(parse(
        &format!("{name}-accumulator"),
        "\
def main():
    s = GEN ** 0
    for i in mul_range(1, 8):
        s = s * GEN
    p = GEN ** 0
    p[1] = s
    p[GEN] = GEN ** 0
    return
",
        Expect::CompileError("the loop cannot carry it"),
    ));
    let folded = "def main():\n    p = GEN ** 0\n    t = 7\n    for i in mul_range(1, 8):\n        p[i] = t\n        if 2 * 3 == 6:\n            t = 9\n    return\n";
    let unrolled = "def main():\n    p = GEN ** 0\n    t = 7\n    for i in mul_range(1, 8):\n        p[i] = t\n        for k in unroll(0, 1):\n            if k == 0:\n                t = 9\n    return\n";
    let run = "def main():\n    p = GEN ** 0\n    t = [1, 2]\n    for i in mul_range(1, 8):\n        p[i] = t[0]\n        t = [3, 4]\n    return\n";
    let whole = "def main():\n    o = StackBuf(2)\n    t = [1, 2]\n    for i in mul_range(1, 8):\n        keccak(t, t, o)\n        t = [3, 4]\n    return\n";
    for (tag, src) in [("folded", folded), ("unrolled", unrolled), ("run", run), ("whole", whole)] {
        cases.push(parse(&format!("{name}-{tag}"), src, Expect::CompileError("cannot carry it")));
    }
    cases.push(parse(
        &format!("{name}-own"),
        "\
@inline
def scale(a, n: Const):
    if 2 * n == 2:
        t = a * 3
    return t

def main():
    t = 2
    acc = 5
    out = HeapBuf(8)
    for i in mul_range(1, GEN ** 4):
        if i == 1:
            for k in unroll(0, 1):
                if k == 0:
                    t = 9
            out[i] = t
        for k in unroll(0, 2):
            if k == 0:
                acc = i
            else:
                acc = acc * GEN
        out[i * GEN] = acc
        out[i * GEN ** 4] = scale(t, 1)
        for k in unroll(0, 1):
            if 2 * k == 0:
                i = i * GEN
    out[GEN ** 5] = 7
    assert out[1] == 9
    assert out[GEN] == GEN
    assert out[GEN ** 3] == GEN ** 3
    assert out[GEN ** 4] == 6
    assert out[GEN ** 6] == 6
    return
",
        Expect::Ok,
    ));
    for (tag, read) in [("name", "nosuch"), ("index", "nosuch[0]")] {
        let typo = format!("def main():\n    p = GEN ** 0\n    p[1] = {read}\n    p[GEN] = GEN ** 0\n    return\n");
        let want = Expect::CompileError("unbound variable `nosuch`");
        cases.push(parse(&format!("{name}-typo-{tag}"), &typo, want));
    }
    // statements.rs, a_match_target_binds_and_every_field_is_walked
    let name = "statements-a-match-target-binds-and-every-field-is-walked";
    let two = "def two(i: Const):\n    return GEN ** i, GEN ** i\n\n";
    let publish = "    p = GEN ** 0\n    p[1] = r\n    p[GEN] = GEN ** 0\n    return\n";
    let const_target = format!(
        "{two}def pick(x, k: Const):\n    k, e = match(log(x), range(0, 2), lambda i: two(i))\n    return k + e\n\ndef main():\n    r = pick(GEN ** 1, 7)\n{publish}"
    );
    let scrutinee = format!(
        "{two}def pick(k: Const):\n    a, b = match(log(GEN ** k), range(0, 2), lambda i: two(i + k))\n    return a + b\n\ndef main():\n    r = pick(1)\n{publish}"
    );
    let index = format!(
        "{two}def pick(x, k: Const):\n    sb = StackBuf(2)\n    sb[0] = 0\n    sb[k], e = match(log(x), range(0, 2), lambda i: two(i))\n    return sb[1] + e\n\ndef main():\n    r = pick(GEN ** 1, 1)\n{publish}"
    );
    let counter = format!(
        "{two}def main():\n    for j in unroll(0, 2):\n        j, e = match(log(GEN ** 1), range(0, 2), lambda i: two(i))\n    r = j + e\n{publish}"
    );
    for (tag, src) in [
        ("const-target", const_target),
        ("scrutinee-and-arms", scrutinee),
        ("index-target", index),
        ("counter-target", counter),
    ] {
        cases.push(parse(&format!("{name}-{tag}"), &src, Expect::Ok));
    }
}

fn statements_branches(cases: &mut Vec<Case>) {
    // statements.rs, a_value_may_ask_for_the_integer_regime
    let test = "statements-a-value-may-ask-for-the-integer-regime";
    let accepted = |expr: &str, want: u64| {
        format!("def main():\n    for i in unroll(3, 4):\n        v = {expr}\n        assert v == {want}\n    return\n")
    };
    for (tag, expr, want) in [
        ("const-sum-4", "const(i + 1)", 4),
        ("const-sum-2", "const(i + 1)", 2),
        ("sum-2", "i + 1", 2),
        ("sum-4", "i + 1", 4),
        ("const-difference-2", "const(i - 1)", 2),
    ] {
        cases.push(parse(&format!("{test}-{tag}"), &accepted(expr, want), Expect::Ok));
    }
    cases.push(parse(
        &format!("{test}-runtime-operand"),
        "def main():\n    w = GEN ** 0\n    v = const(w + 1)\n    return\n",
        Expect::CompileError("compile-time integer"),
    ));
    cases.push(parse(
        &format!("{test}-ambiguous-leaf"),
        "def main():\n    n = 2 + 3\n    v = const(n)\n    return\n",
        Expect::CompileError("cannot reinterpret"),
    ));
    // statements.rs, a_function_may_not_shadow_a_builtin
    let test = "statements-a-function-may-not-shadow-a-builtin";
    for (tag, name) in [
        ("const", "const"),
        ("addr", "addr"),
        ("keccak", "keccak"),
        ("len", "len"),
        ("hint-witness", "hint_witness"),
        ("stack-buf", "StackBuf"),
    ] {
        let src = format!("def {name}(x):\n    assert x == 99\n    return x\n\ndef main():\n    return\n");
        cases.push(parse(&format!("{test}-def-{tag}"), &src, Expect::ParseError("is a builtin")));
    }
    for name in ["match", "keccak", "len"] {
        let src = format!("{name} = 4\n\ndef main():\n    return\n");
        cases.push(parse(&format!("{test}-constant-{name}"), &src, Expect::ParseError("is a builtin")));
    }
    for (tag, name) in [("helper", "helper"), ("constant", "constant"), ("addr-of", "addr_of")] {
        let src = format!("def {name}(x):\n    return x\n\ndef main():\n    return\n");
        cases.push(parse(&format!("{test}-ordinary-{tag}"), &src, Expect::Ok));
    }
    // statements.rs, an_ambiguous_compile_time_branch_must_be_declared
    let test = "statements-an-ambiguous-compile-time-branch-must-be-declared";
    let prog = |cond: &str| {
        format!(
            "def main():
    hb = HeapBuf(4)
    if {cond}:
        hb[GEN ** 0] = 5
    else:
        hb[GEN ** 0] = 7
    p = GEN ** 0
    p[1] = hb[GEN ** 0]
    p[GEN] = GEN ** 0
    return
"
        )
    };
    let folds = [
        "const(3 + 1 == 4)",
        "const(1 + 1 == 2)",
        "const(1 + 1 == 3 - 1)",
        "const(GEN ** 3 == GEN ** 3)",
        "const(2 ** 40 == 2 ** 40)",
        "2 * 3 == 6",
        "const(1 + 1) == 2",
        "2 == const(1 + 1)",
    ];
    for (index, cond) in folds.into_iter().enumerate() {
        cases.push(parse(&format!("{test}-fold-{index}"), &prog(cond), Expect::Ok));
    }
    let ambiguous = ["3 + 1 == 4", "1 + 1 == 2", "1 + 1 == 3 - 1", "1 + 1 == 8 // 4", "1 + 1 == 9 % 7"];
    for (index, cond) in ambiguous.into_iter().enumerate() {
        let want = Expect::CompileError("where a value is wanted");
        cases.push(parse(&format!("{test}-ambiguous-{index}"), &prog(cond), want));
    }
    for (index, cond) in ["const (a == b)", "const(a == b"].into_iter().enumerate() {
        let want = Expect::ParseError("must wrap the WHOLE condition");
        cases.push(parse(&format!("{test}-near-miss-{index}"), &prog(cond), want));
    }
    let plain = "def main():\n    const = 4\n    hb = HeapBuf(4)\n    if const == 4:\n        hb[GEN ** 0] = 5\n    else:\n        hb[GEN ** 0] = 7\n    p = GEN ** 0\n    p[1] = hb[GEN ** 0]\n    p[GEN] = GEN ** 0\n    return\n";
    cases.push(parse(&format!("{test}-plain"), plain, Expect::Ok));
    let want = Expect::CompileError("asks for a compile-time decision");
    cases.push(parse(&format!("{test}-runtime"), &prog("const(hb == 4)"), want));
    // statements.rs, a_string_literal_is_not_scanned_for_syntax
    cases.push(parse(
        "statements-a-string-literal-is-not-scanned-for-syntax",
        "\
def main():
    rb = StackBuf(1)
    hint_witness(rb[0:1], \"x,y#z]w\")
    p = GEN ** 0
    p[1] = rb[0]
    p[GEN] = GEN ** 0
    return
",
        Expect::Ok,
    ));
}

fn statements_scopes(cases: &mut Vec<Case>) {
    // statements.rs, naming_a_constant_does_not_change_which_heap_cell_it_names
    cases.push(parse(
        "statements-naming-a-constant-does-not-change-which-heap-cell-it-names",
        "\
def main():
    rb = StackBuf(1)
    hint_witness(rb[0:1], \"r\")
    r = rb[0]
    hb = HeapBuf(16)
    hint_witness(hb[0:4], \"vals\")
    K = 3 + 1
    x = hb[(r * r) * K]
    p = GEN ** 0
    p[1] = x
    p[GEN] = GEN ** 0
    return
",
        Expect::Ok,
    ));
    // statements.rs, a_shadowed_stack_buf_is_not_a_capture
    cases.push(parse(
        "statements-a-shadowed-stack-buf-is-not-a-capture",
        "\
def main():
    sa = StackBuf(2)
    sa[0] = GEN
    sa[1] = GEN ** 2
    hb = HeapBuf(8)
    for i in mul_range(1, GEN ** 3):
        if i == GEN:
            sa = StackBuf(2)
            sa[0] = GEN ** 5
            assert sa[0] == GEN ** 5
        else:
            hb[i] = GEN ** 7
    assert sa[0] == GEN
    return
",
        Expect::Ok,
    ));
    // statements.rs, a_folded_branch_keeps_its_bindings
    cases.push(parse(
        "statements-a-folded-branch-keeps-its-bindings",
        "\
def main():
    hb = HeapBuf(64)
    w = HeapBuf(16)
    for i in mul_range(1, GEN ** 3):
        if 1 == 1:
            w = StackBuf(2)
            w[0] = i
            w[1] = i * GEN
        hb[i] = w[1]
    assert hb[1] == GEN
    return
",
        Expect::Ok,
    ));
    // statements.rs, a_parse_error_names_its_source_line
    let name = "statements-a-parse-error-names-its-source-line";
    let src = "\n# a comment\nV = 8\n\n\ndef main():\n    x = 4\n    x != y\n    return\n";
    cases.push(parse(&format!("{name}-statement"), src, Expect::ParseError("line 8:")));
    let konst = "\nN = 1\n\nM = 1 +\n\ndef main():\n    return\n";
    cases.push(parse(&format!("{name}-constant"), konst, Expect::ParseError("line 4:")));
    let block =
        "\n\ndef main():\n    a = StackBuf(2)\n\n    for i in mul_range(1, 10):\n        a[0] = 1\n    return\n";
    cases.push(parse(&format!("{name}-block"), block, Expect::ParseError("line 6:")));
    // statements.rs, an_error_raised_between_frames_still_names_its_line
    let name = "statements-an-error-raised-between-frames-still-names-its-line";
    let indent = "\ndef main():\n    x = 4\n    if x == 4:\n        x = 5\n          x = 6\n    return\n";
    let deco = "\n@inline\nde f(x):\n    return x\n";
    let elif = "\ndef main():\n    x = 4\n    if x == 4:\n        x = 5\n    elif x ~~ 5:\n        x = 6\n    return\n";
    let arms = "\ndef main():\n    x = GEN ** 0\n    v = match(log(x), range(0, 1), lambda j: 5, range(2, 3), lambda j: 6)\n    return\n";
    for (tag, src, want) in [
        ("indent", indent, "line 6:"),
        ("decorator", deco, "line 3:"),
        ("elif", elif, "line 6:"),
        ("arms", arms, "line 4:"),
    ] {
        cases.push(parse(&format!("{name}-{tag}"), src, Expect::ParseError(want)));
    }
    // statements.rs, a_multi_line_placeholder_is_rejected
    let name = "statements-a-multi-line-placeholder-is-rejected";
    let src = "FOO = 1\n\ndef main():\n    return\n";
    for (tag, bad) in [("newline", "1\nz = 9"), ("comment", "1 #")] {
        let want = Expect::ParseError("would reshape the line");
        cases.push(replacements(&format!("{name}-{tag}"), src, &[("FOO", bad)], want));
    }
    // statements.rs, a_lowering_error_names_its_source_line
    cases.push(parse(
        "statements-a-lowering-error-names-its-source-line",
        "\ndef main():\n    hb = HeapBuf(4)\n    hb[GEN] = 7\n\n    p = GEN ** 0\n    p[1] = nope\n    return\n",
        Expect::CompileError("line 7:"),
    ));
}

/// `statements.rs`'s `chained_matches_run_in_order`, lines 1167 to 1174: the matches an `unroll`
/// chains, and the same written out. `vm.rs`'s copy is the same text.
fn chained_matches() -> (String, String) {
    let head = "@inline\ndef add(acc, k: Const):\n    return acc * GEN ** (k + 1)\n\ndef main():\n    xs = StackBuf(3)\n    xs[0] = GEN ** 1\n    xs[1] = GEN ** 3\n    xs[2] = GEN ** 0\n    acc = GEN\n";
    let tail = "    p = 1\n    p[1] = acc\n    p[GEN] = 0\n    return\n";
    let step = |p: usize| format!("acc = match(log(xs[{p}]), range(0, 4), lambda k: add(acc * GEN ** {p}, k))\n");
    let chained = format!(
        "{head}    for p in unroll(0, 3):\n        {}{tail}",
        step(0).replace("[0]", "[p]").replace("** 0", "** p")
    );
    let unchained = format!("{head}    {}    {}    {}{tail}", step(0), step(1), step(2));
    (chained, unchained)
}

fn statements_matches(cases: &mut Vec<Case>) {
    // statements.rs, a_failed_assert_names_its_source_line
    cases.push(parse(
        "statements-a-failed-assert-names-its-source-line",
        "\ndef main():\n    x = GEN ** 3\n\n    assert x == GEN ** 4\n    return\n",
        Expect::Ok,
    ));
    // statements.rs, an_inline_call_does_not_steal_the_call_site_line
    cases.push(parse(
        "statements-an-inline-call-does-not-steal-the-call-site-line",
        "\n@inline\ndef idf(x):\n    y = x * x\n    return y\n\n\ndef main():\n    hb = HeapBuf(4)\n    hb[GEN] = GEN ** 3\n    a = hb[GEN]\n    assert idf(a) == GEN\n    return\n",
        Expect::Ok,
    ));
    // statements.rs, a_mixed_stack_buf_return_cannot_cross_a_match_join
    cases.push(parse(
        "statements-a-mixed-stack-buf-return-cannot-cross-a-match-join",
        "\
@inline
def f(k: Const):
    s = StackBuf(2)
    s[0] = GEN ** 7
    s[1] = GEN ** 9
    return GEN ** k, s

def main():
    x = GEN
    a, b = match(log(x), range(0, 2), lambda i: f(i))
    assert a == a
    assert b == GEN ** 7
    return
",
        Expect::CompileError("multi-cell StackBuf return needs a `let` binding, not a match join"),
    ));
    // statements.rs, chained_matches_run_in_order
    let (chained, unchained) = chained_matches();
    let name = "statements-chained-matches-run-in-order";
    cases.push(parse(&format!("{name}-chained"), &chained, Expect::Ok));
    cases.push(parse(&format!("{name}-unchained"), &unchained, Expect::Ok));
    // statements.rs, unchainable_scrutinees_keep_their_meaning
    let name = "statements-unchainable-scrutinees-keep-their-meaning";
    let add = "@inline\ndef add(acc, k: Const):\n    return acc * GEN ** (k + 1)\n\n";
    let inlined_assert = format!(
        "@inline\ndef chk(a):\n    assert a != GEN ** 3\n    return a\n\n{add}def main():\n    q = 1\n    xs = StackBuf(3)\n    xs[0] = GEN ** 0\n    xs[1] = GEN ** 1\n    xs[2] = q[GEN]\n    acc = GEN\n    for p in unroll(0, 3):\n        acc = match(log(chk(xs[p])), range(0, 4), lambda k: add(acc, k))\n    q[1] = acc\n    return\n"
    );
    let nested_match = format!(
        "@inline\ndef id(k: Const):\n    return GEN ** k\n\n@inline\ndef sel(a):\n    r = match(log(a), range(0, 4), lambda k: id(k))\n    return r\n\n{add}def main():\n    q = 1\n    xs = [GEN ** 0, GEN ** 1]\n    ys = [GEN ** 2, GEN ** 0]\n    acc = GEN\n    for p in unroll(0, 2):\n        acc = match(log(sel(xs[p])), range(0, 4), lambda k: add(acc, k))\n        acc = match(log(ys[p]), range(0, 4), lambda k: add(acc, k))\n    q[1] = acc\n    q[GEN] = 0\n    return\n"
    );
    let rebound = "@inline\ndef step(k: Const):\n    return GEN ** ((k + 1) % 4)\n\ndef main():\n    x = GEN ** 0\n    for p in unroll(0, 3):\n        x = match(log(x), range(0, 4), lambda k: step(k))\n    q = 1\n    q[1] = x\n    q[GEN] = 0\n    return\n".to_string();
    for (tag, src) in [("inlined-assert", inlined_assert), ("nested-match", nested_match), ("rebound", rebound)] {
        cases.push(parse(&format!("{name}-{tag}"), &src, Expect::Ok));
    }
}

/// `transcript_helpers.rs`'s `SRC`. `vm.rs`'s copy is the same text.
const TRANSCRIPT_SRC: &str = r#"
from snark_lib import *

Y = 18446744073709551616
Y2 = 340282366920938463463374607431768211456

@inline
def challenge(c0, c1):
    return c0 + Y2 * c1

@inline
def fs_pack(rate, k: Const, x, tag):
    limbs = StackBuf(3)
    hint_limbs(limbs, x)
    assert_in_k(limbs[0], limbs[1])
    assert_in_k(limbs[2], tag)
    rate[2 * k] = limbs[0] + Y * limbs[1]
    rate[2 * k + 1] = limbs[2] + Y * tag
    assert x == rate[2 * k] + Y2 * limbs[2]
    return

def main():
    seed = StackBuf(13)
    keccak_cells([SEED_0, SEED_1, 0, 0], seed, final=0)
    rate = StackBuf(2)
    fs_pack(rate, 0, X_LIT, 1)
    sp = StackBuf(13)
    keccak(rate[0:2], [0, 0], sp, state=seed)
    first = challenge(sp[0], sp[1])
    nxt = StackBuf(13)
    keccak([0, 0], [0, 0], nxt, state=sp)
    second = challenge(nxt[0], nxt[1])
    p = GEN ** 0
    p[1] = first
    p[GEN] = second
    return
"#;

fn transcript_source_for(src: &str) -> String {
    let seed: [u64; 4] = std::array::from_fn(|i| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1));
    let x = F192::new(5, 6, 7);
    let mut fs = FiatShamirState::new(seed, [0; 4]);
    fs.observe(x);
    let _ = (fs.sample(), fs.sample());
    src.replace("X_LIT", &word_literal(x))
        .replace("SEED_0", &word_literal(F192::new(seed[0], seed[1], 0)))
        .replace("SEED_1", &word_literal(F192::new(seed[2], seed[3], 0)))
}

fn transcript_source() -> String {
    transcript_source_for(TRANSCRIPT_SRC)
}

fn transcript_helpers(cases: &mut Vec<Case>) {
    // transcript_helpers.rs, guest_transcript_step_matches_the_prover_transcript
    cases.push(parse(
        "transcript-helpers-guest-transcript-step-matches-the-prover-transcript",
        &transcript_source(),
        Expect::Ok,
    ));
    for (tag, state) in [("slice", "sp[0:13]"), ("ptr", "sp")] {
        let heap = TRANSCRIPT_SRC
            .replace("    sp = StackBuf(13)\n", "    sp = HeapBuf(13)\n")
            .replace("[0, 0], sp, state=seed)", "[0, 0], sp[0:13], state=seed)")
            .replace("challenge(sp[0], sp[1])", "challenge(sp[1], sp[GEN])")
            .replace("state=sp)", &format!("state={state})"));
        cases.push(parse(
            &format!("transcript-helpers-duplex-step-through-the-heap-{tag}"),
            &transcript_source_for(&heap),
            Expect::Ok,
        ));
    }
}

fn vm_proofs(cases: &mut Vec<Case>) {
    // vm_proofs.rs, `HASHING` (lines 222 to 233), which a_proof_roundtrips_through_bytes and
    // an_unsupported_rate_is_an_error compile.
    cases.push(parse(
        "vm-proofs-hashing",
        "\
def main():
    a = StackBuf(2)
    a[0] = 5
    a[1] = 7
    c = StackBuf(2)
    keccak(a, a, c)
    p = 1
    p[1] = c[0]
    p[GEN] = c[1]
    return
",
        Expect::Ok,
    ));
    // vm_proofs.rs, any_number_of_steps_proves
    for n in [0usize, 1, 3, 512, 513] {
        let mut source = String::from("def main():\n    h0 = StackBuf(2)\n    h0[0] = 5\n    h0[1] = 7\n");
        for i in 0..n {
            source += &format!("    h{} = StackBuf(2)\n    keccak(h{i}, h{i}, h{})\n", i + 1, i + 1);
        }
        source += &format!("    p = 1\n    p[1] = h{n}[0]\n    p[GEN] = h{n}[1]\n    return\n");
        cases.push(parse(&format!("vm-proofs-any-number-of-steps-proves-{n}"), &source, Expect::Ok));
    }
    // vm_proofs.rs, a_tiny_memory_proves
    cases.push(parse("vm-proofs-a-tiny-memory-proves", "def main():\n    return\n", Expect::Ok));
}

fn vm_inline_returns(cases: &mut Vec<Case>) {
    // vm.rs, `runs::inline_returns`
    let call = INLINE_RETURNS_STEP
        .replace("BODY", "acc, x, cur = step(cur, acc)")
        .replace("WORD", "word(acc, x, 1)");
    let in_place = INLINE_RETURNS_STEP
        .replace("BODY", "x = cur[GEN ** 0]\n        acc = acc * x\n        cur = cur * GEN")
        .replace("WORD", "x");
    cases.push(vm("inline-returns-call", &call));
    cases.push(vm("inline-returns-in-place", &in_place));
    let call = inline_returns_constant_arguments("y = w * scale(2, 3)\n    s[0] = prod(w, w)");
    let in_place = inline_returns_constant_arguments("y = w * 6\n    s[0] = w * w");
    cases.push(vm("constant-arguments-call", &call));
    cases.push(vm("constant-arguments-in-place", &in_place));
    // vm.rs, `runs::inlined_calls`: each build's program, which every run of the case shares.
    for (name, main) in INLINE_RETURNS_MAINS {
        for (build, src) in inline_returns_builds(main) {
            cases.push(vm(&format!("inlined-calls-{name}-0-{build}"), &src));
        }
    }
    // vm.rs, `runs::transcript_step`: `transcript-step-wrong` runs the same program.
    cases.push(vm("transcript-step", &transcript_source()));
}

fn vm_range_checks(cases: &mut Vec<Case>) {
    // vm.rs, `runs::range_checks`
    for k in [65536, 65537] {
        let src = format!(
            "def main():\n    x = GEN ** 0\n    assert log x < {k}\n    p = 1\n    p[1] = x\n    p[GEN] = x\n    return\n"
        );
        cases.push(vm(&format!("range-check-complement-{k}"), &src));
    }
    let looped = "def main():\n    for i in mul_range(1, GEN ** 6):\n        assert log i < log GEN ** 6\n    \
                  p = 1\n    p[1] = 5\n    p[GEN] = 7\n    return\n";
    cases.push(vm("range-check-in-loop", looped));
    let past = "def main():\n    x = GEN ** 5\n    assert log x < 268435472\n    return\n";
    cases.push(vm("range-check-bound-past-the-prover", past));
    let hinted = "def main():\n    nb = StackBuf(1)\n    hint_witness(nb[0:1], \"n\")\n    n = nb[0]\n    \
                  assert_gpow(n)\n    x = GEN ** 3\n    assert log x < log n\n    p = 1\n    p[1] = x\n    p[GEN] = x\n    return\n";
    cases.push(vm("range-check-hinted-g-power", hinted));
    // `range-check-runtime-bound-fails` runs the same program.
    let runtime = "def main():\n    nb = StackBuf(1)\n    hint_witness(nb[0:1], \"n\")\n    n = nb[0]\n    \
                   assert log n < 64\n    x = GEN ** 5\n    assert log x < log n\n    assert log 1 < log n\n    \
                   p = 1\n    p[1] = x\n    p[GEN] = n\n    return\n";
    cases.push(vm("range-check-runtime-bound", runtime));
}

fn vm_bit_hints(cases: &mut Vec<Case>) {
    // vm.rs, `runs::bit_hints`: every `log2-ceil-<v>` runs the program of `log2-ceil-1`, and
    // every `log2-ceil-<v>-floor-5` that of `log2-ceil-2-floor-5`.
    let log2 = |floor: u32| {
        format!(
            "def main():\n    bits = HeapBuf(GEN ** 8)\n    hint_witness(bits[0:8], \"bits\")\n    \
             g_mu = hint_log2_ceil(bits, 8, {floor})\n    p = 1\n    p[1] = g_mu\n    p[GEN] = 1\n    return\n"
        )
    };
    cases.push(vm("log2-ceil-1", &log2(0)));
    cases.push(vm("log2-ceil-2-floor-5", &log2(5)));
    const V: u64 = 0b1011_0110;
    let decompose = |decl: &str, idx: &str| {
        format!(
            "def main():\n    bits = {decl}\n    hint_decompose_bits(bits, {V}, 8)\n    acc = 0\n    \
             for i in unroll(0, 8):\n        b = bits[{idx}]\n        bits[{idx}] = b * b\n        acc += b * (2 ** i)\n    \
             assert acc == {V}\n    p = 1\n    p[1] = acc\n    p[GEN] = 1\n    return\n"
        )
    };
    cases.push(vm("decompose-bits-heap", &decompose("HeapBuf(GEN ** 8)", "GEN ** i")));
    cases.push(vm("decompose-bits-stack", &decompose("StackBuf(8)", "i")));
    let sharing = "def main():\n    src = StackBuf(4)\n    hint_witness(src, \"bits\")\n    bits = StackBuf(4)\n    \
                   for i in unroll(0, 4):\n        dup = src[i] * src[i]\n        bits[i] = src[i] * src[i]\n        \
                   assert dup == bits[i]\n    g_mu = hint_log2_ceil(bits, 4, 0)\n    p = 1\n    p[1] = g_mu\n    \
                   p[GEN] = 1\n    return\n";
    cases.push(vm("log2-ceil-stack-run", sharing));
    let probe = "def main():\n    w = StackBuf(1)\n    hint_witness(w, \"v\")\n    out = probe(w[0])\n    p = 1\n    \
                 p[1] = out\n    p[GEN] = 1\n    return\n\ndef probe(v):\n    bits = StackBuf(8)\n    \
                 hint_decompose_bits(bits, v, 8)\n    ptr = addr(bits)\n    acc = 0\n    for i in unroll(0, 8):\n        \
                 b = bits[i]\n        bits[i] = b * b\n        acc += b * (2 ** i)\n    assert acc == v\n    total = 0\n    \
                 for i in unroll(0, 8):\n        total += ptr[GEN ** i] * (2 ** i)\n    assert total == v\n    \
                 for x in mul_range(1, GEN ** 8):\n        chk = ptr[x]\n        assert chk * chk == chk\n    \
                 assert addr(bits) == ptr\n    return total\n";
    cases.push(vm("addr-names-the-frame-run", probe));
    let exponent = "def main():\n    bits = StackBuf(8)\n    hint_decompose_bits_exponent(bits, GEN ** 37, 8)\n    \
                    acc = 0\n    for i in unroll(0, 8):\n        acc += bits[i] * (2 ** i)\n    assert acc == 37\n    \
                    return\n";
    cases.push(vm("decompose-bits-exponent", exponent));
    let windows = "def main():\n    d = StackBuf(5)\n    hint_windows_exponent(d, 4660, 0, 4, 4, 1)\n    \
                   assert d[1] == GEN ** 4\n    assert d[2] == GEN ** 3\n    assert d[3] == GEN ** 2\n    \
                   assert d[4] == GEN ** 1\n    return\n";
    cases.push(vm("windows-exponent", windows));
    let digits = |start: &str| {
        format!(
            "def main():\n    d = StackBuf(4)\n    hint_decompose_digits_exponent(d, GEN ** 4660, 16, 4, 4, {start})\n    \
             x = d[0]\n    y = d[1]\n    p = 1\n    p[1] = x\n    p[GEN] = y\n    return\n"
        )
    };
    cases.push(vm("decompose-digits-exponent", &digits("0")));
    let runtime = digits("GEN ** 4").replace("def main():\n", "def main():\n    s = GEN ** 4\n");
    let runtime = runtime.replace("4, 4, GEN ** 4)", "4, 4, s)");
    cases.push(vm("decompose-digits-exponent-runtime-start", &runtime));
    let limbs = "def main():\n    l = StackBuf(3)\n    v = 340282366920938463463374607431768211456 * 9 + 18446744073709551616 * 7 + 5\n    \
                 hint_limbs(l, v)\n    assert l[0] == 5\n    assert l[1] == 7\n    assert l[2] == 9\n    return\n";
    cases.push(vm("field-limbs", limbs));
}

fn vm_statements(cases: &mut Vec<Case>) {
    // vm.rs, `runs::statements`
    let div = "def main():\n    a = GEN ** 20\n    b = GEN ** 7\n    q = a / b\n    r = 1 / b\n    p = 1\n    \
               p[1] = q * b\n    p[GEN] = r * b\n    return\n";
    cases.push(vm("field-division", div));
    let pack = "@inline\ndef pack64x2(a, b):\n    assert_in_k(a, b)\n    return a + 18446744073709551616 * b\n\n\
                def main():\n    ab = StackBuf(2)\n    hint_witness(ab, \"ab\")\n    packed = pack64x2(ab[0], ab[1])\n    \
                p = 1\n    p[1] = packed\n    p[GEN] = packed\n    return\n";
    cases.push(vm("pack64x2", pack));
    let print = "def main():\n    x = 5\n    y = x * GEN\n    print(y)\n    print(\"the product\", y * y)\n    \
                 b = HeapBuf(2)\n    b[1] = 3\n    print(b[1])\n    p = 1\n    p[1] = y\n    p[GEN] = b[1]\n    return\n";
    cases.push(vm("print", print));
    let ne = "def main():\n    x = GEN ** 5\n    y = GEN ** 7\n    z = x * y\n    assert z != x\n    assert z != y\n    \
              p = 1\n    p[1] = z\n    p[GEN] = x\n    return\n";
    cases.push(vm("assert-not-equal", ne));
    let ne_fails = "def main():\n    ab = StackBuf(2)\n    hint_witness(ab, \"ab\")\n    assert ab[0] != ab[1]\n    \
                    return\n";
    cases.push(vm("assert-not-equal-fails", ne_fails));
    let ne_loop = "def main():\n    c = GEN ** 9\n    for i in mul_range(1, GEN ** 6):\n        assert i != c\n    \
                   p = 1\n    p[1] = 5\n    p[GEN] = 7\n    return\n";
    cases.push(vm("assert-not-equal-in-loop", ne_loop));
    let failed = "\ndef main():\n    x = GEN ** 3\n\n    assert x == GEN ** 4\n    return\n";
    cases.push(vm("a-failed-assert", failed));
    let inline = "\n@inline\ndef idf(x):\n    y = x * x\n    return y\n\n\ndef main():\n    hb = HeapBuf(4)\n    \
                  hb[GEN] = GEN ** 3\n    a = hb[GEN]\n    assert idf(a) == GEN\n    return\n";
    cases.push(vm("a-failed-assert-in-an-inline-call", inline));
    let shadowed = "def main():\n    sa = StackBuf(2)\n    sa[0] = GEN\n    sa[1] = GEN ** 2\n    hb = HeapBuf(8)\n    \
                    for i in mul_range(1, GEN ** 3):\n        if i == GEN:\n            sa = StackBuf(2)\n            \
                    sa[0] = GEN ** 5\n            assert sa[0] == GEN ** 5\n        else:\n            hb[i] = GEN ** 7\n    \
                    assert sa[0] == GEN\n    return\n";
    cases.push(vm("a-shadowed-stack-buf", shadowed));
    let folded = "def main():\n    hb = HeapBuf(64)\n    w = HeapBuf(16)\n    for i in mul_range(1, GEN ** 3):\n        \
                  if 1 == 1:\n            w = StackBuf(2)\n            w[0] = i\n            w[1] = i * GEN\n        \
                  hb[i] = w[1]\n    assert hb[1] == GEN\n    return\n";
    cases.push(vm("a-folded-branch", folded));
    // `chained-matches-wrong` runs the program of `chained-matches`.
    let (chained, unchained) = chained_matches();
    cases.push(vm("chained-matches", &chained));
    cases.push(vm("unchained-matches", &unchained));
}
