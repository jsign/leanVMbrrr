//! The formats every exporter of compiled programs writes: `program.bin`, `streams.bin` and
//! `public_input.bin`, which `src/bin/vm.rs`'s header documents, and the little-endian writers
//! behind them. `vm` and `workloads` include this file as a module.

#![allow(dead_code)]

use isa::{BitsDest, CompiledProgram, DerefMode, Op, OutCells, RHint};
use stable_primitives::field::F128;

pub fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend(value.to_le_bytes());
}

pub fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend(value.to_le_bytes());
}

pub fn put_e(out: &mut Vec<u8>, value: F128) {
    put_u64(out, value.c0);
    put_u64(out, value.c1);
}

pub fn put_string(out: &mut Vec<u8>, text: &str) {
    put_u32(out, u32::try_from(text.len()).unwrap());
    out.extend(text.as_bytes());
}

pub fn intern(names: &mut Vec<String>, name: &str) -> u32 {
    let index = names.iter().position(|n| n == name).unwrap_or_else(|| {
        names.push(name.to_string());
        names.len() - 1
    });
    u32::try_from(index).unwrap()
}

pub fn op_record(op: &Op) -> [u32; 12] {
    let mut r = [0u32; 12];
    let flag = u32::from;
    let words: Vec<u32> = match *op {
        Op::Xor { a, b, c } => vec![0, a, b, c],
        Op::Mul { a, b, c } => vec![1, a, b, c],
        Op::Set { o, k } => {
            let half = |w: u64| [w as u32, (w >> 32) as u32];
            let [c0l, c0h] = half(k.c0);
            let [c1l, c1h] = half(k.c1);
            vec![2, o, c0l, c0h, c1l, c1h]
        }
        Op::Deref { o1, o2, o3, mode } => {
            let mode = match mode {
                DerefMode::Cell => 0,
                DerefMode::Pc => 1,
                DerefMode::Fp => 2,
            };
            vec![3, o1, o2, o3, mode]
        }
        Op::Jump { oc, od, of } => vec![4, oc, od, of],
        Op::Keccak {
            m,
            tail,
            b8,
            cap,
            out,
            in_odd,
            out_odd,
            out_cells,
        } => {
            let cells = match out_cells {
                OutCells::One => 0,
                OutCells::Two => 1,
                OutCells::All => 2,
            };
            vec![5, m[0], m[1], m[2], m[3], tail, b8, cap, out, flag(in_odd), flag(out_odd), cells]
        }
    };
    r[..words.len()].copy_from_slice(&words);
    r
}

pub fn bits_dest(dest: BitsDest) -> [u32; 2] {
    match dest {
        BitsDest::Stack(offset) => [0, offset],
        BitsDest::Heap(offset) => [1, offset],
    }
}

pub fn hint_record(pc: u32, hint: &RHint, names: &mut Vec<String>, sizes: &mut Vec<u32>) -> [u32; 12] {
    let mut r = [0u32; 12];
    let words: Vec<u32> = match hint {
        RHint::FrameAddress { offset } => vec![0, *offset],
        RHint::AllocFrames {
            ptr,
            size,
            end,
            start_inverse,
            tail,
        } => vec![
            1,
            *ptr,
            *size,
            *end,
            start_inverse.0 as u32,
            (start_inverse.0 >> 32) as u32,
            *tail,
        ],
        RHint::Alloc { ptr, size } => vec![2, *ptr, *size],
        RHint::AllocDyn { ptr, size } => vec![3, *ptr, *size],
        RHint::AllocArm { ptr, sel, sizes: arms } => {
            let first = u32::try_from(sizes.len()).unwrap();
            sizes.extend(arms);
            vec![4, *ptr, *sel, u32::try_from(arms.len()).unwrap(), first]
        }
        RHint::CellAddress { ptr, cell } => vec![5, *ptr, *cell],
        RHint::WitnessStack { name, base, len } => vec![6, intern(names, name), *base, *len],
        RHint::WitnessHeap { name, ptr, lo, len } => vec![7, intern(names, name), *ptr, *lo, *len],
        RHint::Log2Ceil {
            bits,
            dst,
            nbits,
            floor,
        } => {
            let [kind, offset] = bits_dest(*bits);
            vec![8, kind, offset, *dst, *nbits, *floor]
        }
        RHint::BitDecompose { value, bits, nbits } => {
            let [kind, offset] = bits_dest(*bits);
            vec![9, *value, kind, offset, *nbits]
        }
        RHint::BitDecomposeExp { value, bits, nbits } => {
            let [kind, offset] = bits_dest(*bits);
            vec![10, *value, kind, offset, *nbits]
        }
        RHint::DigitDecomposeExp {
            value,
            dst,
            nbits,
            ndigits,
            digit_bits,
            start,
            start_cell,
        } => {
            let [kind, offset] = bits_dest(*dst);
            let (given, cell) = start_cell.map_or((0, 0), |c| (1, c));
            vec![11, *value, kind, offset, *nbits, *ndigits, *digit_bits, *start, given, cell]
        }
        RHint::WindowsExp {
            value,
            dest,
            at,
            start,
            width,
            count,
        } => {
            let [kind, offset] = bits_dest(*dest);
            vec![12, *value, kind, offset, *at, *start, *width, *count]
        }
        RHint::FieldLimbs { value, base, len } => vec![13, *value, *base, *len],
        RHint::Inverse { value, dst } => vec![14, *value, *dst],
        RHint::Print { label, cell } => vec![15, intern(names, label), *cell],
    };
    r[0] = pc;
    r[1..1 + words.len()].copy_from_slice(&words);
    r
}

pub fn program_bytes(program: &CompiledProgram) -> Vec<u8> {
    let mut names = Vec::new();
    let mut pcs: Vec<u32> = program.hints.keys().copied().collect();
    pcs.sort_unstable();
    let mut hints = Vec::new();
    let mut sizes = Vec::new();
    for pc in pcs {
        for hint in &program.hints[&pc] {
            hints.push(hint_record(pc, hint, &mut names, &mut sizes));
        }
    }
    let mut out = Vec::new();
    put_u32(&mut out, u32::try_from(program.prog.len()).unwrap());
    put_u32(&mut out, program.main_frame);
    put_u32(&mut out, u32::try_from(hints.len()).unwrap());
    put_u32(&mut out, u32::try_from(names.len()).unwrap());
    for name in &names {
        put_string(&mut out, name);
    }
    for op in &program.prog {
        op_record(op).iter().for_each(|&w| put_u32(&mut out, w));
    }
    for hint in &hints {
        hint.iter().for_each(|&w| put_u32(&mut out, w));
    }
    put_u32(&mut out, u32::try_from(sizes.len()).unwrap());
    sizes.iter().for_each(|&size| put_u32(&mut out, size));
    out
}

pub fn streams_bytes(witness: &[(String, Vec<Vec<F128>>)]) -> Vec<u8> {
    let mut out = Vec::new();
    put_u32(&mut out, u32::try_from(witness.len()).unwrap());
    for (name, entries) in witness {
        put_string(&mut out, name);
        put_u32(&mut out, u32::try_from(entries.len()).unwrap());
        for entry in entries {
            put_u32(&mut out, u32::try_from(entry.len()).unwrap());
            entry.iter().for_each(|&v| put_e(&mut out, v));
        }
    }
    out
}

pub fn public_input_bytes(public_input: &[F128; 2]) -> Vec<u8> {
    let mut out = Vec::new();
    public_input.iter().for_each(|&v| put_e(&mut out, v));
    out
}

