//! The overlay of upstream's `stable_lean_vm_core`, for the `vm` exporter.
//!
//! The exporter needs the crate's private witness build (`cpu::build`, `cpu::Witness`, the trace an
//! `Execution` keeps), so it compiles the crate from its own sources as a module of its own, the way
//! upstream's `formal/lean_vm/scripts/guest-export` compiles `aggregation`: the sources are copied
//! unchanged into `OUT_DIR`, `lib.rs` becomes the module's `mod.rs`, and `crate::` paths point at the
//! module. In the exporter's crate every `pub(crate)` item of the copy is visible. Nothing under
//! `.upstream/` is written.
//!
//! `OUT_DIR/vm_core.rs` declares the module, for `include!`. The other exporters do not include it.

use std::path::{Path, PathBuf};

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
            std::fs::copy(&path, to.join(entry.file_name())).unwrap();
        } else if path.is_dir() {
            copy_dir(&path, &to.join(entry.file_name()));
        }
    }
}

/// Every `.rs` file under `dir`.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let source = manifest.join("../.upstream/leanVM/crates/stable_prover/lean_vm_core/src");
    let source = source
        .canonicalize()
        .unwrap_or_else(|e| panic!("the upstream checkout's lean_vm_core {}: {e}", source.display()));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let copy = out_dir.join("vm_core");
    // A fresh copy: a file upstream moved or removed must not linger from an earlier pin.
    let _ = std::fs::remove_dir_all(&copy);
    copy_dir(&source, &copy);
    std::fs::rename(copy.join("lib.rs"), copy.join("mod.rs")).unwrap();
    let mut files = Vec::new();
    rust_files(&copy, &mut files);
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        std::fs::write(&file, text.replace("crate::", "crate::vm_core::")).unwrap();
    }
    let declaration = format!(
        "#[path = {:?}]\n#[allow(dead_code, unused_imports, unused_macros, clippy::all)]\npub mod vm_core;\n",
        copy.join("mod.rs").display().to_string()
    );
    std::fs::write(out_dir.join("vm_core.rs"), declaration).unwrap();
}
