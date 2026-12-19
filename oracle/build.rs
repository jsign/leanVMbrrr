//! The overlays of upstream's `lean_vm_core` (for `vm` and `prove`) and `aggregation` (for
//! `workloads`).
//!
//! `vm` and `prove` need `lean_vm_core`'s private witness build (`cpu::build`, `cpu::Witness`, the
//! trace an `Execution` keeps), and `workloads` intercepts `aggregation`'s `dispatch::TieredProver`
//! calls to record the witness streams and public inputs it proves. Each crate's sources are copied
//! unchanged into `OUT_DIR`, `lib.rs` becomes `mod.rs`, and `crate::` paths point at the module.
//! Nothing under `.upstream/` is written.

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
    println!("cargo::rustc-check-cfg=cfg(leanvm_tier)");
    println!("cargo:rerun-if-changed=build.rs");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let upstream = manifest
        .join("../.upstream/leanVM")
        .canonicalize()
        .expect("the upstream checkout");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    // 1. `lean_vm_core` overlay -> `OUT_DIR/vm_core.rs`.
    let vm_src = upstream.join("crates/prover/lean_vm_core/src");
    let vm_copy = out_dir.join("vm_core");
    let _ = std::fs::remove_dir_all(&vm_copy);
    copy_dir(&vm_src, &vm_copy);
    std::fs::rename(vm_copy.join("lib.rs"), vm_copy.join("mod.rs")).unwrap();
    let mut files = Vec::new();
    rust_files(&vm_copy, &mut files);
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        let text = text.replace("crate::", "crate::vm_core::");
        let text = if file.ends_with("cpu/mod.rs") {
            text.replace("mod execute;", "pub(crate) mod execute;")
        } else {
            text
        };
        std::fs::write(&file, text).unwrap();
    }
    let declaration = format!(
        "#[path = {:?}]\n#[allow(dead_code, unused_imports, unused_macros, clippy::all)]\npub mod vm_core;\n",
        vm_copy.join("mod.rs").display().to_string()
    );
    std::fs::write(out_dir.join("vm_core.rs"), declaration).unwrap();

    // 2. `aggregation` overlay -> `OUT_DIR/agg_overlay.rs`.
    let agg_src = upstream.join("crates/aggregation/src");
    let agg_copy = out_dir.join("agg_overlay");
    let _ = std::fs::remove_dir_all(&agg_copy);
    copy_dir(&agg_src, &agg_copy.join("src"));
    copy_dir(&upstream.join("guests"), &agg_copy.join("guests"));
    // Point `guest.rs` at the copied guest beside `src/`.
    let guest_rs = agg_copy.join("src/guest.rs");
    let guest_text = std::fs::read_to_string(&guest_rs).unwrap();
    let from = r#"include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../guests/lean_ethereum.py"))"#;
    assert!(guest_text.contains(from), "guest.rs includes lean_ethereum.py from repo root");
    std::fs::write(&guest_rs, guest_text.replace(from, r#"include_str!("../guests/lean_ethereum.py")"#)).unwrap();
    // Enable `signers_cache` in the overlay without needing the crate feature on `oracle`.
    let agg_root = agg_copy.join("src/mod.rs");
    std::fs::rename(agg_copy.join("src/lib.rs"), &agg_root).unwrap();
    let root_text = std::fs::read_to_string(&agg_root).unwrap();
    std::fs::write(
        &agg_root,
        root_text.replace("#[cfg(any(test, feature = \"signers-cache\"))]\npub mod signers_cache;", "pub mod signers_cache;"),
    )
    .unwrap();
    let mut agg_files = Vec::new();
    rust_files(&agg_copy.join("src"), &mut agg_files);
    for file in agg_files {
        let text = std::fs::read_to_string(&file).unwrap();
        let text = text
            .replace("crate::", "crate::agg_overlay::")
            .replace("use dispatch::", "use crate::dispatch::");
        std::fs::write(&file, text).unwrap();
    }
    let agg_decl = format!(
        "#[path = {:?}]\n#[allow(dead_code, unused_imports, unused_macros, clippy::all)]\npub mod agg_overlay;\n",
        agg_root.display().to_string()
    );
    std::fs::write(out_dir.join("agg_overlay.rs"), agg_decl).unwrap();
}
