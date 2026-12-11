//! Locates the system libopenblas and links it into test and bin targets only.
//!
//! Search order:
//!   1. `OPENBLAS_LIB_DIR` (a directory containing libopenblas.so)
//!   2. `pkg-config --libs openblas` (honours PKG_CONFIG_PATH)
//!   3. standard library paths (distro, /opt/OpenBLAS, ~/.local/lib)
//!
//! The library target never gets `-lopenblas`: link args are emitted with
//! `rustc-link-arg-tests` / `rustc-link-arg-bins`, so the published crate stays
//! dependency-free.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=OPENBLAS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");

    let dir = find_openblas().unwrap_or_else(|| {
        panic!(
            "libopenblas not found. Install it (e.g. libopenblas-dev), set PKG_CONFIG_PATH, \
             or set OPENBLAS_LIB_DIR to the directory holding libopenblas.so"
        )
    });
    let lib = dir.join("libopenblas.so");
    let real = lib.canonicalize().unwrap_or(lib);
    let real_dir = real.parent().map(Path::to_path_buf).unwrap_or(dir);

    for kind in ["tests", "bins"] {
        println!("cargo:rustc-link-arg-{kind}=-L{}", real_dir.display());
        println!("cargo:rustc-link-arg-{kind}=-Wl,-rpath,{}", real_dir.display());
        println!("cargo:rustc-link-arg-{kind}=-lopenblas");
    }
    // Lets the bench print exactly which shared object it was linked against.
    println!("cargo:rustc-env=BISMUTH_OPENBLAS_LIB={}", real.display());
}

fn has_lib(dir: &Path) -> bool {
    dir.join("libopenblas.so").exists()
}

fn find_openblas() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("OPENBLAS_LIB_DIR") {
        let d = PathBuf::from(d);
        if has_lib(&d) {
            return Some(d);
        }
        panic!("OPENBLAS_LIB_DIR={} has no libopenblas.so", d.display());
    }

    if let Ok(out) = Command::new("pkg-config").args(["--libs", "openblas"]).output() {
        if out.status.success() {
            let libs = String::from_utf8_lossy(&out.stdout);
            for tok in libs.split_whitespace() {
                if let Some(d) = tok.strip_prefix("-L") {
                    let d = PathBuf::from(d);
                    if has_lib(&d) {
                        return Some(d);
                    }
                }
            }
        }
    }

    let mut dirs: Vec<PathBuf> = [
        "/usr/lib/x86_64-linux-gnu/openblas-pthread",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu/openblas-pthread",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/lib",
        "/opt/OpenBLAS/lib",
    ]
    .iter()
    .map(PathBuf::from)
    .collect();
    if let Ok(home) = std::env::var("HOME") {
        dirs.push(Path::new(&home).join(".local/lib"));
    }
    dirs.into_iter().find(|d| has_lib(d))
}
