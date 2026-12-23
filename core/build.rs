//! Lets the C library call its own functions, whatever else the process has loaded. Without this, the `dgesv_` that
//! `LAPACKE_dgesv` calls is that of the BLAS loaded first, and one with integers of another size returns garbage.
//! Only `xerbla_` stays open: a program may bring its own, as with any BLAS.
use std::env::var;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if var("CARGO_FEATURE_CAPI").is_err() || var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") { return }
    let list = format!("{}/open.list", var("OUT_DIR").unwrap());
    std::fs::write(&list, "{ xerbla_; };\n").unwrap();
    println!("cargo:rustc-link-arg-cdylib=-Xlinker");
    println!("cargo:rustc-link-arg-cdylib=--dynamic-list={list}");
}
