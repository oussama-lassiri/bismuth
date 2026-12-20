//! Optional orchestration over the standalone numerical library.
#![deny(unsafe_op_in_unsafe_fn)]
pub use numerics::*;
#[path = "../src/supervisor/mod.rs"]
pub mod supervisor;
