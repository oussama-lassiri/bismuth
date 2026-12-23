//! Products with symmetric and Hermitian matrices, and updates of them, in dense, packed and band storage.
use super::*;
use super::triangle::{Shape, Triangle};
use super::super::{f_flag, uplo};

mod mv;
mod rank;
