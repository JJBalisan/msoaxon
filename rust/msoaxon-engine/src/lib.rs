//! msoaxon's models as a Rust crate with no Python in it (#28, D4a).
//!
//! [`core`] is the 45-compartment right-hand side, [`two`] the
//! two-compartment one, and [`integrate`] the BDF integrator (diffsol) that
//! runs either. The PyO3 binding is the `msoaxon-core` crate in `rust/`;
//! nothing here depends on pyo3 (CI checks `cargo tree -p msoaxon-engine`).

pub mod consts;
pub mod core;
pub mod half_width;
pub mod initiation;
pub mod integrate;
pub mod quiet;
pub mod searches;
pub mod segments;
pub mod spline;
pub mod two;
pub mod two_gate_h;
mod vexp;
