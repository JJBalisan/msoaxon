//! msoaxon's models as a Rust crate with no Python in it (#28, D4a).
//!
//! [`core`] is the 45-compartment right-hand side, [`two`] the
//! two-compartment one, and [`integrate`] the BDF integrator (diffsol) that
//! runs either. The PyO3 binding is the `msoaxon-core` crate in `rust/`;
//! nothing here depends on pyo3 (CI checks `cargo tree -p msoaxon-engine`).

// the gates of channel files (#615): private, but for the one function
// that the tests against Python call through the binding
#[doc(hidden)]
pub mod channel;
pub mod consts;
pub mod core;
// the general cell (#616 to #618): Python builds one, but it is no public
// interface yet
#[doc(hidden)]
pub mod general;
pub mod half_width;
pub mod initiation;
pub mod integrate;
pub mod quiet;
pub mod searches;
pub mod segments;
pub mod spline;
pub mod two;
pub mod two_gate_h;
