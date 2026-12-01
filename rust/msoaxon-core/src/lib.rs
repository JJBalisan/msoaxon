//! msoaxon's models as a Rust crate with no Python in it (#28).
//!
//! Skeleton only. PR 1 of `docs/design/rust-port.md` moves `core.rs`,
//! `two.rs` and `integrate.rs` here; until then [`run`] is a stub that
//! reports [`NotPorted`] for every case, so the parity harness
//! (`tests/test_parity.py`) fails as expected.

use std::fmt;

/// What the parity harness samples from one run: the time reached and the
/// soma and axon voltages [mV] at the golden sample times [ms].
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    /// Last time the run reached [ms]; must equal `t_end` exactly.
    pub t_last: f64,
    /// Soma voltage [mV] at each sample time.
    pub soma: Vec<f64>,
    /// Compared axon compartment's voltage [mV] at each sample time.
    pub axon: Vec<f64>,
}

impl Trace {
    /// The trace as JSON with the keys `tests/test_golden.py` writes.
    pub fn to_json(&self) -> String {
        let list = |v: &[f64]| {
            let items: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
            format!("[{}]", items.join(", "))
        };
        format!(
            "{{\"t_last\": {:?}, \"soma\": {}, \"axon\": {}}}",
            self.t_last,
            list(&self.soma),
            list(&self.axon)
        )
    }
}

/// The case has no Rust path yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotPorted {
    /// Golden case name, e.g. `multi/EPSG`.
    pub case: String,
}

impl fmt::Display for NotPorted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: not ported yet", self.case)
    }
}

impl std::error::Error for NotPorted {}

/// Run one golden case by name. Stub: always [`NotPorted`].
pub fn run(case: &str) -> Result<Trace, NotPorted> {
    Err(NotPorted {
        case: case.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_reports_not_ported() {
        let err = run("multi/EPSG").unwrap_err();
        assert_eq!(err.to_string(), "multi/EPSG: not ported yet");
    }

    #[test]
    fn trace_json_round_trips_floats() {
        let t = Trace {
            t_last: 20.0,
            soma: vec![-67.96069717352341, 0.1],
            axon: vec![],
        };
        assert_eq!(
            t.to_json(),
            "{\"t_last\": 20.0, \"soma\": [-67.96069717352341, 0.1], \"axon\": []}"
        );
    }
}
