//! Placeholder seam for the parity harness: `parity-port <case>` prints the
//! case's trace as JSON, or exits 3 when the case is not ported.
//!
//! The plan calls the port through the PyO3 front end; this binary stands in
//! for that until `msoaxon-py` exists (PR 1), and goes when it does.

use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(case) = std::env::args().nth(1) else {
        eprintln!("usage: parity-port <golden case name>");
        return ExitCode::from(2);
    };
    match msoaxon_core::run(&case) {
        Ok(trace) => {
            println!("{}", trace.to_json());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(3)
        }
    }
}
