//! The run's segment rules (#28, PR 4): where the integrator restarts, when
//! the input stops driving the cell, and whether the stretch before the
//! first restart is stimulus-free. Each is `msoaxon/_solve.py`'s function of
//! the same name, and agrees with it exactly (P5: `tests/test_segments.py`
//! runs both on the same arguments).
//!
//! The stimulus is its Python name ("step", "ramp", ..., "Events"); the
//! whole-run driver (PR 5) is the first Rust caller.

use crate::consts::{EPSG_TAIL, RAMP_RISE};
use crate::integrate::room;

/// Python's `max(a, b)`: `a` unless `b > a`, so a tie or a NaN `b` keeps `a`.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python's `min(a, b)`: `a` unless `b < a`, so a tie or a NaN `b` keeps `a`.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `_solve.breakpoints`: the times strictly inside (0, t_end) where the
/// stimulus switches on or off, sorted, each once.
///
/// `start`, `stop` and `onsets` (every onset of "Events"); "ramp" and
/// "ramp2" add `RAMP_RISE` and `stop + RAMP_RISE`.
///
/// # Errors
///
/// `integrate::no_memory`'s text when the onsets' copy does not fit (#435).
pub fn breakpoints(
    stim: &str,
    start: f64,
    stop: f64,
    t_end: f64,
    onsets: &[f64],
) -> Result<Vec<f64>, String> {
    // room for all of them at once: nothing below grows it
    let mut pts = room(onsets.len().saturating_add(4))?;
    pts.extend([start, stop]);
    pts.extend_from_slice(onsets);
    if matches!(stim, "ramp" | "ramp2") {
        pts.extend([RAMP_RISE, stop + RAMP_RISE]);
    }
    pts.retain(|&p| 0.0 < p && p < t_end);
    // in place: equal floats under `total_cmp` are the same bits, so the
    // order is the stable sort's, without its buffer
    pts.sort_unstable_by(f64::total_cmp);
    // a set in Python: 0.0 and -0.0 are one point, but 0.0 is never kept
    pts.dedup();
    Ok(pts)
}

/// `_solve.input_end`: the time after which the stimulus no longer drives
/// the cell, `t_end` for one that never ends.
///
/// EPSGs end `EPSG_TAIL` of their slower time constant after their last
/// onset; "Events" `EPSG_TAIL` of the slowest decay after `max(start,
/// stop)`, or at `t_end` without `ev_decay`; step, ramp, sine and the
/// synaptic inputs at `max(start, stop)`.
///
/// # Errors
///
/// An empty `ev_decay` (numpy's `max` of an empty array raises).
pub fn input_end(
    stim: &str,
    start: f64,
    stop: f64,
    t_end: f64,
    epsg_tau: (f64, f64),
    ev_decay: Option<&[f64]>,
) -> Result<f64, String> {
    Ok(match stim {
        "Events" => match ev_decay {
            None => t_end,
            Some([]) => return Err("ev_decay is empty".into()),
            // np.max: NaN wins
            Some(d) => {
                let slowest = d.iter().copied().fold(f64::NEG_INFINITY, |m, x| {
                    if x.is_nan() || m.is_nan() {
                        f64::NAN
                    } else {
                        m.max(x)
                    }
                });
                py_max(start, stop) + EPSG_TAIL * slowest
            }
        },
        "EPSG" => start + EPSG_TAIL * py_max(epsg_tau.0, epsg_tau.1),
        "EPSGpair" | "EPSGbilateral" => {
            py_max(start, stop) + EPSG_TAIL * py_max(epsg_tau.0, epsg_tau.1)
        }
        "step" | "ramp" | "sine" | "Synaptic" | "SynapticPair" => py_max(start, stop),
        _ => t_end,
    })
}

/// `_solve.pre_stimulus_is_quiet`: no stimulus acts before the first
/// breakpoint, so the solution up to it can be shared between runs.
pub fn pre_stimulus_is_quiet(cuts: &[f64], start: f64, stop: f64) -> bool {
    cuts.first().is_some_and(|&c| c <= py_min(start, stop))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breakpoints_are_a_sorted_set_inside_the_run() {
        assert_eq!(breakpoints("step", 5.0, 5.0, 20.0, &[]).unwrap(), vec![5.0]);
        assert_eq!(
            breakpoints("step", 7.0, 5.0, 20.0, &[]).unwrap(),
            vec![5.0, 7.0]
        );
        assert_eq!(
            breakpoints("step", 0.0, 20.0, 20.0, &[]).unwrap(),
            Vec::<f64>::new()
        );
        assert_eq!(
            breakpoints("ramp", 2.0, 4.0, 20.0, &[]).unwrap(),
            vec![2.0, 4.0, 5.0, 9.0]
        );
        assert_eq!(
            breakpoints("ramp2", 2.0, 4.0, 9.0, &[]).unwrap(),
            vec![2.0, 4.0, 5.0]
        );
        assert_eq!(
            breakpoints("Events", 5.0, 12.5, 20.0, &[7.0, 5.0, 12.5]).unwrap(),
            vec![5.0, 7.0, 12.5]
        );
    }

    #[test]
    fn input_end_per_stimulus() {
        let tau = (0.1, 0.3);
        let end = |s, a, b| input_end(s, a, b, 50.0, tau, None).unwrap();
        assert_eq!(end("EPSG", 5.0, 8.0), 5.0 + 20.0 * 0.3);
        assert_eq!(end("EPSGpair", 9.0, 4.0), 9.0 + 20.0 * 0.3);
        assert_eq!(end("step", 9.0, 4.0), 9.0);
        assert_eq!(end("ramp2", 5.0, 8.0), 50.0);
        assert_eq!(end("Events", 5.0, 8.0), 50.0);
        let ev = input_end("Events", 5.0, 8.0, 50.0, tau, Some(&[0.2, 0.5, 0.1]));
        assert_eq!(ev.unwrap(), 8.0 + 20.0 * 0.5);
        assert!(input_end("Events", 5.0, 8.0, 50.0, tau, Some(&[])).is_err());
    }

    #[test]
    fn the_quiet_prefix_ends_at_or_before_the_stimulus() {
        assert!(pre_stimulus_is_quiet(&[5.0, 10.0], 5.0, 10.0));
        assert!(!pre_stimulus_is_quiet(&[5.0], 9.0, 4.0));
        assert!(!pre_stimulus_is_quiet(&[], 5.0, 10.0));
    }
}
