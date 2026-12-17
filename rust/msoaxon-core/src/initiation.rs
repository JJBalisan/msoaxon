//! `initiation.find_spikes`: where each spike of a finished run starts
//! (#28 port, PR 14a). The criterion is the Python module's docstring; this
//! repeats its arithmetic operation for operation, so the times are
//! Python's to the bit.

use crate::consts::{LAG, PAD, PEAK_FRAC, REACH};
use crate::spline::Spline;

/// One spike: the 0-indexed initiation site, its time of steepest rise
/// [ms], and every compartment's time of steepest rise.
#[derive(Debug, Clone, PartialEq)]
pub struct Spike {
    pub compartment: usize,
    pub time: f64,
    pub times: Vec<f64>,
}

/// Which compartments take part (0-indexed): those eligible as the site,
/// the one spikes are found on, and the soma, if the morphology has one.
pub struct Sites<'a> {
    pub eligible: &'a [usize],
    pub reference: usize,
    pub soma: Option<usize>,
}

/// `_crossings`: the times `v` rises through `level`, linearly
/// interpolated.
fn crossings(t: &[f64], v: &[f64], level: f64) -> Vec<f64> {
    (0..t.len().saturating_sub(1))
        .filter(|&i| v[i] < level && v[i + 1] >= level)
        .map(|i| {
            let frac = (level - v[i]) / (v[i + 1] - v[i]);
            t[i] + frac * (t[i + 1] - t[i])
        })
        .collect()
}

/// The samples of `t` in [lo, hi], as an index range (t is increasing).
fn window(t: &[f64], lo: f64, hi: f64) -> std::ops::Range<usize> {
    let a = t.partition_point(|&s| s < lo);
    let b = t.partition_point(|&s| s <= hi);
    a..b.max(a)
}

/// `_steepest`: the time and slope of a steep rise of v(t) in [lo, hi], read
/// from the spline through the samples there and `PAD` on each side.
fn steepest(t: &[f64], v: &[f64], lo: f64, hi: f64, last: bool) -> Result<(f64, f64), String> {
    let w = window(t, lo, hi);
    let w = w.start.saturating_sub(PAD)..(w.end + PAD).min(t.len());
    let (t, v) = (&t[w.clone()], &v[w]);
    let spline = Spline::not_a_knot(t, v)?;
    let bend: Vec<f64> = t.iter().map(|&s| spline.eval(s, 2)).collect();
    let mut at: Vec<f64> = (0..t.len() - 1)
        .filter(|&k| bend[k] > 0.0 && bend[k + 1] <= 0.0)
        .map(|k| t[k] + bend[k] / (bend[k] - bend[k + 1]) * (t[k + 1] - t[k]))
        .filter(|&s| s >= lo && s <= hi)
        .collect();
    if !last {
        at.insert(0, lo.max(t[0]));
        at.push(hi.min(t[t.len() - 1]));
    }
    let peaks: Vec<(f64, f64)> = at.iter().map(|&s| (s, spline.eval(s, 1))).collect();
    // np.argmax: the first maximum
    let top = peaks
        .iter()
        .copied()
        .reduce(|a, p| if p.1 > a.1 { p } else { a });
    Ok(match top {
        Some(top) if !last => top,
        Some(top) if top.1 > 0.0 => *peaks
            .iter()
            .rev()
            .find(|p| p.1 >= PEAK_FRAC * top.1)
            .expect("the top qualifies"),
        _ => (f64::NAN, f64::NEG_INFINITY),
    })
}

/// `find_spikes` on a run: `t` its times and `v` its voltages, one
/// `Vec` per compartment, both with the solver's repeated times already
/// dropped; `rise` and `lead` as the Python arguments.
///
/// # Errors
///
/// A voltage that is not finite.
pub fn find_spikes(
    t: &[f64],
    v: &[Vec<f64>],
    sites: &Sites,
    rise: f64,
    lead: f64,
) -> Result<Vec<Spike>, String> {
    let reference = &v[sites.reference];
    let onsets = crossings(t, reference, reference[0] + rise);
    let Some(&end) = t.last() else {
        return Ok(Vec::new());
    };
    let mut edges = vec![t[0]];
    edges.extend(onsets.windows(2).map(|w| (w[0] + w[1]) / 2.0));
    edges.push(end);
    let mut spikes = Vec::new();
    for (j, &onset) in onsets.iter().enumerate() {
        let lo = edges[j].max(onset - REACH);
        let hi = edges[j + 1].min(onset + REACH);
        if window(t, lo, hi).len() < 3 {
            continue;
        }
        let t_ref = steepest(t, reference, lo, hi, false)?.0;
        let (start, end) = (lo.max(t_ref - lead), hi.min(t_ref + LAG));
        if window(t, start, end).len() < 3 {
            continue;
        }
        let found: Vec<(f64, f64)> = v
            .iter()
            .map(|c| steepest(t, c, start, end, true))
            .collect::<Result<_, _>>()?;
        let floor = match sites.soma {
            Some(s) => steepest(t, &v[s], lo, hi, false)?.1,
            None => f64::NEG_INFINITY,
        };
        // np.argmin over the firing sites: the first of the earliest
        let first = sites
            .eligible
            .iter()
            .copied()
            .filter(|&c| found[c].1 > floor)
            .reduce(|a, c| if found[c].0 < found[a].0 { c } else { a });
        if let Some(c) = first {
            spikes.push(Spike {
                compartment: c,
                time: found[c].0,
                times: found.iter().map(|f| f.0).collect(),
            });
        }
    }
    Ok(spikes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossings_interpolate_upward_only() {
        let t = [0.0, 1.0, 2.0, 3.0];
        let v = [0.0, 10.0, 0.0, 10.0];
        assert_eq!(crossings(&t, &v, 5.0), vec![0.5, 2.5]);
    }

    /// `steepest` over the whole trace.
    fn whole(v: &[f64], last: bool) -> (f64, f64) {
        let t: Vec<f64> = (0..v.len()).map(|i| i as f64).collect();
        steepest(&t, v, f64::NEG_INFINITY, f64::INFINITY, last).unwrap()
    }

    #[test]
    fn steepest_finds_the_inflection_of_a_cubic() {
        // v = 3 t^2 - t^3 + 2 t: steepest at t = 1, where its slope is 5
        let v = [0.0, 4.0, 8.0, 6.0];
        for last in [false, true] {
            let (time, slope) = whole(&v, last);
            assert!((time - 1.0).abs() < 1e-14 && (slope - 5.0).abs() < 1e-14);
        }
    }

    #[test]
    fn steepest_last_needs_a_peak() {
        let (time, slope) = whole(&[0.0, 1.0, 3.0, 6.0], true); // climbing
        assert!(time.is_nan() && slope == f64::NEG_INFINITY);
    }

    #[test]
    fn a_flat_run_has_no_spikes() {
        let t: Vec<f64> = (0..10).map(f64::from).collect();
        let v = vec![vec![-68.0; 10]; 2];
        let sites = Sites {
            eligible: &[1],
            reference: 1,
            soma: Some(0),
        };
        assert!(find_spikes(&t, &v, &sites, 60.0, 0.6).unwrap().is_empty());
    }
}
