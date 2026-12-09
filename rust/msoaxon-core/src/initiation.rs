//! `initiation.find_spikes`: where each spike of a finished run starts
//! (#28 port, PR 14a). The criterion is the Python module's docstring; this
//! repeats its arithmetic operation for operation, so the times are
//! Python's to the bit.

use crate::consts::{LAG, PEAK_FRAC, REACH};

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

/// numpy's `x ** 2` on a float64 scalar is libm's `pow`, which can be an
/// ulp from `x * x` (in 174 of 200,000 values); `black_box` keeps LLVM from
/// folding it into one. The ulp rarely survives into a time: the tests
/// pass with `x * x` too, so this keeps Python's arithmetic by reading it,
/// not by test.
fn py_square(x: f64) -> f64 {
    x.powf(std::hint::black_box(2.0))
}

/// `_steepest`: the time and slope of a steep rise of v(t), t strictly
/// increasing and at least three samples.
fn steepest(t: &[f64], v: &[f64], last: bool) -> (f64, f64) {
    let slope: Vec<f64> = (0..t.len() - 1)
        .map(|i| (v[i + 1] - v[i]) / (t[i + 1] - t[i]))
        .collect();
    let tm = |i: usize| (t[i] + t[i + 1]) / 2.0;
    let k = if last {
        let peaks: Vec<usize> = (1..slope.len() - 1)
            .filter(|&i| slope[i] > slope[i - 1] && slope[i] >= slope[i + 1] && slope[i] > 0.0)
            .collect();
        let Some(top) = peaks.iter().map(|&i| slope[i]).reduce(f64::max) else {
            return (f64::NAN, f64::NEG_INFINITY);
        };
        let floor = PEAK_FRAC * top;
        *peaks
            .iter()
            .rev()
            .find(|&&i| slope[i] >= floor)
            .expect("the top qualifies")
    } else {
        // np.argmax: the first maximum (slopes are finite)
        (0..slope.len()).fold(0, |k, i| if slope[i] > slope[k] { i } else { k })
    };
    if k == 0 || k == slope.len() - 1 {
        return (tm(k), slope[k]);
    }
    let (x0, x1, x2) = (tm(k - 1), tm(k), tm(k + 1));
    let (y0, y1, y2) = (slope[k - 1], slope[k], slope[k + 1]);
    let num = py_square(x1 - x0) * (y1 - y2) - py_square(x1 - x2) * (y1 - y0);
    let den = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0);
    // np.clip: max, then min
    ((x1 - num / (2.0 * den)).max(x0).min(x2), y1)
}

/// The samples of `t` in [lo, hi], as an index range (t is increasing).
fn window(t: &[f64], lo: f64, hi: f64) -> std::ops::Range<usize> {
    let a = t.partition_point(|&s| s < lo);
    let b = t.partition_point(|&s| s <= hi);
    a..b.max(a)
}

/// `find_spikes` on a run: `t` its times and `v` its voltages, one
/// `Vec` per compartment, both with the solver's repeated times already
/// dropped; `rise` and `lead` as the Python arguments.
pub fn find_spikes(t: &[f64], v: &[Vec<f64>], sites: &Sites, rise: f64, lead: f64) -> Vec<Spike> {
    let reference = &v[sites.reference];
    let onsets = crossings(t, reference, reference[0] + rise);
    let Some(&end) = t.last() else {
        return Vec::new();
    };
    let mut edges = vec![t[0]];
    edges.extend(onsets.windows(2).map(|w| (w[0] + w[1]) / 2.0));
    edges.push(end);
    let mut spikes = Vec::new();
    for (j, &onset) in onsets.iter().enumerate() {
        let lo = edges[j].max(onset - REACH);
        let hi = edges[j + 1].min(onset + REACH);
        let wide = window(t, lo, hi);
        if wide.len() < 3 {
            continue;
        }
        let t_ref = steepest(&t[wide.clone()], &reference[wide.clone()], false).0;
        let w = window(t, lo.max(t_ref - lead), hi.min(t_ref + LAG));
        if w.len() < 3 {
            continue;
        }
        let found: Vec<(f64, f64)> = v
            .iter()
            .map(|c| steepest(&t[w.clone()], &c[w.clone()], true))
            .collect();
        let floor = sites.soma.map_or(f64::NEG_INFINITY, |s| {
            steepest(&t[wide.clone()], &v[s][wide.clone()], false).1
        });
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
    spikes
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

    #[test]
    fn steepest_finds_the_vertex_of_a_symmetric_peak() {
        // slopes 1, 3, 1 at midpoints 0.5, 1.5, 2.5: the vertex is 1.5
        let t = [0.0, 1.0, 2.0, 3.0];
        let v = [0.0, 1.0, 4.0, 5.0];
        assert_eq!(steepest(&t, &v, false), (1.5, 3.0));
        assert_eq!(steepest(&t, &v, true), (1.5, 3.0));
    }

    #[test]
    fn steepest_last_needs_an_interior_peak() {
        let t = [0.0, 1.0, 2.0, 3.0];
        let v = [0.0, 1.0, 3.0, 6.0]; // still climbing at the edge
        let (time, slope) = steepest(&t, &v, true);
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
        assert!(find_spikes(&t, &v, &sites, 60.0, 0.6).is_empty());
    }
}
