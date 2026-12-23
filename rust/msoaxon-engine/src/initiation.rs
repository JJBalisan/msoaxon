//! `initiation.find_spikes`: where each spike of a finished run starts
//! (#28 port, PR 14a). The criterion is the Python module's docstring; the
//! arithmetic is that of msoaxon 1.x's Python, operation for operation, as
//! `tests/reference/sites.py` repeats it, so the times are the same bits.

use crate::consts::{LAG, PAD, PEAK_FRAC, REACH, SPACING, STAND_OUT};
use crate::integrate::{gather, put, room};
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

/// The samples for the splines, the first and each `SPACING`
/// after the last one kept.
///
/// # Errors
///
/// They do not fit in memory (`integrate::no_memory`'s text).
fn spaced(t: &[f64]) -> Result<Vec<usize>, String> {
    let mut last = f64::NEG_INFINITY;
    let mut far = |s: f64| {
        let keep = s - last >= SPACING;
        if keep {
            last = s;
        }
        keep
    };
    // room as they are kept: a long trace keeps few of its samples
    gather(0, (0..t.len()).filter(|&i| far(t[i])))
}

/// `_crossings`: the times `v` rises through `level`, linearly
/// interpolated.
///
/// # Errors
///
/// They do not fit in memory (`integrate::no_memory`'s text).
fn crossings(t: &[f64], v: &[f64], level: f64) -> Result<Vec<f64>, String> {
    let rises = (0..t.len().saturating_sub(1))
        .filter(|&i| v[i] < level && v[i + 1] >= level)
        .map(|i| {
            let frac = (level - v[i]) / (v[i + 1] - v[i]);
            t[i] + frac * (t[i + 1] - t[i])
        });
    gather(0, rises)
}

/// The samples of `t` in [lo, hi], as an index range (t is increasing).
fn window(t: &[f64], lo: f64, hi: f64) -> std::ops::Range<usize> {
    let a = t.partition_point(|&s| s < lo);
    let b = t.partition_point(|&s| s <= hi);
    a..b.max(a)
}

/// How far the slope peak `top` between samples k and k + 1
/// stands out from the slopes around it.
fn prominence(slopes: &[f64], k: usize, top: f64) -> f64 {
    let top = top.max(slopes[k]).max(slopes[k + 1]);
    let low = |side: &mut dyn Iterator<Item = &f64>| {
        side.take_while(|&&s| s <= top)
            .fold(f64::INFINITY, |a, &s| a.min(s))
    };
    let left = low(&mut slopes[..=k].iter().rev());
    let right = low(&mut slopes[k + 1..].iter());
    (top - left).min(top - right)
}

/// The time and slope of a steep rise of v(t) in [lo, hi], read
/// from the spline through the samples there and `PAD` on each side. `last`
/// is None for the steepest anywhere, and for the last peak the least a peak
/// must stand out. `v` gives the voltage of a sample of `t`.
fn steepest(
    t: &[f64],
    v: impl Fn(usize) -> f64,
    lo: f64,
    hi: f64,
    last: Option<f64>,
) -> Result<(f64, f64), String> {
    let w = window(t, lo, hi);
    let w = w.start.saturating_sub(PAD)..(w.end + PAD).min(t.len());
    let v: Vec<f64> = gather(w.len(), w.clone().map(v))?;
    let t = &t[w];
    let spline = Spline::not_a_knot(t, &v)?;
    let bend: Vec<f64> = gather(t.len(), t.iter().map(|&s| spline.eval(s, 2)))?;
    let with_slope = |s: f64| (s, spline.eval(s, 1));
    let found = (0..t.len() - 1)
        .filter(|&k| bend[k] > 0.0 && bend[k + 1] <= 0.0)
        .map(|k| {
            let s = t[k] + bend[k] / (bend[k] - bend[k + 1]) * (t[k + 1] - t[k]);
            (k, with_slope(s))
        })
        .filter(|&(_, (s, _))| s >= lo && s <= hi);
    let peaks: Vec<(f64, f64)> = if let Some(least) = last {
        let every: Vec<f64> = gather(t.len(), t.iter().map(|&s| spline.eval(s, 1)))?;
        let stand_out = found
            .filter(|&(k, (_, top))| top > 0.0 && prominence(&every, k, top) > least)
            .map(|(_, p)| p);
        gather(0, stand_out)?
    } else {
        let all = std::iter::once(with_slope(lo.max(t[0])))
            .chain(found.map(|(_, p)| p))
            .chain(std::iter::once(with_slope(hi.min(t[t.len() - 1]))));
        gather(0, all)?
    };
    // np.argmax: the first maximum
    let top = peaks
        .iter()
        .copied()
        .reduce(|a, p| if p.1 > a.1 { p } else { a });
    Ok(match top {
        Some(top) if last.is_none() => top,
        Some(top) => *peaks
            .iter()
            .rev()
            .find(|p| p.1 >= PEAK_FRAC * top.1)
            .expect("the top qualifies"),
        None => (f64::NAN, f64::NEG_INFINITY),
    })
}

/// `find_spikes` on a run: `t` its times and `v` its voltages, one
/// `Vec` per compartment, both with the solver's repeated times already
/// dropped; `rise` and `lead` as the Python arguments.
///
/// # Errors
///
/// A voltage that a slope is read from is not finite, or the crossings, the
/// samples for the splines, a spline or the spikes do not fit in memory (the
/// text starts with `integrate::NO_MEMORY`).
pub fn find_spikes(
    t: &[f64],
    v: &[Vec<f64>],
    sites: &Sites,
    rise: f64,
    lead: f64,
) -> Result<Vec<Spike>, String> {
    let reference = &v[sites.reference];
    let onsets = crossings(t, reference, reference[0] + rise)?;
    let Some(&end) = t.last() else {
        return Ok(Vec::new());
    };
    // spikes are found on all samples; only the splines leave some out
    let keep = spaced(t)?;
    if keep.len() < 2 {
        return Ok(Vec::new());
    }
    let ts = gather(keep.len(), keep.iter().map(|&i| t[i]))?;
    let rise_of = |c: usize, lo, hi, last| steepest(&ts, |j| v[c][keep[j]], lo, hi, last);
    let mids = onsets.windows(2).map(|w| (w[0] + w[1]) / 2.0);
    let edges = std::iter::once(t[0])
        .chain(mids)
        .chain(std::iter::once(end));
    let edges = gather(onsets.len() + 1, edges)?;
    let mut spikes = Vec::new();
    for (j, &onset) in onsets.iter().enumerate() {
        let lo = edges[j].max(onset - REACH);
        let hi = edges[j + 1].min(onset + REACH);
        if window(t, lo, hi).len() < 3 {
            continue;
        }
        let (t_ref, steep) = rise_of(sites.reference, lo, hi, None)?;
        let (start, end) = (lo.max(t_ref - lead), hi.min(t_ref + LAG));
        if window(t, start, end).len() < 3 {
            continue;
        }
        let mut found: Vec<(f64, f64)> = room(v.len())?;
        for c in 0..v.len() {
            put(&mut found, rise_of(c, start, end, Some(STAND_OUT * steep))?)?;
        }
        let floor = match sites.soma {
            Some(s) => rise_of(s, lo, hi, None)?.1,
            None => f64::NEG_INFINITY,
        };
        // np.argmin over the firing sites: the first of the earliest. The
        // soma is never faster than itself, whatever rounding says
        let first = sites
            .eligible
            .iter()
            .copied()
            .filter(|&c| found[c].1 > floor && sites.soma != Some(c))
            .reduce(|a, c| if found[c].0 < found[a].0 { c } else { a });
        if let Some(c) = first {
            let spike = Spike {
                compartment: c,
                time: found[c].0,
                times: gather(found.len(), found.iter().map(|f| f.0))?,
            };
            put(&mut spikes, spike)?;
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
        assert_eq!(crossings(&t, &v, 5.0), Ok(vec![0.5, 2.5]));
    }

    #[test]
    fn a_sample_at_the_level_is_crossed_once() {
        // the rise ends on the level: there, and not again as it goes on
        let t = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(crossings(&t, &[0.0, 60.0, 0.0, 0.0], 60.0), Ok(vec![1.0]));
        assert_eq!(crossings(&t, &[0.0, 60.0, 70.0, 0.0], 60.0), Ok(vec![1.0]));
    }

    #[test]
    fn close_samples_are_left_out_after_the_one_kept() {
        // repeated, close, and a run of close ones that adds up
        let t = [
            0.0,
            0.0,
            1e-12,
            1.0,
            1.0 + 6e-6,
            1.0 + 12e-6,
            1.0 + 18e-6,
            2.0,
        ];
        assert_eq!(spaced(&t), Ok(vec![0, 3, 5, 7]));
        assert_eq!(spaced(&[]), Ok(Vec::new()));
    }

    /// `steepest` over the whole trace.
    fn whole(v: &[f64], last: Option<f64>) -> (f64, f64) {
        let t: Vec<f64> = (0..v.len()).map(|i| i as f64).collect();
        steepest(&t, |i| v[i], f64::NEG_INFINITY, f64::INFINITY, last).unwrap()
    }

    #[test]
    fn steepest_finds_the_inflection_of_a_cubic() {
        // v = 3 t^2 - t^3 + 2 t: steepest at t = 1, where its slope is 5
        let v = [0.0, 4.0, 8.0, 6.0];
        for last in [None, Some(0.0)] {
            let (time, slope) = whole(&v, last);
            assert!((time - 1.0).abs() < 1e-14 && (slope - 5.0).abs() < 1e-14);
        }
    }

    #[test]
    fn steepest_last_needs_a_peak() {
        let (time, slope) = whole(&[0.0, 1.0, 3.0, 6.0], Some(0.0)); // climbing
        assert!(time.is_nan() && slope == f64::NEG_INFINITY);
    }

    #[test]
    fn steepest_reads_a_rise_at_the_first_and_the_last_sample() {
        // the parabola 2 t - t^2 / 4: slope 2 at the start, and falling
        let v: Vec<f64> = (0..5)
            .map(f64::from)
            .map(|t| 2.0 * t - t * t / 4.0)
            .collect();
        let (time, slope) = whole(&v, None);
        assert!(time.abs() < 1e-12 && (slope - 2.0).abs() < 1e-12);
        // the parabola 1.5 t^2 - 0.5 t: slope 5.5 at the end
        let (time, slope) = whole(&[0.0, 1.0, 5.0], None);
        assert!((time - 2.0).abs() < 1e-12 && (slope - 5.5).abs() < 1e-11);
    }

    #[test]
    fn steepest_last_skips_what_is_still_climbing() {
        // a ramp and a rise at 1 ms
        let t: Vec<f64> = (0..200).map(|i| 0.01 * f64::from(i)).collect();
        let v = |i: usize| 100.0 / (1.0 + (-(t[i] - 1.0) / 0.02).exp()) + 300.0 * t[i];
        let all = (f64::NEG_INFINITY, f64::INFINITY);
        let (time, _) = steepest(&t, v, all.0, all.1, Some(0.0)).unwrap();
        assert!((time - 1.0).abs() < 2e-3);
        // steepening to the end, no peak inside
        let ramp: Vec<f64> = t
            .iter()
            .scan(0.0, |sum, s| {
                *sum += s;
                Some(*sum)
            })
            .collect();
        let (time, slope) = steepest(&t, |i| ramp[i], all.0, all.1, Some(0.0)).unwrap();
        assert!(time.is_nan() && slope == f64::NEG_INFINITY);
    }

    #[test]
    fn a_wiggle_on_top_of_an_upstroke_does_not_hide_it() {
        // the slope's peak has two tops: only the higher one stands out
        let slopes = [0.0, 4.0, 9.0, 10.0, 9.999, 9.9995, 5.0, 0.0];
        assert_eq!(prominence(&slopes, 2, 10.0), 10.0);
        assert!((prominence(&slopes, 4, 9.9995) - 5e-4).abs() < 1e-12);
    }

    #[test]
    fn a_peak_stands_out_from_the_lower_of_its_two_sides() {
        // the peak 5 falls to 1 on the left, and to 4 before the 6
        let slopes = [3.0, 1.0, 4.5, 4.9, 4.0, 6.0, 0.0];
        assert_eq!(prominence(&slopes, 2, 5.0), 1.0);
        assert_eq!(prominence(&slopes[..5], 2, 5.0), 1.0);
        assert_eq!(prominence(&slopes, 4, 6.0), 5.0);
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

    #[test]
    fn room_that_does_not_fit_is_an_error_not_an_abort() {
        let v: Vec<f64> = room(10).unwrap();
        assert!(v.is_empty() && v.capacity() >= 10);
        let e = room::<f64>(usize::MAX / 16).unwrap_err();
        assert!(e.starts_with(crate::integrate::NO_MEMORY), "{e}");
        // more than a Vec can ever hold: an error too, not a panic
        let e = room::<Vec<f64>>(1 << 59).unwrap_err();
        assert!(e.starts_with(crate::integrate::NO_MEMORY), "{e}");
    }

    #[test]
    fn the_spline_samples_take_the_room_of_those_kept() {
        // a million samples 1e-8 ms apart: one in a thousand is kept
        let t: Vec<f64> = (0..1_000_000).map(|i| 1e-8 * f64::from(i)).collect();
        let kept = spaced(&t).unwrap();
        assert!(kept.len() <= 1001, "{}", kept.len());
        assert!(kept.capacity() <= 2048, "{}", kept.capacity());
    }

    #[test]
    fn gathering_is_collecting() {
        assert_eq!(gather(3, 0..5), Ok(vec![0, 1, 2, 3, 4]));
        assert_eq!(gather(0, (0..9).filter(|i| i % 4 == 0)), Ok(vec![0, 4, 8]));
        assert_eq!(gather(7, std::iter::empty::<f64>()), Ok(Vec::new()));
    }
}
