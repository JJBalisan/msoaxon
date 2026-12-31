//! The threshold searches (#28, PR 8), generic over the response: a run in
//! Rust, or a Python function through the binding, which is how
//! `msoaxon/_bisect.py`'s functions of the same names run them (#343).
//! Those say what each search does and what it can miss.
//!
//! A response is a closure that may fail with the caller's error `E` (a
//! Python exception through the binding, a solver error from the crate);
//! the search stops and hands it back as [`SearchError::Respond`]. The
//! arithmetic follows Python's order and its `min`/`max` tie rules, so the
//! probes agree to the bit.

use crate::consts::{BELOW_STEPS, EDGE_TOL, LEAST, MIN_WIDTH, MOST, WIDTH_PROBES};
use crate::consts::{HEDGE, LOG_SLOPE, MIN_STEP_UP, PEAK_FLOOR, PREDICT_MARGIN, STALL_PROBES};
use crate::consts::{SCAN_COARSE, SCAN_END, SCAN_NEAR, SCAN_QUIET, SCAN_STEP, SCAN_STEPS};

/// The default `descent` of `_bisect.smallest_crossing`.
pub const DESCENT: f64 = 1.25;

/// Why a search stopped without a value.
#[derive(Debug, PartialEq)]
pub enum SearchError<E> {
    /// An argument that would make the search run for ever (`check_positive`,
    /// `descent`): its name and value.
    Invalid(&'static str, f64),
    /// The run at zero input spiked (`FiresWithoutInputError`).
    FiresWithoutInput,
    /// The response failed.
    Respond(E),
}

impl<E> SearchError<E> {
    /// The same error with the response's error mapped by `f`.
    pub fn map<F>(self, f: impl FnOnce(E) -> F) -> SearchError<F> {
        match self {
            SearchError::Respond(e) => SearchError::Respond(f(e)),
            SearchError::Invalid(name, v) => SearchError::Invalid(name, v),
            SearchError::FiresWithoutInput => SearchError::FiresWithoutInput,
        }
    }
}

impl<E> From<E> for SearchError<E> {
    fn from(e: E) -> Self {
        SearchError::Respond(e)
    }
}

/// Python's `min(a, b)`: `a` unless `b < a`.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Python's `max(a, b)`: `a` unless `b > a`.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

fn check_positive<E>(name: &'static str, value: f64) -> Result<(), SearchError<E>> {
    // `not value > 0`, so NaN is refused too
    if value > 0.0 && value < f64::INFINITY {
        Ok(())
    } else {
        Err(SearchError::Invalid(name, value))
    }
}

/// `_bisect._limits`: guess and ceiling, checked and cut to the range from
/// `LEAST` to `MOST`.
fn limits<E>(guess: f64, ceiling: f64, rel_tol: f64) -> Result<(f64, f64), SearchError<E>> {
    check_positive("guess", guess)?;
    check_positive("rel_tol", rel_tol)?;
    if ceiling.is_nan() || ceiling == f64::NEG_INFINITY {
        return Err(SearchError::Invalid("ceiling", ceiling));
    }
    let (guess, ceiling) = (guess.clamp(LEAST, MOST), ceiling.min(MOST));
    // a guess above the ceiling starts at it (deep review B4); a ceiling
    // below LEAST, which no search reaches, still gives inf with no run
    let guess = if ceiling >= LEAST {
        py_min(guess, ceiling)
    } else {
        guess
    };
    Ok((guess, ceiling))
}

fn check_quiet<E>(spiked_at_zero: bool) -> Result<(), SearchError<E>> {
    if spiked_at_zero {
        Err(SearchError::FiresWithoutInput)
    } else {
        Ok(())
    }
}

/// Whether a value lies between a and b: a bracket can still narrow (#337).
fn divisible(a: f64, b: f64) -> bool {
    let middle = (a + b) / 2.0;
    a.min(b) < middle && middle < a.max(b)
}

/// `_bisect.smallest_firing`: the smallest x with `fires(x)`, by doubling
/// from `guess` (inf once past `ceiling`) and then bisection until
/// `hi - lo <= rel_tol * hi`; zero is tested once, after `guess` (#477).
pub fn smallest_firing<E>(
    mut fires: impl FnMut(f64) -> Result<bool, E>,
    guess: f64,
    ceiling: f64,
    rel_tol: f64,
) -> Result<f64, SearchError<E>> {
    let (guess, ceiling) = limits(guess, ceiling, rel_tol)?;
    let (mut lo, mut hi) = (0.0, guess);
    let mut fired = fires(hi)?;
    check_quiet(fires(0.0)?)?;
    while !fired {
        (lo, hi) = (hi, hi * 2.0);
        if hi > ceiling {
            return Ok(f64::INFINITY);
        }
        fired = fires(hi)?;
    }
    while hi - lo > rel_tol * hi && divisible(lo, hi) {
        let mid = (lo + hi) / 2.0;
        check_quiet(mid < LEAST)?;
        if fires(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(hi)
}

/// The order of two numbers, with NaN after every other.
fn nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// Where the peak reaches `level`, by inverse quadratic
/// interpolation (a secant with two points; `LOG_SLOPE` with one, in log
/// x) of x against `h = ln(peak / level)` through the three points with
/// the smallest |h|. `log` predicts in ln(x). None with nothing to go on.
pub fn predict(pts: &[(f64, f64)], level: f64, log: bool) -> Option<f64> {
    let f = |x: f64| if log { x.ln() } else { x };
    let mut near: Vec<(f64, f64, f64)> = pts
        .iter()
        .map(|&(x, p)| {
            let h = (py_max(p, PEAK_FLOOR) / level).ln();
            (h.abs(), f(x), h)
        })
        .collect();
    // Python's tuple sort, with a NaN last (a NaN peak would be a run that
    // blew up: Python's sort had no order for it); `level` > 0
    near.sort_by(|a, b| {
        nan_last(a.0, b.0)
            .then(nan_last(a.1, b.1))
            .then(nan_last(a.2, b.2))
    });
    near.truncate(3);
    let est = match near[..] {
        [(_, x0, h0), (_, x1, h1), (_, x2, h2)] if h0 != h1 && h0 != h2 && h1 != h2 => {
            x0 * h1 * h2 / ((h0 - h1) * (h0 - h2))
                + x1 * h0 * h2 / ((h1 - h0) * (h1 - h2))
                + x2 * h0 * h1 / ((h2 - h0) * (h2 - h1))
        }
        [(_, x0, h0), (_, x1, h1), ..] if h0 != h1 => x0 - h0 * (x1 - x0) / (h1 - h0),
        [(_, x0, h0)] if log => x0 - h0 / LOG_SLOPE,
        _ => return None,
    };
    if !est.is_finite() {
        return None;
    }
    Some(if log { est.exp() } else { est })
}

/// `_bisect.crossing`: narrows `[x_no, x_yes]` (either order) around where
/// `respond` first spikes, probing at predictions kept `PREDICT_MARGIN`
/// of the tolerance inside the bracket, bisecting with no usable
/// prediction or after `STALL_PROBES` same-side probes that failed to halve
/// it, and probing `HEDGE` of the bracket back after an overshoot. Returns
/// the final `(x_no, x_yes)`, once `|x_yes - x_no| <= tol(x_no, x_yes)`.
#[allow(clippy::too_many_arguments)]
pub fn crossing<E>(
    mut respond: impl FnMut(f64) -> Result<(bool, f64), E>,
    mut x_no: f64,
    mut x_yes: f64,
    mut tol: impl FnMut(f64, f64) -> Result<f64, E>,
    level: f64,
    points: &[(f64, f64)],
    log: bool,
) -> Result<(f64, f64), SearchError<E>> {
    let mut pts = points.to_vec();
    let (mut same, mut last, mut mark) = (0usize, None, (x_yes - x_no).abs());
    let mut overshot = false;
    while (x_yes - x_no).abs() > tol(x_no, x_yes)? && divisible(x_no, x_yes) {
        let (lo, hi) = (py_min(x_no, x_yes), py_max(x_no, x_yes));
        let t = PREDICT_MARGIN * tol(x_no, x_yes)?;
        let (mut split, mut predicted) = (None, false);
        let x = match predict(&pts, level, log) {
            Some(x) if lo < x && x < hi && !(same >= STALL_PROBES && hi - lo > mark / 2.0) => {
                predicted = true;
                py_min(py_max(x, lo + t), hi - t)
            }
            _ => {
                (same, mark) = (0, (hi - lo) / 2.0);
                if overshot {
                    split = Some(hi - lo);
                    x_yes - HEDGE * (x_yes - x_no)
                } else {
                    (lo + hi) / 2.0
                }
            }
        };
        let (spiked, peak) = respond(x)?;
        overshot = predicted && spiked;
        if spiked {
            x_yes = x;
        } else {
            x_no = x;
            pts.push((x, peak));
        }
        same = if last == Some(spiked) { same + 1 } else { 1 };
        if same == 1 {
            mark = split.unwrap_or((x_yes - x_no).abs());
        }
        last = Some(spiked);
    }
    Ok((x_no, x_yes))
}

/// `_bisect.smallest_crossing`: `smallest_firing` with the bisection
/// replaced by prediction. Steps down from `guess` (`descent` first, then
/// halving) while everything spikes, up (to the prediction, between
/// `MIN_STEP_UP` and 2x) while nothing does, trying `ceiling` itself before
/// giving up with inf (#299; a `guess` above it starts at it), then
/// [`crossing`] in log x to `rel_tol`; zero is tested once, after `guess`
/// (#477). Where nothing spikes up to the ceiling it looks below the
/// guess first ([`below`], deep review B3).
pub fn smallest_crossing<E>(
    respond: impl FnMut(f64) -> Result<(bool, f64), E>,
    guess: f64,
    ceiling: f64,
    rel_tol: f64,
    level: f64,
    descent: f64,
) -> Result<f64, SearchError<E>> {
    search_crossing(respond, guess, ceiling, rel_tol, level, descent, true)
}

/// [`smallest_crossing`] with `below` as `_bisect.smallest_crossing`'s:
/// [`lowest_crossing`] does not look below the guess, it scans down itself.
#[allow(clippy::too_many_arguments)]
pub fn search_crossing<E>(
    mut respond: impl FnMut(f64) -> Result<(bool, f64), E>,
    guess: f64,
    ceiling: f64,
    rel_tol: f64,
    level: f64,
    descent: f64,
    look_below: bool,
) -> Result<f64, SearchError<E>> {
    let (guess, ceiling) = limits(guess, ceiling, rel_tol)?;
    // `not descent > 1`, so NaN is refused too
    if descent.partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater) {
        return Err(SearchError::Invalid("descent", descent));
    }
    let (mut pts, mut x) = (Vec::new(), guess);
    let (mut lo, mut hi): (Option<f64>, Option<f64>) = (None, None);
    let (lo, hi) = loop {
        match (lo, hi) {
            (Some(l), Some(h)) => break (l, h),
            _ if x > ceiling => match lo {
                // the threshold may lie between lo and the ceiling
                Some(l) if l < ceiling => x = ceiling,
                // nothing spiked up to the ceiling: below the guess
                Some(_) if hi.is_none() && look_below => {
                    return below(respond, guess, rel_tol, level);
                }
                _ => return Ok(f64::INFINITY),
            },
            _ => {}
        }
        let (spiked, peak) = respond(x)?;
        if lo.is_none() && hi.is_none() {
            check_quiet(respond(0.0)?.0)?;
        }
        if spiked {
            hi = Some(hi.map_or(x, |h| py_min(h, x)));
        } else {
            lo = Some(lo.map_or(x, |l| py_max(l, x)));
            pts.push((x, peak));
        }
        match (lo, hi) {
            // nothing spikes yet: go up (Python's `predict(...) or 2 * lo`: a
            // prediction of 0.0 is falsy too)
            (Some(l), None) => {
                let up = predict(&pts, level, true).filter(|&p| p != 0.0);
                x = py_min(py_max(up.unwrap_or(2.0 * l), MIN_STEP_UP * l), 2.0 * l);
            }
            // everything spikes: come down, `descent` first, then halving
            (None, Some(h)) => {
                x = if h == guess { h / descent } else { h / 2.0 };
                check_quiet(x < LEAST)?;
            }
            _ => {}
        }
    };
    let tol = |_: f64, y: f64| Ok(rel_tol * y);
    Ok(crossing(respond, lo, hi, tol, level, &pts, true)?.1)
}

/// `_bisect._below`: [`smallest_crossing`] below a guess that fires nowhere
/// up to the ceiling. Halves from the guess `BELOW_STEPS` times (inf where
/// none spikes), then on from the last value while it spikes, and closes the
/// bracket under the lowest value that spikes with [`crossing`].
fn below<E>(
    mut respond: impl FnMut(f64) -> Result<(bool, f64), E>,
    guess: f64,
    rel_tol: f64,
    level: f64,
) -> Result<f64, SearchError<E>> {
    let (mut x, mut hi, mut under) = (guess, None, None);
    for _ in 0..BELOW_STEPS {
        if x / 2.0 < LEAST {
            break;
        }
        x /= 2.0;
        let (spiked, peak) = respond(x)?;
        if spiked {
            (hi, under) = (Some(x), None);
        } else if hi.is_some() && under.is_none() {
            under = Some((x, peak));
        }
    }
    let Some(mut hi) = hi else {
        return Ok(f64::INFINITY);
    };
    let under = loop {
        if let Some(found) = under {
            break found;
        }
        x = hi / 2.0;
        check_quiet(x < LEAST)?;
        let (spiked, peak) = respond(x)?;
        if spiked {
            hi = x;
        } else {
            under = Some((x, peak));
        }
    };
    let tol = |_: f64, y: f64| Ok(rel_tol * y);
    Ok(crossing(respond, under.0, hi, tol, level, &[under], true)?.1)
}

/// `lowest_crossing`'s probes: the response, and every answer so far.
struct Probes<F> {
    respond: F,
    seen: Vec<(f64, (bool, f64))>,
}

impl<E, F: FnMut(f64) -> Result<(bool, f64), E>> Probes<F> {
    /// The response at x, run once only.
    fn at(&mut self, x: f64) -> Result<(bool, f64), E> {
        if let Some(p) = self.seen.iter().find(|p| p.0 == x) {
            return Ok(p.1);
        }
        let got = (self.respond)(x)?;
        self.seen.push((x, got));
        Ok(got)
    }

    /// The largest value under `below` that did not spike.
    fn silent(&self, below: f64) -> f64 {
        let silent = self.seen.iter().filter(|p| p.0 < below && !p.1 .0);
        silent.map(|p| p.0).fold(f64::NEG_INFINITY, f64::max)
    }

    /// The lowest value in (floor, found] that spiked.
    fn lowest(&self, floor: f64, found: f64) -> Option<f64> {
        let inside = |p: &&(f64, (bool, f64))| floor < p.0 && p.0 <= found && p.1 .0;
        self.seen
            .iter()
            .filter(inside)
            .map(|p| p.0)
            .reduce(f64::min)
    }

    /// Halves the bracket below `yes` until it is `tol` of its spiking end
    /// wide, and returns that end.
    fn edge(&mut self, mut yes: f64, tol: f64) -> Result<f64, E> {
        let mut no = self.silent(yes);
        while yes - no > tol * yes && divisible(no, yes) {
            let middle = (no + yes) / 2.0;
            if self.at(middle)?.0 {
                yes = middle;
            } else {
                no = middle;
            }
        }
        Ok(yes)
    }

    /// The first of `WIDTH_PROBES` points over `MIN_WIDTH` above `yes` that
    /// does not spike; none if the range is wide.
    fn gap(&mut self, yes: f64) -> Result<Option<f64>, E> {
        for j in 1..=WIDTH_PROBES {
            let x = yes * (1.0 + j as f64 / WIDTH_PROBES as f64 * MIN_WIDTH);
            if !self.at(x)?.0 {
                return Ok(Some(x));
            }
        }
        Ok(None)
    }
}

/// `_bisect._scan`: a scan down from `top`, which is silent, over the points
/// `exp(k * SCAN_STEP)`. `lowest` is the lowest k that spiked, at first the
/// last coarse one that can lie below `top`; `edge` is whether a value fires
/// just above that point.
struct Scan<'a, F> {
    probes: &'a mut Probes<F>,
    top: f64,
    level: f64,
    lowest: i64,
    edge: bool,
}

impl<E, F: FnMut(f64) -> Result<(bool, f64), E>> Scan<'_, F> {
    fn at(&mut self, k: i64) -> Result<(bool, f64), SearchError<E>> {
        let x = py_min(grid(k), self.top);
        let got = self.probes.at(x)?;
        if got.0 {
            check_quiet(x < LEAST)?;
            self.lowest = self.lowest.min(k);
            self.edge = true;
        }
        Ok(got)
    }

    /// Whether the step down from point k, between two responses, is passed
    /// over: both silent, the peak rising to less than `SCAN_QUIET` of the
    /// level, and k no less than `SCAN_NEAR` points below what fires (#557).
    fn passes(&self, k: i64, below: (bool, f64), above: (bool, f64)) -> bool {
        if self.edge && k > self.lowest - SCAN_NEAR {
            return false;
        }
        !(below.0 || above.0) && below.1 < above.1 && above.1 < SCAN_QUIET * self.level
    }

    /// Probes between points k and k - n, whose responses are known.
    fn halve(
        &mut self,
        k: i64,
        above: (bool, f64),
        n: i64,
        below: (bool, f64),
    ) -> Result<(), SearchError<E>> {
        if n > 1 && !self.passes(k, below, above) {
            let middle = self.at(k - n / 2)?;
            self.halve(k, above, n / 2, middle)?;
            self.halve(k - n / 2, middle, n / 2, below)?;
        }
        Ok(())
    }

    /// Scans from point k until `SCAN_STEPS` points below `lowest`, to
    /// `floor`, or to a passed step with a peak below `SCAN_END`.
    fn run(&mut self, mut k: i64, floor: f64) -> Result<(), SearchError<E>> {
        // known; grid(k) can round to just below it
        let mut above = self.probes.at(self.top)?;
        while k > self.lowest - SCAN_STEPS && grid(k) > floor {
            let below = self.at(k - SCAN_COARSE)?;
            self.halve(k, above, SCAN_COARSE, below)?;
            if self.passes(k, below, above) && below.1 < SCAN_END * self.level {
                break;
            }
            (k, above) = (k - SCAN_COARSE, below);
        }
        Ok(())
    }
}

/// The scan's point k.
fn grid(k: i64) -> f64 {
    (k as f64 * SCAN_STEP).exp()
}

/// `_bisect.lowest_crossing`: the lower edge of the lowest firing range at
/// least `MIN_WIDTH` wide (#305). [`smallest_crossing`] (its first step down
/// the default 1.25x) to that width, a scan below the edge found (or below a
/// silent ceiling), then the ranges seen are tested from the lowest up, each
/// at the edge it would return; if all are narrow it goes on upwards from
/// the last gap. Narrower ranges are left out on purpose.
pub fn lowest_crossing<E>(
    respond: impl FnMut(f64) -> Result<(bool, f64), E>,
    guess: f64,
    ceiling: f64,
    rel_tol: f64,
    level: f64,
) -> Result<f64, SearchError<E>> {
    let (mut guess, ceiling) = limits(guess, ceiling, rel_tol)?;
    let mut probes = Probes {
        respond,
        seen: Vec::new(),
    };
    let tol = rel_tol.min(EDGE_TOL);
    let mut floor = 0.0; // silent, and no range below it is wide
    while guess <= ceiling {
        let known = probes.lowest(floor, ceiling).unwrap_or(ceiling);
        let probe = |x: f64| probes.at(x);
        let mut found = search_crossing(probe, guess, known, MIN_WIDTH, level, DESCENT, false)?;
        let edge = found < f64::INFINITY;
        let top = if !edge {
            found = ceiling; // it is silent
            ceiling
        } else {
            probes.silent(found)
        };
        let coarse = SCAN_COARSE as f64;
        let start = SCAN_COARSE * (top.ln() / SCAN_STEP / coarse).ceil() as i64;
        let mut scan = Scan {
            probes: &mut probes,
            top,
            level,
            lowest: start - SCAN_COARSE, // start can lie a step above top
            edge,
        };
        scan.run(start, floor)?;
        if probes.lowest(floor, found).is_none() {
            break;
        }
        while let Some(yes) = probes.lowest(floor, found) {
            let yes = probes.edge(yes, tol)?;
            match probes.gap(yes)? {
                Some(x) => floor = x,
                None => return Ok(yes),
            }
        }
        guess = floor;
    }
    Ok(f64::INFINITY)
}

/// `threshold._search`: BinarySearch.m's halving search. From `max_i`,
/// step down after a spike and up otherwise, each step half the distance
/// from the value tested before (0 at first), while the step is above `zoom`
/// and the value at most `max_i`. Returns the last value tested (0 if none
/// was: `zoom >= max_i`), so every result is a multiple of `max_i / 2^k`.
/// One more run, with no input, follows the first (#477).
pub fn halving<E>(
    mut fires: impl FnMut(f64) -> Result<bool, E>,
    max_i: f64,
    zoom: f64,
) -> Result<f64, SearchError<E>> {
    check_positive("zoom", zoom)?;
    let (mut location, mut previous, mut distance, mut tested) = (max_i, 0.0, max_i, 0.0);
    while distance > zoom && location <= max_i {
        let spiked = fires(location)?;
        if previous == 0.0 {
            check_quiet(fires(0.0)?)?; // after the first run
        }
        tested = location;
        distance = ((location - previous) / 2.0).abs();
        location = if spiked {
            location - distance
        } else {
            location + distance
        };
        previous = tested;
    }
    Ok(tested)
}

/// `matlab_round`'s half step, unrelated to the shared constants: Python
/// rounds as floor(|x| scale + 0.5), which for |x| scale just below a half
/// differs from `f64::round` (the addition rounds up).
const MATLAB_HALF: f64 = 0.5;

/// `spiking.matlab_round`: MATLAB's `round(x, digits)`, half away from
/// zero, through Python's `10.0 ** digits` (libm's `pow`) and dividing for
/// `digits > 0`. Python raises for a non-finite `x`; this returns it. And
/// Python raises OverflowError where a power of ten is not a float (more
/// than `MATLAB_DIGITS` digits either way): this returns inf, 0 or NaN
/// there, so a caller that wants Python's answer refuses those first.
pub fn matlab_round(x: f64, digits: i32) -> f64 {
    // the exponents as floats: `-digits` of the smallest i32 is no i32
    let digits = f64::from(digits);
    let scale = 10f64.powf(digits);
    let n = (x.abs() * scale + MATLAB_HALF).floor().copysign(x);
    if digits > 0.0 {
        n / scale
    } else {
        n * 10f64.powf(-digits)
    }
}

/// The most digits, either way, for which Python's `10.0 ** digits` and
/// `10.0 ** -digits` are both floats: beyond it one of them overflows.
pub const MATLAB_DIGITS: u32 = 308;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matlab_round_takes_every_i32_without_a_panic() {
        // `-digits` as an i32 overflowed for the smallest one, a panic in a
        // debug build (which `cargo test` is) and 0.0 in a release one
        assert!(matlab_round(1.0, i32::MIN).is_nan());
        assert!(matlab_round(1.0, -i32::MAX).is_nan());
        assert!(matlab_round(1.0, i32::MAX).is_nan());
        // the last digits Python has an answer for, and ordinary ones
        let most = i32::try_from(MATLAB_DIGITS).unwrap();
        assert!(10f64.powf(f64::from(most)).is_finite());
        assert!(10f64.powf(f64::from(most + 1)).is_infinite());
        assert_eq!(matlab_round(1.0, -most), 0.0);
        assert_eq!(matlab_round(1234.5, -2), 1200.0);
        assert_eq!(matlab_round(-0.25, 1), -0.3);
    }

    type R = Result<(bool, f64), ()>;

    /// A smooth response: peak = level * (x / x0)^6, spiking at x0.
    fn smooth(x0: f64, level: f64) -> impl FnMut(f64) -> R {
        move |x| {
            let peak = level * (x / x0).powi(6);
            Ok((x >= x0, peak))
        }
    }

    #[test]
    fn smallest_firing_brackets_the_threshold() {
        let got = smallest_firing(|x| Ok::<_, ()>(x >= 37.0), 10.0, 1e4, 1e-4).unwrap();
        assert!(got >= 37.0 && got - 37.0 <= 1e-4 * got);
        let none = smallest_firing(|_| Ok::<_, ()>(false), 10.0, 100.0, 1e-4);
        assert_eq!(none.unwrap(), f64::INFINITY);
        let quiet = smallest_firing(|_| Ok::<_, ()>(true), 10.0, 100.0, 1e-4);
        assert_eq!(quiet, Err(SearchError::FiresWithoutInput));
        let bad = smallest_firing(|_| Ok::<_, ()>(true), f64::NAN, 100.0, 1e-4);
        assert!(matches!(bad, Err(SearchError::Invalid("guess", _))));
    }

    #[test]
    fn smallest_crossing_finds_a_smooth_threshold() {
        let got = smallest_crossing(smooth(48.0, 10.0), 40.0, 1e4, 1e-4, 10.0, 1.25).unwrap();
        assert!(got >= 48.0 && got - 48.0 <= 1e-4 * got);
        let down = smallest_crossing(smooth(48.0, 10.0), 100.0, 1e4, 1e-4, 10.0, 1.25);
        assert!(down.unwrap() >= 48.0);
        let bad = smallest_crossing(smooth(48.0, 10.0), 40.0, 1e4, 1e-4, 10.0, 1.0);
        assert!(matches!(bad, Err(SearchError::Invalid("descent", _))));
    }

    #[test]
    fn lowest_crossing_finds_a_lower_range() {
        // fires in [82.3, 82.39) too; the peak is high just below 83.4
        let respond = |x: f64| -> R {
            let fires = x >= 83.4 || (82.3..82.39).contains(&x);
            let high = if x > 82.0 { 9.0 } else { 0.0 };
            Ok((fires, f64::max(10.0 * (x / 83.4).powi(17), high)))
        };
        let first = smallest_crossing(respond, 50.0, 1e4, 1e-3, 10.0, DESCENT).unwrap();
        assert!(first >= 83.4);
        let got = lowest_crossing(respond, 50.0, 1e4, 1e-3, 10.0).unwrap();
        assert!((82.3..82.39).contains(&got));
        let one = lowest_crossing(smooth(48.0, 10.0), 40.0, 1e4, 1e-4, 10.0).unwrap();
        assert!((48.0..48.0 * (1.0 + 1e-4)).contains(&one));
    }

    #[test]
    fn lowest_crossing_leaves_out_a_narrow_range() {
        // [82.3, 82.36) is 0.07% wide; with nothing wide there is no threshold
        for (top, want) in [(83.4, 83.4), (f64::INFINITY, f64::INFINITY)] {
            let respond = |x: f64| -> R {
                let fires = x >= top || (82.3..82.36).contains(&x);
                Ok((fires, if x > 82.0 { 9.0 } else { x / 10.0 }))
            };
            for guess in [50.0, 82.33] {
                let got = lowest_crossing(respond, guess, 1e3, 1e-3, 10.0).unwrap();
                assert!(got >= want && (got <= want * (1.0 + EDGE_TOL)), "{got}");
            }
        }
    }

    #[test]
    fn lowest_crossing_scans_all_its_steps_below_the_edge() {
        let fires = |x: f64| x >= 1.001 || (0.948..0.9495).contains(&x);
        let respond = |x: f64| -> R { Ok((fires(x), 9.0)) };
        let got = lowest_crossing(respond, 1.001, 2.0, 1e-3, 10.0).unwrap();
        assert!((0.948..0.948 * (1.0 + EDGE_TOL)).contains(&got), "{got}");
    }

    #[test]
    fn searches_end_at_the_ends_of_the_range() {
        let silent = |x: f64| -> R {
            assert!(x.is_finite());
            Ok((false, 5.0))
        };
        let (guess, inf) = (1e308, f64::INFINITY);
        let fires = |x: f64| silent(x).map(|r| r.0);
        assert_eq!(smallest_firing(fires, guess, inf, 1e-20), Ok(inf));
        let got = smallest_crossing(silent, guess, inf, 1e-20, 10.0, DESCENT);
        assert_eq!(got, Ok(inf));
        assert_eq!(lowest_crossing(silent, guess, inf, 1e-20, 10.0), Ok(inf));
        // and near the smallest, where a step down rounded back up
        let fires = |x: f64| -> R { Ok((x > 0.0, 10.0)) };
        for guess in [5e-324, 1e-300, 50.0] {
            let got = smallest_crossing(fires, guess, inf, 1e-4, 10.0, DESCENT);
            assert_eq!(got, Err(SearchError::FiresWithoutInput));
        }
    }

    #[test]
    fn a_failed_response_stops_the_search() {
        let got = smallest_crossing(
            |_| Err::<(bool, f64), _>("boom"),
            1.0,
            10.0,
            1e-3,
            10.0,
            1.25,
        );
        assert_eq!(got, Err(SearchError::Respond("boom")));
    }

    #[test]
    fn predict_needs_something_to_go_on() {
        assert_eq!(predict(&[], 10.0, true), None);
        assert_eq!(predict(&[(1.0, 5.0)], 10.0, false), None);
        // peaks 1e-7 apart extrapolate the log-amplitude far past exp
        let flat = [(1.0, 5.0), (2.0, 5.0000001)];
        assert_eq!(predict(&flat, 10.0, true), Some(f64::INFINITY));
        let one = predict(&[(1.0, 5.0)], 10.0, true).unwrap();
        assert!((one.ln() - 0.5f64.ln().abs() / LOG_SLOPE).abs() < 1e-15);
    }

    #[test]
    fn a_nan_peak_does_not_stop_a_search() {
        // the sort panicked: with NaN equal to every peak it had no order
        let mut n = 0;
        let respond = |x: f64| -> R {
            n += 1;
            let peak = if n % 3 == 0 { f64::NAN } else { 9.0 - x % 7.0 };
            Ok((false, peak))
        };
        let got = smallest_crossing(respond, 1.0, 1e30, 1e-4, 10.0, DESCENT);
        assert_eq!(got, Ok(f64::INFINITY));
        let pts = [(1.0, f64::NAN), (2.0, 5.0), (3.0, 6.0)];
        assert_eq!(predict(&pts, 10.0, true), None); // as Python
    }

    #[test]
    fn halving_tests_as_binary_search_m() {
        // a threshold of 300 under a 1000 ceiling: 1000, 500, 250, 375, ...
        // and after the first the run with no input, which it did not make
        let mut seen = Vec::new();
        let mut fires = |x: f64| -> Result<bool, ()> {
            seen.push(x);
            Ok(x >= 300.0)
        };
        assert_eq!(halving(&mut fires, 1000.0, 10.0), Ok(296.875));
        assert_eq!(seen.remove(1), 0.0);
        assert_eq!(seen, [1000.0, 500.0, 250.0, 375.0, 312.5, 281.25, 296.875]);
        let never = |_| -> Result<bool, ()> { Ok(false) };
        assert_eq!(halving(never, 1000.0, 10.0), Ok(1000.0));
        assert_eq!(halving(never, 5.0, 10.0), Ok(0.0));
        assert!(matches!(
            halving(never, 5.0, f64::NAN),
            Err(SearchError::Invalid("zoom", _))
        ));
    }

    #[test]
    fn matlab_round_is_half_away_from_zero() {
        assert_eq!(matlab_round(2.5, 0), 3.0);
        assert_eq!(matlab_round(-2.5, 0), -3.0);
        assert_eq!(matlab_round(15.0, -1), 20.0);
        assert_eq!(matlab_round(0.25, 1), 0.3);
        assert_eq!(matlab_round(0.3, 1), 0.3);
        // the largest double below 0.5: the + 0.5 rounds up, as in Python
        assert_eq!(matlab_round(0.49999999999999994, 0), 1.0);
    }
}
