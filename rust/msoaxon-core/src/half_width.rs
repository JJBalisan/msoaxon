//! `coincidence.half_width` (#28 port, PR 14d): the width of the
//! spike-probability curve from a threshold curve. numpy's indexing and
//! `np.interp` (default left/right) are followed case for case, errors
//! included, so the width is Python's to the bit.

use crate::core::on_segment;

/// Why `half_width` has no value: the Python function's exceptions.
#[derive(Debug, PartialEq)]
pub enum HalfWidthError {
    /// margin is not >= 0 (NaN included): ValueError.
    Margin(f64),
    /// No thresholds: numpy's IndexError on `thresholds[0]`.
    Empty,
    /// np.interp's ValueError "array of sample points is empty".
    NoSamples,
    /// np.interp's ValueError "fp and xp are not of the same length.".
    Lengths,
}

/// Python's `a[j - 1 : j + 1]` (j - 1 = -1 is the last element).
fn around(a: &[f64], j: usize) -> &[f64] {
    let start = j.checked_sub(1).unwrap_or(a.len().saturating_sub(1));
    a.get(start..(j + 1).min(a.len())).unwrap_or(&[])
}

/// Twice the delay where `thresholds` first rises above
/// `(1 + margin) * thresholds[0]`, interpolated linearly; NaN if it
/// never does, or if a threshold on either side is infinite (#277).
pub fn half_width(delays: &[f64], thresholds: &[f64], margin: f64) -> Result<f64, HalfWidthError> {
    // `not margin >= 0`, so NaN is refused too
    if margin.partial_cmp(&0.0).is_none_or(|o| o.is_lt()) {
        return Err(HalfWidthError::Margin(margin));
    }
    let &t0 = thresholds.first().ok_or(HalfWidthError::Empty)?;
    let level = (1.0 + margin) * t0;
    let Some(j) = thresholds.iter().position(|&t| t > level) else {
        return Ok(f64::NAN);
    };
    let (xp, fp) = (around(thresholds, j), around(delays, j));
    if xp.is_empty() {
        return Err(HalfWidthError::NoSamples);
    }
    if fp.len() != xp.len() {
        return Err(HalfWidthError::Lengths);
    }
    if xp.iter().any(|t| t.is_infinite()) {
        return Ok(f64::NAN);
    }
    // one point: numpy gives fp[0] on either side. Two: level is below
    // xp[1] and not below xp[0] (which may be NaN), so numpy's search
    // picks the one segment.
    let d = match xp {
        [_] => fp[0],
        _ => on_segment([xp[0], xp[1]], [fp[0], fp[1]], level),
    };
    Ok(2.0 * d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use HalfWidthError::*;

    #[test]
    fn interpolates_the_first_crossing() {
        // level 90: crosses between 0.1 and 0.2 (80 -> 100), near 0.15,
        // rounded as np.interp's line is on this target (fused on arm64)
        let w = half_width(&[0.0, 0.1, 0.2, 0.3], &[75.0, 80.0, 100.0, 70.0], 0.2);
        let slope = (0.2 - 0.1) / (100.0 - 80.0);
        assert_eq!(w, Ok(2.0 * crate::core::line(slope, 90.0 - 80.0, 0.1)));
        // on a knot: that delay exactly
        assert_eq!(
            half_width(&[0.0, 0.1, 0.2], &[80.0, 88.0, 90.0], 0.1),
            Ok(0.2)
        );
        assert_eq!(half_width(&[0.0, 0.1], &[80.0, 90.0], 0.0), Ok(0.0));
    }

    #[test]
    fn no_crossing_is_nan() {
        assert!(half_width(&[0.0, 0.1], &[80.0, 90.0], 5.0)
            .unwrap()
            .is_nan());
        assert!(half_width(&[0.0], &[80.0], 0.0).unwrap().is_nan());
        assert!(half_width(&[0.0, 0.1], &[f64::NAN, 90.0], 0.0)
            .unwrap()
            .is_nan());
        // margin inf on a zero threshold: level NaN
        assert!(half_width(&[0.0, 0.1], &[0.0, 1.0], f64::INFINITY)
            .unwrap()
            .is_nan());
    }

    /// #277: towards an infinite threshold the line gave the last finite delay.
    #[test]
    fn a_crossing_next_to_an_infinite_threshold_is_nan() {
        let inf = f64::INFINITY;
        let width = |t: [f64; 4]| half_width(&[0.0, 0.1, 0.2, 0.3], &t, 0.5).unwrap();
        assert!(width([80.0, inf, inf, inf]).is_nan());
        assert!(width([80.0, 82.0, inf, 140.0]).is_nan());
        assert!(width([80.0, 120.0, inf, inf]).is_nan()); // at the level
        assert!(width([-inf, 80.0, 90.0, 100.0]).is_nan());
        assert_eq!(width([80.0, 160.0, inf, 140.0]), 0.1); // after it
    }

    #[test]
    fn refuses_a_margin_that_is_not_at_least_zero() {
        assert_eq!(half_width(&[0.0], &[1.0], -0.1), Err(Margin(-0.1)));
        assert!(matches!(half_width(&[0.0], &[1.0], f64::NAN), Err(Margin(m)) if m.is_nan()));
    }

    #[test]
    fn numpys_edge_cases() {
        assert_eq!(half_width(&[], &[], 0.1), Err(Empty));
        // a NaN before the crossing: the line is NaN unless the delays are equal
        let nan_at = |d: [f64; 3]| half_width(&d, &[1.0, f64::NAN, 2.0], 0.5);
        assert_eq!(nan_at([0.0, 1.0, 1.0]), Ok(2.0));
        assert!(nan_at([0.0, 1.0, 2.0]).unwrap().is_nan());
        // equal thresholds at the crossing's ends cannot happen (one is
        // above the level, one not); equal delays give that delay
        assert_eq!(half_width(&[0.0, 0.3, 0.3], &[1.0, 1.0, 2.0], 0.5), Ok(0.6));
        // a negative first threshold sits above its own level: j = 0 and
        // Python's slice [-1:1]
        assert_eq!(half_width(&[0.25], &[-1.0], 0.5), Ok(0.5));
        assert_eq!(half_width(&[0.0, 1.0], &[-1.0, 5.0], 0.5), Err(NoSamples));
        assert_eq!(half_width(&[0.0, 1.0], &[-1.0], 0.5), Err(Lengths));
        assert_eq!(half_width(&[], &[-1.0], 0.5), Err(Lengths));
        // delays shorter than thresholds: fine while they reach j
        assert_eq!(half_width(&[0.0, 1.0], &[1.0, 2.0, 3.0], 0.5), Ok(1.0));
        assert_eq!(half_width(&[0.0], &[1.0, 2.0], 0.5), Err(Lengths));
        assert_eq!(half_width(&[], &[1.0, 2.0], 0.5), Err(Lengths));
    }
}
