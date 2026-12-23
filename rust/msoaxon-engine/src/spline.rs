//! scipy's not-a-knot `CubicSpline` (#28, PR 12), for `spike_amplitude`'s
//! curvature of the soma's trace.
//!
//! The construction follows `scipy.interpolate.CubicSpline.__init__` (1.18)
//! operation for operation: the slopes come from the same tridiagonal
//! system, solved by LAPACK's `dgtsv` elimination (partial pivoting), which
//! is what scipy's `solve_banded((1, 1), ...)` calls; the 3-point case's
//! parabola is the same system. [`Spline::eval`] is `PPoly`'s
//! `evaluate_poly1` with its interval search. `tests/test_spline.py` holds
//! it to scipy (to rel 1e-12, the plan's bound, though it agrees to the bit
//! on every input tried).

use crate::integrate::gather;

/// A cubic spline: breakpoints and, per interval, the coefficients of
/// (x - x_i)^3, ^2, ^1, ^0, as scipy's `PPoly.c[:, i]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Spline {
    x: Vec<f64>,
    c: Vec<[f64; 4]>,
}

impl Spline {
    /// `CubicSpline(x, y)` with its default not-a-knot ends.
    ///
    /// # Errors
    ///
    /// Fewer than two points, lengths that differ, an `x` that is not finite
    /// and strictly increasing, a `y` that is not finite (scipy refuses it
    /// too), a singular system (scipy raises `LinAlgError`), or vectors that
    /// do not fit in memory (the text starts with `integrate::NO_MEMORY`).
    pub fn not_a_knot(x: &[f64], y: &[f64]) -> Result<Self, String> {
        let n = x.len();
        if n < 2 {
            return Err(format!("need two points or more, got {n}"));
        }
        if y.len() != n {
            return Err(format!("x has {n} points but y has {}", y.len()));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("x must contain only finite values".into());
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err("y must contain only finite values".into());
        }
        let dx: Vec<f64> = gather(n - 1, x.windows(2).map(|w| w[1] - w[0]))?;
        if dx.iter().any(|&d| d <= 0.0) {
            return Err("x must be strictly increasing".into());
        }
        let slope: Vec<f64> = gather(n - 1, (0..n - 1).map(|i| (y[i + 1] - y[i]) / dx[i]))?;
        let s = if n == 2 {
            vec![slope[0]; 2]
        } else {
            let (mut dl, mut d, mut du, mut b) = system(x, &dx, &slope)?;
            gtsv(&mut dl, &mut d, &mut du, &mut b)?;
            b
        };
        let c = gather(
            n - 1,
            (0..n - 1).map(|i| {
                let t = (s[i] + s[i + 1] - 2.0 * slope[i]) / dx[i];
                [t / dx[i], (slope[i] - s[i]) / dx[i] - t, s[i], y[i]]
            }),
        )?;
        let x = gather(n, x.iter().copied())?;
        Ok(Spline { x, c })
    }

    /// The `nu`-th derivative (0 to 3) at `at`, as `spline(at, nu)`:
    /// extrapolating the end intervals' cubics outside the data.
    /// NaN at NaN.
    pub fn eval(&self, at: f64, nu: usize) -> f64 {
        assert!(nu <= 3, "a cubic has derivatives 0 to 3, not {nu}");
        if at.is_nan() {
            return f64::NAN;
        }
        let i = self.interval(at);
        let s = at - self.x[i];
        let c = &self.c[i];
        // evaluate_poly1: the powers of s ascending, each term
        // c * s^(kp - nu) * kp! / (kp - nu)!
        let (mut res, mut z) = (0.0, 1.0);
        for kp in nu..4 {
            let prefactor = (kp + 1 - nu..=kp).product::<usize>() as f64;
            res += c[3 - kp] * z * prefactor;
            if kp < 3 {
                z *= s;
            }
        }
        res
    }

    /// `find_interval` with extrapolation: the i with x[i] <= at < x[i+1],
    /// the first interval below the data and the last at or above its end.
    fn interval(&self, at: f64) -> usize {
        let last = self.x.len() - 2;
        if at < self.x[0] {
            return 0;
        }
        if at >= self.x[last + 1] {
            return last;
        }
        // the number of breakpoints <= at, less one
        self.x.partition_point(|&v| v <= at) - 1
    }
}

/// (sub-diagonal, diagonal, super-diagonal, right-hand side).
type Banded = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// The slopes' tridiagonal system, scipy's banded `A` and `b`, or
/// `integrate::no_memory`'s text.
fn system(x: &[f64], dx: &[f64], slope: &[f64]) -> Result<Banded, String> {
    let n = x.len();
    if n == 3 {
        // the parabola through the three points (scipy's dense 3x3 solve,
        // which pivots as dgtsv does on this tridiagonal matrix)
        let d = vec![1.0, 2.0 * (dx[0] + dx[1]), 1.0];
        let b = vec![
            2.0 * slope[0],
            3.0 * (dx[0] * slope[1] + dx[1] * slope[0]),
            2.0 * slope[1],
        ];
        return Ok((vec![dx[1], 1.0], d, vec![1.0, dx[0]], b));
    }
    let d = (0..n).map(|i| match i {
        0 => dx[1],
        _ if i == n - 1 => dx[n - 3],
        _ => 2.0 * (dx[i - 1] + dx[i]),
    });
    let d = gather(n, d)?;
    let du = (0..n - 1).map(|i| if i == 0 { x[2] - x[0] } else { dx[i - 1] });
    let du = gather(n - 1, du)?;
    let dl = (0..n - 1).map(|i| {
        if i == n - 2 {
            x[n - 1] - x[n - 3]
        } else {
            dx[i + 1]
        }
    });
    let dl = gather(n - 1, dl)?;
    let b = (0..n).map(|i| match i {
        0 => {
            let d = x[2] - x[0];
            ((dx[0] + 2.0 * d) * dx[1] * slope[0] + py_square(dx[0]) * slope[1]) / d
        }
        _ if i == n - 1 => {
            let d = x[n - 1] - x[n - 3];
            let (a, z) = (dx[n - 2], dx[n - 3]);
            (py_square(a) * slope[n - 3] + (2.0 * d + a) * z * slope[n - 2]) / d
        }
        _ => 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]),
    });
    let b = gather(n, b)?;
    Ok((dl, d, du, b))
}

/// numpy's `x**2`: libm's `pow(x, 2.0)`, which can be an ulp from `x * x`
/// (glibc's is not correctly rounded); the exponent is hidden from LLVM,
/// which would fold the call into `x * x`.
fn py_square(x: f64) -> f64 {
    x.powf(std::hint::black_box(2.0))
}

/// LAPACK's `dgtsv` for one right-hand side: Gaussian elimination with
/// partial pivoting on a tridiagonal matrix, `b` overwritten with the
/// solution. `dl` holds the second super-diagonal the row swaps fill in.
fn gtsv(dl: &mut [f64], d: &mut [f64], du: &mut [f64], b: &mut [f64]) -> Result<(), String> {
    let n = d.len();
    let singular = |i: usize| {
        Err(format!(
            "singular matrix: U({0},{0}) is exactly zero",
            i + 1
        ))
    };
    for i in 0..n - 1 {
        if d[i].abs() >= dl[i].abs() {
            // no row interchange
            if d[i] == 0.0 {
                return singular(i);
            }
            let fact = dl[i] / d[i];
            d[i + 1] -= fact * du[i];
            b[i + 1] -= fact * b[i];
            if i < n - 2 {
                dl[i] = 0.0;
            }
        } else {
            // interchange rows i and i + 1
            let fact = d[i] / dl[i];
            d[i] = dl[i];
            let temp = d[i + 1];
            d[i + 1] = du[i] - fact * temp;
            if i < n - 2 {
                dl[i] = du[i + 1];
                du[i + 1] = -fact * dl[i];
            }
            du[i] = temp;
            let temp = b[i];
            b[i] = b[i + 1];
            b[i + 1] = temp - fact * b[i + 1];
        }
    }
    if d[n - 1] == 0.0 {
        return singular(n - 1);
    }
    b[n - 1] /= d[n - 1];
    if n > 1 {
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        b[i] = (b[i] - du[i] * b[i + 1] - dl[i] * b[i + 2]) / d[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cubic_is_its_own_not_a_knot_spline() {
        // not-a-knot reproduces any cubic exactly (to rounding)
        let f = |x: f64| ((0.5 * x - 1.0) * x + 2.0) * x - 3.0;
        let x = [0.0, 0.3, 1.1, 1.5, 2.6, 3.0, 4.2];
        let y: Vec<f64> = x.iter().map(|&v| f(v)).collect();
        let sp = Spline::not_a_knot(&x, &y).unwrap();
        for at in [-0.5, 0.0, 0.7, 2.0, 4.2, 5.0] {
            assert!((sp.eval(at, 0) - f(at)).abs() < 1e-12);
            assert!((sp.eval(at, 2) - (3.0 * at - 2.0)).abs() < 1e-11);
        }
    }

    #[test]
    fn two_points_are_a_line_and_three_a_parabola() {
        let line = Spline::not_a_knot(&[1.0, 3.0], &[2.0, 6.0]).unwrap();
        assert_eq!((line.eval(2.0, 0), line.eval(2.0, 1)), (4.0, 2.0));
        let x = [0.0, 1.0, 3.0];
        let par = Spline::not_a_knot(&x, &[0.0, 1.0, 9.0]).unwrap();
        assert!((par.eval(2.0, 0) - 4.0).abs() < 1e-14);
        assert!((par.eval(0.5, 2) - 2.0).abs() < 1e-13);
    }

    #[test]
    fn bad_input_is_refused() {
        assert!(Spline::not_a_knot(&[1.0], &[1.0]).is_err());
        assert!(Spline::not_a_knot(&[1.0, 2.0], &[1.0]).is_err());
        assert!(Spline::not_a_knot(&[1.0, 1.0, 2.0], &[1.0; 3]).is_err());
        assert!(Spline::not_a_knot(&[1.0, f64::NAN], &[1.0; 2]).is_err());
        let sp = Spline::not_a_knot(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 0.0, 1.0]).unwrap();
        assert!(sp.eval(f64::NAN, 3).is_nan());
    }
}
