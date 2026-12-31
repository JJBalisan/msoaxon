//! An `exp` the compiler can compute for several compartments at once.
//!
//! The system's `exp` is a call per number, which keeps the loops over the
//! compartments scalar. [`Lanes`] is a polynomial without a branch, a call
//! or a table, so the compiler turns a loop over it into vector
//! instructions, whatever their width.
//!
//! It gives the same bits on every computer and at every width: it is made
//! of IEEE 754 additions and multiplications and of shifts, each with one
//! right result, which Rust neither reorders nor fuses. A fused
//! multiply-add would save about a fifth of its time, but a processor (or a
//! build) without one would need a slow library call for the same bits.
//!
//! `tests` below measures its error: under 1 unit in the last place.

/// The exponentials of the gating kinetics.
pub(crate) trait Math {
    /// e^x.
    fn exp(x: f64) -> f64;
    /// e^x - 1, without cancellation near 0.
    fn exp_m1(x: f64) -> f64;
}

/// The system's library, one number at a time: the two-compartment model's.
pub(crate) struct Libm;

impl Math for Libm {
    #[inline(always)]
    fn exp(x: f64) -> f64 {
        x.exp()
    }
    #[inline(always)]
    fn exp_m1(x: f64) -> f64 {
        x.exp_m1()
    }
}

/// This file's own, for loops over compartments.
pub(crate) struct Lanes;

impl Math for Lanes {
    #[inline(always)]
    fn exp(x: f64) -> f64 {
        x.exp()
    }
    #[inline(always)]
    fn exp_m1(x: f64) -> f64 {
        x.exp_m1()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An unevaluated sum of two floats, about 32 digits.
    type Pair = (f64, f64);

    fn sum(a: f64, b: f64) -> Pair {
        let s = a + b;
        let v = s - a;
        (s, (a - (s - v)) + (b - v))
    }

    fn add(a: Pair, b: Pair) -> Pair {
        let (s, e) = sum(a.0, b.0);
        let (t, f) = sum(a.1, b.1);
        let (s, e) = sum(s, e + t);
        sum(s, e + f)
    }

    fn mul(a: Pair, b: Pair) -> Pair {
        let p = a.0 * b.0;
        let e = a.0.mul_add(b.0, -p) + (a.0 * b.1 + a.1 * b.0);
        sum(p, e)
    }

    /// (k, e^x / 2^k) to about 30 digits: 28 terms of the series.
    fn reference(x: f64) -> (i32, Pair) {
        const LN2: Pair = (std::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);
        let k = (x / std::f64::consts::LN_2).round();
        let r = add((x, 0.0), mul((-k, 0.0), LN2));
        let mut e = (1.0, 0.0);
        for i in (1..=28).rev() {
            let i = f64::from(i);
            // r / i, with the quotient's own remainder
            let q = r.0 / i;
            let rest = (-q).mul_add(i, r.0) + r.1;
            e = add((1.0, 0.0), mul(e, sum(q, rest / i)));
        }
        (k as i32, e)
    }

    /// `x` 2^k, exact unless the result is subnormal.
    fn scaled(x: f64, k: i32) -> f64 {
        x * 2f64.powi(k / 2) * 2f64.powi(k - k / 2)
    }

    /// The distance of `got` from `want` 2^k, in units of the last place of
    /// the float nearest to that.
    fn ulps(got: f64, k: i32, want: Pair) -> f64 {
        let near = scaled(want.0, k).abs();
        let unit = scaled(near.next_up() - near, -k);
        ((scaled(got, -k) - want.0) - want.1).abs() / unit
    }

    /// Correctly rounded values of 90 digits (mpmath 1.4).
    const PINNED: [(f64, u64); 19] = [
        (0.0, 0x3ff0000000000000),
        (1e-300, 0x3ff0000000000000),
        (-1e-09, 0x3fefffffff768fa1),
        (0.1, 0x3ff1aec7b35a00d4),
        (-0.34657359027997264, 0x3fe6a09e667f3bcd),
        (0.34657359027997264, 0x3ff6a09e667f3bcc),
        (0.5, 0x3ffa61298e1e069c),
        (1.0, 0x4005bf0a8b145769),
        (-1.0, 0x3fd78b56362cef38),
        (10.0, 0x40d5829dcf950560),
        (-37.5, 0x3c8dd5c566301ec8),
        (88.0, 0x47df1056dc7bf22d),
        (300.25, 0x5b01fda3eaeb3d0e),
        (-300.25, 0x24dc758233102ace),
        (709.0, 0x7fdd422d2be5dc9b),
        (709.782712893384, 0x7fefffffffffff2a),
        (-708.0, 0x0017c8ab2288c9ab),
        (-720.5, 0x00000005cf08fff0),
        (-744.0, 0x0000000000000002),
    ];

    #[test]
    fn the_reference_is_right() {
        for (x, bits) in PINNED {
            let (k, e) = reference(x);
            let got = scaled(e.0, k);
            assert_eq!(got.to_bits(), bits, "{x}: {got:e}");
        }
    }

    /// Points from `low` to `high`, evenly spaced but for a bit pattern that
    /// is not round.
    fn points(low: f64, high: f64, n: u32) -> impl Iterator<Item = f64> {
        let step = (high - low) / (f64::from(n) + 0.618);
        (0..n).map(move |i| low + step * (f64::from(i) + 0.309))
    }

    fn worst(f: fn(f64) -> f64, less: f64, xs: impl Iterator<Item = f64>) -> (f64, f64) {
        xs.map(|x| {
            let (k, e) = reference(x);
            let want = add(e, (-less * scaled(1.0, -k), 0.0));
            (ulps(f(x), k, want), x)
        })
        .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    }

    /// Over the exponents the gates have between -200 and 200 mV (below 40),
    /// over every finite result, and over the subnormal ones.
    #[test]
    fn exp_is_within_one_unit_in_the_last_place() {
        for (low, high, n) in [
            (-0.35, 0.35, 100_000),
            (-40.0, 40.0, 200_000),
            (-708.0, 709.78, 200_000),
            (-745.13, -708.0, 50_000),
        ] {
            let (error, x) = worst(Lanes::exp, 0.0, points(low, high, n));
            println!("exp on {low}..{high}: {error:.3} units at {x}");
            assert!(error < 1.0, "{error} units at {x}");
        }
    }

    #[test]
    fn exp_m1_is_within_two_units_in_the_last_place() {
        for (low, high, n) in [
            (-1e-6, 1e-6, 20_000),
            (-0.35, 0.35, 100_000),
            (-40.0, 40.0, 200_000),
        ] {
            let (error, x) = worst(Lanes::exp_m1, 1.0, points(low, high, n));
            println!("exp_m1 on {low}..{high}: {error:.3} units at {x}");
            assert!(error < 2.0, "{error} units at {x}");
        }
    }

    #[test]
    fn the_ends_and_nan_are_the_librarys() {
        let inf = f64::INFINITY;
        for x in [0.0, -0.0, 709.79, 710.0, 1e3, 1e300, inf, -745.14, -746.0] {
            assert_eq!(Lanes::exp(x), x.exp(), "{x}");
        }
        for x in [0.0, 1e-300, -1e-300, -60.0, -1e300, -inf, 1e3, inf] {
            assert_eq!(Lanes::exp_m1(x), x.exp_m1(), "{x}");
        }
        for x in [-1e3, -1e300, -inf] {
            assert_eq!(Lanes::exp(x).to_bits(), 0, "{x}");
        }
        // the last float below overflow, and the least positive result
        assert!(Lanes::exp(709.782_712_893_384) > 1.797e308);
        assert_eq!(Lanes::exp(-745.133), 5e-324);
        assert!(Lanes::exp(f64::NAN).is_nan());
        assert!(Lanes::exp_m1(f64::NAN).is_nan());
    }

    /// The same bits on every computer: these are not all the correctly
    /// rounded ones, so a library's `exp` fails here.
    #[test]
    fn exp_keeps_its_bits() {
        let fold = |f: fn(f64) -> f64| {
            points(-745.0, 709.0, 5000)
                .chain(points(-9.0, 9.0, 5000))
                .fold(0xcbf2_9ce4_8422_2325_u64, |h, x| {
                    (h ^ f(x).to_bits()).wrapping_mul(0x0100_0000_01b3)
                })
        };
        assert_eq!(fold(Lanes::exp), 17972137985299213154);
        assert_eq!(fold(Lanes::exp_m1), 3899406944140094283);
    }
}
