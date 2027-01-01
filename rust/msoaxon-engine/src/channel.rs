//! The gates of channel files, evaluated from data (#615).
//!
//! The general cell (`general.rs`) is its only user, and [`curves`] is
//! there for the tests against Python alone.
//!
//! The Python side is `msoaxon/_channel_file.py`, and it is the reference:
//! a curve here has the float order of its `value`, `Gate.inf` and
//! `Gate.tau_ms`, so only the platform's `exp` and `pow` can differ. A
//! slope is the exact derivative of the formula, written so that nothing
//! cancels and nothing is 0 times infinity.
//!
//! A gate comes as a table of numbers ([`Gate::from_table`]):
//!
//! ```text
//! mode, scale, factor, numerator_ms, base_ms, then 6 numbers per function
//!
//! mode   0 inf_tau      functions: inf, tau_ms
//!        1 inf_rates    functions: inf, then 1 to 8 terms;
//!                       tau = numerator_ms / (sum of terms) + base_ms
//!        2 alpha_beta   functions: alpha_per_ms, beta_per_ms
//! scale  0 none, 1 tau times factor, 2 tau over factor (a q10 is 1, with
//!        its factor worked out by the caller)
//!
//! function, with d = V - mid_mv:
//!   0 constant      value
//!   1 sigmoid       base, scale, mid_mv, slope_mv, power
//!   2 exponential   scale, mid_mv, slope_mv
//!   3 linoid        scale_per_mv, mid_mv, slope_mv
//!   4 gaussian      base, scale, mid_mv, width_mv2
//! ```
//!
//! A number that a mode, a scale or a function does not use is 0. A table
//! that is not like this is an error, never a panic. What is checked is the
//! table's form and what the formulas need (finite numbers, no slope of 0);
//! the limits of a file (a steady state from 0 to 1, a time constant within
//! its bounds) are Python's to check.
//!
//! A column at a time (#614): what a gate computes is looked at once, and
//! a loop then runs over the voltages. Never once per voltage.

use crate::core::{copied, shown, zeros, CoreError};
use crate::two_gate_h::{dlog_linoid, linoid, MAX_EXP};

/// The numbers of one function of a table.
const WIDTH: usize = 6;
/// The most terms of an `inf_rates` gate (`_channel_file.MAX_ITEMS`).
const MAX_TERMS: usize = 8;

/// One of the five functions of a channel file, of d = V - `mid` [mV].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Func {
    Constant {
        value: f64,
    },
    /// base + scale / (1 + exp(d / slope))^power
    Sigmoid {
        base: f64,
        scale: f64,
        mid: f64,
        slope: f64,
        power: f64,
    },
    /// scale exp(d / slope), the exponent held at `MAX_EXP`
    Exponential {
        scale: f64,
        mid: f64,
        slope: f64,
    },
    /// scale d / (1 - exp(-d / slope)), `scale` per mV
    Linoid {
        scale: f64,
        mid: f64,
        slope: f64,
    },
    /// base + scale exp(-d d / width)
    Gaussian {
        base: f64,
        scale: f64,
        mid: f64,
        width: f64,
    },
}

fn bad(text: &str) -> CoreError {
    CoreError::new(format!("gate table: {text}"))
}

/// The whole number `x` if it is below `count`, as a table's code.
fn code(x: f64, what: &str, count: usize) -> Result<usize, CoreError> {
    (0..count).find(|&k| x == k as f64).ok_or_else(|| {
        let (last, got) = (count - 1, shown(x));
        bad(&format!(
            "{what} must be a whole number from 0 to {last}, got {got}"
        ))
    })
}

/// `f` of each voltage of `v`, into `out`.
#[inline]
fn fill(v: &[f64], out: &mut [f64], f: impl Fn(f64) -> f64) {
    for (o, &v) in out.iter_mut().zip(v) {
        *o = f(v);
    }
}

/// `f` of each voltage of `v`, a value and its slope, into `out` and `d`.
#[inline]
fn fill_slopes(v: &[f64], out: &mut [f64], d: &mut [f64], f: impl Fn(f64) -> (f64, f64)) {
    for ((o, d), &v) in out.iter_mut().zip(d).zip(v) {
        (*o, *d) = f(v);
    }
}

impl Func {
    /// Reads the six numbers of a function.
    fn from_row(row: &[f64; WIDTH]) -> Result<Func, CoreError> {
        let [kind, a, b, c, d, e] = *row;
        let (func, used, ok) = match code(kind, "a function's kind", 5)? {
            0 => (Func::Constant { value: a }, 1, true),
            1 => (
                Func::Sigmoid {
                    base: a,
                    scale: b,
                    mid: c,
                    slope: d,
                    power: e,
                },
                5,
                d != 0.0 && e > 0.0,
            ),
            2 => (
                Func::Exponential {
                    scale: a,
                    mid: b,
                    slope: c,
                },
                3,
                c != 0.0,
            ),
            3 => (
                Func::Linoid {
                    scale: a,
                    mid: b,
                    slope: c,
                },
                3,
                c != 0.0,
            ),
            _ => (
                Func::Gaussian {
                    base: a,
                    scale: b,
                    mid: c,
                    width: d,
                },
                4,
                d > 0.0,
            ),
        };
        if !ok {
            return Err(bad(
                "a slope must not be 0, and a power and a width must be above 0",
            ));
        }
        if row[1 + used..].iter().any(|&x| x != 0.0) {
            return Err(bad("a number that its function does not use must be 0"));
        }
        Ok(func)
    }

    /// The six numbers of the function: what `from_row` reads.
    fn row(&self) -> [f64; WIDTH] {
        match *self {
            Func::Constant { value } => [0.0, value, 0.0, 0.0, 0.0, 0.0],
            Func::Sigmoid {
                base,
                scale,
                mid,
                slope,
                power,
            } => [1.0, base, scale, mid, slope, power],
            Func::Exponential { scale, mid, slope } => [2.0, scale, mid, slope, 0.0, 0.0],
            Func::Linoid { scale, mid, slope } => [3.0, scale, mid, slope, 0.0, 0.0],
            Func::Gaussian {
                base,
                scale,
                mid,
                width,
            } => [4.0, base, scale, mid, width, 0.0],
        }
    }

    /// Its value at each voltage of `v` [mV], into `out`: the kind of
    /// function is looked at once.
    fn values(&self, v: &[f64], out: &mut [f64]) {
        match *self {
            Func::Constant { value } => out.fill(value),
            Func::Sigmoid {
                base,
                scale,
                mid,
                slope,
                power,
            } => {
                if power == 1.0 {
                    fill(v, out, |v| scale / (1.0 + ((v - mid) / slope).exp()) + base);
                } else {
                    fill(v, out, |v| {
                        scale * (1.0 + ((v - mid) / slope).exp()).powf(-power) + base
                    });
                }
            }
            Func::Exponential { scale, mid, slope } => {
                fill(v, out, |v| scale * held((v - mid) / slope).exp());
            }
            Func::Linoid { scale, mid, slope } => {
                fill(v, out, |v| scale * slope * linoid((v - mid) / slope));
            }
            Func::Gaussian {
                base,
                scale,
                mid,
                width,
            } => fill(v, out, |v| {
                let d = v - mid;
                base + scale * (-(d * d) / width).exp()
            }),
        }
    }

    /// Its value and its slope [per mV] at each voltage of `v`.
    fn slopes(&self, v: &[f64], out: &mut [f64], d_out: &mut [f64]) {
        match *self {
            Func::Constant { value } => {
                out.fill(value);
                d_out.fill(0.0);
            }
            Func::Sigmoid {
                base,
                scale,
                mid,
                slope,
                power,
            } => fill_slopes(v, out, d_out, |v| {
                let e = ((v - mid) / slope).exp();
                let s = 1.0 / (1.0 + e);
                let sp = if power == 1.0 { s } else { s.powf(power) };
                // 1 - s as e s: nothing cancels where s is near 1, and it
                // is 1, not infinity times 0, where e has overflowed
                let rest = if e.is_finite() { e * s } else { 1.0 };
                (scale * sp + base, -power * scale * sp * rest / slope)
            }),
            Func::Exponential { scale, mid, slope } => fill_slopes(v, out, d_out, |v| {
                let x = (v - mid) / slope;
                let y = scale * held(x).exp();
                // flat where the exponent is held
                (y, if x > MAX_EXP { 0.0 } else { y / slope })
            }),
            Func::Linoid { scale, mid, slope } => fill_slopes(v, out, d_out, |v| {
                let x = (v - mid) / slope;
                let l = linoid(x);
                (scale * slope * l, scale * (l * dlog_linoid(x)))
            }),
            Func::Gaussian {
                base,
                scale,
                mid,
                width,
            } => fill_slopes(v, out, d_out, |v| {
                let d = v - mid;
                let bump = scale * (-(d * d) / width).exp();
                // flat where the bump has gone: -2 d / width can be
                // infinite there, and 0 times that is no number
                let slope = if bump == 0.0 {
                    0.0
                } else {
                    bump * (-2.0 * d / width)
                };
                (base + bump, slope)
            }),
        }
    }
}

/// An exponent, held at `MAX_EXP`. One that is no number stays so, as in
/// numpy's `minimum`; `f64::min` would give `MAX_EXP`.
fn held(x: f64) -> f64 {
    if x > MAX_EXP {
        MAX_EXP
    } else {
        x
    }
}

/// A slope, or 0 where it is infinite or no number because `sum` (of
/// rates, or of a time constant's terms) has overflowed or is 0: the
/// curve is flat at its limit there. Where `sum` itself is no number, so
/// is the slope.
fn flat(slope: f64, sum: f64) -> f64 {
    if slope.is_finite() || sum.is_nan() {
        slope
    } else {
        0.0
    }
}

/// The three gate modes of a channel file.
#[derive(Clone, Debug)]
enum Kinetics {
    InfTau {
        inf: Func,
        tau: Func,
    },
    /// tau = numerator / (first + the rest, in their order) + base
    InfRates {
        inf: Func,
        numerator: f64,
        base: f64,
        first: Func,
        rest: Vec<Func>,
    },
    AlphaBeta {
        alpha: Func,
        beta: Func,
    },
}

/// A gate's `tau_scale`.
#[derive(Clone, Copy, Debug)]
enum Scale {
    None,
    Times(f64),
    Over(f64),
}

/// One gate of a channel file.
#[derive(Clone, Debug)]
pub(crate) struct Gate {
    kinetics: Kinetics,
    scale: Scale,
}

/// The work space of a gate's curves: a number per voltage each. It is
/// made once and kept between calls.
#[derive(Clone, Debug, Default)]
pub(crate) struct Columns {
    pub(crate) inf: Vec<f64>,
    pub(crate) tau: Vec<f64>,
    pub(crate) d_inf: Vec<f64>,
    pub(crate) d_tau: Vec<f64>,
    term: Vec<f64>,
    d_term: Vec<f64>,
}

impl Columns {
    /// Room for `n` voltages, or `no_memory`'s error.
    pub(crate) fn new(n: usize) -> Result<Self, CoreError> {
        Ok(Columns {
            inf: zeros(n)?,
            tau: zeros(n)?,
            d_inf: zeros(n)?,
            d_tau: zeros(n)?,
            term: zeros(n)?,
            d_term: zeros(n)?,
        })
    }
}

/// Adds each number of `term` to its place in `sum`.
fn add(sum: &mut [f64], term: &[f64]) {
    for (s, t) in sum.iter_mut().zip(term) {
        *s += t;
    }
}

impl Gate {
    /// Reads a gate's table (see the top of this file), or says what is
    /// wrong with it.
    pub(crate) fn from_table(table: &[f64]) -> Result<Gate, CoreError> {
        let &[mode, scale, factor, numerator, base, ref rows @ ..] = table else {
            return Err(bad("is shorter than its five leading numbers"));
        };
        if let Some(&x) = table.iter().find(|x| !x.is_finite()) {
            return Err(bad(&format!(
                "every number must be finite, got {}",
                shown(x)
            )));
        }
        let (rows, rest) = rows.as_chunks::<WIDTH>();
        let count = rows.len();
        if !rest.is_empty() || !(2..=1 + MAX_TERMS).contains(&count) {
            return Err(bad("must have 2 to 9 functions of six numbers each"));
        }
        let mut funcs = [Func::Constant { value: 0.0 }; 1 + MAX_TERMS];
        for (func, row) in funcs.iter_mut().zip(rows) {
            *func = Func::from_row(row)?;
        }
        let mode = code(mode, "the mode", 3)?;
        let rates = mode == 1;
        let kinetics = match (mode, &funcs[..count]) {
            (0, &[inf, tau]) => Kinetics::InfTau { inf, tau },
            (1, &[inf, first, ref rest @ ..]) => Kinetics::InfRates {
                inf,
                numerator,
                base,
                first,
                rest: copied(rest)?,
            },
            (2, &[alpha, beta]) => Kinetics::AlphaBeta { alpha, beta },
            _ => return Err(bad("this mode has two functions")),
        };
        if rates && !(numerator > 0.0 && base >= 0.0) {
            return Err(bad("numerator_ms must be above 0 and base_ms not below 0"));
        }
        if !rates && (numerator != 0.0 || base != 0.0) {
            return Err(bad("numerator_ms and base_ms are 0 but for mode 1"));
        }
        let scale = match code(scale, "the scale", 3)? {
            0 if factor == 0.0 => Scale::None,
            1 if factor > 0.0 => Scale::Times(factor),
            2 if factor > 0.0 => Scale::Over(factor),
            _ => return Err(bad("the factor is above 0, or 0 without a scale")),
        };
        Ok(Gate { kinetics, scale })
    }

    /// The gate as the table that `from_table` reads: every number of it,
    /// to the bit.
    pub(crate) fn table(&self) -> Result<Vec<f64>, CoreError> {
        let (mode, numerator, base, funcs) = match &self.kinetics {
            Kinetics::InfTau { inf, tau } => (0.0, 0.0, 0.0, vec![*inf, *tau]),
            Kinetics::InfRates {
                inf,
                numerator,
                base,
                first,
                rest,
            } => {
                let mut funcs = vec![*inf, *first];
                funcs.extend_from_slice(rest);
                (1.0, *numerator, *base, funcs)
            }
            Kinetics::AlphaBeta { alpha, beta } => (2.0, 0.0, 0.0, vec![*alpha, *beta]),
        };
        let (scale, factor) = match self.scale {
            Scale::None => (0.0, 0.0),
            Scale::Times(k) => (1.0, k),
            Scale::Over(k) => (2.0, k),
        };
        // at most 5 + 9 * 6 numbers
        let mut table = vec![mode, scale, factor, numerator, base];
        for func in &funcs {
            table.extend_from_slice(&func.row());
        }
        Ok(table)
    }

    /// The steady state and the time constant [ms] at each voltage of `v`,
    /// into the first `v.len()` places of `c.inf` and `c.tau`.
    pub(crate) fn curves(&self, v: &[f64], c: &mut Columns) {
        let k = v.len();
        let (inf, tau, term) = (&mut c.inf[..k], &mut c.tau[..k], &mut c.term[..k]);
        match &self.kinetics {
            Kinetics::InfTau { inf: f, tau: g } => {
                f.values(v, inf);
                g.values(v, tau);
            }
            Kinetics::InfRates {
                inf: f,
                numerator,
                base,
                first,
                rest,
            } => {
                f.values(v, inf);
                first.values(v, tau);
                for func in rest {
                    func.values(v, term);
                    add(tau, term);
                }
                tau.iter_mut().for_each(|t| *t = numerator / *t + base);
            }
            Kinetics::AlphaBeta { alpha, beta } => {
                alpha.values(v, inf);
                beta.values(v, tau);
                for (a, b) in inf.iter_mut().zip(tau.iter_mut()) {
                    let sum = *a + *b;
                    (*a, *b) = (*a / sum, 1.0 / sum);
                }
            }
        }
        match self.scale {
            Scale::None => {}
            Scale::Times(k) => tau.iter_mut().for_each(|t| *t *= k),
            Scale::Over(k) => tau.iter_mut().for_each(|t| *t /= k),
        }
    }

    /// [`curves`](Self::curves) and the curves' slopes [per mV], into
    /// `c.d_inf` and `c.d_tau`.
    pub(crate) fn slopes(&self, v: &[f64], c: &mut Columns) {
        let k = v.len();
        let (inf, d_inf) = (&mut c.inf[..k], &mut c.d_inf[..k]);
        let (tau, d_tau) = (&mut c.tau[..k], &mut c.d_tau[..k]);
        let (term, d_term) = (&mut c.term[..k], &mut c.d_term[..k]);
        match &self.kinetics {
            Kinetics::InfTau { inf: f, tau: g } => {
                f.slopes(v, inf, d_inf);
                g.slopes(v, tau, d_tau);
            }
            Kinetics::InfRates {
                inf: f,
                numerator,
                base,
                first,
                rest,
            } => {
                f.slopes(v, inf, d_inf);
                first.slopes(v, tau, d_tau);
                for func in rest {
                    func.slopes(v, term, d_term);
                    add(tau, term);
                    add(d_tau, d_term);
                }
                for (s, ds) in tau.iter_mut().zip(d_tau.iter_mut()) {
                    // numerator / sum first: the sum's square can leave
                    // the range of a float where the slope does not
                    let over = numerator / *s;
                    let slope = flat(-over * (*ds / *s), *s);
                    (*s, *ds) = (over + base, slope);
                }
            }
            Kinetics::AlphaBeta { alpha, beta } => {
                alpha.slopes(v, inf, d_inf);
                beta.slopes(v, tau, d_tau);
                let rates = inf.iter_mut().zip(d_inf.iter_mut());
                for ((a, da), (b, db)) in rates.zip(tau.iter_mut().zip(d_tau.iter_mut())) {
                    let sum = *a + *b;
                    // each rate over the sum first: a product of two
                    // rates, or the sum's square, can leave the range of
                    // a float where the slopes do not
                    let (da_share, db_share) = (*da / sum, *db / sum);
                    let d_inf = da_share * (*b / sum) - *a / sum * db_share;
                    (*a, *b) = (*a / sum, 1.0 / sum);
                    let d_tau = -(da_share + db_share) * *b;
                    (*da, *db) = (flat(d_inf, sum), flat(d_tau, sum));
                }
            }
        }
        for (t, dt) in tau.iter_mut().zip(d_tau.iter_mut()) {
            match self.scale {
                Scale::None => {}
                Scale::Times(k) => (*t, *dt) = (k * *t, k * *dt),
                Scale::Over(k) => (*t, *dt) = (*t / k, *dt / k),
            }
        }
    }

    /// (x_inf(V) - x) / tau(V) for each voltage of `v` and gate of `x`.
    pub(crate) fn rates(&self, v: &[f64], x: &[f64], c: &mut Columns, out: &mut [f64]) {
        self.curves(v, c);
        let curves = c.inf.iter().zip(&c.tau);
        for ((o, x), (inf, tau)) in out.iter_mut().zip(x).zip(curves) {
            *o = (inf - x) / tau;
        }
    }
}

/// For the tests against Python: the steady state of a gate's table, its
/// time constant [ms] and the slopes of both [per mV] at the voltages `v`.
pub fn curves(table: &[f64], v: &[f64]) -> Result<[Vec<f64>; 4], CoreError> {
    let gate = Gate::from_table(table)?;
    let mut c = Columns::new(v.len())?;
    gate.curves(v, &mut c);
    let (inf, tau) = (copied(&c.inf)?, copied(&c.tau)?);
    gate.slopes(v, &mut c);
    Ok([inf, tau, c.d_inf, c.d_tau])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::core::tests::gating;
    use crate::core::{
        jac_a, jac_h, jac_m, jac_p, jac_u, jac_w, jac_z, rate_a, rate_h, rate_m, rate_p, rate_u,
        rate_w, rate_z, relax, Gating,
    };
    use crate::two_gate_h::tests::khurana;
    use crate::two_gate_h::{jac_b, rate_b, HTau};

    /// The numbers before a table's functions.
    const HEAD: usize = 5;

    /// Numbers from 0 to 1, the same on every run.
    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    pub(crate) fn sigmoid(base: f64, scale: f64, mid: f64, slope: f64) -> [f64; 6] {
        [1.0, base, scale, mid, slope, 1.0]
    }

    pub(crate) fn exponential(scale: f64, mid: f64, slope: f64) -> [f64; 6] {
        [2.0, scale, mid, slope, 0.0, 0.0]
    }

    fn linoid_row(scale: f64, mid: f64, slope: f64) -> [f64; 6] {
        [3.0, scale, mid, slope, 0.0, 0.0]
    }

    pub(crate) fn table(head: [f64; 5], funcs: &[[f64; 6]]) -> Vec<f64> {
        [&head[..], funcs.as_flattened()].concat()
    }

    /// Today's gates m, h, p, w, z, a and u as tables, from the constants
    /// of `core.rs`; `vhalf` is a compartment's sodium midpoint.
    pub(crate) fn today(c: &Gating, vhalf: f64) -> [Vec<f64>; 7] {
        let inf = |v: f64, k: f64| sigmoid(0.0, 1.0, -v, k);
        let rates = |a: f64, va: f64, ka: f64, b: f64, vb: f64, kb: f64| {
            [exponential(a, -va, ka), exponential(b, -vb, -kb)]
        };
        let [p1, p2] = rates(c.taup_a, c.taup_v, c.taup_ka, c.taup_b, c.taup_v, c.taup_kb);
        let [w1, w2] = rates(c.tauw_a, c.tauw_v, c.tauw_ka, c.tauw_b, c.tauw_v, c.tauw_kb);
        let [z1, z2] = rates(c.tauz_a, c.tauz_va, c.tauz_ka, 1.0, c.tauz_vb, c.tauz_kb);
        let m_tau = sigmoid(c.taum_a, c.taum_b, c.taum_v, -c.taum_k);
        let h_tau = sigmoid(c.tauh_a, c.tauh_b, c.tauh_v, -c.tauh_k);
        let z_inf = sigmoid(c.zinf_floor, 1.0 - c.zinf_floor, -c.zinf_v, c.zinf_k);
        let a_tau = [4.0, c.taua_c, c.taua_a, -c.taua_v, c.taua_k, 0.0];
        let (u_mid, r, k) = (-c.tauu_v, c.tauu_r, c.tauu_k);
        [
            table(
                [0.0, 2.0, c.taum_div, 0.0, 0.0],
                &[inf(c.minf_v, c.minf_k), m_tau],
            ),
            table(
                [0.0, 2.0, c.tauh_div, 0.0, 0.0],
                &[inf(vhalf, c.hinf_k), h_tau],
            ),
            table(
                [1.0, 1.0, c.taup_temp, c.taup_num, c.taup_c],
                &[inf(c.pinf_v, -c.pinf_k), p1, p2],
            ),
            table(
                [1.0, 0.0, 0.0, c.tauw_num, c.tauw_c],
                &[inf(c.winf_v, c.winf_k), w1, w2],
            ),
            table([1.0, 0.0, 0.0, c.tauz_num, c.tauz_c], &[z_inf, z1, z2]),
            table(
                [0.0, 1.0, c.taua_temp, 0.0, 0.0],
                &[inf(c.ainf_v, 1.0 / c.ainf_k), a_tau],
            ),
            table(
                [2.0, 1.0, c.tauu_temp, 0.0, 0.0],
                &[linoid_row(r, u_mid, k), linoid_row(-r, u_mid, -k)],
            ),
        ]
    }

    /// A gate of the two-gate h current as a table (`two_gate_h::rate_b`).
    pub(crate) fn two_gate(c: &Gating, t: &HTau) -> Vec<f64> {
        let rates = [
            linoid_row(t.a, t.v_a, t.k_a),
            exponential(t.b, t.v_b, -t.k_b),
        ];
        let inf = sigmoid(0.0, 1.0, -c.ainf_v, 1.0 / c.ainf_k);
        table([1.0, 0.0, 0.0, t.num, 0.0], &[inf, rates[0], rates[1]])
    }

    /// -200 to +100 mV, the range of a file's curves, every `step` mV.
    fn grid(step: f64) -> Vec<f64> {
        let count = (300.0 / step) as usize;
        (0..=count).map(|i| -200.0 + step * i as f64).collect()
    }

    /// Holds a table's rates and slopes to `core.rs`'s on the grid: a rate
    /// to 1e-12 of 1 / tau, its slope by V to 1e-12 of the largest on the
    /// grid, and its slope by x to 1e-12 of itself.
    fn same_as_core(
        table: &[f64],
        rate: impl Fn(f64, f64) -> f64,
        jac: impl Fn(f64, f64) -> (f64, f64),
    ) {
        let gate = Gate::from_table(table).unwrap();
        let v = grid(0.1);
        let mut c = Columns::new(v.len()).unwrap();
        let mut out = vec![0.0; v.len()];
        for x in [0.0, 0.3, 1.0] {
            gate.rates(&v, &vec![x; v.len()], &mut c, &mut out);
            let (inf, tau) = (c.inf.clone(), c.tau.clone());
            gate.slopes(&v, &mut c);
            let want: Vec<_> = v.iter().map(|&v| jac(v, x)).collect();
            let top = want.iter().fold(0.0f64, |top, w| top.max(w.0.abs()));
            for (i, &v) in v.iter().enumerate() {
                let per_tau = rate(v, 0.0) - rate(v, 1.0);
                assert!((out[i] - rate(v, x)).abs() <= 1e-12 * per_tau, "{v} {x}");
                // the curves of the slopes are those of the rates
                assert!((c.inf[i] - inf[i]).abs() <= 1e-14, "{v}");
                assert!((c.tau[i] - tau[i]).abs() <= 1e-14 * tau[i], "{v}");
                let got = relax(c.inf[i], c.d_inf[i], x, c.tau[i], c.d_tau[i]);
                assert!((got.0 - want[i].0).abs() <= 1e-12 * top, "{v} {x}");
                assert!((got.1 - want[i].1).abs() <= 1e-12 * per_tau, "{v} {x}");
            }
        }
    }

    #[test]
    fn todays_gates_have_the_rates_and_slopes_of_core_rs() {
        let c = &gating();
        let [m, h, p, w, z, a, u] = today(c, 62.5);
        same_as_core(&m, |v, x| rate_m(c, v, x), |v, x| jac_m(c, v, x));
        same_as_core(
            &h,
            |v, x| rate_h(c, v, 62.5, x),
            |v, x| jac_h(c, v, 62.5, x),
        );
        same_as_core(&p, |v, x| rate_p(c, v, x), |v, x| jac_p(c, v, x));
        same_as_core(&w, |v, x| rate_w(c, v, x), |v, x| jac_w(c, v, x));
        same_as_core(&z, |v, x| rate_z(c, v, x), |v, x| jac_z(c, v, x));
        same_as_core(&a, |v, x| rate_a(c, v, x), |v, x| jac_a(c, v, x));
        same_as_core(&u, |v, x| rate_u(c, v, x), |v, x| jac_u(c, v, x));
        for t in [khurana().fast, khurana().slow] {
            let b = two_gate(c, &t);
            same_as_core(&b, |v, x| rate_b(c, &t, v, x), |v, x| jac_b(c, &t, v, x));
        }
    }

    /// Gates with every function and every mode, both signs of slope and a
    /// power that is not 1, for the checks that need no `core.rs`.
    fn every_kind() -> Vec<Vec<f64>> {
        let c = gating();
        let power = |p: f64, slope: f64| [1.0, 0.1, 0.8, -45.0, slope, p];
        let bump = [4.0, 79.0, 417.0, -61.5, 800.0, 0.0];
        let flat = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        let mut all = today(&c, 62.5).to_vec();
        all.push(two_gate(&c, &khurana().slow));
        all.push(table([0.0, 2.0, 2.0, 0.0, 0.0], &[power(3.0, -7.0), bump]));
        all.push(table(
            [1.0, 1.0, 0.7, 12.0, 1.0],
            &[
                power(0.5, 9.0),
                flat,
                linoid_row(0.01, -30.0, 9.0),
                linoid_row(-0.02, -55.0, -12.0),
                exponential(2.0, -40.0, 15.0),
            ],
        ));
        all.push(table(
            [2.0, 0.0, 0.0, 0.0, 0.0],
            &[exponential(0.1, -40.0, 12.0), power(2.0, 8.0)],
        ));
        all
    }

    #[test]
    fn slopes_are_those_of_finite_differences() {
        let step = 1e-3;
        let mut v = grid(0.7);
        // at and beside the zero points of the linoids
        for mid in [-30.0, -55.0, -59.0] {
            v.extend([-2e-3, -1e-6, 0.0, 1e-6, 2e-3].map(|d| mid + d));
        }
        let up: Vec<f64> = v.iter().map(|v| v + step).collect();
        let down: Vec<f64> = v.iter().map(|v| v - step).collect();
        for table in every_kind() {
            let [inf, tau, d_inf, d_tau] = curves(&table, &v).unwrap();
            let ([inf_up, tau_up, ..], [inf_down, tau_down, ..]) =
                (curves(&table, &up).unwrap(), curves(&table, &down).unwrap());
            for i in 0..v.len() {
                for (y, d, above, below) in [
                    (inf[i], d_inf[i], inf_up[i], inf_down[i]),
                    (tau[i], d_tau[i], tau_up[i], tau_down[i]),
                ] {
                    let fd = (above - below) / (2.0 * step);
                    let room = 1e-6 * (d.abs() + y.abs());
                    assert!((fd - d).abs() <= room, "{} mV: {fd} {d}", v[i]);
                }
            }
        }
    }

    /// The curves of one function, as the steady state of a gate.
    fn one(f: [f64; 6], v: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let gate = table([0.0; 5], &[f, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]);
        let [y, _, d, _] = curves(&gate, v).unwrap();
        (y, d)
    }

    #[test]
    fn a_linoid_is_right_at_its_zero_point_and_beside_it() {
        for slope in [9.0, -9.0] {
            let d = [0.0, 1e-12, -1e-12, 1e-9, -1e-9, 1e-6, -1e-6, 1e-4, -1e-4];
            let v = d.map(|d| -30.0 + d);
            let (y, dy) = one(linoid_row(0.3, -30.0, slope), &v);
            for (i, &v) in v.iter().enumerate() {
                // the series of x / (1 - exp(-x)) and of its slope
                let x = (v + 30.0) / slope;
                let want = 0.3 * slope * (1.0 + x / 2.0 + x * x / 12.0);
                assert!((y[i] - want).abs() <= 1e-12 * want.abs(), "{v}");
                let want = 0.3 * (0.5 + x / 6.0);
                assert!((dy[i] - want).abs() <= 1e-12 * want, "{v}");
            }
        }
    }

    #[test]
    fn exponents_that_overflow_or_underflow_give_the_limits() {
        let v = [-100.0, 100.0];
        let top = 2.0 * 650f64.exp();
        // with d / slope = -1000 and +1000: (function, values, slopes)
        let cases = [
            ([1.0, 0.2, 0.7, 0.0, 0.1, 1.0], [0.9, 0.2], [0.0, 0.0]),
            ([1.0, 0.2, 0.7, 0.0, -0.1, 2.5], [0.2, 0.9], [0.0, 0.0]),
            (exponential(2.0, 0.0, 0.1), [0.0, top], [0.0, 0.0]),
            (exponential(2.0, 0.0, -0.1), [top, 0.0], [0.0, 0.0]),
            ([4.0, 0.2, 0.7, 0.0, 1e-3, 0.0], [0.2, 0.2], [0.0, 0.0]),
            (
                linoid_row(0.3, 0.0, 0.1),
                [30.0 * (-650f64).exp(), 30.0],
                [-0.3 * (-650f64).exp(), 0.3],
            ),
        ];
        for (f, want, d_want) in cases {
            let (y, d) = one(f, &v);
            for i in 0..2 {
                assert!((y[i] - want[i]).abs() <= 1e-15 * want[i].abs(), "{f:?}");
                assert!((d[i] - d_want[i]).abs() <= 1e-15 * d_want[i].abs(), "{f:?}");
            }
        }
        // and nothing is NaN or infinite on the way there
        for slope in [0.1, -0.1] {
            for f in [
                [1.0, 0.2, 0.7, -50.0, slope, 2.5],
                exponential(0.7, -50.0, slope),
                linoid_row(0.7, -50.0, slope),
            ] {
                let (y, d) = one(f, &grid(0.01));
                assert!(y.iter().chain(&d).all(|y| y.is_finite()), "{f:?}");
            }
        }
    }

    fn near(got: f64, want: f64, share: f64, what: &str) {
        assert!(
            (got - want).abs() <= share * want.abs(),
            "{what}: {got} {want}"
        );
    }

    #[test]
    fn slopes_hold_where_a_square_or_a_product_leaves_the_range() {
        // alpha = exp((V + 50) / 15) and beta = exp((V + 50) / 15.1), far
        // out: x_inf = 1 / (1 + r) with r = beta / alpha = exp(-c (V + 50))
        let rates = [exponential(1.0, -50.0, 15.0), exponential(1.0, -50.0, 15.1)];
        let gate = table([2.0, 0.0, 0.0, 0.0, 0.0], &rates);
        let v = [-6000.0, 6000.0];
        let [_, tau, d_inf, d_tau] = curves(&gate, &v).unwrap();
        for i in 0..2 {
            let c = 1.0 / 15.0 - 1.0 / 15.1;
            let r = (-c * (v[i] + 50.0)).exp();
            near(d_inf[i], c * r / ((1.0 + r) * (1.0 + r)), 1e-10, "x_inf");
            let want = -tau[i] * (1.0 / 15.0 + r / 15.1) / (1.0 + r);
            near(d_tau[i], want, 1e-12, "tau of rates");
        }
        // tau = 1e9 / exp((V + 200) / 0.5) + 1: the slope is -2e9 / exp
        let sum = exponential(1.0, -200.0, 0.5);
        let gate = table(
            [1.0, 0.0, 0.0, 1e9, 1.0],
            &[sigmoid(0.0, 1.0, 0.0, 5.0), sum],
        );
        let v = [0.0, 50.0, 100.0];
        let [_, _, _, d_tau] = curves(&gate, &v).unwrap();
        for i in 0..3 {
            let want = -2e9 / ((v[i] + 200.0) / 0.5).exp();
            near(d_tau[i], want, 1e-12, "tau of a sum");
        }
        // a steep gate of the two-gate h current, 400 slopes below the
        // zero point of its linoid: tau is 2.6e175 ms
        let steep = HTau::from([1e4, 1.0, 100.0, 0.5, 0.0, 100.0, 0.5]);
        let gate = two_gate(&gating(), &steep);
        let [_, tau, _, d_tau] = curves(&gate, &[-100.0]).unwrap();
        assert!(tau[0] > 1e175 && tau[0] < 1e176);
        let want = -tau[0] * dlog_linoid(-400.0) / 0.5;
        near(d_tau[0], want, 1e-12, "tau of a steep gate");
    }

    #[test]
    fn a_narrow_bump_far_away_has_a_slope_of_0() {
        for (width, v) in [(1e-6, 1e305), (1e-307, 10.0)] {
            let v = [-v, v];
            let (y, d) = one([4.0, 1.0, 1.0, 0.0, width, 0.0], &v);
            assert_eq!((y, d), (vec![1.0; 2], vec![0.0; 2]), "{width}");
        }
    }

    #[test]
    fn a_voltage_that_is_no_number_gives_no_number() {
        let v = [f64::NAN];
        for f in [
            sigmoid(0.2, 0.7, -50.0, 9.0),
            [1.0, 0.2, 0.7, -50.0, 9.0, 2.5],
            exponential(2.0, 0.0, 10.0),
            exponential(2.0, 0.0, -10.0),
            linoid_row(0.3, -30.0, 9.0),
            [4.0, 0.2, 0.7, -50.0, 800.0, 0.0],
        ] {
            let (y, d) = one(f, &v);
            assert!(y[0].is_nan() && d[0].is_nan(), "{f:?}: {y:?} {d:?}");
            let mut columns = Columns::new(1).unwrap();
            let gate = table([0.0; 5], &[f, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]);
            let gate = Gate::from_table(&gate).unwrap();
            gate.curves(&v, &mut columns);
            assert!(columns.inf[0].is_nan(), "{f:?}");
        }
        // two_gate_h.rs holds its exponent the same way, but its linoid
        // carries the voltage too: the rate is no number there either
        let (c, tau) = (gating(), khurana().fast);
        assert!(rate_b(&c, &tau, f64::NAN, 0.5).is_nan());
        assert!(jac_b(&c, &tau, f64::NAN, 0.5).0.is_nan());
    }

    #[test]
    fn a_gate_gives_back_its_table_to_the_bit() {
        let mut tables = every_kind();
        tables.extend(today(&gating(), 62.5));
        for table in &tables {
            let back = Gate::from_table(table).unwrap().table().unwrap();
            assert_eq!(&back, table);
        }
    }

    #[test]
    fn a_wrong_table_is_an_error_and_never_a_panic() {
        let good = every_kind();
        let refused = |t: &[f64]| assert!(Gate::from_table(t).is_err(), "{t:?}");
        for table in &good {
            assert!(Gate::from_table(table).is_ok());
            // cut short, and a number that is none
            for len in (0..table.len()).filter(|len| (*len + 1) % WIDTH != 0) {
                refused(&table[..len]);
            }
            for i in 0..table.len() {
                for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut t = table.clone();
                    t[i] = x;
                    refused(&t);
                }
            }
        }
        // [place, value] in today's m gate (inf_tau) and w gate (inf_rates)
        let [m, _, _, w, ..] = today(&gating(), 62.5);
        let m_wrong = [
            (0, 3.0), // no such mode
            (0, 0.5), // not whole
            (0, -1.0),
            (0, 1.0), // inf_rates without a numerator
            (1, 3.0), // no such scale
            (1, 0.0), // a factor without a scale
            (2, 0.0), // a scale without a factor
            (2, -3.0),
            (3, 1.0), // a numerator that inf_tau does not use
            (4, 1.0),
            (5, 5.0),  // no such function
            (5, 0.0),  // a constant with numbers after its value
            (9, 0.0),  // a slope of 0
            (10, 0.0), // a power of 0
            (10, -1.0),
        ];
        let w_wrong = [(0, 0.0), (0, 2.0), (3, 0.0), (4, -1.0), (2, 2.0)];
        for (table, wrong) in [(&m, &m_wrong[..]), (&w, &w_wrong[..])] {
            for &(place, value) in wrong {
                let mut t = table.clone();
                t[place] = value;
                refused(&t);
            }
        }
        let mut wide = sigmoid(0.0, 1.0, 0.0, 5.0);
        (wide[0], wide[4]) = (4.0, 0.0); // a Gaussian of width 0
        refused(&table([0.0; 5], &[wide, wide]));
        // a third function for inf_tau, and a tenth for inf_rates
        refused(&[&m[..], &m[HEAD..HEAD + WIDTH]].concat());
        let row = &w[HEAD..HEAD + WIDTH];
        refused(&[&w[..], &row.repeat(7)].concat());
        assert!(Gate::from_table(&[&w[..], &row.repeat(6)].concat()).is_ok());
        // tables of chance: an error or a gate whose curves can be asked for
        let mut rng = Rng(615);
        let odd = [f64::NAN, f64::INFINITY, -1.0, 0.5, 1e308, -1e-300];
        let v = grid(25.0);
        for _ in 0..20_000 {
            let len = (rng.next() * 70.0) as usize;
            let number = |rng: &mut Rng| match (rng.next() * 12.0) as usize {
                pick @ 0..=5 => pick as f64,
                pick @ 6..=8 if rng.next() < 0.1 => odd[pick - 6 + (rng.next() * 4.0) as usize],
                _ => 40.0 * rng.next() - 20.0,
            };
            let t: Vec<f64> = (0..len).map(|_| number(&mut rng)).collect();
            if Gate::from_table(&t).is_ok() {
                let [inf, ..] = curves(&t, &v).unwrap();
                assert_eq!(inf.len(), v.len());
            }
        }
    }
}
