//! The right-hand side of msoaxon's 45-compartment model, in plain Rust.
//!
//! Origin: the MATLAB files `msoAxon.m`, `Constants.m` and `Synaptic.m` of
//! msoaxon 1.x, built by JJ Balisanyuka-Smith and Madison Shoraka during a
//! summer research internship supervised by Joshua H. Goldwyn, after Lehnert
//! et al. 2014 (J Neurosci 34:5370).
//!
//! No pyo3 here: `lib.rs` is the thin Python binding. A Rust integrator
//! builds a [`MultiRhs`] from [`Params`] and a [`StimSpec`], calls
//! [`MultiRhs::eval`], asks [`tree_jac_sparsity`] for the Jacobian pattern
//! and [`MultiRhs::jacobian`] for its values.
//!
//! A port of the numpy equations of msoaxon 1.x, which `tests/reference`
//! repeats and the tests hold it to (the gating functions are also in
//! `msoaxon.constants`). Every expression keeps numpy's floating-point
//! evaluation order, but the results are not numpy's to the last bit (#589):
//!
//! * the gates' exponentials are `vexp::Lanes`, not the system's `exp`, and
//!   `m**4` is two squarings (`fourth`), not libm's `pow`. Both let the
//!   compiler compute several compartments at once.
//! * Nothing is reordered, and nothing is fused except where numpy's own
//!   compiled code is (`np.interp`'s line on arm64, see `line`).
//!
//! `eval` and `jacobian` are built twice on x86-64, for its baseline and for
//! AVX2, and pick one as they run. Both give the same bits.
//!
//! This file has no model number of its own: the reversal potentials and the
//! gating kinetics' constants come from the caller (see `Gating`; Python
//! passes them from `_fast._gating()`), so a change to `multi.py` or
//! `constants.py` reaches it. What stays here is structure: the exponents
//! (`m**4`), the `1.0`s and the unit conversions.

use crate::consts::{
    EPSG_NEAR, EPSG_T_FLOOR, ONSET_DECAY, ONSET_LEAST, ONSET_STEP, RAMP_RISE, SINE_STEPS,
};
use crate::integrate;
use crate::two_gate_h::{jac_b, rate_b, TwoGateH};
use crate::vexp::{Lanes, Math};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// Declares `Gating`, one `f64` per name, and its constructor from the dict
/// that `_fast._gating()` passes. Each field is named for the
/// `msoaxon.constants` function (or `multi` constant) its number belongs to;
/// the Python side lists the same names with the values and their sources.
macro_rules! gating {
    ($($(#[$doc:meta])* $field:ident),* $(,)?) => {
        /// The constants of the currents and the gating kinetics.
        #[derive(Clone, Debug)]
        pub struct Gating {
            $($(#[$doc])* pub $field: f64,)*
        }

        impl Gating {
            /// Every name `from_map` reads: the fields.
            pub const NAMES: &'static [&'static str] = &[$(stringify!($field)),*];

            /// Reads every field from `map`; a missing or unknown name is an
            /// error, so a typo on either side cannot go unnoticed.
            pub fn from_map(map: &HashMap<String, f64>) -> Result<Self, CoreError> {
                const NAMES: &[&str] = Gating::NAMES;
                if let Some(name) = map.keys().find(|k| !NAMES.contains(&k.as_str())) {
                    return Err(CoreError::new(format!(
                        "unknown gating constant {name:?}"
                    )));
                }
                let get = |name: &str| {
                    map.get(name).copied().ok_or_else(|| {
                        CoreError::new(format!("missing gating constant {name:?}"))
                    })
                };
                Ok(Gating {
                    $($field: get(stringify!($field))?,)*
                })
            }
        }
    };
}

gating! {
    /// `multi.V_NA`, `V_K`, `V_H`: the reversal potentials [mV].
    v_na, v_k, v_h,
    /// `na_open`: the inactivating fraction and the floor, 0.993 h + 0.007.
    na_open_h, na_open_floor,
    /// `minf`: (V + v) / k.
    minf_v, minf_k,
    /// `taum`: (a + b / (1 + exp((v - V) / k))) / div.
    taum_a, taum_b, taum_v, taum_k, taum_div,
    /// `hinf`: (V + vhalf) / k, with vhalf per compartment.
    hinf_k,
    /// `tauh`: (a + b / (1 + exp((v - V) / k))) / div.
    tauh_a, tauh_b, tauh_v, tauh_k, tauh_div,
    /// `pinf`: 1 / (1 + exp(-(V + v) / k)).
    pinf_v, pinf_k,
    /// `p_open`: the KHT open fraction is p^power, 1 or 2 (#246).
    kht_power,
    /// `taup`: temp * (num / (a exp((V + v) / ka) + b exp(-(V + v) / kb)) + c).
    taup_temp, taup_num, taup_a, taup_ka, taup_b, taup_kb, taup_v, taup_c,
    /// `winf`: (V + v) / k.
    winf_v, winf_k,
    /// `tauw`: num / (a exp((V + v) / ka) + b exp(-(V + v) / kb)) + c.
    tauw_num, tauw_a, tauw_ka, tauw_b, tauw_kb, tauw_v, tauw_c,
    /// `zinf`: (1 - floor) / (1 + exp((V + v) / k)) + floor.
    zinf_floor, zinf_v, zinf_k,
    /// `tauz`: num / (a exp((V + va) / ka) + exp(-(V + vb) / kb)) + c.
    tauz_num, tauz_a, tauz_va, tauz_ka, tauz_vb, tauz_kb, tauz_c,
    /// `ainf`: 1 / (1 + exp(k (V + v))).
    ainf_k, ainf_v,
    /// `taua`: temp * (c + a exp(-(V + v)^2 / k)).
    taua_temp, taua_c, taua_a, taua_v, taua_k,
    /// `uinf` (M-type K, #85): 1 / (1 + exp(-(V + v) / k)).
    uinf_v, uinf_k,
    /// `tauu`: temp * (d / (r x (2 - d))), x = |V + v|,
    /// d = -expm1(-x / k) = 1 - exp(-x / k); temp / (2 r k) at x = 0.
    tauu_temp, tauu_r, tauu_v, tauu_k,
}

// The gating kinetics of `msoaxon.constants`, shared by both models. Each
// `rate_*` is a gate's (x_inf(V) - x) / tau(V) in numpy's float order (bit-
// pinned); each `jac_*` its derivatives (d/dV, d/dx), which are not.

#[inline(always)]
pub(crate) fn rate_m<E: Math>(c: &Gating, v: f64, x: f64) -> f64 {
    let inf = 1.0 / (1.0 + E::exp((v + c.minf_v) / c.minf_k));
    let tau = (c.taum_a + (c.taum_b / (1.0 + E::exp((c.taum_v - v) / c.taum_k)))) / c.taum_div;
    (inf - x) / tau
}

/// `vhalf` is the compartment's own inactivation midpoint.
#[inline(always)]
pub(crate) fn rate_h<E: Math>(c: &Gating, v: f64, vhalf: f64, x: f64) -> f64 {
    let inf = 1.0 / (1.0 + E::exp((v + vhalf) / c.hinf_k));
    let tau = (c.tauh_a + (c.tauh_b / (1.0 + E::exp((c.tauh_v - v) / c.tauh_k)))) / c.tauh_div;
    (inf - x) / tau
}

#[inline(always)]
pub(crate) fn rate_p<E: Math>(c: &Gating, v: f64, x: f64) -> f64 {
    let inf = 1.0 / (1.0 + E::exp(-(v + c.pinf_v) / c.pinf_k));
    let tau = c.taup_temp
        * (c.taup_num
            / (c.taup_a * E::exp((v + c.taup_v) / c.taup_ka)
                + c.taup_b * E::exp(-(v + c.taup_v) / c.taup_kb))
            + c.taup_c);
    (inf - x) / tau
}

/// `constants.p_open`: the KHT open fraction, p or p * p.
#[inline(always)]
pub(crate) fn open_p(c: &Gating, p: f64) -> f64 {
    if c.kht_power == 2.0 {
        p * p
    } else {
        p
    }
}

/// The derivative of [`open_p`] with respect to p.
#[inline(always)]
pub(crate) fn d_open_p(c: &Gating, p: f64) -> f64 {
    if c.kht_power == 2.0 {
        2.0 * p
    } else {
        1.0
    }
}

#[inline(always)]
pub(crate) fn rate_w<E: Math>(c: &Gating, v: f64, x: f64) -> f64 {
    let inf = 1.0 / (1.0 + E::exp((v + c.winf_v) / c.winf_k));
    let tau = c.tauw_num
        / (c.tauw_a * E::exp((v + c.tauw_v) / c.tauw_ka)
            + c.tauw_b * E::exp(-(v + c.tauw_v) / c.tauw_kb))
        + c.tauw_c;
    (inf - x) / tau
}

#[inline(always)]
fn rate_z<E: Math>(c: &Gating, v: f64, x: f64) -> f64 {
    let inf = (1.0 - c.zinf_floor) / (1.0 + E::exp((v + c.zinf_v) / c.zinf_k)) + c.zinf_floor;
    let tau = c.tauz_num
        / (c.tauz_a * E::exp((v + c.tauz_va) / c.tauz_ka) + E::exp(-(v + c.tauz_vb) / c.tauz_kb))
        + c.tauz_c;
    (inf - x) / tau
}

/// `(V + 61.5) ** 2` on numpy's arrays is s * s; `two.rs` has the scalar
/// (libm pow) form.
#[inline(always)]
fn rate_a<E: Math>(c: &Gating, v: f64, x: f64) -> f64 {
    let inf = 1.0 / (1.0 + E::exp(c.ainf_k * (v + c.ainf_v)));
    let s = v + c.taua_v;
    let tau = c.taua_temp * (c.taua_c + c.taua_a * E::exp(-(s * s) / c.taua_k));
    (inf - x) / tau
}

/// The M gate (#85); it moves with KLT's w.
#[inline(always)]
pub(crate) fn rate_u<E: Math>(c: &Gating, v: f64, u: f64) -> f64 {
    let inf = 1.0 / (1.0 + E::exp(-(v + c.uinf_v) / c.uinf_k));
    (inf - u) / tau_u::<E>(c, v)
}

#[inline(always)]
fn tau_u<E: Math>(c: &Gating, v: f64) -> f64 {
    let x = (v + c.tauu_v).abs();
    let d = -E::exp_m1(-x / c.tauu_k);
    if x == 0.0 {
        c.tauu_temp / (2.0 * c.tauu_r * c.tauu_k)
    } else {
        c.tauu_temp * (d / (c.tauu_r * x * (2.0 - d)))
    }
}

#[inline(always)]
pub(crate) fn jac_m<E: Math>(c: &Gating, v: f64, x: f64) -> (f64, f64) {
    let (inf, ds) = logistic::<E>((v + c.minf_v) / c.minf_k);
    let (q, dq) = logistic::<E>((c.taum_v - v) / c.taum_k);
    let tau = (c.taum_a + c.taum_b * q) / c.taum_div;
    let d_tau = c.taum_b * (-dq / c.taum_k) / c.taum_div;
    relax(inf, ds / c.minf_k, x, tau, d_tau)
}

#[inline(always)]
pub(crate) fn jac_h<E: Math>(c: &Gating, v: f64, vhalf: f64, x: f64) -> (f64, f64) {
    let (inf, ds) = logistic::<E>((v + vhalf) / c.hinf_k);
    let (q, dq) = logistic::<E>((c.tauh_v - v) / c.tauh_k);
    let tau = (c.tauh_a + c.tauh_b * q) / c.tauh_div;
    let d_tau = c.tauh_b * (-dq / c.tauh_k) / c.tauh_div;
    relax(inf, ds / c.hinf_k, x, tau, d_tau)
}

#[inline(always)]
pub(crate) fn jac_p<E: Math>(c: &Gating, v: f64, x: f64) -> (f64, f64) {
    let (inf, ds) = logistic::<E>(-(v + c.pinf_v) / c.pinf_k);
    let s = v + c.taup_v;
    let (e1, e2) = (E::exp(s / c.taup_ka), E::exp(-s / c.taup_kb));
    let d = c.taup_a * e1 + c.taup_b * e2;
    let d_d = c.taup_a * e1 / c.taup_ka - c.taup_b * e2 / c.taup_kb;
    let tau = c.taup_temp * (c.taup_num / d + c.taup_c);
    let d_tau = finite_over(-c.taup_temp * c.taup_num * d_d, d);
    relax(inf, -ds / c.pinf_k, x, tau, d_tau)
}

#[inline(always)]
pub(crate) fn jac_w<E: Math>(c: &Gating, v: f64, x: f64) -> (f64, f64) {
    let (inf, ds) = logistic::<E>((v + c.winf_v) / c.winf_k);
    let s = v + c.tauw_v;
    let (e1, e2) = (E::exp(s / c.tauw_ka), E::exp(-s / c.tauw_kb));
    let d = c.tauw_a * e1 + c.tauw_b * e2;
    let d_d = c.tauw_a * e1 / c.tauw_ka - c.tauw_b * e2 / c.tauw_kb;
    let tau = c.tauw_num / d + c.tauw_c;
    relax(
        inf,
        ds / c.winf_k,
        x,
        tau,
        finite_over(-c.tauw_num * d_d, d),
    )
}

#[inline(always)]
fn jac_z<E: Math>(c: &Gating, v: f64, x: f64) -> (f64, f64) {
    let (s, ds) = logistic::<E>((v + c.zinf_v) / c.zinf_k);
    let inf = (1.0 - c.zinf_floor) * s + c.zinf_floor;
    let d_inf = (1.0 - c.zinf_floor) * ds / c.zinf_k;
    let e1 = E::exp((v + c.tauz_va) / c.tauz_ka);
    let e2 = E::exp(-(v + c.tauz_vb) / c.tauz_kb);
    let d = c.tauz_a * e1 + e2;
    let d_d = c.tauz_a * e1 / c.tauz_ka - e2 / c.tauz_kb;
    let tau = c.tauz_num / d + c.tauz_c;
    relax(inf, d_inf, x, tau, finite_over(-c.tauz_num * d_d, d))
}

#[inline(always)]
pub(crate) fn jac_a<E: Math>(c: &Gating, v: f64, x: f64) -> (f64, f64) {
    let (inf, ds) = logistic::<E>(c.ainf_k * (v + c.ainf_v));
    let s = v + c.taua_v;
    let bump = c.taua_a * E::exp(-(s * s) / c.taua_k);
    let tau = c.taua_temp * (c.taua_c + bump);
    let d_tau = c.taua_temp * bump * (-2.0 * s / c.taua_k);
    relax(inf, ds * c.ainf_k, x, tau, d_tau)
}

/// tau_u = temp / r * f(|s|) with f(x) = tanh(x / 2k) / x and s = V + v,
/// so d tau_u / dV = temp / r * f'(|s|) sign(s), with f'(x) = (2 x e /
/// (k (1 + e)^2) - (1 - e) / (1 + e)) / x^2; f is even and smooth, so the
/// derivative is 0 at s = 0.
#[inline(always)]
pub(crate) fn jac_u<E: Math>(c: &Gating, v: f64, u: f64) -> (f64, f64) {
    let (inf, ds) = logistic::<E>(-(v + c.uinf_v) / c.uinf_k);
    let s = v + c.tauu_v;
    let x = s.abs();
    let tau = tau_u::<E>(c, v);
    let d_tau = if x == 0.0 {
        0.0
    } else {
        let d = -E::exp_m1(-x / c.tauu_k);
        let (e, sum) = (1.0 - d, 2.0 - d);
        let df = (2.0 * x * e / (c.tauu_k * sum * sum) - d / sum) / (x * x);
        c.tauu_temp / c.tauu_r * df * s.signum()
    };
    relax(inf, -ds / c.uinf_k, u, tau, d_tau)
}

/// The unitary EPSG waveform (`synaptic.epsg_unitary`).
///
/// `inv_peak` is `1 / peak` as Python computes it: `1 / 0.21317` for the
/// default kinetics, else from the exact peak.
#[derive(Clone, Copy, Debug)]
pub struct Epsg {
    pub inv_peak: f64,
    pub decay: f64,
    pub rise: f64,
}

impl From<(f64, f64, f64)> for Epsg {
    /// From `(1 / peak, decay, rise)`, the binding's `epsg` tuple.
    fn from((inv_peak, decay, rise): (f64, f64, f64)) -> Self {
        Epsg {
            inv_peak,
            decay,
            rise,
        }
    }
}

/// A numpy boolean mask as a float: 1.0 where `c` holds, else 0.0.
#[inline]
pub(crate) fn on(c: bool) -> f64 {
    if c {
        1.0
    } else {
        0.0
    }
}

impl Epsg {
    #[inline]
    pub(crate) fn unitary(&self, t: f64) -> f64 {
        let pos = on(t > 0.0);
        let (rise, decay) = (self.rise, self.decay);
        // Far before onset the exponentials overflow and 0 * inf is NaN;
        // like the Python (synaptic.epsg_floor), they see t no lower than
        // -1, or than minus the shorter time constant if that is higher (the
        // product is already 0 there, and its sign is kept). NaN passes
        // through.
        let floor = EPSG_T_FLOOR.max(-rise.min(decay));
        let te = if t < floor { floor } else { t };
        // near pairs (synaptic.epsg_near) factor out the slower exponential:
        // their plain difference loses its digits to cancellation, and
        // factoring out the faster one would overflow exp_m1
        let diff = if (decay - rise).abs() < EPSG_NEAR * rise.min(decay) {
            let d = decay - rise;
            let rate = d.abs() / rise / decay;
            -(-te / rise.max(decay)).exp() * (-te * rate).exp_m1() * d.signum()
        } else {
            (-te / decay).exp() - (-te / rise).exp()
        };
        (self.inv_peak * pos) * diff
    }

    /// The EPSG pair's waveform `te` after the first onset: one EPSG from
    /// 0, the second from `td`.
    #[inline]
    pub(crate) fn pair(&self, te: f64, td: f64) -> f64 {
        on(te >= 0.0) * self.unitary(te) + on(te >= td) * self.unitary(te - td)
    }
}

/// What a stimulus bounds in the steps of a segment (deep review B1).
///
/// `first`: the first step's longest length; `within`: every step's.
/// Infinite where the stimulus bounds nothing. At the default tolerance the
/// steps taken stay far inside both, so the bounds change no run there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepBound {
    pub first: f64,
    pub within: f64,
}

impl StepBound {
    /// No bound.
    pub const NONE: StepBound = StepBound {
        first: f64::INFINITY,
        within: f64::INFINITY,
    };

    /// With an EPSG waveform `w` starting at `onset`: where that is the
    /// segment's start `t0` (to rounding) or inside it, the first step ends
    /// at most ONSET_STEP of the way from the onset to the peak, or
    /// ONSET_DECAY of the decay after the onset where that is longer (never
    /// under ONSET_LEAST).
    pub fn onset(self, onset: f64, w: &Epsg, t0: f64, t1: f64) -> Self {
        let near = 8.0 * f64::EPSILON * (t0.abs() + 1.0);
        if !(t0 - near <= onset && onset < t1) {
            return self;
        }
        let (r, d) = (w.rise, w.decay);
        let peak = if (d - r).abs() <= f64::EPSILON * d.abs() {
            r // the limit of the formula at r = d
        } else {
            r * d / (d - r) * (d / r).ln()
        };
        let step = (ONSET_STEP * peak).max(ONSET_DECAY * d).max(ONSET_LEAST);
        let first = (onset - t0).max(0.0) + step;
        if first > 0.0 && first < self.first {
            StepBound { first, ..self }
        } else {
            self
        }
    }

    /// With a sine `sin(two_pi_f (t - start) / 1000)`, on in (start, stop]:
    /// where that overlaps the segment, every step is at most its period
    /// over SINE_STEPS.
    pub fn sine(self, start: f64, stop: f64, two_pi_f: f64, t0: f64, t1: f64) -> Self {
        let period = (2.0 * std::f64::consts::PI * 1000.0 / two_pi_f).abs();
        let within = period / SINE_STEPS;
        if start < t1 && t0 < stop && within > 0.0 && within < self.within {
            StepBound { within, ..self }
        } else {
            self
        }
    }
}

/// A conductance table, interpolated like `np.interp(t, x, y, 0.0, 0.0)`.
#[derive(Clone, Debug)]
pub struct Table {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

impl Table {
    /// The table of a "Synaptic" or "SynapticPair" stimulus, both columns
    /// required, non-empty and the same length.
    pub(crate) fn from_columns(
        stim_type: &str,
        x: &Option<Vec<f64>>,
        y: &Option<Vec<f64>>,
    ) -> Result<Self, CoreError> {
        let (Some(x), Some(y)) = (x, y) else {
            return Err(CoreError::new(format!("{stim_type} needs t_syn and g_syn")));
        };
        if x.is_empty() || x.len() != y.len() {
            return Err(CoreError::new(
                "t_syn and g_syn must be non-empty and the same length",
            ));
        }
        if x[0].is_nan() {
            return Err(CoreError::new("t_syn must not start with nan"));
        }
        // each copy asks for its room first: a table that does not fit is
        // an error, not the end of the process (#435)
        Ok(Table {
            x: copied(x)?,
            y: copied(y)?,
        })
    }

    /// numpy's `arr_interp` for one point, branch for branch. `x` must not
    /// start with NaN (`from_columns` refuses it): no sample is at or below
    /// `t` then, and the search below has nothing to return.
    pub fn interp(&self, t: f64) -> f64 {
        let (dx, dy) = (&self.x, &self.y);
        let len = dx.len();
        if len == 1 {
            // NaN compares neither way and gives dy[0], as in numpy
            return match t.partial_cmp(&dx[0]) {
                Some(Ordering::Less | Ordering::Greater) => 0.0,
                _ => dy[0],
            };
        }
        if t.is_nan() {
            return t;
        }
        if t > dx[len - 1] || t < dx[0] {
            return 0.0;
        }
        // the largest j with dx[j] <= t (dx is increasing)
        let j = dx.partition_point(|&v| v <= t) - 1;
        if j == len - 1 {
            return dy[j];
        }
        on_segment([dx[j], dx[j + 1]], [dy[j], dy[j + 1]], t)
    }
}

/// numpy's `arr_interp` at `t` on the segment its search picked, from
/// (x0, y0) to (x1, y1): y0 at x0, else the line, with numpy's fallbacks
/// where the line is NaN.
pub(crate) fn on_segment(x: [f64; 2], y: [f64; 2], t: f64) -> f64 {
    if x[0] == t {
        return y[0];
    }
    let slope = (y[1] - y[0]) / (x[1] - x[0]);
    let mut res = line(slope, t - x[0], y[0]);
    if res.is_nan() {
        res = line(slope, t - x[1], y[1]);
        if res.is_nan() && y[0] == y[1] {
            res = y[0];
        }
    }
    res
}

/// `slope * dx + y` as numpy's compiled `arr_interp` evaluates it.
///
/// The C compiler contracts that expression into one fused multiply-add
/// where the target has one in its baseline: numpy's arm64 wheels (clang)
/// do, its x86_64 wheels (no FMA before x86-64-v3) don't. Measured on
/// darwin-arm64 with numpy 2.5.3: the fused form matched np.interp on
/// 20,000 of 20,000 points, the unfused one differed on 14%.
#[inline]
pub(crate) fn line(slope: f64, dx: f64, y: f64) -> f64 {
    if cfg!(target_arch = "aarch64") {
        slope.mul_add(dx, y)
    } else {
        slope * dx + y
    }
}

/// The "Events" stimulus as both models hold it: one EPSG-shaped
/// conductance per event, each at its own compartment and voltage
/// (what Python's `synaptic.event_currents` computed; removed, #438).
#[derive(Clone, Debug)]
pub(crate) struct EventInputs {
    /// The run's `I`.
    amp: f64,
    pub(crate) onset: Vec<f64>,
    /// Each event's compartment, as the model's constructor mapped it.
    pub(crate) k: Vec<usize>,
    /// Each event's peak conductance, as given.
    pub(crate) g: Vec<f64>,
    /// `amp * g`: numpy multiplies the run's `I` into each peak first, so
    /// folding it in once keeps the bits and saves a multiply a call.
    pub(crate) scale_g: Vec<f64>,
    pub(crate) e_rev: Vec<f64>,
    pub(crate) w: Vec<Epsg>,
    /// How many leading events `set_amp` leaves at their built peaks (a
    /// pre-pulse or an IPSG that a search holds fixed); 0 scales them all.
    pub(crate) held: usize,
}

impl EventInputs {
    /// Validates `table` (every column one entry per event, at least one
    /// event) and maps each event's `k` through `compartment`. Each column
    /// asks for its room first (`copied`).
    pub(crate) fn new(
        table: Option<&EventTable>,
        amp: f64,
        compartment: impl Fn(i64) -> Result<usize, CoreError>,
    ) -> Result<Self, CoreError> {
        let Some(ev) = table else {
            return Err(CoreError::new("Events needs an event table"));
        };
        let count = ev.t.len();
        if count == 0 {
            return Err(CoreError::new("Events needs at least one event"));
        }
        for (name, len) in [
            ("k", ev.k.len()),
            ("g", ev.g.len()),
            ("rise", ev.rise.len()),
            ("decay", ev.decay.len()),
            ("inv_peak", ev.inv_peak.len()),
            ("e_rev", ev.e_rev.len()),
        ] {
            if len != count {
                return Err(CoreError::new(format!(
                    "events {name} has {len} entries, expected {count}"
                )));
            }
        }
        // an onset that is no time gives a rate that is no number, and a
        // run's breakpoints, its start and its stop are read from them
        if let Some(&t) = ev.t.iter().find(|t| !t.is_finite()) {
            return Err(CoreError::new(format!(
                "every event onset must be finite, got {}",
                shown(t)
            )));
        }
        let mut k = room(count)?;
        for &i in &ev.k {
            k.push(compartment(i)?);
        }
        let w = (0..count).map(|e| Epsg::from((ev.inv_peak[e], ev.decay[e], ev.rise[e])));
        Ok(EventInputs {
            amp,
            onset: copied(&ev.t)?,
            k,
            g: copied(&ev.g)?,
            scale_g: gathered(count, ev.g.iter().map(|g| amp * g))?,
            e_rev: copied(&ev.e_rev)?,
            w: gathered(count, w)?,
            held: 0,
        })
    }

    /// A copy, or `no_memory`'s error where `clone` would end the process.
    pub(crate) fn try_clone(&self) -> Result<Self, CoreError> {
        Ok(EventInputs {
            amp: self.amp,
            onset: copied(&self.onset)?,
            k: copied(&self.k)?,
            g: copied(&self.g)?,
            scale_g: copied(&self.scale_g)?,
            e_rev: copied(&self.e_rev)?,
            w: copied(&self.w)?,
            held: self.held,
        })
    }

    /// The run's `I` for a search's next run: every peak rescaled from the
    /// table, as building the stimulus with it would.
    pub(crate) fn set_amp(&mut self, amp: f64) {
        self.amp = amp;
        for (s, g) in self.scale_g.iter_mut().zip(&self.g).skip(self.held) {
            *s = amp * g;
        }
    }

    /// Another trial's events at the same `I`, as building the stimulus
    /// with `table` would (checked and mapped as [`new`](Self::new)).
    pub(crate) fn set_table(
        &mut self,
        table: &EventTable,
        compartment: impl Fn(i64) -> Result<usize, CoreError>,
    ) -> Result<(), CoreError> {
        *self = EventInputs::new(Some(table), self.amp, compartment)?;
        Ok(())
    }

    /// Holds the first `n` events at their built peaks under `set_amp`, as
    /// an event source run with I = 1 keeps the events it does not scale.
    pub(crate) fn hold(&mut self, n: usize) -> Result<(), CoreError> {
        if n > self.g.len() {
            return Err(CoreError::new(format!(
                "cannot hold {n} of {} events",
                self.g.len()
            )));
        }
        self.held = n;
        Ok(())
    }
}

/// An empty `Vec` with room for `n` entries, or `no_memory`'s error.
pub(crate) fn room<T>(n: usize) -> Result<Vec<T>, CoreError> {
    integrate::room(n).map_err(CoreError)
}

/// `items.collect()` with the room for `n` asked for first, or
/// `no_memory`'s error where `collect` would end the process (#435).
pub(crate) fn gathered<T>(n: usize, items: impl Iterator<Item = T>) -> Result<Vec<T>, CoreError> {
    integrate::gather(n, items).map_err(CoreError)
}

/// `n` zeros, or `no_memory`'s error where `vec![0.0; n]` would end the
/// process.
pub(crate) fn zeros(n: usize) -> Result<Vec<f64>, CoreError> {
    let mut v = room(n)?;
    v.resize(n, 0.0);
    Ok(v)
}

/// The times of a stimulus built directly, checked as
/// `_common.check_stimulus` checks them for msoaxon's own calls (#435):
/// `start` finite, `stop` finite or +inf (an input that stays on), and
/// finite for the ramps, whose slope it sets. A NaN time gave a resting
/// run in silence, or a derivative that is no number. "Events" reads
/// neither (its onsets are in its table), and "none" has no input.
pub(crate) fn check_stim_times(stim_type: &str, start: f64, stop: f64) -> Result<(), CoreError> {
    if matches!(stim_type, "none" | "Events") {
        return Ok(());
    }
    if !start.is_finite() {
        return Err(CoreError::new(format!(
            "start must be finite, got {}",
            shown(start)
        )));
    }
    let ramp = matches!(stim_type, "ramp" | "ramp2");
    if stop.is_nan() || stop == f64::NEG_INFINITY || (ramp && stop.is_infinite()) {
        let must = if ramp { "finite" } else { "finite or inf" };
        return Err(CoreError::new(format!(
            "stop must be {must}, got {}",
            shown(stop)
        )));
    }
    Ok(())
}

/// `x` as Python writes a float that is not finite, for an error's text.
pub(crate) fn shown(x: f64) -> String {
    if x.is_nan() {
        "nan".to_string()
    } else {
        x.to_string()
    }
}

/// `v.to_vec()`, or `no_memory`'s error where it would end the process.
pub(crate) fn copied<T: Copy>(v: &[T]) -> Result<Vec<T>, CoreError> {
    let mut out = room(v.len())?;
    out.extend_from_slice(v);
    Ok(out)
}

/// One stimulus, with what `_common.stimulus` stores for it. A copy shares
/// a Synaptic table (`Arc`): the table never changes after it is built.
///
/// `per` is the compartment whose area divides the input: the soma (0), as
/// in msoAxon.m, or `k` itself for the whole input there (`StimSpec::whole`).
#[derive(Clone, Debug)]
enum Stim {
    None,
    Ramp {
        start: f64,
        amp: f64,
        k: usize,
        per: usize,
        slope: f64,
        t_top: f64,
        t_end_local: f64,
    },
    Ramp2 {
        start: f64,
        amp: f64,
        k: usize,
        per: usize,
        slope: f64,
    },
    Step {
        start: f64,
        stop: f64,
        amp: f64,
        k: usize,
        per: usize,
    },
    Sine {
        start: f64,
        stop: f64,
        amp: f64,
        k: usize,
        per: usize,
        two_pi_f: f64,
    },
    Synaptic {
        start: f64,
        stop: f64,
        k: usize,
        per: usize,
        table: Arc<Table>,
        vsyn: f64,
        diff: Option<f64>,
    },
    Epsg {
        start: f64,
        stop: f64,
        amp: f64,
        k: usize,
        w: Epsg,
    },
    EpsgPair {
        start: f64,
        td: f64,
        amp: f64,
        k: usize,
        w: Epsg,
    },
    Bilateral {
        start: f64,
        td: f64,
        amp: f64,
        a: usize,
        b: usize,
        w: Epsg,
    },
    Events(EventInputs),
}

impl Stim {
    /// Sets the amplitude, the run's `I`, as rebuilding the stimulus with
    /// it would; for a search, whose runs differ in nothing else. A
    /// stimulus without one (none, Synaptic) is an error.
    fn set_amp(&mut self, to: f64) -> Result<(), CoreError> {
        match self {
            Stim::Ramp { amp, .. }
            | Stim::Ramp2 { amp, .. }
            | Stim::Step { amp, .. }
            | Stim::Sine { amp, .. }
            | Stim::Epsg { amp, .. }
            | Stim::EpsgPair { amp, .. }
            | Stim::Bilateral { amp, .. } => *amp = to,
            Stim::Events(e) => e.set_amp(to),
            _ => return Err(CoreError::new("this stimulus has no amplitude to set")),
        }
        Ok(())
    }

    /// Holds an event list's first `n` peaks under `set_amp`; any other
    /// stimulus is an error.
    fn hold(&mut self, n: usize) -> Result<(), CoreError> {
        match self {
            Stim::Events(e) => e.hold(n),
            _ => Err(CoreError::new("only Events can hold events")),
        }
    }

    /// The bounds this stimulus puts on the steps of the segment [t0, t1].
    fn step_bound(&self, t0: f64, t1: f64) -> StepBound {
        let b = StepBound::NONE;
        match self {
            Stim::Sine {
                start,
                stop,
                amp,
                two_pi_f,
                ..
            } if *amp != 0.0 => b.sine(*start, *stop, *two_pi_f, t0, t1),
            Stim::Epsg { start, w, .. } => b.onset(*start, w, t0, t1),
            Stim::EpsgPair { start, td, w, .. } | Stim::Bilateral { start, td, w, .. } => {
                b.onset(*start, w, t0, t1).onset(*start + *td, w, t0, t1)
            }
            Stim::Events(e) => e
                .onset
                .iter()
                .zip(&e.w)
                .fold(b, |b, (o, w)| b.onset(*o, w, t0, t1)),
            _ => b,
        }
    }

    /// Moves an EPSG pair's EPSGs to `start` and `stop`, as rebuilding the
    /// stimulus with them would (`td = stop - start`); for a delay search or
    /// trials, whose runs differ in nothing else. Any other stimulus is an
    /// error.
    fn set_pair(&mut self, to: f64, stop: f64) -> Result<(), CoreError> {
        match self {
            Stim::EpsgPair { start, td, .. } | Stim::Bilateral { start, td, .. } => {
                (*start, *td) = (to, stop - to);
            }
            _ => return Err(CoreError::new("this stimulus is not an EPSG pair")),
        }
        Ok(())
    }

    /// Whether [`add_to`](Self::add_to) needs its `density`.
    fn sums_events(&self) -> bool {
        matches!(self, Stim::Events(_))
    }

    /// Adds the input current density to `total`.
    ///
    /// Like the Python, a stimulus that is off still adds an exact 0.0 to
    /// the soma. `density` is the caller's work space for an "Events"
    /// stimulus: a zero per compartment (empty for any other stimulus).
    fn add_to(&self, t: f64, v: &[f64], sa: &[f64], total: &mut [f64], density: &mut [f64]) {
        let (k, iext) = match *self {
            Stim::None => (0, 0.0),
            Stim::Ramp {
                start,
                amp,
                k,
                per,
                slope,
                t_top,
                t_end_local,
            } => {
                let i0 = on(start <= t && t <= t_top) * amp * (t - start) * slope / 1000.0;
                if RAMP_RISE < t && t <= t_end_local {
                    (k, -i0 * 1e3 / sa[per])
                } else {
                    (0, 0.0)
                }
            }
            Stim::Ramp2 {
                start,
                amp,
                k,
                per,
                slope,
            } => {
                let a = on(t >= start) * amp * (t - start) * slope / 1000.0;
                let b = amp / 1000.0;
                // Python's min(a, b), or max(a, b) for a negative ramp, which
                // falls to its target and holds there (deep review A3)
                let i0 = if amp < 0.0 {
                    if b > a {
                        b
                    } else {
                        a
                    }
                } else if b < a {
                    b
                } else {
                    a
                };
                (k, -i0 * 1e3 / sa[per])
            }
            Stim::Step {
                start,
                stop,
                amp,
                k,
                per,
            } => {
                if start < t && t <= stop {
                    (k, -amp / sa[per])
                } else {
                    (0, 0.0)
                }
            }
            Stim::Sine {
                start,
                stop,
                amp,
                k,
                per,
                two_pi_f,
            } => {
                let wave = (two_pi_f * (t - start) / 1000.0).sin();
                if start < t && t <= stop {
                    (k, -(amp * wave * on(wave > 0.0)) / sa[per])
                } else {
                    (0, 0.0)
                }
            }
            Stim::Synaptic {
                start,
                stop,
                k,
                per,
                ref table,
                vsyn,
                diff,
            } => {
                if start < t && t <= stop {
                    let g = match diff {
                        None => table.interp(t),
                        Some(d) => table.interp(t) + table.interp(t + d),
                    };
                    (k, g * (v[k] - vsyn) / sa[per])
                } else {
                    (0, 0.0)
                }
            }
            Stim::Epsg {
                start,
                stop,
                amp,
                k,
                w,
            } => {
                let te = t - start;
                if start < t && t <= stop {
                    (
                        k,
                        amp * (0.0 - v[k]) * on(te >= 0.0) * w.unitary(te) / -sa[k],
                    )
                } else {
                    (0, 0.0)
                }
            }
            Stim::EpsgPair {
                start,
                td,
                amp,
                k,
                w,
            } => (k, amp * (0.0 - v[k]) * w.pair(t - start, td) / -sa[k]),
            Stim::Bilateral {
                start,
                td,
                amp,
                a,
                b,
                w,
            } => {
                let te = t - start;
                let ia = amp * (0.0 - v[a]) * on(te >= 0.0) * w.unitary(te) / -sa[a];
                let ib = amp * (0.0 - v[b]) * on(te >= td) * w.unitary(te - td) / -sa[b];
                total[a] += ia;
                total[b] += ib;
                return;
            }
            Stim::Events(EventInputs {
                ref onset,
                ref k,
                ref scale_g,
                ref e_rev,
                ref w,
                ..
            }) => {
                // np.bincount(k, weights=-i / sa[k], minlength=n): a fresh
                // zero per compartment, each event added in list order, then
                // the sums added to every compartment (an exact 0.0 where no
                // event enters, which also turns an event's -0.0 into +0.0)
                assert_eq!(density.len(), total.len());
                for e in 0..onset.len() {
                    let ke = k[e];
                    let i = scale_g[e] * (e_rev[e] - v[ke]) * w[e].unitary(t - onset[e]);
                    density[ke] += -i / sa[ke];
                }
                for (sum, d) in total.iter_mut().zip(&*density) {
                    *sum += d;
                }
                return;
            }
        };
        total[k] += iext;
    }

    /// Calls `f(k, d)` with d the derivative, with respect to V[k], of the
    /// current density [`add_to`](Self::add_to) adds to compartment k, under
    /// the same on/off conditions; once per conductance input (so twice for
    /// a compartment two inputs share), never for a current that does not
    /// depend on V (ramp, ramp2, step, sine).
    fn slopes(&self, t: f64, sa: &[f64], mut f: impl FnMut(usize, f64)) {
        match *self {
            Stim::None
            | Stim::Ramp { .. }
            | Stim::Ramp2 { .. }
            | Stim::Step { .. }
            | Stim::Sine { .. } => {}
            Stim::Synaptic {
                start,
                stop,
                k,
                per,
                ref table,
                diff,
                ..
            } => {
                if start < t && t <= stop {
                    let g = match diff {
                        None => table.interp(t),
                        Some(d) => table.interp(t) + table.interp(t + d),
                    };
                    // g (V - vsyn) / sa[per]
                    f(k, g / sa[per]);
                }
            }
            Stim::Epsg {
                start,
                stop,
                amp,
                k,
                w,
            } => {
                let te = t - start;
                if start < t && t <= stop {
                    // amp (0 - V) on g(te) / -sa[k]
                    f(k, amp * on(te >= 0.0) * w.unitary(te) / sa[k]);
                }
            }
            Stim::EpsgPair {
                start,
                td,
                amp,
                k,
                w,
            } => {
                f(k, amp * w.pair(t - start, td) / sa[k]);
            }
            Stim::Bilateral {
                start,
                td,
                amp,
                a,
                b,
                w,
            } => {
                let te = t - start;
                f(a, amp * on(te >= 0.0) * w.unitary(te) / sa[a]);
                f(b, amp * on(te >= td) * w.unitary(te - td) / sa[b]);
            }
            Stim::Events(EventInputs {
                ref onset,
                ref k,
                ref scale_g,
                ref w,
                ..
            }) => {
                // -(scale g (e_rev - V) g(t - onset)) / sa[k], per event
                for e in 0..onset.len() {
                    let ke = k[e];
                    f(ke, scale_g[e] * w[e].unitary(t - onset[e]) / sa[ke]);
                }
            }
        }
    }
}

/// A validation failure of the constructors; `lib.rs` turns it into a Python
/// `ValueError` carrying the same text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreError(pub String);

impl CoreError {
    fn new(msg: impl Into<String>) -> Self {
        CoreError(msg.into())
    }
}

impl std::fmt::Display for CoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CoreError {}

/// What `MultiRhs` needs per model, the arrays `#[pymethods] new` takes.
///
/// The arrays are per compartment (length n = `g_na.len()`), except `g_ax`,
/// `parent` and `child` (one entry per axial edge, 0-based).
#[derive(Clone, Debug)]
pub struct Params {
    pub g_na: Vec<f64>,
    pub g_kht: Vec<f64>,
    pub g_klt: Vec<f64>,
    pub g_h: Vec<f64>,
    pub g_lk: Vec<f64>,
    pub vlk: Vec<f64>,
    pub na_vhalf: Vec<f64>,
    pub cap: Vec<f64>,
    pub sa: Vec<f64>,
    pub g_ax: Vec<f64>,
    pub parent: Vec<i64>,
    pub child: Vec<i64>,
    /// Which of the six gates (m, h, p, w, z, a) move; the M gate u, when
    /// `g_m` is set, moves with w.
    pub active: [bool; 6],
    pub gating: Gating,
    /// The M-type K density per compartment, or None: no M current and
    /// no u block (the state is then 7n long, else 8n).
    pub g_m: Option<Vec<f64>>,
}

/// The stimulus, with the keywords of `_common.stimulus`.
///
/// `stim_type` is one of `multi.MSO_STIM_TYPES` or "none"; `k` and `k2` are
/// the 0-based input compartments and `epsg` is (1 / peak, decay, rise).
/// `Default` is "none" with the defaults of the Python signature.
#[derive(Clone, Debug)]
pub struct StimSpec {
    pub stim_type: String,
    pub start: f64,
    pub stop: f64,
    pub amp: f64,
    pub k: i64,
    pub k2: i64,
    pub f: f64,
    pub epsg: (f64, f64, f64),
    pub t_syn: Option<Vec<f64>>,
    pub g_syn: Option<Vec<f64>>,
    pub vsyn: f64,
    pub diff: Option<f64>,
    /// The event table of "Events"; `amp` is the run's `I`, scaling every peak.
    pub events: Option<EventTable>,
    /// Whether a current or a Synaptic conductance enters compartment `k`
    /// whole (#472). False is msoAxon.m: it gets its area over the soma's
    /// of it, and a step enters the soma.
    pub whole: bool,
}

/// The arrays of `synaptic.event_arrays`, one entry per event.
///
/// `k` is the 0-based compartment, `inv_peak` is `1 / peak` as Python
/// computes it (`synaptic.epsg_inv_peak`).
#[derive(Clone, Debug, Default)]
pub struct EventTable {
    pub t: Vec<f64>,
    pub k: Vec<i64>,
    pub g: Vec<f64>,
    pub rise: Vec<f64>,
    pub decay: Vec<f64>,
    pub inv_peak: Vec<f64>,
    pub e_rev: Vec<f64>,
}

impl Default for StimSpec {
    fn default() -> Self {
        StimSpec {
            stim_type: "none".to_string(),
            start: 0.0,
            stop: 0.0,
            amp: 0.0,
            k: 0,
            k2: 0,
            f: 0.0,
            epsg: (1.0, 1.0, 1.0),
            t_syn: None,
            g_syn: None,
            vsyn: 0.0,
            diff: None,
            events: None,
            whole: false,
        }
    }
}

fn check_len(name: &str, v: &[f64], n: usize) -> Result<(), CoreError> {
    if v.len() != n {
        return Err(CoreError::new(format!(
            "{name} has {} entries, expected {n}",
            v.len()
        )));
    }
    Ok(())
}

fn index(name: &str, i: i64, n: usize) -> Result<usize, CoreError> {
    usize::try_from(i)
        .ok()
        .filter(|&u| u < n)
        .ok_or_else(|| CoreError::new(format!("{name}={i} is not in 0..{n}")))
}

// Loops over the compartments as macros, not functions that take a closure:
// a closure is compiled once, for the baseline, and the AVX2 build of the
// loop would call that for each number.

/// Writes `$rate`, of each compartment's `$v` and `$x`, into `$d`; or 0
/// everywhere for a frozen gate.
macro_rules! fill {
    ($active:expr, $d:expr, ($vs:expr, $xs:expr), |$v:ident, $x:ident| $rate:expr) => {
        if $active {
            for ((d, &$v), &$x) in $d.iter_mut().zip($vs).zip($xs) {
                *d = $rate;
            }
        } else {
            $d.fill(0.0);
        }
    };
}

/// Writes `$slope`, the pair (d/dV, d/d(gate)) of each compartment's `$v` and
/// `$x`, into `$d_v` and `$d_x`.
macro_rules! slopes {
    (($d_v:expr, $d_x:expr), ($vs:expr, $xs:expr), |$v:ident, $x:ident| $slope:expr) => {
        for (((d_v, d_x), &$v), &$x) in $d_v.iter_mut().zip(&mut *$d_x).zip($vs).zip($xs) {
            (*d_v, *d_x) = $slope;
        }
    };
}

/// The right-hand side of one `mso_axon` run: f(t, x) -> dx/dt.
#[derive(Clone, Debug)]
pub struct MultiRhs {
    n: usize,
    g_na: Vec<f64>,
    g_kht: Vec<f64>,
    g_klt: Vec<f64>,
    g_h: Vec<f64>,
    g_lk: Vec<f64>,
    vlk: Vec<f64>,
    na_vhalf: Vec<f64>,
    cap: Vec<f64>,
    sa: Vec<f64>,
    g_ax: Vec<f64>,
    parent: Vec<usize>,
    child: Vec<usize>,
    /// `tree_neighbours` of the edges, built once: the Jacobian and its
    /// pattern read it, and the edges never change. Shared by the copies.
    nbrs: Arc<Vec<Vec<usize>>>,
    active: [bool; 6],
    gating: Gating,
    g_m: Option<Vec<f64>>,
    two_gate_h: Option<TwoGateH>,
    axon_h: Option<(usize, Gating)>,
    stim: Stim,
}

impl Stim {
    /// A copy, or `no_memory`'s error where `clone` would end the process:
    /// only the events are vectors of the caller's size.
    fn try_clone(&self) -> Result<Self, CoreError> {
        Ok(match self {
            Stim::Events(e) => Stim::Events(e.try_clone()?),
            other => other.clone(),
        })
    }
}

/// The work space of dV/dt: (total, axial, density).
type Work<'w> = (&'w mut [f64], &'w mut [f64], &'w mut [f64]);

impl MultiRhs {
    /// A copy, or `no_memory`'s error where `clone` would end the process
    /// (`integrate::Model::try_clone`).
    pub fn try_clone(&self) -> Result<Self, CoreError> {
        Ok(MultiRhs {
            n: self.n,
            g_na: copied(&self.g_na)?,
            g_kht: copied(&self.g_kht)?,
            g_klt: copied(&self.g_klt)?,
            g_h: copied(&self.g_h)?,
            g_lk: copied(&self.g_lk)?,
            vlk: copied(&self.vlk)?,
            na_vhalf: copied(&self.na_vhalf)?,
            cap: copied(&self.cap)?,
            sa: copied(&self.sa)?,
            g_ax: copied(&self.g_ax)?,
            parent: copied(&self.parent)?,
            child: copied(&self.child)?,
            nbrs: self.nbrs.clone(),
            active: self.active,
            gating: self.gating.clone(),
            g_m: self.g_m.as_deref().map(copied).transpose()?,
            two_gate_h: self.two_gate_h,
            axon_h: self.axon_h.clone(),
            stim: self.stim.try_clone()?,
        })
    }

    /// Builds the right-hand side of one run; the checks (and their texts)
    /// are those of the Python constructor.
    pub fn new(params: Params, spec: &StimSpec) -> Result<Self, CoreError> {
        let Params {
            g_na,
            g_kht,
            g_klt,
            g_h,
            g_lk,
            vlk,
            na_vhalf,
            cap,
            sa,
            g_ax,
            parent,
            child,
            active,
            gating,
            g_m,
        } = params;
        let n = g_na.len();
        if n == 0 {
            // every later index would be out of range (#435)
            return Err(CoreError::new("need one compartment or more, got 0"));
        }
        let arrays = [
            ("g_kht", &g_kht),
            ("g_klt", &g_klt),
            ("g_h", &g_h),
            ("g_lk", &g_lk),
            ("vlk", &vlk),
            ("na_vhalf", &na_vhalf),
            ("cap", &cap),
            ("sa", &sa),
        ];
        for (name, v) in arrays {
            check_len(name, v, n)?;
        }
        if let Some(g_m) = &g_m {
            check_len("g_m", g_m, n)?;
        }
        if parent.len() != g_ax.len() || child.len() != g_ax.len() {
            return Err(CoreError::new(
                "g_ax, parent and child must have one entry per edge",
            ));
        }
        let edge = |name, ends: Vec<i64>| {
            let mut out = room(ends.len())?;
            for i in ends {
                out.push(index(name, i, n)?);
            }
            Ok::<_, CoreError>(out)
        };
        let (parent, child) = (edge("parent", parent)?, edge("child", child)?);
        // here, where it can fail: any number of edges may come (#435)
        let nbrs = Arc::new(tree_neighbours(n, &parent, &child)?);

        let StimSpec {
            ref stim_type,
            start,
            stop,
            amp,
            k,
            k2,
            f,
            epsg,
            ref t_syn,
            ref g_syn,
            vsyn,
            diff,
            ref events,
            whole,
        } = *spec;
        // the input compartment, and the one whose area divides the input
        let site = || {
            let k = index("k", k, n)?;
            Ok::<_, CoreError>((k, if whole { k } else { 0 }))
        };
        let w = Epsg::from(epsg);
        let slope = 1.0 / (stop - start);
        let stim = match stim_type.as_str() {
            "none" => Stim::None,
            "ramp" => {
                let (k, per) = site()?;
                Stim::Ramp {
                    start,
                    amp,
                    k,
                    per,
                    slope,
                    t_top: start + 1.0 / slope,
                    t_end_local: stop + RAMP_RISE,
                }
            }
            "ramp2" => {
                let (k, per) = site()?;
                Stim::Ramp2 {
                    start,
                    amp,
                    k,
                    per,
                    slope,
                }
            }
            "step" => {
                // msoAxon.m's enters the soma, and reads no `k`
                let (k, per) = if whole { site()? } else { (0, 0) };
                Stim::Step {
                    start,
                    stop,
                    amp,
                    k,
                    per,
                }
            }
            "sine" => {
                let (k, per) = site()?;
                Stim::Sine {
                    start,
                    stop,
                    amp,
                    k,
                    per,
                    two_pi_f: 2.0 * std::f64::consts::PI * f,
                }
            }
            "Synaptic" | "SynapticPair" => {
                let table = Arc::new(Table::from_columns(stim_type, t_syn, g_syn)?);
                let diff = if stim_type == "SynapticPair" {
                    Some(diff.ok_or_else(|| CoreError::new("SynapticPair needs diff"))?)
                } else {
                    None
                };
                let (k, per) = site()?;
                Stim::Synaptic {
                    start,
                    stop,
                    k,
                    per,
                    table,
                    vsyn,
                    diff,
                }
            }
            "EPSG" => Stim::Epsg {
                start,
                stop,
                amp,
                k: index("k", k, n)?,
                w,
            },
            "EPSGpair" => Stim::EpsgPair {
                start,
                td: stop - start,
                amp,
                k: index("k", k, n)?,
                w,
            },
            "EPSGbilateral" => Stim::Bilateral {
                start,
                td: stop - start,
                amp,
                a: index("k", k, n)?,
                b: index("k2", k2, n)?,
                w,
            },
            "Events" => Stim::Events(EventInputs::new(events.as_ref(), amp, |i| {
                index("events k", i, n)
            })?),
            other => return Err(CoreError::new(format!("unknown stim {other:?}"))),
        };
        check_stim_times(stim_type, start, stop)?;
        Ok(MultiRhs {
            n,
            g_na,
            g_kht,
            g_klt,
            g_h,
            g_lk,
            vlk,
            na_vhalf,
            cap,
            sa,
            g_ax,
            parent,
            child,
            nbrs,
            active,
            gating,
            g_m,
            two_gate_h: None,
            axon_h: None,
            stim,
        })
    }

    /// The same run with the two-gate h current (#248), or without for None.
    pub fn with_two_gate_h(mut self, h: Option<TwoGateH>) -> Self {
        self.two_gate_h = h;
        self
    }

    /// The same run with the axon's own h activation curve (#246): `stop`,
    /// one past the axon's last compartment (its first is 1), and `ainf`'s
    /// v and k there. None: the curve of `gating` everywhere.
    pub fn with_axon_h(mut self, curve: Option<(usize, f64, f64)>) -> Self {
        self.axon_h = curve.map(|(stop, ainf_v, ainf_k)| {
            let gating = Gating {
                ainf_v,
                ainf_k,
                ..self.gating.clone()
            };
            (stop, gating)
        });
        self
    }

    /// The constants of the h gates, by compartments: the soma, the axon and
    /// the rest where the axon has a curve of its own, else all at once.
    fn h_ranges(&self) -> [(Range<usize>, &Gating); 3] {
        let (stop, axon) = match &self.axon_h {
            Some((stop, gating)) => ((*stop).clamp(1, self.n), gating),
            None => (self.n, &self.gating),
        };
        let soma = if self.axon_h.is_some() { 1 } else { 0 };
        [
            (0..soma, &self.gating),
            (soma..stop, axon),
            (stop..self.n, &self.gating),
        ]
    }

    /// The number of compartments; the state has 7n entries, and n more for
    /// each of the M gate and the slow h gate.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The gates per compartment: 6, and one more for each of the M gate and
    /// the slow h gate.
    pub fn gates(&self) -> usize {
        6 + usize::from(self.g_m.is_some()) + usize::from(self.two_gate_h.is_some())
    }

    /// The optional blocks (u, b) of the state's end: empty where absent.
    fn split_tail<'x>(&self, tail: &'x [f64]) -> (&'x [f64], &'x [f64]) {
        tail.split_at(if self.g_m.is_some() { self.n } else { 0 })
    }

    /// The stimulus amplitude for a search's next run (`Stim::set_amp`).
    pub fn set_amp(&mut self, amp: f64) -> Result<(), CoreError> {
        self.stim.set_amp(amp)
    }

    /// Holds the first `n` events' peaks under `set_amp` (`Stim::hold`).
    pub fn hold_events(&mut self, n: usize) -> Result<(), CoreError> {
        self.stim.hold(n)
    }

    /// An EPSG pair's onsets for a delay search's or trials' next run
    /// (`Stim::set_pair`).
    pub fn set_pair(&mut self, start: f64, stop: f64) -> Result<(), CoreError> {
        self.stim.set_pair(start, stop)
    }

    /// The bounds the stimulus puts on the steps of [t0, t1] (deep review B1).
    pub fn step_bound(&self, t0: f64, t1: f64) -> StepBound {
        self.stim.step_bound(t0, t1)
    }

    /// The event table of an "Events" run's next trial
    /// (`EventInputs::set_table`); any other stimulus is an error.
    pub fn set_events(&mut self, table: &EventTable) -> Result<(), CoreError> {
        let n = self.n;
        match &mut self.stim {
            Stim::Events(e) => e.set_table(table, |i| index("events k", i, n)),
            _ => Err(CoreError::new("this stimulus is not \"Events\"")),
        }
    }

    /// The number of states, (1 + gates) n.
    pub fn nstates(&self) -> usize {
        (1 + self.gates()) * self.n
    }

    /// The axial edges, 0-based: (parent, child), one entry per edge.
    pub fn edges(&self) -> (&[usize], &[usize]) {
        (&self.parent, &self.child)
    }

    /// Writes dx/dt for state `x` at time `t` into `out` (both
    /// [`nstates`](Self::nstates) long).
    pub fn eval(&self, t: f64, x: &[f64], out: &mut [f64]) {
        self.eval_v(t, x, &mut out[..self.n]);
        self.gate_rates(x, out);
    }

    /// [`eval`](Self::eval) for a caller that is not the solver (the
    /// binding's `f(t, x)`), with the same numbers: its work space, whose
    /// size is the model's, is asked for with a check, so a model too large
    /// for it is `no_memory`'s error, not the end of the process (#435).
    pub fn try_eval(&self, t: f64, x: &[f64], out: &mut [f64]) -> Result<(), CoreError> {
        let n = self.n;
        let (mut total, mut axial) = (zeros(n)?, zeros(n)?);
        let mut density = zeros(if self.stim.sums_events() { n } else { 0 })?;
        let work = (&mut total[..], &mut axial[..], &mut density[..]);
        self.eval_v_in(t, x, &mut out[..n], work);
        self.gate_rates(x, out);
        Ok(())
    }

    /// The gates' rates, every entry of [`eval`](Self::eval) after dV/dt.
    fn gate_rates(&self, x: &[f64], out: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2
            return unsafe { self.gate_rates_avx2(x, out) };
        }
        self.gate_rates_any(x, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn gate_rates_avx2(&self, x: &[f64], out: &mut [f64]) {
        self.gate_rates_any(x, out);
    }

    #[inline(always)]
    fn gate_rates_any(&self, x: &[f64], out: &mut [f64]) {
        let n = self.n;
        // a copy: the compiler then knows that no output overlaps it, which
        // it needs to make vectors of the loops
        let c = &self.gating.clone();
        let (_, rest) = out.split_at_mut(n);
        let (v, rest_x) = x.split_at(n);
        let (m, rest_x) = rest_x.split_at(n);
        let (h, rest_x) = rest_x.split_at(n);
        let (p, rest_x) = rest_x.split_at(n);
        let (w, rest_x) = rest_x.split_at(n);
        let (z, rest_x) = rest_x.split_at(n);
        let (a, tail) = rest_x.split_at(n);
        let (u, b) = self.split_tail(tail);
        let (dm, rest) = rest.split_at_mut(n);
        let (dh, rest) = rest.split_at_mut(n);
        let (dp, rest) = rest.split_at_mut(n);
        let (dw, rest) = rest.split_at_mut(n);
        let (dz, rest) = rest.split_at_mut(n);
        let (da, rest) = rest.split_at_mut(n);
        let (du, db) = rest.split_at_mut(u.len());
        // a frozen gate's rate is 0; the M gate moves with KLT's w
        let [act_m, act_h, act_p, act_w, act_z, act_a] = self.active;
        fill!(act_m, dm, (v, m), |v, m| rate_m::<Lanes>(c, v, m));
        if act_h {
            let at = v.iter().zip(h).zip(&self.na_vhalf);
            for (d, ((&v, &h), &vhalf)) in dh.iter_mut().zip(at) {
                *d = rate_h::<Lanes>(c, v, vhalf, h);
            }
        } else {
            dh.fill(0.0);
        }
        fill!(act_p, dp, (v, p), |v, p| rate_p::<Lanes>(c, v, p));
        fill!(act_w, dw, (v, w), |v, w| rate_w::<Lanes>(c, v, w));
        fill!(act_z, dz, (v, z), |v, z| rate_z::<Lanes>(c, v, z));
        for (r, c) in self.h_ranges() {
            let c = &c.clone();
            let (v, da, a) = (&v[r.clone()], &mut da[r.clone()], &a[r.clone()]);
            if let Some(h) = self.two_gate_h {
                fill!(act_a, da, (v, a), |v, a| rate_b::<Lanes>(c, &h.fast, v, a));
                let (db, b) = (&mut db[r.clone()], &b[r]);
                fill!(act_a, db, (v, b), |v, b| rate_b::<Lanes>(c, &h.slow, v, b));
            } else {
                fill!(act_a, da, (v, a), |v, a| rate_a::<Lanes>(c, v, a));
            }
        }
        fill!(act_w, du, (v, u), |v, u| rate_u::<Lanes>(c, v, u));
    }

    /// Writes dV/dt, the leading [`n`](Self::n) entries of
    /// [`eval`](Self::eval), into `dv`: `eval` computes them here, so the
    /// settled event, which reads only these, sees exactly the same values
    /// without the gates' cost.
    pub fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]) {
        let n = self.n;
        let (mut total, mut axial) = (vec![0.0f64; n], vec![0.0f64; n]);
        let mut density = vec![0.0f64; if self.stim.sums_events() { n } else { 0 }];
        let work = (&mut total[..], &mut axial[..], &mut density[..]);
        self.eval_v_in(t, x, dv, work);
    }

    /// [`eval_v`](Self::eval_v) in the caller's work space `(total, axial,
    /// density)`: a zero per compartment each (`density` only for an
    /// "Events" stimulus, else empty).
    fn eval_v_in(&self, t: f64, x: &[f64], dv: &mut [f64], work: Work<'_>) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2
            return unsafe { self.eval_v_avx2(t, x, dv, work) };
        }
        self.eval_v_any(t, x, dv, work);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn eval_v_avx2(&self, t: f64, x: &[f64], dv: &mut [f64], work: Work<'_>) {
        self.eval_v_any(t, x, dv, work);
    }

    #[inline(always)]
    fn eval_v_any(&self, t: f64, x: &[f64], dv: &mut [f64], (total, axial, density): Work<'_>) {
        let n = self.n;
        // a copy: the compiler then knows that no output overlaps it, which
        // it needs to make vectors of the loops
        let c = &self.gating.clone();
        let (v, rest) = x.split_at(n);
        let (m, rest) = rest.split_at(n);
        let (h, rest) = rest.split_at(n);
        let (p, rest) = rest.split_at(n);
        let (w, rest) = rest.split_at(n);
        let (z, rest) = rest.split_at(n);
        let (a, tail) = rest.split_at(n);
        let (u, b) = self.split_tail(tail);

        // one length for the compiler to see: no check inside the loop
        let [g_na, g_kht, g_klt, g_h, g_lk, vlk] = [
            &self.g_na[..n],
            &self.g_kht[..n],
            &self.g_klt[..n],
            &self.g_h[..n],
            &self.g_lk[..n],
            &self.vlk[..n],
        ];
        let (total, axial, dv) = (&mut total[..n], &mut axial[..n], &mut dv[..n]);
        for i in 0..n {
            let vi = v[i];
            let ina =
                g_na[i] * fourth(m[i]) * (c.na_open_h * h[i] + c.na_open_floor) * (vi - c.v_na);
            let ikht = g_kht[i] * open_p(c, p[i]) * (vi - c.v_k);
            let iklt = g_klt[i] * fourth(w[i]) * z[i] * (vi - c.v_k);
            let a_open = match self.two_gate_h {
                Some(h) => h.open(a[i], b[i]),
                None => a[i],
            };
            let ih = g_h[i] * a_open * (vi - c.v_h);
            let ilk = g_lk[i] * (vi - vlk[i]);
            total[i] = ina + ikht + iklt + ih + ilk;
        }
        if let Some(g_m) = &self.g_m {
            // numpy's total + g_m * u * (V - V_K), after the sum
            for i in 0..n {
                total[i] += g_m[i] * u[i] * (v[i] - c.v_k);
            }
        }
        self.stim.add_to(t, v, &self.sa, total, density);

        // the axial current: np.subtract.at, then np.add.at, both in edge order
        // (for the chain this is msoAxon.m's I[:-1] -= flow; I[1:] += flow)
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            axial[pa] -= self.g_ax[e] * (v[pa] - v[ch]);
        }
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            axial[ch] += self.g_ax[e] * (v[pa] - v[ch]);
        }
        let (sa, cap) = (&self.sa[..n], &self.cap[..n]);
        for i in 0..n {
            let ax = -axial[i] * 1e9 / sa[i];
            dv[i] = -(total[i] + ax) / cap[i];
        }
    }

    /// The Jacobian's pattern: [`tree_jac_sparsity`] of this model's edges
    /// and gates, or `no_memory`'s error.
    pub fn pattern(&self) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
        pattern_of(self.n, &self.nbrs, self.gates())
    }

    /// Writes the exact Jacobian of [`eval`](Self::eval) at (t, x) into
    /// `out`: one value per entry of [`tree_jac_sparsity`] of this model's
    /// edges, in that order (so `out` has that pattern's length).
    ///
    /// dV_i = (-I_i + axial_i 1e9 / sa_i) / cap_i, so dV_i/dV_i holds every
    /// conductance (leak, the channels' g times open fraction, the
    /// stimulus's dI/dV) and the axial diagonal, dV_i/dV_j of an edge its
    /// g_ax (scaled by row i's sa and cap), and dV_i/d(gate) the open
    /// fraction's derivative times the driving force. A gate row is
    /// (x_inf'(V) - (x_inf - x) tau'(V) / tau) / tau and -1 / tau, or zero
    /// where that gate is frozen. The values are those of `eval`'s
    /// expressions, not its float order.
    pub fn jacobian(&self, t: f64, x: &[f64], out: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2
            return unsafe { self.jacobian_avx2(t, x, out) };
        }
        self.jacobian_any(t, x, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn jacobian_avx2(&self, t: f64, x: &[f64], out: &mut [f64]) {
        self.jacobian_any(t, x, out);
    }

    #[inline(always)]
    fn jacobian_any(&self, t: f64, x: &[f64], out: &mut [f64]) {
        let n = self.n;
        // a copy: the compiler then knows that no output overlaps it, which
        // it needs to make vectors of the loops
        let c = &self.gating.clone();
        let (v, rest) = x.split_at(n);
        let (m, rest) = rest.split_at(n);
        let (h, rest) = rest.split_at(n);
        let (p, rest) = rest.split_at(n);
        let (w, rest) = rest.split_at(n);
        let (z, rest) = rest.split_at(n);
        let (a, tail) = rest.split_at(n);
        let (u, b) = self.split_tail(tail);
        let ng = self.gates();
        // which of the eight gates below the state has, in its order
        let has = [true, self.g_m.is_some(), self.two_gate_h.is_some()];

        // where tree_jac_sparsity puts each entry: V column j starts at
        // start[j] with its V rows (nbrs[j]) then its ng gate rows; gate
        // g's column of compartment j is the pair (dV_j, gate) at
        // gates + 2 (g n + j), g counted from 0
        let nbrs = &*self.nbrs;
        let mut start = Vec::with_capacity(n);
        let mut gates = 0;
        for nb in nbrs {
            start.push(gates);
            gates += nb.len() + ng;
        }
        assert_eq!(
            out.len(),
            gates + 2 * ng * n,
            "out is not the pattern's length"
        );
        let at = |r: usize, j: usize| start[j] + nbrs[j].binary_search(&r).unwrap();
        out.fill(0.0);

        let [act_m, act_h, act_p, act_w, act_z, act_a] = self.active;
        for i in 0..n {
            let (vi, cap) = (v[i], self.cap[i]);
            let m3 = m[i] * m[i] * m[i];
            let w3 = w[i] * w[i] * w[i];
            let na_h = c.na_open_h * h[i] + c.na_open_floor;
            let g_na = self.g_na[i] * m3 * m[i] * na_h;
            let g_klt = self.g_klt[i] * w3 * w[i] * z[i];
            let g_m = self.g_m.as_ref().map_or(0.0, |g| g[i]);
            let g_m_open = if has[1] { g_m * u[i] } else { 0.0 };
            let (a_open, fast, slow) = match self.two_gate_h {
                Some(h) => (h.open(a[i], b[i]), h.fast_share, 1.0 - h.fast_share),
                None => (a[i], 1.0, 0.0),
            };
            let g = g_na
                + self.g_kht[i] * open_p(c, p[i])
                + g_klt
                + self.g_h[i] * a_open
                + self.g_lk[i]
                + g_m_open;
            out[at(i, i)] -= g / cap;

            // d I_i / d(gate), gate by gate in state order
            let (e_na, e_k, e_h) = (vi - c.v_na, vi - c.v_k, vi - c.v_h);
            let di = [
                self.g_na[i] * 4.0 * m3 * na_h * e_na,
                self.g_na[i] * m3 * m[i] * c.na_open_h * e_na,
                self.g_kht[i] * d_open_p(c, p[i]) * e_k,
                self.g_klt[i] * 4.0 * w3 * z[i] * e_k,
                self.g_klt[i] * w3 * w[i] * e_k,
                self.g_h[i] * e_h * fast,
                g_m * e_k,
                self.g_h[i] * e_h * slow,
            ];
            let col = |g: usize| gates + 2 * (g * n + i);
            let gates_here = di.into_iter().enumerate();
            let gates_here = gates_here.filter(|&(k, _)| has[k.saturating_sub(5)]);
            for (g, (_, di)) in gates_here.enumerate() {
                out[col(g)] = -di / cap;
            }
        }

        // the moving gates' rows, a gate at a time: (d/dV, d/d(gate)) of its
        // rate in each compartment, then to their places
        let (mut d_v, mut d_x) = (vec![0.0; n], vec![0.0; n]);
        let (d_v, d_x) = (&mut d_v[..], &mut d_x[..]);
        let mut put = |g: usize, d_v: &[f64], d_x: &[f64]| {
            for i in 0..n {
                out[start[i] + nbrs[i].len() + g] = d_v[i];
                out[gates + 2 * (g * n + i) + 1] = d_x[i];
            }
        };
        if act_m {
            slopes!((d_v, d_x), (v, m), |v, m| jac_m::<Lanes>(c, v, m));
            put(0, d_v, d_x);
        }
        if act_h {
            let at = v.iter().zip(h).zip(&self.na_vhalf);
            for ((d_v, d_x), ((&v, &h), &vhalf)) in d_v.iter_mut().zip(&mut *d_x).zip(at) {
                (*d_v, *d_x) = jac_h::<Lanes>(c, v, vhalf, h);
            }
            put(1, d_v, d_x);
        }
        if act_p {
            slopes!((d_v, d_x), (v, p), |v, p| jac_p::<Lanes>(c, v, p));
            put(2, d_v, d_x);
        }
        if act_w {
            slopes!((d_v, d_x), (v, w), |v, w| jac_w::<Lanes>(c, v, w));
            put(3, d_v, d_x);
        }
        if act_z {
            slopes!((d_v, d_x), (v, z), |v, z| jac_z::<Lanes>(c, v, z));
            put(4, d_v, d_x);
        }
        if act_a {
            for (r, c) in self.h_ranges() {
                let c = &c.clone();
                let (d_v, d_x) = (&mut d_v[r.clone()], &mut d_x[r.clone()]);
                let (v, a) = (&v[r.clone()], &a[r]);
                match self.two_gate_h {
                    Some(h) => slopes!((d_v, d_x), (v, a), |v, a| jac_b::<Lanes>(c, &h.fast, v, a)),
                    None => slopes!((d_v, d_x), (v, a), |v, a| jac_a::<Lanes>(c, v, a)),
                }
            }
            put(5, d_v, d_x);
        }
        if has[1] && act_w {
            slopes!((d_v, d_x), (v, u), |v, u| jac_u::<Lanes>(c, v, u));
            put(6, d_v, d_x);
        }
        if let Some(h) = self.two_gate_h.as_ref().filter(|_| act_a) {
            for (r, c) in self.h_ranges() {
                let c = &c.clone();
                let (d_v, d_x) = (&mut d_v[r.clone()], &mut d_x[r.clone()]);
                let (v, b) = (&v[r.clone()], &b[r]);
                slopes!((d_v, d_x), (v, b), |v, b| jac_b::<Lanes>(c, &h.slow, v, b));
            }
            put(ng - 1, d_v, d_x);
        }
        self.stim
            .slopes(t, &self.sa, |k, s| out[at(k, k)] -= s / self.cap[k]);

        // axial_i = sum over i's edges of +-g_ax (V_parent - V_child): an
        // edge adds -g_ax to d axial_r / dV_r and +g_ax to d axial_r / dV_o
        // at both its ends r (o the other end)
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            let g = self.g_ax[e] * 1e9;
            for (r, o) in [(pa, ch), (ch, pa)] {
                let gr = g / self.sa[r] / self.cap[r];
                out[at(r, r)] -= gr;
                out[at(r, o)] += gr;
            }
        }
    }
}

/// The Jacobian pattern of an unbranched chain of `n` compartments with six
/// gates each, as `multi._chain_jac_sparsity` (`n` = 45 there): see
/// [`tree_jac_sparsity`].
pub fn chain_jac_sparsity(n: usize) -> (Vec<usize>, Vec<usize>) {
    let parent: Vec<usize> = (0..n.saturating_sub(1)).collect();
    let child: Vec<usize> = (1..n).collect();
    tree_jac_sparsity(n, &parent, &child, 6)
}

/// The Jacobian pattern of a tree with `ng` gates per compartment (6, and
/// one more for each of the M gate and the slow h gate), as `multi._tree_jac_sparsity(..., gates=ng)`.
///
/// The state is V then the gates, (1 + ng) n long. dV couples to its own V,
/// to each V it shares an edge (`parent[e]`, `child[e]`) with, and to its
/// own gates; each gate to its own V and itself. Returns `(rows, cols)` in
/// column-major (CSC) order: columns ascending, rows ascending within a
/// column, each entry once.
///
/// Panics where the pattern does not fit in memory: for trees of a known,
/// small size. A model's own pattern is [`try_tree_jac_sparsity`].
pub fn tree_jac_sparsity(
    n: usize,
    parent: &[usize],
    child: &[usize],
    ng: usize,
) -> (Vec<usize>, Vec<usize>) {
    try_tree_jac_sparsity(n, parent, child, ng).expect("the pattern fits")
}

/// [`tree_jac_sparsity`], or `no_memory`'s error where it does not fit
/// (#435): a caller may give any number of edges, whatever `n` is, and
/// every one is looked at before the repeated ones are dropped.
pub fn try_tree_jac_sparsity(
    n: usize,
    parent: &[usize],
    child: &[usize],
    ng: usize,
) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
    pattern_of(n, &tree_neighbours(n, parent, child)?, ng)
}

/// [`tree_jac_sparsity`] from the tree's `tree_neighbours`.
fn pattern_of(
    n: usize,
    nbrs: &[Vec<usize>],
    ng: usize,
) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
    let (mut rows, mut cols) = (Vec::new(), Vec::new());
    let mut add = |r: usize, c: usize| {
        integrate::put(&mut rows, r).map_err(CoreError)?;
        integrate::put(&mut cols, c).map_err(CoreError)
    };
    for (j, nb) in nbrs.iter().enumerate() {
        // column j of V: the V rows it couples to, then its gates
        for &r in nb.iter() {
            add(r, j)?;
        }
        for g in 1..=ng {
            add(g * n + j, j)?;
        }
    }
    for g in 1..=ng {
        for j in 0..n {
            // column of gate g: dV of the same compartment, then itself
            add(j, g * n + j)?;
            add(g * n + j, g * n + j)?;
        }
    }
    Ok((rows, cols))
}

/// Per compartment, itself and every compartment it shares an edge with,
/// ascending and each once: the V rows of its V column in
/// [`tree_jac_sparsity`].
///
/// A list is tidied (sorted, each once) whenever it has doubled since it was
/// last tidied, so the lists take no more than twice the pattern, however
/// often the caller repeats an edge.
fn tree_neighbours(
    n: usize,
    parent: &[usize],
    child: &[usize],
) -> Result<Vec<Vec<usize>>, CoreError> {
    let mut nbrs: Vec<Vec<usize>> = room(n)?;
    // each list's length when it was last tidied
    let mut tidy: Vec<usize> = room(n)?;
    for i in 0..n {
        let mut own = room(1)?;
        own.push(i);
        nbrs.push(own);
        tidy.push(1);
    }
    let mut add = |at: usize, other: usize| {
        let nb = &mut nbrs[at];
        if nb.len() == nb.capacity() && nb.len() >= 2 * tidy[at] {
            nb.sort_unstable();
            nb.dedup();
            tidy[at] = nb.len();
        }
        integrate::put(nb, other).map_err(CoreError)
    };
    for (&p, &c) in parent.iter().zip(child) {
        add(p, c)?;
        add(c, p)?;
    }
    for nb in &mut nbrs {
        nb.sort_unstable();
        nb.dedup();
    }
    Ok(nbrs)
}

/// x^4. numpy's `x**4` is libm's `pow`, a call per number; this is within
/// 1.5 units in the last place of it.
#[inline(always)]
fn fourth(x: f64) -> f64 {
    let square = x * x;
    square * square
}

/// A logistic 1 / (1 + exp(u)) and its derivative with respect to u.
///
/// The derivative is -1 / (2 + e + 1 / e) with e = exp(u): no 1 - s to
/// cancel and no inf * 0, so it is accurate (and -0.0, not NaN) at both
/// saturated ends.
#[inline(always)]
pub(crate) fn logistic<E: Math>(u: f64) -> (f64, f64) {
    let e = E::exp(u);
    (1.0 / (1.0 + e), -1.0 / (2.0 + e + 1.0 / e))
}

/// `num / d^2`, the form of d tau / dV for a tau = k / d(V) + c (num being
/// -k d'), or 0 where either has overflowed: `eval`'s tau is then flat at c,
/// while the quotient would be inf / inf = NaN. `num` can overflow first:
/// for tau_w between 4888 and 4896 mV (#339).
#[inline(always)]
pub(crate) fn finite_over(num: f64, d: f64) -> f64 {
    if num.is_finite() && d.is_finite() {
        num / (d * d)
    } else {
        0.0
    }
}

/// d/dV and d/dx of a gate's (x_inf(V) - x) / tau(V), from x_inf, tau and
/// their derivatives with respect to V.
///
/// Without tau's part where d_tau is past a float's range, which was
/// 0 * inf = NaN (#339): tau is then so long that the gate stands still.
#[inline(always)]
pub(crate) fn relax(inf: f64, d_inf: f64, x: f64, tau: f64, d_tau: f64) -> (f64, f64) {
    let slide = if d_tau.is_finite() {
        (inf - x) / tau * d_tau
    } else {
        0.0
    };
    ((d_inf - slide) / tau, -1.0 / tau)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::two_gate_h::{jac_b, rate_b, HTau};
    use crate::vexp::Libm;

    #[test]
    fn a_step_bound_holds_onsets_and_sines_in_their_segment() {
        let w = Epsg::from((1.0, 0.018, 0.01));
        let peak = 0.01 * 0.018 / 0.008 * (1.8f64).ln(); // 0.0132 ms
        let at = StepBound::NONE.onset(5.0, &w, 5.0, 6.0);
        assert!((at.first - ONSET_STEP * peak).abs() < 1e-15);
        assert_eq!(at.within, f64::INFINITY);
        // inside the segment: the bound counts from its start
        let inside = StepBound::NONE.onset(5.2, &w, 5.0, 6.0);
        assert!((inside.first - (0.2 + ONSET_STEP * peak)).abs() < 1e-12);
        // an onset at the segment's end, or before it, bounds nothing
        assert_eq!(StepBound::NONE.onset(6.0, &w, 5.0, 6.0), StepBound::NONE);
        assert_eq!(StepBound::NONE.onset(4.0, &w, 5.0, 6.0), StepBound::NONE);
        // equal time constants: the peak is at tau
        let same = StepBound::NONE.onset(5.0, &Epsg::from((1.0, 0.3, 0.3)), 5.0, 6.0);
        assert!((same.first - ONSET_STEP * 0.3).abs() < 1e-15);
        // a rise no step can follow: a little of the decay, or the least
        let steep = StepBound::NONE.onset(5.0, &Epsg::from((1.0, 0.018, 1e-15)), 5.0, 6.0);
        assert!((steep.first - ONSET_DECAY * 0.018).abs() < 1e-15);
        let blip = StepBound::NONE.onset(5.0, &Epsg::from((1.0, 1e-13, 1e-15)), 5.0, 6.0);
        assert_eq!(blip.first, ONSET_LEAST);
        // 800 Hz: 1.25 ms over SINE_STEPS while on, nothing off
        let tpf = 2.0 * std::f64::consts::PI * 800.0;
        let on = StepBound::NONE.sine(5.0, 7.0, tpf, 6.0, 8.0);
        assert!((on.within - 1.25 / SINE_STEPS).abs() < 1e-12);
        assert_eq!(
            StepBound::NONE.sine(5.0, 7.0, tpf, 7.0, 8.0),
            StepBound::NONE
        );
        assert_eq!(
            StepBound::NONE.sine(5.0, 7.0, 0.0, 5.0, 8.0),
            StepBound::NONE
        );
    }

    /// Numpy and Rust call the same libm on the machine the port was written
    /// on (darwin-arm64): bit-identical there, close elsewhere.
    const BITWISE: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

    fn assert_same(got: f64, want: f64, rel: f64) {
        if BITWISE {
            assert_eq!(got.to_bits(), want.to_bits(), "{got:e} vs {want:e}");
        } else {
            assert!(
                (got - want).abs() <= rel * want.abs(),
                "{got:e} vs {want:e}"
            );
        }
    }

    fn default_epsg() -> Epsg {
        Epsg {
            inv_peak: 1.0 / 0.21317,
            decay: 0.18,
            rise: 0.1,
        }
    }

    fn table(x: &[f64], y: &[f64]) -> Table {
        Table {
            x: x.to_vec(),
            y: y.to_vec(),
        }
    }

    #[test]
    fn interp_matches_numpy_on_the_knots_and_between() {
        // values from np.interp(x, xs, ys, left=0.0, right=0.0)
        let t = table(&[0.0, 0.3, 1.0, 2.5], &[0.0, 2.0, 1.5, -1.0]);
        let cases = [
            (0.1, 0.6666666666666667),
            (0.65, 1.75),
            (1.7, 0.33333333333333337),
            (2.0, -0.16666666666666674),
        ];
        for (x, want) in cases {
            assert_same(t.interp(x), want, 1e-15);
        }
        // a knot gives its own value exactly, whatever the slopes
        for (x, want) in [(0.0f64, 0.0f64), (0.3, 2.0), (1.0, 1.5), (2.5, -1.0)] {
            assert_eq!(t.interp(x).to_bits(), want.to_bits(), "knot {x}");
        }
    }

    #[test]
    fn interp_is_zero_outside_the_table_not_clamped() {
        // synaptic.interp_g passes left=right=0.0; np.interp's default
        // would return the end values instead
        let t = table(&[0.0, 0.3, 1.0], &[4.0, 2.0, 1.5]);
        for x in [
            -1e-300,
            -0.1,
            f64::NEG_INFINITY,
            1.0 + 1e-15,
            2.6,
            f64::INFINITY,
        ] {
            assert_eq!(t.interp(x).to_bits(), 0.0f64.to_bits(), "x={x}");
        }
    }

    #[test]
    fn interp_on_a_one_point_table() {
        // numpy: the point itself gives y, anything else 0, and NaN (which
        // compares neither way) gives y as well
        let t = table(&[1.5], &[7.0]);
        assert_eq!(t.interp(1.5), 7.0);
        assert_eq!(t.interp(1.4), 0.0);
        assert_eq!(t.interp(1.6), 0.0);
        assert_eq!(t.interp(f64::NAN), 7.0);
    }

    #[test]
    fn interp_passes_nan_through_a_longer_table() {
        assert!(table(&[0.0, 1.0], &[0.0, 1.0]).interp(f64::NAN).is_nan());
    }

    #[test]
    fn interp_on_a_flat_segment_is_that_value() {
        let t = table(&[0.0, 1.0, 2.0], &[3.0, 3.0, 5.0]);
        assert_eq!(t.interp(0.37), 3.0);
    }

    /// The values `msoaxon._fast._gating()` passes (multi.V_NA, constants.py's
    /// literals and Q10 factors), for the fixed model below.
    pub(crate) fn gating() -> Gating {
        let q10 = |a: f64, b: f64| 3f64.powf((a - b) / 10.0);
        let values = [
            ("v_na", 69.0),
            ("v_k", -90.0),
            ("v_h", -35.0),
            ("na_open_h", 0.993),
            ("na_open_floor", 0.007),
            ("minf_v", 46.0),
            ("minf_k", -11.0),
            ("taum_a", 0.141),
            ("taum_b", -0.0826),
            ("taum_v", -20.5),
            ("taum_k", 10.8),
            ("taum_div", 3.0),
            ("hinf_k", 7.77),
            ("tauh_a", 4.0),
            ("tauh_b", -3.74),
            ("tauh_v", -40.6),
            ("tauh_k", 5.05),
            ("tauh_div", 3.0),
            ("pinf_v", 23.0),
            ("pinf_k", 6.0),
            ("kht_power", 1.0),
            ("taup_temp", q10(22.0, 35.0)),
            ("taup_num", 100.0),
            ("taup_a", 4.0),
            ("taup_ka", 32.0),
            ("taup_b", 5.0),
            ("taup_kb", 22.0),
            ("taup_v", 60.0),
            ("taup_c", 5.0),
            ("winf_v", 57.34),
            ("winf_k", -11.7),
            ("tauw_num", 21.5),
            ("tauw_a", 6.0),
            ("tauw_ka", 7.0),
            ("tauw_b", 24.0),
            ("tauw_kb", 50.6),
            ("tauw_v", 60.0),
            ("tauw_c", 0.35),
            ("zinf_floor", 0.27),
            ("zinf_v", 67.0),
            ("zinf_k", 6.16),
            ("tauz_num", 170.0),
            ("tauz_a", 5.0),
            ("tauz_va", 60.0),
            ("tauz_ka", 10.0),
            ("tauz_vb", 70.0),
            ("tauz_kb", 8.0),
            ("tauz_c", 10.7),
            ("ainf_k", 0.1),
            ("ainf_v", 80.4),
            ("taua_temp", q10(32.0, 35.0)),
            ("taua_c", 79.0),
            ("taua_a", 417.0),
            ("taua_v", 61.5),
            ("taua_k", 800.0),
            ("uinf_v", 30.0),
            ("uinf_k", 9.0),
            // Jing et al 2025's factor (constants._U_TEMP; #85, 6 Dec)
            ("tauu_temp", 0.36),
            ("tauu_r", 0.001),
            ("tauu_v", 30.0),
            ("tauu_k", 9.0),
        ];
        let map = values
            .map(|(k, v)| (k.to_string(), v))
            .into_iter()
            .collect();
        Gating::from_map(&map).unwrap()
    }

    /// A 45-compartment chain in the pattern of `constants.py` (soma, two
    /// AIS, 21 internode/node pairs) with an EPSG pair at the soma; the
    /// values are fixed, not the real morphology.
    pub(crate) fn model() -> MultiRhs {
        let n = 45;
        let axon = |head: [f64; 3], internode: f64, node: f64| -> Vec<f64> {
            (0..n)
                .map(|i| match i {
                    0..=2 => head[i],
                    _ if (i - 3) % 2 == 0 => internode,
                    _ => node,
                })
                .collect()
        };
        let edges = n - 1;
        MultiRhs {
            n,
            g_na: axon([0.2, 4.0, 4.0], 0.0, 4.0),
            g_kht: (0..n).map(|i| if i == 0 { 0.1 } else { 0.0 }).collect(),
            g_klt: axon([1.55; 3], 0.0, 1.55),
            g_h: (0..n).map(|i| if i < 3 { 0.02 } else { 0.0 }).collect(),
            g_lk: axon([0.0005; 3], 0.0002, 0.05),
            vlk: (0..n).map(|i| -65.0 - 0.05 * i as f64).collect(),
            na_vhalf: (0..n).map(|i| if i == 0 { 77.0 } else { 62.5 }).collect(),
            cap: (0..n).map(|i| 1.0 + 0.01 * i as f64).collect(),
            sa: axon([8750.0, 200.0, 20.7], 207.3, 2.07),
            g_ax: (0..edges)
                .map(|e| 2.0e-8 * (1.0 + 0.05 * e as f64))
                .collect(),
            parent: (0..edges).collect(),
            child: (1..n).collect(),
            nbrs: {
                let (parent, child): (Vec<_>, Vec<_>) = ((0..edges).collect(), (1..n).collect());
                Arc::new(tree_neighbours(n, &parent, &child).unwrap())
            },
            active: [true; 6],
            gating: gating(),
            two_gate_h: None,
            axon_h: None,
            g_m: None,
            stim: Stim::EpsgPair {
                start: 5.0,
                td: 0.2,
                amp: 100.0,
                k: 0,
                w: default_epsg(),
            },
        }
    }

    /// [`model`] with its EPSG pair `td` apart.
    pub(crate) fn pair_model(td: f64) -> MultiRhs {
        MultiRhs {
            stim: Stim::EpsgPair {
                start: 5.0,
                td,
                amp: 100.0,
                k: 0,
                w: default_epsg(),
            },
            ..model()
        }
    }

    /// [`model`] with a current step into the soma, on for 0 < t <= 50 ms
    /// (a negative `amp` hyperpolarises it).
    pub(crate) fn step_model(amp: f64) -> MultiRhs {
        MultiRhs {
            stim: Stim::Step {
                start: 0.0,
                stop: 50.0,
                amp,
                k: 0,
                per: 0,
            },
            ..model()
        }
    }

    /// [`model`] with a synaptic conductance into compartment `k`.
    pub(crate) fn synaptic_model(k: usize) -> MultiRhs {
        MultiRhs {
            stim: Stim::Synaptic {
                start: 0.0,
                stop: 50.0,
                k,
                per: 0,
                table: table(&[0.0, 1.0, 50.0], &[0.0, 5.0, 0.0]).into(),
                vsyn: 0.0,
                diff: None,
            },
            ..model()
        }
    }

    /// The `Params` of [`model`], to build a model through `MultiRhs::new`.
    pub(crate) fn model_params() -> Params {
        let base = model();
        Params {
            g_na: base.g_na,
            g_kht: base.g_kht,
            g_klt: base.g_klt,
            g_h: base.g_h,
            g_lk: base.g_lk,
            vlk: base.vlk,
            na_vhalf: base.na_vhalf,
            cap: base.cap,
            sa: base.sa,
            g_ax: base.g_ax,
            parent: base.parent.iter().map(|&i| i as i64).collect(),
            child: base.child.iter().map(|&i| i as i64).collect(),
            active: base.active,
            gating: base.gating,
            g_m: None,
        }
    }

    /// An EPSG at the soma, a slower IPSG-like event at compartment 10 that
    /// starts first, and a second soma event.
    pub(crate) fn events_table() -> EventTable {
        EventTable {
            t: vec![5.0, 4.8, 5.2],
            k: vec![0, 10, 0],
            g: vec![60.0, 30.0, 40.0],
            rise: vec![0.1, 0.28, 0.1],
            decay: vec![0.18, 1.5, 0.18],
            inv_peak: vec![1.0 / 0.21317, 2.5, 1.0 / 0.21317],
            e_rev: vec![0.0, -80.0, 0.0],
        }
    }

    /// [`model`] with [`events_table`], `scale` being the run's I.
    pub(crate) fn events_model(scale: f64) -> MultiRhs {
        let spec = StimSpec {
            stim_type: "Events".to_string(),
            amp: scale,
            events: Some(events_table()),
            ..StimSpec::default()
        };
        MultiRhs::new(model_params(), &spec).unwrap()
    }

    /// [`gating`] with the KHT gate of `multi.NABEL_2019_KHT` (#246).
    pub(crate) fn nabel_gating() -> Gating {
        Gating {
            pinf_v: 44.9,
            pinf_k: 30.0,
            kht_power: 2.0,
            taup_temp: 0.8,
            taup_num: 0.0,
            taup_c: 1.0,
            ..gating()
        }
    }

    #[test]
    fn the_kht_gate_is_squared_at_power_2_only() {
        let (one, two) = (gating(), nabel_gating());
        assert_eq!((open_p(&one, 0.3), d_open_p(&one, 0.3)), (0.3, 1.0));
        assert_eq!((open_p(&two, 0.3), d_open_p(&two, 0.3)), (0.3 * 0.3, 0.6));
        // the constant time constant: half way to p_inf(-44.9) = 0.5
        assert_eq!(rate_p::<Lanes>(&two, -44.9, 0.1), 0.4 / 0.8);
    }

    /// V from -75 mV in 0.7 mV steps, the six gates a fixed pattern in
    /// 0.05..0.95.
    pub(crate) fn state() -> Vec<f64> {
        (0..7 * 45)
            .map(|j| {
                if j < 45 {
                    -75.0 + 0.7 * j as f64
                } else {
                    0.05 + 0.9 * ((j * 37 % 101) as f64 / 100.0)
                }
            })
            .collect()
    }

    /// One model per stimulus type (two for the bilateral input, the second
    /// on one compartment), and an EPSG pair with three gates frozen, each
    /// with a time inside its stimulus and away from its switches.
    pub(crate) fn stim_models() -> Vec<(&'static str, MultiRhs, f64)> {
        let spec = |stim_type: &str, start: f64, stop: f64, amp: f64, k: i64, k2: i64| StimSpec {
            stim_type: stim_type.to_string(),
            start,
            stop,
            amp,
            k,
            k2,
            f: 100.0,
            epsg: (1.0 / 0.21317, 0.18, 0.1),
            t_syn: Some(vec![0.0, 1.0, 50.0]),
            g_syn: Some(vec![0.0, 5.0, 0.0]),
            vsyn: 0.0,
            diff: Some(0.4),
            events: Some(events_table()),
            whole: false,
        };
        let build = |s: StimSpec| MultiRhs::new(model_params(), &s).unwrap();
        let mut frozen = model_params();
        frozen.active = [true, false, true, false, true, false];
        let mut nabel = model_params();
        nabel.gating = nabel_gating();
        vec![
            ("none", build(spec("none", 0.0, 0.0, 0.0, 0, 0)), 1.0),
            ("ramp", build(spec("ramp", 1.0, 20.0, 500.0, 0, 0)), 10.0),
            ("ramp2", build(spec("ramp2", 1.0, 20.0, 500.0, 0, 0)), 10.0),
            ("step", build(spec("step", 0.0, 50.0, 1000.0, 0, 0)), 10.0),
            ("sine", build(spec("sine", 0.0, 50.0, 1000.0, 0, 0)), 10.3),
            (
                "Synaptic",
                build(spec("Synaptic", 0.0, 50.0, 0.0, 2, 0)),
                10.3,
            ),
            (
                "SynapticPair",
                build(spec("SynapticPair", 0.0, 50.0, 0.0, 2, 0)),
                10.3,
            ),
            ("EPSG", build(spec("EPSG", 5.0, 25.0, 100.0, 0, 0)), 5.13),
            (
                "EPSGpair",
                build(spec("EPSGpair", 5.0, 5.2, 100.0, 3, 0)),
                5.27,
            ),
            (
                "EPSGbilateral",
                build(spec("EPSGbilateral", 5.0, 5.1, 100.0, 0, 3)),
                5.17,
            ),
            (
                "EPSGbilateral, one compartment",
                build(spec("EPSGbilateral", 5.0, 5.1, 100.0, 2, 2)),
                5.17,
            ),
            ("Events", build(spec("Events", 0.0, 0.0, 1.5, 0, 0)), 5.25),
            (
                "frozen gates",
                MultiRhs::new(frozen, &spec("EPSGpair", 5.0, 5.2, 100.0, 0, 0)).unwrap(),
                5.27,
            ),
            (
                "squared KHT gate",
                MultiRhs::new(nabel, &spec("EPSGpair", 5.0, 5.2, 100.0, 0, 0)).unwrap(),
                5.27,
            ),
        ]
    }

    /// [`model_params`] with an M current (#85): AIS and nodes dense, the
    /// soma sparse, the internodes none; `frozen` freezes w and so u.
    pub(crate) fn m_params(frozen: bool) -> Params {
        let mut p = model_params();
        p.g_m = Some(
            (0..45)
                .map(|i| match i {
                    0 => 0.05,
                    1 | 2 => 1.55,
                    i if i % 2 == 0 => 0.8,
                    _ => 0.0,
                })
                .collect(),
        );
        if frozen {
            p.active = [true, true, true, false, true, true];
        }
        p
    }

    /// The M models of the Jacobian tests: a step, an EPSG pair, and the
    /// pair with u frozen.
    pub(crate) fn m_models() -> Vec<(&'static str, MultiRhs, f64)> {
        let spec = |stim_type: &str, start: f64, stop: f64, amp: f64| StimSpec {
            stim_type: stim_type.to_string(),
            start,
            stop,
            amp,
            epsg: (1.0 / 0.21317, 0.18, 0.1),
            ..StimSpec::default()
        };
        vec![
            (
                "M, step",
                MultiRhs::new(m_params(false), &spec("step", 0.0, 50.0, 1000.0)).unwrap(),
                10.0,
            ),
            (
                "M, EPSGpair",
                MultiRhs::new(m_params(false), &spec("EPSGpair", 5.0, 5.2, 100.0)).unwrap(),
                5.27,
            ),
            (
                "M, w and u frozen",
                MultiRhs::new(m_params(true), &spec("EPSGpair", 5.0, 5.2, 100.0)).unwrap(),
                5.27,
            ),
        ]
    }

    /// [`jac_states`] for `rhs`: with an M gate, u appended (one compartment
    /// at V = -30 mV exactly, where tau_u's formula is 0 / 0).
    fn jac_states_for(rhs: &MultiRhs) -> Vec<(&'static str, Vec<f64>)> {
        let mut states = jac_states();
        if rhs.gates() == 7 {
            for (_, x) in &mut states {
                x[7] = -30.0;
                x.extend((0..45).map(|i| 0.01 + 0.9 * ((i * 53 % 97) as f64 / 100.0)));
            }
        }
        states
    }

    /// Three states in the regimes the Jacobian must cover: every V near
    /// rest, an action potential part-way up the axon, and the soma far
    /// below rest; the gates as in [`state`].
    fn jac_states() -> Vec<(&'static str, Vec<f64>)> {
        let with_v = |v: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut x = state();
            x[..45].iter_mut().enumerate().for_each(|(i, x)| *x = v(i));
            x
        };
        vec![
            ("rest", with_v(&|i| -68.0 + 0.01 * i as f64)),
            ("upstroke", with_v(&|i| -60.0 + 1.5 * i as f64)),
            (
                "hyperpolarised soma",
                with_v(&|i| if i == 0 { -120.0 } else { -66.0 }),
            ),
        ]
    }

    type Rate = Box<dyn Fn(f64, f64) -> f64>;
    type Slopes = Box<dyn Fn(f64, f64) -> (f64, f64)>;

    /// Every gate's rate and its derivatives, both models'.
    fn every_gate(c: &Gating, h: HTau) -> Vec<(&'static str, Rate, Slopes)> {
        macro_rules! gate {
            ($name:literal, $rate:expr, $jac:expr) => {{
                let (c, c2) = (c.clone(), c.clone());
                (
                    $name,
                    Box::new(move |v, x| $rate(&c, v, x)) as Rate,
                    Box::new(move |v, x| $jac(&c2, v, x)) as Slopes,
                )
            }};
        }
        vec![
            gate!("m", rate_m::<Lanes>, jac_m::<Lanes>),
            gate!(
                "h",
                |c: &Gating, v, x| rate_h::<Lanes>(c, v, 62.5, x),
                |c: &Gating, v, x| jac_h::<Lanes>(c, v, 62.5, x)
            ),
            gate!("p", rate_p::<Lanes>, jac_p::<Lanes>),
            gate!("w", rate_w::<Lanes>, jac_w::<Lanes>),
            gate!("z", rate_z::<Lanes>, jac_z::<Lanes>),
            gate!("a", rate_a::<Lanes>, jac_a::<Lanes>),
            gate!("two's a", crate::two::rate_a, jac_a::<Lanes>),
            gate!("u", rate_u::<Lanes>, jac_u::<Lanes>),
            gate!(
                "two-gate a",
                |c: &Gating, v, x| rate_b::<Lanes>(c, &h, v, x),
                |c: &Gating, v, x| jac_b::<Lanes>(c, &h, v, x)
            ),
        ]
    }

    /// Numbers for the settings a user can change, from a fixed seed.
    struct Draw(u64);

    impl Draw {
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn log(&mut self, low: f64, high: f64) -> f64 {
            10f64.powf(low.log10() + (high.log10() - low.log10()) * self.unit())
        }
        fn mv(&mut self) -> f64 {
            -200.0 + 300.0 * self.unit()
        }

        /// The gating of a membrane with the slope factors within `slope`, the
        /// h time constant's numbers and KHT's constant one within `size`, the
        /// width of its bump within `width` and the rate factors within `q`, as
        /// `_fast._gating` writes them; and any two-gate time constant within
        /// `constants._HTAU_LIMITS`.
        fn cell(
            &mut self,
            slope: (f64, f64),
            size: (f64, f64),
            width: (f64, f64),
            q: (f64, f64),
        ) -> (Gating, HTau) {
            let mut c = gating();
            c.minf_v = -self.mv();
            c.minf_k = -self.log(slope.0, slope.1);
            c.pinf_v = -self.mv();
            c.pinf_k = self.log(slope.0, slope.1);
            c.ainf_v = -self.mv();
            c.ainf_k = 1.0 / self.log(slope.0, slope.1);
            c.taua_c = self.log(size.0, size.1);
            c.taua_a = self.log(size.0, size.1) * f64::from(self.unit() < 0.8);
            c.taua_v = -self.mv();
            c.taua_k = self.log(width.0, width.1);
            if self.unit() < 0.3 {
                (c.taup_temp, c.taup_num, c.taup_c) = (self.log(size.0, size.1), 0.0, 1.0);
            }
            let (q, qa) = (self.log(q.0, q.1), self.log(q.0, q.1));
            c.taum_div *= q;
            c.tauh_div *= q;
            c.taup_temp /= q;
            c.taua_temp /= qa;
            c.tauu_temp /= q;
            for tau in [
                &mut c.tauw_num,
                &mut c.tauw_c,
                &mut c.tauz_num,
                &mut c.tauz_c,
            ] {
                *tau /= q;
            }
            let mut h = self.h_tau();
            h.num /= qa;
            (c, h)
        }

        fn h_tau(&mut self) -> HTau {
            loop {
                let mut off = [1.0, 1.0];
                if self.unit() < 0.5 {
                    off[usize::from(self.unit() < 0.5)] = 0.0; // a term may be off
                }
                let h = HTau {
                    num: self.log(1e-3, 1e9),
                    a: self.log(1e-9, 1e6) * off[0],
                    v_a: self.mv(),
                    k_a: self.log(0.5, 100.0),
                    b: self.log(1e-9, 1e6) * off[1],
                    v_b: self.mv(),
                    k_b: self.log(0.5, 100.0),
                };
                let mut c = gating();
                c.ainf_v = 1e9; // a_inf = 0, so the rate at x = 1 is -1 / tau
                let fits = |v: i32| {
                    let tau = -1.0 / rate_b::<Lanes>(&c, &h, f64::from(v), 1.0);
                    (1e-9..=1e12).contains(&tau)
                };
                if fits(-200) && fits(100) && (-199..100).all(fits) {
                    return h;
                }
            }
        }

        /// A voltage up to 30 V either way: half of them ordinary ones.
        fn volts(&mut self) -> f64 {
            let v = 3e4 * (2.0 * self.unit() - 1.0);
            if self.unit() < 0.5 {
                v / 100.0
            } else {
                v
            }
        }
    }

    /// (#339) The derivatives of every rate against its central differences,
    /// up to 30 V either way and over a wide range of the settings.
    #[test]
    fn every_gates_derivatives_are_exact_at_any_voltage() {
        let (mut draw, mut frozen) = (Draw(339), 0);
        for i in 0..6_000 {
            let wide = ((0.5, 1e3), (1e-3, 1e6), (1.0, 1e6), (1e-3, 1e3));
            let (c, h) = draw.cell(wide.0, wide.1, wide.2, wide.3);
            let (c, h) = if i % 10 == 0 { (gating(), h) } else { (c, h) };
            let (v, x) = (draw.volts(), draw.unit());
            // the steepest exponents: slope factors of 0.5 mV, the bump's
            let width = 0.5f64.min(c.taua_k.sqrt() / 10.0);
            let d = 1e-4 * width;
            for (gate, rate, slopes) in every_gate(&c, h) {
                // where the two-gate exponents stop growing, their slope jumps
                let cap = |e: f64| (e.abs() - 650.0).abs() < 1e-3;
                if gate == "two-gate a" && (cap((v - h.v_a) / h.k_a) || cap((v - h.v_b) / h.k_b)) {
                    continue;
                }
                let (dv, dx) = slopes(v, x);
                let per_ms = rate(v, 0.0) - rate(v, 1.0); // 1 / tau
                let want = (rate(v + d, x) - rate(v - d, x)) / (2.0 * d);
                // the voltage's own rounding, 4e-12 mV at 30 V, over d
                let tol = 1e-4 * per_ms / width + 1e-290;
                assert!(
                    (dv - want).abs() <= tol,
                    "{gate} at {v}: {dv} not {want}\n{c:?}\n{h:?}"
                );
                assert!(
                    (dx + per_ms).abs() <= 1e-9 * per_ms + 1e-290,
                    "{gate} at {v}: {dx} not {per_ms}"
                );
                frozen += u32::from(per_ms == 0.0);
            }
        }
        assert!(frozen > 20, "{frozen}"); // tau past a float's range
    }

    /// (#339) No NaN from any setting the models accept, and no infinity
    /// where the gate's own pace is an ordinary number.
    #[test]
    fn no_accepted_setting_gives_a_nan_derivative() {
        let (mut draw, mut seen) = (Draw(33), 0);
        for _ in 0..20_000 {
            // one kind of setting at a time to the ends of a float's range
            let far = (1e-290, 1e290);
            let mut r = [(0.5, 1e3), (1e-3, 1e6), (1.0, 1e6), (1e-3, 1e3)];
            r[(4.0 * draw.unit()) as usize] = far;
            r[3].1 = f64::min(r[3].1, 1e15); // a faster gate's rate itself overflows
            let (c, h) = draw.cell(r[0], r[1], r[2], r[3]);
            let (mut v, x) = (draw.volts(), draw.unit());
            if draw.unit() < 0.2 {
                v = -[c.minf_v, c.pinf_v, c.ainf_v, c.taua_v][(4.0 * draw.unit()) as usize];
            }
            for (gate, rate, slopes) in every_gate(&c, h) {
                let (f, (dv, dx)) = (rate(v, x), slopes(v, x));
                let per_ms = rate(v, 0.0) - rate(v, 1.0); // 1 / tau
                let sound = !f.is_nan() && !dv.is_nan() && !dx.is_nan();
                // past 1e10 per ms the true slope can be past a float's range
                let ordinary = per_ms < 1e10;
                seen += u32::from(ordinary);
                assert!(
                    sound && (!ordinary || f.is_finite() && dv.is_finite() && dx.is_finite()),
                    "{gate} at {v}: {f} {dv} {dx}\n{c:?}\n{h:?}"
                );
            }
        }
        assert!(seen > 160_000, "{seen}");
    }

    /// The defaults, in steps finer than the windows of #339.
    #[test]
    fn every_gates_derivatives_are_finite_at_any_voltage() {
        // far past the exps' overflow, in steps finer than the 8 mV where
        // tau_w's derivative was NaN (#339)
        let c = gating();
        for i in -60_000..=60_000 {
            let v = 0.5 * f64::from(i);
            for (gate, (dv, dx)) in [
                ("m", jac_m::<Lanes>(&c, v, 0.3)),
                ("h", jac_h::<Lanes>(&c, v, 62.5, 0.3)),
                ("p", jac_p::<Lanes>(&c, v, 0.3)),
                ("w", jac_w::<Lanes>(&c, v, 0.3)),
                ("z", jac_z::<Lanes>(&c, v, 0.3)),
                ("a", jac_a::<Lanes>(&c, v, 0.3)),
                ("u", jac_u::<Lanes>(&c, v, 0.3)),
            ] {
                assert!(dv.is_finite() && dx.is_finite(), "{gate} at {v}: {dv} {dx}");
            }
        }
    }

    #[test]
    fn logistic_is_finite_and_exact_at_both_saturated_ends() {
        for u in [-800.0, -40.0, 0.0, 40.0, 800.0] {
            let (s, ds) = logistic::<Lanes>(u);
            assert!(
                s.is_finite() && ds.is_finite() && ds <= 0.0,
                "u={u}: {s} {ds}"
            );
            // ds/du = -s (1 - s), by its own formula where neither saturates
            if u.abs() < 100.0 {
                assert!((ds + s * (1.0 - s)).abs() <= 1e-15, "u={u}");
            }
        }
        assert_eq!(logistic::<Lanes>(0.0), (0.5, -0.25));
    }

    #[test]
    fn the_jacobian_stays_finite_where_a_time_constant_overflows() {
        // a diverging Newton predictor can reach any V; the denominators of
        // tau_p, tau_w and tau_z overflow to inf beyond ~|V| 5 V while eval
        // stays finite, and so must the Jacobian
        for v in [-1e4, -6e3, 8e3, 3e4] {
            let mut x = state();
            x[..45].iter_mut().for_each(|x| *x = v);
            let (mut f, mut jac) = (vec![0.0; 315], vec![0.0; 943]);
            model().eval(5.1, &x, &mut f);
            assert!(f.iter().all(|y| y.is_finite()), "eval at V = {v}");
            model().jacobian(5.1, &x, &mut jac);
            assert!(jac.iter().all(|y| y.is_finite()), "jacobian at V = {v}");
        }
    }

    /// The equations as they were before #589, one compartment at a time with
    /// the system's `exp` and `pow`: `eval` without the stimulus.
    fn eval_by_the_library(rhs: &MultiRhs, x: &[f64]) -> Vec<f64> {
        let (n, c) = (rhs.n, &rhs.gating);
        let mut out = vec![0.0; x.len()];
        let mut axial = vec![0.0; n];
        for (e, (&pa, &ch)) in rhs.parent.iter().zip(&rhs.child).enumerate() {
            let flow = rhs.g_ax[e] * (x[pa] - x[ch]);
            axial[pa] -= flow;
            axial[ch] += flow;
        }
        for i in 0..n {
            let at = |block: usize| x[block * n + i];
            let [v, m, h, p, w, z, a] = [0, 1, 2, 3, 4, 5, 6].map(at);
            let total =
                rhs.g_na[i] * m.powf(4.0) * (c.na_open_h * h + c.na_open_floor) * (v - c.v_na)
                    + rhs.g_kht[i] * open_p(c, p) * (v - c.v_k)
                    + rhs.g_klt[i] * w.powf(4.0) * z * (v - c.v_k)
                    + rhs.g_h[i] * a * (v - c.v_h)
                    + rhs.g_lk[i] * (v - rhs.vlk[i])
                    + rhs.g_m.as_ref().map_or(0.0, |g| g[i] * at(7) * (v - c.v_k));
            out[i] = -(total - axial[i] * 1e9 / rhs.sa[i]) / rhs.cap[i];
            let mut rates = vec![
                rate_m::<Libm>(c, v, m),
                rate_h::<Libm>(c, v, rhs.na_vhalf[i], h),
                rate_p::<Libm>(c, v, p),
                rate_w::<Libm>(c, v, w),
                rate_z::<Libm>(c, v, z),
                rate_a::<Libm>(c, v, a),
            ];
            if rhs.g_m.is_some() {
                rates.push(rate_u::<Libm>(c, v, at(7)));
            }
            for (g, rate) in rates.into_iter().enumerate() {
                out[(g + 1) * n + i] = rate;
            }
        }
        out
    }

    /// States with every voltage from -200 to 200 mV and gates in 0..1.
    fn wide_states(nstates: usize, n: usize, count: usize) -> Vec<Vec<f64>> {
        let mut seed = 589u64;
        let mut unit = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let one = |unit: &mut dyn FnMut() -> f64| {
            (0..nstates)
                .map(|j| {
                    if j < n {
                        400.0 * unit() - 200.0
                    } else {
                        unit()
                    }
                })
                .collect()
        };
        (0..count).map(|_| one(&mut unit)).collect()
    }

    /// Each rate within 1e-13 of the old one, relative to the terms it is a
    /// difference of (#589).
    #[test]
    fn eval_is_the_librarys_to_thirteen_digits() {
        let none = |p: Params| MultiRhs::new(p, &StimSpec::default()).unwrap();
        let mut worst = (0.0, 0);
        for rhs in [none(model_params()), none(m_params(false))] {
            let (n, ns) = (rhs.n, rhs.nstates());
            let mut out = vec![0.0; ns];
            for x in wide_states(ns, n, 400) {
                rhs.eval(0.0, &x, &mut out);
                let want = eval_by_the_library(&rhs, &x);
                // a gate's rate is (inf - x) / tau: its terms are inf / tau
                // and x / tau, both read off the rates at x = 0
                let mut zero = x.clone();
                zero[n..].fill(0.0);
                let still = eval_by_the_library(&rhs, &zero);
                let most = want[..n].iter().fold(0.0, |a: f64, b| a.max(b.abs()));
                for j in 0..ns {
                    let scale = if j < n { most } else { still[j].abs() };
                    let scale = scale.max(want[j].abs());
                    let error = (out[j] - want[j]).abs() / scale;
                    if error > worst.0 {
                        worst = (error, j);
                    }
                }
            }
        }
        println!("largest difference {:.1e}, state {}", worst.0, worst.1);
        assert!(worst.0 < 1e-13, "{worst:?}");
    }

    /// Every gate's slopes with this crate's `exp` and with the system's.
    #[test]
    fn the_gates_slopes_are_the_librarys_to_twelve_digits() {
        let c = gating();
        let h: HTau = [1e4, 7.4, -60.0, 0.8, 65.0, -56.0, 23.0].into();
        macro_rules! both {
            ($jac:ident, $($arg:expr),+) => {
                (stringify!($jac), $jac::<Lanes>($($arg),+), $jac::<Libm>($($arg),+))
            };
        }
        for i in 0..4000 {
            let v = -200.0 + 0.1003 * f64::from(i);
            for (name, got, want) in [
                both!(jac_m, &c, v, 0.3),
                both!(jac_h, &c, v, 62.5, 0.3),
                both!(jac_p, &c, v, 0.3),
                both!(jac_w, &c, v, 0.3),
                both!(jac_z, &c, v, 0.3),
                both!(jac_a, &c, v, 0.3),
                both!(jac_u, &c, v, 0.3),
                both!(jac_b, &c, &h, v, 0.3),
            ] {
                // 1 / tau per mV: the size of the terms of d/dV
                let near = |a: f64, b: f64, scale: f64| (a - b).abs() <= 1e-12 * scale;
                let fine = near(got.0, want.0, want.1.abs()) && near(got.1, want.1, want.1.abs());
                assert!(fine, "{name} at {v}: {got:?} vs {want:?}");
            }
        }
    }

    /// Results must not depend on the processor: the AVX2 build and the
    /// baseline one give the same bits (#589).
    #[test]
    fn every_build_of_the_equations_gives_the_same_bits() {
        #[cfg(target_arch = "x86_64")]
        if !is_x86_feature_detected!("avx2") {
            return; // one build here
        }
        let mut models: Vec<MultiRhs> = stim_models().into_iter().map(|(_, m, _)| m).collect();
        models.extend(m_models().into_iter().map(|(_, m, _)| m));
        for (_, p, _) in crate::two_gate_h::tests::multi_cells() {
            let rhs = MultiRhs::new(p, &StimSpec::default()).unwrap();
            let h = Some(crate::two_gate_h::tests::khurana());
            models.push(rhs.with_two_gate_h(h).with_axon_h(Some((20, 75.0, 0.12))));
        }
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        for (k, rhs) in models.iter().enumerate() {
            let (n, ns) = (rhs.n, rhs.nstates());
            let nnz = rhs.pattern().unwrap().0.len();
            let (mut out, mut any) = (vec![0.0; ns], vec![0.0; ns]);
            let (mut jac, mut jac_any) = (vec![0.0; nnz], vec![0.0; nnz]);
            for x in wide_states(ns, n, 20) {
                rhs.eval(5.3, &x, &mut out);
                let (mut total, mut axial, mut density) =
                    (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let work = (&mut total[..], &mut axial[..], &mut density[..]);
                rhs.eval_v_any(5.3, &x, &mut any[..n], work);
                rhs.gate_rates_any(&x, &mut any);
                assert!(same(&out, &any), "model {k}: eval");
                rhs.jacobian(5.3, &x, &mut jac);
                rhs.jacobian_any(5.3, &x, &mut jac_any);
                assert!(same(&jac, &jac_any), "model {k}: jacobian");
            }
        }
    }

    #[test]
    fn eval_v_is_evals_voltage_block_bit_for_bit() {
        // P6: the settled event reads eval_v; it must be eval's dV exactly
        for (name, rhs, t) in stim_models().into_iter().chain(m_models()) {
            for (state, x) in jac_states_for(&rhs) {
                let mut full = vec![0.0; rhs.nstates()];
                let mut dv = vec![0.0; rhs.n()];
                rhs.eval(t, &x, &mut full);
                rhs.eval_v(t, &x, &mut dv);
                let bits = |a: &[f64]| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&dv), bits(&full[..rhs.n()]), "{name}, {state}");
            }
        }
    }

    #[test]
    fn the_times_of_a_stimulus_are_checked_as_python_checks_them() {
        // #435: a NaN time was a resting run, or a derivative of NaN
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        let said = |kind: &str, start, stop| check_stim_times(kind, start, stop).err().map(|e| e.0);
        let kinds = [
            "step",
            "ramp",
            "ramp2",
            "sine",
            "Synaptic",
            "SynapticPair",
            "EPSG",
            "EPSGpair",
            "EPSGbilateral",
        ];
        for kind in kinds {
            assert_eq!(said(kind, 1.0, 2.0), None, "{kind}");
            for (bad, text) in [(nan, "nan"), (inf, "inf"), (-inf, "-inf")] {
                let want = format!("start must be finite, got {text}");
                assert_eq!(said(kind, bad, 2.0), Some(want), "{kind}");
            }
            let ramp = kind.starts_with("ramp");
            let must = if ramp { "finite" } else { "finite or inf" };
            for (bad, text) in [(nan, "nan"), (-inf, "-inf")] {
                let want = format!("stop must be {must}, got {text}");
                assert_eq!(said(kind, 1.0, bad), Some(want), "{kind}");
            }
            // an input that stays on, but for a ramp, whose slope it sets
            assert_eq!(said(kind, 1.0, inf).is_some(), ramp, "{kind}");
        }
        for kind in ["none", "Events"] {
            assert_eq!(said(kind, nan, nan), None, "{kind}");
        }
        // and both models ask
        let spec = StimSpec {
            stim_type: "step".to_string(),
            start: nan,
            ..StimSpec::default()
        };
        let e = MultiRhs::new(model_params(), &spec).unwrap_err();
        assert_eq!(e.0, "start must be finite, got nan");
    }

    #[test]
    fn try_eval_is_eval_bit_for_bit() {
        // #435: the binding's f(t, x) asks for its work space with a check;
        // the numbers are eval's, also where two events share a compartment
        let events = [("Events", events_model(3.0), 5.3)];
        let models = stim_models().into_iter().chain(m_models()).chain(events);
        for (name, rhs, t) in models {
            for (state, x) in jac_states_for(&rhs) {
                let mut want = vec![0.0; rhs.nstates()];
                let mut got = vec![f64::NAN; rhs.nstates()];
                rhs.eval(t, &x, &mut want);
                rhs.try_eval(t, &x, &mut got).unwrap();
                let bits = |a: &[f64]| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "{name}, {state}");
            }
        }
    }

    #[test]
    fn the_jacobian_is_the_tree_pattern_and_central_differences_of_eval() {
        // every V column perturbed by a central difference: rows off the
        // pattern must not move at all (bit for bit), rows on it must agree
        // with the analytic value. h = 1e-5 (1 + |x|): the truncation error
        // h^2 f''' / 6 is ~1e-9 of an entry for the steepest kinetics (a
        // 5 mV slope factor), the round-off ~1e-11 of the row's scale.
        let mut worst = (0.0_f64, "", "");
        for (name, rhs, t) in stim_models().into_iter().chain(m_models()) {
            let n = rhs.n();
            let ns = rhs.nstates();
            let (rows, cols) = tree_jac_sparsity(n, &rhs.parent, &rhs.child, rhs.gates());
            let mut slot = vec![None; ns * ns];
            for (e, (&r, &c)) in rows.iter().zip(&cols).enumerate() {
                slot[r * ns + c] = Some(e);
            }
            for (label, x) in jac_states_for(&rhs) {
                let mut jac = vec![f64::NAN; rows.len()];
                rhs.jacobian(t, &x, &mut jac);
                assert!(jac.iter().all(|v| v.is_finite()), "{name}, {label}");
                // each row's scale: its largest analytic entry
                let mut scale = vec![0.0_f64; ns];
                for (e, &r) in rows.iter().enumerate() {
                    scale[r] = scale[r].max(jac[e].abs());
                }
                let (mut fp, mut fm) = (vec![0.0; ns], vec![0.0; ns]);
                for c in 0..ns {
                    let h = 1e-5 * (1.0 + x[c].abs());
                    let mut y = x.clone();
                    y[c] = x[c] + h;
                    rhs.eval(t, &y, &mut fp);
                    y[c] = x[c] - h;
                    rhs.eval(t, &y, &mut fm);
                    for r in 0..ns {
                        match slot[r * ns + c] {
                            None => assert_eq!(
                                fp[r], fm[r],
                                "{name}, {label}: ({r}, {c}) is off the pattern"
                            ),
                            Some(e) => {
                                let fd = (fp[r] - fm[r]) / (2.0 * h);
                                let err = (jac[e] - fd).abs() / scale[r].max(f64::MIN_POSITIVE);
                                if err > worst.0 {
                                    worst = (err, name, label);
                                }
                                assert!(
                                    err < 1e-7,
                                    "{name}, {label}: ({r}, {c}) {} vs {fd} ({err:e})",
                                    jac[e]
                                );
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "central differences: worst {:e} ({}, {})",
            worst.0, worst.1, worst.2
        );
    }

    #[test]
    fn the_whole_input_is_divided_by_its_own_compartments_area() {
        // #472: what enters k (and its slope in V[k]) is sa[0] / sa[k] times
        // the default's share, and a step enters k in place of the soma
        let k = 2;
        let build = |stim_type: &str, whole: bool| {
            let spec = StimSpec {
                stim_type: stim_type.to_string(),
                stop: 50.0,
                amp: 1000.0,
                k: k as i64,
                f: 100.0,
                t_syn: Some(vec![0.0, 1.0, 50.0]),
                g_syn: Some(vec![0.0, 5.0, 0.0]),
                diff: Some(0.4),
                whole,
                ..StimSpec::default()
            };
            MultiRhs::new(model_params(), &spec).unwrap()
        };
        let (none, x, t) = (build("none", false), state(), 10.3);
        let eval = |rhs: &MultiRhs, x: &[f64]| {
            let mut out = vec![0.0; rhs.nstates()];
            rhs.eval(t, x, &mut out);
            out
        };
        let entered = |rhs: &MultiRhs, i: usize| eval(rhs, &x)[i] - eval(&none, &x)[i];
        let ratio = none.sa[0] / none.sa[k];
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6 * b.abs(), "{a} vs {b}");
        for name in ["ramp", "ramp2", "sine", "Synaptic", "SynapticPair"] {
            let (share, whole) = (build(name, false), build(name, true));
            near(entered(&whole, k), ratio * entered(&share, k));
            assert_eq!(entered(&whole, 0), 0.0, "{name}");
        }
        let (share, whole) = (build("step", false), build("step", true));
        near(
            entered(&whole, k),
            ratio * entered(&share, 0) * none.cap[0] / none.cap[k],
        );
        assert_eq!((entered(&share, k), entered(&whole, 0)), (0.0, 0.0));

        let rhs = build("SynapticPair", true);
        let (rows, cols) = tree_jac_sparsity(rhs.n(), &rhs.parent, &rhs.child, rhs.gates());
        let mut jac = vec![0.0; rows.len()];
        rhs.jacobian(t, &x, &mut jac);
        let e = (0..rows.len())
            .find(|&e| rows[e] == k && cols[e] == k)
            .unwrap();
        let at = |h: f64| {
            let mut y = x.clone();
            y[k] += h;
            eval(&rhs, &y)[k]
        };
        near(jac[e], (at(1e-4) - at(-1e-4)) / 2e-4);
    }

    #[test]
    fn tau_u_is_jings_at_35_c_and_finite_at_its_removable_point() {
        let c = gating();
        // Jing et al 2025's tau_u = 0.36 / (a + b): 11.76 ms at their -58 mV
        // rest, their "12 ms"
        assert!(
            (tau_u::<Lanes>(&c, -58.0) - 11.76).abs() < 0.01,
            "{}",
            tau_u::<Lanes>(&c, -58.0)
        );
        // 0.36 / (a + b) of the rates directly (km.mod's), away from V = -30
        for v in [-90.0, -58.0, -45.0, 0.0, 20.0] {
            let x: f64 = v + 30.0;
            let a = 0.001 * x / (1.0 - (-x / 9.0).exp());
            let b = -0.001 * x / (1.0 - (x / 9.0).exp());
            let want = c.tauu_temp / (a + b);
            assert!((tau_u::<Lanes>(&c, v) - want).abs() < 1e-12 * want, "{v}");
        }
        // the limit at V = -30 is where the curve goes on either side
        let at = tau_u::<Lanes>(&c, -30.0);
        assert!(at.is_finite() && (at - tau_u::<Lanes>(&c, -30.0 + 1e-6)).abs() < 1e-9);
        assert!(rate_u::<Lanes>(&c, -30.0, 0.2).is_finite());
        assert_eq!(jac_u::<Lanes>(&c, -30.0, 0.2).1, -1.0 / at);
        // far from -30 nothing overflows
        for v in [-1e4, 1e4] {
            assert!(rate_u::<Lanes>(&c, v, 0.5).is_finite());
            let (dv, dx) = jac_u::<Lanes>(&c, v, 0.5);
            assert!(dv.is_finite() && dx.is_finite(), "{v}");
        }
    }

    #[test]
    fn without_g_m_the_state_and_pattern_are_seven_blocks() {
        let rhs = model();
        assert_eq!((rhs.gates(), rhs.nstates()), (6, 7 * 45));
        assert_eq!(
            tree_jac_sparsity(45, &rhs.parent, &rhs.child, 6),
            chain_jac_sparsity(45)
        );
        let m = MultiRhs::new(m_params(false), &StimSpec::default()).unwrap();
        assert_eq!((m.gates(), m.nstates()), (7, 8 * 45));
    }

    #[test]
    fn the_m_current_is_added_after_the_others_and_u_follows_w() {
        // the M model's dV and du from the 7-block model's own: the same
        // first seven blocks, dV less the M current over cap, u relaxing
        let spec = StimSpec::default();
        let plain = MultiRhs::new(model_params(), &spec).unwrap();
        let with_m = MultiRhs::new(m_params(false), &spec).unwrap();
        let g_m = m_params(false).g_m.unwrap();
        let mut x = state();
        x.extend((0..45).map(|i| 0.02 + 0.01 * i as f64));
        let (mut a, mut b) = (vec![0.0; 7 * 45], vec![0.0; 8 * 45]);
        plain.eval(1.0, &x[..7 * 45], &mut a);
        with_m.eval(1.0, &x, &mut b);
        assert_eq!(a[45..], b[45..7 * 45]);
        let c = gating();
        for i in 0..45 {
            let im = g_m[i] * x[7 * 45 + i] * (x[i] - c.v_k);
            assert!((a[i] - b[i] - im / plain.cap[i]).abs() < 1e-9 * (1.0 + a[i].abs()));
            assert_eq!(b[7 * 45 + i], rate_u::<Lanes>(&c, x[i], x[7 * 45 + i]));
        }
        let frozen = MultiRhs::new(m_params(true), &spec).unwrap();
        frozen.eval(1.0, &x, &mut b);
        assert!(b[7 * 45..].iter().all(|&d| d == 0.0));
        // a g_m of the wrong length is refused
        let mut bad = m_params(false);
        bad.g_m = Some(vec![0.0; 44]);
        assert!(MultiRhs::new(bad, &spec).is_err());
    }

    #[test]
    fn the_jacobian_of_a_branched_tree_sums_its_edges() {
        // compartment 2 also feeds 44 (the chain's 43 -> 44 edge moved), and
        // a doubled edge 0 -> 1 couples twice
        let mut rhs = model();
        rhs.parent = vec![0, 0];
        rhs.child = vec![1, 1];
        rhs.parent.extend(1..43);
        rhs.child.extend(2..44);
        rhs.parent.push(2);
        rhs.child.push(44);
        rhs.g_ax = (0..rhs.parent.len())
            .map(|e| 1e-8 * (1.0 + 0.1 * e as f64))
            .collect();
        // as `new` builds them from the edges
        rhs.nbrs = Arc::new(tree_neighbours(45, &rhs.parent, &rhs.child).unwrap());
        let (rows, cols) = tree_jac_sparsity(45, &rhs.parent, &rhs.child, 6);
        assert_eq!(rhs.pattern().unwrap(), (rows.clone(), cols.clone()));
        let x = state();
        let mut jac = vec![0.0; rows.len()];
        rhs.jacobian(5.1, &x, &mut jac);
        let entry = |r: usize, c: usize| {
            let e = (0..rows.len())
                .find(|&e| (rows[e], cols[e]) == (r, c))
                .unwrap();
            jac[e]
        };
        let coupling = |r: usize, g: f64| g * 1e9 / rhs.sa[r] / rhs.cap[r];
        let (g01, g244) = (rhs.g_ax[0] + rhs.g_ax[1], rhs.g_ax[44]);
        assert!((entry(0, 1) - coupling(0, g01)).abs() <= 1e-12 * coupling(0, g01));
        assert!((entry(44, 2) - coupling(44, g244)).abs() <= 1e-12 * coupling(44, g244));
        assert!((entry(2, 44) - coupling(2, g244)).abs() <= 1e-12 * coupling(2, g244));
    }

    #[test]
    fn eval_keeps_the_values_captured_before_the_gating_moved_to_python() {
        let mut out = vec![0.0; 7 * 45];
        model().eval(5.1, &state(), &mut out);
        // every 23rd of the 315 outputs, from the code before this change
        let sampled: [f64; 14] = [
            -4.413877638942935e0,
            1.5664623361151598e-3,
            -1.6087343526101417e1,
            -1.1683193512611474e0,
            8.837880264411313e-2,
            1.374628095108558e-1,
            -1.701359809791315e-1,
            -2.3789557480257964e-1,
            -1.9384294020535559e-1,
            -2.774157034887882e-1,
            6.681458243998471e-3,
            -9.598634051855456e-3,
            3.922629037735645e-4,
            -1.367808281399423e-3,
        ];
        for (i, want) in sampled.into_iter().enumerate() {
            let got = out[23 * i];
            if BITWISE {
                assert_eq!(got.to_bits(), want.to_bits(), "out[{}]", 23 * i);
            } else {
                // elementwise, so the cancellation in (x_inf - x) / tau shows
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs() + 1e-12,
                    "out[{}]: {got:e} vs {want:e}",
                    23 * i
                );
            }
        }
        if BITWISE {
            // FNV-1a over the bits of all 315 outputs
            let mut hash: u64 = 0xcbf29ce484222325;
            for v in &out {
                for byte in v.to_bits().to_le_bytes() {
                    hash = (hash ^ byte as u64).wrapping_mul(0x100000001b3);
                }
            }
            assert_eq!(hash, 0x4c8fdc374248577f);
        }
    }

    #[test]
    fn eval_follows_a_changed_constant() {
        let (x, mut out, mut moved) = (state(), vec![0.0; 315], vec![0.0; 315]);
        let mut rhs = model();
        rhs.eval(5.1, &x, &mut out);
        rhs.gating.v_na += 1.0;
        rhs.eval(5.1, &x, &mut moved);
        assert_ne!(out[0], moved[0]); // dV of the soma
        assert_eq!(out[45..], moved[45..]); // the gates don't see V_Na
    }

    #[test]
    fn unitary_keeps_its_value_at_a_reachable_time() {
        // captured from the code before the clamp was added
        assert_same(default_epsg().unitary(0.1), 9.657736997044162e-1, 1e-14);
    }

    #[test]
    fn unitary_is_negative_zero_far_before_onset() {
        // exp(200 / 0.1) overflows: without the clamp this was 0 * inf = NaN
        let far = default_epsg().unitary(-200.0);
        assert_eq!(far, 0.0);
        assert!(far.is_sign_negative(), "expected -0.0, got {far:?}");
        // the same -0.0 just either side of the clamp, and at onset
        for t in [-0.5, -1.0, -1.5, -70.0, -71.0] {
            let u = default_epsg().unitary(t);
            assert!(u == 0.0 && u.is_sign_negative(), "t={t}: {u:?}");
        }
        assert!(default_epsg().unitary(f64::NAN).is_nan());
    }

    #[test]
    fn an_edge_given_a_million_times_takes_the_room_of_one() {
        // a caller may repeat an edge: the lists are tidied as they grow
        // (#435), and the pattern is the one of the edge given once
        let (parent, child) = (vec![0usize; 1_000_000], vec![1usize; 1_000_000]);
        let nbrs = tree_neighbours(3, &parent, &child).unwrap();
        assert_eq!(nbrs, vec![vec![0, 1], vec![0, 1], vec![2]]);
        assert!(nbrs.iter().all(|nb| nb.capacity() <= 8), "{nbrs:?}");
        assert_eq!(
            try_tree_jac_sparsity(3, &parent, &child, 6).unwrap(),
            tree_jac_sparsity(3, &[0], &[1], 6)
        );
        // and edges in any order, each list ascending
        let nbrs = tree_neighbours(4, &[3, 0, 2, 0], &[0, 2, 3, 1]).unwrap();
        assert_eq!(
            nbrs,
            vec![vec![0, 1, 2, 3], vec![0, 1], vec![0, 2, 3], vec![0, 2, 3]]
        );
    }

    #[test]
    fn chain_sparsity_has_the_shape_of_multi_chain_jac_sparsity() {
        let n = 45;
        let (rows, cols) = chain_jac_sparsity(n);
        // tridiagonal V block + 6 n (dV, gates) + 6 n (gates, V) + 6 n diagonal
        assert_eq!(rows.len(), (3 * n - 2) + 18 * n);
        assert_eq!(rows.len(), cols.len());
        // CSC order: columns ascending, rows strictly ascending within one
        for w in 0..rows.len() - 1 {
            assert!((cols[w], rows[w]) < (cols[w + 1], rows[w + 1]), "entry {w}");
        }
        assert!(rows.iter().chain(&cols).all(|&i| i < 7 * n));
        let column = |j: usize| -> Vec<usize> {
            (0..rows.len())
                .filter(|&e| cols[e] == j)
                .map(|e| rows[e])
                .collect()
        };
        // first V column: itself, the next V, its six gates
        assert_eq!(column(0), [0, 1, 45, 90, 135, 180, 225, 270]);
        // an interior V column also couples to both neighbours
        assert_eq!(column(10), [9, 10, 11, 55, 100, 145, 190, 235, 280]);
        assert_eq!(column(44), [43, 44, 89, 134, 179, 224, 269, 314]);
        // a gate column: dV of the same compartment and itself
        assert_eq!(column(45 + 3), [3, 48]);
        assert_eq!(column(6 * 45 + 44), [44, 314]);
    }

    #[test]
    fn tree_sparsity_of_a_chain_is_the_chain_pattern_and_a_branch_widens_it() {
        let n = 45;
        let chain = chain_jac_sparsity(n);
        let parent: Vec<usize> = (0..n - 1).collect();
        let child: Vec<usize> = (1..n).collect();
        assert_eq!(tree_jac_sparsity(n, &parent, &child, 6), chain);
        // compartment 2 also feeds a branch compartment 44 (edge 2 -> 44)
        let (rows, cols) = tree_jac_sparsity(n, &[0, 1, 2, 2], &[1, 2, 3, 44], 6);
        let col2: Vec<usize> = (0..rows.len())
            .filter(|&e| cols[e] == 2)
            .map(|e| rows[e])
            .collect();
        assert_eq!(col2[..4], [1, 2, 3, 44]);
    }

    #[test]
    fn events_leave_the_jacobian_pattern_unchanged() {
        let rhs = events_model(1.0);
        let n = rhs.n();
        let (parent, child) = rhs.edges();
        assert_eq!(
            tree_jac_sparsity(n, parent, child, 6),
            chain_jac_sparsity(n)
        );
        // and the claim behind it: an event reads and drives only its own
        // compartment, so dV of the soma and of compartment 10 does not move
        // when the voltage of a compartment that is not their neighbour does
        let (x, mut base, mut moved) = (state(), vec![0.0; 315], vec![0.0; 315]);
        rhs.eval(5.1, &x, &mut base);
        for j in [3, 20, 30] {
            let mut y = x.clone();
            y[j] += 1.0;
            rhs.eval(5.1, &y, &mut moved);
            for r in [0, 10] {
                assert_eq!(base[r].to_bits(), moved[r].to_bits(), "V{j} -> dV{r}");
            }
        }
        // control: the event at 10 does read V[10]
        let mut y = x.clone();
        y[10] += 1.0;
        rhs.eval(5.1, &y, &mut moved);
        assert_ne!(base[10].to_bits(), moved[10].to_bits());
    }

    #[test]
    fn one_event_is_the_epsg_pair_half_bit_for_bit() {
        // Python: test_multi_single_event_is_the_epsgpair_half_bit_for_bit.
        // One soma event with g = 1 and scale = the amplitude against an
        // EPSG pair whose second waveform lies beyond the horizon.
        let single = |stim| MultiRhs { stim, ..model() };
        let w = default_epsg();
        let event = single(Stim::Events(EventInputs {
            amp: 100.0,
            onset: vec![5.0],
            k: vec![0],
            g: vec![1.0],
            scale_g: vec![100.0 * 1.0],
            e_rev: vec![0.0],
            w: vec![w],
            held: 0,
        }));
        let pair = single(Stim::EpsgPair {
            start: 5.0,
            td: 14.0,
            amp: 100.0,
            k: 0,
            w,
        });
        let x = state();
        let (mut a, mut b) = (vec![0.0; 315], vec![0.0; 315]);
        for t in [5.0 + 1e-9, 5.05, 5.3, 7.0, 15.0] {
            event.eval(t, &x, &mut a);
            pair.eval(t, &x, &mut b);
            for (i, (u, v)) in a.iter().zip(&b).enumerate() {
                assert_eq!(u.to_bits(), v.to_bits(), "t={t} out[{i}]");
            }
        }
    }

    #[test]
    fn events_touch_only_their_compartments_and_nothing_before_onset() {
        let (x, mut one, mut two) = (state(), vec![0.0; 315], vec![0.0; 315]);
        events_model(1.0).eval(5.3, &x, &mut one);
        events_model(2.0).eval(5.3, &x, &mut two);
        // the events act on compartments 0 and 10 alone
        let mut none = vec![0.0; 315];
        MultiRhs {
            stim: Stim::None,
            ..events_model(1.0)
        }
        .eval(5.3, &x, &mut none);
        for i in 0..45 {
            let touched = i == 0 || i == 10;
            assert_eq!(one[i] != none[i], touched, "dV[{i}]");
            assert_eq!(two[i] != none[i], touched, "dV[{i}]");
        }
        // before every onset the current is an exact zero
        let (mut early, mut quiet) = (vec![0.0; 315], vec![0.0; 315]);
        events_model(1.0).eval(4.0, &x, &mut early);
        MultiRhs {
            stim: Stim::None,
            ..events_model(1.0)
        }
        .eval(4.0, &x, &mut quiet);
        assert_eq!(early, quiet);
    }

    #[test]
    fn held_events_keep_their_peaks_under_set_amp() {
        // a PairSource search: its pre-pulses and IPSG do not scale
        let mut rhs = events_model(1.0);
        rhs.hold_events(2).unwrap();
        rhs.set_amp(3.0).unwrap();
        let Stim::Events(ref e) = rhs.stim else {
            unreachable!()
        };
        assert_eq!(e.scale_g, vec![60.0, 30.0, 3.0 * 40.0]);
        assert!(rhs.hold_events(4).is_err());
        let none = MultiRhs {
            stim: Stim::None,
            ..events_model(1.0)
        };
        assert!(none.clone().hold_events(0).is_err());
    }

    #[test]
    fn an_event_table_is_validated() {
        let build = |edit: &dyn Fn(&mut StimSpec)| {
            let mut spec = StimSpec {
                stim_type: "Events".to_string(),
                events: Some(events_table()),
                ..StimSpec::default()
            };
            edit(&mut spec);
            MultiRhs::new(model_params(), &spec).err().map(|e| e.0)
        };
        assert_eq!(build(&|_| {}), None);
        assert_eq!(
            build(&|s| s.events = None).as_deref(),
            Some("Events needs an event table")
        );
        assert_eq!(
            build(&|s| s.events = Some(EventTable::default())).as_deref(),
            Some("Events needs at least one event")
        );
        let msg = build(&|s| s.events.as_mut().unwrap().k[2] = 45).unwrap();
        assert!(msg.contains("events k=45 is not in 0..45"), "{msg}");
        let msg = build(&|s| s.events.as_mut().unwrap().g.push(1.0)).unwrap();
        assert!(msg.contains("events g has 4 entries, expected 3"), "{msg}");
        // "Events" reads neither start nor stop
        assert_eq!(build(&|s| (s.start, s.stop) = (f64::NAN, f64::NAN)), None);
        // #435: an onset that is no time was taken, and the rates were NaN
        for (bad, text) in [
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            let msg = build(&|s| s.events.as_mut().unwrap().t[1] = bad).unwrap();
            let want = format!("every event onset must be finite, got {text}");
            assert_eq!(msg, want);
        }
        let msg = build(&|s| s.events.as_mut().unwrap().k.push(0)).unwrap();
        assert!(msg.contains("events k has 4 entries, expected 3"), "{msg}");
    }

    #[test]
    fn no_compartment_is_an_error() {
        // it used to build, and to panic at the first call (#435)
        let none = Params {
            g_na: vec![],
            g_kht: vec![],
            g_klt: vec![],
            g_h: vec![],
            g_lk: vec![],
            vlk: vec![],
            na_vhalf: vec![],
            cap: vec![],
            sa: vec![],
            g_ax: vec![],
            parent: vec![],
            child: vec![],
            ..model_params()
        };
        let e = MultiRhs::new(none, &StimSpec::default()).unwrap_err();
        assert_eq!(e.0, "need one compartment or more, got 0");
    }

    #[test]
    fn a_table_that_starts_with_nan_is_an_error() {
        // `interp` used to panic on it: no sample is at or below any t (#435)
        let build = |t: &[f64]| {
            Table::from_columns("Synaptic", &Some(t.to_vec()), &Some(vec![0.0; t.len()]))
                .map_err(|e| e.0)
        };
        let nan = f64::NAN;
        let msg = Err("t_syn must not start with nan".to_string());
        assert_eq!(build(&[nan, 1.0, 2.0]).map(|_| ()), msg);
        assert_eq!(build(&[nan]).map(|_| ()), msg);
        // a later one panics nowhere, as before
        let later = build(&[0.0, nan, 2.0]).unwrap();
        for t in [-1.0, 0.0, 0.5, 2.0, 3.0, nan] {
            let _ = later.interp(t);
        }
        assert_eq!(build(&[0.0, 1.0]).unwrap().interp(0.5), 0.0);
    }
}
