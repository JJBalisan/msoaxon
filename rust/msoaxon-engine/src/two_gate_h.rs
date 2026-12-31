//! The two-gate h current (#248): a fast and a slow gate with one steady
//! state, shared by both models, as `constants.TwoGateH`.

use crate::core::{logistic, relax, Gating};
use crate::vexp::Math;

/// One time constant of the two-gate h current (`constants.HTau`, #248):
/// num / (a (V - v_a) / (1 - exp(-(V - v_a) / k_a)) + b exp(-(V - v_b) / k_b)),
/// `num` already divided by the rate factor. `constants.two_gate_h` limits the
/// numbers so that nothing below can overflow or underflow from -200 to +100
/// mV, and `MAX_EXP` sees to the voltages outside that.
#[derive(Clone, Copy, Debug)]
pub struct HTau {
    pub num: f64,
    pub a: f64,
    pub v_a: f64,
    pub k_a: f64,
    pub b: f64,
    pub v_b: f64,
    pub k_b: f64,
}

impl From<[f64; 7]> for HTau {
    /// The fields of `constants.HTau`, in its order.
    fn from([num, a, v_a, k_a, b, v_b, k_b]: [f64; 7]) -> Self {
        HTau {
            num,
            a,
            v_a,
            k_a,
            b,
            v_b,
            k_b,
        }
    }
}

/// The two-gate h current (`constants.TwoGateH`, #248): gate `a` takes
/// `fast`, and a slow gate, the state's last block, `slow`. Both have
/// `Gating`'s steady state.
#[derive(Clone, Copy, Debug)]
pub struct TwoGateH {
    pub fast_share: f64,
    pub fast: HTau,
    pub slow: HTau,
}

impl TwoGateH {
    /// f a + (1 - f) b, and exactly a when b is a (Python's
    /// `constants.h_open` was the same; removed, #438).
    #[inline(always)]
    pub(crate) fn open(&self, a: f64, b: f64) -> f64 {
        b + self.fast_share * (a - b)
    }
}

/// `constants._MAX_EXP`: where the exponents stop growing, beyond any of the
/// checked range. Else a run that leaves the range could meet 0 * inf, or
/// 0 / 0, in a term that is off.
const MAX_EXP: f64 = 650.0;

/// `constants._linoid`: x / (1 - exp(-x)), 1 at x = 0, without overflow.
#[inline(always)]
fn linoid<E: Math>(x: f64) -> f64 {
    let y = x.abs();
    if y == 0.0 {
        1.0
    } else {
        y * E::exp(x.clamp(-MAX_EXP, 0.0)) / -E::exp_m1(-y)
    }
}

/// d log(`linoid`) / dx, 1/x - 1/(exp(x) - 1): near 1 far below 0, 1/x far
/// above, and its series 1/2 - x/12 + x^3/720 near 0, where the two terms
/// cancel. Below -`MAX_EXP` the exponential is constant, which leaves 1/x.
#[inline(always)]
fn dlog_linoid<E: Math>(x: f64) -> f64 {
    if x < -MAX_EXP {
        1.0 / x
    } else if x.abs() < 1e-2 {
        (1.0 - x / 12.0 * (2.0 - x * x / 30.0)) / 2.0
    } else {
        1.0 / x - 1.0 / E::exp_m1(x)
    }
}

/// A gate of the two-gate h current, in numpy's float order; both models'.
#[inline(always)]
pub(crate) fn rate_b<E: Math>(c: &Gating, tau: &HTau, v: f64, x: f64) -> f64 {
    let inf = 1.0 / (1.0 + E::exp(c.ainf_k * (v + c.ainf_v)));
    let d = tau.a * tau.k_a * linoid::<E>((v - tau.v_a) / tau.k_a)
        + tau.b * E::exp((-(v - tau.v_b) / tau.k_b).min(MAX_EXP));
    (inf - x) / (tau.num / d)
}

#[inline(always)]
pub(crate) fn jac_b<E: Math>(c: &Gating, tau: &HTau, v: f64, x: f64) -> (f64, f64) {
    let (inf, ds) = logistic::<E>(c.ainf_k * (v + c.ainf_v));
    let s = (v - tau.v_a) / tau.k_a;
    let a = tau.a * tau.k_a * linoid::<E>(s);
    let e = -(v - tau.v_b) / tau.k_b;
    let b = tau.b * E::exp(e.min(MAX_EXP));
    let d = a + b;
    // d log(d) / dV from the terms' shares of d, which hold whatever the
    // scale of num, a and b; d^2 and a difference of slopes would not
    let mut dlog = a / d * dlog_linoid::<E>(s) / tau.k_a;
    if e <= MAX_EXP {
        dlog -= b / d / tau.k_b; // beyond it, b is constant
    }
    let t = tau.num / d;
    relax(inf, ds * c.ainf_k, x, t, -t * dlog)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::core::tests::{gating, m_params, model_params, state};
    use crate::core::{tree_jac_sparsity, MultiRhs, Params, StimSpec};
    use crate::two::tests::{kht2_params, m_params as two_m_params, params, spec};
    use crate::two::TwoCptRhs;
    use crate::vexp::Lanes;

    /// Khurana et al 2011's numbers (`constants.IH_TWO_GATE_KHURANA_2011`).
    pub(crate) fn khurana() -> TwoGateH {
        TwoGateH {
            fast_share: 0.65,
            fast: [1e4, 7.4, -60.0, 0.8, 65.0, -56.0, 23.0].into(),
            slow: [1e6, 56.0, -59.0, 0.8, 0.24, 68.0, 16.0].into(),
        }
    }

    fn tau(h: &HTau, v: f64) -> f64 {
        // (x_inf - x) / tau is -1 / tau per unit of x
        let c = gating();
        1.0 / (rate_b::<Lanes>(&c, h, v, 0.0) - rate_b::<Lanes>(&c, h, v, 1.0))
    }

    #[test]
    fn the_time_constants_are_the_papers_and_finite_everywhere() {
        let h = khurana();
        for v in [-120.0, -100.0, -80.0, -61.0, -58.0, -30.0_f64] {
            // as printed
            let e = |v0: f64, k: f64| (-(v - v0) / k).exp();
            let f = 1e4 / (-7.4 * (v + 60.0) / (e(-60.0, 0.8) - 1.0) + 65.0 * e(-56.0, 23.0));
            let s = 1e6 / (-56.0 * (v + 59.0) / (e(-59.0, 0.8) - 1.0) + 0.24 * e(68.0, 16.0));
            assert!((tau(&h.fast, v) - f).abs() < 1e-9 * f, "{v}");
            assert!((tau(&h.slow, v) - s).abs() < 1e-9 * s, "{v}");
        }
        // 0 / 0 as printed: the value there is the curve's on either side
        for (t, v) in [(&h.fast, -60.0), (&h.slow, -59.0)] {
            let mean = 0.5 * (tau(t, v - 1e-4) + tau(t, v + 1e-4));
            assert!((tau(t, v) - mean).abs() < 1e-5, "{v}");
        }
        assert_eq!(linoid::<Lanes>(0.0), 1.0);
        assert_eq!(linoid::<Lanes>(1e4), 1e4);
        assert!(linoid::<Lanes>(-1e4) > 0.0);
        for v in [-1e3, 1e3] {
            for t in [&h.fast, &h.slow] {
                let (dv, dx) = jac_b::<Lanes>(&gating(), t, v, 0.5);
                assert!(dv.is_finite() && dx.is_finite(), "{v}");
            }
        }
    }

    /// A term that is off stays off outside the range the numbers are checked
    /// in: 0 * exp(712) was NaN, and so was the slope's 0 / 0 below -570 mV.
    #[test]
    fn a_term_that_is_off_stays_off_at_any_voltage() {
        let c = gating();
        let off_b: HTau = [1e4, 1.0, -200.0, 20.0, 0.0, 100.0, 0.5].into();
        let off_a: HTau = [1e4, 0.0, -200.0, 0.5, 1.0, 100.0, 20.0].into();
        let steep: HTau = [1e4, 1.0, 100.0, 0.5, 0.0, 100.0, 0.5].into();
        assert!((tau(&off_b, -256.0) - 2757.97).abs() < 0.01);
        for h in [off_b, off_a, steep] {
            for v in [-5e3, -700.0, -256.0, 300.0, 5e3] {
                let (dv, dx) = jac_b::<Lanes>(&c, &h, v, 0.3);
                let rate = rate_b::<Lanes>(&c, &h, v, 0.3);
                let finite = rate.is_finite() && dv.is_finite() && dx.is_finite();
                assert!(finite, "{h:?} at {v}: {rate} {dv} {dx}");
            }
        }
    }

    #[test]
    fn the_linoids_log_slope_is_exact_through_its_series() {
        // the closed form, exact to about 1e-16 / x, and the symmetry
        for x in [2e-3, 5e-3, 9.9e-3, 1.1e-2, 0.3, 2.0, 40.0_f64] {
            let want = 1.0 / x - (-x).exp() / (1.0 - (-x).exp());
            let tol = 1e-13 + 1e-15 / (x * x);
            assert!((dlog_linoid::<Lanes>(x) - want).abs() < tol, "{x}");
            assert!((dlog_linoid::<Lanes>(-x) - 1.0 + want).abs() < tol, "{x}");
        }
        assert_eq!(2.0 * dlog_linoid::<Lanes>(0.0), 1.0);
        assert_eq!(
            (dlog_linoid::<Lanes>(-600.0), dlog_linoid::<Lanes>(1e300)),
            (1.0 - 1.0 / 600.0, 1e-300)
        );
        // the exponential stops growing, |x| does not
        assert_eq!(dlog_linoid::<Lanes>(-1e300), -1e-300);
    }

    /// Where an exponent is capped, its term's slope is the capped term's.
    #[test]
    fn the_jacobian_is_the_capped_rates_beyond_the_caps() {
        let c = gating();
        let b_caps: HTau = [1e4, 1.0, -200.0, 20.0, 1.0, -200.0, 0.5].into();
        let a_caps: HTau = [1e4, 1.0, -200.0, 0.5, 0.0, 100.0, 20.0].into();
        let both: HTau = [1e4, 1e6, -200.0, 0.5, 1e-9, -200.0, 0.5].into();
        for h in [b_caps, a_caps, both] {
            // the caps are at -525 mV
            for v in [-5e3, -700.0, -530.0, -526.0, -524.0, -500.0] {
                let d = 1e-4;
                let up = rate_b::<Lanes>(&c, &h, v + d, 0.3);
                let down = rate_b::<Lanes>(&c, &h, v - d, 0.3);
                let dv = jac_b::<Lanes>(&c, &h, v, 0.3).0;
                // against the uncapped slope's size, 1 / (k tau)
                let err = (dv - (up - down) / (2.0 * d)).abs() * tau(&h, v) * 0.5;
                assert!(err < 1e-7, "{h:?} at {v}: {dv} ({err:e})");
            }
        }
    }

    /// Both reported in #248's review, where the rate itself is ordinary:
    /// the first term's slope, taken as 1 - 1, was lost far below v_a, and
    /// the square of scaled coefficients overflowed.
    #[test]
    fn the_jacobian_does_not_depend_on_the_coefficients_scale() {
        let c = gating();
        let h = khurana().fast;
        let slope = |t: &HTau, v: f64| {
            let d = 1e-4;
            (rate_b::<Lanes>(&c, t, v + d, 0.3) - rate_b::<Lanes>(&c, t, v - d, 0.3)) / (2.0 * d)
        };
        let steep = HTau {
            a: 7.4e22,
            b: 0.0,
            ..h
        };
        for v in [-100.0, -61.0, -59.9] {
            let (dv, want) = (jac_b::<Lanes>(&c, &steep, v, 0.3).0, slope(&steep, v));
            assert!((dv - want).abs() < 1e-6 * want.abs(), "{v}: {dv} vs {want}");
        }
        for scale in [1e-160, 1e160] {
            let scaled = HTau {
                num: h.num * scale,
                a: h.a * scale,
                b: h.b * scale,
                ..h
            };
            for v in [-100.0, -68.0, -60.0, 20.0] {
                let (got, want) = (
                    jac_b::<Lanes>(&c, &scaled, v, 0.3),
                    jac_b::<Lanes>(&c, &h, v, 0.3),
                );
                assert!((got.0 - want.0).abs() < 1e-12 * want.0.abs(), "{v}");
                assert!((got.1 - want.1).abs() < 1e-12 * want.1.abs(), "{v}");
                assert!((want.0 - slope(&h, v)).abs() < 1e-7 * want.0.abs(), "{v}");
            }
        }
    }

    /// Random numbers from the whole range `constants.two_gate_h` accepts
    /// (`constants._HTAU_LIMITS`), where the gate is neither frozen nor
    /// faster than 1e-9 ms.
    #[test]
    fn the_jacobian_is_exact_in_the_whole_accepted_range() {
        let (c, mut seed, mut taken) = (gating(), 248u64, 0);
        let mut unit = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..20000 {
            let mut log = |low: f64, high: f64| low * (high / low).powf(unit());
            let (num, a, b) = (log(1e-3, 1e9), log(1e-9, 1e6), log(1e-9, 1e6));
            let (k_a, k_b) = (log(0.5, 100.0), log(0.5, 100.0));
            let [v_a, v_b, v] = [(); 3].map(|_| -200.0 + 300.0 * unit());
            let h: HTau = [num, a, v_a, k_a, b, v_b, k_b].into();
            let t = tau(&h, v);
            if !(1e-9..1e12).contains(&t) {
                continue;
            }
            taken += 1;
            let d = 1e-4;
            let up = rate_b::<Lanes>(&c, &h, v + d, 0.3);
            let down = rate_b::<Lanes>(&c, &h, v - d, 0.3);
            let (dv, dx) = jac_b::<Lanes>(&c, &h, v, 0.3);
            // the size of the terms the slope is a sum of
            let scale = (c.ainf_k.abs() + 1.0 / k_a + 1.0 / k_b) / t;
            let err = (dv - (up - down) / (2.0 * d)).abs() / scale;
            assert!(err < 1e-7, "{h:?} at {v}: {dv} ({err:e})");
            assert!((dx * t + 1.0).abs() < 1e-12, "{h:?} at {v}");
        }
        assert!(taken > 5000, "{taken}");
    }

    /// Central differences of `eval` against `jacobian` on `pattern`, and no
    /// change at all off it.
    fn check_jacobian(
        name: &str,
        x: &[f64],
        pattern: (&[usize], &[usize]),
        eval: &dyn Fn(&[f64], &mut [f64]),
        jac: &[f64],
    ) {
        let ns = x.len();
        let mut full = vec![None; ns * ns];
        let mut scale = vec![f64::MIN_POSITIVE; ns];
        for ((&r, &c), &j) in pattern.0.iter().zip(pattern.1).zip(jac) {
            assert!(full[r * ns + c].replace(j).is_none(), "{name}: twice");
            assert!(j.is_finite(), "{name}: ({r}, {c})");
            scale[r] = scale[r].max(j.abs());
        }
        let (mut up, mut down) = (vec![0.0; ns], vec![0.0; ns]);
        for c in 0..ns {
            let h = 1e-5 * (1.0 + x[c].abs());
            let mut y = x.to_vec();
            y[c] = x[c] + h;
            eval(&y, &mut up);
            y[c] = x[c] - h;
            eval(&y, &mut down);
            for r in 0..ns {
                let Some(j) = full[r * ns + c] else {
                    assert_eq!(up[r], down[r], "{name}: ({r}, {c}) is off the pattern");
                    continue;
                };
                let fd = (up[r] - down[r]) / (2.0 * h);
                let err = (j - fd).abs() / scale[r];
                assert!(err < 1e-7, "{name}: ({r}, {c}) {j} vs {fd} ({err:e})");
            }
        }
    }

    /// The multi cells: the slow gate alone, after the M gate, frozen, and
    /// with the KHT preset's squared gate (#246).
    pub(crate) fn multi_cells() -> Vec<(&'static str, Params, usize)> {
        let mut frozen = model_params();
        frozen.active = [true, true, true, true, true, false];
        let mut squared = model_params();
        squared.gating.kht_power = 2.0;
        vec![
            ("b", model_params(), 7),
            ("b and p^2", squared, 7),
            ("M and b", m_params(false), 8),
            ("b frozen", frozen, 7),
        ]
    }

    pub(crate) fn multi_state(rhs: &MultiRhs) -> Vec<f64> {
        let mut x = state();
        (x[1], x[2]) = (-60.0, -59.0); // the two removable points
        let n = rhs.nstates();
        x.extend((x.len()..n).map(|j| 0.03 + 0.9 * ((j * 53 % 97) as f64 / 100.0)));
        x
    }

    #[test]
    fn multis_slow_gate_is_the_last_block_and_its_jacobian_is_exact() {
        for (name, p, gates) in multi_cells() {
            let one = MultiRhs::new(p.clone(), &StimSpec::default()).unwrap();
            let rhs = one.clone().with_two_gate_h(Some(khurana()));
            assert_eq!((rhs.gates(), rhs.nstates()), (gates, (gates + 1) * 45));
            let x = multi_state(&rhs);
            let ns = x.len();
            let mut dx = vec![0.0; ns];
            rhs.eval(1.0, &x, &mut dx);
            // dV is one gate's at the mixed open fraction; the rates are rate_b
            let (c, h) = (gating(), khurana());
            let mut mixed = x[..ns - 45].to_vec();
            for i in 0..45 {
                let (a, b) = (x[6 * 45 + i], x[ns - 45 + i]);
                mixed[6 * 45 + i] = h.open(a, b);
                assert!((h.open(a, b) - 0.65 * a - 0.35 * b).abs() < 1e-15);
                let moves = if name == "b frozen" { 0.0 } else { 1.0 };
                assert_eq!(
                    dx[6 * 45 + i],
                    moves * rate_b::<Lanes>(&c, &h.fast, x[i], a)
                );
                assert_eq!(
                    dx[ns - 45 + i],
                    moves * rate_b::<Lanes>(&c, &h.slow, x[i], b)
                );
            }
            let mut want = vec![0.0; ns - 45];
            one.eval(1.0, &mixed, &mut want);
            assert_eq!(dx[..6 * 45], want[..6 * 45], "{name}");
            assert_eq!(dx[7 * 45..ns - 45], want[7 * 45..], "{name}");

            let (parent, child) = rhs.edges();
            let (rows, cols) = tree_jac_sparsity(45, parent, child, gates);
            let mut jac = vec![f64::NAN; rows.len()];
            rhs.jacobian(1.0, &x, &mut jac);
            let eval = |y: &[f64], d: &mut [f64]| rhs.eval(1.0, y, d);
            check_jacobian(name, &x, (&rows, &cols), &eval, &jac);
            // None takes it out again
            assert_eq!(rhs.with_two_gate_h(None).nstates(), ns - 45);
        }
    }

    #[test]
    fn twos_slow_gates_come_last_and_their_jacobian_is_exact() {
        let squared = Gating {
            kht_power: 2.0,
            ..gating()
        };
        for (name, p, c) in [
            ("b", params(1.0), gating()),
            ("M and b", two_m_params(2.0), gating()),
            ("KHT2 and b", kht2_params(1.0, false), gating()),
            ("KHT2, p^2 and b", kht2_params(1.0, false), squared),
        ] {
            let s = spec("EPSGpair", 5.0, 5.2, 50.0);
            let one = TwoCptRhs::new(p, c.clone(), &s).unwrap();
            let rhs = one.clone().with_two_gate_h(Some(khurana()));
            let ns = rhs.nstates();
            assert_eq!(ns, one.nstates() + 2);
            for (v1, v2) in [(-68.0, -68.0), (-60.0, -59.0), (-95.0, -20.0)] {
                let mut x = vec![v1, v2];
                x.extend((2..ns).map(|j| 0.05 + 0.055 * j as f64));
                let (h, t) = (khurana(), 5.3);
                let mut dx = vec![0.0; ns];
                rhs.eval(t, &x, &mut dx);
                let mut mixed = x[..ns - 2].to_vec();
                for k in 0..2 {
                    let (a, b) = (x[9 + k], x[ns - 2 + k]);
                    mixed[9 + k] = h.open(a, b);
                    assert_eq!(dx[9 + k], rate_b::<Lanes>(&c, &h.fast, x[k], a));
                    assert_eq!(dx[ns - 2 + k], rate_b::<Lanes>(&c, &h.slow, x[k], b));
                }
                let mut want = vec![0.0; ns - 2];
                one.eval(t, &mixed, &mut want);
                assert_eq!(dx[..9], want[..9], "{name}");
                assert_eq!(dx[11..ns - 2], want[11..], "{name}");

                let mut jac = vec![f64::NAN; rhs.pattern().0.len()];
                rhs.jacobian(t, &x, &mut jac);
                let eval = |y: &[f64], d: &mut [f64]| rhs.eval(t, y, d);
                check_jacobian(name, &x, rhs.pattern(), &eval, &jac);
            }
            let off = rhs.with_two_gate_h(None);
            assert_eq!((off.nstates(), off.pattern()), (ns - 2, one.pattern()));
        }
    }

    /// Ko et al 2016's axon curve (`constants.IH_AXON_KO_2016`), as `ainf`'s
    /// v and k (#246).
    const KO_AXON: (f64, f64) = (64.4, 0.1);

    /// [`gating`] with Ko et al 2016's curves: the soma's and the axon's.
    fn ko_gating() -> [Gating; 2] {
        [(65.7, 1.0 / 8.7), KO_AXON].map(|(ainf_v, ainf_k)| Gating {
            ainf_v,
            ainf_k,
            ..gating()
        })
    }

    #[test]
    fn multis_axon_takes_its_own_h_curve_and_the_jacobian_is_exact() {
        let [soma, axon] = ko_gating();
        let stop = 40; // the compartments from here on are not axon
        for (name, p, _) in multi_cells() {
            let p = Params {
                gating: soma.clone(),
                ..p
            };
            let moves = if p.active[5] { 1.0 } else { 0.0 };
            for h in [None, Some(khurana())] {
                let plain = MultiRhs::new(p.clone(), &StimSpec::default())
                    .unwrap()
                    .with_two_gate_h(h);
                let rhs = plain
                    .clone()
                    .with_axon_h(Some((stop, KO_AXON.0, KO_AXON.1)));
                let x = multi_state(&rhs);
                let ns = x.len();
                let (mut got, mut old) = (vec![0.0; ns], vec![0.0; ns]);
                rhs.eval(1.0, &x, &mut got);
                plain.eval(1.0, &x, &mut old);
                let n_slow = if h.is_some() { 45 } else { 0 };
                for i in 0..ns {
                    let k = i % 45;
                    let slow = i >= ns - n_slow;
                    let is_h = (6 * 45..7 * 45).contains(&i) || slow;
                    let in_axon = (1..stop).contains(&k);
                    if !(is_h && in_axon) {
                        assert_eq!(got[i], old[i], "{name}: {i}");
                    } else if let Some(h) = &h {
                        let tau = if slow { &h.slow } else { &h.fast };
                        assert_eq!(got[i], moves * rate_b::<Lanes>(&axon, tau, x[k], x[i]));
                        assert!(moves == 0.0 || got[i] != old[i], "{name}: {i}");
                    } else {
                        assert!(moves == 0.0 || got[i] != old[i], "{name}: {i}");
                    }
                }
                let (parent, child) = rhs.edges();
                let (rows, cols) = tree_jac_sparsity(45, parent, child, rhs.gates());
                let mut jac = vec![f64::NAN; rows.len()];
                rhs.jacobian(1.0, &x, &mut jac);
                let eval = |y: &[f64], d: &mut [f64]| rhs.eval(1.0, y, d);
                check_jacobian(name, &x, (&rows, &cols), &eval, &jac);
                // None, and the soma's curve, are the run without it
                for same in [None, Some((stop, soma.ainf_v, soma.ainf_k))] {
                    rhs.clone().with_axon_h(same).eval(1.0, &x, &mut got);
                    assert_eq!(got, old, "{name}");
                }
            }
        }
    }

    #[test]
    fn twos_axon_takes_its_own_h_curve_and_the_jacobian_is_exact() {
        let [soma, axon] = ko_gating();
        let s = spec("EPSGpair", 5.0, 5.2, 50.0);
        for (name, p) in [("one", params(1.0)), ("M", two_m_params(2.0))] {
            for h in [None, Some(khurana())] {
                let build = |g: &Gating, g2: &Gating| {
                    let p = crate::two::TwoParams {
                        ih_vhalf2: g2.ainf_v,
                        ih_k2: g2.ainf_k,
                        ..p.clone()
                    };
                    TwoCptRhs::new(p, g.clone(), &s).unwrap().with_two_gate_h(h)
                };
                let rhs = build(&soma, &axon);
                let ns = rhs.nstates();
                let mut x = vec![-60.0, -59.0];
                x.extend((2..ns).map(|j| 0.05 + 0.055 * j as f64));
                let eval = |rhs: &TwoCptRhs| {
                    let mut dx = vec![0.0; ns];
                    rhs.eval(5.3, &x, &mut dx);
                    dx
                };
                // the soma's gates (a1, b1) as with its curve in both, the
                // axon's (a2, b2) as with its own in both
                let got = eval(&rhs);
                let (one, two) = (eval(&build(&soma, &soma)), eval(&build(&axon, &axon)));
                let slow2 = if h.is_some() { ns - 1 } else { 10 };
                for i in 0..ns {
                    let want = if i == 10 || i == slow2 { &two } else { &one };
                    assert_eq!(got[i], want[i], "{name}: {i}");
                }
                assert!(got[10] != one[10] && got[slow2] != one[slow2]);

                let mut jac = vec![f64::NAN; rhs.pattern().0.len()];
                rhs.jacobian(5.3, &x, &mut jac);
                let f = |y: &[f64], d: &mut [f64]| rhs.eval(5.3, y, d);
                check_jacobian(name, &x, rhs.pattern(), &f, &jac);
            }
        }
    }
}
