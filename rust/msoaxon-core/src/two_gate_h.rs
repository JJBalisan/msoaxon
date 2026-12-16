//! The two-gate h current (#248): a fast and a slow gate with one steady
//! state, shared by both models, as `constants.TwoGateH`.

use crate::core::{finite_over, logistic, relax, Gating};

/// One time constant of the two-gate h current (`constants.HTau`, #248):
/// num / (a (V - v_a) / (1 - exp(-(V - v_a) / k_a)) + b exp(-(V - v_b) / k_b)),
/// `num` already divided by the rate factor.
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
    /// `constants.h_open`: f a + (1 - f) b, and exactly a when b is a.
    pub(crate) fn open(&self, a: f64, b: f64) -> f64 {
        b + self.fast_share * (a - b)
    }
}

/// `constants._linoid`: x / (1 - exp(-x)), 1 at x = 0, without overflow.
fn linoid(x: f64) -> f64 {
    let y = x.abs();
    if y == 0.0 {
        1.0
    } else {
        y * x.min(0.0).exp() / -(-y).exp_m1()
    }
}

/// d `linoid` / dx: (1 - e - x e) / (1 - e)^2 with e = exp(-x), its series
/// 1/2 + x/6 - x^3/180 near 0, where that cancels, and 1 - `d_linoid(-x)` below 0.
fn d_linoid(x: f64) -> f64 {
    if x.abs() < 1e-2 {
        (1.0 + x / 3.0 * (1.0 - x * x / 30.0)) / 2.0
    } else if x < 0.0 {
        1.0 - d_linoid(-x)
    } else {
        let d = -(-x).exp_m1();
        (d - x * (-x).exp()) / (d * d)
    }
}

/// A gate of the two-gate h current, in numpy's float order; both models'.
pub(crate) fn rate_b(c: &Gating, tau: &HTau, v: f64, x: f64) -> f64 {
    let inf = 1.0 / (1.0 + (c.ainf_k * (v + c.ainf_v)).exp());
    let d = tau.a * tau.k_a * linoid((v - tau.v_a) / tau.k_a)
        + tau.b * (-(v - tau.v_b) / tau.k_b).exp();
    (inf - x) / (tau.num / d)
}

pub(crate) fn jac_b(c: &Gating, tau: &HTau, v: f64, x: f64) -> (f64, f64) {
    let (inf, ds) = logistic(c.ainf_k * (v + c.ainf_v));
    let s = (v - tau.v_a) / tau.k_a;
    let e = tau.b * (-(v - tau.v_b) / tau.k_b).exp();
    let d = tau.a * tau.k_a * linoid(s) + e;
    let d_d = tau.a * d_linoid(s) - e / tau.k_b;
    relax(
        inf,
        ds * c.ainf_k,
        x,
        tau.num / d,
        finite_over(-tau.num * d_d, d),
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::core::tests::{gating, m_params, model_params, state};
    use crate::core::{tree_jac_sparsity, MultiRhs, Params, StimSpec};
    use crate::two::tests::{kht2_params, m_params as two_m_params, params, spec};
    use crate::two::TwoCptRhs;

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
        1.0 / (rate_b(&c, h, v, 0.0) - rate_b(&c, h, v, 1.0))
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
        assert_eq!(linoid(0.0), 1.0);
        assert_eq!((linoid(1e4), linoid(-1e4)), (1e4, 0.0));
        for v in [-1e3, 1e3] {
            for t in [&h.fast, &h.slow] {
                let (dv, dx) = jac_b(&gating(), t, v, 0.5);
                assert!(dv.is_finite() && dx.is_finite(), "{v}");
            }
        }
    }

    #[test]
    fn the_linoids_slope_is_exact_through_its_series() {
        // the closed form, exact to about 1e-16 / x^2, and the symmetry
        for x in [2e-3, 5e-3, 9.9e-3, 1.1e-2, 0.3, 2.0, 40.0_f64] {
            let e = (-x).exp();
            let want = (1.0 - e - x * e) / (1.0 - e).powi(2);
            let tol = 1e-12 + 1e-15 / (x * x);
            assert!((d_linoid(x) - want).abs() < tol, "{x}");
            assert!((d_linoid(-x) - 1.0 + want).abs() < tol, "{x}");
        }
        assert_eq!(2.0 * d_linoid(0.0), 1.0);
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

    /// The multi cells: the slow gate alone, after the M gate, and frozen.
    pub(crate) fn multi_cells() -> Vec<(&'static str, Params, usize)> {
        let mut frozen = model_params();
        frozen.active = [true, true, true, true, true, false];
        vec![
            ("b", model_params(), 7),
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
                assert_eq!(dx[6 * 45 + i], moves * rate_b(&c, &h.fast, x[i], a));
                assert_eq!(dx[ns - 45 + i], moves * rate_b(&c, &h.slow, x[i], b));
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
        for (name, p) in [
            ("b", params(1.0)),
            ("M and b", two_m_params(2.0)),
            ("KHT2 and b", kht2_params(1.0, false)),
        ] {
            let s = spec("EPSGpair", 5.0, 5.2, 50.0);
            let one = TwoCptRhs::new(p, gating(), &s).unwrap();
            let rhs = one.clone().with_two_gate_h(Some(khurana()));
            let ns = rhs.nstates();
            assert_eq!(ns, one.nstates() + 2);
            for (v1, v2) in [(-68.0, -68.0), (-60.0, -59.0), (-95.0, -20.0)] {
                let mut x = vec![v1, v2];
                x.extend((2..ns).map(|j| 0.05 + 0.055 * j as f64));
                let (c, h, t) = (gating(), khurana(), 5.3);
                let mut dx = vec![0.0; ns];
                rhs.eval(t, &x, &mut dx);
                let mut mixed = x[..ns - 2].to_vec();
                for k in 0..2 {
                    let (a, b) = (x[9 + k], x[ns - 2 + k]);
                    mixed[9 + k] = h.open(a, b);
                    assert_eq!(dx[9 + k], rate_b(&c, &h.fast, x[k], a));
                    assert_eq!(dx[ns - 2 + k], rate_b(&c, &h.slow, x[k], b));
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
}
