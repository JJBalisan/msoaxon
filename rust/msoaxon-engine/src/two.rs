//! The right-hand side of msoaxon's two-compartment model, in plain Rust.
//!
//! Origin: the MATLAB files `TwoCpt.m` and `TwoCptODE.m` of msoaxon 1.x,
//! which started from the code of Joshua H. Goldwyn, Michiel W. H. Remme and
//! John Rinzel for their paper of 2019 (PLoS Comput Biol 15:e1006476),
//! <https://github.com/jhgoldwyn/TwoCompartmentModel>, GPL-3.0, and were
//! changed from 2019 on.
//!
//! A port of the numpy equations of msoaxon 1.x (`tests/reference` repeats
//! them; `two.applied_current` is their input), in their floating-point
//! order, operation for operation, as [`crate::core`]: bit-identical where
//! numpy and Rust call the same libm (darwin-arm64), close elsewhere. The
//! gating kinetics are `core.rs`'s expressions on the same [`Gating`]
//! constants; the parameters are `two.get_params`'s, resolved there, so the
//! quirks `TwoCpt.m` settles in its parameters (the `'Active-sodium'`
//! spelling, KLT inactivation `z` frozen at rest) come in as values. The
//! one `TwoCptODE.m` keeps in its equations is kept here: every stimulus
//! but "Events" is driven by the soma voltage V1, also when it enters the
//! axon compartment.
//!
//! The state is `two.py`'s: V1, V2, w1, h1, w2, m1, m2, h2, p, a1, a2, and,
//! with the M-type K current on (gM1 or gM2 not 0, #85), u1, u2; with the
//! axon compartment's KHT on (gKHT2 not 0, #85), u1, u2 and p2. The
//! two-gate h current (#248) adds its slow gates b1 and b2 after all of them.

use std::collections::HashMap;
use std::sync::Arc;

use crate::consts::RAMP_RISE;

use crate::core::{
    copied, d_open_p, jac_a, jac_h, jac_m, jac_p, jac_u, jac_w, on, open_p, rate_h, rate_m, rate_p,
    rate_u, rate_w, CoreError, Epsg, EventInputs, EventTable, Gating, StepBound, Table,
};
use crate::two_gate_h::{jac_b, rate_b, TwoGateH};
use crate::vexp::Libm;

/// The number of states without the M current.
pub const NSTATES: usize = 11;

/// The number of states with it: u1 and u2 appended.
pub const NSTATES_M: usize = 13;

/// The number of states with the axon's KHT: u1, u2 and p2 appended.
pub const NSTATES_KHT2: usize = 14;

/// The most states there can be: b1 and b2 after those.
const NSTATES_MAX: usize = NSTATES_KHT2 + 2;

/// The M gates' state indices and compartments.
const M_GATES: [(usize, usize); 2] = [(11, 0), (12, 1)];

/// The axon's KHT gate p2: its state index and compartment.
const P2_GATE: (usize, usize) = (13, 1);

/// Each gate's state index and its compartment (0 the soma, 1 the axon).
const GATES: [(usize, usize); 9] = [
    (2, 0),  // w1
    (3, 0),  // h1
    (4, 1),  // w2
    (5, 0),  // m1
    (6, 1),  // m2
    (7, 1),  // h2
    (8, 0),  // p
    (9, 0),  // a1
    (10, 1), // a2
];

/// Declares `TwoParams`, one `f64` per field of `two.TwoCptParams` the
/// right-hand side reads, and its constructor from the dict that
/// `_fast._build_two` passes (`dataclasses.asdict`). Each field is
/// `name = "TwoCptParams name"`.
macro_rules! two_params {
    ($($(#[$doc:meta])* $field:ident = $name:literal),* $(,)?) => {
        /// `two.get_params`'s parameters.
        #[derive(Clone, Debug)]
        pub struct TwoParams {
            $($(#[$doc])* pub $field: f64,)*
        }

        impl TwoParams {
            /// Every name `from_map` reads.
            pub const NAMES: &'static [&'static str] = &[$($name),*];
            /// The names it takes and does not read ([`UNREAD`]).
            pub const UNREAD: &'static [&'static str] = UNREAD;

            /// Reads every field from `map`; a missing name, or one that is
            /// neither a field nor in [`UNREAD`], is an error, so a new
            /// knob in `TwoCptParams` cannot be dropped unnoticed.
            pub fn from_map(map: &HashMap<String, f64>) -> Result<Self, CoreError> {
                const NAMES: &[&str] = TwoParams::NAMES;
                if let Some(name) = map
                    .keys()
                    .find(|k| !NAMES.contains(&k.as_str()) && !UNREAD.contains(&k.as_str()))
                {
                    return Err(CoreError(format!("unknown two_cpt parameter {name:?}")));
                }
                let get = |name: &str| {
                    map.get(name).copied().ok_or_else(|| {
                        CoreError(format!("missing two_cpt parameter {name:?}"))
                    })
                };
                Ok(TwoParams {
                    $($field: get($name)?,)*
                })
            }
        }
    };
}

/// The fields of `TwoCptParams` that only set the others in `get_params`,
/// and the h and KHT fits (#246), which arrive in [`Gating`].
const UNREAD: &[&str] = &[
    "couple12",
    "couple21",
    "Vrest",
    "gTot1",
    "gTot2",
    "tau1",
    "tau2",
    "ih_vhalf",
    "ih_k",
    "ih_tau_c",
    "ih_tau_a",
    "ih_tau_v",
    "ih_tau_w",
    "kht_vhalf",
    "kht_k",
    "kht_power",
    "kht_tau",
];

two_params! {
    /// Capacitances [pF] and the coupling conductance [nS].
    cap1 = "cap1", cap2 = "cap2", g_c = "gC",
    /// Leak conductances [nS] and reversal [mV].
    g_lk1 = "glk1", g_lk2 = "glk2", e_lk = "Elk",
    /// Na conductances [nS], reversal [mV], resting currents [pA] and the
    /// (negated) inactivation midpoints.
    g_na1 = "gNa1", g_na2 = "gNa2", e_na = "ENa", ina0_1 = "INa0_1", ina0_2 = "INa0_2",
    na_vhalf1 = "na_vhalf1", na_vhalf2 = "na_vhalf2",
    /// KLT conductances, reversal, resting currents and the frozen `z`.
    g_klt1 = "gKLT1", g_klt2 = "gKLT2", e_k = "EK", iklt0_1 = "IKLT0_1",
    iklt0_2 = "IKLT0_2", z_rest = "z_rest",
    /// h conductances, reversal and resting currents.
    g_h1 = "gh1", g_h2 = "gh2", v_h = "Vh", ih0_1 = "Ih0_1", ih0_2 = "Ih0_2",
    /// The soma's KHT conductance, reversal and resting current.
    g_kht = "gKHT", v_k = "VK", ikht0 = "IKHT0",
    /// The compartment the stimulus enters: 1 the soma, else the axon.
    iapp_loc = "IappLoc",
    /// The M-type K conductances [nS] and resting currents [pA] (#85);
    /// both conductances 0 is no M current and 11 states.
    g_m1 = "gM1", g_m2 = "gM2", im0_1 = "IM0_1", im0_2 = "IM0_2",
    /// The axon compartment's KHT conductance [nS] and resting current
    /// [pA] (#85); 0 is none.
    g_kht2 = "gKHT2", ikht0_2 = "IKHT0_2",
    /// The axon's h activation, `ainf`'s v and k there (#246); the soma's
    /// are in [`Gating`].
    ih_vhalf2 = "ih_vhalf2", ih_k2 = "ih_k2",
}

/// The stimulus, with the fields of `_common.stimulus` that
/// `two.applied_current` reads.
///
/// `epsg` is (1 / peak, decay, rise) (`s.inv_peak` and `s.epsg_tau`);
/// ramp2 starts at `consts::RAMP_RISE`. `Default` is "none".
#[derive(Clone, Debug)]
pub struct TwoStimSpec {
    pub stim_type: String,
    pub start: f64,
    pub stop: f64,
    pub amp: f64,
    pub t_end: f64,
    pub slope: f64,
    pub t_top: f64,
    pub two_pi_f: f64,
    pub epsg: (f64, f64, f64),
    pub t_syn: Option<Vec<f64>>,
    pub g_syn: Option<Vec<f64>>,
    pub vsyn: f64,
    pub diff: Option<f64>,
    /// The event table of "Events"; `amp` is the run's `I`.
    pub events: Option<EventTable>,
}

impl Default for TwoStimSpec {
    fn default() -> Self {
        TwoStimSpec {
            stim_type: "none".to_string(),
            start: 0.0,
            stop: 0.0,
            amp: 0.0,
            t_end: 0.0,
            slope: 0.0,
            t_top: 0.0,
            two_pi_f: 0.0,
            epsg: (1.0, 1.0, 1.0),
            t_syn: None,
            g_syn: None,
            vsyn: 0.0,
            diff: None,
            events: None,
        }
    }
}

/// One stimulus, as `applied_current` (and `event_currents`) apply it.
#[derive(Clone, Debug)]
enum Stim {
    None,
    Step {
        start: f64,
        stop: f64,
        amp: f64,
    },
    Ramp {
        start: f64,
        t_top: f64,
        amp: f64,
        slope: f64,
    },
    Ramp2 {
        rise: f64,
        amp: f64,
        slope: f64,
    },
    Sine {
        start: f64,
        stop: f64,
        amp: f64,
        two_pi_f: f64,
    },
    /// Synaptic, and SynapticPair with `pair` = (diff, t_end).
    Synaptic {
        start: f64,
        stop: f64,
        table: Arc<Table>,
        vsyn: f64,
        pair: Option<(f64, f64)>,
    },
    Epsg {
        start: f64,
        amp: f64,
        w: Epsg,
    },
    EpsgPair {
        start: f64,
        td: f64,
        amp: f64,
        w: Epsg,
    },
    /// Each event at compartment `k`: 0 the soma (node 1), 1 the axon.
    Events(EventInputs),
}

impl Stim {
    /// Sets the amplitude, the run's `I`, as rebuilding the stimulus with
    /// it would; for a search, whose runs differ in nothing else. A
    /// stimulus without one (none, Synaptic) is an error.
    fn set_amp(&mut self, to: f64) -> Result<(), CoreError> {
        match self {
            Stim::Step { amp, .. }
            | Stim::Ramp { amp, .. }
            | Stim::Ramp2 { amp, .. }
            | Stim::Sine { amp, .. }
            | Stim::Epsg { amp, .. }
            | Stim::EpsgPair { amp, .. } => *amp = to,
            Stim::Events(e) => e.set_amp(to),
            _ => return Err(CoreError("this stimulus has no amplitude to set".into())),
        }
        Ok(())
    }

    /// Holds an event list's first `n` peaks under `set_amp`; any other
    /// stimulus is an error.
    fn hold(&mut self, n: usize) -> Result<(), CoreError> {
        match self {
            Stim::Events(e) => e.hold(n),
            _ => Err(CoreError("only Events can hold events".into())),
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
            Stim::EpsgPair { start, td, w, .. } => {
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
    /// trials. Any other stimulus is an error.
    fn set_pair(&mut self, to: f64, stop: f64) -> Result<(), CoreError> {
        match self {
            Stim::EpsgPair { start, td, .. } => (*start, *td) = (to, stop - to),
            _ => return Err(CoreError("this stimulus is not an EPSG pair".into())),
        }
        Ok(())
    }

    /// `applied_current` at (t, V1), for every stimulus but "Events".
    fn applied(&self, t: f64, v1: f64) -> f64 {
        match *self {
            Stim::None | Stim::Events(..) => 0.0,
            Stim::Step { start, stop, amp } => {
                if start <= t && t < stop {
                    amp
                } else {
                    0.0
                }
            }
            Stim::Ramp {
                start,
                t_top,
                amp,
                slope,
            } => on(start <= t && t <= t_top) * amp * (t - start) * slope,
            Stim::Ramp2 { rise, amp, slope } => {
                let b = on(t >= rise) * amp * (t - rise) * slope;
                // Python's min(amp, b), or max(amp, b) for a negative ramp,
                // which falls to its target and holds there (deep review A3)
                if amp < 0.0 {
                    if b > amp {
                        b
                    } else {
                        amp
                    }
                } else if b < amp {
                    b
                } else {
                    amp
                }
            }
            Stim::Sine {
                start,
                stop,
                amp,
                two_pi_f,
            } => {
                let wave = (two_pi_f * (t - start) / 1000.0).sin();
                on(start <= t && t <= stop) * amp * wave * on(wave > 0.0)
            }
            Stim::Synaptic {
                start,
                stop,
                ref table,
                vsyn,
                pair,
            } => -on(start <= t && t <= stop) * self.synaptic_g(t, table, pair) * (v1 - vsyn),
            Stim::Epsg { start, amp, w } => {
                let te = t - start;
                amp * (0.0 - v1) * on(te >= 0.0) * w.unitary(te)
            }
            Stim::EpsgPair { start, td, amp, w } => {
                let te = t - start;
                amp * (0.0 - v1) * w.pair(te, td)
            }
        }
    }

    /// The synaptic conductance: the table at t, plus at t + diff for a
    /// pair (0 once t + diff reaches t_end).
    fn synaptic_g(&self, t: f64, table: &Table, pair: Option<(f64, f64)>) -> f64 {
        match pair {
            None => table.interp(t),
            Some((diff, t_end)) => {
                let g2 = if t + diff < t_end {
                    table.interp(t + diff)
                } else {
                    0.0
                };
                table.interp(t) + g2
            }
        }
    }

    /// d `applied` / d V1, under the same on/off conditions.
    fn applied_slope(&self, t: f64) -> f64 {
        match *self {
            Stim::Synaptic {
                start,
                stop,
                ref table,
                pair,
                ..
            } => -on(start <= t && t <= stop) * self.synaptic_g(t, table, pair),
            Stim::Epsg { start, amp, w } => {
                let te = t - start;
                -amp * on(te >= 0.0) * w.unitary(te)
            }
            Stim::EpsgPair { start, td, amp, w } => {
                let te = t - start;
                -amp * w.pair(te, td)
            }
            _ => 0.0,
        }
    }
}

/// `np.sum` of a float64 array: numpy's pairwise summation (fewer than 8
/// values in a row from -0.0, 8 accumulators up to 128, halves above),
/// added to the reduction's identity 0.0.
fn np_sum(a: &[f64]) -> f64 {
    fn pairwise(a: &[f64]) -> f64 {
        let n = a.len();
        if n < 8 {
            let mut res = -0.0;
            for v in a {
                res += v;
            }
            res
        } else if n <= 128 {
            let mut r = [0.0; 8];
            r.copy_from_slice(&a[..8]);
            let mut i = 8;
            while i < n - n % 8 {
                for (j, acc) in r.iter_mut().enumerate() {
                    *acc += a[i + j];
                }
                i += 8;
            }
            let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            for v in &a[i..] {
                res += v;
            }
            res
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            pairwise(&a[..n2]) + pairwise(&a[n2..])
        }
    }
    0.0 + pairwise(a)
}

/// `constants.ainf` / `taua` as numpy evaluates them: `(V + 61.5) ** 2`
/// on a numpy scalar is libm pow, not the s * s of numpy's arrays
/// (`core::rate_a`); the two differ in the last bit now and then. LLVM folds
/// powf(2.0) into s * s, so the exponent is hidden from it.
pub(crate) fn rate_a(c: &Gating, v: f64, x: f64) -> f64 {
    let inf = 1.0 / (1.0 + (c.ainf_k * (v + c.ainf_v)).exp());
    let s = v + c.taua_v;
    let sq = s.powf(std::hint::black_box(2.0));
    let tau = c.taua_temp * (c.taua_c + c.taua_a * (-sq / c.taua_k).exp());
    (inf - x) / tau
}

/// The right-hand side of one `two_cpt` run: f(t, x) -> dx/dt.
#[derive(Clone, Debug)]
pub struct TwoCptRhs {
    p: TwoParams,
    gating: Gating,
    /// `gating` with the axon's h activation curve, for the axon's h gates.
    axon_gating: Gating,
    stim: Stim,
    /// Whether the stimulus enters the soma (`IappLoc == 1`).
    soma_input: bool,
    /// Whether the state has the M gates (`TwoCptParams.has_u`).
    m_on: bool,
    /// Whether the axon's KHT is on (`TwoCptParams.has_kht2`).
    kht2_on: bool,
    /// The two-gate h current, or None: one gate (#248).
    two_gate_h: Option<TwoGateH>,
    /// [`jac_sparsity`] (with the slow h gates, if any), built once.
    rows: Vec<usize>,
    cols: Vec<usize>,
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

impl TwoCptRhs {
    /// A copy, or `no_memory`'s error where `clone` would end the process
    /// (`integrate::Model::try_clone`).
    pub fn try_clone(&self) -> Result<Self, CoreError> {
        Ok(TwoCptRhs {
            p: self.p.clone(),
            gating: self.gating.clone(),
            axon_gating: self.axon_gating.clone(),
            stim: self.stim.try_clone()?,
            soma_input: self.soma_input,
            m_on: self.m_on,
            kht2_on: self.kht2_on,
            two_gate_h: self.two_gate_h,
            rows: copied(&self.rows)?,
            cols: copied(&self.cols)?,
        })
    }

    /// Builds the right-hand side of one run.
    pub fn new(p: TwoParams, gating: Gating, spec: &TwoStimSpec) -> Result<Self, CoreError> {
        let TwoStimSpec {
            ref stim_type,
            start,
            stop,
            amp,
            t_end,
            slope,
            t_top,
            two_pi_f,
            epsg,
            ref t_syn,
            ref g_syn,
            vsyn,
            diff,
            ref events,
        } = *spec;
        let w = Epsg::from(epsg);
        let stim = match stim_type.as_str() {
            "none" => Stim::None,
            "step" => Stim::Step { start, stop, amp },
            "ramp" => Stim::Ramp {
                start,
                t_top,
                amp,
                slope,
            },
            "ramp2" => Stim::Ramp2 {
                rise: RAMP_RISE,
                amp,
                slope,
            },
            "sine" => Stim::Sine {
                start,
                stop,
                amp,
                two_pi_f,
            },
            "Synaptic" | "SynapticPair" => {
                let table = Arc::new(Table::from_columns(stim_type, t_syn, g_syn)?);
                let pair = if stim_type == "SynapticPair" {
                    let d = diff.ok_or_else(|| CoreError("SynapticPair needs diff".to_string()))?;
                    Some((d, t_end))
                } else {
                    None
                };
                Stim::Synaptic {
                    start,
                    stop,
                    table,
                    vsyn,
                    pair,
                }
            }
            "EPSG" => Stim::Epsg { start, amp, w },
            "EPSGpair" => Stim::EpsgPair {
                start,
                td: stop - start,
                amp,
                w,
            },
            "Events" => Stim::Events(EventInputs::new(events.as_ref(), amp, event_cpt)?),
            other => return Err(CoreError(format!("unknown stim {other:?}"))),
        };
        crate::core::check_stim_times(stim_type, start, stop)?;
        let soma_input = p.iapp_loc == 1.0;
        let kht2_on = p.g_kht2 != 0.0;
        let m_on = p.g_m1 != 0.0 || p.g_m2 != 0.0 || kht2_on;
        let (rows, cols) = jac_sparsity(m_on, kht2_on);
        let axon_gating = Gating {
            ainf_v: p.ih_vhalf2,
            ainf_k: p.ih_k2,
            ..gating.clone()
        };
        Ok(TwoCptRhs {
            p,
            gating,
            axon_gating,
            stim,
            soma_input,
            m_on,
            kht2_on,
            two_gate_h: None,
            rows,
            cols,
        })
    }

    /// The same run with the two-gate h current (#248), or without for None.
    pub fn with_two_gate_h(mut self, h: Option<TwoGateH>) -> Self {
        self.two_gate_h = h;
        (self.rows, self.cols) = match h {
            None => jac_sparsity(self.m_on, self.kht2_on),
            Some(_) => {
                let b1 = self.one_gate_nstates();
                pattern_of(self.m_on, self.kht2_on, &[(b1, 0), (b1 + 1, 1)])
            }
        };
        self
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
        match &mut self.stim {
            Stim::Events(e) => e.set_table(table, event_cpt),
            _ => Err(CoreError("this stimulus is not \"Events\"".into())),
        }
    }

    /// The number of states: [`NSTATES`], [`NSTATES_M`] with the M
    /// current, or [`NSTATES_KHT2`] with the axon's KHT; 2 more with the
    /// two-gate h current.
    pub fn nstates(&self) -> usize {
        self.one_gate_nstates() + if self.two_gate_h.is_some() { 2 } else { 0 }
    }

    /// [`nstates`](Self::nstates) without the slow h gates, so b1's index.
    fn one_gate_nstates(&self) -> usize {
        if self.kht2_on {
            NSTATES_KHT2
        } else if self.m_on {
            NSTATES_M
        } else {
            NSTATES
        }
    }

    /// (Iapp1, Iapp2): the input currents into the soma and the axon [pA],
    /// as `TwoCptODE.m` routes them.
    fn currents(&self, t: f64, v1: f64, v2: f64) -> (f64, f64) {
        if let Stim::Events(EventInputs {
            ref onset,
            ref k,
            ref scale_g,
            ref e_rev,
            ref w,
            ..
        }) = self.stim
        {
            // as Python's synaptic.event_currents did (removed, #438), then
            // i[soma].sum(), i[~soma].sum()
            let (mut i1, mut i2) = (Vec::new(), Vec::new());
            for e in 0..onset.len() {
                let soma = k[e] == 0;
                let v = if soma { v1 } else { v2 };
                let i = scale_g[e] * (e_rev[e] - v) * w[e].unitary(t - onset[e]);
                if soma {
                    i1.push(i);
                } else {
                    i2.push(i);
                }
            }
            return (np_sum(&i1), np_sum(&i2));
        }
        let iapp = self.stim.applied(t, v1);
        if self.soma_input {
            (iapp, 0.0)
        } else {
            (0.0, iapp)
        }
    }

    /// Writes dx/dt for state `x` at time `t` into `out` (both
    /// [`nstates`](Self::nstates) long).
    pub fn eval(&self, t: f64, x: &[f64], out: &mut [f64]) {
        let (p, c, c2) = (&self.p, &self.gating, &self.axon_gating);
        self.eval_v(t, x, &mut out[..2]);
        let [v1, v2, w1, h1, w2, m1, m2, h2, kp, a1, a2] =
            <[f64; NSTATES]>::try_from(&x[..NSTATES]).unwrap();
        out[2] = rate_w::<Libm>(c, v1, w1);
        out[3] = rate_h::<Libm>(c, v1, p.na_vhalf1, h1);
        out[4] = rate_w::<Libm>(c, v2, w2);
        out[5] = rate_m::<Libm>(c, v1, m1);
        out[6] = rate_m::<Libm>(c, v2, m2);
        out[7] = rate_h::<Libm>(c, v2, p.na_vhalf2, h2);
        out[8] = rate_p::<Libm>(c, v1, kp);
        if let Some(h) = &self.two_gate_h {
            let b1 = self.one_gate_nstates();
            out[9] = rate_b::<Libm>(c, &h.fast, v1, a1);
            out[10] = rate_b::<Libm>(c2, &h.fast, v2, a2);
            out[b1] = rate_b::<Libm>(c, &h.slow, v1, x[b1]);
            out[b1 + 1] = rate_b::<Libm>(c2, &h.slow, v2, x[b1 + 1]);
        } else {
            out[9] = rate_a(c, v1, a1);
            out[10] = rate_a(c2, v2, a2);
        }
        if self.m_on {
            out[11] = rate_u::<Libm>(c, v1, x[11]);
            out[12] = rate_u::<Libm>(c, v2, x[12]);
        }
        if self.kht2_on {
            out[13] = rate_p::<Libm>(c, v2, x[13]);
        }
    }

    /// The h open fractions of both compartments: the gates a1 and a2, or
    /// with the two-gate h current their mix with b1 and b2.
    fn h_open(&self, x: &[f64], a1: f64, a2: f64) -> (f64, f64) {
        let Some(h) = &self.two_gate_h else {
            return (a1, a2);
        };
        let b1 = self.one_gate_nstates();
        (h.open(a1, x[b1]), h.open(a2, x[b1 + 1]))
    }

    /// Writes dV1/dt and dV2/dt, the leading two entries of
    /// [`eval`](Self::eval), into `dv`: `eval` computes them here, so the
    /// settled event, which reads only these, sees exactly the same values
    /// without the gates' cost.
    pub fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]) {
        let (p, c) = (&self.p, &self.gating);
        let [v1, v2, w1, h1, w2, m1, m2, h2, kp, a1, a2] =
            <[f64; NSTATES]>::try_from(&x[..NSTATES]).unwrap();
        let z = p.z_rest;

        let (a1, a2) = self.h_open(x, a1, a2);

        let ikht = p.g_kht * open_p(c, kp) * (v1 - p.v_k) - p.ikht0;
        let ina1 = p.g_na1 * m1.powf(4.0) * (c.na_open_h * h1 + c.na_open_floor) * (v1 - p.e_na)
            - p.ina0_1;
        let ilk1 = p.g_lk1 * (v1 - p.e_lk);
        let iklt1 = p.g_klt1 * w1.powf(4.0) * z * (v1 - p.e_k) - p.iklt0_1;
        let ih1 = p.g_h1 * a1 * (v1 - p.v_h) - p.ih0_1;

        let ilk2 = p.g_lk2 * (v2 - p.e_lk);
        let ina2 = p.g_na2 * m2.powf(4.0) * (c.na_open_h * h2 + c.na_open_floor) * (v2 - p.e_na)
            - p.ina0_2;
        let iklt2 = p.g_klt2 * w2.powf(4.0) * z * (v2 - p.e_k) - p.iklt0_2;
        let ih2 = p.g_h2 * a2 * (v2 - p.v_h) - p.ih0_2;

        let ic = p.g_c * (v1 - v2);
        let (iapp1, iapp2) = self.currents(t, v1, v2);

        if self.m_on {
            // the M currents last, so 11 states keep every bit
            let im1 = p.g_m1 * x[11] * (v1 - p.e_k) - p.im0_1;
            let im2 = p.g_m2 * x[12] * (v2 - p.e_k) - p.im0_2;
            dv[0] = (-ilk1 - iklt1 - ic + iapp1 - ina1 - ih1 - ikht - im1) / p.cap1;
            dv[1] = if self.kht2_on {
                // the axon's KHT after M, as in tests/reference
                let ikht2 = p.g_kht2 * open_p(c, x[13]) * (v2 - p.v_k) - p.ikht0_2;
                (-ilk2 - iklt2 + ic + iapp2 - ina2 - ih2 - im2 - ikht2) / p.cap2
            } else {
                (-ilk2 - iklt2 + ic + iapp2 - ina2 - ih2 - im2) / p.cap2
            };
        } else {
            dv[0] = (-ilk1 - iklt1 - ic + iapp1 - ina1 - ih1 - ikht) / p.cap1;
            dv[1] = (-ilk2 - iklt2 + ic + iapp2 - ina2 - ih2) / p.cap2;
        }
    }

    /// Writes the exact Jacobian of [`eval`](Self::eval) at (t, x) into
    /// `out`: one value per entry of [`jac_sparsity`], in that order.
    ///
    /// The values are those of `eval`'s expressions, not its float order:
    /// only `eval` is bit-pinned.
    pub fn jacobian(&self, t: f64, x: &[f64], out: &mut [f64]) {
        let (p, c) = (&self.p, &self.gating);
        let [v1, v2, w1, h1, w2, m1, m2, h2, kp, a1, a2] =
            <[f64; NSTATES]>::try_from(&x[..NSTATES]).unwrap();
        let z = p.z_rest;
        let (a1_open, a2_open) = self.h_open(x, a1, a2);
        let mut j = [[0.0f64; NSTATES_MAX]; NSTATES_MAX];
        let (u1, u2) = if self.m_on {
            (x[11], x[12])
        } else {
            (0.0, 0.0)
        };
        let p2 = if self.kht2_on { x[13] } else { 0.0 };

        // d Iapp_c / d V_v: every stimulus but "Events" is driven by V1,
        // into the compartment it enters; an event by its own compartment
        let mut d = [[0.0f64; 2]; 2];
        if let Stim::Events(EventInputs {
            ref onset,
            ref k,
            ref scale_g,
            ref w,
            ..
        }) = self.stim
        {
            for e in 0..onset.len() {
                let i = k[e];
                d[i][i] -= scale_g[e] * w[e].unitary(t - onset[e]);
            }
        } else {
            d[if self.soma_input { 0 } else { 1 }][0] = self.stim.applied_slope(t);
        }

        // the voltage rows: dV = (... - I) / cap, so each conductance and
        // each open fraction's derivative times its driving force, negated
        let (e_na1, e_na2) = (v1 - p.e_na, v2 - p.e_na);
        let (e_k1, e_k2) = (v1 - p.e_k, v2 - p.e_k);
        let (m1_3, m2_3, w1_3, w2_3) = (m1 * m1 * m1, m2 * m2 * m2, w1 * w1 * w1, w2 * w2 * w2);
        let (nah1, nah2) = (
            c.na_open_h * h1 + c.na_open_floor,
            c.na_open_h * h2 + c.na_open_floor,
        );
        let g1 = p.g_lk1
            + p.g_klt1 * w1_3 * w1 * z
            + p.g_c
            + p.g_na1 * m1_3 * m1 * nah1
            + p.g_h1 * a1_open
            + p.g_kht * open_p(c, kp)
            + p.g_m1 * u1;
        j[0][0] = (d[0][0] - g1) / p.cap1;
        j[0][1] = (p.g_c + d[0][1]) / p.cap1;
        j[0][2] = -(p.g_klt1 * 4.0 * w1_3 * z * e_k1) / p.cap1;
        j[0][3] = -(p.g_na1 * m1_3 * m1 * c.na_open_h * e_na1) / p.cap1;
        j[0][5] = -(p.g_na1 * 4.0 * m1_3 * nah1 * e_na1) / p.cap1;
        j[0][8] = -(p.g_kht * d_open_p(c, kp) * (v1 - p.v_k)) / p.cap1;
        j[0][9] = -(p.g_h1 * (v1 - p.v_h)) / p.cap1;
        let g2 = p.g_lk2
            + p.g_klt2 * w2_3 * w2 * z
            + p.g_c
            + p.g_na2 * m2_3 * m2 * nah2
            + p.g_h2 * a2_open
            + p.g_m2 * u2
            + p.g_kht2 * open_p(c, p2);
        j[1][1] = (d[1][1] - g2) / p.cap2;
        j[1][0] = (p.g_c + d[1][0]) / p.cap2;
        j[1][4] = -(p.g_klt2 * 4.0 * w2_3 * z * e_k2) / p.cap2;
        j[1][6] = -(p.g_na2 * 4.0 * m2_3 * nah2 * e_na2) / p.cap2;
        j[1][7] = -(p.g_na2 * m2_3 * m2 * c.na_open_h * e_na2) / p.cap2;
        j[1][10] = -(p.g_h2 * (v2 - p.v_h)) / p.cap2;

        // the gate rows, in state order
        let rows = [
            jac_w::<Libm>(c, v1, w1),
            jac_h::<Libm>(c, v1, p.na_vhalf1, h1),
            jac_w::<Libm>(c, v2, w2),
            jac_m::<Libm>(c, v1, m1),
            jac_m::<Libm>(c, v2, m2),
            jac_h::<Libm>(c, v2, p.na_vhalf2, h2),
            jac_p::<Libm>(c, v1, kp),
            jac_a::<Libm>(c, v1, a1),
            jac_a::<Libm>(&self.axon_gating, v2, a2),
        ];
        for ((g, k), (dv, dx)) in GATES.into_iter().zip(rows) {
            j[g][k] = dv;
            j[g][g] = dx;
        }
        if self.m_on {
            j[0][11] = -(p.g_m1 * e_k1) / p.cap1;
            j[1][12] = -(p.g_m2 * e_k2) / p.cap2;
            for ((g, k), (v, x)) in M_GATES.into_iter().zip([(v1, u1), (v2, u2)]) {
                let (dv, dx) = jac_u::<Libm>(c, v, x);
                j[g][k] = dv;
                j[g][g] = dx;
            }
        }
        if self.kht2_on {
            j[1][13] = -(p.g_kht2 * d_open_p(c, p2) * (v2 - p.v_k)) / p.cap2;
            let (g, k) = P2_GATE;
            let (dv, dx) = jac_p::<Libm>(c, v2, p2);
            j[g][k] = dv;
            j[g][g] = dx;
        }
        if let Some(h) = &self.two_gate_h {
            // each h gate carries its share of dI/da above, at its own rate
            let b1 = self.one_gate_nstates();
            for (k, v, fast, c) in [(0, v1, 9, c), (1, v2, 10, &self.axon_gating)] {
                let slow = b1 + k;
                j[k][slow] = (1.0 - h.fast_share) * j[k][fast];
                j[k][fast] *= h.fast_share;
                (j[fast][k], j[fast][fast]) = jac_b::<Libm>(c, &h.fast, v, x[fast]);
                (j[slow][k], j[slow][slow]) = jac_b::<Libm>(c, &h.slow, v, x[slow]);
            }
        }
        for (e, (&r, &col)) in self.rows.iter().zip(&self.cols).enumerate() {
            out[e] = j[r][col];
        }
    }

    /// The Jacobian pattern, [`jac_sparsity`].
    pub fn pattern(&self) -> (&[usize], &[usize]) {
        (&self.rows, &self.cols)
    }
}

/// An event's compartment: the soma (k = 0) or the axon (any later k).
fn event_cpt(k: i64) -> Result<usize, CoreError> {
    match k {
        0 => Ok(0),
        1.. => Ok(1),
        _ => Err(CoreError(format!("events k={k} is negative"))),
    }
}

/// The Jacobian pattern of the two-compartment model, `(rows, cols)` in
/// column-major (CSC) order, rows ascending within a column: with the M
/// gates u1 and u2 when `m_on`, and the axon's KHT gate p2 too when
/// `kht2_on` (which needs `m_on`: p2 comes after u1 and u2).
///
/// Each voltage couples to both voltages (the coupling current; an input
/// into the axon is driven by V1) and to its own compartment's gates; each
/// gate to its own voltage and itself.
pub fn jac_sparsity(m_on: bool, kht2_on: bool) -> (Vec<usize>, Vec<usize>) {
    pattern_of(m_on, kht2_on, &[])
}

/// [`jac_sparsity`] with the gates `last` (index, compartment) at the end.
fn pattern_of(m_on: bool, kht2_on: bool, last: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
    let m_gates: &[(usize, usize)] = if m_on { &M_GATES } else { &[] };
    let p2_gate: &[(usize, usize)] = if kht2_on { &[P2_GATE] } else { &[] };
    let gates: Vec<(usize, usize)> = GATES
        .iter()
        .chain(m_gates)
        .chain(p2_gate)
        .chain(last)
        .copied()
        .collect();
    let (mut rows, mut cols) = (Vec::new(), Vec::new());
    for v in 0..2 {
        let mut col = vec![0, 1];
        col.extend(gates.iter().filter(|g| g.1 == v).map(|g| g.0));
        for r in col {
            rows.push(r);
            cols.push(v);
        }
    }
    for (g, k) in gates {
        rows.extend([k, g]);
        cols.extend([g, g]);
    }
    (rows, cols)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::core::tests::{gating, nabel_gating};

    /// The parameters of `two.get_params(-68, 3, 1, "active-full")`,
    /// rounded: a fixed model, not the exact one.
    pub(crate) fn params(iapp_loc: f64) -> TwoParams {
        let map: HashMap<String, f64> = [
            ("cap1", 13.0),
            ("cap2", 0.6),
            ("gC", 60.0),
            ("glk1", 30.0),
            ("glk2", 3.0),
            ("Elk", -68.0),
            ("gNa1", 450.0),
            ("gNa2", 119.0),
            ("ENa", 69.0),
            ("INa0_1", -2.5),
            ("INa0_2", -0.6),
            ("na_vhalf1", 62.5),
            ("na_vhalf2", 62.5),
            ("ih_vhalf2", 80.4),
            ("ih_k2", 0.1),
            ("gKLT1", 600.0),
            ("gKLT2", 40.0),
            ("EK", -90.0),
            ("IKLT0_1", 80.0),
            ("IKLT0_2", 5.0),
            ("z_rest", 0.65),
            ("gh1", 70.0),
            ("gh2", 2.0),
            ("Vh", -35.0),
            ("Ih0_1", -25.0),
            ("Ih0_2", -0.7),
            ("gKHT", 11.0),
            ("VK", -90.0),
            ("IKHT0", -3.0),
            ("IappLoc", iapp_loc),
            ("gM1", 0.0),
            ("gM2", 0.0),
            ("IM0_1", 0.0),
            ("IM0_2", 0.0),
            ("gKHT2", 0.0),
            ("IKHT0_2", 0.0),
            ("couple12", 0.8),
        ]
        .map(|(k, v)| (k.to_string(), v))
        .into_iter()
        .collect();
        TwoParams::from_map(&map).unwrap()
    }

    pub(crate) fn spec(stim_type: &str, start: f64, stop: f64, amp: f64) -> TwoStimSpec {
        TwoStimSpec {
            stim_type: stim_type.to_string(),
            start,
            stop,
            amp,
            t_end: 20.0,
            slope: 1.0 / (stop - start),
            t_top: stop,
            two_pi_f: 2.0 * std::f64::consts::PI * 500.0,
            epsg: (1.0 / 0.21317, 0.18, 0.1),
            ..TwoStimSpec::default()
        }
    }

    /// One model per stimulus, into the soma and into the axon, each with
    /// a time inside its stimulus.
    pub(crate) fn models() -> Vec<(String, TwoCptRhs, f64)> {
        let syn = |pair: bool| TwoStimSpec {
            t_syn: Some(vec![0.0, 5.0, 6.0, 20.0]),
            g_syn: Some(vec![0.0, 0.0, 30.0, 0.0]),
            vsyn: 0.0,
            diff: pair.then_some(0.3),
            ..spec(
                if pair { "SynapticPair" } else { "Synaptic" },
                5.0,
                15.0,
                0.0,
            )
        };
        let events = TwoStimSpec {
            events: Some(EventTable {
                t: vec![5.0, 4.8, 5.2],
                k: vec![0, 2, 0],
                g: vec![60.0, 30.0, 40.0],
                rise: vec![0.1, 0.28, 0.1],
                decay: vec![0.18, 1.5, 0.18],
                inv_peak: vec![1.0 / 0.21317, 2.5, 1.0 / 0.21317],
                e_rev: vec![0.0, -80.0, 0.0],
            }),
            ..spec("Events", 0.0, 0.0, 1.0)
        };
        let specs = [
            (spec("step", 5.0, 10.0, 3000.0), 6.0),
            (spec("ramp", 5.0, 5.5, 3000.0), 5.3),
            (spec("ramp2", 5.0, 5.5, 3000.0), 5.3),
            (spec("sine", 5.0, 7.5, 3000.0), 5.4),
            (syn(false), 5.5),
            (syn(true), 5.5),
            (spec("EPSG", 5.0, 10.0, 100.0), 5.2),
            (spec("EPSGpair", 5.0, 5.2, 100.0), 5.3),
            (events, 5.3),
        ];
        let mut out = Vec::new();
        for (s, t) in specs {
            for loc in [1.0, 2.0] {
                let rhs = TwoCptRhs::new(params(loc), gating(), &s).unwrap();
                out.push((format!("{} at {loc}", s.stim_type), rhs, t));
            }
        }
        out
    }

    fn states() -> Vec<(&'static str, Vec<f64>)> {
        let gates = |g: f64| [g; 9];
        let mut out = Vec::new();
        for (label, v1, v2, g) in [
            ("rest", -68.0, -68.0, 0.3),
            ("depolarised", -40.0, -20.0, 0.6),
            ("hyperpolarised", -85.0, -80.0, 0.1),
        ] {
            let mut x = vec![v1, v2];
            x.extend(
                gates(g)
                    .iter()
                    .enumerate()
                    .map(|(i, g)| g + 0.03 * i as f64),
            );
            out.push((label, x));
        }
        out
    }

    /// [`params`] with the M current on in both compartments (#85).
    pub(crate) fn m_params(iapp_loc: f64) -> TwoParams {
        TwoParams {
            g_m1: 300.0,
            g_m2: 40.0,
            im0_1: -1.5,
            im0_2: -0.4,
            ..params(iapp_loc)
        }
    }

    /// [`params`] with the axon's KHT on (#85), and M in both or neither.
    pub(crate) fn kht2_params(iapp_loc: f64, with_m: bool) -> TwoParams {
        let base = if with_m {
            m_params(iapp_loc)
        } else {
            params(iapp_loc)
        };
        TwoParams {
            g_kht2: 150.0,
            ikht0_2: -2.0,
            ..base
        }
    }

    /// [`models`], and an EPSG pair and a step with the M current, the
    /// axon's KHT, and both.
    fn all_models() -> Vec<(String, TwoCptRhs, f64)> {
        let mut out = models();
        for loc in [1.0, 2.0] {
            for (s, t) in [
                (spec("EPSGpair", 5.0, 5.2, 50.0), 5.3),
                (spec("step", 5.0, 10.0, 3000.0), 6.0),
            ] {
                for (label, p) in [
                    ("M", m_params(loc)),
                    ("KHT2", kht2_params(loc, false)),
                    ("M and KHT2", kht2_params(loc, true)),
                ] {
                    let name = format!("{label}, {} into {loc}", s.stim_type);
                    out.push((name, TwoCptRhs::new(p, gating(), &s).unwrap(), t));
                }
                let name = format!("squared KHT gate, {} into {loc}", s.stim_type);
                let p = kht2_params(loc, true);
                out.push((name, TwoCptRhs::new(p, nabel_gating(), &s).unwrap(), t));
            }
        }
        out
    }

    /// [`states`] for `rhs`: with the M gates, u1 and u2 appended, and one
    /// more state with V2 at -30 mV exactly, tau_u's removable point; with
    /// the axon's KHT, p2 after them.
    fn states_for(rhs: &TwoCptRhs) -> Vec<(&'static str, Vec<f64>)> {
        let mut out = states();
        if rhs.nstates() >= NSTATES_M {
            let mut at = out[0].1.clone();
            at[1] = -30.0;
            out.push(("V2 at -30 mV", at));
            for (_, x) in &mut out {
                x.extend([0.04, 0.3]);
            }
        }
        if rhs.nstates() == NSTATES_KHT2 {
            for (_, x) in &mut out {
                x.push(0.2);
            }
        }
        out
    }

    #[test]
    fn eval_v_is_evals_voltage_block_bit_for_bit() {
        // P6: the settled event reads eval_v; it must be eval's dV exactly
        for (name, rhs, t) in all_models() {
            for (state, x) in states_for(&rhs) {
                let mut full = vec![0.0; rhs.nstates()];
                let mut dv = [0.0; 2];
                rhs.eval(t, &x, &mut full);
                rhs.eval_v(t, &x, &mut dv);
                let bits = |a: &[f64]| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&dv), bits(&full[..2]), "{name}, {state}");
            }
        }
    }

    #[test]
    fn the_jacobian_is_its_pattern_and_central_differences_of_eval() {
        // as core.rs's test: off the pattern no row moves at all, on it the
        // analytic value agrees with a central difference
        for (name, rhs, t) in all_models() {
            let ns = rhs.nstates();
            let (rows, cols) = rhs.pattern();
            let mut slot = vec![None; ns * ns];
            for (e, (&r, &c)) in rows.iter().zip(cols).enumerate() {
                assert!(slot[r * ns + c].replace(e).is_none(), "({r}, {c}) twice");
            }
            for (label, x) in states_for(&rhs) {
                let mut jac = vec![f64::NAN; rows.len()];
                rhs.jacobian(t, &x, &mut jac);
                assert!(jac.iter().all(|v| v.is_finite()), "{name}, {label}");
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
                            None => assert_eq!(fp[r], fm[r], "{name}, {label}: ({r}, {c})"),
                            Some(e) => {
                                let fd = (fp[r] - fm[r]) / (2.0 * h);
                                let err = (jac[e] - fd).abs() / scale[r];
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
    }

    #[test]
    fn the_m_current_comes_last_and_off_is_eleven_states() {
        let s = spec("step", 5.0, 10.0, 3000.0);
        let plain = TwoCptRhs::new(params(1.0), gating(), &s).unwrap();
        let with_m = TwoCptRhs::new(m_params(1.0), gating(), &s).unwrap();
        assert_eq!((plain.nstates(), with_m.nstates()), (NSTATES, NSTATES_M));
        assert_eq!(jac_sparsity(true, false).0.len(), 4 + 11 * 3);
        let mut x = states()[1].1.clone();
        let (mut a, mut b) = ([0.0; NSTATES], [0.0; NSTATES_M]);
        plain.eval(6.0, &x, &mut a);
        x.extend([0.05, 0.4]);
        with_m.eval(6.0, &x, &mut b);
        assert_eq!(a[2..], b[2..NSTATES]);
        let (p, c) = (m_params(1.0), gating());
        let im1 = p.g_m1 * 0.05 * (x[0] - p.e_k) - p.im0_1;
        let im2 = p.g_m2 * 0.4 * (x[1] - p.e_k) - p.im0_2;
        assert!((a[0] - b[0] - im1 / p.cap1).abs() < 1e-9 * a[0].abs().max(1.0));
        assert!((a[1] - b[1] - im2 / p.cap2).abs() < 1e-9 * a[1].abs().max(1.0));
        assert_eq!(b[11], rate_u::<Libm>(&c, x[0], 0.05));
        assert_eq!(b[12], rate_u::<Libm>(&c, x[1], 0.4));
    }

    #[test]
    fn the_axonal_kht_comes_after_m_and_off_changes_nothing() {
        let s = spec("step", 5.0, 10.0, 3000.0);
        let with_m = TwoCptRhs::new(m_params(1.0), gating(), &s).unwrap();
        let both = TwoCptRhs::new(kht2_params(1.0, true), gating(), &s).unwrap();
        let alone = TwoCptRhs::new(kht2_params(1.0, false), gating(), &s).unwrap();
        assert_eq!(
            (both.nstates(), alone.nstates()),
            (NSTATES_KHT2, NSTATES_KHT2)
        );
        assert_eq!(jac_sparsity(true, true).0.len(), 4 + 12 * 3);
        let mut x = states()[1].1.clone();
        x.extend([0.05, 0.4]);
        let (mut a, mut b) = ([0.0; NSTATES_M], [0.0; NSTATES_KHT2]);
        with_m.eval(6.0, &x, &mut a);
        x.push(0.2);
        both.eval(6.0, &x, &mut b);
        // the soma and every gate as with M alone; the axon loses IKHT2
        assert_eq!(a[0], b[0]);
        assert_eq!(a[2..], b[2..NSTATES_M]);
        let (p, c) = (kht2_params(1.0, true), gating());
        let ikht2 = p.g_kht2 * 0.2 * (x[1] - p.v_k) - p.ikht0_2;
        assert!((a[1] - b[1] - ikht2 / p.cap2).abs() < 1e-9 * a[1].abs().max(1.0));
        assert_eq!(b[13], rate_p::<Libm>(&c, x[1], 0.2));
        // without M its u gates run but carry no current
        let mut y = [0.0; NSTATES_KHT2];
        alone.eval(6.0, &x, &mut y);
        assert_eq!(y[11..13], b[11..13]);
    }

    #[test]
    fn the_pattern_has_both_voltages_and_every_gate() {
        let (rows, cols) = jac_sparsity(false, false);
        // 2 x 2 voltages; each of the 9 gates in its voltage's column, and
        // its voltage's row and itself in its own
        assert_eq!(rows.len(), 4 + 9 * 3);
        assert!(cols.windows(2).all(|w| w[0] <= w[1]));
        for (r, c) in [(1, 0), (0, 1), (2, 0), (4, 1), (0, 2), (2, 2), (1, 10)] {
            assert!(rows.iter().zip(&cols).any(|e| e == (&r, &c)), "({r}, {c})");
        }
    }

    #[test]
    fn an_axonal_input_is_driven_by_the_soma_voltage() {
        // TwoCptODE.m: EPSG into the axon still has the soma's driving force
        let s = spec("EPSG", 5.0, 10.0, 100.0);
        let rhs = TwoCptRhs::new(params(2.0), gating(), &s).unwrap();
        let (v1, v2) = (-40.0, -20.0);
        let (i1, i2) = rhs.currents(5.2, v1, v2);
        assert_eq!(i1, 0.0);
        assert!(i2 > 0.0);
        assert_eq!(rhs.currents(5.2, v1, v2 + 30.0), (0.0, i2));
        assert_ne!(rhs.currents(5.2, v1 + 30.0, v2).1, i2);
        // an event in the axon is driven by the axon's own voltage
        let ev = TwoStimSpec {
            events: Some(EventTable {
                t: vec![5.0],
                k: vec![2],
                g: vec![60.0],
                rise: vec![0.1],
                decay: vec![0.18],
                inv_peak: vec![1.0 / 0.21317],
                e_rev: vec![0.0],
            }),
            ..spec("Events", 0.0, 0.0, 1.0)
        };
        let rhs = TwoCptRhs::new(params(1.0), gating(), &ev).unwrap();
        let (_, i2) = rhs.currents(5.2, v1, v2);
        assert_eq!(rhs.currents(5.2, v1 + 30.0, v2).1, i2);
        assert_ne!(rhs.currents(5.2, v1, v2 + 30.0).1, i2);
    }

    #[test]
    fn np_sum_follows_numpy() {
        // numpy: 0.0 + the pairwise sum, which starts from -0.0
        assert_eq!(np_sum(&[]).to_bits(), 0.0f64.to_bits());
        assert_eq!(np_sum(&[-0.0]).to_bits(), 0.0f64.to_bits());
        let a: Vec<f64> = (0..20).map(|i| 0.1 * i as f64).collect();
        let r: [f64; 8] = std::array::from_fn(|j| a[j] + a[j + 8]);
        let want = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]))
            + a[16]
            + a[17]
            + a[18]
            + a[19];
        assert_eq!(np_sum(&a), 0.0 + want);
    }

    #[test]
    fn unknown_and_missing_parameters_are_errors() {
        let mut map: HashMap<String, f64> = HashMap::new();
        map.insert("gC".to_string(), 1.0);
        let e = TwoParams::from_map(&map).unwrap_err();
        assert!(e.0.starts_with("missing two_cpt parameter"), "{e}");
        map.insert("gc".to_string(), 1.0);
        let e = TwoParams::from_map(&map).unwrap_err();
        assert_eq!(e.0, "unknown two_cpt parameter \"gc\"");
    }
}
