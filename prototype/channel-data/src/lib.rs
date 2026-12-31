//! Trial of #614: the 45-compartment cell with its channels read from data
//! at run time, beside msoaxon's own right-hand side (`MultiRhs`), whose
//! gates are written out in `core.rs`.
//!
//! [`DataRhs`] has `MultiRhs`'s states in its order (V, then one block per
//! gate) and its Jacobian pattern, so both run in the same integrator with
//! the same linear solver, and a difference in time is the channels'. What a
//! gate computes is decided by `data/channels.txt`, which `dump.py` writes
//! from the channel files of #613: the five functions and three gate modes of
//! `msoaxon/_channel_file.py`, in its float order. Nothing here is checked as
//! the engine's code is: a throwaway (see README.md).

use msoaxon_engine::core::{
    tree_jac_sparsity, CoreError, EventTable, Gating, MultiRhs, Params, StimSpec,
};
use msoaxon_engine::integrate::{Model, TreeLu};
use std::collections::HashMap;

/// Where exponents stop growing, as `constants._MAX_EXP`.
const MAX_EXP: f64 = 650.0;
/// The most gates a cell of the trial has (the Jacobian's work space).
const MAX_GATES: usize = 8;
/// The most compartments a cell of the trial has.
const MAX_N: usize = 64;
/// The most powers of gates its open fractions have between them.
const MAX_POWERS: usize = 16;

/// One of the five functions of a channel file, of d = V - mid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Func {
    Constant {
        value: f64,
    },
    Sigmoid {
        base: f64,
        scale: f64,
        mid: f64,
        slope: f64,
        power: f64,
    },
    Exponential {
        scale: f64,
        mid: f64,
        slope: f64,
    },
    Linoid {
        scale: f64,
        mid: f64,
        slope: f64,
    },
    Gaussian {
        base: f64,
        scale: f64,
        mid: f64,
        width: f64,
    },
}

/// x / (1 - exp(-x)) and its slope: 1 and 1/2 at x = 0.
fn linoid(x: f64) -> (f64, f64) {
    (linoid_value(x), linoid_slope(x))
}

fn linoid_value(x: f64) -> f64 {
    let y = x.abs();
    if y == 0.0 {
        return 1.0;
    }
    y * x.clamp(-MAX_EXP, 0.0).exp() / -(-y).exp_m1()
}

fn linoid_slope(x: f64) -> f64 {
    let y = x.abs();
    if y == 0.0 {
        return 0.5;
    }
    let em = -(-y).exp_m1(); // 1 - exp(-y)
                             // of y > 0: (1 - exp(-y) (1 + y)) / (1 - exp(-y))^2, by its series
                             // where the numerator cancels; the slope at -y is 1 minus the one at y
    let up = if y < 1e-3 {
        0.5 + y / 6.0 - y * y * y / 180.0
    } else {
        (em - y * (1.0 - em)) / (em * em)
    };
    if x > 0.0 {
        up
    } else if y < 1e-3 {
        1.0 - up
    } else {
        // 1 - up without its cancellation: exp(-y) (y - (1 - exp(-y))) / (...)^2
        (-y).exp() * (y - em) / (em * em)
    }
}

impl Func {
    /// Its value at `v` [mV], in the float order of `_channel_file.value`.
    #[inline]
    pub fn value(&self, v: f64) -> f64 {
        match *self {
            Func::Constant { value } => value,
            Func::Sigmoid {
                base,
                scale,
                mid,
                slope,
                power,
            } => {
                let e = 1.0 + ((v - mid) / slope).exp();
                if power == 1.0 {
                    scale / e + base
                } else {
                    scale * e.powf(-power) + base
                }
            }
            Func::Exponential { scale, mid, slope } => {
                scale * ((v - mid) / slope).min(MAX_EXP).exp()
            }
            Func::Linoid { scale, mid, slope } => scale * slope * linoid((v - mid) / slope).0,
            Func::Gaussian {
                base,
                scale,
                mid,
                width,
            } => {
                let d = v - mid;
                base + scale * (-(d * d) / width).exp()
            }
        }
    }

    /// Its value and its slope [per mV] at `v`.
    #[inline]
    pub fn slope(&self, v: f64) -> (f64, f64) {
        match *self {
            Func::Constant { value } => (value, 0.0),
            Func::Sigmoid {
                base,
                scale,
                mid,
                slope,
                power,
            } => {
                let e = ((v - mid) / slope).exp();
                let s = 1.0 / (1.0 + e);
                // 1 - s as e / (1 + e): no cancellation where s is near 1
                let rest = if e.is_finite() { e * s } else { 1.0 };
                let sp = if power == 1.0 { s } else { s.powf(power) };
                (scale * sp + base, -power * scale * sp * rest / slope)
            }
            Func::Exponential { scale, mid, slope } => {
                let y = scale * ((v - mid) / slope).min(MAX_EXP).exp();
                (y, y / slope)
            }
            Func::Linoid { scale, mid, slope } => {
                let (l, dl) = linoid((v - mid) / slope);
                (scale * slope * l, scale * dl)
            }
            Func::Gaussian {
                base,
                scale,
                mid,
                width,
            } => {
                let d = v - mid;
                let bump = scale * (-(d * d) / width).exp();
                (base + bump, bump * (-2.0 * d / width))
            }
        }
    }
}

/// The three gate modes of a channel file.
#[derive(Clone, Debug)]
pub enum Kinetics {
    InfTau {
        inf: Func,
        tau: Func,
    },
    /// tau = numerator / (sum of terms) + base
    InfRates {
        inf: Func,
        numerator: f64,
        base: f64,
        terms: Vec<Func>,
    },
    AlphaBeta {
        alpha: Func,
        beta: Func,
    },
}

/// A gate's `tau_scale` (a q10 is `Times` of its factor).
#[derive(Clone, Copy, Debug)]
pub enum Scale {
    None,
    Times(f64),
    Over(f64),
}

/// One gate of a channel file.
#[derive(Clone, Debug)]
pub struct Gate {
    pub kinetics: Kinetics,
    pub scale: Scale,
}

impl Gate {
    /// The steady state and the time constant [ms] at `v`.
    #[inline]
    pub fn inf_tau(&self, v: f64) -> (f64, f64) {
        let (inf, tau) = match &self.kinetics {
            Kinetics::InfTau { inf, tau } => (inf.value(v), tau.value(v)),
            Kinetics::InfRates {
                inf,
                numerator,
                base,
                terms,
            } => {
                let mut sum = terms[0].value(v);
                for term in &terms[1..] {
                    sum += term.value(v);
                }
                (inf.value(v), numerator / sum + base)
            }
            Kinetics::AlphaBeta { alpha, beta } => {
                let (a, b) = (alpha.value(v), beta.value(v));
                (a / (a + b), 1.0 / (a + b))
            }
        };
        let tau = match self.scale {
            Scale::None => tau,
            Scale::Times(k) => k * tau,
            Scale::Over(k) => tau / k,
        };
        (inf, tau)
    }

    /// dx/dt of the gate at value `x`: (x_inf(V) - x) / tau(V).
    #[inline]
    pub fn rate(&self, v: f64, x: f64) -> f64 {
        let (inf, tau) = self.inf_tau(v);
        (inf - x) / tau
    }

    /// The slopes of [`rate`](Self::rate) by V and by x.
    pub fn jac(&self, v: f64, x: f64) -> (f64, f64) {
        let (inf, d_inf, tau, d_tau) = match &self.kinetics {
            Kinetics::InfTau { inf, tau } => {
                let ((a, da), (t, dt)) = (inf.slope(v), tau.slope(v));
                (a, da, t, dt)
            }
            Kinetics::InfRates {
                inf,
                numerator,
                base,
                terms,
            } => {
                let (a, da) = inf.slope(v);
                let (mut s, mut ds) = (0.0, 0.0);
                for term in terms {
                    let (y, dy) = term.slope(v);
                    s += y;
                    ds += dy;
                }
                (a, da, numerator / s + base, -numerator * ds / (s * s))
            }
            Kinetics::AlphaBeta { alpha, beta } => {
                let ((a, da), (b, db)) = (alpha.slope(v), beta.slope(v));
                let s = a + b;
                (
                    a / s,
                    (da * b - a * db) / (s * s),
                    1.0 / s,
                    -(da + db) / (s * s),
                )
            }
        };
        let (tau, d_tau) = match self.scale {
            Scale::None => (tau, d_tau),
            Scale::Times(k) => (k * tau, k * d_tau),
            Scale::Over(k) => (tau / k, d_tau / k),
        };
        ((d_inf - (inf - x) * d_tau / tau) / tau, -1.0 / tau)
    }
}

/// One channel of the cell: its density per compartment [as `Params`'s], its
/// reversal potential [mV] and its open fraction, a sum of weighted products
/// of gates (the gate's block in the state, its power).
#[derive(Clone, Debug)]
pub struct Channel {
    pub g: Vec<f64>,
    pub e: f64,
    pub terms: Vec<(f64, Vec<(usize, i32)>)>,
    /// `terms` with each factor as its place in the cell's list of powers
    /// (`DataRhs::powers`): a power that two terms share is computed once.
    places: Vec<(f64, Vec<usize>)>,
}

/// The numbers of `data/cell.txt`: arrays by name, and the gating constants.
pub struct Cell {
    pub arrays: HashMap<String, Vec<f64>>,
    pub gating: HashMap<String, f64>,
}

impl Cell {
    /// Reads `name value value ...` lines, and `gating name value` ones.
    pub fn read(text: &str) -> Cell {
        let (mut arrays, mut gating) = (HashMap::new(), HashMap::new());
        for line in text.lines() {
            let mut words = line.split_whitespace();
            let Some(name) = words.next() else { continue };
            if name == "gating" {
                let key = words.next().expect("a name").to_string();
                gating.insert(key, number(words.next().expect("a value")));
            } else {
                arrays.insert(name.to_string(), words.map(number).collect());
            }
        }
        Cell { arrays, gating }
    }

    pub fn array(&self, name: &str) -> Vec<f64> {
        self.arrays
            .get(name)
            .unwrap_or_else(|| panic!("no {name} in cell.txt"))
            .clone()
    }

    fn indices(&self, name: &str) -> Vec<usize> {
        self.array(name).iter().map(|&x| x as usize).collect()
    }

    /// msoaxon's own right-hand side for a step of `amp` into the soma.
    pub fn hard(&self, amp: f64) -> MultiRhs {
        let ints = |name: &str| self.array(name).iter().map(|&x| x as i64).collect();
        let active = self.array("active");
        let params = Params {
            g_na: self.array("g_na"),
            g_kht: self.array("g_kht"),
            g_klt: self.array("g_klt"),
            g_h: self.array("g_h"),
            g_lk: self.array("g_lk"),
            vlk: self.array("vlk"),
            na_vhalf: self.array("na_vhalf"),
            cap: self.array("cap"),
            sa: self.array("sa"),
            g_ax: self.array("g_ax"),
            parent: ints("parent"),
            child: ints("child"),
            active: std::array::from_fn(|i| active[i] != 0.0),
            gating: Gating::from_map(&self.gating).expect("the gating constants"),
            g_m: None,
        };
        let step = self.array("step");
        let spec = StimSpec {
            stim_type: "step".to_string(),
            start: step[0],
            stop: step[1],
            amp,
            ..StimSpec::default()
        };
        MultiRhs::new(params, &spec).expect("the cell of cell.txt")
    }

    /// The same cell with the channels of `channels` (data/channels.txt).
    /// With `columns`, a gate is evaluated for every compartment at once
    /// (its kind is looked at once per block); else call by call (once per
    /// compartment). Both give the same numbers. With `powf`, a power of a
    /// gate is libm's `pow`, as `MultiRhs`'s `m.powf(4.0)`: the like-for-like
    /// comparison. Else it is repeated multiplication, which moves last
    /// digits and which the hand-written equations could have too (#589).
    pub fn data(&self, channels: &str, amp: f64, columns: bool, powf: bool) -> DataRhs {
        let (gates, mut channels) = read_channels(channels, self);
        let mut powers: Vec<(usize, i32)> = Vec::new();
        for channel in &mut channels {
            for (weight, factors) in &channel.terms {
                let places = factors.iter().map(|factor| {
                    powers.iter().position(|p| p == factor).unwrap_or_else(|| {
                        powers.push(*factor);
                        powers.len() - 1
                    })
                });
                let places = places.collect();
                channel.places.push((*weight, places));
            }
        }
        assert!(powers.len() <= MAX_POWERS);
        let n = self.array("cap").len();
        assert!(n <= MAX_N);
        let (parent, child) = (self.indices("parent"), self.indices("child"));
        let ng = gates.len();
        assert!(ng <= MAX_GATES);
        let pattern = tree_jac_sparsity(n, &parent, &child, ng);
        let at: HashMap<(usize, usize), usize> = pattern
            .0
            .iter()
            .zip(&pattern.1)
            .enumerate()
            .map(|(k, (&r, &c))| ((r, c), k))
            .collect();
        let gate = |g: usize, i: usize| (1 + g) * n + i;
        let pairs = |f: &dyn Fn(usize, usize) -> (usize, usize)| -> Vec<usize> {
            (0..ng)
                .flat_map(|g| (0..n).map(move |i| (g, i)))
                .map(|(g, i)| at[&f(g, i)])
                .collect()
        };
        let step = self.array("step");
        DataRhs {
            n,
            diag: (0..n).map(|i| at[&(i, i)]).collect(),
            edge: parent
                .iter()
                .zip(&child)
                .map(|(&p, &c)| [at[&(p, p)], at[&(p, c)], at[&(c, c)], at[&(c, p)]])
                .collect(),
            gate_v: pairs(&|g, i| (gate(g, i), i)),
            v_gate: pairs(&|g, i| (i, gate(g, i))),
            gate_gate: pairs(&|g, i| (gate(g, i), gate(g, i))),
            pattern,
            gates,
            channels,
            g_lk: self.array("g_lk"),
            vlk: self.array("vlk"),
            cap: self.array("cap"),
            sa: self.array("sa"),
            g_ax: self.array("g_ax"),
            parent,
            child,
            step: (step[0], step[1], amp),
            columns,
            powf,
            powers,
        }
    }
}

fn number(word: &str) -> f64 {
    word.parse()
        .unwrap_or_else(|_| panic!("{word:?} is not a number"))
}

/// Reads `data/channels.txt` (its lines are described in `dump.py`): the
/// gates in the order of their blocks in the state, and the channels.
pub fn read_channels(text: &str, cell: &Cell) -> (Vec<Gate>, Vec<Channel>) {
    let mut gates: Vec<(usize, Gate, Vec<Func>)> = Vec::new();
    let mut channels = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let nums = |from: usize| -> Vec<f64> { words[from..].iter().map(|w| number(w)).collect() };
        match words.first().copied() {
            Some("channel") => channels.push(Channel {
                g: cell.array(words[2]),
                e: number(words[3]),
                terms: Vec::new(),
                places: Vec::new(),
            }),
            Some("open") => {
                let powers = words[2..]
                    .iter()
                    .map(|w| {
                        let (g, p) = w.split_once(':').expect("block:power");
                        (g.parse().expect("a block"), p.parse().expect("a power"))
                    })
                    .collect();
                let channel = channels.last_mut().expect("a channel before open");
                channel.terms.push((number(words[1]), powers));
            }
            Some("gate") => {
                let x = nums(4);
                let scale = match words[3] {
                    "none" => Scale::None,
                    "times" => Scale::Times(x[0]),
                    "over" => Scale::Over(x[0]),
                    other => panic!("no tau_scale {other:?}"),
                };
                let (alpha, beta) = (Func::Constant { value: 0.0 }, Func::Constant { value: 0.0 });
                let kinetics = match words[2] {
                    "inf_tau" => Kinetics::InfTau {
                        inf: alpha,
                        tau: beta,
                    },
                    "inf_rates" => Kinetics::InfRates {
                        inf: alpha,
                        numerator: x[1],
                        base: x[2],
                        terms: Vec::new(),
                    },
                    "alpha_beta" => Kinetics::AlphaBeta { alpha, beta },
                    other => panic!("no gate mode {other:?}"),
                };
                let block = words[1].parse().expect("a block");
                gates.push((block, Gate { kinetics, scale }, Vec::new()));
            }
            Some("f") => {
                let x = nums(2);
                let f = match words[1] {
                    "constant" => Func::Constant { value: x[0] },
                    "sigmoid" => Func::Sigmoid {
                        base: x[0],
                        scale: x[1],
                        mid: x[2],
                        slope: x[3],
                        power: x[4],
                    },
                    "exponential" => Func::Exponential {
                        scale: x[0],
                        mid: x[1],
                        slope: x[2],
                    },
                    "linoid" => Func::Linoid {
                        scale: x[0],
                        mid: x[1],
                        slope: x[2],
                    },
                    "gaussian" => Func::Gaussian {
                        base: x[0],
                        scale: x[1],
                        mid: x[2],
                        width: x[3],
                    },
                    other => panic!("no function {other:?}"),
                };
                gates.last_mut().expect("a gate before f").2.push(f);
            }
            _ => {}
        }
    }
    gates.sort_by_key(|(block, _, _)| *block);
    let gates = gates
        .into_iter()
        .enumerate()
        .map(|(i, (block, mut gate, fs))| {
            assert_eq!(i, block, "the gates' blocks are 0, 1, ...");
            match &mut gate.kinetics {
                Kinetics::InfTau { inf, tau } => (*inf, *tau) = (fs[0], fs[1]),
                Kinetics::InfRates { inf, terms, .. } => {
                    *inf = fs[0];
                    *terms = fs[1..].to_vec();
                }
                Kinetics::AlphaBeta { alpha, beta } => (*alpha, *beta) = (fs[0], fs[1]),
            }
            gate
        })
        .collect();
    (gates, channels)
}

/// The cell of `MultiRhs` with its channels as data, for a step into the soma.
#[derive(Clone, Debug)]
pub struct DataRhs {
    n: usize,
    gates: Vec<Gate>,
    channels: Vec<Channel>,
    g_lk: Vec<f64>,
    vlk: Vec<f64>,
    cap: Vec<f64>,
    sa: Vec<f64>,
    g_ax: Vec<f64>,
    parent: Vec<usize>,
    child: Vec<usize>,
    /// start, stop, amplitude: `Stim::Step` with k = per = 0
    step: (f64, f64, f64),
    /// Whether the gates are evaluated a column (a gate of every
    /// compartment) at a time, or call by call.
    columns: bool,
    /// Whether a power of a gate is libm's `pow`, as `MultiRhs`'s.
    powf: bool,
    /// Every power of a gate that an open fraction has: (block, power).
    powers: Vec<(usize, i32)>,
    pattern: (Vec<usize>, Vec<usize>),
    /// Where the Jacobian's entries are in its pattern: (V_i, V_i); per edge
    /// (p, p), (p, c), (c, c), (c, p); and per gate g and compartment i, at
    /// g n + i, (gate, V_i), (V_i, gate) and (gate, gate).
    diag: Vec<usize>,
    edge: Vec<[usize; 4]>,
    gate_v: Vec<usize>,
    v_gate: Vec<usize>,
    gate_gate: Vec<usize>,
}

impl Func {
    /// Hands `put` every place of `out` with [`value`](Self::value) at its
    /// voltage of `v`: the kind of function is looked at once, not once per
    /// voltage.
    #[inline]
    fn each(&self, v: &[f64], out: &mut [f64], put: impl Fn(&mut f64, f64) + Copy) {
        let pairs = out.iter_mut().zip(v);
        match *self {
            Func::Constant { value } => pairs.for_each(|(o, _)| put(o, value)),
            Func::Sigmoid {
                base,
                scale,
                mid,
                slope,
                power: 1.0,
            } => pairs.for_each(|(o, &v)| put(o, scale / (1.0 + ((v - mid) / slope).exp()) + base)),
            Func::Exponential { scale, mid, slope } => {
                pairs.for_each(|(o, &v)| put(o, scale * ((v - mid) / slope).min(MAX_EXP).exp()))
            }
            Func::Gaussian {
                base,
                scale,
                mid,
                width,
            } => pairs.for_each(|(o, &v)| {
                let d = v - mid;
                put(o, base + scale * (-(d * d) / width).exp());
            }),
            _ => pairs.for_each(|(o, &v)| put(o, self.value(v))),
        }
    }

    /// [`value`](Self::value) at every voltage of `v`, the same numbers.
    pub fn values(&self, v: &[f64], out: &mut [f64]) {
        self.each(v, out, |o, y| *o = y);
    }

    /// Adds [`value`](Self::value) at every voltage of `v` to `out`.
    pub fn add_values(&self, v: &[f64], out: &mut [f64]) {
        self.each(v, out, |o, y| *o += y);
    }

    /// [`slope`](Self::slope) at every voltage of `v`.
    pub fn slopes(&self, v: &[f64], out: &mut [f64], d_out: &mut [f64]) {
        let pairs = out.iter_mut().zip(d_out).zip(v);
        match *self {
            Func::Sigmoid {
                base,
                scale,
                mid,
                slope,
                power: 1.0,
            } => pairs.for_each(|((o, d), &v)| {
                let e = ((v - mid) / slope).exp();
                let s = 1.0 / (1.0 + e);
                let rest = if e.is_finite() { e * s } else { 1.0 };
                (*o, *d) = (scale * s + base, -scale * s * rest / slope);
            }),
            Func::Exponential { scale, mid, slope } => pairs.for_each(|((o, d), &v)| {
                let y = scale * ((v - mid) / slope).min(MAX_EXP).exp();
                (*o, *d) = (y, y / slope);
            }),
            Func::Gaussian {
                base,
                scale,
                mid,
                width,
            } => pairs.for_each(|((o, d), &v)| {
                let x = v - mid;
                let bump = scale * (-(x * x) / width).exp();
                (*o, *d) = (base + bump, bump * (-2.0 * x / width));
            }),
            _ => pairs.for_each(|((o, d), &v)| (*o, *d) = self.slope(v)),
        }
    }
}

/// The work space of a block of gates: one number per compartment each
/// (the slopes' only for the Jacobian).
struct Columns {
    inf: Vec<f64>,
    d_inf: Vec<f64>,
    tau: Vec<f64>,
    d_tau: Vec<f64>,
    term: Vec<f64>,
    d_term: Vec<f64>,
}

impl Columns {
    fn new(n: usize, slopes: bool) -> Self {
        let zeros = |wanted: bool| vec![0.0f64; if wanted { n } else { 0 }];
        Columns {
            inf: zeros(true),
            d_inf: zeros(slopes),
            tau: zeros(true),
            d_tau: zeros(slopes),
            term: zeros(slopes),
            d_term: zeros(slopes),
        }
    }
}

impl Gate {
    /// The rates (x_inf(V) - x) / tau(V) of a block: [`rate`](Self::rate)
    /// at every voltage of `v` and gate of `x`, the same numbers.
    fn rates(&self, v: &[f64], x: &[f64], c: &mut Columns, out: &mut [f64]) {
        match &self.kinetics {
            Kinetics::InfTau { inf, tau } => {
                inf.values(v, &mut c.inf);
                tau.values(v, &mut c.tau);
            }
            Kinetics::InfRates {
                inf,
                numerator,
                base,
                terms,
            } => {
                inf.values(v, &mut c.inf);
                terms[0].values(v, &mut c.tau);
                for term in &terms[1..] {
                    term.add_values(v, &mut c.tau);
                }
                c.tau
                    .iter_mut()
                    .for_each(|tau| *tau = numerator / *tau + base);
            }
            Kinetics::AlphaBeta { alpha, beta } => {
                alpha.values(v, &mut c.inf);
                beta.values(v, &mut c.tau);
                for (a, b) in c.inf.iter_mut().zip(&mut c.tau) {
                    (*a, *b) = (*a / (*a + *b), 1.0 / (*a + *b));
                }
            }
        }
        let all = out.iter_mut().zip(x).zip(c.inf.iter().zip(&c.tau));
        match self.scale {
            Scale::None => all.for_each(|((o, x), (inf, tau))| *o = (inf - x) / tau),
            Scale::Times(k) => all.for_each(|((o, x), (inf, tau))| *o = (inf - x) / (k * tau)),
            Scale::Over(k) => all.for_each(|((o, x), (inf, tau))| *o = (inf - x) / (tau / k)),
        }
    }

    /// The curves and their slopes at every voltage of `v`, into `c`.
    fn curve_slopes(&self, v: &[f64], c: &mut Columns) {
        match &self.kinetics {
            Kinetics::InfTau { inf, tau } => {
                inf.slopes(v, &mut c.inf, &mut c.d_inf);
                tau.slopes(v, &mut c.tau, &mut c.d_tau);
            }
            Kinetics::InfRates {
                inf,
                numerator,
                base,
                terms,
            } => {
                inf.slopes(v, &mut c.inf, &mut c.d_inf);
                terms[0].slopes(v, &mut c.tau, &mut c.d_tau);
                for term in &terms[1..] {
                    term.slopes(v, &mut c.term, &mut c.d_term);
                    c.tau.iter_mut().zip(&c.term).for_each(|(sum, t)| *sum += t);
                    c.d_tau
                        .iter_mut()
                        .zip(&c.d_term)
                        .for_each(|(sum, t)| *sum += t);
                }
                for (s, ds) in c.tau.iter_mut().zip(&mut c.d_tau) {
                    (*s, *ds) = (numerator / *s + base, -numerator * *ds / (*s * *s));
                }
            }
            Kinetics::AlphaBeta { alpha, beta } => {
                alpha.slopes(v, &mut c.inf, &mut c.d_inf);
                beta.slopes(v, &mut c.tau, &mut c.d_tau);
                let rates = c.inf.iter_mut().zip(&mut c.d_inf);
                for ((a, da), (b, db)) in rates.zip(c.tau.iter_mut().zip(&mut c.d_tau)) {
                    let s = *a + *b;
                    let slopes = ((*da * *b - *a * *db) / (s * s), -(*da + *db) / (s * s));
                    (*a, *b) = (*a / s, 1.0 / s);
                    (*da, *db) = slopes;
                }
            }
        }
        let scaled = c.tau.iter_mut().zip(&mut c.d_tau);
        match self.scale {
            Scale::None => {}
            Scale::Times(k) => scaled.for_each(|(t, dt)| (*t, *dt) = (k * *t, k * *dt)),
            Scale::Over(k) => scaled.for_each(|(t, dt)| (*t, *dt) = (*t / k, *dt / k)),
        }
    }
}

/// x^p for a whole p of at least 1, by multiplication.
#[inline]
fn power(x: f64, p: i32) -> f64 {
    let mut y = x;
    for _ in 1..p {
        y *= x;
    }
    y
}

impl DataRhs {
    /// The gates' rates alone, into `out[n..]`.
    pub fn gate_rates(&self, x: &[f64], out: &mut [f64]) {
        let n = self.n;
        if !self.columns {
            for (g, gate) in self.gates.iter().enumerate() {
                let at = (1 + g) * n;
                for i in 0..n {
                    out[at + i] = gate.rate(x[i], x[at + i]);
                }
            }
            return;
        }
        let mut c = Columns::new(n, false);
        for (g, gate) in self.gates.iter().enumerate() {
            let at = (1 + g) * n;
            gate.rates(&x[..n], &x[at..at + n], &mut c, &mut out[at..at + n]);
        }
    }
}

impl Model for DataRhs {
    type Ls = TreeLu;

    fn nstates(&self) -> usize {
        (1 + self.gates.len()) * self.n
    }

    fn nv(&self) -> usize {
        self.n
    }

    fn eval(&self, t: f64, x: &[f64], out: &mut [f64]) {
        self.eval_v(t, x, &mut out[..self.n]);
        self.gate_rates(x, out);
    }

    fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]) {
        let n = self.n;
        let v = &x[..n];
        // as MultiRhs::eval_v, which asks for its work space on every call
        let (mut total, mut axial) = (vec![0.0f64; n], vec![0.0f64; n]);
        if self.columns {
            // a power of every compartment, then a channel of every
            // compartment: the sums are in the order of the loop below
            let mut powers = vec![0.0f64; self.powers.len() * n];
            for (column, &(g, p)) in powers.chunks_mut(n).zip(&self.powers) {
                let gate = &x[(1 + g) * n..(2 + g) * n];
                for (value, &gate) in column.iter_mut().zip(gate) {
                    *value = match p {
                        1 => gate,
                        _ if self.powf => gate.powf(p as f64),
                        _ => power(gate, p),
                    };
                }
            }
            let mut open = vec![0.0f64; n];
            for channel in &self.channels {
                open.fill(0.0);
                for (weight, places) in &channel.places {
                    let mut term = [*weight; MAX_N];
                    for &place in places {
                        let column = &powers[place * n..(place + 1) * n];
                        for (t, p) in term.iter_mut().zip(column) {
                            *t *= p;
                        }
                    }
                    for (o, t) in open.iter_mut().zip(&term) {
                        *o += t;
                    }
                }
                for i in 0..n {
                    total[i] += channel.g[i] * open[i] * (v[i] - channel.e);
                }
            }
            for i in 0..n {
                total[i] += self.g_lk[i] * (v[i] - self.vlk[i]);
            }
        } else {
            let mut powers = [0.0f64; MAX_POWERS];
            for i in 0..n {
                for (value, &(g, p)) in powers.iter_mut().zip(&self.powers) {
                    let gate = x[(1 + g) * n + i];
                    *value = match p {
                        1 => gate,
                        _ if self.powf => gate.powf(p as f64),
                        _ => power(gate, p),
                    };
                }
                let mut sum = 0.0;
                for channel in &self.channels {
                    let mut open = 0.0;
                    for (weight, places) in &channel.places {
                        let mut term = *weight;
                        for &place in places {
                            term *= powers[place];
                        }
                        open += term;
                    }
                    sum += channel.g[i] * open * (v[i] - channel.e);
                }
                total[i] = sum + self.g_lk[i] * (v[i] - self.vlk[i]);
            }
        }
        let (start, stop, amp) = self.step;
        if start < t && t <= stop {
            total[0] += -amp / self.sa[0];
        }
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            axial[pa] -= self.g_ax[e] * (v[pa] - v[ch]);
        }
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            axial[ch] += self.g_ax[e] * (v[pa] - v[ch]);
        }
        for i in 0..n {
            let ax = -axial[i] * 1e9 / self.sa[i];
            dv[i] = -(total[i] + ax) / self.cap[i];
        }
    }

    fn jacobian(&self, _t: f64, x: &[f64], out: &mut [f64]) {
        let n = self.n;
        out.fill(0.0);
        for i in 0..n {
            let cap = self.cap[i];
            let mut g_open = self.g_lk[i];
            let mut di = [0.0f64; MAX_GATES]; // d I_i / d gate
            for channel in &self.channels {
                let (g, drive) = (channel.g[i], x[i] - channel.e);
                for (weight, powers) in &channel.terms {
                    // per factor x^p: itself, and its slope p x^(p - 1)
                    let (mut factor, mut d_factor) = ([1.0f64; MAX_GATES], [0.0f64; MAX_GATES]);
                    for (j, &(k, p)) in powers.iter().enumerate() {
                        let xk = x[(1 + k) * n + i];
                        let lower = if p == 1 { 1.0 } else { power(xk, p - 1) };
                        (factor[j], d_factor[j]) = (lower * xk, p as f64 * lower);
                    }
                    let count = powers.len();
                    g_open += g * weight * factor[..count].iter().product::<f64>();
                    for (j, &(k, _)) in powers.iter().enumerate() {
                        let mut d = weight * d_factor[j];
                        for (l, f) in factor[..count].iter().enumerate() {
                            if l != j {
                                d *= f;
                            }
                        }
                        di[k] += g * d * drive;
                    }
                }
            }
            out[self.diag[i]] -= g_open / cap;
            for (k, d) in di[..self.gates.len()].iter().enumerate() {
                out[self.v_gate[k * n + i]] = -d / cap;
            }
        }
        let mut c = Columns::new(if self.columns { n } else { 0 }, true);
        for (k, gate) in self.gates.iter().enumerate() {
            let (v, gates) = (&x[..n], &x[(1 + k) * n..(2 + k) * n]);
            if self.columns {
                gate.curve_slopes(v, &mut c);
            }
            for i in 0..n {
                let (dv, dx) = if self.columns {
                    let (inf, tau) = (c.inf[i], c.tau[i]);
                    (
                        (c.d_inf[i] - (inf - gates[i]) * c.d_tau[i] / tau) / tau,
                        -1.0 / tau,
                    )
                } else {
                    gate.jac(v[i], gates[i])
                };
                out[self.gate_v[k * n + i]] = dv;
                out[self.gate_gate[k * n + i]] = dx;
            }
        }
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            let g = self.g_ax[e] * 1e9;
            let [pp, pc, cc, cp] = self.edge[e];
            for (r, rr, ro) in [(pa, pp, pc), (ch, cc, cp)] {
                let gr = g / self.sa[r] / self.cap[r];
                out[rr] -= gr;
                out[ro] += gr;
            }
        }
    }

    fn pattern(&self) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
        Ok(self.pattern.clone())
    }

    fn set_amp(&mut self, amp: f64) -> Result<(), CoreError> {
        self.step.2 = amp;
        Ok(())
    }

    fn set_pair(&mut self, _start: f64, _stop: f64) -> Result<(), CoreError> {
        Err(CoreError("the trial has a step only".to_string()))
    }

    fn hold_events(&mut self, _n: usize) -> Result<(), CoreError> {
        Err(CoreError("the trial has a step only".to_string()))
    }

    fn set_events(&mut self, _table: &EventTable) -> Result<(), CoreError> {
        Err(CoreError("the trial has a step only".to_string()))
    }
}
