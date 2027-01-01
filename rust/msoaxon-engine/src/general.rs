//! The equations of the general cell (#616): any number of compartments,
//! each with its own list of channels, the channels read from data
//! ([`crate::channel`]).
//!
//! Private to the engine. Nothing runs it yet: the solver needs its
//! Jacobian (#617) and Python its binding (#618).
//!
//! # The state vector
//!
//! This is the one place that says its order; [`GeneralRhs::block`] gives
//! the places.
//!
//! 1. The voltage of every compartment [mV]: n numbers.
//! 2. Then the gates. For each channel, in the cell's order; for each gate
//!    of that channel, in the channel's order: the gate in each compartment
//!    of the channel's list, in the list's order.
//!
//! Only gates that exist are stored: a channel that 3 of 45 compartments
//! have adds 3 numbers per gate, not 45.
//!
//! # The equations
//!
//! In `MultiRhs`'s units, and in its float order for what both have:
//!
//! ```text
//! dV/dt    = -(total + axial) / cap
//! total    = the channels' g open (V - e), in the cell's order,
//!            + g_lk (V - vlk) + the input
//! open     = the sum of the terms weight gate^power gate^power ...
//! d gate/dt = (inf(V) - gate) / tau(V)
//! ```
//!
//! A power is the gate itself for 1, gate times gate for 2 and libm's `pow`
//! above, as in `core.rs`; each is taken once per compartment, also where
//! two terms share it. A column at a time (#614): what a channel or a gate
//! computes is looked at once, and a loop then runs over its compartments.
//!
//! The input is the engine's present stimulus ([`StimSpec`]). Left out
//! here: gates that are held, and a voltage shift or a rate factor per
//! compartment. A channel with other numbers in some compartments is a
//! second channel there.
#![allow(dead_code)] // until the solver calls it (#617)

use crate::channel::{Columns, Gate};
use crate::core::{check_len, copied, index, room, zeros, CoreError, Stim, StimSpec};
use std::cell::RefCell;
use std::ops::Range;

/// The most gates of a channel and terms of its open fraction, and the
/// highest power of a gate (`_channel_file.MAX_ITEMS`).
const MAX_ITEMS: usize = 8;

/// One channel of a cell, as the caller gives it.
#[derive(Clone, Debug)]
pub(crate) struct ChannelSpec {
    /// The gates' tables (see `channel.rs`).
    pub(crate) gates: Vec<Vec<f64>>,
    /// The open fraction: each term's weight and its (gate, power)s, a
    /// gate by its place in `gates`.
    pub(crate) open: Vec<(f64, Vec<(usize, u32)>)>,
    /// The reversal potential [mV].
    pub(crate) e: f64,
    /// The compartments that have the channel, 0-based and rising, and its
    /// density in each (as `Params`'s `g_na`).
    pub(crate) at: Vec<i64>,
    pub(crate) g: Vec<f64>,
}

/// A cell, as the caller gives it. The arrays are `Params`'s: one number
/// per compartment, but `g_ax`, `parent` and `child`, one per axial edge.
#[derive(Clone, Debug)]
pub(crate) struct CellSpec {
    pub(crate) channels: Vec<ChannelSpec>,
    pub(crate) g_lk: Vec<f64>,
    pub(crate) vlk: Vec<f64>,
    pub(crate) cap: Vec<f64>,
    pub(crate) sa: Vec<f64>,
    pub(crate) g_ax: Vec<f64>,
    pub(crate) parent: Vec<i64>,
    pub(crate) child: Vec<i64>,
}

/// One channel, checked.
#[derive(Clone, Debug)]
struct Channel {
    gates: Vec<Gate>,
    /// The powers above 1 that the terms have, each once: (gate, power).
    powers: Vec<(usize, f64)>,
    /// The terms of the open fraction: a weight and its factors. A factor
    /// below `gates.len()` is that gate's block of the state; one above is
    /// a column of `powers`.
    terms: Vec<(f64, Vec<usize>)>,
    e: f64,
    at: Vec<usize>,
    g: Vec<f64>,
    /// Where the block of its first gate starts in the state.
    start: usize,
}

fn bad(text: &str) -> CoreError {
    CoreError::new(text)
}

impl Channel {
    fn new(spec: &ChannelSpec, n: usize, start: usize) -> Result<Self, CoreError> {
        let ChannelSpec {
            gates,
            open,
            e,
            at,
            g,
        } = spec;
        if gates.len() > MAX_ITEMS || !(1..=MAX_ITEMS).contains(&open.len()) {
            return Err(bad("must have at most 8 gates and 1 to 8 terms of open"));
        }
        if g.len() != at.len() {
            return Err(bad("g must have one density per compartment of at"));
        }
        if !e.is_finite() || g.iter().any(|g| !g.is_finite()) {
            return Err(bad("e and g must be finite"));
        }
        let mut places = room(at.len())?;
        for &i in at {
            let i = index("at", i, n)?;
            if places.last().is_some_and(|&last| last >= i) {
                return Err(bad("at must rise"));
            }
            places.push(i);
        }
        let mut built = room(gates.len())?;
        for table in gates {
            built.push(Gate::from_table(table)?);
        }
        let mut powers = room(MAX_ITEMS * MAX_ITEMS)?;
        let mut terms = room(open.len())?;
        for (weight, factors) in open {
            if !weight.is_finite() || factors.len() > MAX_ITEMS {
                return Err(bad("a term of open has a finite weight and 0 to 8 powers"));
            }
            let mut list = room(factors.len())?;
            for &(gate, power) in factors {
                if gate >= gates.len() || !(1..=MAX_ITEMS as u32).contains(&power) {
                    return Err(bad("a power of open is 1 to 8, of a gate of the channel"));
                }
                let wanted = (gate, f64::from(power));
                list.push(match powers.iter().position(|p| *p == wanted) {
                    _ if power == 1 => gate,
                    Some(column) => gates.len() + column,
                    None => {
                        powers.push(wanted);
                        gates.len() + powers.len() - 1
                    }
                });
            }
            terms.push((*weight, list));
        }
        Ok(Channel {
            gates: built,
            powers,
            terms,
            e: *e,
            at: places,
            g: copied(g)?,
            start,
        })
    }
}

/// The work space of one call, made once: a number per compartment each,
/// or per compartment of the longest list of a channel.
#[derive(Clone, Debug)]
struct Work {
    total: Vec<f64>,
    axial: Vec<f64>,
    /// For an "Events" stimulus, else empty (`Stim::add_to`).
    density: Vec<f64>,
    /// The voltages of a channel's compartments.
    v: Vec<f64>,
    open: Vec<f64>,
    term: Vec<f64>,
    /// The columns of a channel's `powers`, one after the other.
    powers: Vec<f64>,
    columns: Columns,
}

/// The right-hand side of a general cell: f(t, x) -> dx/dt.
#[derive(Clone, Debug)]
pub(crate) struct GeneralRhs {
    n: usize,
    nstates: usize,
    channels: Vec<Channel>,
    g_lk: Vec<f64>,
    vlk: Vec<f64>,
    cap: Vec<f64>,
    sa: Vec<f64>,
    g_ax: Vec<f64>,
    parent: Vec<usize>,
    child: Vec<usize>,
    stim: Stim,
    /// Borrowed for the length of one call, by that call alone.
    work: RefCell<Work>,
}

impl GeneralRhs {
    /// Builds the right-hand side of one run, or says what is wrong with
    /// the cell: nothing of a wrong cell is left to panic later.
    pub(crate) fn new(cell: CellSpec, spec: &StimSpec) -> Result<Self, CoreError> {
        let CellSpec {
            channels,
            g_lk,
            vlk,
            cap,
            sa,
            g_ax,
            parent,
            child,
        } = cell;
        let n = cap.len();
        if n == 0 {
            return Err(bad("need one compartment or more, got 0"));
        }
        for (name, v) in [("g_lk", &g_lk), ("vlk", &vlk), ("sa", &sa)] {
            check_len(name, v, n)?;
        }
        if parent.len() != g_ax.len() || child.len() != g_ax.len() {
            return Err(bad("g_ax, parent and child must have one entry per edge"));
        }
        let ends = |name, ends: &[i64]| {
            let mut out = room(ends.len())?;
            for &i in ends {
                out.push(index(name, i, n)?);
            }
            Ok::<_, CoreError>(out)
        };
        let (parent, child) = (ends("parent", &parent)?, ends("child", &child)?);
        let mut built = room(channels.len())?;
        let (mut nstates, mut longest, mut most) = (n, 0, 0);
        for (place, spec) in channels.iter().enumerate() {
            let channel = Channel::new(spec, n, nstates)
                .map_err(|e| bad(&format!("channel {place}: {}", e.into_message())))?;
            let len = channel.at.len();
            nstates += channel.gates.len() * len;
            longest = longest.max(len);
            most = most.max(channel.powers.len() * len);
            built.push(channel);
        }
        let stim = Stim::new(spec, n)?;
        let work = Work {
            total: zeros(n)?,
            axial: zeros(n)?,
            density: zeros(if stim.sums_events() { n } else { 0 })?,
            v: zeros(longest)?,
            open: zeros(longest)?,
            term: zeros(longest)?,
            powers: zeros(most)?,
            columns: Columns::new(longest)?,
        };
        Ok(GeneralRhs {
            n,
            nstates,
            channels: built,
            g_lk,
            vlk,
            cap,
            sa,
            g_ax,
            parent,
            child,
            stim,
            work: RefCell::new(work),
        })
    }

    /// The number of compartments.
    pub(crate) fn n(&self) -> usize {
        self.n
    }

    /// The number of states: the voltages and every gate that exists.
    pub(crate) fn nstates(&self) -> usize {
        self.nstates
    }

    /// Where `gate` of `channel` is in the state, one place per compartment
    /// of the channel's list; None if the cell has no such gate.
    pub(crate) fn block(&self, channel: usize, gate: usize) -> Option<Range<usize>> {
        let ch = self.channels.get(channel)?;
        if gate >= ch.gates.len() {
            return None;
        }
        let len = ch.at.len();
        let start = ch.start + gate * len;
        Some(start..start + len)
    }

    /// Writes dx/dt for state `x` at time `t` into `out` (both
    /// [`nstates`](Self::nstates) long).
    pub(crate) fn eval(&self, t: f64, x: &[f64], out: &mut [f64]) {
        self.eval_v(t, x, &mut out[..self.n]);
        self.gate_rates(x, out);
    }

    /// The gates' rates, every entry of [`eval`](Self::eval) after dV/dt.
    fn gate_rates(&self, x: &[f64], out: &mut [f64]) {
        let Work { v, columns, .. } = &mut *self.work.borrow_mut();
        for ch in &self.channels {
            let len = ch.at.len();
            let v = &mut v[..len];
            for (v, &i) in v.iter_mut().zip(&ch.at) {
                *v = x[i];
            }
            for (k, gate) in ch.gates.iter().enumerate() {
                let block = ch.start + k * len..ch.start + (k + 1) * len;
                gate.rates(v, &x[block.clone()], columns, &mut out[block]);
            }
        }
    }

    /// Writes dV/dt, the leading [`n`](Self::n) entries of
    /// [`eval`](Self::eval), into `dv`.
    pub(crate) fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]) {
        let v = &x[..self.n];
        let work = &mut *self.work.borrow_mut();
        let (total, axial) = (&mut work.total[..], &mut work.axial[..]);
        total.fill(0.0);
        axial.fill(0.0);
        work.density.fill(0.0);
        for ch in &self.channels {
            let len = ch.at.len();
            if len == 0 {
                continue;
            }
            let gates = &x[ch.start..ch.start + ch.gates.len() * len];
            let powers = &mut work.powers[..ch.powers.len() * len];
            for (column, &(gate, power)) in powers.chunks_exact_mut(len).zip(&ch.powers) {
                let gate = &gates[gate * len..(gate + 1) * len];
                if power == 2.0 {
                    column.iter_mut().zip(gate).for_each(|(p, x)| *p = x * x);
                } else {
                    let each = column.iter_mut().zip(gate);
                    each.for_each(|(p, x)| *p = x.powf(power));
                }
            }
            let (open, term) = (&mut work.open[..len], &mut work.term[..len]);
            for (place, (weight, factors)) in ch.terms.iter().enumerate() {
                term.fill(*weight);
                for &factor in factors {
                    let column = match factor.checked_sub(ch.gates.len()) {
                        None => &gates[factor * len..(factor + 1) * len],
                        Some(k) => &powers[k * len..(k + 1) * len],
                    };
                    term.iter_mut().zip(column).for_each(|(t, c)| *t *= c);
                }
                if place == 0 {
                    open.copy_from_slice(term);
                } else {
                    open.iter_mut().zip(&*term).for_each(|(o, t)| *o += t);
                }
            }
            for ((&i, g), open) in ch.at.iter().zip(&ch.g).zip(&*open) {
                total[i] += g * open * (v[i] - ch.e);
            }
        }
        for ((total, &v), (g_lk, vlk)) in
            total.iter_mut().zip(v).zip(self.g_lk.iter().zip(&self.vlk))
        {
            *total += g_lk * (v - vlk);
        }
        self.stim.add_to(t, v, &self.sa, total, &mut work.density);

        // the axial current, in `MultiRhs`'s order: all the edges' parents,
        // then all their children
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            axial[pa] -= self.g_ax[e] * (v[pa] - v[ch]);
        }
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            axial[ch] += self.g_ax[e] * (v[pa] - v[ch]);
        }
        for (i, dv) in dv.iter_mut().enumerate() {
            let ax = -axial[i] * 1e9 / self.sa[i];
            *dv = -(total[i] + ax) / self.cap[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel::tests::{today, two_gate, Rng};
    use crate::core::tests::{events_table, gating, model_params};
    use crate::core::{Gating, MultiRhs, Params};
    use crate::two_gate_h::tests::khurana;
    use crate::two_gate_h::TwoGateH;

    /// An EPSG pair into the soma, on from 5 ms.
    fn spec() -> StimSpec {
        StimSpec {
            stim_type: "EPSGpair".to_string(),
            start: 5.0,
            stop: 5.2,
            amp: 100.0,
            epsg: (1.0 / 0.21317, 0.18, 0.1),
            ..StimSpec::default()
        }
    }

    /// The cell of `params` as a general cell, and for each of its gates,
    /// in the state's order, the block that `MultiRhs` has it in (m is 0).
    /// With `everywhere`, every compartment has every channel, so every
    /// gate of `MultiRhs` exists; else a compartment has a channel only
    /// where its density is not 0.
    fn general(params: &Params, h: Option<TwoGateH>, everywhere: bool) -> (CellSpec, Vec<usize>) {
        let c = &params.gating;
        let n = params.cap.len();
        let (mut channels, mut blocks) = (Vec::new(), Vec::new());
        let mut add = |gates: &[(usize, Vec<f64>)], open, e, g: &[f64], only: Option<f64>| {
            let keep = |i: &usize| {
                only.is_none_or(|vhalf| params.na_vhalf[*i] == vhalf)
                    && (everywhere || g[*i] != 0.0)
            };
            let at: Vec<i64> = (0..n).filter(keep).map(|i| i as i64).collect();
            if at.is_empty() {
                return;
            }
            blocks.extend(gates.iter().map(|gate| gate.0));
            channels.push(ChannelSpec {
                gates: gates.iter().map(|gate| gate.1.clone()).collect(),
                open,
                e,
                g: at.iter().map(|&i| g[i as usize]).collect(),
                at,
            });
        };
        // sodium: a channel for each midpoint of its inactivation
        let mut halves = params.na_vhalf.clone();
        halves.sort_by(f64::total_cmp);
        halves.dedup();
        for vhalf in halves {
            let [m, h, ..] = today(c, vhalf);
            let open = vec![
                (c.na_open_h, vec![(0, 4), (1, 1)]),
                (c.na_open_floor, vec![(0, 4)]),
            ];
            add(&[(0, m), (1, h)], open, c.v_na, &params.g_na, Some(vhalf));
        }
        let [_, _, p, w, z, a, u] = today(c, 0.0);
        let one = |gate: usize, power: u32| (1.0, vec![(gate, power)]);
        let kht = vec![one(0, c.kht_power as u32)];
        add(&[(2, p)], kht, c.v_k, &params.g_kht, None);
        let klt = vec![(1.0, vec![(0, 4), (1, 1)])];
        add(&[(3, w), (4, z)], klt, c.v_k, &params.g_klt, None);
        match h {
            None => add(&[(5, a)], vec![one(0, 1)], c.v_h, &params.g_h, None),
            Some(h) => {
                let slow = 6 + usize::from(params.g_m.is_some());
                let gates = [(5, two_gate(c, &h.fast)), (slow, two_gate(c, &h.slow))];
                let open = vec![
                    (h.fast_share, vec![(0, 1)]),
                    (1.0 - h.fast_share, vec![(1, 1)]),
                ];
                add(&gates, open, c.v_h, &params.g_h, None);
            }
        }
        if let Some(g_m) = &params.g_m {
            add(&[(6, u)], vec![one(0, 1)], c.v_k, g_m, None);
        }
        let cell = CellSpec {
            channels,
            g_lk: params.g_lk.clone(),
            vlk: params.vlk.clone(),
            cap: params.cap.clone(),
            sa: params.sa.clone(),
            g_ax: params.g_ax.clone(),
            parent: params.parent.clone(),
            child: params.child.clone(),
        };
        (cell, blocks)
    }

    /// A cell of `MultiRhs` and the same as a general cell, with the place
    /// in `MultiRhs`'s state of each number of the general cell's.
    pub(super) struct Pair {
        pub(super) multi: MultiRhs,
        pub(super) general: GeneralRhs,
        pub(super) from: Vec<usize>,
    }

    pub(super) fn pair(params: Params, h: Option<TwoGateH>, everywhere: bool) -> Pair {
        pair_with(params, h, everywhere, &spec())
    }

    /// [`pair`] with the stimulus of `spec`.
    pub(super) fn pair_with(
        params: Params,
        h: Option<TwoGateH>,
        everywhere: bool,
        spec: &StimSpec,
    ) -> Pair {
        let (cell, blocks) = general(&params, h, everywhere);
        let multi = MultiRhs::new(params, spec).unwrap().with_two_gate_h(h);
        let general = GeneralRhs::new(cell, spec).unwrap();
        let n = multi.n();
        let mut from: Vec<usize> = (0..n).collect();
        let mut blocks = blocks.iter();
        for ch in &general.channels {
            for _ in &ch.gates {
                let block = blocks.next().unwrap();
                from.extend(ch.at.iter().map(|&i| (1 + block) * n + i));
            }
        }
        assert_eq!(from.len(), general.nstates());
        Pair {
            multi,
            general,
            from,
        }
    }

    /// A state of chance of `MultiRhs`, -120 to +60 mV and gates from 0 to
    /// 1, and the same state of the general cell.
    fn states(pair: &Pair, rng: &mut Rng) -> (Vec<f64>, Vec<f64>) {
        let n = pair.multi.n();
        let x: Vec<f64> = (0..pair.multi.nstates())
            .map(|i| match i < n {
                true => -120.0 + 180.0 * rng.next(),
                false => rng.next(),
            })
            .collect();
        let y = pair.from.iter().map(|&k| x[k]).collect();
        (x, y)
    }

    /// The largest difference of the general cell's derivatives from
    /// `MultiRhs`'s on 2,000 states of chance, with the input on and off.
    /// It is a share of the largest value of its block in that state, as
    /// the trial of #614 measured: the voltages are a block, and so is
    /// each gate of `MultiRhs`.
    fn worst(pair: &Pair) -> f64 {
        let n = pair.multi.n();
        let mut rng = Rng(616);
        let mut want = vec![0.0; pair.multi.nstates()];
        let mut got = vec![0.0; pair.general.nstates()];
        let mut worst = 0.0f64;
        for _ in 0..2000 {
            let (x, y) = states(pair, &mut rng);
            let t = 4.9 + 1.2 * rng.next();
            pair.multi.eval(t, &x, &mut want);
            pair.general.eval(t, &y, &mut got);
            assert!(got.iter().all(|d| d.is_finite()));
            let mut top = vec![0.0f64; want.len() / n];
            let mut off = top.clone();
            for (k, want) in want.iter().enumerate() {
                top[k / n] = top[k / n].max(want.abs());
            }
            for (got, &k) in got.iter().zip(&pair.from) {
                off[k / n] = off[k / n].max((got - want[k]).abs());
            }
            for (off, top) in off.iter().zip(&top) {
                worst = worst.max(off / top);
            }
        }
        worst
    }

    /// `model_params` with an M current where its KLT current was.
    fn m_for_klt() -> Params {
        let base = model_params();
        Params {
            g_m: Some(base.g_klt.clone()),
            g_klt: vec![0.0; base.g_klt.len()],
            ..base
        }
    }

    #[test]
    fn the_derivatives_are_those_of_multi_rhs() {
        let cases = [
            ("the default cell", pair(model_params(), None, true)),
            (
                "h of two gates",
                pair(model_params(), Some(khurana()), true),
            ),
            ("M in place of KLT", pair(m_for_klt(), None, false)),
            ("lists that differ", pair(model_params(), None, false)),
            (
                "both, lists that differ",
                pair(m_for_klt(), Some(khurana()), false),
            ),
        ];
        for (name, pair) in &cases {
            let worst = worst(pair);
            println!("{name}: {worst:e} of the block's largest value");
            assert!(worst <= 1e-12, "{name}: {worst:e}");
        }
    }

    #[test]
    fn a_squared_gate_and_events_are_those_of_multi_rhs() {
        // the KHT gate squared, as that of Nabel et al 2019 is
        let squared = Params {
            gating: Gating {
                kht_power: 2.0,
                ..gating()
            },
            ..model_params()
        };
        // events keep a work space between calls, which each call clears
        let events = StimSpec {
            stim_type: "Events".to_string(),
            amp: 3.0,
            events: Some(events_table()),
            ..StimSpec::default()
        };
        let cases = [
            ("a squared gate", pair(squared, None, true)),
            ("events", pair_with(model_params(), None, false, &events)),
        ];
        for (name, pair) in &cases {
            let worst = worst(pair);
            println!("{name}: {worst:e} of the block's largest value");
            assert!(worst <= 1e-12, "{name}: {worst:e}");
        }
    }

    #[test]
    fn a_gate_number_of_any_size_is_no_gate_and_no_panic() {
        let general = pair(model_params(), None, true).general;
        // the first channel is sodium, of two gates
        assert!(general.block(0, 1).is_some());
        for gate in [2, usize::MAX / 45, usize::MAX / 2, usize::MAX] {
            assert_eq!(general.block(0, gate), None, "{gate}");
        }
        assert_eq!(general.block(usize::MAX, 0), None);
    }

    #[test]
    fn only_the_gates_that_exist_are_stored_in_the_documented_order() {
        // model_params: 45 compartments; sodium in the soma (its own
        // midpoint), the 2 of the initial segment and the 21 nodes; KHT in
        // the soma; KLT where sodium is; h in the first three
        let general = pair(model_params(), None, false).general;
        let blocks = [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (2, 0),
            (3, 0),
            (3, 1),
            (4, 0),
        ];
        let lens = [23, 23, 1, 1, 1, 24, 24, 3];
        let mut start = 45;
        for ((channel, gate), len) in blocks.into_iter().zip(lens) {
            assert_eq!(general.block(channel, gate), Some(start..start + len));
            start += len;
        }
        assert_eq!(general.nstates(), start);
        assert_eq!(general.block(4, 1), None);
        assert_eq!(general.block(5, 0), None);
        assert_eq!(pair(model_params(), None, true).general.nstates(), 45 * 7);
    }

    #[test]
    fn a_wrong_cell_is_an_error_and_never_a_panic() {
        let (good, _) = general(&model_params(), None, false);
        assert!(GeneralRhs::new(good.clone(), &spec()).is_ok());
        type Change = fn(&mut CellSpec);
        let wrong: [(&str, Change); 17] = [
            ("need one compartment or more", |c| c.cap.clear()),
            ("g_lk has 44 entries, expected 45", |c| c.g_lk.truncate(44)),
            ("sa has 46 entries, expected 45", |c| c.sa.push(1.0)),
            ("one entry per edge", |c| c.child.truncate(43)),
            ("parent=45 is not in 0..45", |c| c.parent[3] = 45),
            ("child=-1 is not in 0..45", |c| c.child[0] = -1),
            ("channel 0: at=45 is not in 0..45", |c| {
                *c.channels[0].at.last_mut().unwrap() = 45;
            }),
            ("channel 3: at must rise", |c| c.channels[3].at.swap(0, 1)),
            ("channel 3: at must rise", |c| c.channels[3].at[1] = 0),
            ("channel 1: g must have one density", |c| {
                c.channels[1].g.push(1.0);
            }),
            ("channel 2: e and g must be finite", |c| {
                c.channels[2].e = f64::NAN;
            }),
            ("channel 0: a power of open is 1 to 8", |c| {
                c.channels[0].open[0].1[0].0 = 2;
            }),
            ("channel 0: a power of open is 1 to 8", |c| {
                c.channels[0].open[1].1[0].1 = 0;
            }),
            ("channel 0: a power of open is 1 to 8", |c| {
                c.channels[0].open[1].1[0].1 = 9;
            }),
            (
                "channel 4: must have at most 8 gates and 1 to 8 terms",
                |c| {
                    c.channels[4].open.clear();
                },
            ),
            ("channel 3: gate table: the mode must be", |c| {
                c.channels[3].gates[1][0] = 7.0;
            }),
            ("channel 2: gate table: is shorter than", |c| {
                c.channels[2].gates[0].truncate(3);
            }),
        ];
        for (said, change) in wrong {
            let mut cell = good.clone();
            change(&mut cell);
            let error = GeneralRhs::new(cell, &spec()).unwrap_err().into_message();
            assert!(error.contains(said), "{error:?} for {said:?}");
        }
        let unknown = StimSpec {
            stim_type: "flash".to_string(),
            ..spec()
        };
        assert!(GeneralRhs::new(good, &unknown).is_err());
    }

    /// The time of the equations against `MultiRhs`'s, taking turns for a
    /// minute on 64 states of chance:
    ///
    /// ```text
    /// cargo test --release -p msoaxon-engine timing -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "a timing of one minute: run it alone, with --release"]
    fn timing_of_the_equations_against_multi_rhs() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};
        let all = pair(model_params(), None, true);
        let some = pair(model_params(), None, false);
        let mut rng = Rng(616);
        let states: Vec<_> = (0..64).map(|_| states(&all, &mut rng)).collect();
        let fewer: Vec<Vec<f64>> = states
            .iter()
            .map(|(x, _)| some.from.iter().map(|&k| x[k]).collect())
            .collect();
        let mut out = vec![0.0; all.multi.nstates()];
        let mut time = |eval: &dyn Fn(usize, &mut [f64])| {
            let start = Instant::now();
            for _ in 0..200 {
                for i in 0..states.len() {
                    eval(i, black_box(&mut out));
                }
            }
            start.elapsed().as_secs_f64() / (200 * states.len()) as f64
        };
        let (mut hard, mut every, mut existing) = (Vec::new(), Vec::new(), Vec::new());
        let end = Instant::now() + Duration::from_secs(60);
        while Instant::now() < end {
            let multi = time(&|i, out| all.multi.eval(5.1, black_box(&states[i].0), out));
            let data = time(&|i, out| all.general.eval(5.1, black_box(&states[i].1), out));
            let less = time(&|i, out| some.general.eval(5.1, black_box(&fewer[i]), out));
            hard.push(multi);
            every.push(data / multi);
            existing.push(less / multi);
        }
        let quartiles = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            [v[v.len() / 4], v[v.len() / 2], v[3 * v.len() / 4]]
        };
        let [_, median, _] = quartiles(&mut hard);
        println!(
            "{} rounds; MultiRhs {:.2} us a call",
            hard.len(),
            1e6 * median
        );
        for (name, ratios) in [
            ("every gate", &mut every),
            ("gates that exist", &mut existing),
        ] {
            let [low, median, high] = quartiles(ratios).map(|r| 100.0 * (r - 1.0));
            println!("general cell, {name}: {median:+.1}% [{low:+.1}, {high:+.1}]");
        }
    }
}
