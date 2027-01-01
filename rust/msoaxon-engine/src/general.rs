//! The equations of the general cell (#616): any number of compartments,
//! each with its own list of channels, the channels read from data
//! ([`crate::channel`]).
//!
//! The solver runs it ([`Model`], with its exact Jacobian, #617). Python
//! builds one through the binding (#618), from `msoaxon/_general.py`; it is
//! no public interface yet.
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
use crate::channel::{Columns, Gate};
use crate::core::{
    check_len, copied, index, relax, room, tree_neighbours, zeros, CoreError, EventTable,
    StepBound, Stim, StimSpec,
};
use crate::integrate::{self, Model};
use diffsol::FaerSparseLU;
use std::cell::RefCell;
use std::ops::{Deref, DerefMut, Range};

/// The most gates of a channel and terms of its open fraction, and the
/// highest power of a gate (`_channel_file.MAX_ITEMS`).
const MAX_ITEMS: usize = 8;

/// One channel of a cell, as the caller gives it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelSpec {
    /// The gates' tables (see `channel.rs`).
    pub gates: Vec<Vec<f64>>,
    /// The open fraction: each term's weight and its (gate, power)s, a
    /// gate by its place in `gates`.
    pub open: Vec<(f64, Vec<(usize, u32)>)>,
    /// The reversal potential [mV].
    pub e: f64,
    /// The compartments that have the channel, 0-based and rising, and its
    /// density in each (as `Params`'s `g_na`).
    pub at: Vec<i64>,
    pub g: Vec<f64>,
}

/// A cell, as the caller gives it. The arrays are `Params`'s: one number
/// per compartment, but `g_ax`, `parent` and `child`, one per axial edge.
#[derive(Clone, Debug, PartialEq)]
pub struct CellSpec {
    pub channels: Vec<ChannelSpec>,
    pub g_lk: Vec<f64>,
    pub vlk: Vec<f64>,
    pub cap: Vec<f64>,
    pub sa: Vec<f64>,
    pub g_ax: Vec<f64>,
    pub parent: Vec<i64>,
    pub child: Vec<i64>,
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
    /// The same terms as (gate, power)s, for the slopes.
    open: Vec<(f64, Vec<(usize, i32)>)>,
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
        let mut pairs = room(open.len())?;
        for (weight, factors) in open {
            if !weight.is_finite() || factors.len() > MAX_ITEMS {
                return Err(bad("a term of open has a finite weight and 0 to 8 powers"));
            }
            let mut list = room(factors.len())?;
            let mut pair = room(factors.len())?;
            for &(gate, power) in factors {
                if gate >= gates.len() || !(1..=MAX_ITEMS as u32).contains(&power) {
                    return Err(bad("a power of open is 1 to 8, of a gate of the channel"));
                }
                pair.push((gate, power as i32));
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
            pairs.push((*weight, pair));
        }
        Ok(Channel {
            gates: built,
            powers,
            terms,
            open: pairs,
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
    /// The slope of a channel's open fraction by each of its gates.
    d_open: Vec<f64>,
    columns: Columns,
}

impl Work {
    /// Room for `n` compartments, lists of up to `longest` compartments and
    /// `powers` and `slopes` numbers of a channel's powers and slopes.
    fn new(
        n: usize,
        events: bool,
        [longest, powers, slopes]: [usize; 3],
    ) -> Result<Self, CoreError> {
        Ok(Work {
            total: zeros(n)?,
            axial: zeros(n)?,
            density: zeros(if events { n } else { 0 })?,
            v: zeros(longest)?,
            open: zeros(longest)?,
            term: zeros(longest)?,
            powers: zeros(powers)?,
            d_open: zeros(slopes)?,
            columns: Columns::new(longest)?,
        })
    }
}

/// The Jacobian's pattern, and where its values go in it: worked out once.
///
/// Column-major, the columns and the rows of a column rising, each entry
/// once. The column of a voltage has the voltages it is joined to (itself
/// and its neighbours), then every gate of its compartment. The column of
/// a gate has its compartment's voltage, then itself.
#[derive(Clone, Debug)]
struct Places {
    /// Per compartment: itself and its neighbours, rising.
    nbrs: Vec<Vec<usize>>,
    /// Per compartment: its gates' places in the state, rising.
    gates: Vec<Vec<usize>>,
    /// (V_i, V_i) of each compartment.
    diag: Vec<usize>,
    /// Of each edge: (p, p), (p, c), (c, c) and (c, p).
    edge: Vec<[usize; 4]>,
    /// Of each gate, in the state's order: (gate, V). Its own column, (V,
    /// gate) then (gate, gate), starts at `first + 2 k` for gate k.
    gate_v: Vec<usize>,
    /// Where the gates' columns start: the entries of the voltages' columns.
    first: usize,
}

impl Places {
    fn new(
        n: usize,
        nstates: usize,
        parent: &[usize],
        child: &[usize],
        channels: &[Channel],
    ) -> Result<Self, CoreError> {
        let nbrs = tree_neighbours(n, parent, child)?;
        let mut gates: Vec<Vec<usize>> = room(n)?;
        gates.resize_with(n, Vec::new);
        for ch in channels {
            for k in 0..ch.gates.len() {
                for (j, &i) in ch.at.iter().enumerate() {
                    let place = ch.start + k * ch.at.len() + j;
                    integrate::put(&mut gates[i], place).map_err(CoreError::Other)?;
                }
            }
        }
        let (mut start, mut first) = (room(n)?, 0);
        for (nb, gates) in nbrs.iter().zip(&gates) {
            start.push(first);
            first += nb.len() + gates.len();
        }
        let at = |r: usize, j: usize| {
            let row = nbrs[j].binary_search(&r);
            row.map(|row| start[j] + row)
                .map_err(|_| bad("an edge is not in the Jacobian's pattern"))
        };
        let mut diag = room(n)?;
        for i in 0..n {
            diag.push(at(i, i)?);
        }
        let mut edge = room(parent.len())?;
        for (&p, &c) in parent.iter().zip(child) {
            edge.push([at(p, p)?, at(p, c)?, at(c, c)?, at(c, p)?]);
        }
        let mut gate_v: Vec<usize> = room(nstates - n)?;
        gate_v.resize(nstates - n, 0);
        for (j, list) in gates.iter().enumerate() {
            for (row, &place) in list.iter().enumerate() {
                gate_v[place - n] = start[j] + nbrs[j].len() + row;
            }
        }
        Ok(Places {
            nbrs,
            gates,
            diag,
            edge,
            gate_v,
            first,
        })
    }
}

/// A general cell as it was built: all of its right-hand side but the work
/// space of a call. Nothing in it changes during a call, so threads may
/// share one; each call brings its own work space.
#[derive(Clone, Debug)]
pub struct Built {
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
    places: Places,
    /// The sizes of a work space.
    sizes: [usize; 3],
}

/// The right-hand side of a general cell for a solver: f(t, x) -> dx/dt.
/// A [`Built`] and one work space, kept between the solver's calls.
#[derive(Clone, Debug)]
pub struct GeneralRhs {
    cell: Built,
    /// Borrowed for the length of one call, by that call alone.
    work: RefCell<Work>,
}

impl Deref for GeneralRhs {
    type Target = Built;
    fn deref(&self) -> &Built {
        &self.cell
    }
}

impl DerefMut for GeneralRhs {
    fn deref_mut(&mut self) -> &mut Built {
        &mut self.cell
    }
}

impl GeneralRhs {
    /// Builds the right-hand side of one run: [`Built::new`].
    pub fn new(cell: CellSpec, spec: &StimSpec) -> Result<Self, CoreError> {
        Built::new(cell, spec)?.into_rhs()
    }

    /// A copy, or `no_memory`'s error where `clone` would end the process.
    /// The work space is made anew.
    fn try_clone(&self) -> Result<Self, CoreError> {
        self.cell.rhs()
    }

    /// Writes dx/dt for state `x` at time `t` into `out` (both
    /// [`nstates`](Built::nstates) long).
    pub(crate) fn eval(&self, t: f64, x: &[f64], out: &mut [f64]) {
        self.cell.eval_in(&mut self.work.borrow_mut(), t, x, out);
    }

    /// Writes dV/dt, the leading [`n`](Built::n) entries of
    /// [`eval`](Self::eval), into `dv`.
    pub(crate) fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]) {
        self.cell.eval_v_in(&mut self.work.borrow_mut(), t, x, dv);
    }

    /// Writes the Jacobian's values at (t, x): [`Built::jacobian_in`].
    fn jacobian(&self, t: f64, x: &[f64], out: &mut [f64]) {
        self.cell
            .jacobian_in(&mut self.work.borrow_mut(), t, x, out);
    }
}

impl Built {
    /// A work space for one call, or for a solver's calls.
    fn work(&self) -> Result<Work, CoreError> {
        Work::new(self.n, self.stim.sums_events(), self.sizes)
    }

    fn into_rhs(self) -> Result<GeneralRhs, CoreError> {
        let work = RefCell::new(self.work()?);
        Ok(GeneralRhs { cell: self, work })
    }

    /// A solver's right-hand side of a copy of this cell.
    pub fn rhs(&self) -> Result<GeneralRhs, CoreError> {
        self.try_clone()?.into_rhs()
    }

    /// Writes dx/dt for state `x` at time `t` into `out`, with a work
    /// space of this call's own, or `no_memory`'s error if it does not
    /// fit: for a caller that is not a solver, as `MultiRhs::try_eval`.
    pub fn try_eval(&self, t: f64, x: &[f64], out: &mut [f64]) -> Result<(), CoreError> {
        self.eval_in(&mut self.work()?, t, x, out);
        Ok(())
    }

    /// Builds the right-hand side of one run, or says what is wrong with
    /// the cell: nothing of a wrong cell is left to panic later.
    pub fn new(cell: CellSpec, spec: &StimSpec) -> Result<Self, CoreError> {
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
        let (mut nstates, mut longest, mut most, mut slopes) = (n, 0, 0, 0);
        for (place, spec) in channels.iter().enumerate() {
            let channel = Channel::new(spec, n, nstates)
                .map_err(|e| bad(&format!("channel {place}: {}", e.into_message())))?;
            let len = channel.at.len();
            nstates += channel.gates.len() * len;
            longest = longest.max(len);
            most = most.max(channel.powers.len() * len);
            slopes = slopes.max(channel.gates.len() * len);
            built.push(channel);
        }
        let stim = Stim::new(spec, n)?;
        let sizes = [longest, most, slopes];
        let places = Places::new(n, nstates, &parent, &child, &built)?;
        Ok(Built {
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
            places,
            sizes,
        })
    }

    /// The cell as it was given: every number that the right-hand side
    /// holds, to the bit, for the caller to compare with what it sent.
    pub fn described(&self) -> Result<CellSpec, CoreError> {
        let ends = |ends: &[usize]| {
            let mut out = room(ends.len())?;
            out.extend(ends.iter().map(|&i| i as i64));
            Ok::<_, CoreError>(out)
        };
        let mut channels = room(self.channels.len())?;
        for ch in &self.channels {
            let mut gates = room(ch.gates.len())?;
            for gate in &ch.gates {
                gates.push(gate.table()?);
            }
            // a channel's own, at most 8 terms of 8 powers
            let open = ch.open.iter().map(|(weight, factors)| {
                let pairs = factors.iter().map(|&(gate, power)| (gate, power as u32));
                (*weight, pairs.collect())
            });
            channels.push(ChannelSpec {
                gates,
                open: open.collect(),
                e: ch.e,
                at: ends(&ch.at)?,
                g: copied(&ch.g)?,
            });
        }
        Ok(CellSpec {
            channels,
            g_lk: copied(&self.g_lk)?,
            vlk: copied(&self.vlk)?,
            cap: copied(&self.cap)?,
            sa: copied(&self.sa)?,
            g_ax: copied(&self.g_ax)?,
            parent: ends(&self.parent)?,
            child: ends(&self.child)?,
        })
    }

    /// A copy, or `no_memory`'s error where `clone` would end the process:
    /// every list of the caller's size is asked for with a check.
    fn try_clone(&self) -> Result<Self, CoreError> {
        let lists = |lists: &[Vec<usize>]| {
            let mut out = room(lists.len())?;
            for list in lists {
                out.push(copied(list)?);
            }
            Ok::<_, CoreError>(out)
        };
        let mut channels = room(self.channels.len())?;
        for ch in &self.channels {
            // the gates and the terms are a channel's own, at most 8 each
            channels.push(Channel {
                gates: ch.gates.clone(),
                powers: ch.powers.clone(),
                terms: ch.terms.clone(),
                open: ch.open.clone(),
                e: ch.e,
                at: copied(&ch.at)?,
                g: copied(&ch.g)?,
                start: ch.start,
            });
        }
        let places = &self.places;
        Ok(Built {
            n: self.n,
            nstates: self.nstates,
            channels,
            g_lk: copied(&self.g_lk)?,
            vlk: copied(&self.vlk)?,
            cap: copied(&self.cap)?,
            sa: copied(&self.sa)?,
            g_ax: copied(&self.g_ax)?,
            parent: copied(&self.parent)?,
            child: copied(&self.child)?,
            stim: self.stim.try_clone()?,
            places: Places {
                nbrs: lists(&places.nbrs)?,
                gates: lists(&places.gates)?,
                diag: copied(&places.diag)?,
                edge: copied(&places.edge)?,
                gate_v: copied(&places.gate_v)?,
                first: places.first,
            },
            sizes: self.sizes,
        })
    }

    /// The Jacobian's pattern (rows, columns): see [`Places`].
    fn pattern(&self) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
        let (mut rows, mut cols) = (Vec::new(), Vec::new());
        let mut add = |r: usize, c: usize| {
            integrate::put(&mut rows, r).map_err(CoreError::Other)?;
            integrate::put(&mut cols, c).map_err(CoreError::Other)
        };
        let places = &self.places;
        for (j, (nb, gates)) in places.nbrs.iter().zip(&places.gates).enumerate() {
            for &r in nb.iter().chain(gates) {
                add(r, j)?;
            }
        }
        for ch in &self.channels {
            for k in 0..ch.gates.len() {
                for (j, &i) in ch.at.iter().enumerate() {
                    let gate = ch.start + k * ch.at.len() + j;
                    add(i, gate)?;
                    add(gate, gate)?;
                }
            }
        }
        Ok((rows, cols))
    }

    /// Writes the Jacobian's values at (t, x) into `out`, in the order of
    /// [`pattern`](Self::pattern): exact derivatives of
    /// [`eval`](Self::eval)'s expressions, a column of compartments at a
    /// time. A power of a gate is by multiplication here, as in `MultiRhs`.
    fn jacobian_in(&self, work: &mut Work, t: f64, x: &[f64], out: &mut [f64]) {
        let n = self.n;
        let v = &x[..n];
        let places = &self.places;
        assert_eq!(
            out.len(),
            places.first + 2 * (self.nstates - n),
            "out is not the pattern's length"
        );
        out.fill(0.0);
        let Work {
            total,
            v: here,
            open,
            term,
            d_open,
            columns,
            ..
        } = work;
        // the conductance of each compartment: the leak's, then the channels'
        total.copy_from_slice(&self.g_lk);
        for ch in &self.channels {
            let (len, count) = (ch.at.len(), ch.gates.len());
            if len == 0 {
                continue;
            }
            let gates = &x[ch.start..ch.start + count * len];
            let (open, term) = (&mut open[..len], &mut term[..len]);
            let d_open = &mut d_open[..count * len];
            open.fill(0.0);
            d_open.fill(0.0);
            for (weight, factors) in &ch.open {
                // the term itself, then its slope by each of its factors:
                // that factor's gate^p is p gate^(p - 1) there
                for by in std::iter::once(None).chain((0..factors.len()).map(Some)) {
                    term.fill(*weight);
                    for (place, &(gate, power)) in factors.iter().enumerate() {
                        let each = term.iter_mut().zip(&gates[gate * len..(gate + 1) * len]);
                        if by == Some(place) {
                            let p = f64::from(power);
                            each.for_each(|(t, x)| *t *= p * x.powi(power - 1));
                        } else {
                            each.for_each(|(t, x)| *t *= x.powi(power));
                        }
                    }
                    let sum = match by {
                        None => &mut *open,
                        Some(place) => {
                            let gate = factors[place].0;
                            &mut d_open[gate * len..(gate + 1) * len]
                        }
                    };
                    sum.iter_mut().zip(&*term).for_each(|(s, t)| *s += t);
                }
            }
            let here = &mut here[..len];
            for ((here, &i), (g, open)) in here.iter_mut().zip(&ch.at).zip(ch.g.iter().zip(&*open))
            {
                *here = v[i];
                total[i] += g * open;
            }
            for (k, gate) in ch.gates.iter().enumerate() {
                gate.slopes(here, columns);
                let block = k * len..(k + 1) * len;
                let first = ch.start + block.start - n;
                let (gate, d_open) = (&gates[block.clone()], &d_open[block]);
                for (j, &i) in ch.at.iter().enumerate() {
                    let col = places.first + 2 * (first + j);
                    out[col] = -ch.g[j] * d_open[j] * (here[j] - ch.e) / self.cap[i];
                    let (inf, tau) = (columns.inf[j], columns.tau[j]);
                    let (dv, dx) = relax(inf, columns.d_inf[j], gate[j], tau, columns.d_tau[j]);
                    out[places.gate_v[first + j]] = dv;
                    out[col + 1] = dx;
                }
            }
        }
        for ((&at, g), cap) in places.diag.iter().zip(&*total).zip(&self.cap) {
            out[at] -= g / cap;
        }
        self.stim.slopes(t, &self.sa, |k, s| {
            out[places.diag[k]] -= s / self.cap[k];
        });
        // an edge adds -g_ax to d axial_r / dV_r and +g_ax to d axial_r /
        // dV_o at both its ends r (o the other end), as in `MultiRhs`
        for (e, (&pa, &ch)) in self.parent.iter().zip(&self.child).enumerate() {
            let g = self.g_ax[e] * 1e9;
            let [pp, pc, cc, cp] = places.edge[e];
            for (r, own, other) in [(pa, pp, pc), (ch, cc, cp)] {
                let gr = g / self.sa[r] / self.cap[r];
                out[own] -= gr;
                out[other] += gr;
            }
        }
    }

    /// The number of compartments.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The number of states: the voltages and every gate that exists.
    pub fn nstates(&self) -> usize {
        self.nstates
    }

    /// Where `gate` of `channel` is in the state, one place per compartment
    /// of the channel's list; None if the cell has no such gate.
    pub fn block(&self, channel: usize, gate: usize) -> Option<Range<usize>> {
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
    fn eval_in(&self, work: &mut Work, t: f64, x: &[f64], out: &mut [f64]) {
        self.eval_v_in(work, t, x, &mut out[..self.n]);
        self.gate_rates(work, x, out);
    }

    /// The gates' rates, every entry of [`eval`](Self::eval) after dV/dt.
    fn gate_rates(&self, work: &mut Work, x: &[f64], out: &mut [f64]) {
        let Work { v, columns, .. } = work;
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
    fn eval_v_in(&self, work: &mut Work, t: f64, x: &[f64], dv: &mut [f64]) {
        let v = &x[..self.n];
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

/// The solver's view of the cell. Its Newton matrix goes to faer's sparse
/// LU, the engine's general solver: the tree solver of `MultiRhs` is for six
/// to eight gates in every compartment, which a general cell need not have.
impl Model for GeneralRhs {
    type Ls = FaerSparseLU<f64>;
    fn try_clone(&self) -> Result<Self, CoreError> {
        GeneralRhs::try_clone(self)
    }
    fn nstates(&self) -> usize {
        self.nstates
    }
    fn nv(&self) -> usize {
        self.n
    }
    fn eval(&self, t: f64, x: &[f64], out: &mut [f64]) {
        GeneralRhs::eval(self, t, x, out);
    }
    fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]) {
        GeneralRhs::eval_v(self, t, x, dv);
    }
    fn jacobian(&self, t: f64, x: &[f64], out: &mut [f64]) {
        GeneralRhs::jacobian(self, t, x, out);
    }
    fn pattern(&self) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
        self.cell.pattern()
    }
    fn set_amp(&mut self, amp: f64) -> Result<(), CoreError> {
        self.stim.set_amp(amp)
    }
    fn set_pair(&mut self, start: f64, stop: f64) -> Result<(), CoreError> {
        self.stim.set_pair(start, stop)
    }
    fn hold_events(&mut self, n: usize) -> Result<(), CoreError> {
        self.stim.hold(n)
    }
    fn set_events(&mut self, table: &EventTable) -> Result<(), CoreError> {
        let n = self.n;
        match &mut self.stim {
            Stim::Events(e) => e.set_table(table, |i| index("events k", i, n)),
            _ => Err(bad("this stimulus is not \"Events\"")),
        }
    }
    fn step_bound(&self, t0: f64, t1: f64) -> StepBound {
        self.stim.step_bound(t0, t1)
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
    pub(super) fn spec() -> StimSpec {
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
    pub(super) fn general(
        params: &Params,
        h: Option<TwoGateH>,
        everywhere: bool,
    ) -> (CellSpec, Vec<usize>) {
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
    pub(super) fn states(pair: &Pair, rng: &mut Rng) -> (Vec<f64>, Vec<f64>) {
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
    pub(super) fn m_for_klt() -> Params {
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
    fn a_cell_is_described_as_it_was_given() {
        for (params, h, everywhere) in [
            (model_params(), None, true),
            (m_for_klt(), Some(khurana()), false),
        ] {
            let (cell, _) = general(&params, h, everywhere);
            let rhs = GeneralRhs::new(cell.clone(), &spec()).unwrap();
            assert_eq!(rhs.described().unwrap(), cell);
        }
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

/// The Jacobian and the solver's runs (#617).
#[cfg(test)]
mod solver_tests {
    use super::tests::{m_for_klt, pair, pair_with, spec, states, Pair};
    use super::*;
    use crate::channel::tests::Rng;
    use crate::core::tests::{events_table, gating, model_params};
    use crate::core::{Gating, Params};
    use crate::integrate::{Events, Integrator, Run, Spike, H0, STOPPED};
    use crate::two_gate_h::tests::khurana;
    use crate::two_gate_h::TwoGateH;
    use std::collections::HashMap;

    type Cell = (&'static str, fn() -> Params, Option<TwoGateH>, bool);

    /// The cells of the equations' tests: a name, the numbers, the two-gate
    /// h current if any, and whether every compartment has every channel.
    fn cells() -> [Cell; 5] {
        [
            ("the default cell", model_params, None, true),
            ("h of two gates", model_params, Some(khurana()), true),
            ("M in place of KLT", m_for_klt, None, false),
            ("lists that differ", model_params, None, false),
            ("both, lists that differ", m_for_klt, Some(khurana()), false),
        ]
    }

    /// States at the hard points: every voltage at a linoid's zero point,
    /// at an end of the files' range or at a midpoint, every gate shut,
    /// open or half open.
    fn hard(pair: &Pair) -> Vec<(Vec<f64>, Vec<f64>)> {
        let n = pair.multi.n();
        let mut out = Vec::new();
        for v in [-30.0, -60.0, -59.0, -80.4, -200.0, 100.0] {
            for gate in [0.0, 0.5, 1.0] {
                let x: Vec<f64> = (0..pair.multi.nstates())
                    .map(|i| if i < n { v } else { gate })
                    .collect();
                let y = pair.from.iter().map(|&k| x[k]).collect();
                out.push((x, y));
            }
        }
        out
    }

    /// The largest difference of the general cell's Jacobian from
    /// `MultiRhs`'s at one state, as a share of the largest value of its
    /// block there: a block is the entries of one kind of row (the
    /// voltages, or a gate of `MultiRhs`) by one kind of column.
    fn off_multi(pair: &Pair, t: f64, x: &[f64], y: &[f64]) -> f64 {
        let n = pair.multi.n();
        let kinds = pair.multi.nstates() / n;
        let (rows, cols) = pair.multi.pattern().unwrap();
        let mut values = vec![0.0; rows.len()];
        pair.multi.jacobian(t, x, &mut values);
        let mut top = vec![0.0f64; kinds * kinds];
        let mut want = HashMap::new();
        for ((&r, &c), &value) in rows.iter().zip(&cols).zip(&values) {
            let block = &mut top[r / n * kinds + c / n];
            *block = block.max(value.abs());
            want.insert((r, c), value);
        }
        let (rows, cols) = pair.general.pattern().unwrap();
        let mut got = vec![0.0; rows.len()];
        pair.general.jacobian(t, y, &mut got);
        let mut worst = 0.0f64;
        for ((&r, &c), &got) in rows.iter().zip(&cols).zip(&got) {
            let (r, c) = (pair.from[r], pair.from[c]);
            assert!(got.is_finite(), "({r}, {c})");
            let off = (got - want[&(r, c)]).abs();
            if off > 0.0 {
                worst = worst.max(off / top[r / n * kinds + c / n]);
            }
        }
        worst
    }

    #[test]
    fn the_jacobian_is_that_of_multi_rhs() {
        for (name, params, h, everywhere) in cells() {
            let pair = pair(params(), h, everywhere);
            let mut rng = Rng(617);
            let mut worst = 0.0f64;
            for _ in 0..500 {
                let (x, y) = states(&pair, &mut rng);
                worst = worst.max(off_multi(&pair, 4.9 + 1.2 * rng.next(), &x, &y));
            }
            let mut at_hard = 0.0f64;
            for (x, y) in hard(&pair) {
                at_hard = at_hard.max(off_multi(&pair, 5.1, &x, &y));
            }
            println!("{name}: {worst:e}, at the hard points {at_hard:e}");
            // `MultiRhs`'s slope of the M current's gate loses digits
            // beside its removable point (V = -30 mV): 0.0004 mV from it,
            // it is 2.5e-12 off a value of 60 digits, and the general
            // cell's is right to 16 digits. Another system's `expm1` can
            // be off by a few units more, 4e-12 each.
            let limit = if name.contains("M in") { 5e-11 } else { 1e-12 };
            assert!(worst.max(at_hard) <= limit, "{name}");
        }
    }

    #[test]
    fn the_jacobian_of_a_squared_gate_and_of_events_is_multi_rhs_s() {
        let squared = Params {
            gating: Gating {
                kht_power: 2.0,
                ..gating()
            },
            ..model_params()
        };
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
            let mut rng = Rng(617);
            let mut worst = 0.0f64;
            for _ in 0..500 {
                let (x, y) = states(pair, &mut rng);
                let t = 4.9 + 1.2 * rng.next();
                worst = worst.max(off_multi(pair, t, &x, &y));
                assert!(off_differences(&pair.general, t, &y) <= 1e-6, "{name}");
            }
            println!("{name}: {worst:e}");
            assert!(worst <= 1e-12, "{name}");
        }
    }

    /// The largest difference of the Jacobian from central differences of
    /// the equations at one state, as a share of the largest entry of its
    /// row: an entry is as uncertain as its row's derivative is large. An
    /// entry that the pattern does not have must be 0.
    fn off_differences(rhs: &GeneralRhs, t: f64, y: &[f64]) -> f64 {
        let ns = rhs.nstates();
        let (rows, cols) = rhs.pattern().unwrap();
        let mut values = vec![0.0; rows.len()];
        rhs.jacobian(t, y, &mut values);
        let mut top = vec![0.0f64; ns];
        let mut jac = HashMap::new();
        for ((&r, &c), &value) in rows.iter().zip(&cols).zip(&values) {
            top[r] = top[r].max(value.abs());
            jac.insert((r, c), value);
        }
        let (mut up, mut down) = (vec![0.0; ns], vec![0.0; ns]);
        let mut moved = y.to_vec();
        let mut worst = 0.0f64;
        for c in 0..ns {
            let step = 1e-6 * y[c].abs().max(1.0);
            moved[c] = y[c] + step;
            rhs.eval(t, &moved, &mut up);
            moved[c] = y[c] - step;
            rhs.eval(t, &moved, &mut down);
            moved[c] = y[c];
            for r in 0..ns {
                let fd = (up[r] - down[r]) / (2.0 * step);
                match jac.get(&(r, c)) {
                    Some(value) => worst = worst.max((fd - value).abs() / top[r]),
                    None => assert_eq!(fd, 0.0, "({r}, {c}) is not in the pattern"),
                }
            }
        }
        worst
    }

    #[test]
    fn the_jacobian_is_that_of_finite_differences() {
        for (name, params, h, everywhere) in cells() {
            let pair = pair(params(), h, everywhere);
            let mut rng = Rng(617);
            let mut worst = 0.0f64;
            for _ in 0..5 {
                let (_, y) = states(&pair, &mut rng);
                worst = worst.max(off_differences(&pair.general, 5.1, &y));
            }
            let mut at_hard = 0.0f64;
            for (_, y) in hard(&pair) {
                at_hard = at_hard.max(off_differences(&pair.general, 5.1, &y));
            }
            println!("{name}: {worst:e}, at the hard points {at_hard:e}");
            assert!(worst.max(at_hard) <= 1e-6, "{name}");
        }
    }

    #[test]
    fn the_pattern_is_column_major_with_each_entry_once() {
        for (name, params, h, everywhere) in cells() {
            let rhs = pair(params(), h, everywhere).general;
            let (rows, cols) = rhs.pattern().unwrap();
            let entries: Vec<_> = cols.iter().zip(&rows).collect();
            assert!(entries.windows(2).all(|w| w[0] < w[1]), "{name}");
            let (n, ns) = (rhs.n(), rhs.nstates());
            assert!(rows.iter().chain(&cols).all(|&i| i < ns), "{name}");
            // a chain: 3 n - 2 entries among the voltages, 3 per gate
            assert_eq!(rows.len(), 3 * n - 2 + 3 * (ns - n), "{name}");
        }
    }

    /// The numbers of msoaxon's 45-compartment cell, as Python hands them
    /// to `MultiRhs` (2.0.0rc2; from the record of #614's trial): the soma,
    /// two compartments of the initial segment, then 21 internodes and
    /// nodes. The constants of the gates are `model_params`'s.
    fn todays_params() -> Params {
        let by = |head: [f64; 3], internode: f64, node: f64| -> Vec<f64> {
            (0..45)
                .map(|i| match i {
                    0..=2 => head[i],
                    _ if i % 2 == 1 => internode,
                    _ => node,
                })
                .collect()
        };
        let mut g_ax = vec![6.7746423757609615e-09; 44];
        g_ax[..3].copy_from_slice(&[
            2.0736552867059933e-07,
            5.1479737731422824e-08,
            6.220353454107791e-09,
        ]);
        Params {
            g_na: by([0.2, 4.0, 4.0], 0.0, 4.0),
            g_kht: by([0.1, 0.0, 0.0], 0.0, 0.0),
            g_klt: by([1.55; 3], 0.0, 1.55),
            g_h: by([0.02; 3], 0.0, 0.0),
            g_lk: by([0.0005; 3], 0.0002, 0.05),
            vlk: vec![-68.0; 45],
            na_vhalf: vec![62.5; 45],
            cap: by([0.008; 3], 0.0001, 0.008),
            sa: by(
                [8750.0, 36.14115885672254, 20.734511513692635],
                207.34511513692635,
                2.0734511513692637,
            ),
            g_ax,
            ..model_params()
        }
    }

    /// Today's cell with an M current where its KLT current was.
    fn todays_m_for_klt() -> Params {
        let base = todays_params();
        Params {
            g_m: Some(base.g_klt.clone()),
            g_klt: vec![0.0; 45],
            ..base
        }
    }

    /// The tolerances and the step limit [ms] of msoaxon's own runs.
    const TOLS: (f64, f64, f64) = (1e-8, 1e-8, 2.0);
    /// A step of current into the soma from 5 to 15 ms, and the run's cuts.
    const EDGES: [f64; 4] = [0.0, 5.0, 15.0, 20.0];

    fn step(amp: f64) -> StimSpec {
        StimSpec {
            stim_type: "step".to_string(),
            start: 5.0,
            stop: 15.0,
            amp,
            ..StimSpec::default()
        }
    }

    /// Both cells with a step of `amp` [pA], and the state they rest in:
    /// `MultiRhs`'s after 3 s without input, which both start from.
    fn at_rest(cell: &Cell, amp: f64) -> (Pair, Vec<f64>) {
        let (_, params, h, everywhere) = *cell;
        let quiet = pair_with(params(), h, everywhere, &StimSpec::default());
        let n = quiet.multi.n();
        let start: Vec<f64> = (0..quiet.multi.nstates())
            .map(|i| if i < n { -68.0 } else { 0.5 })
            .collect();
        let mut it = Integrator::new(quiet.multi).unwrap();
        let (rtol, atol, _) = TOLS;
        let free = Events::default();
        let run = it.run(&start, 0.0, 3000.0, rtol, atol, 2.0, H0, &free);
        let run = run.unwrap();
        let rest = run.y[run.y.len() - start.len()..].to_vec();
        (pair_with(params(), h, everywhere, &step(amp)), rest)
    }

    /// The voltages of a run of [0, 20] ms every 0.01 ms, compartment by
    /// compartment. Between two rows it is the cubic through their
    /// voltages and slopes; `slopes` gives the derivatives of a state, and
    /// is asked at the middle time, as a step's current jumps at a cut.
    fn traces(run: &Run, n: usize, slopes: impl Fn(f64, &[f64], &mut [f64])) -> Vec<f64> {
        let ns = run.y.len() / run.t.len();
        let row = |i: usize| &run.y[i * ns..(i + 1) * ns];
        let (mut d0, mut d1) = (vec![0.0; ns], vec![0.0; ns]);
        let mut at = usize::MAX;
        let mut out = Vec::with_capacity(2001 * n);
        for step in 0..=2000 {
            let t = 0.01 * step as f64;
            let i = run.t.partition_point(|&s| s < t).clamp(1, run.t.len() - 1);
            let (t0, h) = (run.t[i - 1], run.t[i] - run.t[i - 1]);
            if i != at {
                slopes(t0 + 0.5 * h, row(i - 1), &mut d0);
                slopes(t0 + 0.5 * h, row(i), &mut d1);
                at = i;
            }
            let s = if h > 0.0 { (t - t0) / h } else { 1.0 };
            let (s2, s3) = (s * s, s * s * s);
            for k in 0..n {
                out.push(
                    (2.0 * s3 - 3.0 * s2 + 1.0) * row(i - 1)[k]
                        + (s3 - 2.0 * s2 + s) * h * d0[k]
                        + (3.0 * s2 - 2.0 * s3) * row(i)[k]
                        + (s3 - s2) * h * d1[k],
                );
            }
        }
        out
    }

    /// The largest difference of two sets of traces [mV].
    fn apart(a: &[f64], b: &[f64]) -> f64 {
        let off = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        off.fold(0.0, f64::max)
    }

    /// The traces of a run of [0, 20] ms from rest with `tol` as both
    /// tolerances, and its number of rows: of `MultiRhs`, or of the
    /// general cell.
    fn traced(pair: &Pair, rest: &[f64], tol: f64, general: bool) -> (Vec<f64>, usize) {
        let free = Events::default();
        let n = pair.multi.n();
        let run = if general {
            let y0: Vec<f64> = pair.from.iter().map(|&k| rest[k]).collect();
            let mut it = Integrator::new(pair.general.try_clone().unwrap()).unwrap();
            it.run_segments(&y0, &EDGES, tol, tol, TOLS.2, H0, &free)
        } else {
            let mut it = Integrator::new(pair.multi.clone()).unwrap();
            it.run_segments(rest, &EDGES, tol, tol, TOLS.2, H0, &free)
        };
        let run = run.unwrap();
        let traces = if general {
            traces(&run, n, |t, y, out| pair.general.eval(t, y, out))
        } else {
            traces(&run, n, |t, x, out| pair.multi.eval(t, x, out))
        };
        (traces, run.t.len())
    }

    fn todays_cells() -> [Cell; 5] {
        [
            ("today's cell, every gate", todays_params, None, true),
            ("today's cell, gates that exist", todays_params, None, false),
            ("h of two gates", todays_params, Some(khurana()), true),
            ("M in place of KLT", todays_m_for_klt, None, false),
            (
                "both, lists that differ",
                todays_m_for_klt,
                Some(khurana()),
                false,
            ),
        ]
    }

    #[test]
    fn a_full_run_is_that_of_multi_rhs() {
        for cell in todays_cells() {
            // [pA]: below the threshold of every cell, and above it
            for amp in [2000.0, 8000.0] {
                let (pair, rest) = at_rest(&cell, amp);
                let (want, rows) = traced(&pair, &rest, TOLS.0, false);
                let (got, rows_got) = traced(&pair, &rest, TOLS.0, true);
                let (exact, _) = traced(&pair, &rest, 1e-11, false);
                let top = want.iter().fold(f64::MIN, |top, &v| top.max(v));
                let (off, own) = (apart(&got, &want), apart(&want, &exact));
                let from_exact = apart(&got, &exact);
                println!(
                    "{}, {amp} pA: highest voltage {top:.1} mV; {rows} and \
                     {rows_got} rows; the traces are {off:.1e} mV apart; from a \
                     run at 1e-11, MultiRhs is {own:.1e} mV and the general \
                     cell {from_exact:.1e} mV",
                    cell.0
                );
                assert_eq!(top > 0.0, amp > 5000.0, "{} {amp}", cell.0);
                // the tolerance explains it: the general cell is as near
                // to the exact run as `MultiRhs` is
                assert!(from_exact <= 2.0 * own, "{} {amp}", cell.0);
            }
        }
    }

    #[test]
    fn the_threshold_search_finds_multi_rhs_s_threshold() {
        let cell = todays_cells()[1];
        let (pair, rest) = at_rest(&cell, 0.0);
        let y0: Vec<f64> = pair.from.iter().map(|&k| rest[k]).collect();
        let events = Events {
            spike: Some(Spike {
                axon_col: 2,
                factor: 30.0,
                base: None,
            }),
            settled: None,
        };
        let search = (15000.0, 1.0);
        let mut multi = Integrator::new(pair.multi).unwrap();
        let mut general = Integrator::new(pair.general).unwrap();
        let want = multi.halving(&rest, &EDGES[1..], TOLS, &events, search);
        let got = general.halving(&y0, &EDGES[1..], TOLS, &events, search);
        println!("thresholds: {want:?} and {got:?} pA");
        assert_eq!(got, want);
        assert!(want.is_ok_and(|amp| amp > 3000.0 && amp < 5000.0));
    }

    #[test]
    fn stops_and_errors_are_those_of_multi_rhs_and_never_a_panic() {
        let (pair, rest) = at_rest(&todays_cells()[1], 8000.0);
        let y0: Vec<f64> = pair.from.iter().map(|&k| rest[k]).collect();
        let (n, ns) = (pair.general.n(), pair.general.nstates());
        let free = Events::default();
        let mut multi = Integrator::new(pair.multi.clone()).unwrap();
        let mut general = Integrator::new(pair.general.try_clone().unwrap()).unwrap();
        // the caller's stop, before the first step
        let mut stopped = Integrator::new(pair.general).unwrap().with_stop(|| true);
        let run = stopped.run_segments(&y0, &EDGES, 1e-8, 1e-8, 2.0, H0, &free);
        assert_eq!(run, Err((0.0, 5.0, CoreError::Other(STOPPED.into()))));
        // a state of the wrong length
        let short = general.run(&y0[1..], 0.0, 5.0, 1e-8, 1e-8, 2.0, H0, &free);
        let text = format!("y0 has {} entries, expected {ns}", ns - 1);
        assert_eq!(short, Err(CoreError::Other(text)));
        // an event on a column that is no voltage, an end before the
        // start: the texts of MultiRhs
        let gate = Events {
            spike: Some(Spike {
                axon_col: n,
                factor: 30.0,
                base: None,
            }),
            settled: None,
        };
        for (events, t1) in [(&gate, 5.0), (&free, -1.0)] {
            let want = multi.run(&rest, 0.0, t1, 1e-8, 1e-8, 2.0, H0, events);
            let got = general.run(&y0, 0.0, t1, 1e-8, 1e-8, 2.0, H0, events);
            assert!(want.is_err(), "{t1}");
            assert_eq!(got, want, "{t1}");
        }
        // a segment too short for the solver to step ends on its edge
        let edges = [5.0, 5.0 + 30.0 * f64::EPSILON * 5.0, 5.5];
        let want = multi.run_segments(&rest, &edges, 1e-8, 1e-8, 2.0, H0, &free);
        let got = general.run_segments(&y0, &edges, 1e-8, 1e-8, 2.0, H0, &free);
        let (want, got) = (want.unwrap(), got.unwrap());
        assert_eq!(got.t[..2], edges[..2]);
        assert_eq!(got.t[..2], want.t[..2]);
        assert_eq!(got.t.last(), Some(&5.5));
        // a state that is no number, and one far out of range: an error or
        // a run, as for MultiRhs, and no panic
        for bad in [f64::NAN, f64::INFINITY, 1e300] {
            let (mut x, mut y) = (rest.clone(), y0.clone());
            (x[0], y[0]) = (bad, bad);
            let want = multi.run(&x, 0.0, 5.0, 1e-8, 1e-8, 2.0, H0, &free);
            let got = general.run(&y, 0.0, 5.0, 1e-8, 1e-8, 2.0, H0, &free);
            assert_eq!(got.is_err(), want.is_err(), "{bad}");
            if let (Err(got), Err(want)) = (got, want) {
                let solver = |e: &CoreError| matches!(e, CoreError::Solver(_));
                assert_eq!(solver(&got), solver(&want), "{bad}: {got} and {want}");
            }
        }
        // what a stimulus cannot do is an error, in MultiRhs's words
        let mut rhs = pair_with(todays_params(), None, false, &spec()).general;
        assert!(Model::set_amp(&mut rhs, 50.0).is_ok());
        assert!(Model::set_pair(&mut rhs, 5.0, 5.4).is_ok());
        let text = |e: Result<(), CoreError>| e.unwrap_err().into_message();
        assert_eq!(text(rhs.hold_events(1)), "only Events can hold events");
        let table = EventTable::default();
        assert_eq!(
            text(rhs.set_events(&table)),
            "this stimulus is not \"Events\""
        );
        let none = StimSpec::default();
        let mut quiet = pair_with(todays_params(), None, false, &none).general;
        assert!(Model::set_amp(&mut quiet, 1.0).is_err());
    }

    /// The time of a whole run against `MultiRhs`'s, taking turns for a
    /// minute: today's cell from rest, a step of 8000 pA, with a spike.
    ///
    /// ```text
    /// cargo test --release -p msoaxon-engine timing_of_a_run -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "a timing of one minute: run it alone, with --release"]
    fn timing_of_a_run_against_multi_rhs() {
        use std::time::{Duration, Instant};
        let (rtol, atol, max_step) = TOLS;
        let free = Events::default();
        let mut ratios = [Vec::new(), Vec::new()];
        let mut hard = Vec::new();
        let cells = todays_cells();
        let (pair, rest) = at_rest(&cells[0], 8000.0);
        let (fewer, _) = at_rest(&cells[1], 8000.0);
        let starts = [&pair, &fewer].map(|p| p.from.iter().map(|&k| rest[k]).collect::<Vec<_>>());
        let mut multi = Integrator::new(pair.multi).unwrap();
        let mut data = [pair.general, fewer.general].map(|rhs| Integrator::new(rhs).unwrap());
        let end = Instant::now() + Duration::from_secs(60);
        while Instant::now() < end {
            let start = Instant::now();
            for _ in 0..5 {
                let run = multi.run_segments(&rest, &EDGES, rtol, atol, max_step, H0, &free);
                std::hint::black_box(run.unwrap());
            }
            let base = start.elapsed().as_secs_f64() / 5.0;
            hard.push(base);
            for ((it, y0), ratios) in data.iter_mut().zip(&starts).zip(&mut ratios) {
                let start = Instant::now();
                for _ in 0..5 {
                    let run = it.run_segments(y0, &EDGES, rtol, atol, max_step, H0, &free);
                    std::hint::black_box(run.unwrap());
                }
                ratios.push(start.elapsed().as_secs_f64() / 5.0 / base);
            }
        }
        let quartiles = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            [v[v.len() / 4], v[v.len() / 2], v[3 * v.len() / 4]]
        };
        let [_, median, _] = quartiles(&mut hard);
        println!(
            "{} rounds; MultiRhs {:.2} ms a run",
            hard.len(),
            1e3 * median
        );
        for (name, ratios) in ["every gate", "gates that exist"].iter().zip(&mut ratios) {
            let [low, median, high] = quartiles(ratios).map(|r| 100.0 * (r - 1.0));
            println!("general cell, {name}: {median:+.1}% [{low:+.1}, {high:+.1}]");
        }
    }
}
