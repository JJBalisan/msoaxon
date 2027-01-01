//! The BDF integrator: diffsol 0.18 over [`MultiRhs`]
//! or [`TwoCptRhs`] (any [`Model`]).
//!
//! Plain Rust, no pyo3. [`Integrator`] is built once per right-hand side
//! (the Jacobian pattern, where its analytic values go, and the diffsol
//! problem) and [`Integrator::run`] then solves one segment of
//! `_solve.integrate`: from a fresh
//! state at the segment start, every accepted step recorded, stopped by the
//! two terminal events of `_solve` (`spike_event`, `settled_event`).
//!
//! The pattern is `core::tree_jac_sparsity` of the run's own morphology
//! (every stimulus couples a compartment only to itself), handed to diffsol
//! through a hand-written `OdeEquations` (diffsol's builder can only detect
//! one, by NaN probes); the Jacobian is filled analytically
//! ([`MultiRhs::jacobian`]; `Jv` products stay forward differences), and
//! the Newton matrix I - cJ is solved directly on that pattern's structure
//! ([`TreeLu`]), with faer's sparse LU as the fall-back. The
//! two-compartment model (11 states, [`crate::two::jac_sparsity`]) has its
//! analytic Jacobian too and goes to faer's sparse LU directly.
//! `max_step` is not a diffsol option: it is emulated by narrowing the
//! controller's growth bounds before every step, so that no step is
//! proposed past it, with a stop-time hop as the fallback when a step
//! still would be longer. diffsol's limit on Newton failures counts over a
//! whole solve; here it is per step.
//!
//! <https://github.com/JJBalisan/msoaxon/tree/v2.0.0rc1/prototype/diffsol-probe>
//! is the design record (why diffsol, the pitfalls, the costs); this file is
//! the source of truth.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use diffsol::error::OdeSolverError;
use diffsol::matrix::sparsity::MatrixSparsity;
use diffsol::{
    BdfState, ConstantOp, Context, DiffsolError, FaerContext, FaerSparseLU, FaerSparseMat, FaerVec,
    LaError, Matrix, MatrixCommon, NonLinearOp, NonLinearOpJacobian, OdeBuilder, OdeEquations,
    OdeEquationsRef, OdeSolverMethod, OdeSolverProblem, OdeSolverState, OdeSolverStopReason, Op,
    ParameterisedOp, UnitCallable, Vector, VectorIndex,
};
use diffsol_la::{LinearOp, LinearSolver as LaLinearSolver};

use crate::consts::{SETTLED_BELOW, SETTLED_FRACTION, SPIKE_TEST_FRACTION};
use crate::core::{CoreError, EventTable, MultiRhs, StepBound};
use crate::searches::{self, SearchError};
use crate::segments;
use crate::two::TwoCptRhs;

type M = FaerSparseMat<f64>;
type V = FaerVec<f64>;
type C = FaerContext;

/// A right-hand side the integrator can solve: its values, its analytic
/// Jacobian on a fixed pattern, and the linear solver for its Newton matrix.
pub trait Model: Clone + Send + 'static {
    /// The solver of the Newton matrix I - cJ.
    type Ls: LaLinearSolver<M>;
    /// A copy, or `no_memory`'s error where `clone` would end the process
    /// (#435): a search keeps one to put the stimulus back.
    fn try_clone(&self) -> Result<Self, CoreError> {
        Ok(self.clone())
    }
    /// The number of states.
    fn nstates(&self) -> usize;
    /// The number of voltages, the leading states: every one must fall
    /// for the settled event.
    fn nv(&self) -> usize;
    /// Writes dx/dt at (t, x) into `out`.
    fn eval(&self, t: f64, x: &[f64], out: &mut [f64]);
    /// `eval` for a caller that is not the solver, or `no_memory`'s error
    /// where its work space does not fit (#435). `eval` itself, for a model
    /// that needs none.
    fn try_eval(&self, t: f64, x: &[f64], out: &mut [f64]) -> Result<(), CoreError> {
        self.eval(t, x, out);
        Ok(())
    }
    /// Writes the leading [`nv`](Self::nv) entries of `eval`, the
    /// voltages' rates, into `dv`.
    fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]);
    /// Writes the Jacobian's values at (t, x), in [`pattern`](Self::pattern)
    /// order.
    fn jacobian(&self, t: f64, x: &[f64], out: &mut [f64]);
    /// The Jacobian pattern (rows, cols), column-major, each entry once.
    fn pattern(&self) -> Result<(Vec<usize>, Vec<usize>), CoreError>;
    /// Sets the stimulus amplitude, the run's `I`.
    fn set_amp(&mut self, amp: f64) -> Result<(), CoreError>;
    /// Sets an EPSG pair's onsets, the run's `start` and `stop`.
    fn set_pair(&mut self, start: f64, stop: f64) -> Result<(), CoreError>;
    /// Holds an event list's first `n` peaks under `set_amp`.
    fn hold_events(&mut self, n: usize) -> Result<(), CoreError>;
    /// Sets an "Events" run's event table.
    fn set_events(&mut self, table: &EventTable) -> Result<(), CoreError>;
    /// The bounds the stimulus puts on the steps of the segment [t0, t1]
    /// (deep review B1); none by default.
    fn step_bound(&self, _t0: f64, _t1: f64) -> StepBound {
        StepBound::NONE
    }
}

impl Model for MultiRhs {
    type Ls = TreeLu;
    fn nstates(&self) -> usize {
        MultiRhs::nstates(self)
    }
    fn nv(&self) -> usize {
        self.n()
    }
    fn eval(&self, t: f64, x: &[f64], out: &mut [f64]) {
        MultiRhs::eval(self, t, x, out);
    }
    fn try_eval(&self, t: f64, x: &[f64], out: &mut [f64]) -> Result<(), CoreError> {
        MultiRhs::try_eval(self, t, x, out)
    }
    fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]) {
        MultiRhs::eval_v(self, t, x, dv);
    }
    fn jacobian(&self, t: f64, x: &[f64], out: &mut [f64]) {
        MultiRhs::jacobian(self, t, x, out);
    }
    fn pattern(&self) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
        MultiRhs::pattern(self)
    }
    fn try_clone(&self) -> Result<Self, CoreError> {
        MultiRhs::try_clone(self)
    }
    fn set_amp(&mut self, amp: f64) -> Result<(), CoreError> {
        MultiRhs::set_amp(self, amp)
    }
    fn set_pair(&mut self, start: f64, stop: f64) -> Result<(), CoreError> {
        MultiRhs::set_pair(self, start, stop)
    }
    fn hold_events(&mut self, n: usize) -> Result<(), CoreError> {
        MultiRhs::hold_events(self, n)
    }
    fn set_events(&mut self, table: &EventTable) -> Result<(), CoreError> {
        MultiRhs::set_events(self, table)
    }
    fn step_bound(&self, t0: f64, t1: f64) -> StepBound {
        MultiRhs::step_bound(self, t0, t1)
    }
}

/// 11 states: faer's LU is cheap, and the tree solver's shape (six gates
/// per compartment) is not this model's.
impl Model for TwoCptRhs {
    type Ls = FaerSparseLU<f64>;
    fn nstates(&self) -> usize {
        TwoCptRhs::nstates(self)
    }
    fn nv(&self) -> usize {
        2
    }
    fn eval(&self, t: f64, x: &[f64], out: &mut [f64]) {
        TwoCptRhs::eval(self, t, x, out);
    }
    fn eval_v(&self, t: f64, x: &[f64], dv: &mut [f64]) {
        TwoCptRhs::eval_v(self, t, x, dv);
    }
    fn jacobian(&self, t: f64, x: &[f64], out: &mut [f64]) {
        TwoCptRhs::jacobian(self, t, x, out);
    }
    fn pattern(&self) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
        let (rows, cols) = TwoCptRhs::pattern(self);
        Ok((rows.to_vec(), cols.to_vec()))
    }
    fn try_clone(&self) -> Result<Self, CoreError> {
        TwoCptRhs::try_clone(self)
    }
    fn set_amp(&mut self, amp: f64) -> Result<(), CoreError> {
        TwoCptRhs::set_amp(self, amp)
    }
    fn set_pair(&mut self, start: f64, stop: f64) -> Result<(), CoreError> {
        TwoCptRhs::set_pair(self, start, stop)
    }
    fn hold_events(&mut self, n: usize) -> Result<(), CoreError> {
        TwoCptRhs::hold_events(self, n)
    }
    fn set_events(&mut self, table: &EventTable) -> Result<(), CoreError> {
        TwoCptRhs::set_events(self, table)
    }
    fn step_bound(&self, t0: f64, t1: f64) -> StepBound {
        TwoCptRhs::step_bound(self, t0, t1)
    }
}

/// What every segment hands diffsol as its initial step [ms]. Its size
/// has no effect: diffsol's `set_step_size` reads only its sign (positive:
/// forwards) and chooses the first step by its own heuristic (#439; see
/// also #110).
pub const H0: f64 = 1e-6;

/// `_solve.spike_event`: stop when x[axon_col] - x[0] rises to `factor`;
/// with a `base`, when x[axon_col] - base does (a fixed reference, #621).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spike {
    pub axon_col: usize,
    pub factor: f64,
    /// The voltage that the rise is measured from; None: the soma's, x[0].
    pub base: Option<f64>,
}

impl Spike {
    /// The rise that the criterion is compared with: x[axon_col] less the
    /// soma's voltage, or less `base`.
    /// Whether `peak`, the largest rise of a stretch with no input, means
    /// a spike: only with a base, where it reached the factor.
    pub fn drifted(&self, peak: f64) -> bool {
        self.base.is_some() && peak >= self.factor
    }

    fn rise(&self, x: &[f64]) -> f64 {
        x[self.axon_col] - self.base.unwrap_or(x[0])
    }

    /// The event function: the rise - factor.
    fn margin(&self, x: &[f64]) -> f64 {
        self.rise(x) - self.factor
    }
}

/// `_solve.settled_event`: stop at the first time after `t_off` when
/// x[axon_col] - x[0] is below `threshold` (factor * SETTLED_FRACTION, which
/// Python computes), every dV/dt is negative, and the axon's is not above the
/// soma's: axon - soma does not grow (#279). Every voltage must also be below
/// `below` (`SETTLED_BELOW` [mV], #293). A heuristic for "no spike will
/// follow", not a proof. `axon_col` is a voltage: below the model's `nv()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settled {
    pub t_off: f64,
    pub axon_col: usize,
    pub threshold: f64,
    pub below: f64,
}

impl Settled {
    /// The searches' settled stop, with the cutoff at `SETTLED_BELOW`.
    pub fn new(t_off: f64, axon_col: usize, threshold: f64) -> Self {
        Self {
            t_off,
            axon_col,
            threshold,
            below: SETTLED_BELOW,
        }
    }
}

/// The terminal events of one segment; both stop the run on a rising
/// crossing, as `direction = 1` does in solve_ivp.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Events {
    pub spike: Option<Spike>,
    pub settled: Option<Settled>,
}

impl Events {
    /// Rejects an event on a column that is not one of the `nv` voltages.
    pub fn check(&self, nv: usize) -> Result<(), CoreError> {
        let cols = [
            self.spike.map(|s| s.axon_col),
            self.settled.map(|s| s.axon_col),
        ];
        match cols.into_iter().flatten().find(|&col| col >= nv) {
            Some(col) => Err(CoreError::Other(format!(
                "axon_col={col} is not in 0..{nv}"
            ))),
            None => Ok(()),
        }
    }
}

/// One segment's output.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// The segment start, every accepted step, then t1 (or the event time).
    pub t: Vec<f64>,
    /// The states at `t`, row-major (`t.len()` rows of `n` entries).
    pub y: Vec<f64>,
    /// Whether an event ended the segment.
    pub stopped: bool,
}

impl Run {
    /// `_solve.spike_decision` on this run's rows (`n` states): (spiked,
    /// peak), spiked when the run ended before `t_end` with axon - soma
    /// above `SPIKE_TEST_FRACTION * factor` (`spikes()`'s test, between a
    /// spike stop at factor and a settled stop at or below half of it),
    /// peak the largest axon - soma, NaN if any is (numpy's max).
    pub fn decision(&self, n: usize, spike: &Spike, t_end: f64) -> (bool, f64) {
        let margin = |row: &[f64]| spike.rise(row);
        let peak = self
            .y
            .chunks_exact(n)
            .map(margin)
            .fold(f64::NEG_INFINITY, nan_max);
        let last = margin(&self.y[self.y.len() - n..]);
        let t_last = self.t[self.t.len() - 1];
        let spiked = t_last < t_end && last > SPIKE_TEST_FRACTION * spike.factor;
        (spiked, peak)
    }

    /// Whether this run, a stretch with no input, rose to the criterion of
    /// a spike with a base: such a cell drifts above it from its start
    /// voltage, and a run with the spike event stops there. Never for the
    /// papers' rule (no base), whose deciding runs do not look at the
    /// stretch before the input.
    pub fn drifts(&self, n: usize, spike: &Spike) -> bool {
        spike.drifted(self.decision(n, spike, f64::INFINITY).1)
    }
}

/// numpy's max of two: NaN if either is.
pub fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// A failed run: the failing segment's bounds and the error.
pub type RunError = (f64, f64, CoreError);

/// A search's failed run: the amplitude it was made at, and its error.
pub type ProbeError = (f64, RunError);

/// The error of a run that its caller stopped ([`Integrator::with_stop`]).
pub const STOPPED: &str = "stopped by the caller";

/// How the error of a run that `max_step` lets make no step starts; the time
/// [ms] follows.
pub const TOO_SHORT: &str = "max_step is too short to step at ";

/// How the error of a run whose trajectory does not fit in memory begins
/// ([`no_memory`]).
pub const NO_MEMORY: &str = "Unable to allocate";

/// The error for an array of `n` floats that does not fit, as numpy words it.
pub fn no_memory(n: usize) -> CoreError {
    let mib = n as f64 * 8.0 / f64::from(1 << 20);
    CoreError::Other(format!(
        "{NO_MEMORY} {mib:.3} MiB for an array of {n} floats"
    ))
}

/// An empty `Vec` with room for `n` entries, or `no_memory`'s text where
/// `Vec::with_capacity` would end the process or panic (#435).
pub fn room<T>(n: usize) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| no_memory(n).into_message())?;
    Ok(v)
}

/// `v.push(x)`, or `no_memory`'s text where growing `v` would end the
/// process. It grows as `push` does, so it asks for no more than `push`.
pub fn put<T>(v: &mut Vec<T>, x: T) -> Result<(), String> {
    if v.len() == v.capacity() {
        v.try_reserve(1)
            .map_err(|_| no_memory(v.len() + 1).into_message())?;
    }
    v.push(x);
    Ok(())
}

/// `items.collect()` into a `Vec` with room for `n` asked for first (their
/// number when it is known, 0 when only some of many are kept), or
/// `no_memory`'s text where `collect` would end the process.
pub fn gather<T>(n: usize, items: impl Iterator<Item = T>) -> Result<Vec<T>, String> {
    let mut v = room(n)?;
    for x in items {
        put(&mut v, x)?;
    }
    Ok(v)
}

/// Appends `more` to `v`, which grows as `extend_from_slice` lets it, but with
/// an error where that would abort the process.
fn append(v: &mut Vec<f64>, more: &[f64]) -> Result<(), CoreError> {
    v.try_reserve(more.len())
        .map_err(|_| no_memory(v.len().saturating_add(more.len())))?;
    v.extend_from_slice(more);
    Ok(())
}

fn err(e: impl Into<DiffsolError>) -> CoreError {
    CoreError::Solver(format!("diffsol: {}", e.into()))
}

/// Sets `solver`'s stop time. False if diffsol cannot step to it: it is
/// within 100 EPSILON (|t| + |h|) of the current time (`handle_tstop`),
/// 1e-13 ms at t = 5. Asking diffsol, not repeating that test, keeps the
/// two from disagreeing.
fn arm<'a, R: Model>(
    solver: &mut impl OdeSolverMethod<'a, Eqn<R>>,
    stop: f64,
) -> Result<bool, CoreError> {
    match solver.set_stop_time(stop) {
        Ok(()) => Ok(true),
        Err(DiffsolError::OdeSolverError(OdeSolverError::StopTimeAtCurrentTime)) => Ok(false),
        Err(e) => Err(err(e)),
    }
}

/// Where root function `idx`, below zero at `t0`, rises in the step from
/// there that `solver` has just taken; None if it is below zero at the
/// step's end. solve_ivp's test and bracket: the two ends of the step.
/// Bisection, since the settled function only takes the values -1 and 1;
/// the time returned is on the upper side, where the event holds.
fn rise_in_step<'a, R: Model>(
    solver: &impl OdeSolverMethod<'a, Eqn<R>>,
    eqn: &Eqn<R>,
    idx: usize,
    t0: f64,
) -> Result<Option<f64>, CoreError> {
    let mut g = V::zeros(2, eqn.ctx);
    let mut has_risen = |y: &V, t: f64| {
        Root(eqn).call_inplace(y, t, &mut g);
        g.get_index(idx) >= 0.0
    };
    let (mut lo, mut hi) = (t0, solver.state().t);
    if !has_risen(solver.state().y, hi) {
        return Ok(None);
    }
    // brentq's tolerance in solve_ivp
    while hi - lo > 4.0 * f64::EPSILON * (1.0 + hi.abs()) {
        let mid = f64::midpoint(lo, hi);
        if has_risen(&solver.interpolate(mid).map_err(err)?, mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(Some(hi))
}

/// The equations diffsol solves: the right-hand side, its pattern, and the
/// events of the current run.
struct Eqn<R: Model> {
    rhs: R,
    events: Events,
    nstates: usize,
    y0: V,
    sparsity: <M as Matrix>::Sparsity,
    /// Where each value of [`MultiRhs::jacobian`] (in `tree_jac_sparsity`
    /// order) goes among a pattern matrix's values, and 0..nnz to read
    /// them in order: diffsol's own colouring writes its values this way.
    jac_dst: <V as Vector>::Index,
    jac_src: <V as Vector>::Index,
    /// The Jacobian's values, nnz long.
    jac: RefCell<V>,
    ctx: C,
    /// Two state-sized buffers for `jv` and `roots`, so neither allocates.
    scratch: RefCell<[Vec<f64>; 2]>,
}

impl<R: Model> Eqn<R> {
    /// `J v` by one forward difference on two `eval` calls, with the step
    /// 1e-7 (1 + max |x|) of the diffsol prototypes (issue #28).
    fn jv(&self, x: &[f64], t: f64, v: &[f64], y: &mut [f64]) {
        let h = 1e-7 * (1.0 + x.iter().fold(0.0_f64, |a, b| a.max(b.abs())));
        let [xp, f0] = &mut *self.scratch.borrow_mut();
        for ((p, a), b) in xp.iter_mut().zip(x).zip(v) {
            *p = a + h * b;
        }
        self.rhs.eval(t, x, f0);
        self.rhs.eval(t, xp, y);
        for (a, b) in y.iter_mut().zip(f0.iter()) {
            *a = (*a - b) / h;
        }
    }

    /// Ends `out` at t1, too soon after its last row for diffsol to step
    /// ([`arm`]), by one Euler step with the rates at t1, where an implicit
    /// step takes them (a stimulus that switches on at the start is on).
    /// Over such a step its error, ~dt^2, is below the state's rounding.
    ///
    /// A rising crossing inside the step stops the run, as in
    /// [`Integrator::run`]: the spike's at its root, which is exact since
    /// the step is linear, the settled one's at t1.
    fn short_step(&self, out: &mut Run, t1: f64) -> Result<(), CoreError> {
        let t0 = out.t[out.t.len() - 1];
        // this run's own vectors, each asked for with a check (#435)
        let n = self.nstates;
        let held = |v: Result<Vec<f64>, String>| v.map_err(CoreError::Other);
        let y0 = held(gather(n, out.y[out.y.len() - n..].iter().copied()))?;
        let mut dy = held(room(n))?;
        dy.resize(n, 0.0);
        self.rhs.eval(t1, &y0, &mut dy);
        let at = |dt: f64| y0.iter().zip(&dy).map(move |(y, d)| y + dt * d);
        let (mut t, mut y) = (t1, held(gather(n, at(t1 - t0)))?);
        if self.starts_on_spike(&y0, &y) {
            out.stopped = true;
            return Ok(());
        }
        let (mut g0, mut g1) = ([0.0; 2], [0.0; 2]);
        self.roots(&y0, t0, &mut g0);
        self.roots(&y, t1, &mut g1);
        let rises = |i: usize| g0[i] < 0.0 && g1[i] >= 0.0;
        if rises(0) {
            let dt = (t1 - t0) * (g0[0] / (g0[0] - g1[0]));
            // the output times stay strictly increasing
            t = (t0 + dt).clamp(t0.next_up(), t1);
            y = held(gather(n, at(dt)))?;
        }
        out.stopped = rises(0) || rises(1);
        append(&mut out.t, &[t])?;
        append(&mut out.y, &y)
    }

    /// Whether a step from x0 to x1 starts exactly on the spike criterion
    /// and does not end below it. solve_ivp's rising event is g <= 0 at the
    /// start and g >= 0 at the end, so it fires there, with its root at the
    /// start. diffsol finds a change of sign or a 0 at the end of the step,
    /// not a 0 at its start. (The settled event is never 0.)
    fn starts_on_spike(&self, x0: &[f64], x1: &[f64]) -> bool {
        let on = |s: Spike| s.margin(x0) == 0.0 && s.margin(x1) >= 0.0;
        self.events.spike.is_some_and(on)
    }

    /// The two root functions: g[0] the spike's, g[1] the settled one's,
    /// -1 when that event is off (as `settled_event` returns until it fires).
    fn roots(&self, x: &[f64], t: f64, g: &mut [f64]) {
        g[0] = match self.events.spike {
            Some(s) => s.margin(x),
            None => -1.0,
        };
        g[1] = -1.0;
        if let Some(s) = self.events.settled {
            let nv = self.rhs.nv();
            let low = || x[..nv].iter().all(|v| *v < s.below);
            if t >= s.t_off && x[s.axon_col] - x[0] < s.threshold && low() {
                let [dx, _] = &mut *self.scratch.borrow_mut();
                let dv = &mut dx[..nv];
                self.rhs.eval_v(t, x, dv);
                if dv[s.axon_col] <= dv[0] && dv.iter().all(|d| *d < 0.0) {
                    g[1] = 1.0;
                }
            }
        }
    }
}

/// The right-hand side operator.
struct Rhs<'a, R: Model>(&'a Eqn<R>);
/// The initial-state operator (unused: every segment sets its own state).
struct Init<'a, R: Model>(&'a Eqn<R>);
/// The two root functions.
struct Root<'a, R: Model>(&'a Eqn<R>);

macro_rules! impl_op {
    ($ty:ident, $e:ident => $nout:expr) => {
        impl<R: Model> Op for $ty<'_, R> {
            type T = f64;
            type V = V;
            type M = M;
            type C = C;
            fn context(&self) -> &C {
                &self.0.ctx
            }
            fn nstates(&self) -> usize {
                self.0.nstates
            }
            fn nout(&self) -> usize {
                let $e = self.0;
                $nout
            }
            fn nparams(&self) -> usize {
                0
            }
        }
    };
}

impl_op!(Rhs, e => e.nstates);
impl_op!(Init, e => e.nstates);
impl_op!(Root, _e => 2);

impl<R: Model> NonLinearOp for Rhs<'_, R> {
    fn call_inplace(&self, x: &V, t: f64, y: &mut V) {
        let rhs = &self.0.rhs;
        y.for_each_batch_host([x], |y, [x], _| rhs.eval(t, x, y));
    }
}

impl<R: Model> NonLinearOpJacobian for Rhs<'_, R> {
    fn jac_mul_inplace(&self, x: &V, t: f64, v: &V, y: &mut V) {
        let e = self.0;
        y.for_each_batch_host([x, v], |y, [x, v], _| e.jv(x, t, v, y));
    }
    /// The analytic Jacobian; `y` has the pattern of `jacobian_sparsity`
    /// (diffsol builds the matrix it hands in from it).
    fn jacobian_inplace(&self, x: &V, t: f64, y: &mut M) {
        let e = self.0;
        let mut vals = e.jac.borrow_mut();
        vals.for_each_batch_host([x], |out, [x], _| e.rhs.jacobian(t, x, out));
        y.set_data_with_indices(&e.jac_dst, &e.jac_src, &vals);
    }
    fn jacobian_sparsity(&self) -> Option<<M as Matrix>::Sparsity> {
        Some(self.0.sparsity.clone())
    }
}

impl<R: Model> ConstantOp for Init<'_, R> {
    fn call_inplace(&self, _t: f64, y: &mut V) {
        y.copy_from(&self.0.y0);
    }
}

impl<R: Model> NonLinearOp for Root<'_, R> {
    fn call_inplace(&self, x: &V, t: f64, y: &mut V) {
        let e = self.0;
        y.for_each_batch_host([x], |g, [x], _| e.roots(x, t, g));
    }
}

impl<R: Model> Op for Eqn<R> {
    type T = f64;
    type V = V;
    type M = M;
    type C = C;
    fn context(&self) -> &C {
        &self.ctx
    }
    fn nstates(&self) -> usize {
        self.nstates
    }
    fn nout(&self) -> usize {
        self.nstates
    }
    fn nparams(&self) -> usize {
        0
    }
}

impl<'a, R: Model> OdeEquationsRef<'a> for Eqn<R> {
    type Rhs = Rhs<'a, R>;
    type Init = Init<'a, R>;
    type Root = Root<'a, R>;
    type Mass = ParameterisedOp<'a, UnitCallable<M>>;
    type Out = ParameterisedOp<'a, UnitCallable<M>>;
    type Reset = ParameterisedOp<'a, UnitCallable<M>>;
}

impl<R: Model> OdeEquations for Eqn<R> {
    fn rhs(&self) -> Rhs<'_, R> {
        Rhs(self)
    }
    fn mass(&self) -> Option<ParameterisedOp<'_, UnitCallable<M>>> {
        None
    }
    fn root(&self) -> Option<Root<'_, R>> {
        // no root function at all when no event is asked for
        (self.events != Events::default()).then_some(Root(self))
    }
    fn init(&self) -> Init<'_, R> {
        Init(self)
    }
    fn set_params(&mut self, _p: &V) {}
    fn get_params(&self, _p: &mut V) {}
}

/// No parent: a root of the V tree.
const ROOT: usize = usize::MAX;

/// The smallest tree pivot [`TreeLu`] takes, as a fraction of the V
/// diagonal entry it came from; a smaller one hands that linearisation to
/// faer.
///
/// The tree is eliminated without pivoting, and an elimination with pivot
/// p multiplies the entries it updates by at most |a / p|. Here the V
/// diagonal of I - cJ is 1 + c * (conductances + axial) / C, never below
/// the sum of its off-diagonals, so a pivot down to 1e-3 of it bounds that
/// growth near 1e3: at most 3 of 16 digits lost in a Newton correction
/// that only needs a few. A pivot gets that small only where the Na
/// current's own feedback (eliminated from the gates into the V diagonal)
/// nearly cancels it, on a long step through an upstroke; there faer's
/// partial pivoting is the better solve.
const PIVOT_FLOOR: f64 = 1e-3;

/// Linearisations [`TreeLu`] has handed to faer, over the process.
static FALLBACKS: AtomicUsize = AtomicUsize::new(0);

/// The number of linearisations solved by faer's LU rather than the tree
/// elimination since the process started (0 on every model `core.rs`
/// builds; a log line per fallback goes to stderr when
/// `MSOAXON_NATIVE_LOG_FALLBACK` is set).
pub fn tree_lu_fallbacks() -> usize {
    FALLBACKS.load(Ordering::Relaxed)
}

/// The structure of I - cJ read off its pattern, and one factorisation.
struct Tree {
    n: usize,
    /// Gates per compartment: 6, and one more for each of the M gate and the
    /// slow h gate.
    ng: usize,
    /// The V tree: every node's parent (ROOT for a root) and a
    /// breadth-first order (every parent before its children).
    parent: Vec<usize>,
    order: Vec<usize>,
    /// For every stored entry, in CSC order, where its value goes in `m`.
    slot: Vec<usize>,
    /// The entries: diag (n), d (ng n), e (ng n), f (ng n), up (n), down (n),
    /// with d = A[g, g], e = A[g, V_i] and f = A[V_i, g] for gate g of
    /// compartment i, and up[i] = A[V_p, V_i], down[i] = A[V_i, V_p] for
    /// i's parent p (both 0 at a root).
    m: Vec<f64>,
    /// 1 / d per gate, and the tree pivots.
    rd: Vec<f64>,
    piv: Vec<f64>,
    /// The matrix diffsol fills.
    a: M,
}

impl Tree {
    /// Reads the structure off `a`'s pattern: None unless it is exactly
    /// msoaxon's (`core::tree_jac_sparsity` of a forest with 6 to 8
    /// gates, every diagonal stored), every stored entry accounted for
    /// once.
    fn new(a: M) -> Option<Self> {
        // 6 first: a state length that several divide is tried as msoaxon's
        // own layout before the optional gates'
        (6..=8).find_map(|ng| Self::with_gates(a.clone(), ng))
    }

    fn with_gates(a: M, ng: usize) -> Option<Self> {
        let nstates = a.nrows();
        if nstates == 0 || !nstates.is_multiple_of(ng + 1) || a.ncols() != nstates {
            return None;
        }
        let n = nstates / (ng + 1);
        let entries: Vec<(usize, usize)> = a.triplet_iter().0.collect();
        let mut nbrs = vec![Vec::new(); n];
        for &(r, c) in &entries {
            if r < n && c < n && r != c {
                nbrs[c].push(r);
            }
        }
        // breadth-first from every unvisited node; a neighbour seen before
        // that is not the parent closes a cycle
        let mut parent = vec![ROOT; n];
        let mut seen = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for root in 0..n {
            if seen[root] {
                continue;
            }
            seen[root] = true;
            let mut head = order.len();
            order.push(root);
            while head < order.len() {
                let i = order[head];
                head += 1;
                for &j in &nbrs[i] {
                    if !seen[j] {
                        seen[j] = true;
                        parent[j] = i;
                        order.push(j);
                    } else if parent[i] != j {
                        return None;
                    }
                }
            }
        }
        let (dg, eg, fg) = (n, (1 + ng) * n, (1 + 2 * ng) * n);
        let (up, down, len) = ((1 + 3 * ng) * n, (2 + 3 * ng) * n, (3 + 3 * ng) * n);
        let mut slot = Vec::with_capacity(entries.len());
        let mut hit = vec![false; len];
        for &(r, c) in &entries {
            let s = match (r < n, c < n) {
                (true, true) if r == c => r,
                (true, true) if parent[c] == r => up + c,
                (true, true) if parent[r] == c => down + r,
                (false, true) if r % n == c => eg + r - n,
                (true, false) if c % n == r => fg + c - n,
                (false, false) if r == c => dg + r - n,
                _ => return None,
            };
            if std::mem::replace(&mut hit[s], true) {
                return None;
            }
            slot.push(s);
        }
        // a coupling may be absent (a zero), a diagonal may not
        if !(0..n).all(|i| hit[i]) || !hit[dg..eg].iter().all(|h| *h) {
            return None;
        }
        Some(Self {
            n,
            ng,
            parent,
            order,
            slot,
            m: vec![0.0; len],
            rd: vec![0.0; ng * n],
            piv: vec![0.0; n],
            a,
        })
    }

    /// Factorises the values in `self.a`: false if a gate or tree pivot is
    /// zero, not finite or under the floor.
    fn factor(&mut self) -> bool {
        let (n, ng) = (self.n, self.ng);
        // the values in CSC order (one batch: `set_sparsity` builds no tree
        // otherwise), without `triplet_iter`'s two allocations; they fill
        // every slot, since the pattern only changes through `set_sparsity`
        for (&s, &v) in self.slot.iter().zip(self.a.inner()[0].val()) {
            self.m[s] = v;
        }
        let (diag, rest) = self.m.split_at(n);
        let (d, rest) = rest.split_at(ng * n);
        let (e, rest) = rest.split_at(ng * n);
        let (f, rest) = rest.split_at(ng * n);
        let (up, down) = rest.split_at(n);
        let s = &mut self.piv;
        s.copy_from_slice(diag);
        // each gate's row eliminates on its own, into its V's diagonal;
        // the gates are ng blocks of n: gate g = k n + i is compartment i's
        for k in 0..ng {
            for (i, s) in s.iter_mut().enumerate() {
                let g = k * n + i;
                if !(d[g] != 0.0 && d[g].is_finite()) {
                    return false;
                }
                self.rd[g] = 1.0 / d[g];
                *s -= f[g] * e[g] * self.rd[g];
            }
        }
        // then the tree, leaves first, each node into its parent
        for &i in self.order.iter().rev() {
            if !(s[i].abs() >= PIVOT_FLOOR * diag[i].abs() && s[i].is_finite()) {
                return false;
            }
            let p = self.parent[i];
            if p != ROOT {
                s[p] -= up[i] / s[i] * down[i];
            }
        }
        true
    }

    /// Solves A x = b, or A^T x = b, in place.
    fn solve(&self, b: &mut [f64], transpose: bool) {
        let (n, ng) = (self.n, self.ng);
        let (_, rest) = self.m.split_at((1 + ng) * n);
        let (e, rest) = rest.split_at(ng * n);
        let (f, rest) = rest.split_at(ng * n);
        let (up, down) = rest.split_at(n);
        // A^T swaps e with f and up with down, with the same pivots
        let (e, f, up, down) = if transpose {
            (f, e, down, up)
        } else {
            (e, f, up, down)
        };
        let (bv, bg) = b.split_at_mut(n);
        // the gates are ng blocks of n: gate g = k n + i is compartment i's
        for k in 0..ng {
            for (i, bv) in bv.iter_mut().enumerate() {
                let g = k * n + i;
                *bv -= f[g] * self.rd[g] * bg[g];
            }
        }
        for &i in self.order.iter().rev() {
            let p = self.parent[i];
            if p != ROOT {
                bv[p] -= up[i] / self.piv[i] * bv[i];
            }
        }
        for &i in &self.order {
            let p = self.parent[i];
            let coupled = if p == ROOT { 0.0 } else { down[i] * bv[p] };
            bv[i] = (bv[i] - coupled) / self.piv[i];
        }
        for k in 0..ng {
            for (i, bv) in bv.iter().enumerate() {
                let g = k * n + i;
                bg[g] = self.rd[g] * (bg[g] - e[g] * bv);
            }
        }
    }
}

/// The linear solver of the Newton iteration: I - cJ solved directly on
/// its structure, every gate on its own and then the V tree leaves to root
/// (O(n), no ordering, no symbolic step per segment), where the pattern is
/// msoaxon's and every pivot clears [`PIVOT_FLOOR`]; faer's sparse LU
/// otherwise. On EPSGpair faer's general LU was ~37% of the run.
#[derive(Default)]
pub struct TreeLu {
    tree: Option<Tree>,
    faer: Option<FaerSparseLU<f64>>,
    /// Whether the current linearisation is faer's.
    use_faer: bool,
}

impl LaLinearSolver<M> for TreeLu {
    fn set_sparsity<O: LinearOp<T = f64, V = V, M = M, C = C>>(&mut self, op: &O) {
        let (nrows, ncols) = (op.nrows(), op.ncols());
        self.tree = match op.sparsity() {
            Some(s) if op.context().nbatch() == 1 => {
                Tree::new(M::new_from_sparsity(nrows, ncols, Some(s), *op.context()))
            }
            _ => None,
        };
        self.faer = None;
        self.use_faer = false;
    }

    fn set_linearisation<O: LinearOp<T = f64, V = V, M = M, C = C>>(&mut self, op: &O) {
        if let Some(t) = self.tree.as_mut() {
            op.matrix_inplace(&mut t.a);
            if t.factor() {
                self.use_faer = false;
                return;
            }
        }
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        if std::env::var_os("MSOAXON_NATIVE_LOG_FALLBACK").is_some() {
            let why = if self.tree.is_some() {
                "a small pivot"
            } else {
                "the pattern"
            };
            eprintln!("msoaxon native: faer LU for this linearisation ({why})");
        }
        let lu = self.faer.get_or_insert_with(|| {
            let mut lu = FaerSparseLU::default();
            lu.set_sparsity(op);
            lu
        });
        lu.set_linearisation(op);
        self.use_faer = true;
    }

    fn solve_in_place(&self, x: &mut V) -> Result<(), LaError> {
        self.solve_impl(x, false)
    }

    fn solve_transpose_in_place(&self, x: &mut V) -> Result<(), LaError> {
        self.solve_impl(x, true)
    }
}

impl TreeLu {
    fn solve_impl(&self, x: &mut V, transpose: bool) -> Result<(), LaError> {
        match (&self.tree, &self.faer) {
            (Some(t), _) if !self.use_faer => {
                x.for_each_batch_host([], |b, [], _| t.solve(b, transpose));
                Ok(())
            }
            (_, Some(lu)) if transpose => lu.solve_transpose_in_place(x),
            (_, Some(lu)) => lu.solve_in_place(x),
            // diffsol always linearises before it solves
            _ => panic!("TreeLu: solve before set_linearisation"),
        }
    }
}

/// diffsol's BDF over one right-hand side, built once and reused for every
/// segment of every run that uses it.
pub struct Integrator<R: Model = MultiRhs> {
    problem: OdeSolverProblem<Eqn<R>>,
    /// Asked before every step: "should this run stop?"
    stop: fn() -> bool,
}

/// Puts an integrator's right-hand side back on drop, so on every early
/// exit, unless `before` is taken.
struct Undo<'a, R: Model> {
    it: &'a mut Integrator<R>,
    before: Option<R>,
}

impl<R: Model> Drop for Undo<'_, R> {
    fn drop(&mut self) {
        if let Some(before) = self.before.take() {
            self.it.problem.eqn.rhs = before;
        }
    }
}

impl<R: Model> Integrator<R> {
    /// Builds the problem: `rhs`'s own pattern (for the multi-compartment
    /// model, its tree), where the analytic Jacobian's values go in it,
    /// and the diffsol problem around them (tolerances are set per run).
    pub fn new(rhs: R) -> Result<Self, CoreError> {
        let nstates = rhs.nstates();
        let (rows, cols) = rhs.pattern()?;
        let pairs: Vec<(usize, usize)> = rows.into_iter().zip(cols).collect();
        let nnz = pairs.len();
        let ctx = C::default();
        let sparsity = <<M as Matrix>::Sparsity as MatrixSparsity<M>>::try_from_indices(
            nstates,
            nstates,
            pairs.clone(),
        )
        .map_err(err)?;
        let jac_dst = MatrixSparsity::<M>::get_index(&sparsity, &pairs, ctx);
        let jac_src = <V as Vector>::Index::from_vec((0..nnz).collect(), ctx);
        // get_index skips a pair it cannot find, and a short map would
        // shift every later value one slot
        if jac_dst.len() != nnz {
            return Err(CoreError::Other(format!(
                "the pattern indexes {} of its {nnz} entries",
                jac_dst.len()
            )));
        }
        let eqn = Eqn {
            rhs,
            events: Events::default(),
            nstates,
            y0: V::zeros(nstates, ctx),
            sparsity,
            jac_dst,
            jac_src,
            jac: RefCell::new(V::zeros(nnz, ctx)),
            ctx,
            scratch: RefCell::new([vec![0.0; nstates], vec![0.0; nstates]]),
        };
        let problem = OdeBuilder::<M>::new()
            .h0(H0)
            .build_from_eqn(eqn)
            .map_err(err)?;
        Ok(Self {
            problem,
            stop: || false,
        })
    }

    /// The same integrator with `stop` asked before every step of every run:
    /// once it says yes, the run fails with [`STOPPED`], and so does the
    /// search or the trials it is part of, whose changes to the stimulus are
    /// undone. It has to be cheap: a step takes microseconds.
    pub fn with_stop(mut self, stop: fn() -> bool) -> Self {
        self.stop = stop;
        self
    }

    /// `f`, which may change the stimulus between runs: if it fails, is
    /// stopped or panics, the stimulus is what it was before (#349). Every
    /// method that sets an amplitude, onsets or events for its runs is one
    /// such call; all else a run sets, the next run sets anew. The copy kept
    /// for that is an error over `span` if it does not fit.
    fn or_undo<T, E: From<RunError>>(
        &mut self,
        span: (f64, f64),
        f: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let before = self.problem.eqn.rhs.try_clone();
        let before = Some(before.map_err(|e| (span.0, span.1, e))?);
        let mut undo = Undo { it: self, before };
        let out = f(undo.it)?;
        undo.before = None;
        Ok(out)
    }

    /// Holds the run's first `n` events at their peaks for the searches'
    /// `set_amp` (`Model::hold_events`).
    pub fn hold_events(&mut self, n: usize) -> Result<(), CoreError> {
        self.problem.eqn.rhs.hold_events(n)
    }

    /// The number of entries in the Jacobian pattern.
    pub fn nnz(&self) -> usize {
        self.problem.eqn.sparsity.compute_nnz()
    }

    /// The number of states (7n, or 11 for the two-compartment model).
    pub fn nstates(&self) -> usize {
        self.problem.eqn.nstates
    }

    /// Solves dx/dt = rhs(t, x) on [t0, t1] from y0.
    ///
    /// The output starts with (t0, y0) (diffsol's `step` does not emit
    /// it), then has every accepted step. Without an event it ends at t1
    /// exactly (the last stop time is snapped to t1, as solve_ivp clips to
    /// t_bound); an event ends it at the root, with the state interpolated
    /// there (the root lies inside the last accepted step, whose end is not
    /// output), and sets `stopped`. A falling crossing does not stop it, nor
    /// hide the other event's rise later in the same step or misplace the next
    /// step's.
    /// A step that starts on the spike criterion and does not fall below it
    /// ends the run at that start, as solve_ivp does, but with no second
    /// row there. No output time is past t1.
    ///
    /// `max_step` (none if not finite and positive) bounds every step:
    /// before each step the controller's growth bounds are narrowed so the
    /// step after it can be at most `max_step`, and should the next step
    /// still be longer the stop time is moved to one `max_step` ahead; the
    /// tolerances are never touched.
    ///
    /// The stimulus bounds the steps too ([`Model::step_bound`], deep review
    /// B1): while a sine is on, `max_step` is at most a quarter of its period,
    /// and where an EPSG or an event starts at t0 the first step ends at most
    /// half way to its peak, or a thousandth of its decay where that is
    /// longer. From rest at the onset, the step diffsol chose could otherwise
    /// pass the whole input unseen at a tight tolerance. A bound too short
    /// for diffsol to step to at t0 is lengthened until it can; a sine of no
    /// amplitude has none.
    ///
    /// Where t1 is too close for diffsol to step to (two breakpoints that
    /// nearly coincide, or the rest after a hop), one Euler step ends the
    /// run (`Eqn::short_step`). A `max_step` that short is an error. So
    /// is an event on a column that is no voltage (`Events::check`).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        y0: &[f64],
        t0: f64,
        t1: f64,
        rtol: f64,
        atol: f64,
        max_step: f64,
        h0: f64,
        events: &Events,
    ) -> Result<Run, CoreError> {
        let n = self.nstates();
        if y0.len() != n {
            return Err(CoreError::Other(format!(
                "y0 has {} entries, expected {n}",
                y0.len()
            )));
        }
        events.check(self.problem.eqn.rhs.nv())?;
        if t1.partial_cmp(&t0) != Some(std::cmp::Ordering::Greater) {
            return Err(CoreError::Other(format!("need t0 < t1, got {t0}, {t1}")));
        }
        let ctx = self.problem.eqn.ctx;
        self.problem.rtol = rtol;
        self.problem.atol = V::from_element(n, atol, ctx);
        self.problem.h0 = h0;
        self.problem.t0 = t0;
        self.problem.eqn.events = *events;
        let problem = &self.problem;
        // the stimulus's own bounds (deep review B1): a sine's on every step,
        // an onset's on the first
        let bound = problem.eqn.rhs.step_bound(t0, t1);
        let cap = [max_step, bound.within]
            .into_iter()
            .filter(|c| c.is_finite() && *c > 0.0)
            .reduce(f64::min);

        let mut out = Run {
            t: gather(1, [t0].into_iter()).map_err(CoreError::Other)?,
            y: gather(n, y0.iter().copied()).map_err(CoreError::Other)?,
            stopped: false,
        };
        // a fresh state at (t0, y0): every segment starts anew
        let mut state = BdfState::new_without_initialise(problem).map_err(err)?;
        {
            let mut s = state.as_mut();
            *s.t = t0;
            for (j, v) in y0.iter().enumerate() {
                s.y.set_index(j, *v);
            }
            problem.eqn.rhs().call_inplace(s.y, t0, s.dy);
            s.set_step_size(h0, &problem.atol, problem.rtol, &problem.eqn, 1);
        }
        let mut solver = problem.bdf_solver::<R::Ls>(state).map_err(err)?;
        // diffsol's growth bounds, narrowed below while max_step binds. A
        // hop shortens the step the controller chose after the Newton
        // matrix was already refactorised for it, so every hop cost two LU
        // set-ups; a step that is never proposed past the cap costs none.
        let (grow_max, grow_min, newton_fails) = {
            let c = solver.config();
            (
                c.maximum_timestep_growth,
                c.minimum_timestep_growth,
                c.maximum_newton_fails,
            )
        };
        let next_stop = |h: f64, t: f64| match cap {
            Some(c) if h > c => (t + c).min(t1),
            _ => t1,
        };
        // diffsol chooses the initial step from the state and tolerances.
        // It can exceed a small cap, so the first stop follows that choice.
        let mut stop = next_stop(solver.state().h, t0);
        // from rest at an onset, that step can pass a whole short input
        // unseen (deep review B1); where diffsol cannot step that short
        // from so large a t0, the bound doubles until it can
        let h = solver.state().h;
        let mut first = bound.first.max(f64::EPSILON * (t0.abs() + h.abs()));
        let early = loop {
            if !(h > first && t0 + first < stop) {
                break false;
            }
            if arm(&mut solver, t0 + first)? {
                break true;
            }
            first *= 2.0;
        };
        if early {
            stop = t0 + first;
        } else if !arm(&mut solver, stop)? {
            return self.end_short(out, stop, t1);
        }
        // the vector the output rows are copied out of (diffsol's vectors
        // lend their slice only to a closure on a mutable operand)
        let mut row = V::zeros(n, ctx);
        let push = |out: &mut Run, row: &mut V, t: f64, y: &V| {
            let mut fits = append(&mut out.t, &[t]);
            row.for_each_batch_host([y], |_, [y], _| {
                if fits.is_ok() {
                    fits = append(&mut out.y, y);
                }
            });
            fits
        };
        let mut g_prev = [0.0; 2];
        // whether the last step had a root that did not end the run
        let mut skipped = false;
        loop {
            if (self.stop)() {
                return Err(CoreError::Other(STOPPED.into()));
            }
            if let Some(c) = cap {
                // the next step is h * factor with factor <= the growth
                // bound; lowering the dead zone's floor with it lets the
                // step grow to the cap itself, as scipy's clip does
                let g = grow_max.min(c / solver.state().h);
                let cfg = solver.config_mut();
                cfg.maximum_timestep_growth = g;
                cfg.minimum_timestep_growth = grow_min.min(g);
            }
            // diffsol holds its limit against every Newton failure since the
            // solver was built, which a long segment reaches although each
            // step recovers (#245): make it a limit per step
            let failed = solver.get_statistics().number_of_nonlinear_solver_fails;
            solver.config_mut().maximum_newton_fails = failed.saturating_add(newton_fails);
            let reason = solver.step().map_err(err)?;
            let tt = solver.state().t;
            let start = &out.y[out.y.len() - n..];
            if events.spike.is_some_and(|s| s.margin(start) == 0.0) {
                let mut end = room(n).map_err(CoreError::Other)?;
                row.for_each_batch_host([solver.state().y], |_, [y], _| end.extend_from_slice(y));
                if problem.eqn.starts_on_spike(start, &end) {
                    out.stopped = true;
                    return Ok(out);
                }
            }
            let root = matches!(reason, OdeSolverStopReason::RootFound(..));
            if let OdeSolverStopReason::RootFound(t_root, idx) = reason {
                // the step started at the last row; a rising crossing is
                // one that started below zero
                let start = &out.y[out.y.len() - n..];
                let t_start = out.t[out.t.len() - 1];
                problem.eqn.roots(start, t_start, &mut g_prev);
                let mut rise = (g_prev[idx] < 0.0 && !skipped).then_some((t_root, idx));
                // diffsol names only the step's first root: when that one
                // falls, the other function may still rise in this step, and
                // its next sign test starts after it. And after a root that
                // did not end the run, diffsol 0.18 still searches from the
                // start of that root's step, so its next root can lie before
                // this step: only that the signs changed holds (#262)
                if rise.is_none() {
                    for (i, _) in g_prev.iter().enumerate().filter(|(_, g)| **g < 0.0) {
                        let t = rise_in_step(&solver, &problem.eqn, i, t_start)?;
                        let first = t.filter(|t| rise.is_none_or(|(r, _)| *t < r));
                        rise = first.map(|t| (t, i)).or(rise);
                    }
                }
                if let Some((t_root, idx)) = rise {
                    // diffsol may step past t1 by the distance it cannot
                    // step, and find the root there: the run ends on t1,
                    // stopped if it has crossed by then, else with the state
                    // before the crossing, which the next segment then finds
                    let t = t_root.min(t1);
                    let y = solver.interpolate(t).map_err(err)?;
                    push(&mut out, &mut row, t, &y)?;
                    out.stopped = t_root <= t1 || {
                        let end = &out.y[out.y.len() - n..];
                        problem.eqn.roots(end, t1, &mut g_prev);
                        g_prev[idx] >= 0.0
                    };
                    return Ok(out);
                }
            }
            // diffsol cannot step within 100 EPSILON (|t| + |h|) of a time
            // ([`arm`]): a stop that close to t1 is t1, but a cap stop any
            // further off is not, however short the segment, and its state
            // is not relabelled t1 (deep review B13)
            let near = 100.0 * f64::EPSILON * (t1.abs() + solver.state().h.abs());
            let at_stop = matches!(reason, OdeSolverStopReason::TstopReached) || tt >= stop - near;
            // diffsol may pass a hop's stop by the distance it cannot step,
            // past t1 too
            if at_stop && (stop >= t1 - near || tt >= t1) {
                push(&mut out, &mut row, t1, solver.state().y)?;
                return Ok(out);
            }
            push(&mut out, &mut row, tt, solver.state().y)?;
            skipped = root;
            // a RootFound step returns before diffsol checks the stop time,
            // so the next step could pass it (StopTimeBeforeCurrentTime, a
            // panic inside diffsol): re-arm it after every root
            let want = next_stop(solver.state().h, tt);
            if at_stop || root || want != stop {
                stop = want;
                if !arm(&mut solver, stop)? {
                    return self.end_short(out, stop, t1);
                }
            }
        }
    }

    /// Ends a run whose `stop` diffsol cannot step to ([`arm`]).
    fn end_short(&self, mut out: Run, stop: f64, t1: f64) -> Result<Run, CoreError> {
        if stop < t1 {
            let t = out.t[out.t.len() - 1];
            return Err(CoreError::Other(format!("{TOO_SHORT}{t}")));
        }
        self.problem.eqn.short_step(&mut out, t1)?;
        Ok(out)
    }

    /// `_solve.integrate`'s loop: solves each segment between consecutive
    /// `edges` with `run`, the first from y0 and each later one from the
    /// last state of the one before, and joins them, dropping each later
    /// segment's first row (the previous segment's last). It ends after
    /// the last segment or the first one an event stops. Each segment is a
    /// fresh solve with its own initial step, chosen as in `run`, so the
    /// steps are `run`'s, segment by segment.
    ///
    /// On failure, returns the failing segment's bounds with the error.
    /// Panics if `edges` has fewer than two entries.
    #[allow(clippy::too_many_arguments)]
    pub fn run_segments(
        &mut self,
        y0: &[f64],
        edges: &[f64],
        rtol: f64,
        atol: f64,
        max_step: f64,
        h0: f64,
        events: &Events,
    ) -> Result<Run, RunError> {
        assert!(edges.len() >= 2, "need two edges or more");
        let n = self.nstates();
        let mut out = Run {
            t: Vec::new(),
            y: Vec::new(),
            stopped: false,
        };
        // before `run` checks its length: it is the caller's, of any size
        let whole = |e: String| (edges[0], edges[edges.len() - 1], CoreError::Other(e));
        let mut y = gather(y0.len(), y0.iter().copied()).map_err(whole)?;
        for (i, w) in edges.windows(2).enumerate() {
            let fail = |e| (w[0], w[1], e);
            let seg = self
                .run(&y, w[0], w[1], rtol, atol, max_step, h0, events)
                .map_err(fail)?;
            if i == 0 && (seg.stopped || edges.len() == 2) {
                return Ok(seg); // whole: a copy would need its memory twice
            }
            let skip = usize::from(i > 0);
            append(&mut out.t, &seg.t[skip..]).map_err(fail)?;
            append(&mut out.y, &seg.y[skip * n..]).map_err(fail)?;
            y.copy_from_slice(&seg.y[seg.y.len() - n..]);
            if seg.stopped {
                out.stopped = true;
                break;
            }
        }
        Ok(out)
    }

    /// One probe of a search: `run_segments` from `y0` read out by
    /// [`Run::decision`] at the spike event, its peak folded with
    /// `prefix_peak` (the cached quiet prefix's, or -inf), as
    /// `_dispatch.response` reads the same run.
    fn respond(
        &mut self,
        y0: &[f64],
        edges: &[f64],
        (rtol, atol, max_step): (f64, f64, f64),
        events: &Events,
        prefix_peak: f64,
    ) -> Result<(bool, f64), RunError> {
        let spike = events.spike.expect("a search stops on spikes");
        let t_end = edges[edges.len() - 1];
        let run = self.run_segments(y0, edges, rtol, atol, max_step, H0, events)?;
        let (spiked, peak) = run.decision(self.nstates(), &spike, t_end);
        Ok((
            spiked || spike.drifted(prefix_peak),
            nan_max(prefix_peak, peak),
        ))
    }

    /// `searches::smallest_crossing` over this model's runs: each probe
    /// sets the amplitude (`Model::set_amp`) and is [`respond`](Self::respond),
    /// at the spike event's factor as the level. A search's runs differ only
    /// in the amplitude, so this is `_bisect.smallest_crossing` over
    /// `_dispatch.response` with no run leaving Rust. Leaves the amplitude
    /// at the last probe's. With `scan`, `searches::lowest_crossing` instead
    /// (`descent` is then the default, whatever is given). With `quiet` the
    /// run at zero is known to be silent and is not made
    /// (`_bisect.Own.quiet`).
    ///
    /// On failure, returns the probe's amplitude, and the failing segment's
    /// bounds with the error (a stimulus without an amplitude, over the
    /// whole run).
    #[allow(clippy::too_many_arguments)]
    pub fn smallest_crossing(
        &mut self,
        y0: &[f64],
        edges: &[f64],
        tols: (f64, f64, f64),
        events: &Events,
        prefix_peak: f64,
        (guess, ceiling, rel_tol, descent): (f64, f64, f64, f64),
        (scan, quiet): (bool, bool),
    ) -> Result<f64, SearchError<ProbeError>> {
        let factor = events.spike.expect("a search stops on spikes").factor;
        let whole = (edges[0], edges[edges.len() - 1]);
        let mut at = guess;
        let found = self.or_undo(whole, |it| {
            let respond = |x: f64| {
                if quiet && x == 0.0 {
                    return Ok((false, f64::NEG_INFINITY)); // its peak is not read
                }
                at = x;
                let rhs = &mut it.problem.eqn.rhs;
                rhs.set_amp(x).map_err(|e| (whole.0, whole.1, e))?;
                it.respond(y0, edges, tols, events, prefix_peak)
            };
            if scan {
                return searches::lowest_crossing(respond, guess, ceiling, rel_tol, factor);
            }
            searches::smallest_crossing(respond, guess, ceiling, rel_tol, factor, descent)
        });
        found.map_err(|e: SearchError<RunError>| e.map(|e| (at, e)))
    }

    /// `searches::halving` over this model's runs, BinarySearch.m's search
    /// (`threshold._search` over `_dispatch.spikes`): each probe sets the
    /// amplitude and is [`respond`](Self::respond)'s yes/no. Leaves the
    /// amplitude at the last probe's.
    ///
    /// On failure, returns the probe's amplitude, and the failing segment's
    /// bounds with the error.
    pub fn halving(
        &mut self,
        y0: &[f64],
        edges: &[f64],
        tols: (f64, f64, f64),
        events: &Events,
        (max_i, zoom): (f64, f64),
    ) -> Result<f64, SearchError<ProbeError>> {
        let whole = (edges[0], edges[edges.len() - 1]);
        let mut at = max_i;
        let found = self.or_undo(whole, |it| {
            let fires = |x: f64| {
                at = x;
                let rhs = &mut it.problem.eqn.rhs;
                rhs.set_amp(x).map_err(|e| (whole.0, whole.1, e))?;
                Ok(it.respond(y0, edges, tols, events, f64::NEG_INFINITY)?.0)
            };
            searches::halving(fires, max_i, zoom)
        });
        found.map_err(|e: SearchError<RunError>| e.map(|e| (at, e)))
    }

    /// [`respond`](Self::respond) for an EPSG pair with its onsets moved to
    /// `start` and `stop` (`Model::set_pair`), rebuilding what the Python run
    /// builds from them: the edges (`segments::breakpoints` after `t0`, the
    /// end of the quiet prefix `y0` comes from, or 0 without one) and the
    /// settled stop (`segments::input_end`, at `SETTLED_FRACTION` of the spike
    /// factor, when `settled` and it ends before `t_end`). A stimulus that is
    /// not a pair, or onsets with another prefix, fail over the whole run.
    /// Returns (spiked, peak, t_last), as `respond` with the run's end.
    #[allow(clippy::too_many_arguments)]
    fn pair_respond(
        &mut self,
        y0: &[f64],
        (t0, t_end): (f64, f64),
        tols: (f64, f64, f64),
        (spike, settled): (Spike, bool),
        (start, stop, epsg_tau): (f64, f64, (f64, f64)),
        prefix_peak: f64,
    ) -> Result<(bool, f64, f64), RunError> {
        let whole = |e: CoreError| (t0, t_end, e);
        self.problem.eqn.rhs.set_pair(start, stop).map_err(whole)?;
        // "EPSGbilateral" has the pair's segment rules
        let cuts = segments::breakpoints("EPSGpair", start, stop, t_end, &[])
            .map_err(|e| whole(CoreError::Other(e)))?;
        let prefixed = segments::pre_stimulus_is_quiet(&cuts, start, stop);
        // a spike with a base may start at 0 though a prefix is quiet: its
        // prefix drifted above the criterion, and the run has to see that
        let whole_run = spike.base.is_some() && t0 == 0.0;
        if !whole_run && (prefixed != (t0 > 0.0) || (prefixed && cuts[0] != t0)) {
            return Err(whole(CoreError::Other(
                "the onsets move the quiet prefix".into(),
            )));
        }
        let mut edges = vec![t0];
        edges.extend(cuts.iter().filter(|&&c| c > t0));
        edges.push(t_end);
        let t_off = segments::input_end("EPSGpair", start, stop, t_end, epsg_tau, None)
            .map_err(|e| whole(CoreError::Other(e)))?;
        let settled = (settled && t_off < t_end).then(|| {
            let threshold = spike.factor * SETTLED_FRACTION;
            Settled::new(t_off, spike.axon_col, threshold)
        });
        let events = Events {
            spike: Some(spike),
            settled,
        };
        let (rtol, atol, max_step) = tols;
        let run = self.run_segments(y0, &edges, rtol, atol, max_step, H0, &events)?;
        let (spiked, peak) = run.decision(self.nstates(), &spike, t_end);
        let spiked = spiked || spike.drifted(prefix_peak);
        Ok((spiked, nan_max(prefix_peak, peak), run.t[run.t.len() - 1]))
    }

    /// `coincidence.window`'s delay search over an EPSG pair's runs, all in
    /// Rust: the run at `max_delay`, then, if it did not spike,
    /// `searches::crossing` from (max_delay, 0) to `delay_tol` with its peak
    /// as the first point. Each probe at delay d is
    /// [`pair_respond`](Self::pair_respond) with the second EPSG at
    /// `stop = start + d`.
    ///
    /// Returns None if the run at `max_delay` spiked, else the final
    /// (x_no, x_yes) bracket. On failure, returns the failing segment's
    /// bounds with the error (a stimulus that is not a pair, or a prefix
    /// the delay would move, over the whole run).
    #[allow(clippy::too_many_arguments)]
    pub fn delay_crossing(
        &mut self,
        y0: &[f64],
        (t0, t_end): (f64, f64),
        tols: (f64, f64, f64),
        (spike, settled): (Spike, bool),
        (start, epsg_tau): (f64, (f64, f64)),
        prefix_peak: f64,
        (max_delay, delay_tol): (f64, f64),
    ) -> Result<Option<(f64, f64)>, SearchError<RunError>> {
        self.or_undo((t0, t_end), |it| {
            let mut respond = |d: f64| {
                let (span, pair) = ((t0, t_end), (start, start + d, epsg_tau));
                let found = it.pair_respond(y0, span, tols, (spike, settled), pair, prefix_peak);
                found.map(|(spiked, peak, _)| (spiked, peak))
            };
            let (spiked, peak) = respond(max_delay)?;
            if spiked {
                return Ok(None);
            }
            let tol = |_, _| Ok(delay_tol);
            let pts = [(max_delay, peak)];
            searches::crossing(respond, max_delay, 0.0, tol, spike.factor, &pts, false).map(Some)
        })
    }

    /// One `_dispatch.spikes` run of an "Events" stimulus with `table`'s
    /// events (`Model::set_events`), with the edges and settled stop
    /// rebuilt as the Python run builds them from its onsets: the
    /// breakpoints, the quiet prefix up to the first when no event comes
    /// before it (`prefix(b)`: the state at b, or None for a prefix that is
    /// not to be used, so the run starts at 0: that of a spike with a base
    /// which drifted above the criterion), and `segments::input_end`
    /// of the slowest decay (when `settled` and it ends before `t_end`).
    /// Returns (spiked, t_last), as `decide_segments` reads the run.
    ///
    /// On failure, returns the failing segment's bounds with the error (a
    /// table `set_events` rejects, over the whole run).
    fn event_trial<P: Into<Option<Vec<f64>>>>(
        &mut self,
        table: &EventTable,
        y0: &[f64],
        t_end: f64,
        tols: (f64, f64, f64),
        (spike, settled): (Spike, bool),
        prefix: impl FnOnce(f64) -> Result<P, RunError>,
    ) -> Result<(bool, f64), RunError> {
        let whole = |e: CoreError| (0.0, t_end, e);
        self.problem.eqn.rhs.set_events(table).map_err(whole)?;
        // `set_events` refused an onset that is not finite, so min and max
        // need no NaN rule
        let start = table.t.iter().copied().fold(f64::INFINITY, f64::min);
        let stop = table.t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let short = |e: String| whole(CoreError::Other(e));
        let cuts = segments::breakpoints("Events", start, stop, t_end, &table.t).map_err(short)?;
        // the edges: 0 without a quiet prefix, the cuts, t_end
        let quiet = segments::pre_stimulus_is_quiet(&cuts, start, stop);
        let mut edges = room(cuts.len() + 2).map_err(short)?;
        let held = if quiet { prefix(cuts[0])?.into() } else { None };
        let y = match held {
            Some(y) => y,
            None => {
                edges.push(0.0);
                gather(y0.len(), y0.iter().copied()).map_err(short)?
            }
        };
        edges.extend_from_slice(&cuts);
        edges.push(t_end);
        let t_off =
            segments::input_end("Events", start, stop, t_end, (0.0, 0.0), Some(&table.decay))
                .map_err(|e| whole(CoreError::Other(e)))?;
        let settled = (settled && t_off < t_end).then(|| {
            let threshold = spike.factor * SETTLED_FRACTION;
            Settled::new(t_off, spike.axon_col, threshold)
        });
        let events = Events {
            spike: Some(spike),
            settled,
        };
        let (rtol, atol, max_step) = tols;
        let run = self.run_segments(&y, &edges, rtol, atol, max_step, H0, &events)?;
        let (spiked, _) = run.decision(self.nstates(), &spike, t_end);
        Ok((spiked, run.t[run.t.len() - 1]))
    }

    /// `event_trial` per table, in one call: each trial's (spiked, t_last),
    /// or the first failure.
    #[allow(clippy::too_many_arguments)]
    pub fn event_trials<P: Into<Option<Vec<f64>>>>(
        &mut self,
        tables: impl IntoIterator<Item = EventTable>,
        y0: &[f64],
        t_end: f64,
        tols: (f64, f64, f64),
        stops: (Spike, bool),
        mut prefix: impl FnMut(f64) -> Result<P, RunError>,
    ) -> Result<Vec<(bool, f64)>, RunError> {
        self.or_undo((0.0, t_end), |it| {
            let tables = tables.into_iter();
            // the room for every answer first, when their number is known
            let mut out =
                room(tables.size_hint().0).map_err(|e| (0.0, t_end, CoreError::Other(e)))?;
            for table in tables {
                let hit = it.event_trial(&table, y0, t_end, tols, stops, &mut prefix)?;
                put(&mut out, hit).map_err(|e| (0.0, t_end, CoreError::Other(e)))?;
            }
            Ok(out)
        })
    }

    /// `coincidence.probability_trials`' EPSG-pair trials, all in Rust: per
    /// (amp, t1, t2), `Model::set_amp` and [`pair_respond`](Self::pair_respond)
    /// at start = min(t1, t2), stop = start + (max(t1, t2) - start), as
    /// `_trial` builds the Python run, from `y0` at 0, or from `prefix(b)`
    /// (the stimulus-free state at b) when the onsets leave a quiet prefix
    /// [0, b], unless `prefix(b)` is None (as in `event_trial`). Returns each trial's (spiked, t_last), or the failing
    /// segment's bounds with the error. `stops.1` is whether the caller
    /// stops settled runs (`STOP_WHEN_SETTLED`); each trial then has a
    /// settled stop when its own input ends before `t_end`.
    #[allow(clippy::too_many_arguments)]
    pub fn pair_trials<P: Into<Option<Vec<f64>>>>(
        &mut self,
        y0: &[f64],
        t_end: f64,
        tols: (f64, f64, f64),
        stops: (Spike, bool),
        epsg_tau: (f64, f64),
        trials: &[(f64, f64, f64)],
        mut prefix: impl FnMut(f64) -> Result<P, RunError>,
    ) -> Result<Vec<(bool, f64)>, RunError> {
        self.or_undo((0.0, t_end), |it| {
            let short = |e: String| (0.0, t_end, CoreError::Other(e));
            let mut out = room(trials.len()).map_err(short)?;
            // every trial's onsets, before the first run: from an onset that
            // is no time, start and stop below are inf or NaN, and the run
            // was a resting one that said "no spike"
            if let Some(t) = trials
                .iter()
                .flat_map(|&(_, t1, t2)| [t1, t2])
                .find(|t| !t.is_finite())
            {
                return Err(short(format!(
                    "every onset of a pair must be finite, got {}",
                    crate::core::shown(t)
                )));
            }
            for &(amp, t1, t2) in trials {
                // Python's min and max: t1 unless t2 is strictly beyond it
                let first = if t2 < t1 { t2 } else { t1 };
                let second = if t2 > t1 { t2 } else { t1 };
                let (start, stop) = (first, first + (second - first));
                let rhs = &mut it.problem.eqn.rhs;
                rhs.set_amp(amp).map_err(|e| (0.0, t_end, e))?;
                let cuts =
                    segments::breakpoints("EPSGpair", start, stop, t_end, &[]).map_err(short)?;
                let held = if segments::pre_stimulus_is_quiet(&cuts, start, stop) {
                    prefix(cuts[0])?.into()
                } else {
                    None
                };
                let (t0, y) = match held {
                    Some(y) => (cuts[0], y),
                    None => (0.0, gather(y0.len(), y0.iter().copied()).map_err(short)?),
                };
                let (pair, ninf) = ((start, stop, epsg_tau), f64::NEG_INFINITY);
                let (spiked, _, t_last) =
                    it.pair_respond(&y, (t0, t_end), tols, stops, pair, ninf)?;
                out.push((spiked, t_last));
            }
            Ok(out)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tests::{
        events_model, events_table, model, pair_model, state, step_model, synaptic_model,
    };
    use crate::core::tree_jac_sparsity;

    #[test]
    fn a_fallible_copy_of_a_model_is_its_clone() {
        // `or_undo` keeps one for every search: field for field the clone
        for rhs in [
            model(),
            pair_model(0.5),
            events_model(1.0),
            synaptic_model(0),
        ] {
            let copy = Model::try_clone(&rhs).unwrap();
            assert_eq!(format!("{copy:?}"), format!("{:?}", rhs.clone()));
        }
    }

    #[test]
    fn a_search_that_fails_still_puts_the_stimulus_back() {
        // the copy `or_undo` keeps is now `try_clone`'s
        let mut it = Integrator::new(pair_model(0.5)).unwrap();
        let before = format!("{:?}", it.problem.eqn.rhs);
        let failed: Result<(), RunError> = it.or_undo((0.0, 1.0), |it| {
            it.problem.eqn.rhs.set_amp(7.0).unwrap();
            Err((0.0, 1.0, CoreError::Other("no".into())))
        });
        assert!(failed.is_err());
        assert_eq!(format!("{:?}", it.problem.eqn.rhs), before);
    }

    const N: usize = 7 * 45;
    const TOL: f64 = 1e-8;

    fn row(r: &Run, i: usize) -> &[f64] {
        &r.y[i * N..(i + 1) * N]
    }

    #[test]
    fn what_does_not_fit_is_an_error() {
        let mut v = vec![1.0];
        append(&mut v, &[2.0, 3.0]).unwrap();
        assert_eq!(v, [1.0, 2.0, 3.0]);
        let e = no_memory(1 << 20).to_string();
        assert_eq!(
            e,
            "Unable to allocate 8.000 MiB for an array of 1048576 floats"
        );
        assert!(e.starts_with(NO_MEMORY));
    }

    /// x[col] - x[0] at every output row.
    fn diff(r: &Run, col: usize) -> Vec<f64> {
        (0..r.t.len())
            .map(|i| row(r, i)[col] - row(r, i)[0])
            .collect()
    }

    fn run(it: &mut Integrator, y0: &[f64], t1: f64, max_step: f64, ev: &Events) -> Run {
        it.run(y0, 0.0, t1, TOL, TOL, max_step, H0, ev).unwrap()
    }

    #[test]
    fn setting_the_amplitude_is_building_with_it() {
        // a search's probes (smallest_crossing) change only the amplitude
        let ev = Events::default();
        let mut set = Integrator::new(step_model(1.0)).unwrap();
        set.problem.eqn.rhs.set_amp(3.0).unwrap();
        let mut built = Integrator::new(step_model(3.0)).unwrap();
        let got = run(&mut set, &state(), 5.0, 1.0, &ev);
        assert_eq!(got, run(&mut built, &state(), 5.0, 1.0, &ev));
        // an event table's peaks are rescaled from the table (PR 14b's trains)
        let mut set = Integrator::new(events_model(1.0)).unwrap();
        set.problem.eqn.rhs.set_amp(3.0).unwrap();
        let mut built = Integrator::new(events_model(3.0)).unwrap();
        let got = run(&mut set, &state(), 7.0, 1.0, &ev);
        assert_eq!(got, run(&mut built, &state(), 7.0, 1.0, &ev));
        assert!(synaptic_model(0).set_amp(3.0).is_err());
    }

    #[test]
    fn moving_the_second_epsg_is_building_with_it() {
        // a delay search's probes (delay_crossing) change only the pair's stop
        let ev = Events::default();
        let stop = 5.0 + 0.7;
        let mut set = Integrator::new(pair_model(0.2)).unwrap();
        set.problem.eqn.rhs.set_pair(5.0, stop).unwrap();
        let mut built = Integrator::new(pair_model(stop - 5.0)).unwrap();
        let got = run(&mut set, &state(), 10.0, 1.0, &ev);
        assert_eq!(got, run(&mut built, &state(), 10.0, 1.0, &ev));
        assert!(step_model(1.0).set_pair(5.0, stop).is_err());
    }

    #[test]
    fn setting_the_events_is_building_with_them() {
        // trial_spikes' trials (event_trial) change only the event table; at
        // I = 3, so a table that dropped the run's amplitude would differ (#219)
        let ev = Events::default();
        let mut other = events_table();
        (other.t, other.k) = (vec![6.0, 5.1, 0.0], vec![2, 0, 30]);
        let mut set = Integrator::new(events_model(3.0)).unwrap();
        set.problem.eqn.rhs.set_events(&other).unwrap();
        let mut built = Integrator::new(events_model(3.0)).unwrap();
        let want = run(&mut built, &state(), 7.0, 1.0, &ev);
        assert_ne!(run(&mut set, &state(), 7.0, 1.0, &ev), want);
        set.problem.eqn.rhs.set_events(&events_table()).unwrap();
        assert_eq!(run(&mut set, &state(), 7.0, 1.0, &ev), want);
        // a trial reads the same after another trial's table
        let stops = (
            Spike {
                axon_col: 2,
                factor: 20.0,
                base: None,
            },
            true,
        );
        let tols = (TOL, TOL, 1.0);
        let trial = |it: &mut Integrator| {
            it.event_trial(
                &events_table(),
                &state(),
                10.0,
                tols,
                stops,
                |_| Ok(state()),
            )
            .unwrap()
        };
        let want = trial(&mut built);
        set.problem.eqn.rhs.set_events(&other).unwrap();
        assert_eq!(trial(&mut set), want);
        other.k[0] = 45;
        assert!(set.problem.eqn.rhs.set_events(&other).is_err());
        assert!(step_model(1.0).set_events(&other).is_err());
    }

    #[test]
    fn integrator_is_send() {
        // not Sync (diffsol keeps RefCell scratch space): the binding holds
        // it in a Mutex
        fn check<T: Send>() {}
        check::<Integrator>();
    }

    #[test]
    fn the_chain_pattern_has_943_entries() {
        let it = Integrator::new(model()).unwrap();
        assert_eq!(it.nnz(), 943);
        assert_eq!(it.nstates(), N);
    }

    #[test]
    fn a_synaptic_input_off_the_soma_adds_no_entry() {
        // the input drives its own compartment, a diagonal entry already
        for k in 0..3 {
            assert_eq!(Integrator::new(synaptic_model(k)).unwrap().nnz(), 943);
        }
    }

    #[test]
    fn a_run_starts_at_y0_and_ends_on_t1_exactly() {
        let mut it = Integrator::new(model()).unwrap();
        let y0 = state();
        let r = it
            .run(&y0, 0.25, 7.3, TOL, TOL, 1.0, H0, &Events::default())
            .unwrap();
        assert!(!r.stopped);
        assert_eq!(r.y.len(), r.t.len() * N);
        assert_eq!((r.t[0], row(&r, 0)), (0.25, &y0[..]));
        assert_eq!(*r.t.last().unwrap(), 7.3);
        assert!(r.t.windows(2).all(|w| w[0] < w[1]));
        assert!(r.y.iter().all(|v| v.is_finite()));
        // the same build serves a second run unchanged
        let again = it
            .run(&y0, 0.25, 7.3, TOL, TOL, 1.0, H0, &Events::default())
            .unwrap();
        assert_eq!(again, r);
    }

    /// `_solve.integrate`'s loop by hand: `run` per segment, joined.
    fn chained(it: &mut Integrator, y0: &[f64], edges: &[f64], ev: &Events) -> Run {
        let mut out = it
            .run(y0, edges[0], edges[1], TOL, TOL, 0.5, H0, ev)
            .unwrap();
        for w in edges[1..].windows(2) {
            if out.stopped {
                break;
            }
            let y = out.y[out.y.len() - N..].to_vec();
            let seg = it.run(&y, w[0], w[1], TOL, TOL, 0.5, H0, ev).unwrap();
            out.t.extend_from_slice(&seg.t[1..]);
            out.y.extend_from_slice(&seg.y[N..]);
            out.stopped = seg.stopped;
        }
        out
    }

    #[test]
    fn run_segments_is_run_per_segment_joined() {
        let edges = [0.0, 0.3, 1.0, 2.5, 5.0];
        let mut it = Integrator::new(step_model(-5000.0)).unwrap();
        let y0 = state();
        let free = Events::default();
        let want = chained(&mut it, &y0, &edges, &free);
        let got = it
            .run_segments(&y0, &edges, TOL, TOL, 0.5, H0, &free)
            .unwrap();
        assert_eq!(got, want);
        assert_eq!(*got.t.last().unwrap(), 5.0);
        // a spike stops the run inside a segment, and no later one runs
        let d = diff(&want, 10);
        let max = d.iter().copied().fold(f64::MIN, f64::max);
        let spike = Events {
            spike: Some(Spike {
                axon_col: 10,
                factor: 0.5 * (d[0] + max),
                base: None,
            }),
            settled: None,
        };
        let want = chained(&mut it, &y0, &edges, &spike);
        let got = it
            .run_segments(&y0, &edges, TOL, TOL, 0.5, H0, &spike)
            .unwrap();
        assert!(got.stopped && *got.t.last().unwrap() < 5.0);
        assert_eq!(got, want);
    }

    #[test]
    fn the_decision_is_spikes_test_and_the_peak() {
        let spike = Spike {
            axon_col: 1,
            factor: 20.0,
            base: None,
        };
        let run = |t_last: f64, rows: &[[f64; 2]]| Run {
            t: (0..rows.len())
                .map(|i| i as f64 * t_last / (rows.len() - 1) as f64)
                .collect(),
            y: rows.concat(),
            stopped: false,
        };
        let up = [[0.0, 2.0], [-1.0, 25.0], [-2.0, 18.0]];
        assert_eq!(run(5.0, &up).decision(2, &spike, 8.0), (true, 26.0));
        // reaching t_end is no spike, whatever the margin
        assert!(!run(8.0, &up).decision(2, &spike, 8.0).0);
        // the test is strict, at 0.75 * factor
        let at = [[0.0, 0.0], [0.0, 15.0]];
        assert_eq!(run(5.0, &at).decision(2, &spike, 8.0), (false, 15.0));
        let nan = [[0.0, f64::NAN], [0.0, 30.0]];
        assert!(run(5.0, &nan).decision(2, &spike, 8.0).1.is_nan());
    }

    #[test]
    fn run_segments_names_the_segment_that_fails() {
        let mut it = Integrator::new(model()).unwrap();
        let (a, b, e) = it
            .run_segments(
                &state(),
                &[0.0, 1.0, 1.0],
                TOL,
                TOL,
                0.5,
                H0,
                &Events::default(),
            )
            .unwrap_err();
        assert_eq!((a, b), (1.0, 1.0));
        assert!(
            e.to_string().starts_with("need t0 < t1"),
            "{}",
            e.to_string()
        );
    }

    #[test]
    fn a_stopped_run_fails_and_the_next_one_is_whole() {
        use std::cell::Cell;
        thread_local!(static LEFT: Cell<u32> = const { Cell::new(0) });
        fn stop() -> bool {
            LEFT.set(LEFT.get().saturating_sub(1));
            LEFT.get() == 0
        }
        let mut it = Integrator::new(model()).unwrap().with_stop(stop);
        let y0 = state();
        let (edges, ev) = ([0.0, 5.0, 10.0], Events::default());
        let mut run = |left| {
            LEFT.set(left);
            it.run_segments(&y0, &edges, 1e-6, 1e-8, 0.5, H0, &ev)
        };
        let whole = run(u32::MAX).unwrap();
        assert_eq!(run(3), Err((0.0, 5.0, CoreError::Other(STOPPED.into()))));
        let last = whole.t.len() as u32 - 1; // one step per row but the first
        assert_eq!(
            run(last),
            Err((5.0, 10.0, CoreError::Other(STOPPED.into())))
        );
        assert_eq!(run(last + 1).unwrap(), whole);
    }

    #[test]
    fn a_stopped_or_failed_call_leaves_the_stimulus_as_it_was() {
        use std::cell::Cell;
        thread_local!(static LEFT: Cell<u32> = const { Cell::new(u32::MAX) });
        fn stop() -> bool {
            LEFT.set(LEFT.get() - 1);
            LEFT.get() == 0
        }
        type Call<'a> = &'a dyn Fn(&mut Integrator, bool) -> bool;
        let (y0, t_end, tols) = (state(), 8.0, (1e-6, 1e-6, 1.0));
        let spike = Spike {
            axon_col: 10,
            factor: 1e3, // no run spikes
            base: None,
        };
        let ev = Events {
            spike: Some(spike),
            settled: None,
        };
        let edges = [0.0, t_end, t_end]; // the last segment fails
        let (pair, low) = ((0.2, 0.2), f64::NEG_INFINITY);
        let refused = |b: f64| Err((0.0, b, CoreError::Other("busy".into())));
        // each method, with an error after its first change if asked to fail
        let search = |it: &mut Integrator, fail, scan| {
            let (edges, search) = (&edges[..2 + usize::from(fail)], (7.0, 1e3, 0.5, 1.25));
            it.smallest_crossing(&y0, edges, tols, &ev, low, search, (scan, false))
                .is_err()
        };
        let smallest: Call = &|it, fail| search(it, fail, false);
        let lowest: Call = &|it, fail| search(it, fail, true);
        let halving: Call = &|it, fail| {
            it.halving(&y0, &edges[..2 + usize::from(fail)], tols, &ev, (7.0, 0.5))
                .is_err()
        };
        let delay: Call = &|it, fail| {
            let t0 = if fail { 4.0 } else { 5.0 }; // 4: not the pair's prefix
            let (stops, pair) = ((spike, false), (5.0, pair));
            it.delay_crossing(&y0, (t0, t_end), tols, stops, pair, low, (0.5, 0.1))
                .is_err()
        };
        let pairs: Call = &|it, fail| {
            // the second trial's prefix is refused
            let prefix = |b| {
                if fail && b > 6.5 {
                    refused(b)
                } else {
                    Ok(y0.clone())
                }
            };
            let trials = [(7.0, 6.0, 6.5), (9.0, 7.0, 7.5)];
            it.pair_trials(&y0, t_end, tols, (spike, true), pair, &trials, prefix)
                .is_err()
        };
        let one = |t: f64, k: i64| {
            let mut table = events_table();
            (table.t, table.k) = (vec![t, t, t], vec![k, 0, 30]);
            table
        };
        let refusing: Call = &|it, fail| {
            let prefix = |b| {
                if fail && b > 6.5 {
                    refused(b)
                } else {
                    Ok(y0.clone())
                }
            };
            let tables = [one(6.0, 2), one(7.0, 2)];
            it.event_trials(tables, &y0, t_end, tols, (spike, true), prefix)
                .is_err()
        };
        let bad_table: Call = &|it, fail| {
            let tables = [one(6.0, 2), one(7.0, if fail { 45 } else { 2 })];
            it.event_trials(tables, &y0, t_end, tols, (spike, true), |_| Ok(y0.clone()))
                .is_err()
        };
        let built = |rhs: MultiRhs, held: bool| {
            let mut it = Integrator::new(rhs).unwrap().with_stop(stop);
            if held {
                it.hold_events(1).unwrap();
            }
            it
        };
        // the next run, and one at another amplitude (which reads the held)
        let next = |it: &mut Integrator| {
            LEFT.set(u32::MAX);
            let first = run(it, &y0, t_end, 1.0, &Events::default());
            it.problem.eqn.rhs.set_amp(2.5).unwrap();
            (first, run(it, &y0, t_end, 1.0, &Events::default()))
        };
        for (name, call, rhs, held) in [
            ("smallest_crossing", smallest, step_model(1.0), false),
            ("lowest_crossing", lowest, step_model(1.0), false),
            ("halving", halving, step_model(1.0), false),
            ("delay_crossing", delay, pair_model(1.0), false),
            ("pair_trials", pairs, pair_model(1.0), false),
            ("event_trials, refused", refusing, events_model(3.0), true),
            (
                "event_trials, bad table",
                bad_table,
                events_model(3.0),
                true,
            ),
        ] {
            let want = next(&mut built(rhs.clone(), held));
            let mut it = built(rhs.clone(), held);
            LEFT.set(u32::MAX);
            assert!(!call(&mut it, false), "{name}");
            let asked = u32::MAX - LEFT.get();
            assert!(next(&mut it) != want, "{name}: changes nothing");
            for left in [1, asked / 2, asked] {
                let mut it = built(rhs.clone(), held);
                LEFT.set(left);
                assert!(call(&mut it, false), "{name}: not stopped at {left}");
                assert!(next(&mut it) == want, "{name}: stopped at {left}");
            }
            let mut it = built(rhs, held);
            LEFT.set(u32::MAX);
            assert!(call(&mut it, true), "{name}: no error");
            assert!(next(&mut it) == want, "{name}: failed");
        }
    }

    #[test]
    fn a_trial_with_an_onset_that_is_no_time_is_refused() {
        // #435: (False, t_end) came back, a resting run's answer
        let (y0, t_end, tols) = (state(), 8.0, (1e-6, 1e-6, 1.0));
        let spike = Spike {
            axon_col: 10,
            factor: 1.0,
            base: None,
        };
        let stops = (spike, true);
        let prefix = |_| -> Result<Vec<f64>, RunError> { panic!("no run is made") };
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut it = Integrator::new(pair_model(1.0)).unwrap();
            for trial in [(7.0, bad, 6.0), (7.0, 6.0, bad)] {
                // the bad trial is the second: the first is not run either
                let trials = [(7.0, 6.0, 6.5), trial];
                let got = it.pair_trials(&y0, t_end, tols, stops, (0.2, 0.2), &trials, prefix);
                let (a, b, e) = got.unwrap_err();
                assert_eq!((a, b), (0.0, t_end));
                assert!(
                    e.to_string()
                        .starts_with("every onset of a pair must be finite"),
                    "{e}"
                );
            }
            let mut it = Integrator::new(events_model(3.0)).unwrap();
            let mut table = events_table();
            table.t[2] = bad;
            let got = it.event_trials([table], &y0, t_end, tols, stops, prefix);
            let (_, _, e) = got.unwrap_err();
            assert!(
                e.to_string()
                    .starts_with("every event onset must be finite"),
                "{e}"
            );
        }
    }

    #[test]
    fn max_step_bounds_every_step() {
        let mut it = Integrator::new(model()).unwrap();
        let r = run(&mut it, &state(), 0.5, 0.005, &Events::default());
        assert!(r.t.len() > 100);
        assert!(r.t.windows(2).all(|w| w[1] - w[0] <= 0.005 + 1e-12));
        assert_eq!(*r.t.last().unwrap(), 0.5);
    }

    #[test]
    fn the_newton_failure_limit_is_per_step() {
        // an IPSG on the axon every 3 ms, with no breakpoint at the onsets:
        // most cost a Newton failure the step recovers from, 7 in the run
        let mut table = events_table();
        let each = |v: f64| vec![v; 10];
        table.t = (1..=10).map(|i| 3.0 * f64::from(i)).collect();
        table.k = vec![10; 10];
        (table.g, table.e_rev) = (each(30.0), each(-80.0));
        (table.rise, table.decay) = (each(0.28), each(1.5));
        table.inv_peak = each(2.5);
        let mut it = Integrator::new(events_model(3.0)).unwrap();
        it.problem.eqn.rhs.set_events(&table).unwrap();
        let mut solve = |limit: usize| {
            it.problem.ode_options.max_nonlinear_solver_failures = limit;
            let ev = Events::default();
            it.run(&state(), 0.0, 33.0, TOL, TOL, 1.0, H0, &ev)
        };
        let free = solve(usize::MAX).unwrap();
        assert_eq!(solve(2).unwrap(), free);
        // one step still cannot pass it
        let e = solve(0).map(|r| r.t.len()).unwrap_err();
        assert!(
            e.to_string().contains("nonlinear solver failures (1)"),
            "{}",
            e.to_string()
        );
    }

    #[test]
    fn a_spike_root_stops_on_the_crossing() {
        // the hyperpolarised soma lets x[10] - x[0] rise
        let mut it = Integrator::new(step_model(-5000.0)).unwrap();
        let y0 = state();
        let free = run(&mut it, &y0, 5.0, 0.5, &Events::default());
        let d = diff(&free, 10);
        let max = d.iter().copied().fold(f64::MIN, f64::max);
        assert!(max > d[0] + 1.0, "no rise to stop on: {} -> {max}", d[0]);
        let factor = 0.5 * (d[0] + max);
        let spike = Spike {
            axon_col: 10,
            factor,
            base: None,
        };
        let ev = Events {
            spike: Some(spike),
            settled: None,
        };
        let r = run(&mut it, &y0, 5.0, 0.5, &ev);
        assert!(r.stopped);
        let t_root = *r.t.last().unwrap();
        let last = row(&r, r.t.len() - 1);
        assert!((last[10] - last[0] - factor).abs() < 1e-9);
        // the event-free run crosses between the same two steps
        let k = d.iter().position(|v| *v >= factor).unwrap();
        assert!(free.t[k - 1] <= t_root && t_root <= free.t[k]);
        // up to the stop the two runs are the same steps
        assert_eq!(r.t[..r.t.len() - 1], free.t[..r.t.len() - 1]);
    }

    #[test]
    fn a_settled_root_stops_after_t_off() {
        // every V above its rest: all fall from the start
        let mut y0 = state();
        y0[..45].iter_mut().for_each(|v| *v = -55.0);
        let mut it = Integrator::new(model()).unwrap();
        let settled = Settled::new(1.0, 2, 1e9);
        let ev = Events {
            spike: None,
            settled: Some(settled),
        };
        let r = run(&mut it, &y0, 4.0, 0.5, &ev);
        assert!(r.stopped);
        let t_stop = *r.t.last().unwrap();
        assert!((1.0..4.0).contains(&t_stop), "stopped at {t_stop}");
        // the condition holds where it stopped
        let mut dx = vec![0.0; N];
        model().eval(t_stop, row(&r, r.t.len() - 1), &mut dx);
        assert!(dx[..45].iter().all(|v| *v < 0.0));
        assert!(dx[2] <= dx[0]);
    }

    #[test]
    fn a_falling_crossing_does_not_stop_the_run() {
        // x[10] starts 30 mV above its neighbours and relaxes
        let mut it = Integrator::new(model()).unwrap();
        let mut y0 = state();
        y0[10] += 30.0;
        let free = run(&mut it, &y0, 2.0, 0.5, &Events::default());
        let d = diff(&free, 10);
        let min = d.iter().copied().fold(f64::MAX, f64::min);
        assert!(min < d[0] - 0.1, "no fall to cross: {} -> {min}", d[0]);
        let spike = Spike {
            axon_col: 10,
            factor: 0.5 * (d[0] + min),
            base: None,
        };
        let ev = Events {
            spike: Some(spike),
            settled: None,
        };
        let r = run(&mut it, &y0, 2.0, 0.5, &ev);
        assert!(!r.stopped);
        assert_eq!(r.t, free.t);
    }

    /// The relaxing x[10] of `a_falling_crossing_does_not_stop_the_run`:
    /// its y0 and event-free run.
    fn relaxing(it: &mut Integrator, t1: f64, max_step: f64, h0: f64) -> (Vec<f64>, Run) {
        let mut y0 = state();
        y0[10] += 30.0;
        let free = it
            .run(&y0, 0.0, t1, TOL, TOL, max_step, h0, &Events::default())
            .unwrap();
        (y0, free)
    }

    /// A spike event that `r` crosses, falling, inside its step k.
    fn falling_in_step(r: &Run, k: usize) -> Events {
        let d = diff(r, 10);
        assert!(d[k] < d[k - 1], "step {k} does not fall");
        let spike = Spike {
            axon_col: 10,
            factor: 0.5 * (d[k - 1] + d[k]),
            base: None,
        };
        Events {
            spike: Some(spike),
            settled: None,
        }
    }

    #[test]
    fn a_falling_crossing_just_before_t1_still_ends_on_t1() {
        // diffsol returns RootFound before it shortens the next step to the
        // stop time: without a re-arm the next step passes t1 and diffsol
        // panics (StopTimeBeforeCurrentTime)
        let mut it = Integrator::new(model()).unwrap();
        let (y0, free) = relaxing(&mut it, 2.0, 0.5, H0);
        let k = free.t.len() / 2;
        let ev = falling_in_step(&free, k);
        let t1 = 0.5 * (free.t[k] + free.t[k + 1]);
        let r = it.run(&y0, 0.0, t1, TOL, TOL, 0.5, H0, &ev).unwrap();
        assert!(!r.stopped);
        assert_eq!(*r.t.last().unwrap(), t1);
        assert_eq!(r.t[..=k], free.t[..=k]);
    }

    #[test]
    fn a_falling_crossing_inside_a_hop_does_not_stop_the_run() {
        // diffsol's initial step exceeds max_step, so the first stop is
        // one max_step ahead. The crossing lies inside it.
        let (t1, cap) = (5e-5, 1e-6);
        let mut it = Integrator::new(model()).unwrap();
        let (y0, free) = relaxing(&mut it, t1, cap, 2.0 * cap);
        assert!((free.t[1] - cap).abs() < 1e-18, "no hop: {}", free.t[1]);
        let ev = falling_in_step(&free, 1);
        let r = it.run(&y0, 0.0, t1, TOL, TOL, cap, 2.0 * cap, &ev).unwrap();
        assert!(!r.stopped);
        assert_eq!(r.t, free.t);
        assert!(r.t.windows(2).all(|w| w[1] - w[0] <= cap * (1.0 + 1e-9)));
    }

    /// The analytic Jacobian of `rhs` at (t, x), and the forward-difference
    /// one this file used before it (diffsol's colouring over `jv`), as
    /// (row, column, analytic, forward difference) per pattern entry.
    fn both_jacobians(rhs: MultiRhs, x: &[f64], t: f64) -> Vec<(usize, usize, f64, f64)> {
        let it = Integrator::new(rhs).unwrap();
        let eqn = &it.problem.eqn;
        let ctx = eqn.ctx;
        let new = || M::new_from_sparsity(N, N, Some(eqn.sparsity.clone()), ctx);
        let (mut exact, mut fd) = (new(), new());
        let xv = V::from_slice(x, ctx);
        Rhs(eqn).jacobian_inplace(&xv, t, &mut exact);
        let pairs = MatrixSparsity::<M>::indices(&eqn.sparsity);
        diffsol::JacobianColoring::new(&eqn.sparsity, &pairs, ctx).jacobian_inplace(
            &Rhs(eqn),
            &xv,
            t,
            &mut fd,
        );
        let (idx, a) = exact.triplet_iter();
        let b: Vec<f64> = fd.triplet_iter().1.collect();
        idx.zip(a)
            .zip(b)
            .map(|(((r, c), a), b)| (r, c, a, b))
            .collect()
    }

    /// States off real trajectories: the chain relaxed for 4.9 ms, the
    /// fastest-rising step of a spike under a depolarising soma step, and
    /// the hyperpolarised soma 5 ms into a negative step.
    fn trajectory_states() -> Vec<(&'static str, Vec<f64>)> {
        let last = |r: &Run| row(r, r.t.len() - 1).to_vec();
        let rest = run(
            &mut Integrator::new(model()).unwrap(),
            &state(),
            4.9,
            0.5,
            &Events::default(),
        );
        let rise = run(
            &mut Integrator::new(step_model(5e4)).unwrap(),
            &state(),
            10.0,
            0.5,
            &Events::default(),
        );
        let rhs = step_model(5e4);
        let mut dx = vec![0.0; N];
        let (mut fastest, mut upstroke) = (f64::MIN, Vec::new());
        for i in 0..rise.t.len() {
            rhs.eval(rise.t[i], row(&rise, i), &mut dx);
            let slope = dx[..45].iter().copied().fold(f64::MIN, f64::max);
            if slope > fastest {
                (fastest, upstroke) = (slope, row(&rise, i).to_vec());
            }
        }
        // an upstroke rather than the step's own charging (~6 mV/ms)
        assert!(
            fastest > 100.0,
            "no spike to take a state from: {fastest} mV/ms"
        );
        let low = run(
            &mut Integrator::new(step_model(-5000.0)).unwrap(),
            &state(),
            5.0,
            0.5,
            &Events::default(),
        );
        vec![
            ("rest", last(&rest)),
            ("mid-upstroke", upstroke),
            ("hyperpolarised soma", last(&low)),
        ]
    }

    #[test]
    fn the_analytic_jacobian_matches_the_forward_differences_it_replaced() {
        // The colouring's entry (r, c) is (f_r(x + h e_c) - f_r(x)) / h with
        // h = 1e-7 (1 + max |x|) (~1e-5 here; f_r sees no other column of a
        // colour), which is the mean of J_rc over [x, x + h e_c]: J_rc(x)
        // plus a truncation h f'' / 2. That term is not small everywhere:
        // for dV/dm ~ m^4 it is 3h / (2m), ~1e-4 at a resting m ~ 0.1. So
        // the check is against the trapezoid (J(x) + J(x + h e_c)) / 2 of
        // the analytic Jacobian, which a forward difference matches to
        // O(h^2) (h^2 f''' / 12, ~(h / m)^2 ~ 1e-8 at worst) plus round-off
        // ~eps |f_r| / h (~1e-8 at 500 mV/ms). Every entry is scaled by its
        // row's largest analytic entry, so exact zeros (internodes without
        // Na) and entries near an equilibrium do not fail on round-off.
        let (mut worst_plain, mut worst) = (0.0_f64, (0.0_f64, "", "", (0, 0)));
        for (label, x) in trajectory_states() {
            let h = 1e-7 * (1.0 + x.iter().fold(0.0_f64, |a, b| a.max(b.abs())));
            for (name, rhs, t) in crate::core::tests::stim_models() {
                let (parent, child) = rhs.edges();
                let (rows, cols) = tree_jac_sparsity(45, parent, child, 6);
                // the analytic Jacobian at x + h e_c, for every column c
                let mut moved = vec![0.0; rows.len()];
                let mut at_end = vec![0.0; rows.len()];
                for c in 0..N {
                    let mut y = x.clone();
                    y[c] += h;
                    rhs.jacobian(t, &y, &mut moved);
                    for e in (0..rows.len()).filter(|&e| cols[e] == c) {
                        at_end[e] = moved[e];
                    }
                }
                let entries = both_jacobians(rhs, &x, t);
                let mut scale = vec![0.0_f64; N];
                for &(r, _, a, _) in &entries {
                    scale[r] = scale[r].max(a.abs());
                }
                for (e, (r, c, a, fd)) in entries.into_iter().enumerate() {
                    let s = scale[r].max(f64::MIN_POSITIVE);
                    worst_plain = worst_plain.max((a - fd).abs() / s);
                    let err = (0.5 * (a + at_end[e]) - fd).abs() / s;
                    if err > worst.0 {
                        worst = (err, name, label, (r, c));
                    }
                    assert!(
                        err < 1e-7,
                        "{name}, {label}: ({r}, {c}) {a} vs {fd} ({err:e})"
                    );
                }
            }
        }
        eprintln!(
            "forward differences: worst {worst_plain:e} against J(x), {:e} against \
             the trapezoid ({}, {}, entry {:?})",
            worst.0, worst.1, worst.2, worst.3
        );
    }

    #[test]
    fn the_analytic_jacobian_fills_exactly_the_tree_pattern() {
        // diffsol's matrix has tree_jac_sparsity's entries, in its order,
        // and the analytic values reach every one of them
        let rhs = model();
        let (parent, child) = rhs.edges();
        let (rows, cols) = tree_jac_sparsity(45, parent, child, 6);
        let mut values = vec![0.0; rows.len()];
        rhs.jacobian(5.1, &state(), &mut values);
        let entries = both_jacobians(rhs, &state(), 5.1);
        let got: Vec<(usize, usize)> = entries.iter().map(|&(r, c, ..)| (r, c)).collect();
        let want: Vec<(usize, usize)> = rows.into_iter().zip(cols).collect();
        assert_eq!(got, want);
        let filled: Vec<f64> = entries.iter().map(|e| e.2).collect();
        assert_eq!(filled, values);
    }

    /// A fixed matrix as the linear operator a solver is handed.
    struct Fixed(M, <M as Matrix>::Sparsity, C);

    impl LinearOp for Fixed {
        type T = f64;
        type V = V;
        type M = M;
        type C = C;
        fn nrows(&self) -> usize {
            self.0.nrows()
        }
        fn ncols(&self) -> usize {
            self.0.ncols()
        }
        fn context(&self) -> &C {
            &self.2
        }
        fn matrix_inplace(&self, y: &mut M) {
            y.copy_from(&self.0);
        }
        fn sparsity(&self) -> Option<<M as Matrix>::Sparsity> {
            Some(self.1.clone())
        }
    }

    /// I - cJ of `rhs` at (t, x), on the pattern's entries plus `extra`
    /// (each 0.25), as the operator diffsol hands over.
    fn newton_matrix(rhs: MultiRhs, x: &[f64], t: f64, c: f64, extra: &[(usize, usize)]) -> Fixed {
        let ns = rhs.nstates();
        let it = Integrator::new(rhs).unwrap();
        let eqn = &it.problem.eqn;
        let ctx = eqn.ctx;
        let mut jac = M::new_from_sparsity(ns, ns, Some(eqn.sparsity.clone()), ctx);
        Rhs(eqn).jacobian_inplace(&V::from_slice(x, ctx), t, &mut jac);
        let (idx, vals) = jac.triplet_iter();
        let mut pairs: Vec<(usize, usize)> = idx.collect();
        let mut values: Vec<f64> = pairs
            .iter()
            .zip(vals)
            .map(|(&(r, k), v)| f64::from(r == k) - c * v)
            .collect();
        for &p in extra {
            pairs.push(p);
            values.push(0.25);
        }
        let a = M::try_from_triplets(ns, ns, pairs.clone(), values, ctx).unwrap();
        let sparsity =
            <<M as Matrix>::Sparsity as MatrixSparsity<M>>::try_from_indices(ns, ns, pairs)
                .unwrap();
        Fixed(a, sparsity, ctx)
    }

    /// The solutions of A x = b by `TreeLu` and by faer, for a fixed b,
    /// and A^T x = b by both; and whether `TreeLu` used faer.
    fn both_solves(op: &Fixed) -> ([Vec<f64>; 4], bool) {
        let mut tree = TreeLu::default();
        tree.set_sparsity(op);
        tree.set_linearisation(op);
        let mut faer = FaerSparseLU::<f64>::default();
        faer.set_sparsity(op);
        faer.set_linearisation(op);
        // a fixed b with entries of both signs and several magnitudes
        let b: Vec<f64> = (0..op.0.nrows())
            .map(|k| ((k * 7919) % 101) as f64 / 7.0 - 7.0)
            .collect();
        let solve = |transpose: bool, by_tree: bool| {
            let mut x = V::from_slice(&b, op.2);
            match (by_tree, transpose) {
                (true, false) => tree.solve_in_place(&mut x),
                (true, true) => tree.solve_transpose_in_place(&mut x),
                (false, false) => faer.solve_in_place(&mut x),
                (false, true) => faer.solve_transpose_in_place(&mut x),
            }
            .unwrap();
            x.clone_as_vec()
        };
        let xs = [
            solve(false, true),
            solve(false, false),
            solve(true, true),
            solve(true, false),
        ];
        (xs, tree.use_faer)
    }

    /// max |a - b| / max |b|.
    fn rel_diff(a: &[f64], b: &[f64]) -> f64 {
        let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        a.iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
            / scale
    }

    #[test]
    fn the_tree_solve_matches_faer_on_real_newton_matrices() {
        // the resting chain, and the hyperpolarised-soma one mid-step, from
        // a short step's c to a long one's
        let mut active = state();
        active[..45]
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = -40.0 + i as f64);
        for (rhs, x, t) in [(model(), state(), 1.0), (step_model(-5000.0), active, 6.0)] {
            for c in [1e-4, 1e-2, 0.3] {
                let op = newton_matrix(rhs.clone(), &x, t, c, &[]);
                let ([tree, faer, tree_t, faer_t], used_faer) = both_solves(&op);
                assert!(!used_faer, "fell back at c = {c}");
                assert!(
                    rel_diff(&tree, &faer) < 1e-12,
                    "c = {c}: {}",
                    rel_diff(&tree, &faer)
                );
                assert!(rel_diff(&tree_t, &faer_t) < 1e-12, "c = {c}: transposed");
            }
        }
    }

    #[test]
    fn the_tree_solve_takes_the_m_gate_and_matches_faer() {
        // 8 blocks (#85): the tree reads its seventh gate off the pattern
        use crate::core::tests::m_params;
        use crate::core::StimSpec;
        let rhs = MultiRhs::new(m_params(false), &StimSpec::default()).unwrap();
        let mut x = state();
        x.extend((0..45).map(|i| 0.02 + 0.01 * i as f64));
        for c in [1e-4, 1e-2, 0.3] {
            let op = newton_matrix(rhs.clone(), &x, 1.0, c, &[]);
            let ([tree, faer, tree_t, faer_t], used_faer) = both_solves(&op);
            assert!(!used_faer, "fell back at c = {c}");
            assert!(rel_diff(&tree, &faer) < 1e-12, "c = {c}");
            assert!(rel_diff(&tree_t, &faer_t) < 1e-12, "c = {c}: transposed");
        }
    }

    #[test]
    fn the_tree_solve_takes_the_slow_h_gate_and_matches_faer() {
        // 8 or, with the M gate too, 9 blocks (#248)
        use crate::core::StimSpec;
        use crate::two_gate_h::tests::{khurana, multi_cells, multi_state};
        for (name, p, gates) in multi_cells() {
            let rhs = MultiRhs::new(p, &StimSpec::default()).unwrap();
            let rhs = rhs.with_two_gate_h(Some(khurana()));
            let x = multi_state(&rhs);
            for c in [1e-4, 1e-2, 0.3] {
                let op = newton_matrix(rhs.clone(), &x, 1.0, c, &[]);
                let mut lu = TreeLu::default();
                lu.set_sparsity(&op);
                let tree = lu.tree.as_ref().expect("the pattern is a tree");
                assert_eq!((tree.n, tree.ng), (45, gates), "{name}");
                let ([tree, faer, tree_t, faer_t], used_faer) = both_solves(&op);
                assert!(!used_faer, "{name}: fell back at c = {c}");
                assert!(rel_diff(&tree, &faer) < 1e-12, "{name}, c = {c}");
                assert!(rel_diff(&tree_t, &faer_t) < 1e-12, "{name}, c = {c}");
            }
        }
    }

    /// A chain of `n` compartments in the pattern of `model()` (soma, two
    /// AIS, then internode/node pairs), with an M current when `with_m`.
    fn chain_params(n: usize, with_m: bool) -> crate::core::Params {
        let per = |soma: f64, ais: f64, inter: f64, node: f64| -> Vec<f64> {
            (0..n)
                .map(|i| match i {
                    0 => soma,
                    1 | 2 => ais,
                    i if i % 2 == 1 => inter,
                    _ => node,
                })
                .collect()
        };
        let mut p = crate::core::tests::model_params();
        p.g_na = per(0.2, 4.0, 0.0, 4.0);
        p.g_kht = per(0.1, 0.0, 0.0, 0.0);
        p.g_klt = per(1.55, 1.55, 0.0, 1.55);
        p.g_h = per(0.02, 0.02, 0.0, 0.0);
        p.g_lk = per(0.0005, 0.0005, 0.0002, 0.05);
        p.vlk = (0..n).map(|i| -65.0 - 0.05 * i as f64).collect();
        p.na_vhalf = vec![62.5; n];
        p.cap = (0..n).map(|i| 1.0 + 0.01 * i as f64).collect();
        p.sa = per(8750.0, 200.0, 207.3, 2.07);
        p.g_ax = (0..n - 1)
            .map(|e| 2.0e-8 * (1.0 + 0.05 * e as f64))
            .collect();
        p.parent = (0..n as i64 - 1).collect();
        p.child = (1..n as i64).collect();
        p.g_m = with_m.then(|| per(0.05, 1.55, 0.0, 0.8));
        p
    }

    #[test]
    fn the_tree_reads_its_gate_count_when_both_divide_the_state() {
        // 8 n is a multiple of 7 for n = 49 and 56, and 7 n of 8 for
        // n = 56: the tree must still find 7 gates with M and 6 without,
        // and solve as faer does (finding 6 of #176's first review)
        use crate::core::StimSpec;
        for (n, with_m) in [(49, true), (56, true), (56, false), (48, false)] {
            let rhs = MultiRhs::new(chain_params(n, with_m), &StimSpec::default()).unwrap();
            let ng = if with_m { 7 } else { 6 };
            assert_eq!(rhs.nstates(), (ng + 1) * n);
            let x: Vec<f64> = (0..rhs.nstates())
                .map(|j| {
                    if j < n {
                        -75.0 + 0.7 * (j % 45) as f64
                    } else {
                        0.05 + 0.9 * ((j * 37 % 101) as f64 / 100.0)
                    }
                })
                .collect();
            for c in [1e-4, 1e-2, 0.3] {
                let op = newton_matrix(rhs.clone(), &x, 1.0, c, &[]);
                let mut lu = TreeLu::default();
                lu.set_sparsity(&op);
                let tree = lu.tree.as_ref().expect("the pattern is a tree");
                assert_eq!((tree.n, tree.ng), (n, ng), "n = {n}, M {with_m}");
                let ([tree, faer, tree_t, faer_t], used_faer) = both_solves(&op);
                assert!(!used_faer, "n = {n}, M {with_m}: fell back at c = {c}");
                assert!(rel_diff(&tree, &faer) < 1e-12, "n = {n}, c = {c}");
                assert!(rel_diff(&tree_t, &faer_t) < 1e-12, "n = {n}, c = {c}");
            }
        }
    }

    #[test]
    fn a_native_run_with_the_m_gate_ends_on_t1() {
        use crate::core::tests::m_params;
        use crate::core::StimSpec;
        let rhs = MultiRhs::new(m_params(false), &StimSpec::default()).unwrap();
        let ns = rhs.nstates();
        let mut it = Integrator::new(rhs.clone()).unwrap();
        assert_eq!(it.nstates(), ns);
        let mut y0 = state();
        y0.extend((0..45).map(|_| 0.05));
        let r = it
            .run(&y0, 0.0, 2.0, 1e-8, 1e-8, 0.5, H0, &Events::default())
            .unwrap();
        assert_eq!(*r.t.last().unwrap(), 2.0);
        assert_eq!(r.y.len(), r.t.len() * ns);
        assert!(r.y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn an_off_pattern_matrix_goes_to_faer() {
        // a gate coupled to another compartment's V, and a V cycle
        for extra in [(45, 1), (0, 2)] {
            let op = newton_matrix(model(), &state(), 1.0, 1e-2, &[extra, (extra.1, extra.0)]);
            let before = tree_lu_fallbacks();
            let ([tree, faer, tree_t, faer_t], used_faer) = both_solves(&op);
            assert!(used_faer, "{extra:?} was taken as the pattern");
            assert!(tree_lu_fallbacks() > before);
            assert_eq!((tree, tree_t), (faer, faer_t));
        }
    }

    #[test]
    fn a_vanishing_tree_pivot_goes_to_faer() {
        // the leaf compartment 44: no V diagonal and no gate feedback, so
        // its pivot is 0 while faer's pivoting still solves
        let mut op = newton_matrix(model(), &state(), 1.0, 1e-2, &[]);
        let (idx, vals) = op.0.triplet_iter();
        let pairs: Vec<(usize, usize)> = idx.collect();
        let values: Vec<f64> = pairs
            .iter()
            .zip(vals)
            .map(|(&(r, c), v)| {
                if r == 44 && (c == 44 || c >= 45) {
                    0.0
                } else {
                    v
                }
            })
            .collect();
        op.0 = M::try_from_triplets(N, N, pairs, values, op.2).unwrap();
        let ([tree, faer, ..], used_faer) = both_solves(&op);
        assert!(used_faer);
        assert_eq!(tree, faer);
    }

    #[test]
    fn a_tree_pivot_that_cancels_below_the_floor_goes_to_faer() {
        // leaf 44's pivot is its V diagonal less its gates' share
        // sum_g a[44,g] a[g,44] / a[g,g]; with the diagonal set to that share
        // times (1 + r), the pivot keeps a fraction ~r of the diagonal. Under
        // the floor (r = 1e-6) most of its digits are lost to cancellation and
        // the solve goes to faer; above it (r = 1e-2) the tree keeps it.
        let base = newton_matrix(model(), &state(), 1.0, 1e-2, &[]);
        let (idx, vals) = base.0.triplet_iter();
        let pairs: Vec<(usize, usize)> = idx.collect();
        let vals: Vec<f64> = vals.collect();
        let at = |r: usize, c: usize| {
            pairs
                .iter()
                .position(|&p| p == (r, c))
                .map_or(0.0, |e| vals[e])
        };
        let gates: Vec<usize> = (45..N).filter(|c| c % 45 == 44).collect();
        let share: f64 = gates
            .iter()
            .map(|&g| at(44, g) * at(g, 44) / at(g, g))
            .sum();
        assert!(share.abs() > 1e-3, "leaf 44's gates share {share:e}");
        for (r, want_faer) in [(1e-6, true), (1e-2, false)] {
            let mut op = newton_matrix(model(), &state(), 1.0, 1e-2, &[]);
            let values: Vec<f64> = pairs
                .iter()
                .zip(&vals)
                .map(|(&p, &v)| if p == (44, 44) { share * (1.0 + r) } else { v })
                .collect();
            op.0 = M::try_from_triplets(N, N, pairs.clone(), values, op.2).unwrap();
            let ([tree, faer, tree_t, faer_t], used_faer) = both_solves(&op);
            assert_eq!(used_faer, want_faer, "pivot fraction {r:e}");
            if want_faer {
                assert_eq!((tree, tree_t), (faer, faer_t));
            } else {
                assert!(rel_diff(&tree, &faer) < 1e-9 && rel_diff(&tree_t, &faer_t) < 1e-9);
            }
        }
    }

    // --- the two-compartment model -------------------------------------------

    use crate::core::tests::gating;
    use crate::two::tests::{params, spec};
    use crate::two::{TwoStimSpec, NSTATES};

    fn two(loc: f64, s: &TwoStimSpec) -> TwoCptRhs {
        TwoCptRhs::new(params(loc), gating(), s).unwrap()
    }

    fn two_y0(v1: f64, v2: f64) -> Vec<f64> {
        let mut y0 = vec![0.3; NSTATES];
        (y0[0], y0[1]) = (v1, v2);
        y0
    }

    /// x[1] - x[0] at every output row of a two-compartment run.
    fn two_diff(r: &Run) -> Vec<f64> {
        r.y.chunks(NSTATES).map(|x| x[1] - x[0]).collect()
    }

    #[test]
    fn a_two_compartment_run_ends_on_t1_exactly() {
        let mut it = Integrator::new(two(1.0, &spec("EPSGpair", 5.0, 5.2, 100.0))).unwrap();
        assert_eq!((it.nstates(), it.nnz()), (NSTATES, 31));
        let y0 = two_y0(-68.0, -68.0);
        let r = it
            .run(&y0, 0.0, 8.0, TOL, TOL, 0.1, H0, &Events::default())
            .unwrap();
        assert!(!r.stopped);
        assert_eq!(r.y.len(), r.t.len() * NSTATES);
        assert_eq!((r.t[0], &r.y[..NSTATES]), (0.0, &y0[..]));
        assert_eq!(*r.t.last().unwrap(), 8.0);
        assert!(r
            .t
            .windows(2)
            .all(|w| w[0] < w[1] && w[1] - w[0] <= 0.1 + 1e-12));
        assert!(r.y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_two_compartment_spike_root_stops_on_the_crossing() {
        // an EPSG into the axon lifts V2 above V1
        let mut it = Integrator::new(two(2.0, &spec("EPSG", 1.0, 10.0, 100.0))).unwrap();
        let y0 = two_y0(-68.0, -68.0);
        let free = it
            .run(&y0, 0.0, 3.0, TOL, TOL, 0.1, H0, &Events::default())
            .unwrap();
        let d = two_diff(&free);
        let max = d.iter().copied().fold(f64::MIN, f64::max);
        assert!(max > d[0] + 1.0, "no rise to stop on: {} -> {max}", d[0]);
        let factor = 0.5 * (d[0] + max);
        let ev = Events {
            spike: Some(Spike {
                axon_col: 1,
                factor,
                base: None,
            }),
            settled: None,
        };
        let r = it.run(&y0, 0.0, 3.0, TOL, TOL, 0.1, H0, &ev).unwrap();
        assert!(r.stopped);
        assert!((two_diff(&r).last().unwrap() - factor).abs() < 1e-9);
        let n = r.t.len() - 1;
        assert_eq!(r.t[..n], free.t[..n]);
    }

    #[test]
    fn a_two_compartment_settled_root_tests_both_voltages() {
        // both V above rest with no input: both fall from the start
        let rhs = two(1.0, &TwoStimSpec::default());
        let mut it = Integrator::new(rhs.clone()).unwrap();
        let settled = Settled::new(1.0, 1, 1e9);
        let ev = Events {
            spike: None,
            settled: Some(settled),
        };
        let r = it
            .run(&two_y0(-55.0, -55.0), 0.0, 4.0, TOL, TOL, 0.5, H0, &ev)
            .unwrap();
        assert!(r.stopped);
        let t_stop = *r.t.last().unwrap();
        assert!((1.0..4.0).contains(&t_stop), "stopped at {t_stop}");
        let mut dx = [0.0; NSTATES];
        rhs.eval(t_stop, &r.y[r.y.len() - NSTATES..], &mut dx);
        assert!(dx[..2].iter().all(|v| *v < 0.0));
    }

    // --- segments too short for diffsol to step ------------------------------

    /// Every gap here fails diffsol's stop-time test or just passes it:
    /// fractions of its 100 EPSILON t0, and one ulp.
    fn short_ends(t0: f64) -> Vec<f64> {
        let limit = 100.0 * f64::EPSILON * t0;
        let mut ends = vec![t0.next_up()];
        ends.extend([0.01, 0.3, 0.99, 1.01, 3.0].map(|f| t0 + f * limit));
        ends
    }

    fn segments_around<R: Model>(it: &mut Integrator<R>, y0: &[f64], t0: f64, end: f64) -> Run {
        let free = Events::default();
        let edges = [t0, end, t0 + 0.5];
        it.run_segments(y0, &edges, TOL, TOL, 0.1, H0, &free)
            .unwrap()
    }

    #[test]
    fn a_segment_too_short_to_step_ends_on_its_edge() {
        fn check<R: Model>(rhs: R, y0: &[f64]) {
            let n = y0.len();
            let mut it = Integrator::new(rhs.clone()).unwrap();
            for t0 in [1e-3, 5.0, 500.0, 1e5] {
                let whole = it
                    .run(y0, t0, t0 + 0.5, TOL, TOL, 0.1, H0, &Events::default())
                    .unwrap();
                for end in short_ends(t0) {
                    let r = segments_around(&mut it, y0, t0, end);
                    assert_eq!(r.t[..2], [t0, end]);
                    assert_eq!(*r.t.last().unwrap(), t0 + 0.5);
                    assert!(r.t.windows(2).all(|w| w[0] < w[1]), "{t0}, {end}");
                    // the state has moved by its rate over the gap
                    let mut dy = vec![0.0; n];
                    rhs.eval(end, y0, &mut dy);
                    for (j, d) in dy.iter().enumerate() {
                        let want = y0[j] + (end - t0) * d;
                        assert!((r.y[n + j] - want).abs() < 1e-12 * (1.0 + want.abs()));
                    }
                    let last = |r: &Run| r.y[r.y.len() - n..].to_vec();
                    for (a, b) in last(&r).iter().zip(last(&whole)) {
                        assert!((a - b).abs() < 1e-5, "{t0}, {end}: {a} {b}");
                    }
                }
            }
            // from 0 the limit is diffsol's step alone
            for end in [f64::MIN_POSITIVE, 1e-20, 1e-15] {
                let r = segments_around(&mut it, y0, 0.0, end);
                assert_eq!((r.t[1], *r.t.last().unwrap()), (end, 0.5));
            }
        }
        check(step_model(-5000.0), &state());
        check(
            two(1.0, &spec("step", 0.0, 1e6, 5000.0)),
            &two_y0(-60.0, -65.0),
        );
    }

    #[test]
    fn events_stop_a_run_inside_a_segment_too_short_to_step() {
        let mut it = Integrator::new(step_model(-5000.0)).unwrap();
        let (y0, t0) = (state(), 5.0);
        // 0.3 and 0.99 of the limit: too short for diffsol, yet with times
        // inside
        for &end in &short_ends(t0)[2..4] {
            let free = segments_around(&mut it, &y0, t0, end);
            // the voltage that rises most against the soma's
            let rise = |col: usize| diff(&free, col)[1] - diff(&free, col)[0];
            let axon_col = (1..45).max_by(|&a, &b| rise(a).total_cmp(&rise(b)));
            let axon_col = axon_col.unwrap();
            let d = diff(&free, axon_col);
            assert!(d[1] > d[0] + 1e-12);
            let ev = |factor: f64| Events {
                spike: Some(Spike {
                    axon_col,
                    factor,
                    base: None,
                }),
                settled: None,
            };
            let ends = |it: &mut Integrator, edges: &[f64], ev: &Events| {
                it.run_segments(&y0, edges, TOL, TOL, 0.1, H0, ev).unwrap()
            };
            // as the first segment and as the last one, where the decision
            // needs the stop before t_end
            let spike = ev(0.5 * (d[0] + d[1]));
            for edges in [&[t0, end, 5.5][..], &[t0, end]] {
                let r = ends(&mut it, edges, &spike);
                assert!(r.stopped && r.t.len() == 2, "{end}: {:?}", r.t);
                assert!(t0 < r.t[1] && r.t[1] < end);
                assert!((diff(&r, axon_col)[1] - spike.spike.unwrap().factor).abs() < 1e-12);
                assert!(r.decision(N, &spike.spike.unwrap(), end).0);
            }
            // a crossing above the segment's end is left to the next one
            let r = ends(&mut it, &[t0, end, 5.5], &ev(d[1] + 1e-6));
            assert!(r.stopped && r.t.len() > 2);
        }
        // both V fall once the gates have relaxed: settled when t_off passes
        let mut it = Integrator::new(two(1.0, &TwoStimSpec::default())).unwrap();
        let free = Events::default();
        let r = it.run(&two_y0(-55.0, -55.0), 4.9, 5.0, TOL, TOL, 0.1, H0, &free);
        let y = r.unwrap().y;
        let high = &y[y.len() - NSTATES..];
        let settled = Settled::new(5.0 + 5e-14, 1, 1e9);
        let ev = Events {
            spike: None,
            settled: Some(settled),
        };
        let edges = [5.0, 5.0 + 9e-14, 6.0];
        let r = it
            .run_segments(high, &edges, TOL, TOL, 0.1, H0, &ev)
            .unwrap();
        assert!(r.stopped);
        assert_eq!(r.t, edges[..2]);
    }

    #[test]
    fn a_rest_after_a_hop_too_short_to_step_ends_on_t1() {
        // at t0 = 1e5 diffsol cannot step 2.2e-9, more than the 1e-9 within
        // which a run snaps to t1. diffsol's initial step exceeds the cap.
        let (t0, cap) = (1e5, 1e-6);
        let mut it = Integrator::new(model()).unwrap();
        for rest in [-5e-10, 5e-10, 1.2e-9, 1.6e-9, 2e-9, 3e-9] {
            let t1 = t0 + cap + rest;
            let free = Events::default();
            let r = it
                .run(&state(), t0, t1, TOL, TOL, cap, 2.0 * cap, &free)
                .unwrap();
            assert_eq!(*r.t.last().unwrap(), t1);
            assert!(r.t.windows(2).all(|w| w[0] < w[1]), "{rest}: {:?}", r.t);
        }
        // a cap diffsol cannot step is an error, not a hang
        let free = Events::default();
        let e = it.run(&state(), t0, t0 + 1.0, TOL, TOL, 1e-9, H0, &free);
        assert!(e.unwrap_err().to_string().contains("max_step is too short"));
    }

    #[test]
    fn a_short_segment_steps_to_its_end_under_the_cap() {
        // a fixed 1e-9 took the first cap stop of a 1e-9 ms run for its end
        // and labelled that state t1 (deep review B13)
        let mut it = Integrator::new(model()).unwrap();
        for (t1, cap) in [(1e-9, 1e-10), (1.05e-9, 1e-10), (1e-8, 1e-9)] {
            let free = Events::default();
            let r = it.run(&state(), 0.0, t1, TOL, TOL, cap, H0, &free).unwrap();
            assert_eq!(*r.t.last().unwrap(), t1);
            assert!(r.t.len() >= 11, "{t1}: {:?}", r.t);
            assert!(r
                .t
                .windows(2)
                .all(|w| 0.0 < w[1] - w[0] && w[1] - w[0] <= cap * (1.0 + 1e-9)));
        }
    }

    // --- a spike at the edge of a step (#242) --------------------------------

    /// A spike event with its criterion on the margin of `y` at `axon_col`.
    fn spike_on(y: &[f64], axon_col: usize) -> Events {
        let factor = y[axon_col] - y[0];
        let spike = Some(Spike {
            axon_col,
            factor,
            base: None,
        });
        Events {
            spike,
            settled: None,
        }
    }

    #[test]
    fn a_step_that_starts_on_the_criterion_stops_there_unless_it_falls() {
        let y0 = two_y0(-68.0, -68.0);
        let ev = spike_on(&y0, 1);
        // a current into the axon raises the margin, one into the soma
        // lowers it
        for (loc, rises) in [(2.0, true), (1.0, false)] {
            let rhs = two(loc, &spec("step", 0.0, 1e6, 5000.0));
            let mut it = Integrator::new(rhs).unwrap();
            // a first step of diffsol's, and a segment too short for one
            for end in [5.5, 5.0 + 5e-14] {
                let r = it
                    .run_segments(&y0, &[5.0, end, 6.0], TOL, TOL, 0.1, H0, &ev)
                    .unwrap();
                if rises {
                    assert!(r.stopped);
                    assert_eq!((&r.t[..], &r.y[..]), (&[5.0][..], &y0[..]));
                } else {
                    assert!(r.t.len() > 2 && r.t.windows(2).all(|w| w[0] < w[1]));
                }
            }
        }
    }

    #[test]
    fn a_crossing_just_past_t1_is_not_output_there() {
        // at t = 1e5 diffsol passes t1 by up to 2.2e-9 rather than shorten a
        // step, and its root there is as coarse
        let (t0, y0) = (1e5, two_y0(-68.0, -68.0));
        let rhs = two(2.0, &spec("step", 0.0, 1e6, 5000.0));
        let mut it = Integrator::new(rhs).unwrap();
        let mut run = |edges: &[f64], ev: &Events| {
            it.run_segments(&y0, edges, TOL, TOL, 0.1, H0, ev).unwrap()
        };
        let free = run(&[t0, t0 + 0.2], &Events::default());
        let d = two_diff(&free);
        let k = (20..d.len()).find(|&k| d[k] > d[k - 1] + 0.01).unwrap();
        let rate = (d[k] - d[k - 1]) / (free.t[k] - free.t[k - 1]);
        let mut past = 0;
        for over in [1.2e-9, 1.6e-9, 2.0e-9] {
            let t1 = free.t[k] - over;
            // the crossing: before t1, and after it inside the step
            for at in [-0.5, 0.2, 0.5, 0.9] {
                let factor = d[k] - rate * over * (1.0 - at);
                let ev = Events {
                    spike: Some(Spike {
                        axon_col: 1,
                        factor,
                        base: None,
                    }),
                    settled: None,
                };
                let r = run(&[t0, t1], &ev);
                assert_eq!(r.t[..k], free.t[..k]);
                assert!(*r.t.last().unwrap() <= t1, "{over} {at}: {:?}", r.t);
                assert!(r.t.windows(2).all(|w| w[0] < w[1]));
                let reached = two_diff(&r).last().unwrap() - factor;
                assert_eq!(r.stopped, reached >= 0.0, "{over} {at}: {reached}");
                past += usize::from(!r.stopped);
                // a crossing after t1 is the next segment's
                let r = run(&[t0, t1, t0 + 0.2], &ev);
                assert!(r.stopped && (r.t.last().unwrap() - t1).abs() < 1e-8);
            }
        }
        assert!(past > 0 && past < 12, "{past}");
    }

    // --- a falling root that hides the other function's rise (#262) ----------

    /// Two voltages at constant negative rates: axon - soma is a straight
    /// line, so every crossing is known, and a run starts settled below the
    /// threshold. solve_ivp stops at the crossings the tests name. The second
    /// pair is the dV the settled function sees; [`RISES`] gives it equal
    /// ones, so that it holds while axon - soma grows and these tests can put
    /// either function's crossings anywhere.
    #[derive(Clone)]
    struct Line([f64; 2], [f64; 2]);

    impl Model for Line {
        type Ls = FaerSparseLU<f64>;
        fn nstates(&self) -> usize {
            2
        }
        fn nv(&self) -> usize {
            2
        }
        fn eval(&self, _t: f64, _x: &[f64], out: &mut [f64]) {
            out.copy_from_slice(&self.0);
        }
        fn eval_v(&self, _t: f64, _x: &[f64], dv: &mut [f64]) {
            dv.copy_from_slice(&self.1);
        }
        fn jacobian(&self, _t: f64, _x: &[f64], out: &mut [f64]) {
            out.fill(0.0);
        }
        fn pattern(&self) -> Result<(Vec<usize>, Vec<usize>), CoreError> {
            Ok((vec![0, 1], vec![0, 1]))
        }
        fn set_amp(&mut self, _amp: f64) -> Result<(), CoreError> {
            Ok(())
        }
        fn set_pair(&mut self, _start: f64, _stop: f64) -> Result<(), CoreError> {
            Ok(())
        }
        fn hold_events(&mut self, _n: usize) -> Result<(), CoreError> {
            Ok(())
        }
        fn set_events(&mut self, _table: &EventTable) -> Result<(), CoreError> {
            Ok(())
        }
    }

    /// axon - soma rises, or falls, by 1 mV/ms.
    const RISES: Line = Line([-2.0, -1.0], [-1.0, -1.0]);
    const FALLS: Line = Line([-1.0, -2.0], [-1.0, -2.0]);

    /// (max_step, h0, t_end, k): step k is the first, a later one, or a hop
    /// to a stop time one max_step ahead.
    const STEPS: [(f64, f64, f64, usize); 3] =
        [(0.0, H0, 1.0, 1), (0.0, H0, 1.0, 5), (1e-6, 2e-6, 1e-5, 1)];

    /// A run from soma = 0, axon = `m0` over `edges`.
    fn line(rhs: &Line, m0: f64, edges: &[f64], cap: f64, h0: f64, ev: &Events) -> Run {
        let mut it = Integrator::new(rhs.clone()).unwrap();
        it.run_segments(&[0.0, m0], edges, TOL, TOL, cap, h0, ev)
            .unwrap()
    }

    /// The spike event at `factor`, and the settled one from `t_off` on. With
    /// no cutoff: a [`Line`] starts at 0 mV, where its margins are exact.
    fn both_events(factor: f64, t_off: f64, threshold: f64) -> Events {
        let axon_col = 1;
        let settled = Settled {
            t_off,
            axon_col,
            threshold,
            below: f64::INFINITY,
        };
        Events {
            spike: Some(Spike {
                axon_col,
                factor,
                base: None,
            }),
            settled: Some(settled),
        }
    }

    /// The event-free run of [`RISES`] whose margin passes 0 where step k
    /// starts (nearly: the first step depends on y0), with its m0.
    fn from_zero_at(k: usize, edges: &[f64], cap: f64, h0: f64) -> (f64, Run) {
        let free = |m0: f64| line(&RISES, m0, edges, cap, h0, &Events::default());
        let m0 = edges[0] - free(0.0).t[k - 1];
        (m0, free(m0))
    }

    /// The last time and axon - soma there.
    fn end(r: &Run) -> (f64, f64) {
        (r.t[r.t.len() - 1], r.y[r.y.len() - 1] - r.y[r.y.len() - 2])
    }

    #[test]
    fn a_run_does_not_settle_while_axon_minus_soma_grows() {
        // both V fall from the start; the settled function asks for more (#279)
        let ev = both_events(0.5, 0.1, 0.25);
        let grows = Line([-2.0, -1.0], [-2.0, -1.0]);
        let r = line(&grows, 0.0, &[0.0, 1.0], 0.0, H0, &ev);
        assert!(r.stopped && (end(&r).0 - 0.5).abs() < 1e-12);
        assert!(r.decision(2, &ev.spike.unwrap(), 1.0).0);
        // level, or falling, it settles: here once t_off has passed
        let ev = both_events(0.5, 0.3, 0.25);
        for dv in [[-1.0, -1.0], [-1.0, -2.0]] {
            let r = line(&Line(dv, dv), 0.0, &[0.0, 1.0], 0.0, H0, &ev);
            assert!(r.stopped && (end(&r).0 - 0.3).abs() < 1e-12);
        }
    }

    #[test]
    fn a_run_settles_only_once_every_voltage_is_below_the_cutoff() {
        // level, falling by 1 mV/ms: only the cutoff holds the stop back,
        // whichever compartment is the higher one (#293)
        let mut it = Integrator::new(Line([-1.0; 2], [-1.0; 2])).unwrap();
        let ev = Events {
            spike: None,
            settled: Some(Settled::new(0.1, 1, 10.0)),
        };
        for (above, at) in [(-1.0, 0.1), (0.4, 0.4), (0.9, 0.9)] {
            let high = SETTLED_BELOW + above;
            for y0 in [[high, high - 5.0], [high - 5.0, high]] {
                let r = it.run(&y0, 0.0, 1.0, TOL, TOL, 0.0, H0, &ev).unwrap();
                assert!(r.stopped && (end(&r).0 - at).abs() < 1e-12, "{:?}", r.t);
            }
        }
        let high = SETTLED_BELOW + 1.5;
        let r = it.run(&[high; 2], 0.0, 1.0, TOL, TOL, 0.0, H0, &ev);
        assert!(!r.unwrap().stopped);
    }

    #[test]
    fn a_state_on_a_settled_boundary_is_not_settled() {
        let (falls, half, cut) = ([-1.0, -2.0], 5.0, SETTLED_BELOW);
        let (gap, high): (f64, f64) = (-60.0 + half, cut - 10.0);
        // (dV/dt, soma, axon, settled)
        let table = [
            // axon - soma at half the criterion, just below and just above
            (falls, -60.0, gap, false),
            (falls, -60.0, gap.next_down(), true),
            (falls, -60.0, gap.next_up(), false),
            // the soma at the cutoff, just below and just above
            (falls, cut, high, false),
            (falls, cut.next_down(), high, true),
            (falls, cut.next_up(), high, false),
            // the axon at the cutoff, 4 mV above the soma
            (falls, cut - 4.0, cut, false),
            (falls, cut - 4.0, cut.next_down(), true),
            (falls, cut - 4.0, cut.next_up(), false),
            // a level voltage does not fall, though the gap does not grow
            ([0.0, -1.0], -60.0, -60.0, false),
            ([0.0, 0.0], -60.0, -60.0, false),
            ([-1.0, -1.0], -60.0, -60.0, true),
        ];
        for (dv, soma, axon, settled) in table {
            let mut it = Integrator::new(Line(dv, dv)).unwrap();
            it.problem.eqn.events.settled = Some(Settled::new(1.0, 1, half));
            let root = |t: f64| {
                let mut g = [0.0; 2];
                it.problem.eqn.roots(&[soma, axon], t, &mut g);
                g[1]
            };
            let want = if settled { 1.0 } else { -1.0 };
            assert_eq!(root(1.0), want, "{dv:?} {soma} {axon}"); // t_off counts
            assert_eq!(root(1.0_f64.next_down()), -1.0);
        }
    }

    #[test]
    fn an_event_on_a_column_that_is_no_voltage_is_an_error() {
        // the two-compartment model has 2 voltages among its 11 states
        let mut it = Integrator::new(two(1.0, &TwoStimSpec::default())).unwrap();
        let y0 = two_y0(-60.0, -60.0);
        let ev = both_events(10.0, 0.0, 5.0);
        for col in [2, 10, 11] {
            let (mut spike, mut settled) = (ev, ev);
            spike.spike.as_mut().unwrap().axon_col = col;
            settled.settled.as_mut().unwrap().axon_col = col;
            for ev in [spike, settled] {
                let e = it.run(&y0, 0.0, 1.0, TOL, TOL, 0.5, H0, &ev);
                let want = format!("axon_col={col} is not in 0..2");
                assert_eq!(e.unwrap_err().to_string(), want);
            }
        }
        assert!(it.run(&y0, 0.0, 1.0, TOL, TOL, 0.5, H0, &ev).is_ok());
    }

    #[test]
    fn a_spike_hidden_by_the_settled_functions_fall_stops_the_run() {
        for (cap, h0, t_end, k) in STEPS {
            let (m0, free) = from_zero_at(k, &[0.0, t_end], cap, h0);
            let (a, b) = (free.t[k - 1], free.t[k]);
            let at_b = free.y[2 * k + 1] - free.y[2 * k];
            assert!(a + m0 < 0.1 * at_b);
            // the crossing: inside step k, and on its last time
            for factor in [0.7 * at_b, at_b] {
                let ev = both_events(factor, 0.0, 0.5 * factor);
                // the step ends inside the segment, and on t1
                for t1 in [t_end, b] {
                    let r = line(&RISES, m0, &[0.0, t1], cap, h0, &ev);
                    let (t, margin) = end(&r);
                    assert!(r.stopped, "{cap} {k} {factor} {t1}: ran to {t}");
                    assert!((t - (factor - m0)).abs() < 1e-15, "{t} {m0} {factor}");
                    assert!((margin - factor).abs() < 1e-15);
                    assert_eq!((&r.t[..k], r.t.len()), (&free.t[..k], k + 1));
                    assert!(r.decision(2, &ev.spike.unwrap(), 2.0).0);
                }
            }
        }
    }

    #[test]
    fn settling_hidden_by_the_margins_fall_stops_the_run() {
        for (cap, h0, t_end, k) in STEPS {
            let free = line(&FALLS, 1.0, &[0.0, t_end], cap, h0, &Events::default());
            let (a, b) = (free.t[k - 1], free.t[k]);
            // the margin, 1 - t, passes the criterion a quarter into step k
            // and the settled threshold three quarters into it
            let (spike, settled) = (0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b);
            let ev = both_events(1.0 - spike, 0.0, 1.0 - settled);
            for t1 in [t_end, b] {
                let r = line(&FALLS, 1.0, &[0.0, t1], cap, h0, &ev);
                let t = end(&r).0;
                assert!(r.stopped, "{cap} {k} {t1}: ran to {t}");
                assert!((t - settled).abs() < 1e-14, "{t} {settled}");
                assert_eq!((&r.t[..k], r.t.len()), (&free.t[..k], k + 1));
            }
        }
    }

    #[test]
    fn a_rise_after_a_skipped_fall_stops_the_run_in_its_own_step() {
        // diffsol keeps the start of the skipped root's step as the lower end
        // of its next search: the rise used to be found before its own step
        let r = line(
            &RISES,
            0.0,
            &[0.0, 1e-5],
            1e-6,
            2e-6,
            &both_events(1.1e-6, 0.0, 0.55e-6),
        );
        assert!(r.stopped && (end(&r).0 - 1.1e-6).abs() < 1e-15, "{:?}", r.t);
        // the fall at every tenth of a step, the rise up to three steps on
        let cap = 1e-6;
        for (rhs, m0) in [(&RISES, 0.0), (&FALLS, 1e-5)] {
            let free = line(rhs, m0, &[0.0, 1e-5], cap, 2e-6, &Events::default());
            for fall in 1..30 {
                for later in 1..30 {
                    let (a, b) = (0.1 * f64::from(fall), 0.1 * f64::from(later));
                    let (a, b) = ((a + 0.03) * cap, (a + b + 0.05) * cap);
                    // RISES: settled falls at a, the margin rises at b; FALLS:
                    // the margin falls at a, settled rises at b
                    let ev = if m0 == 0.0 {
                        both_events(b, 0.0, a)
                    } else {
                        both_events(m0 - a, 0.0, m0 - b)
                    };
                    let r = line(rhs, m0, &[0.0, 1e-5], cap, 2e-6, &ev);
                    let (t, margin) = end(&r);
                    let k = r.t.len() - 1;
                    assert!(r.stopped && (t - b).abs() < 1e-15, "{a} {b}: {:?}", r.t);
                    assert!((margin - (m0 + if m0 == 0.0 { b } else { -b })).abs() < 1e-15);
                    assert!(r.t.windows(2).all(|w| w[0] < w[1]), "{:?}", r.t);
                    assert_eq!(r.t[..k], free.t[..k]);
                    assert!(free.t[k - 1] < b && b <= free.t[k]);
                }
            }
        }
    }

    #[test]
    fn a_falling_root_that_hides_nothing_changes_no_step() {
        for (cap, h0, t_end, k) in STEPS {
            let free = line(&RISES, 0.0, &[0.0, t_end], cap, h0, &Events::default());
            // the settled function falls in step k, the criterion is past t1
            let ev = both_events(3.0, 0.0, 0.5 * (free.t[k - 1] + free.t[k]));
            assert_eq!(line(&RISES, 0.0, &[0.0, t_end], cap, h0, &ev), free);
        }
    }

    #[test]
    fn the_first_of_two_rises_in_one_step_stops_the_run() {
        let free = line(&RISES, 0.0, &[0.0, 1.0], 0.0, H0, &Events::default());
        let (a, b) = (free.t[4], free.t[5]);
        let (first, second) = (0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b);
        // the settled function rises at t_off; its threshold is never passed
        for (factor, t_off) in [(first, second), (second, first)] {
            let ev = both_events(factor, t_off, 1e9);
            let r = line(&RISES, 0.0, &[0.0, 1.0], 0.0, H0, &ev);
            assert!(r.stopped && (end(&r).0 - first).abs() < 1e-12);
        }
    }

    #[test]
    fn a_hidden_crossing_just_past_t1_is_the_next_segments() {
        // as in a_crossing_just_past_t1_is_not_output_there
        let (t0, k) = (1e5, 20);
        let (m0, free) = from_zero_at(k, &[t0, t0 + 1.0], 0.0, H0);
        let at_b = free.y[2 * k + 1] - free.y[2 * k];
        let mut past = 0;
        for over in [1.2e-9, 1.6e-9, 2.0e-9] {
            let t1 = free.t[k] - over;
            // the crossing: before t1, and after it inside the step
            for at in [-0.5, 0.2, 0.5, 0.9] {
                let factor = at_b - over * (1.0 - at);
                let ev = both_events(factor, 0.0, 0.5 * factor);
                let r = line(&RISES, m0, &[t0, t1], 0.0, H0, &ev);
                assert_eq!(r.t[..k], free.t[..k]);
                let (t, margin) = end(&r);
                assert!(t <= t1, "{over} {at}: {t}");
                assert_eq!(r.stopped, margin >= factor, "{over} {at}: {margin}");
                past += usize::from(!r.stopped);
                let r = line(&RISES, m0, &[t0, t1, t0 + 1.0], 0.0, H0, &ev);
                assert!(r.stopped && (end(&r).0 - t1).abs() < 1e-8, "{over} {at}");
            }
        }
        assert!(past > 0 && past < 12, "{past}");
    }

    // --- what a search's and a trial's run is (#488) -------------------------

    /// The two-compartment pair of the tests below, its onsets at 1 ms.
    fn short_pair(amp: f64) -> Integrator<TwoCptRhs> {
        Integrator::new(two(1.0, &spec("EPSGpair", 1.0, 1.0, amp))).unwrap()
    }

    const NO_SPIKE: Spike = Spike {
        axon_col: 1,
        factor: 1e3,
        base: None,
    };

    #[test]
    fn a_search_s_run_keeps_to_max_step() {
        // R06: respond() is the run of the same edges at the same cap; the
        // peak is the read-out, and a coarser cap moves it
        let mut it = short_pair(100.0);
        let (y0, edges) = (two_y0(-68.0, -68.0), [0.0, 1.0, 4.0]);
        let ev = Events {
            spike: Some(NO_SPIKE),
            settled: None,
        };
        let mut peaks = vec![];
        for cap in [0.01, f64::INFINITY] {
            let run = it.run_segments(&y0, &edges, 1e-4, 1e-4, cap, H0, &ev);
            let want = run.unwrap().decision(NSTATES, &NO_SPIKE, 4.0);
            let tols = (1e-4, 1e-4, cap);
            let got = it.respond(&y0, &edges, tols, &ev, f64::NEG_INFINITY);
            assert_eq!(got.unwrap(), want, "max_step {cap}");
            peaks.push(want.1);
        }
        assert_ne!(peaks[0], peaks[1], "the cap changes nothing here");
    }

    #[test]
    fn a_pair_s_peak_counts_the_quiet_prefix() {
        // R09: the largest axon - soma of the whole run, wherever it is
        let mut it = short_pair(100.0);
        let y0 = two_y0(-68.0, -68.0);
        let mut peak = |prefix| {
            let (stops, pair) = ((NO_SPIKE, false), (1.0, 1.0, (0.1, 0.18)));
            let tols = (1e-6, 1e-6, 1.0);
            let got = it.pair_respond(&y0, (1.0, 4.0), tols, stops, pair, prefix);
            got.unwrap().1
        };
        let own = peak(f64::NEG_INFINITY);
        assert!(own.is_finite());
        assert_eq!(peak(own - 1.0), own);
        assert_eq!(peak(own + 1.0), own + 1.0);
        assert!(peak(f64::NAN).is_nan());
    }

    #[test]
    fn a_trial_settles_at_half_the_criterion() {
        // R07: the axon falls towards the soma, and the input ends (t_off)
        // while they are less than the criterion apart but more than half
        // of it: the run goes on until they are half of it apart
        let mut y0 = two_y0(-54.0, -50.5);
        y0[2..].fill(0.5);
        let spike = Spike {
            axon_col: 1,
            factor: 4.4,
            base: None,
        };
        let (t_end, tols, tau) = (9.0, (TOL, TOL, 0.1), 0.004);
        let t_off = 1.0 + 20.0 * tau;
        let mut it = short_pair(0.0);
        let free = |it: &mut Integrator<TwoCptRhs>, t1: f64| {
            let r = it.run(&y0, 1.0, t1, TOL, TOL, 0.1, H0, &Events::default());
            *two_diff(&r.unwrap()).last().unwrap()
        };
        let apart = free(&mut it, t_off) / spike.factor;
        assert!((0.55..0.65).contains(&apart), "{apart}");
        let pair = (1.0, 1.0, (tau, tau));
        let low = f64::NEG_INFINITY;
        let got = it.pair_respond(&y0, (1.0, t_end), tols, (spike, true), pair, low);
        let (spiked, _, t_pair) = got.unwrap();
        assert!(!spiked && t_off < t_pair && t_pair < t_end);
        assert!((free(&mut it, t_pair) - 0.5 * spike.factor).abs() < 1e-4);
        // and a trial of an event table, with the same rule
        let table = EventTable {
            t: vec![1.0],
            k: vec![0],
            g: vec![0.0],
            rise: vec![tau / 2.0],
            decay: vec![tau],
            inv_peak: vec![1.0],
            e_rev: vec![0.0],
        };
        let events = TwoStimSpec {
            stim_type: "Events".to_string(),
            amp: 1.0,
            events: Some(table.clone()),
            ..TwoStimSpec::default()
        };
        let mut it = Integrator::new(two(1.0, &events)).unwrap();
        let prefix = |_| Ok(y0.clone());
        let got = it.event_trial(&table, &y0, t_end, tols, (spike, true), prefix);
        let (spiked, t_event) = got.unwrap();
        assert!(!spiked && t_off < t_event && t_event < t_end);
        assert!((free(&mut it, t_event) - 0.5 * spike.factor).abs() < 1e-4);
    }

    #[test]
    fn a_spike_with_a_base_is_measured_from_it() {
        let soma = Spike {
            axon_col: 1,
            factor: 5.0,
            base: None,
        };
        let fixed = Spike {
            base: Some(-60.0),
            ..soma
        };
        let x = [-50.0, -45.0];
        assert_eq!(soma.margin(&x), 0.0);
        assert_eq!(fixed.margin(&x), 10.0);
        let run = Run {
            t: vec![0.0, 1.0],
            y: vec![-60.0, -60.0, -50.0, -45.0],
            stopped: true,
        };
        assert_eq!(run.decision(2, &soma, 2.0), (true, 5.0));
        assert_eq!(run.decision(2, &fixed, 2.0), (true, 15.0));
    }

    #[test]
    fn a_drift_above_the_criterion_counts_only_with_a_base() {
        let soma = Spike {
            axon_col: 1,
            factor: 5.0,
            base: None,
        };
        let fixed = Spike {
            base: Some(-60.0),
            ..soma
        };
        // with no input the compartment rises 8 mV from its start, and
        // stands 6 mV above the soma
        let run = Run {
            t: vec![0.0, 1.0],
            y: vec![-60.0, -60.0, -58.0, -52.0],
            stopped: false,
        };
        assert!(run.drifts(2, &fixed));
        assert!(!run.drifts(2, &soma), "the papers' rule does not look");
        let higher = Spike {
            factor: 9.0,
            ..fixed
        };
        assert!(!run.drifts(2, &higher));
        assert!(fixed.drifted(5.0) && !fixed.drifted(f64::NAN));
        // a probe from a quiet prefix fires if the prefix drifted that far
        let mut it = short_pair(0.0);
        let y0 = two_y0(-68.0, -68.0);
        let (pair, tols) = ((1.0, 1.0, (0.1, 0.18)), (1e-6, 1e-6, 1.0));
        let far = Spike {
            axon_col: 1,
            factor: 50.0,
            base: Some(-68.0),
        };
        let papers = Spike { base: None, ..far };
        let mut fired = |spike, t0, peak| {
            it.pair_respond(&y0, (t0, 4.0), tols, (spike, false), pair, peak)
                .map(|found| found.0)
        };
        assert_eq!(fired(far, 1.0, 49.0).unwrap(), false);
        assert_eq!(fired(far, 1.0, 50.0).unwrap(), true);
        assert_eq!(fired(papers, 1.0, 60.0).unwrap(), false);
        // and it may run from 0 though its prefix is quiet: then the run
        // itself watches the drift. The papers' rule refuses that start
        assert_eq!(fired(far, 0.0, f64::NEG_INFINITY).unwrap(), false);
        assert!(fired(papers, 0.0, f64::NEG_INFINITY).is_err());
    }
}
