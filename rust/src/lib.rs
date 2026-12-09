//! The Python binding of the Rust right-hand sides of msoaxon's
//! 45-compartment and two-compartment models.
//!
//! The models themselves are in [`core`] and [`two`], re-exported from the
//! pyo3-free `msoaxon-core` crate (`rust/msoaxon-core`, #28 D4a). This file only converts the numpy
//! arguments, calls the constructors and wraps the results as the
//! `MultiRhs` and `TwoCptRhs` classes that scipy's BDF solver calls as
//! `f(t, x)`; msoaxon builds one per `mso_axon` or `two_cpt` call. Their
//! `integrator()` wraps [`integrate`]'s BDF integrator for
//! `mode="native"`, where Rust runs the whole integration.

pub use msoaxon_core::{consts, core, integrate, searches, two};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyFloat;
use std::collections::HashMap;
use std::sync::Mutex;

/// A model error as Python's `ValueError` (a function, not `From`: both
/// types live in other crates).
fn py_err(e: core::CoreError) -> PyErr {
    PyValueError::new_err(e.0)
}

fn to_vec(a: &PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    a.as_array().to_vec()
}

/// `f(t, x)` of either right-hand side, as a new array.
///
/// A contiguous x is read in place; a strided view (scipy's num_jac passes
/// columns of a 2-D array) is copied first.
fn call<'py, R: integrate::Model>(
    rhs: &R,
    py: Python<'py>,
    t: f64,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let len = x.len()?;
    if len != rhs.nstates() {
        return Err(PyValueError::new_err(format!(
            "x has {len} entries, expected {}",
            rhs.nstates()
        )));
    }
    let mut out = vec![0.0f64; len];
    match x.as_slice() {
        Ok(xs) => rhs.eval(t, xs, &mut out),
        Err(_) => rhs.eval(t, &x.as_array().to_vec(), &mut out),
    }
    Ok(PyArray1::from_vec(py, out))
}

/// The "Events" table from its `ev_*` arrays: all seven or none.
fn event_table(
    ev_t: Option<PyReadonlyArray1<'_, f64>>,
    ev_k: Option<PyReadonlyArray1<'_, i64>>,
    ev_g: Option<PyReadonlyArray1<'_, f64>>,
    ev_rise: Option<PyReadonlyArray1<'_, f64>>,
    ev_decay: Option<PyReadonlyArray1<'_, f64>>,
    ev_inv_peak: Option<PyReadonlyArray1<'_, f64>>,
    ev_e_rev: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Option<core::EventTable>> {
    // a table with a missing column is a bug
    match (ev_t, ev_k, ev_g, ev_rise, ev_decay, ev_inv_peak, ev_e_rev) {
        (None, None, None, None, None, None, None) => Ok(None),
        (Some(t), Some(k), Some(g), Some(rise), Some(decay), Some(inv_peak), Some(e_rev)) => {
            Ok(Some(core::EventTable {
                t: to_vec(&t),
                k: k.as_array().to_vec(),
                g: to_vec(&g),
                rise: to_vec(&rise),
                decay: to_vec(&decay),
                inv_peak: to_vec(&inv_peak),
                e_rev: to_vec(&e_rev),
            }))
        }
        _ => Err(PyValueError::new_err(
            "the ev_* arrays (t, k, g, rise, decay, inv_peak, e_rev) \
             go together: pass all seven or none",
        )),
    }
}

/// The right-hand side of one `mso_axon` run: f(t, x) -> dx/dt.
#[pyclass(frozen, module = "msoaxon_fast")]
struct MultiRhs {
    inner: core::MultiRhs,
}

#[pymethods]
impl MultiRhs {
    /// Builds the right-hand side of one run.
    ///
    /// Arrays are per compartment (length n), except g_ax, parent and child
    /// (one entry per axial edge, 0-based). `stim_type` is one of
    /// `multi.MSO_STIM_TYPES` or "none"; the stimulus keywords are the
    /// fields of `_common.stimulus`, with `k`/`k2` the 0-based input
    /// compartments and `epsg` = (1 / peak, decay, rise). `gating` maps
    /// every name declared in `Gating` to its value (`_fast._gating()`).
    /// "Events" takes its table as the `ev_*` arrays, one entry per event
    /// (`synaptic.event_arrays`; `ev_k` 0-based), with `amp` the run's `I`.
    /// `g_m` is the M-type K density per compartment (`Membrane.g_m`), or
    /// None: no M current, and the state is 7n long instead of 8n.
    #[new]
    #[pyo3(signature = (
        *, g_na, g_kht, g_klt, g_h, g_lk, vlk, na_vhalf, cap, sa, g_ax,
        parent, child, active, gating, stim_type, g_m=None, start=0.0,
        stop=0.0, amp=0.0, k=0, k2=0, f=0.0, epsg=(1.0, 1.0, 1.0),
        t_syn=None, g_syn=None, vsyn=0.0, diff=None, ev_t=None, ev_k=None,
        ev_g=None, ev_rise=None, ev_decay=None, ev_inv_peak=None, ev_e_rev=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        g_na: PyReadonlyArray1<'_, f64>,
        g_kht: PyReadonlyArray1<'_, f64>,
        g_klt: PyReadonlyArray1<'_, f64>,
        g_h: PyReadonlyArray1<'_, f64>,
        g_lk: PyReadonlyArray1<'_, f64>,
        vlk: PyReadonlyArray1<'_, f64>,
        na_vhalf: PyReadonlyArray1<'_, f64>,
        cap: PyReadonlyArray1<'_, f64>,
        sa: PyReadonlyArray1<'_, f64>,
        g_ax: PyReadonlyArray1<'_, f64>,
        parent: PyReadonlyArray1<'_, i64>,
        child: PyReadonlyArray1<'_, i64>,
        active: [bool; 6],
        gating: HashMap<String, f64>,
        stim_type: &str,
        g_m: Option<PyReadonlyArray1<'_, f64>>,
        start: f64,
        stop: f64,
        amp: f64,
        k: i64,
        k2: i64,
        f: f64,
        epsg: (f64, f64, f64),
        t_syn: Option<PyReadonlyArray1<'_, f64>>,
        g_syn: Option<PyReadonlyArray1<'_, f64>>,
        vsyn: f64,
        diff: Option<f64>,
        ev_t: Option<PyReadonlyArray1<'_, f64>>,
        ev_k: Option<PyReadonlyArray1<'_, i64>>,
        ev_g: Option<PyReadonlyArray1<'_, f64>>,
        ev_rise: Option<PyReadonlyArray1<'_, f64>>,
        ev_decay: Option<PyReadonlyArray1<'_, f64>>,
        ev_inv_peak: Option<PyReadonlyArray1<'_, f64>>,
        ev_e_rev: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let events = event_table(ev_t, ev_k, ev_g, ev_rise, ev_decay, ev_inv_peak, ev_e_rev)?;
        let params = core::Params {
            g_na: to_vec(&g_na),
            g_kht: to_vec(&g_kht),
            g_klt: to_vec(&g_klt),
            g_h: to_vec(&g_h),
            g_lk: to_vec(&g_lk),
            vlk: to_vec(&vlk),
            na_vhalf: to_vec(&na_vhalf),
            cap: to_vec(&cap),
            sa: to_vec(&sa),
            g_ax: to_vec(&g_ax),
            parent: parent.as_array().to_vec(),
            child: child.as_array().to_vec(),
            active,
            gating: core::Gating::from_map(&gating).map_err(py_err)?,
            g_m: g_m.as_ref().map(to_vec),
        };
        let spec = core::StimSpec {
            stim_type: stim_type.to_string(),
            start,
            stop,
            amp,
            k,
            k2,
            f,
            epsg,
            t_syn: t_syn.as_ref().map(to_vec),
            g_syn: g_syn.as_ref().map(to_vec),
            vsyn,
            diff,
            events,
        };
        Ok(MultiRhs {
            inner: core::MultiRhs::new(params, &spec).map_err(py_err)?,
        })
    }

    /// Returns dx/dt at time t for the state x (length 7n, 8n with the M
    /// gate) as a new array.
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        call(&self.inner, py, t, x)
    }

    /// The number of compartments.
    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    /// Returns a BDF integrator over this right-hand side (`Integrator`).
    ///
    /// The Jacobian pattern and the diffsol problem are built here, once;
    /// msoaxon builds one per right-hand side and reuses it for every
    /// segment.
    fn integrator(&self) -> PyResult<Integrator> {
        Ok(Integrator {
            inner: Mutex::new(AnyIntegrator::Multi(
                integrate::Integrator::new(self.inner.clone()).map_err(py_err)?,
            )),
        })
    }
}

/// The right-hand side of one `two_cpt` run: f(t, x) -> dx/dt.
#[pyclass(frozen, module = "msoaxon_fast")]
struct TwoCptRhs {
    inner: two::TwoCptRhs,
}

#[pymethods]
impl TwoCptRhs {
    /// Builds the right-hand side of one run.
    ///
    /// `params` is `dataclasses.asdict` of `two.get_params`'s
    /// `TwoCptParams`, `gating` as for `MultiRhs`. The stimulus keywords
    /// are the fields of `_common.stimulus` that `two.applied_current`
    /// reads, with `epsg` = (1 / peak, decay, rise) and `ramp_rise`
    /// `_solve.RAMP_RISE`; "Events" takes its table as `MultiRhs` does
    /// (`ev_k` 0 is the soma, any other the axon compartment).
    #[new]
    #[pyo3(signature = (
        *, params, gating, stim_type, start=0.0, stop=0.0, amp=0.0,
        t_end=0.0, slope=0.0, t_top=0.0, two_pi_f=0.0, ramp_rise=0.0,
        epsg=(1.0, 1.0, 1.0), t_syn=None, g_syn=None, vsyn=0.0, diff=None,
        ev_t=None, ev_k=None, ev_g=None, ev_rise=None, ev_decay=None,
        ev_inv_peak=None, ev_e_rev=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        params: HashMap<String, f64>,
        gating: HashMap<String, f64>,
        stim_type: &str,
        start: f64,
        stop: f64,
        amp: f64,
        t_end: f64,
        slope: f64,
        t_top: f64,
        two_pi_f: f64,
        ramp_rise: f64,
        epsg: (f64, f64, f64),
        t_syn: Option<PyReadonlyArray1<'_, f64>>,
        g_syn: Option<PyReadonlyArray1<'_, f64>>,
        vsyn: f64,
        diff: Option<f64>,
        ev_t: Option<PyReadonlyArray1<'_, f64>>,
        ev_k: Option<PyReadonlyArray1<'_, i64>>,
        ev_g: Option<PyReadonlyArray1<'_, f64>>,
        ev_rise: Option<PyReadonlyArray1<'_, f64>>,
        ev_decay: Option<PyReadonlyArray1<'_, f64>>,
        ev_inv_peak: Option<PyReadonlyArray1<'_, f64>>,
        ev_e_rev: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let events = event_table(ev_t, ev_k, ev_g, ev_rise, ev_decay, ev_inv_peak, ev_e_rev)?;
        let spec = two::TwoStimSpec {
            stim_type: stim_type.to_string(),
            start,
            stop,
            amp,
            t_end,
            slope,
            t_top,
            two_pi_f,
            ramp_rise,
            epsg,
            t_syn: t_syn.as_ref().map(to_vec),
            g_syn: g_syn.as_ref().map(to_vec),
            vsyn,
            diff,
            events,
        };
        Ok(TwoCptRhs {
            inner: two::TwoCptRhs::new(
                two::TwoParams::from_map(&params).map_err(py_err)?,
                core::Gating::from_map(&gating).map_err(py_err)?,
                &spec,
            )
            .map_err(py_err)?,
        })
    }

    /// Returns dx/dt at time t for the state x (length 11, 13 with the
    /// M gates, 14 with the axon's KHT) as a new array.
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        call(&self.inner, py, t, x)
    }

    /// Returns a BDF integrator over this right-hand side (`Integrator`).
    fn integrator(&self) -> PyResult<Integrator> {
        Ok(Integrator {
            inner: Mutex::new(AnyIntegrator::Two(
                integrate::Integrator::new(self.inner.clone()).map_err(py_err)?,
            )),
        })
    }
}

/// One model's integrator, behind the one Python class.
enum AnyIntegrator {
    Multi(integrate::Integrator<core::MultiRhs>),
    Two(integrate::Integrator<two::TwoCptRhs>),
}

impl AnyIntegrator {
    /// `integrate::Integrator::run` from the initial step `H0`.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        y0: &[f64],
        t0: f64,
        t1: f64,
        rtol: f64,
        atol: f64,
        max_step: f64,
        events: &integrate::Events,
    ) -> Result<integrate::Run, core::CoreError> {
        let h0 = integrate::H0;
        match self {
            AnyIntegrator::Multi(it) => it.run(y0, t0, t1, rtol, atol, max_step, h0, events),
            AnyIntegrator::Two(it) => it.run(y0, t0, t1, rtol, atol, max_step, h0, events),
        }
    }

    fn nnz(&self) -> usize {
        match self {
            AnyIntegrator::Multi(it) => it.nnz(),
            AnyIntegrator::Two(it) => it.nnz(),
        }
    }
}

/// diffsol's BDF over one `MultiRhs` or `TwoCptRhs` (`mode="native"`).
///
/// diffsol keeps scratch space in `RefCell`s, so the integrator is `Send`
/// but not `Sync`; the `Mutex` makes the class shareable as pyo3 requires.
#[pyclass(frozen, module = "msoaxon_fast")]
struct Integrator {
    inner: Mutex<AnyIntegrator>,
}

/// Returns a (t, y, stopped) Python tuple's arrays: y reshaped to (n_t, n).
type RunArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, bool);

#[pymethods]
impl Integrator {
    /// Solves one segment [t0, t1] from y0; see `integrate::Integrator::run`.
    ///
    /// `spike` is (axon_col, factor) of `_solve.spike_event`, `settled`
    /// (t_off, axon_col, factor * SETTLED_FRACTION) of
    /// `_solve.settled_event`; None leaves that event out. Returns
    /// (t, y, stopped): t from t0 (y0 included) through every accepted step
    /// to t1 or the event, y shaped (len(t), n_states), stopped whether an
    /// event fired.
    #[pyo3(signature = (y0, t0, t1, rtol, atol, max_step, spike=None, settled=None))]
    #[allow(clippy::too_many_arguments)]
    fn run<'py>(
        &self,
        py: Python<'py>,
        y0: PyReadonlyArray1<'py, f64>,
        t0: f64,
        t1: f64,
        rtol: f64,
        atol: f64,
        max_step: f64,
        spike: Option<(usize, f64)>,
        settled: Option<(f64, usize, f64)>,
    ) -> PyResult<RunArrays<'py>> {
        let y0 = to_vec(&y0);
        let n = y0.len();
        let events = integrate::Events {
            spike: spike.map(|(axon_col, factor)| integrate::Spike { axon_col, factor }),
            settled: settled.map(|(t_off, axon_col, threshold)| integrate::Settled {
                t_off,
                axon_col,
                threshold,
            }),
        };
        for col in [
            events.spike.map(|s| s.axon_col),
            events.settled.map(|s| s.axon_col),
        ]
        .into_iter()
        .flatten()
        {
            if col >= n {
                return Err(PyValueError::new_err(format!(
                    "axon_col={col} is not in 0..{n}"
                )));
            }
        }
        let run = py
            .allow_threads(|| {
                let mut it = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                it.run(&y0, t0, t1, rtol, atol, max_step, &events)
            })
            .map_err(py_err)?;
        let nt = run.t.len();
        let y = PyArray1::from_vec(py, run.y).reshape([nt, n])?;
        Ok((PyArray1::from_vec(py, run.t), y, run.stopped))
    }

    /// The number of entries in the Jacobian pattern.
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).nnz()
    }
}

/// `Table::interp` at one point: `np.interp(x, xs, ys, 0.0, 0.0)`, the
/// contract of `synaptic.interp_g`. Exposed so the tests can hold the port
/// of numpy's interpolation to numpy (tests/test_fast.py).
#[pyfunction]
fn interp(xs: PyReadonlyArray1<'_, f64>, ys: PyReadonlyArray1<'_, f64>, x: f64) -> PyResult<f64> {
    let table = core::Table {
        x: to_vec(&xs),
        y: to_vec(&ys),
    };
    if table.x.is_empty() || table.x.len() != table.y.len() {
        return Err(PyValueError::new_err(
            "xs and ys must be non-empty and the same length",
        ));
    }
    Ok(table.interp(x))
}

/// The crate's shared constants (`msoaxon_core::consts`) by their Python
/// names, so tests/test_fast.py can hold them equal to Python's.
#[pyfunction(name = "consts")]
fn shared_consts() -> HashMap<&'static str, f64> {
    consts::ALL.into_iter().collect()
}

/// A search's error as Python's: the response's own exception, the
/// ValueError `_bisect` raises for an argument, or its
/// FiresWithoutInputError (raised by `_bisect._check_quiet` itself, so the
/// class and message are Python's).
fn search_err(py: Python<'_>, e: searches::SearchError<PyErr>) -> PyErr {
    use searches::SearchError::*;
    let repr = |v: f64| {
        PyFloat::new(py, v)
            .repr()
            .map_or_else(|_| v.to_string(), |r| r.to_string())
    };
    match e {
        Respond(e) => e,
        Invalid("descent", v) => {
            PyValueError::new_err(format!("descent must be > 1, got {}", repr(v)))
        }
        Invalid(name, v) => PyValueError::new_err(format!("{name} must be > 0, got {}", repr(v))),
        FiresWithoutInput => py
            .import("msoaxon._bisect")
            .and_then(|m| m.getattr("_check_quiet")?.call1((true,)).map(|_| ()))
            .err()
            .unwrap_or_else(|| PyValueError::new_err("the cell fires with no input")),
    }
}

/// A Python respond(x) -> (spiked, peak) as a search's response.
fn py_respond<'py>(
    respond: &'py Bound<'py, PyAny>,
) -> impl FnMut(f64) -> PyResult<(bool, f64)> + 'py {
    move |x| {
        let (spiked, peak): (Bound<'_, PyAny>, f64) = respond.call1((x,))?.extract()?;
        Ok((spiked.is_truthy()?, peak))
    }
}

/// `searches::smallest_firing` over a Python fires(x), for P7.
#[pyfunction]
fn smallest_firing(
    py: Python<'_>,
    fires: &Bound<'_, PyAny>,
    guess: f64,
    ceiling: f64,
    rel_tol: f64,
) -> PyResult<f64> {
    let fires = |x: f64| fires.call1((x,))?.is_truthy();
    searches::smallest_firing(fires, guess, ceiling, rel_tol).map_err(|e| search_err(py, e))
}

/// `searches::crossing` over Python respond(x) and tol(x_no, x_yes), for P7.
#[pyfunction]
#[pyo3(signature = (respond, x_no, x_yes, tol, level, points=Vec::new(), log=false))]
#[allow(clippy::too_many_arguments)]
fn crossing(
    py: Python<'_>,
    respond: &Bound<'_, PyAny>,
    x_no: f64,
    x_yes: f64,
    tol: &Bound<'_, PyAny>,
    level: f64,
    points: Vec<(f64, f64)>,
    log: bool,
) -> PyResult<(f64, f64)> {
    let tol = |a: f64, b: f64| tol.call1((a, b))?.extract::<f64>();
    searches::crossing(py_respond(respond), x_no, x_yes, tol, level, &points, log)
        .map_err(|e| search_err(py, e))
}

/// `searches::smallest_crossing` over a Python respond(x), for P7.
#[pyfunction]
#[pyo3(signature = (respond, guess, ceiling, rel_tol, level, *, descent=1.25))]
fn smallest_crossing(
    py: Python<'_>,
    respond: &Bound<'_, PyAny>,
    guess: f64,
    ceiling: f64,
    rel_tol: f64,
    level: f64,
    descent: f64,
) -> PyResult<f64> {
    searches::smallest_crossing(py_respond(respond), guess, ceiling, rel_tol, level, descent)
        .map_err(|e| search_err(py, e))
}

/// The Rust right-hand sides of msoaxon's 45- and two-compartment models.
#[pymodule]
fn msoaxon_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MultiRhs>()?;
    m.add_class::<TwoCptRhs>()?;
    m.add_class::<Integrator>()?;
    m.add_function(wrap_pyfunction!(interp, m)?)?;
    m.add_function(wrap_pyfunction!(shared_consts, m)?)?;
    m.add_function(wrap_pyfunction!(smallest_firing, m)?)?;
    m.add_function(wrap_pyfunction!(crossing, m)?)?;
    m.add_function(wrap_pyfunction!(smallest_crossing, m)?)?;
    Ok(())
}
