//! The Python binding of the Rust right-hand sides of msoaxon's
//! 45-compartment and two-compartment models.
//!
//! The models themselves are in [`core`] and [`two`], re-exported from the
//! pyo3-free `msoaxon-engine` crate (`rust/msoaxon-engine`, #28 D4a). This file only converts the numpy
//! arguments, calls the constructors and wraps the results as the
//! `MultiRhs` and `TwoCptRhs` classes, called as
//! `f(t, x)`; msoaxon builds one per `mso_axon` or `two_cpt` call. Their
//! `integrator()` wraps [`integrate`]'s BDF integrator,
//! which runs the whole integration.
//!
//! Memory (#435). What a caller sets the size of is asked for before it is
//! filled, and raises `MemoryError` if it does not fit: every array and
//! sequence argument and their copies (`to_vec`, `Seq`), a table of a
//! stimulus, the edges of a morphology, the key of a quiet prefix, a
//! trajectory, the answers, the copy of the model that `integrator()` and
//! every search take, and the work space of `f(t, x)`, which no solver
//! stands behind. A sequence is read up to its own `len()` and no
//! further; of a dict only the names the model knows are copied
//! (`numbers`); a stimulus's name is at most `NAME_BYTES` long.
//!
//! Not covered: the solver's own structures. diffsol and faer build the
//! Jacobian, its factors and their state vectors with no way to fail, in
//! `integrator()` and at the start of a run, and their size is the model's
//! (its compartments, not its tables or events). A model with more
//! compartments than memory holds can still end the process. Nor are the
//! few small objects of fixed size that every call makes for Python (an
//! array's header, a float for an error's text, a callback's arguments,
//! what pyo3 itself makes while it reads the arguments or raises): pyo3
//! and numpy's crate panic if Python has no memory for one. The lists this
//! module returns are not among them: each entry is made with a check.
//!
//! Python's code runs inside a call in four places, and nothing of Rust's
//! is borrowed from a Python object in any of them. (1) While arguments are
//! read (`__len__`, `__iter__`, `__float__`, `__index__`): only Python's own
//! iterator is held. An array argument is a plain reference then (`Arr`);
//! its numbers are read in the function's body, after every argument is
//! converted, by `Arr::read`: that checks the array's type, dimensions and
//! layout, borrows it, lets Rust's code read it, and gives the borrow back,
//! with no Python from the checks to the end (`numpy.array`, for an array
//! that must be copied, runs before them). Code that runs for a later
//! argument and changes the array gets it read as it left it, or TypeError
//! if it is no longer such an array. (2) The callbacks of the
//! searches over a Python function (`smallest_firing`, `crossing`,
//! `smallest_crossing`, `lowest_crossing`, `halving`): only floats and the search's own vectors are held,
//! no lock and no array. (3) A signal's handler during a run
//! (`interrupted`): the run holds its integrators' locks, its own copies of
//! the state and edges, and at most a `bytes` key, which cannot change; the
//! handler does not wait for a lock (`Busy`). (4) While an error is made
//! (`search_err` imports `msoaxon._bisect`): after the locks are given back.

pub use msoaxon_engine::{
    channel, consts, core, general, half_width, initiation, integrate, quiet, searches, segments,
    spline, two, two_gate_h,
};

use numpy::ndarray::{ArrayView, Dimension};
use numpy::{
    Element, Ix1, Ix2, PyArray, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods,
};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{
    PyIndexError, PyMemoryError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBool, PyDict, PyFloat, PyList, PySequence, PyString};
use pyo3::{CastError, PyTypeInfo};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering::Greater;
use std::collections::{HashMap, TryReserveError};
use std::ffi::c_ulong;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

/// The number of this interface with Python; `_fast._INTERFACE` must equal it
/// and says when to raise both.
const INTERFACE: u32 = 3;

// Building a problem used to raise ValueError. Running it raises RuntimeError.
pyo3::create_exception!(msoaxon_core, SolverBuildError, PyValueError);
pyo3::create_exception!(msoaxon_core, SolverError, PyRuntimeError);

/// `err`, made here, with the attribute `name`. By it Python knows an error
/// as the extension's: a signal's handler can raise any class with any text,
/// and what it raised is handed on as it is (`segment_err`).
fn noted<'py>(py: Python<'py>, err: PyErr, name: &str, value: impl IntoPyObject<'py>) -> PyErr {
    match err.value(py).setattr(name, value) {
        Ok(()) => err,
        Err(other) => other,
    }
}

/// The mark of a failure of the solver (`_bisect.marked`).
fn from_solver(err: PyErr) -> PyErr {
    Python::attach(|py| noted(py, err, "from_solver", true))
}

fn py_err(e: core::CoreError) -> PyErr {
    match e {
        core::CoreError::Solver(message) => from_solver(SolverBuildError::new_err(message)),
        core::CoreError::Other(message) => spikes_err(message),
    }
}

/// ValueError("{name} must be {must}, got {v}"), `v` as Python writes it.
fn refused(py: Python<'_>, name: &str, must: &str, v: f64) -> PyErr {
    let got = PyFloat::new(py, v)
        .repr()
        .map_or_else(|_| v.to_string(), |r| r.to_string());
    PyValueError::new_err(format!("{name} must be {must}, got {got}"))
}

/// A run's tolerances and largest step, refused where the solver would take
/// them in silence (#435): a negative, NaN or infinite tolerance, and a
/// negative or NaN `max_step`, which it reads as "no limit". inf still
/// means that (`_common.check_run_arguments` lets it through), and so does
/// 0: `multi.mso_axon`'s default, 0.1 * t_end, is 0 for a t_end near the
/// smallest float, and that run is a valid one.
fn check_tols(py: Python<'_>, (rtol, atol, max_step): (f64, f64, f64)) -> PyResult<()> {
    for (name, v) in [("rtol", rtol), ("atol", atol)] {
        if v.is_nan() || v < 0.0 || v == f64::INFINITY {
            return Err(refused(py, name, ">= 0 and finite", v));
        }
    }
    if max_step.is_nan() || max_step < 0.0 {
        return Err(refused(
            py,
            "max_step",
            ">= 0 (0 or inf: no limit)",
            max_step,
        ));
    }
    Ok(())
}

/// An array argument: the object, kept as a plain reference while the
/// other arguments are converted, and its numbers, read by [`read`](Self::read)
/// only after that. Every array argument here is one of these.
///
/// No typed borrow of numpy's crate lives while Python can run (#435): such
/// a borrow takes the array's type, dimensions and layout as fixed, and
/// Python code (a later argument's `__float__`, say) can change all three
/// of the same object. So the extraction only checks that the object is
/// such an array now, for the TypeError with the argument's name, and
/// `read` checks everything again where it borrows.
struct Arr<'py, T, D>(Bound<'py, PyAny>, PhantomData<(T, D)>);
type Arr1<'py, T> = Arr<'py, T, Ix1>;
type Arr2<'py, T> = Arr<'py, T, Ix2>;

impl<'a, 'py, T: Element + 'a, D: Dimension + 'a> FromPyObject<'a, 'py> for Arr<'py, T, D> {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // before numpy's crate is first asked anything: see `ready_to_borrow`
        ready_to_borrow(ob.py())?;
        ob.cast::<PyArray<T, D>>()?;
        Ok(Self(ob.to_owned(), PhantomData))
    }
}

impl<'py, T: Element, D: Dimension> Arr<'py, T, D> {
    fn py(&self) -> Python<'py> {
        self.0.py()
    }

    /// `f` of the array's numbers, as the array is now. Call it after every
    /// argument of the call is converted, and run no Python in `f` (no call
    /// into Python, no object made or dropped, the GIL kept).
    ///
    /// The elements must lie where ndarray's views and slices look: aligned,
    /// and whole elements apart. numpy's crate checks neither, and reads one
    /// field of a packed record array at the wrong places, so any other
    /// array is copied first (`numpy.array`, which is Python's code: it runs
    /// before the borrow is taken). Then, with no Python in between: the
    /// type and dimensions are checked, the layout is checked, the array is
    /// borrowed, `f` reads it, and the borrow is given back.
    fn read<R>(&self, f: impl FnOnce(ArrayView<'_, T, D>) -> R) -> PyResult<R> {
        fn whole<T: Element, D: Dimension>(a: &Bound<'_, PyArray<T, D>>) -> bool {
            let size = std::mem::size_of::<T>() as isize;
            a.data().is_aligned() && a.strides().iter().all(|s| s % size == 0)
        }
        // the extraction's check again: the object may be another array now
        fn typed<'a, 'py, T: Element, D: Dimension>(
            ob: &'a Bound<'py, PyAny>,
        ) -> PyResult<&'a Bound<'py, PyArray<T, D>>> {
            ob.cast().map_err(|_| {
                PyTypeError::new_err(
                    "an array argument changed its type or its dimensions \
                     while the other arguments were read",
                )
            })
        }
        let py = self.py();
        // first, before every check below (done already, by the extraction)
        ready_to_borrow(py)?;
        let mut ob = self.0.clone();
        if !whole(typed::<T, D>(&ob)?) {
            // np.array, not the array's own copy(): a subclass may return any
            // layout there. This is a plain new array, aligned and contiguous.
            let order = [("order", "C")].into_py_dict(py)?;
            ob = py
                .import("numpy")?
                .call_method("array", (&ob,), Some(&order))?;
        }
        // numpy's borrow machinery is ready (`ready_to_borrow`, above),
        // so taking the borrow runs no Python; and the borrowed array is
        // checked whole again, type and dimensions too
        let a = typed::<T, D>(&ob)?.try_readonly()?;
        typed::<T, D>(a.as_any())?;
        if !whole(&a) {
            return Err(PyValueError::new_err(
                "an array argument changed while it was read",
            ));
        }
        Ok(f(a.as_array()))
    }
}

/// Whether [`ready_to_borrow`] has finished once in this process.
static READY: AtomicBool = AtomicBool::new(false);

/// Makes numpy's crate ready to check and to borrow an array, with arrays of
/// this module's own; a no-op after the first time.
///
/// The crate's first use in a process imports `numpy._core.multiarray`, and
/// its first borrow builds a table shared with other extensions. Both are
/// Python's code (pyo3's once-lock may also let another thread run), and
/// neither may run between an argument's last check and its borrow. So
/// this is called before an array argument is first looked at (`Arr`'s
/// extraction) and again at the start of `Arr::read`, before its checks.
/// The module's import does not call it: `msoaxon_core` imports, and its
/// functions without arrays work, where NumPy is not installed.
///
/// NumPy is imported here first, so that a NumPy that cannot be loaded is
/// Python's own ImportError: the crate panics where it finds none.
///
/// `get_array_module` comes before any array, so that Ctrl-C is a
/// KeyboardInterrupt (#585). To find NumPy's C interface the crate runs
/// Python code once (`numpy.lib.NumpyVersion`), where a signal's handler can
/// raise. This function returns that error and leaves the crate as it was, so
/// the next call tries again; the first array would panic on it. `msoaxon`
/// makes one call with an array when it is imported (`_fast.py`), so there
/// this happens in the import.
///
/// After it the crate only looks into modules that are loaded. Python code
/// runs there in two cases. Where another program has put a Python function
/// in the place of `builtins.__import__`, an error in it is still a panic. And
/// Python may ask the module's spec for its file, for the text of the error
/// that there is no table of borrows yet: the crate drops that error, and
/// with it a Ctrl-C in that moment.
///
/// Threads: `READY` is set only after the crate's own once-locks are
/// filled, and they stay filled. A thread that finds it unset does the
/// work itself (it may wait there for another thread, without the GIL);
/// either way the crate is ready when this returns. `Arr::read` may still
/// run Python after it, for the copy of an array that needs one, but that
/// is before its final checks: from those checks until the borrow is
/// given back, nothing lets go of the GIL or runs Python.
fn ready_to_borrow(py: Python<'_>) -> PyResult<()> {
    if READY.load(Relaxed) {
        return Ok(());
    }
    py.import("numpy")?;
    numpy::get_array_module(py)?;
    // the checks of `Arr::read` too, so each has run once
    let own = PyArray1::<f64>::zeros(py, 1, false).into_any();
    own.cast::<PyArray1<f64>>()?.try_readonly()?;
    PyArray1::<i64>::zeros(py, 1, false).try_readonly()?;
    PyArray2::<f64>::zeros(py, [1, 1], false).try_readonly()?;
    READY.store(true, Relaxed);
    Ok(())
}

/// A Python sequence argument as a `Vec`, or MemoryError where pyo3's own
/// `Vec<T>` panics or ends the process (#435): it asks for `len(ob)` entries
/// at once, so `range(2**61)` overflowed and a long list under a memory
/// limit aborted. Every sequence argument of this module is one of these,
/// the sequences inside a sequence too. Any object with the sequence
/// protocol but `str`, read by iterating it, as pyo3 reads one.
///
/// Its `len()` bounds it: the room for that many entries is asked for once,
/// and a sequence without a length, or one that gives more entries than it
/// said, is refused. So no sequence is read without end, and none grows
/// past what was asked for. (pyo3 read both for as long as they went on.)
///
/// Python runs here (`__len__`, `__iter__`, `__next__`, an entry's
/// `__float__` or `__index__`); only Python's own iterator is held then.
#[derive(Default)]
struct Seq<T>(Vec<T>);

impl<'a, 'py, T: FromPyObjectOwned<'py>> FromPyObject<'a, 'py> for Seq<T> {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if ob.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err("Can't extract `str` to `Vec`"));
        }
        // SAFETY: `ob` is a valid object, and the GIL is held.
        if unsafe { pyo3::ffi::PySequence_Check(ob.as_ptr()) } == 0 {
            return Err(CastError::new(ob, PySequence::type_object(ob.py()).into_any()).into());
        }
        let n = ob.len()?;
        let mut v: Vec<T> = Vec::new();
        v.try_reserve_exact(n).map_err(|_| no_room::<T>(n))?;
        for item in ob.try_iter()? {
            let item = item?;
            // counted before it is converted: an entry too many is not read
            if v.len() == n {
                return Err(PyValueError::new_err(format!(
                    "a sequence of {n} entries gave more than {n}"
                )));
            }
            v.push(item.extract::<T>().map_err(Into::into)?);
        }
        Ok(Seq(v))
    }
}

impl<T> Deref for Seq<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

/// An empty list with room for `n` entries, or `no_room`'s error.
fn sized<T>(n: usize) -> PyResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| no_room::<T>(n))?;
    Ok(v)
}

/// Python's `MemoryError` for a sequence of `n` entries of `T`.
fn no_room<T>(n: usize) -> PyErr {
    let mib = n as f64 * std::mem::size_of::<T>() as f64 / f64::from(1 << 20);
    PyMemoryError::new_err(format!(
        "{} {mib:.3} MiB for a sequence of {n} entries",
        integrate::NO_MEMORY
    ))
}

/// The longest stimulus name, in bytes: the longest that the models know
/// is far shorter.
const NAME_BYTES: usize = 64;

/// The numbers of `dict` (`gating`, `params`) under the names in `known`,
/// for the models' `from_map`; ValueError for a name in none of them.
///
/// Only known names are copied, each once, so the map is no larger than the
/// lists in `known`, whatever the dict holds: pyo3's `HashMap<String, f64>`
/// copied every key (#435).
///
/// Three passes, all over the dictionary itself (`PyDict_Next`,
/// `PyDict_GetItem`), never through a subclass's own `__iter__`, `keys` or
/// `__getitem__`, which may show other names than the ones the values are
/// read by. (1) Every name is checked; no Python runs, so the dict cannot
/// change under the pass. (2) The known names' values are taken, as
/// references. (3) Each is converted; its `__float__` is Python's code and
/// may change the dict, which nothing here reads again.
fn numbers(
    dict: &Bound<'_, PyDict>,
    what: &str,
    known: &[&[&'static str]],
) -> PyResult<HashMap<String, f64>> {
    let py = dict.py();
    let is_known = |name: &str| known.iter().any(|names| names.contains(&name));
    let (mut at, mut key) = (0, std::ptr::null_mut());
    // SAFETY: the GIL is held and `dict` is a dict; `key` is the dict's own
    // reference, valid until the dict changes, and nothing in this loop
    // runs Python: a str's type is checked and its UTF-8 read.
    while unsafe { pyo3::ffi::PyDict_Next(dict.as_ptr(), &mut at, &mut key, std::ptr::null_mut()) }
        != 0
    {
        let name = unsafe { Borrowed::from_ptr(py, key) };
        let name = name.cast::<PyString>()?;
        let name = name.to_str()?;
        if !is_known(name) {
            // the text of `from_map`, for a name short enough to quote
            return Err(PyValueError::new_err(if name.len() <= NAME_BYTES {
                format!("unknown {what} {name:?}")
            } else {
                format!("unknown {what} of {} bytes", name.len())
            }));
        }
    }
    let count = known.iter().map(|names| names.len()).sum();
    let mut values: Vec<(&'static str, Bound<'_, PyAny>)> = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| no_room::<(String, f64)>(count))?;
    for &name in known.iter().flat_map(|names| names.iter()) {
        if let Some(value) = dict.get_item(name)? {
            values.push((name, value));
        }
    }
    let mut map = HashMap::new();
    map.try_reserve(count)
        .map_err(|_| no_room::<(String, f64)>(count))?;
    for (name, value) in values {
        map.insert(name.to_string(), value.extract()?);
    }
    Ok(map)
}

/// `name`, or ValueError if it is longer than any name the models know:
/// it is copied, and an error text would hold all of it.
fn short_name<'s>(what: &str, name: &'s str) -> PyResult<&'s str> {
    if name.len() > NAME_BYTES {
        return Err(PyValueError::new_err(format!(
            "{what} must be at most {NAME_BYTES} bytes, got {}",
            name.len()
        )));
    }
    Ok(name)
}

/// A new Python object from the C API's answer, or the error it set: pyo3's
/// own constructors panic where Python has no memory for one.
///
/// SAFETY: `ptr` is a new reference or null with an error set.
unsafe fn made<'py>(py: Python<'py>, ptr: *mut pyo3::ffi::PyObject) -> PyResult<Bound<'py, PyAny>> {
    unsafe { Bound::from_owned_ptr_or_err(py, ptr) }
}

/// A Python float.
fn py_float(py: Python<'_>, x: f64) -> PyResult<Bound<'_, PyAny>> {
    // SAFETY: the GIL is held; the answer is new or null.
    unsafe { made(py, pyo3::ffi::PyFloat_FromDouble(x)) }
}

/// A Python int.
fn py_index(py: Python<'_>, i: usize) -> PyResult<Bound<'_, PyAny>> {
    // SAFETY: the GIL is held; the answer is new or null.
    unsafe { made(py, pyo3::ffi::PyLong_FromSize_t(i)) }
}

/// A trial's (spiked, t_last) as a Python tuple.
fn py_hit(py: Python<'_>, (spiked, t_last): (bool, f64)) -> PyResult<Bound<'_, PyAny>> {
    let t_last = py_float(py, t_last)?;
    let spiked = PyBool::new(py, spiked).to_owned().into_any();
    // SAFETY: the GIL is held; the tuple is new and only this code holds
    // it; `PyTuple_SetItem` takes over each reference, also when it fails.
    unsafe {
        let pair = made(py, pyo3::ffi::PyTuple_New(2))?;
        for (i, item) in [spiked, t_last].into_iter().enumerate() {
            if pyo3::ffi::PyTuple_SetItem(pair.as_ptr(), i as isize, item.into_ptr()) != 0 {
                return Err(PyErr::fetch(py));
            }
        }
        Ok(pair)
    }
}

/// A new list of `items`, grown entry by entry, each made by a function
/// that reports Python's MemoryError: pyo3's conversion of a `Vec`, and of
/// each number in it, panics when one does not fit.
fn list<'py>(
    py: Python<'py>,
    items: impl IntoIterator<Item = PyResult<Bound<'py, PyAny>>>,
) -> PyResult<Bound<'py, PyList>> {
    // SAFETY: the GIL is held; the answer is new or null, and a list.
    let out = unsafe { made(py, pyo3::ffi::PyList_New(0))?.cast_into_unchecked::<PyList>() };
    for item in items {
        out.append(item?)?;
    }
    Ok(out)
}

/// A copy of a 1-d array, or MemoryError where `to_vec` would end the
/// process (#435).
fn to_vec<T: Element + Copy>(a: &Arr1<'_, T>) -> PyResult<Vec<T>> {
    a.read(|a| {
        let mut v = Vec::new();
        v.try_reserve_exact(a.len())
            .map_err(|_| no_memory(a.len()))?;
        match a.as_slice() {
            Some(s) => v.extend_from_slice(s),
            None => v.extend(a.iter().copied()),
        }
        Ok(v)
    })?
}

/// A copy of `x` with no spare capacity, or the error where `to_vec` would
/// abort the process.
fn try_copy(x: &[f64]) -> Result<Vec<f64>, TryReserveError> {
    let mut v = Vec::new();
    v.try_reserve_exact(x.len())?;
    v.extend_from_slice(x);
    Ok(v)
}

/// Python's `MemoryError` for an array of `n` floats, as numpy words it.
fn no_memory(n: usize) -> PyErr {
    PyMemoryError::new_err(integrate::no_memory(n).into_message())
}

/// How often a run asks Python for signals such as Ctrl-C (#349): asking
/// takes the GIL, which another thread may hold for 5 ms.
const SIGNALS_EVERY: Duration = Duration::from_millis(100);
/// The steps between two looks at the clock, well under 1 ms of them.
const CLOCK_EVERY: u32 = 32;

/// Python's id of its main thread, the only one that handles signals; set
/// when the module is imported.
static MAIN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's steps since its last look at the clock.
    static STEPS: Cell<u32> = const { Cell::new(0) };
    /// When this thread last asked for signals.
    static ASKED: Cell<Option<Instant>> = const { Cell::new(None) };
    /// Whether this thread is asking now, so any call is a handler's.
    static ASKING: Cell<bool> = const { Cell::new(false) };
    /// What the signal's handler raised, from `interrupted` to `segment_err`.
    static RAISED: RefCell<Option<PyErr>> = const { RefCell::new(None) };
}

extern "C" {
    /// `threading.get_ident()`, from Python's stable ABI. Needs no GIL.
    fn PyThread_get_thread_ident() -> c_ulong;
}

/// Whether a signal's handler has raised (Ctrl-C: KeyboardInterrupt): the
/// stop that every integrator asks before each step
/// (`integrate::Integrator::with_stop`).
///
/// The steps and the clock are the thread's, not the run's, so a search of
/// many short runs asks as often as one long run. Python is asked while the
/// run holds its integrators, so whoever waits for one must not hold the
/// GIL, and the handler, which may call anything here, must not wait
/// (`Shared::lock`).
fn interrupted() -> bool {
    STEPS.set(STEPS.get() + 1);
    if STEPS.get() < CLOCK_EVERY {
        return false;
    }
    STEPS.set(0);
    // SAFETY: takes nothing and only reads the thread's id
    #[allow(clippy::useless_conversion)] // c_ulong: 32 bits on Windows, 64 elsewhere
    let me = u64::from(unsafe { PyThread_get_thread_ident() });
    if me != MAIN.load(Relaxed) || ASKED.get().is_some_and(|t| t.elapsed() < SIGNALS_EVERY) {
        return false;
    }
    let nested = ASKING.replace(true);
    let raised = Python::attach(|py| py.check_signals().err());
    ASKING.set(nested);
    ASKED.set(Some(Instant::now()));
    let stop = raised.is_some();
    RAISED.set(raised);
    stop
}

/// A lock that this thread holds already, or that a signal's handler would
/// have to wait for: waiting would never end.
struct Busy;

const BUSY: &str = "busy: a run on this thread is using it (a signal handler was called \
    during that run), or another thread is and a signal handler cannot wait";

impl From<Busy> for PyErr {
    fn from(_: Busy) -> PyErr {
        PyRuntimeError::new_err(BUSY)
    }
}

/// A mutex that refuses a second lock by the thread that holds it. A plain
/// one locks up there: a signal's handler, or a finalizer, runs in the middle
/// of a run and may call this module again (#349).
#[derive(Default)]
struct Shared<T> {
    data: Mutex<T>,
    /// `this_thread()` of the holder, 0 for none.
    holder: AtomicUsize,
}

/// A number no other living thread has, and never 0.
fn this_thread() -> usize {
    STEPS.with(|steps| std::ptr::from_ref(steps) as usize)
}

impl<T> Shared<T> {
    fn new(data: T) -> Self {
        Shared {
            data: Mutex::new(data),
            holder: AtomicUsize::new(0),
        }
    }

    /// The lock, once any other thread has let go of it; without `wait`,
    /// `Busy` instead of waiting.
    fn lock(&self, wait: bool) -> Result<Held<'_, T>, Busy> {
        // only this thread stores its own number, so Relaxed is enough
        if self.holder.load(Relaxed) == this_thread() {
            return Err(Busy);
        }
        let data = if wait {
            self.data.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            match self.data.try_lock() {
                Ok(data) => data,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => return Err(Busy),
            }
        };
        self.holder.store(this_thread(), Relaxed);
        Ok(Held {
            data,
            holder: &self.holder,
        })
    }
}

/// A held `Shared`.
struct Held<'a, T> {
    data: MutexGuard<'a, T>,
    holder: &'a AtomicUsize,
}

impl<T> Drop for Held<'_, T> {
    fn drop(&mut self) {
        self.holder.store(0, Relaxed); // before the mutex is let go
    }
}

impl<T> Deref for Held<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.data
    }
}

impl<T> DerefMut for Held<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.data
    }
}

/// `f(t, x)` of either right-hand side, as a new array.
///
/// A contiguous x is read in place; a strided view (a column of a 2-D
/// array, say) is copied first.
fn call<'py, R: integrate::Model>(
    rhs: &R,
    py: Python<'py>,
    t: f64,
    x: Arr1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    call_with(rhs.nstates(), |t, x, out| rhs.try_eval(t, x, out), py, t, x)
}

/// `call` for any `eval` of `n` states.
fn call_with<'py>(
    n: usize,
    eval: impl Fn(f64, &[f64], &mut [f64]) -> Result<(), core::CoreError>,
    py: Python<'py>,
    t: f64,
    x: Arr1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    // all of it while x is borrowed: Rust's code only, and the room for the
    // answer, a copy and the model's work space each asked for with a check
    let out = x.read(|x| -> Result<Vec<f64>, String> {
        if x.len() != n {
            return Err(format!("x has {} entries, expected {n}", x.len()));
        }
        let mut out: Vec<f64> = integrate::room(n)?;
        out.resize(n, 0.0);
        match x.as_slice() {
            Some(xs) => eval(t, xs, &mut out),
            None => eval(t, &integrate::gather(n, x.iter().copied())?, &mut out),
        }
        .map_err(core::CoreError::into_message)?;
        Ok(out)
    })?;
    Ok(PyArray1::from_vec(py, out.map_err(spikes_err)?))
}

/// The "Events" table from its `ev_*` arrays: all seven or none.
fn event_table(
    ev_t: Option<Arr1<'_, f64>>,
    ev_k: Option<Arr1<'_, i64>>,
    ev_g: Option<Arr1<'_, f64>>,
    ev_rise: Option<Arr1<'_, f64>>,
    ev_decay: Option<Arr1<'_, f64>>,
    ev_inv_peak: Option<Arr1<'_, f64>>,
    ev_e_rev: Option<Arr1<'_, f64>>,
) -> PyResult<Option<core::EventTable>> {
    // a table with a missing column is a bug
    match (ev_t, ev_k, ev_g, ev_rise, ev_decay, ev_inv_peak, ev_e_rev) {
        (None, None, None, None, None, None, None) => Ok(None),
        (Some(t), Some(k), Some(g), Some(rise), Some(decay), Some(inv_peak), Some(e_rev)) => {
            Ok(Some(core::EventTable {
                t: to_vec(&t)?,
                k: to_vec(&k)?,
                g: to_vec(&g)?,
                rise: to_vec(&rise)?,
                decay: to_vec(&decay)?,
                inv_peak: to_vec(&inv_peak)?,
                e_rev: to_vec(&e_rev)?,
            }))
        }
        _ => Err(PyValueError::new_err(
            "the ev_* arrays (t, k, g, rise, decay, inv_peak, e_rev) \
             go together: pass all seven or none",
        )),
    }
}

/// The `gating` dict's numbers (`numbers`).
fn gating_of(gating: &Bound<'_, PyDict>) -> PyResult<HashMap<String, f64>> {
    numbers(gating, "gating constant", &[core::Gating::NAMES])
}

/// The core's two-gate h current from the `two_gate_h` keyword.
fn two_gate((fast_share, fast, slow): (f64, [f64; 7], [f64; 7])) -> two_gate_h::TwoGateH {
    two_gate_h::TwoGateH {
        fast_share,
        fast: fast.into(),
        slow: slow.into(),
    }
}

/// The right-hand side of one `mso_axon` run: f(t, x) -> dx/dt.
#[pyclass(frozen, module = "msoaxon_core")]
struct MultiRhs {
    inner: core::MultiRhs,
    /// Whether it has no stimulus (`Integrator::quiet`).
    quiet: bool,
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
    /// `whole` puts all of a current or a Synaptic conductance into `k`
    /// (#472); False is msoAxon.m's share of it.
    /// `g_m` is the M-type K density per compartment (`Membrane.g_m`), or
    /// None: no M current, and the state is 7n long instead of 8n.
    /// `two_gate_h` is the two-gate h current as (fast share, fast, slow),
    /// each time constant the seven numbers of `constants.HTau` with the
    /// first divided by the rate factor; None: one gate. It adds n states.
    /// `axon_h` is the axon's own h activation curve as (one past its last
    /// compartment, `ainf`'s v, its k); None: the one in `gating`.
    #[new]
    #[pyo3(signature = (
        *, g_na, g_kht, g_klt, g_h, g_lk, vlk, na_vhalf, cap, sa, g_ax,
        parent, child, active, gating, stim_type, g_m=None, two_gate_h=None, axon_h=None,
        start=0.0, stop=0.0, amp=0.0, k=0, k2=0, f=0.0, epsg=(1.0, 1.0, 1.0),
        t_syn=None, g_syn=None, vsyn=0.0, diff=None, ev_t=None, ev_k=None,
        ev_g=None, ev_rise=None, ev_decay=None, ev_inv_peak=None, ev_e_rev=None,
        whole=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        g_na: Arr1<'_, f64>,
        g_kht: Arr1<'_, f64>,
        g_klt: Arr1<'_, f64>,
        g_h: Arr1<'_, f64>,
        g_lk: Arr1<'_, f64>,
        vlk: Arr1<'_, f64>,
        na_vhalf: Arr1<'_, f64>,
        cap: Arr1<'_, f64>,
        sa: Arr1<'_, f64>,
        g_ax: Arr1<'_, f64>,
        parent: Arr1<'_, i64>,
        child: Arr1<'_, i64>,
        active: [bool; 6],
        gating: &Bound<'_, PyDict>,
        stim_type: &str,
        g_m: Option<Arr1<'_, f64>>,
        two_gate_h: Option<(f64, [f64; 7], [f64; 7])>,
        axon_h: Option<(usize, f64, f64)>,
        start: f64,
        stop: f64,
        amp: f64,
        k: i64,
        k2: i64,
        f: f64,
        epsg: (f64, f64, f64),
        t_syn: Option<Arr1<'_, f64>>,
        g_syn: Option<Arr1<'_, f64>>,
        vsyn: f64,
        diff: Option<f64>,
        ev_t: Option<Arr1<'_, f64>>,
        ev_k: Option<Arr1<'_, i64>>,
        ev_g: Option<Arr1<'_, f64>>,
        ev_rise: Option<Arr1<'_, f64>>,
        ev_decay: Option<Arr1<'_, f64>>,
        ev_inv_peak: Option<Arr1<'_, f64>>,
        ev_e_rev: Option<Arr1<'_, f64>>,
        whole: bool,
    ) -> PyResult<Self> {
        let events = event_table(ev_t, ev_k, ev_g, ev_rise, ev_decay, ev_inv_peak, ev_e_rev)?;
        let params = core::Params {
            g_na: to_vec(&g_na)?,
            g_kht: to_vec(&g_kht)?,
            g_klt: to_vec(&g_klt)?,
            g_h: to_vec(&g_h)?,
            g_lk: to_vec(&g_lk)?,
            vlk: to_vec(&vlk)?,
            na_vhalf: to_vec(&na_vhalf)?,
            cap: to_vec(&cap)?,
            sa: to_vec(&sa)?,
            g_ax: to_vec(&g_ax)?,
            parent: to_vec(&parent)?,
            child: to_vec(&child)?,
            active,
            gating: core::Gating::from_map(&gating_of(gating)?).map_err(py_err)?,
            g_m: g_m.as_ref().map(to_vec).transpose()?,
        };
        let spec = core::StimSpec {
            stim_type: short_name("stim_type", stim_type)?.to_string(),
            start,
            stop,
            amp,
            k,
            k2,
            f,
            epsg,
            t_syn: t_syn.as_ref().map(to_vec).transpose()?,
            g_syn: g_syn.as_ref().map(to_vec).transpose()?,
            vsyn,
            diff,
            events,
            whole,
        };
        Ok(MultiRhs {
            quiet: stim_type == "none",
            inner: core::MultiRhs::new(params, &spec)
                .map_err(py_err)?
                .with_two_gate_h(two_gate_h.map(two_gate))
                .with_axon_h(axon_h),
        })
    }

    /// Returns dx/dt at time t for the state x (length 7n, 8n with the M
    /// gate) as a new array.
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        x: Arr1<'py, f64>,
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
    ///
    /// Raises MemoryError if its copy of the model does not fit. The
    /// solver's own matrices are not covered: a model with more
    /// compartments than memory holds can end the process here.
    fn integrator(&self) -> PyResult<Integrator> {
        Ok(Integrator {
            nv: integrate::Model::nv(&self.inner),
            quiet: self.quiet,
            inner: Shared::new(AnyIntegrator::Multi(
                integrate::Integrator::new(self.inner.try_clone().map_err(py_err)?)
                    .map_err(py_err)?
                    .with_stop(interrupted),
            )),
        })
    }
}

/// The right-hand side of one `two_cpt` run: f(t, x) -> dx/dt.
#[pyclass(frozen, module = "msoaxon_core")]
struct TwoCptRhs {
    inner: two::TwoCptRhs,
    /// Whether it has no stimulus (`Integrator::quiet`).
    quiet: bool,
}

#[pymethods]
impl TwoCptRhs {
    /// Builds the right-hand side of one run.
    ///
    /// `params` is `dataclasses.asdict` of `two.get_params`'s
    /// `TwoCptParams`, `gating` as for `MultiRhs`. The stimulus keywords
    /// are the fields of `_common.stimulus` that `two.applied_current`
    /// reads, with `epsg` = (1 / peak, decay, rise); "Events" takes its table as `MultiRhs` does
    /// (`ev_k` 0 is the soma, any other the axon compartment), and
    /// `two_gate_h` as `MultiRhs` does (2 more states).
    #[new]
    #[pyo3(signature = (
        *, params, gating, stim_type, two_gate_h=None, start=0.0, stop=0.0, amp=0.0,
        t_end=0.0, slope=0.0, t_top=0.0, two_pi_f=0.0,
        epsg=(1.0, 1.0, 1.0), t_syn=None, g_syn=None, vsyn=0.0, diff=None,
        ev_t=None, ev_k=None, ev_g=None, ev_rise=None, ev_decay=None,
        ev_inv_peak=None, ev_e_rev=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        params: &Bound<'_, PyDict>,
        gating: &Bound<'_, PyDict>,
        stim_type: &str,
        two_gate_h: Option<(f64, [f64; 7], [f64; 7])>,
        start: f64,
        stop: f64,
        amp: f64,
        t_end: f64,
        slope: f64,
        t_top: f64,
        two_pi_f: f64,
        epsg: (f64, f64, f64),
        t_syn: Option<Arr1<'_, f64>>,
        g_syn: Option<Arr1<'_, f64>>,
        vsyn: f64,
        diff: Option<f64>,
        ev_t: Option<Arr1<'_, f64>>,
        ev_k: Option<Arr1<'_, i64>>,
        ev_g: Option<Arr1<'_, f64>>,
        ev_rise: Option<Arr1<'_, f64>>,
        ev_decay: Option<Arr1<'_, f64>>,
        ev_inv_peak: Option<Arr1<'_, f64>>,
        ev_e_rev: Option<Arr1<'_, f64>>,
    ) -> PyResult<Self> {
        let events = event_table(ev_t, ev_k, ev_g, ev_rise, ev_decay, ev_inv_peak, ev_e_rev)?;
        let spec = two::TwoStimSpec {
            stim_type: short_name("stim_type", stim_type)?.to_string(),
            start,
            stop,
            amp,
            t_end,
            slope,
            t_top,
            two_pi_f,
            epsg,
            t_syn: t_syn.as_ref().map(to_vec).transpose()?,
            g_syn: g_syn.as_ref().map(to_vec).transpose()?,
            vsyn,
            diff,
            events,
        };
        Ok(TwoCptRhs {
            quiet: stim_type == "none",
            inner: two::TwoCptRhs::new(
                two::TwoParams::from_map(&numbers(
                    params,
                    "two_cpt parameter",
                    &[two::TwoParams::NAMES, two::TwoParams::UNREAD],
                )?)
                .map_err(py_err)?,
                core::Gating::from_map(&gating_of(gating)?).map_err(py_err)?,
                &spec,
            )
            .map_err(py_err)?
            .with_two_gate_h(two_gate_h.map(two_gate)),
        })
    }

    /// Returns dx/dt at time t for the state x (length 11, 13 with the
    /// M gates, 14 with the axon's KHT) as a new array.
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        x: Arr1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        call(&self.inner, py, t, x)
    }

    /// Returns a BDF integrator over this right-hand side (`Integrator`).
    fn integrator(&self) -> PyResult<Integrator> {
        Ok(Integrator {
            nv: integrate::Model::nv(&self.inner),
            quiet: self.quiet,
            inner: Shared::new(AnyIntegrator::Two(
                integrate::Integrator::new(self.inner.try_clone().map_err(py_err)?)
                    .map_err(py_err)?
                    .with_stop(interrupted),
            )),
        })
    }
}

/// One channel of a general cell: its gates' tables, its open fraction as
/// (weight, [(gate, power)]) terms, its reversal potential [mV], the
/// compartments that have it (0-based, rising) and its density in each.
type ChannelArgs<'py> = (
    Seq<Arr1<'py, f64>>,
    Seq<(f64, Seq<(usize, u32)>)>,
    f64,
    Arr1<'py, i64>,
    Arr1<'py, f64>,
);

/// The right-hand side of one run of a general cell: f(t, x) -> dx/dt
/// (`msoaxon/_general.py`; no public interface yet).
#[pyclass(frozen, module = "msoaxon_core")]
struct GeneralRhs {
    /// The cell without a work space: each call makes its own, as
    /// `MultiRhs` does, so threads share it without a lock.
    inner: general::Built,
    /// Whether it has no stimulus (`Integrator::quiet`).
    quiet: bool,
}

#[pymethods]
impl GeneralRhs {
    /// Builds the right-hand side of one run.
    ///
    /// `channels` is the cell's channels in its order, each a
    /// `ChannelArgs`; a gate's table is described in
    /// `msoaxon-engine/src/channel.rs`. The other arrays and the stimulus
    /// keywords are `MultiRhs`'s. The state is the voltages, then the
    /// gates as `block` places them.
    #[new]
    #[pyo3(signature = (
        *, channels, g_lk, vlk, cap, sa, g_ax, parent, child, stim_type,
        start=0.0, stop=0.0, amp=0.0, k=0, k2=0, f=0.0, epsg=(1.0, 1.0, 1.0),
        t_syn=None, g_syn=None, vsyn=0.0, diff=None, ev_t=None, ev_k=None,
        ev_g=None, ev_rise=None, ev_decay=None, ev_inv_peak=None, ev_e_rev=None,
        whole=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        channels: Seq<ChannelArgs<'_>>,
        g_lk: Arr1<'_, f64>,
        vlk: Arr1<'_, f64>,
        cap: Arr1<'_, f64>,
        sa: Arr1<'_, f64>,
        g_ax: Arr1<'_, f64>,
        parent: Arr1<'_, i64>,
        child: Arr1<'_, i64>,
        stim_type: &str,
        start: f64,
        stop: f64,
        amp: f64,
        k: i64,
        k2: i64,
        f: f64,
        epsg: (f64, f64, f64),
        t_syn: Option<Arr1<'_, f64>>,
        g_syn: Option<Arr1<'_, f64>>,
        vsyn: f64,
        diff: Option<f64>,
        ev_t: Option<Arr1<'_, f64>>,
        ev_k: Option<Arr1<'_, i64>>,
        ev_g: Option<Arr1<'_, f64>>,
        ev_rise: Option<Arr1<'_, f64>>,
        ev_decay: Option<Arr1<'_, f64>>,
        ev_inv_peak: Option<Arr1<'_, f64>>,
        ev_e_rev: Option<Arr1<'_, f64>>,
        whole: bool,
    ) -> PyResult<Self> {
        let events = event_table(ev_t, ev_k, ev_g, ev_rise, ev_decay, ev_inv_peak, ev_e_rev)?;
        // the room for each list is asked for with a check (#435)
        let mut specs = sized::<general::ChannelSpec>(channels.len())?;
        for (gates, open, e, at, g) in channels.0 {
            let mut tables = sized(gates.len())?;
            for gate in gates.iter() {
                tables.push(to_vec(gate)?);
            }
            let mut terms = sized(open.len())?;
            terms.extend(
                open.0
                    .into_iter()
                    .map(|(weight, factors)| (weight, factors.0)),
            );
            specs.push(general::ChannelSpec {
                gates: tables,
                open: terms,
                e,
                at: to_vec(&at)?,
                g: to_vec(&g)?,
            });
        }
        let cell = general::CellSpec {
            channels: specs,
            g_lk: to_vec(&g_lk)?,
            vlk: to_vec(&vlk)?,
            cap: to_vec(&cap)?,
            sa: to_vec(&sa)?,
            g_ax: to_vec(&g_ax)?,
            parent: to_vec(&parent)?,
            child: to_vec(&child)?,
        };
        let spec = core::StimSpec {
            stim_type: short_name("stim_type", stim_type)?.to_string(),
            start,
            stop,
            amp,
            k,
            k2,
            f,
            epsg,
            t_syn: t_syn.as_ref().map(to_vec).transpose()?,
            g_syn: g_syn.as_ref().map(to_vec).transpose()?,
            vsyn,
            diff,
            events,
            whole,
        };
        Ok(GeneralRhs {
            quiet: stim_type == "none",
            inner: general::Built::new(cell, &spec).map_err(py_err)?,
        })
    }

    /// Returns dx/dt at time t for the state x as a new array.
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        x: Arr1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let eval = |t, x: &[f64], out: &mut [f64]| self.inner.try_eval(t, x, out);
        call_with(self.inner.nstates(), eval, py, t, x)
    }

    /// The number of compartments.
    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    /// The length of the state.
    #[getter]
    fn nstates(&self) -> usize {
        self.inner.nstates()
    }

    /// Where `gate` of `channel` is in the state, as (first, one past the
    /// last): one place per compartment of the channel's list, in the
    /// list's order. None if the cell has no such gate.
    fn block(&self, channel: usize, gate: usize) -> Option<(usize, usize)> {
        self.inner.block(channel, gate).map(|b| (b.start, b.end))
    }

    /// The cell as the right-hand side holds it, every number to the bit:
    /// a dict of the constructor's cell keywords, `channels` a list of
    /// (gates, open, e, at, g). The stimulus is not in it.
    fn described<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let cell = self.inner.described().map_err(py_err)?;
        let out = PyDict::new(py);
        let channels = PyList::empty(py);
        for ch in cell.channels {
            let gates = PyList::empty(py);
            for table in ch.gates {
                gates.append(PyArray1::from_vec(py, table))?;
            }
            channels.append((
                gates,
                ch.open,
                ch.e,
                PyArray1::from_vec(py, ch.at),
                PyArray1::from_vec(py, ch.g),
            ))?;
        }
        out.set_item("channels", channels)?;
        for (name, values) in [
            ("g_lk", cell.g_lk),
            ("vlk", cell.vlk),
            ("cap", cell.cap),
            ("sa", cell.sa),
            ("g_ax", cell.g_ax),
        ] {
            out.set_item(name, PyArray1::from_vec(py, values))?;
        }
        out.set_item("parent", PyArray1::from_vec(py, cell.parent))?;
        out.set_item("child", PyArray1::from_vec(py, cell.child))?;
        Ok(out)
    }

    /// Returns a BDF integrator over this right-hand side (`Integrator`).
    fn integrator(&self) -> PyResult<Integrator> {
        Ok(Integrator {
            nv: self.inner.n(),
            quiet: self.quiet,
            inner: Shared::new(AnyIntegrator::General(
                integrate::Integrator::new(self.inner.rhs().map_err(py_err)?)
                    .map_err(py_err)?
                    .with_stop(interrupted),
            )),
        })
    }
}

/// One model's integrator, behind the one Python class.
enum AnyIntegrator {
    Multi(integrate::Integrator<core::MultiRhs>),
    Two(integrate::Integrator<two::TwoCptRhs>),
    General(integrate::Integrator<general::GeneralRhs>),
}

impl AnyIntegrator {
    /// `integrate::Integrator::run_segments` from the initial step `H0`.
    #[allow(clippy::too_many_arguments)]
    fn run_segments(
        &mut self,
        y0: &[f64],
        edges: &[f64],
        rtol: f64,
        atol: f64,
        max_step: f64,
        events: &integrate::Events,
    ) -> Result<integrate::Run, integrate::RunError> {
        let h0 = integrate::H0;
        match self {
            AnyIntegrator::Multi(it) => {
                it.run_segments(y0, edges, rtol, atol, max_step, h0, events)
            }
            AnyIntegrator::Two(it) => it.run_segments(y0, edges, rtol, atol, max_step, h0, events),
            AnyIntegrator::General(it) => {
                it.run_segments(y0, edges, rtol, atol, max_step, h0, events)
            }
        }
    }

    /// `integrate::Integrator::smallest_crossing`.
    #[allow(clippy::too_many_arguments)]
    fn smallest_crossing(
        &mut self,
        y0: &[f64],
        edges: &[f64],
        tols: (f64, f64, f64),
        events: &integrate::Events,
        prefix_peak: f64,
        search: (f64, f64, f64, f64),
        how: (bool, bool),
    ) -> Result<f64, searches::SearchError<integrate::ProbeError>> {
        match self {
            AnyIntegrator::Multi(it) => {
                it.smallest_crossing(y0, edges, tols, events, prefix_peak, search, how)
            }
            AnyIntegrator::Two(it) => {
                it.smallest_crossing(y0, edges, tols, events, prefix_peak, search, how)
            }
            AnyIntegrator::General(it) => {
                it.smallest_crossing(y0, edges, tols, events, prefix_peak, search, how)
            }
        }
    }

    /// `integrate::Integrator::halving`.
    fn halving(
        &mut self,
        y0: &[f64],
        edges: &[f64],
        tols: (f64, f64, f64),
        events: &integrate::Events,
        search: (f64, f64),
    ) -> Result<f64, searches::SearchError<integrate::ProbeError>> {
        match self {
            AnyIntegrator::Multi(it) => it.halving(y0, edges, tols, events, search),
            AnyIntegrator::Two(it) => it.halving(y0, edges, tols, events, search),
            AnyIntegrator::General(it) => it.halving(y0, edges, tols, events, search),
        }
    }

    /// `integrate::Integrator::delay_crossing`.
    #[allow(clippy::too_many_arguments)]
    fn delay_crossing(
        &mut self,
        y0: &[f64],
        span: (f64, f64),
        tols: (f64, f64, f64),
        stops: (integrate::Spike, bool),
        pair: (f64, (f64, f64)),
        prefix_peak: f64,
        search: (f64, f64),
    ) -> Result<Option<(f64, f64)>, searches::SearchError<integrate::RunError>> {
        match self {
            AnyIntegrator::Multi(it) => {
                it.delay_crossing(y0, span, tols, stops, pair, prefix_peak, search)
            }
            AnyIntegrator::Two(it) => {
                it.delay_crossing(y0, span, tols, stops, pair, prefix_peak, search)
            }
            AnyIntegrator::General(it) => {
                it.delay_crossing(y0, span, tols, stops, pair, prefix_peak, search)
            }
        }
    }

    /// `integrate::Integrator::pair_trials`.
    #[allow(clippy::too_many_arguments)]
    fn pair_trials(
        &mut self,
        y0: &[f64],
        t_end: f64,
        tols: (f64, f64, f64),
        stops: (integrate::Spike, bool),
        epsg_tau: (f64, f64),
        trials: &[(f64, f64, f64)],
        prefix: impl FnMut(f64) -> Result<Option<Vec<f64>>, integrate::RunError>,
    ) -> Result<Vec<(bool, f64)>, integrate::RunError> {
        match self {
            AnyIntegrator::Multi(it) => {
                it.pair_trials(y0, t_end, tols, stops, epsg_tau, trials, prefix)
            }
            AnyIntegrator::Two(it) => {
                it.pair_trials(y0, t_end, tols, stops, epsg_tau, trials, prefix)
            }
            AnyIntegrator::General(it) => {
                it.pair_trials(y0, t_end, tols, stops, epsg_tau, trials, prefix)
            }
        }
    }

    /// `integrate::Integrator::event_trials`.
    fn event_trials(
        &mut self,
        tables: impl IntoIterator<Item = core::EventTable>,
        y0: &[f64],
        t_end: f64,
        tols: (f64, f64, f64),
        stops: (integrate::Spike, bool),
        prefix: impl FnMut(f64) -> Result<Option<Vec<f64>>, integrate::RunError>,
    ) -> Result<Vec<(bool, f64)>, integrate::RunError> {
        match self {
            AnyIntegrator::Multi(it) => it.event_trials(tables, y0, t_end, tols, stops, prefix),
            AnyIntegrator::Two(it) => it.event_trials(tables, y0, t_end, tols, stops, prefix),
            AnyIntegrator::General(it) => it.event_trials(tables, y0, t_end, tols, stops, prefix),
        }
    }

    fn nnz(&self) -> usize {
        match self {
            AnyIntegrator::Multi(it) => it.nnz(),
            AnyIntegrator::Two(it) => it.nnz(),
            AnyIntegrator::General(it) => it.nnz(),
        }
    }

    /// `integrate::Integrator::hold_events`.
    fn hold_events(&mut self, n: usize) -> Result<(), core::CoreError> {
        match self {
            AnyIntegrator::Multi(it) => it.hold_events(n),
            AnyIntegrator::Two(it) => it.hold_events(n),
            AnyIntegrator::General(it) => it.hold_events(n),
        }
    }
}

/// The process's quiet-prefix cache (`Integrator.quiet_prefix`), one for
/// every model. Never held during a run or
/// while Python runs, so waiting for it is short, even in a handler.
static QUIET: LazyLock<Shared<quiet::QuietCache>> = LazyLock::new(Default::default);

/// The number of prefixes in the native quiet-prefix cache.
#[pyfunction]
fn quiet_cache_len() -> PyResult<usize> {
    Ok(QUIET.lock(true)?.len())
}

/// The bytes the buffers of the prefixes in the native quiet-prefix cache
/// take, as its limit counts them (`consts::QUIET_CACHE_BYTES`).
#[pyfunction]
fn quiet_cache_bytes() -> PyResult<usize> {
    Ok(QUIET.lock(true)?.bytes())
}

/// Empties the native quiet-prefix cache.
#[pyfunction]
fn quiet_cache_clear() -> PyResult<()> {
    QUIET.lock(true)?.clear();
    Ok(())
}

/// A diffsol failure on [a, b]:
/// RuntimeError("integration failed on [a, b]: diffsol: ..."), a and b in
/// Python's float repr; any other error stays ValueError. A run that a
/// signal stopped raises what the signal's handler raised, and one whose
/// trajectory does not fit in memory a MemoryError.
fn segment_err(py: Python<'_>, a: f64, b: f64, e: core::CoreError) -> PyErr {
    if let core::CoreError::Other(message) = e {
        if message == integrate::STOPPED {
            if let Some(raised) = RAISED.take() {
                return raised;
            }
        }
        if message == BUSY {
            return Busy.into();
        }
        if let Some(at) = message.strip_prefix(integrate::TOO_SHORT) {
            // for _common.input_error, which names the caller's argument
            return noted(
                py,
                PyValueError::new_err(message.clone()),
                "too_short_at",
                at,
            );
        }
        return spikes_err(message);
    }
    let repr = |x: f64| PyFloat::new(py, x).repr().map(|r| r.to_string());
    match (repr(a), repr(b)) {
        (Ok(a), Ok(b)) => from_solver(SolverError::new_err(format!(
            "integration failed on [{a}, {b}]: {e}"
        ))),
        (Err(err), _) | (_, Err(err)) => err,
    }
}

/// The same for a search's run, with the run's amplitude as the exception's
/// `amplitude` (`_dispatch.untested` names it, #477).
fn probe_err(py: Python<'_>, (at, (a, b, e)): integrate::ProbeError) -> PyErr {
    // not on what a signal's handler raised: that is the caller's object
    let solver = matches!(e, core::CoreError::Solver(_));
    let err = segment_err(py, a, b, e);
    if solver {
        noted(py, err, "amplitude", at)
    } else {
        err
    }
}

/// A (t, y, stopped) Python tuple's arrays: y reshaped to (n_t, n).
/// A spike stop from Python, as `integrate::Spike`: the pair
/// (axon_col, factor) as it was, or with a base as a third item.
#[derive(Clone, Copy)]
struct SpikeArg(usize, f64, Option<f64>);

impl<'a, 'py> FromPyObject<'a, 'py> for SpikeArg {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok((axon_col, factor, base)) = ob.extract::<(usize, f64, Option<f64>)>() {
            return Ok(SpikeArg(axon_col, factor, base));
        }
        // what is no triple is refused as the pair always was
        let (axon_col, factor) = ob.extract::<(usize, f64)>()?;
        Ok(SpikeArg(axon_col, factor, None))
    }
}

/// The one place that refuses a spike's base (#621): one that is no
/// finite number, and one with a settled stop, in either form (the stop's
/// numbers, or the flag of the searches and trials): that stop compares
/// with the soma alone.
fn check_base(py: Python<'_>, spike: SpikeArg, settled: bool) -> PyResult<()> {
    match spike.2 {
        Some(base) if !base.is_finite() || settled => {
            let wanted = "finite, with no settled stop";
            Err(refused(py, "the spike base", wanted, base))
        }
        _ => Ok(()),
    }
}

type RunArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, bool);

/// `v` as numpy should hold it: without the spare capacity that growing left,
/// which the array would keep for life. If that copy does not fit, `v` as it is.
fn fitted(v: Vec<f64>) -> Vec<f64> {
    if v.capacity() == v.len() {
        return v;
    }
    try_copy(&v).unwrap_or(v)
}

/// A run as `RunArrays` (`n` states). numpy takes the vectors over: copying
/// them through `PyArray1::from_slice` panics when memory is short (#265).
fn run_arrays(py: Python<'_>, run: integrate::Run, n: usize) -> PyResult<RunArrays<'_>> {
    let n_t = run.t.len();
    let y = PyArray1::from_vec(py, fitted(run.y)).reshape([n_t, n])?;
    Ok((PyArray1::from_vec(py, fitted(run.t)), y, run.stopped))
}

/// An "Events" table's columns: t, k, g, rise, decay, inv_peak, e_rev.
type Columns = (
    Seq<f64>,
    Seq<i64>,
    Seq<f64>,
    Seq<f64>,
    Seq<f64>,
    Seq<f64>,
    Seq<f64>,
);

/// diffsol's BDF over one `MultiRhs` or `TwoCptRhs`.
///
/// diffsol keeps scratch space in `RefCell`s, so the integrator is `Send`
/// but not `Sync`; the lock makes the class shareable as pyo3 requires.
#[pyclass(frozen, module = "msoaxon_core")]
struct Integrator {
    inner: Shared<AnyIntegrator>,
    /// The number of voltages, the first states: the events' columns are
    /// among them. Held here so that checking them waits for no run.
    nv: usize,
    /// Whether its run has no stimulus (stim_type "none"), for `check_quiet`.
    quiet: bool,
}

#[pymethods]
impl Integrator {
    /// `_solve.integrate`'s loop in one call: solves the segments between
    /// consecutive `edges` (two or more), the first from y0 and each later
    /// one from the last state of the one before, until edges[-1] or an
    /// event; see `integrate::Integrator::run_segments`. `[a, b]` is
    /// one segment.
    ///
    /// `spike` is (axon_col, factor) of `_solve.spike_event`, `settled`
    /// (t_off, axon_col, factor * SETTLED_FRACTION) of
    /// `_solve.settled_event`; None leaves that event out. Returns
    /// (t, y, stopped): t from edges[0] (y0 included) through every accepted
    /// step to edges[-1] or the event, each later segment's duplicated start
    /// dropped; y shaped (len(t), n_states); stopped whether an event fired.
    ///
    /// `max_step` is the largest step; 0 and inf both mean no limit.
    ///
    /// Raises RuntimeError("integration failed on [a, b]: diffsol: ...")
    /// for diffsol's failures; ValueError for bad arguments; MemoryError
    /// for arguments or a trajectory that do not fit.
    #[pyo3(signature = (y0, edges, rtol, atol, max_step, spike=None, settled=None))]
    #[allow(clippy::too_many_arguments)]
    fn run_segments<'py>(
        &self,
        py: Python<'py>,
        y0: Arr1<'py, f64>,
        edges: Seq<f64>,
        rtol: f64,
        atol: f64,
        max_step: f64,
        spike: Option<SpikeArg>,
        settled: Option<(f64, usize, f64)>,
    ) -> PyResult<RunArrays<'py>> {
        let (run, _, n) = self.solve(py, y0, &edges, (rtol, atol, max_step), spike, settled)?;
        run_arrays(py, run, n)
    }

    /// run_segments, read out as `_solve.spike_decision` reads its (t, y):
    /// (spiked, peak, t_last) from the run's rows, with the spike event's
    /// axon_col and factor and edges[-1] as t_end; no trajectory crosses
    /// the binding.
    #[pyo3(signature = (y0, edges, rtol, atol, max_step, spike, settled=None))]
    #[allow(clippy::too_many_arguments)]
    fn decide_segments<'py>(
        &self,
        py: Python<'py>,
        y0: Arr1<'py, f64>,
        edges: Seq<f64>,
        rtol: f64,
        atol: f64,
        max_step: f64,
        spike: SpikeArg,
        settled: Option<(f64, usize, f64)>,
    ) -> PyResult<(bool, f64, f64)> {
        let tols = (rtol, atol, max_step);
        let (run, events, n) = self.solve(py, y0, &edges, tols, Some(spike), settled)?;
        let spike = events.spike.expect("spike was given");
        let (spiked, peak) = run.decision(n, &spike, edges[edges.len() - 1]);
        Ok((spiked, peak, run.t[run.t.len() - 1]))
    }

    /// `_bisect.smallest_crossing` over `_dispatch.response` with every
    /// run in Rust (`integrate::Integrator::smallest_crossing`): each probe
    /// is decide_segments(y0, edges, ...) at its amplitude, its peak folded
    /// with `prefix_peak` (the quiet prefix's, or -inf), the spike factor
    /// the level. With `scan`, `_bisect.lowest_crossing` instead, which
    /// takes no `descent`. With `quiet` the run at zero is known to be
    /// silent and is not made (`_bisect.Own.quiet`). Returns the smallest amplitude that spikes, or
    /// inf; raises as `smallest_crossing` and run_segments do.
    #[pyo3(signature = (y0, edges, rtol, atol, max_step, spike, settled, prefix_peak, guess, ceiling, rel_tol, *, descent=searches::DESCENT, scan=false, quiet=false))]
    #[allow(clippy::too_many_arguments)]
    fn smallest_crossing<'py>(
        &self,
        py: Python<'py>,
        y0: Arr1<'py, f64>,
        edges: Seq<f64>,
        rtol: f64,
        atol: f64,
        max_step: f64,
        spike: SpikeArg,
        settled: Option<(f64, usize, f64)>,
        prefix_peak: f64,
        guess: f64,
        ceiling: f64,
        rel_tol: f64,
        descent: f64,
        scan: bool,
        quiet: bool,
    ) -> PyResult<f64> {
        let tols = (rtol, atol, max_step);
        let (y0, events) = self.checked(y0, &edges, tols, Some(spike), settled)?;
        let how = (scan, quiet);
        let found = py.detach(|| -> Result<_, Busy> {
            let mut it = self.held()?;
            let search = (guess, ceiling, rel_tol, descent);
            Ok(it.smallest_crossing(&y0, &edges, tols, &events, prefix_peak, search, how))
        })?;
        found.map_err(|e| search_err(py, e.map(|e| probe_err(py, e))))
    }

    /// `threshold._search` (BinarySearch.m's halving) over
    /// `_dispatch.spikes` with every run in Rust
    /// (`integrate::Integrator::halving`): each probe sets the amplitude on
    /// this run. Returns the last amplitude tested; raises as run_segments
    /// does, or ValueError for a zoom that is not > 0.
    #[pyo3(signature = (y0, edges, rtol, atol, max_step, spike, settled, max_i, zoom))]
    #[allow(clippy::too_many_arguments)]
    fn halving<'py>(
        &self,
        py: Python<'py>,
        y0: Arr1<'py, f64>,
        edges: Seq<f64>,
        rtol: f64,
        atol: f64,
        max_step: f64,
        spike: SpikeArg,
        settled: Option<(f64, usize, f64)>,
        max_i: f64,
        zoom: f64,
    ) -> PyResult<f64> {
        if max_i.is_nan() {
            // every comparison with it is false: no run, and 0 as the answer
            return Err(refused(py, "max_i", "a number", max_i));
        }
        let tols = (rtol, atol, max_step);
        let (y0, events) = self.checked(y0, &edges, tols, Some(spike), settled)?;
        let found = py.detach(|| -> Result<_, Busy> {
            let mut it = self.held()?;
            Ok(it.halving(&y0, &edges, tols, &events, (max_i, zoom)))
        })?;
        found.map_err(|e| search_err(py, e.map(|e| probe_err(py, e))))
    }

    /// `coincidence.window`'s delay search over an EPSG pair, every run in
    /// Rust (`integrate::Integrator::delay_crossing`): edges are (t0,
    /// t_end), t0 the end of the quiet prefix y0 comes from (0 without
    /// one); settled whether the runs stop when settled; start and epsg_tau
    /// the pair's. Returns None if the run at max_delay spiked, else the
    /// final (x_no, x_yes) delay bracket; raises as run_segments does, and
    /// ValueError unless max_delay is finite and >= 0 and delay_tol finite
    /// and > 0.
    #[pyo3(signature = (y0, edges, rtol, atol, max_step, spike, settled, start, epsg_tau, prefix_peak, max_delay, delay_tol))]
    #[allow(clippy::too_many_arguments)]
    fn delay_crossing<'py>(
        &self,
        py: Python<'py>,
        y0: Arr1<'py, f64>,
        edges: (f64, f64),
        rtol: f64,
        atol: f64,
        max_step: f64,
        spike: SpikeArg,
        settled: bool,
        start: f64,
        epsg_tau: (f64, f64),
        prefix_peak: f64,
        max_delay: f64,
        delay_tol: f64,
    ) -> PyResult<Option<(f64, f64)>> {
        // `coincidence`'s rules for its own arguments (`_check_max_delay`,
        // `check_positive`): from an infinite delay the search never
        // halves, and a tolerance that is not > 0 is never reached
        if !max_delay.is_finite() || max_delay < 0.0 {
            return Err(refused(py, "max_delay", ">= 0 and finite", max_delay));
        }
        if !delay_tol.is_finite() || delay_tol.partial_cmp(&0.0) != Some(Greater) {
            return Err(refused(py, "delay_tol", "> 0 and finite", delay_tol));
        }
        // the pair's first onset, as `_common.check_stimulus` checks it
        if !start.is_finite() {
            return Err(refused(py, "start", "finite", start));
        }
        let tols = (rtol, atol, max_step);
        check_base(py, spike, settled)?;
        let (y0, events) = self.checked(y0, &[edges.0, edges.1], tols, Some(spike), None)?;
        let spike = events.spike.expect("given");
        let found = py.detach(|| -> Result<_, Busy> {
            let mut it = self.held()?;
            let search = (max_delay, delay_tol);
            let (stops, pair) = ((spike, settled), (start, epsg_tau));
            Ok(it.delay_crossing(&y0, edges, tols, stops, pair, prefix_peak, search))
        })?;
        found.map_err(|e| search_err(py, e.map(|(a, b, e)| segment_err(py, a, b, e))))
    }

    /// `probability_trials`' EPSG-pair trials, every run in Rust
    /// (`integrate::Integrator::pair_trials`): per (amp, t1, t2) this run
    /// with its amplitude and onsets set, from y0 at 0, or from `quiet`'s
    /// run_segments(y0, [0, b], ...) when the onsets leave a quiet prefix
    /// [0, b]; spike and settled as in delay_crossing (settled: whether the
    /// caller stops settled runs). Returns each trial's (spiked, t_last);
    /// raises as run_segments does.
    #[pyo3(signature = (y0, t_end, rtol, atol, max_step, spike, settled, epsg_tau, trials, quiet))]
    #[allow(clippy::too_many_arguments)]
    fn pair_trials<'py>(
        &self,
        py: Python<'py>,
        y0: Arr1<'py, f64>,
        t_end: f64,
        rtol: f64,
        atol: f64,
        max_step: f64,
        spike: SpikeArg,
        settled: bool,
        epsg_tau: (f64, f64),
        trials: Seq<(f64, f64, f64)>,
        quiet: Bound<'py, Integrator>,
    ) -> PyResult<Bound<'py, PyList>> {
        let tols = (rtol, atol, max_step);
        check_base(py, spike, settled)?;
        let (y0, events) = self.checked(y0, &[0.0, t_end], tols, Some(spike), None)?;
        let stops = (events.spike.expect("given"), settled);
        // as `coincidence` refuses them (a delay must be finite): an onset
        // that is no time made a resting run that said "no spike"
        let mut onsets = trials.iter().flat_map(|&(_, t1, t2)| [t1, t2]);
        if let Some(t) = onsets.find(|t| !t.is_finite()) {
            return Err(refused(py, "every onset of a pair", "finite", t));
        }
        let quiet = quiet.get();
        self.check_quiet(quiet)?;
        let found = py.detach(|| -> Result<_, Busy> {
            let mut it = self.held()?;
            let mut q = quiet.held()?;
            let none = integrate::Events::default();
            let prefix = |b: f64| {
                let run = q.run_segments(&y0, &[0.0, b], rtol, atol, max_step, &none)?;
                usable(&run, y0.len(), b, &stops.0)
            };
            Ok(it.pair_trials(&y0, t_end, tols, stops, epsg_tau, &trials, prefix))
        })?;
        let found = found.map_err(|(a, b, e)| segment_err(py, a, b, e))?;
        list(py, found.into_iter().map(|hit| py_hit(py, hit)))
    }

    /// The stimulus-free start of a run: run_segments(y0, [0, b],
    /// ...) with no events, from the process's quiet-prefix cache
    /// (`QUIET`) when `key` with y0, b and the tolerances is held there,
    /// else solved and cached. `key` encodes the model settings; the floats are keyed by their bits.
    #[allow(clippy::too_many_arguments)]
    fn quiet_prefix<'py>(
        &self,
        py: Python<'py>,
        key: &[u8],
        y0: Arr1<'py, f64>,
        b: f64,
        rtol: f64,
        atol: f64,
        max_step: f64,
    ) -> PyResult<RunArrays<'py>> {
        check_tols(py, (rtol, atol, max_step))?;
        if !b.is_finite() {
            return Err(refused(py, "b", "finite", b));
        }
        let y0 = to_vec(&y0)?;
        let n = y0.len();
        let run = py
            .detach(|| self.cached_prefix(key, &y0, b, (rtol, atol, max_step)))
            .map_err(|(a, b, e)| segment_err(py, a, b, e))?;
        // the cache keeps its run, so the caller's arrays are copies
        let copy = |x: &[f64]| try_copy(x).map_err(|_| no_memory(x.len()));
        let run = integrate::Run {
            t: copy(&run.t)?,
            y: copy(&run.y)?,
            stopped: run.stopped,
        };
        run_arrays(py, run, n)
    }

    /// `coincidence.trial_spikes`' runs in one call: for each table (the
    /// columns of `synaptic.event_arrays`), this "Events" run with its
    /// events, read out as decide_segments' (spiked, t_last)
    /// (`integrate::Integrator::event_trials`).
    /// A trial's quiet prefix is `quiet.quiet_prefix(key, y0, b, ...)`:
    /// `quiet` is the stimulus-free run's integrator (not this one), `key`
    /// its key. `settled` is whether the runs stop when settled. Raises as
    /// run_segments does, for the first trial that fails.
    #[pyo3(signature = (quiet, key, y0, t_end, rtol, atol, max_step, spike, settled, tables))]
    #[allow(clippy::too_many_arguments)]
    fn event_trials<'py>(
        &self,
        py: Python<'py>,
        quiet: Py<Integrator>,
        key: &[u8],
        y0: Arr1<'py, f64>,
        t_end: f64,
        rtol: f64,
        atol: f64,
        max_step: f64,
        spike: SpikeArg,
        settled: bool,
        tables: Seq<Columns>,
    ) -> PyResult<Bound<'py, PyList>> {
        let tols = (rtol, atol, max_step);
        check_base(py, spike, settled)?;
        let (y0, events) = self.checked(y0, &[0.0, t_end], tols, Some(spike), None)?;
        let stops = (events.spike.expect("given"), settled);
        let n = y0.len();
        // every trial's onsets before the first run (`synaptic` wants each
        // in [0, t_end)); the model refuses them too, trial by trial
        let mut onsets = tables.iter().flat_map(|table| table.0.iter());
        if let Some(&t) = onsets.find(|t| !t.is_finite()) {
            return Err(refused(py, "every event onset", "finite", t));
        }
        self.check_quiet(quiet.get())?;
        let hits = py.detach(|| -> Result<_, Busy> {
            let mut it = self.held()?;
            let prefix = |b| {
                let run = quiet.get().cached_prefix(key, &y0, b, tols)?;
                usable(&run, n, b, &stops.0)
            };
            let tables = tables
                .0
                .into_iter()
                .map(|(t, k, g, rise, decay, inv_peak, e_rev)| core::EventTable {
                    t: t.0,
                    k: k.0,
                    g: g.0,
                    rise: rise.0,
                    decay: decay.0,
                    inv_peak: inv_peak.0,
                    e_rev: e_rev.0,
                });
            Ok(it.event_trials(tables, &y0, t_end, tols, stops, prefix))
        })?;
        let hits = hits.map_err(|(a, b, e)| segment_err(py, a, b, e))?;
        list(py, hits.into_iter().map(|hit| py_hit(py, hit)))
    }

    /// The number of entries in the Jacobian pattern.
    #[getter]
    fn nnz(&self, py: Python<'_>) -> PyResult<usize> {
        // without the GIL: a run holding the lock may need it (`interrupted`)
        Ok(py.detach(|| self.held().map(|it| it.nnz()))?)
    }

    /// Holds the run's first `n` events ("Events" only) at their peaks
    /// while the searches set the amplitude: an event source run with
    /// I = 1 whose amplitude scales only the rest. ValueError for another
    /// stimulus or more events than the run has.
    fn hold_events(&self, py: Python<'_>, n: usize) -> PyResult<()> {
        // without the GIL, as nnz
        py.detach(|| self.held().map(|mut it| it.hold_events(n)))?
            .map_err(py_err)
    }
}

impl Integrator {
    /// Refuses trials whose prefixes `quiet` cannot run, before either is
    /// locked. The trials hold `self` while they wait for `quiet`, so two
    /// calls with the roles swapped would wait for each other for ever: only
    /// a run without a stimulus is ever waited for so, and it has no trials.
    fn check_quiet(&self, quiet: &Integrator) -> PyResult<()> {
        let problem = if std::ptr::eq(quiet, self) {
            "quiet must be another integrator"
        } else if !quiet.quiet {
            "quiet must be the integrator of a run without a stimulus (\"none\")"
        } else if self.quiet {
            "trials need the integrator of a run with a stimulus, not of \"none\""
        } else {
            return Ok(());
        };
        Err(PyValueError::new_err(problem))
    }

    /// The integrator, once no other thread is using it. A handler does not
    /// wait: that thread may itself be waiting for the interrupted run's.
    fn held(&self) -> Result<Held<'_, AnyIntegrator>, Busy> {
        self.inner.lock(!ASKING.get())
    }

    /// quiet_prefix's run, from `QUIET` or solved and cached.
    fn cached_prefix(
        &self,
        key: &[u8],
        y0: &[f64],
        b: f64,
        (rtol, atol, max_step): (f64, f64, f64),
    ) -> Result<Arc<integrate::Run>, integrate::RunError> {
        // of its final size: the cache counts the room that it holds. The
        // size is the caller's (key and y0), so it is summed with checks and
        // asked for: MemoryError where `with_capacity` panics or aborts
        let size = y0
            .len()
            .checked_add(4)
            .and_then(|floats| floats.checked_mul(8))
            .and_then(|bytes| bytes.checked_add(key.len()))
            .and_then(|bytes| bytes.checked_add(8));
        let short = || (0.0, b, integrate::no_memory(size.unwrap_or(usize::MAX) / 8));
        let mut full = Vec::new();
        full.try_reserve_exact(size.ok_or_else(short)?)
            .map_err(|_| short())?;
        full.extend_from_slice(&(key.len() as u64).to_le_bytes());
        full.extend_from_slice(key);
        for v in y0.iter().chain(&[b, rtol, atol, max_step]) {
            full.extend_from_slice(&v.to_le_bytes());
        }
        let busy = |_| (0.0, b, core::CoreError::Other(BUSY.into()));
        let held = QUIET.lock(true).map_err(busy)?.get(&full);
        if let Some(run) = held {
            return Ok(run);
        }
        let events = integrate::Events::default();
        let mut run = {
            let mut it = self.held().map_err(busy)?;
            it.run_segments(y0, &[0.0, b], rtol, atol, max_step, &events)?
        };
        // kept, so no spare room; if that copy does not fit, the cache counts
        // the room of the vectors as they are
        (run.t, run.y) = (fitted(run.t), fitted(run.y));
        Ok(QUIET.lock(true).map_err(busy)?.insert(full, run))
    }

    /// run_segments' checks and solve, and the length of y0: see
    /// [`checked`](Self::checked).
    fn solve(
        &self,
        py: Python<'_>,
        y0: Arr1<'_, f64>,
        edges: &[f64],
        (rtol, atol, max_step): (f64, f64, f64),
        spike: Option<SpikeArg>,
        settled: Option<(f64, usize, f64)>,
    ) -> PyResult<(integrate::Run, integrate::Events, usize)> {
        let (y0, events) = self.checked(y0, edges, (rtol, atol, max_step), spike, settled)?;
        let run = py.detach(|| {
            self.held()
                .map(|mut it| it.run_segments(&y0, edges, rtol, atol, max_step, &events))
        })?;
        let run = run.map_err(|(a, b, e)| segment_err(py, a, b, e))?;
        Ok((run, events, y0.len()))
    }

    /// A run's arguments checked: the events from `_solve`'s specs, their
    /// columns checked to be voltages, and two edges or more. And what a run
    /// would take in silence or never return from (#435): the tolerances
    /// (`check_tols`), an edge that is not finite (a run to inf has no end),
    /// and a NaN spike factor or settled level (an event that never fires).
    fn checked(
        &self,
        y0: Arr1<'_, f64>,
        edges: &[f64],
        tols: (f64, f64, f64),
        spike: Option<SpikeArg>,
        settled: Option<(f64, usize, f64)>,
    ) -> PyResult<(Vec<f64>, integrate::Events)> {
        let py = y0.py();
        check_tols(py, tols)?;
        if let Some(&edge) = edges.iter().find(|e| !e.is_finite()) {
            return Err(refused(py, "every edge", "finite", edge));
        }
        if let Some(SpikeArg(_, factor, _)) = spike.filter(|s| s.1.is_nan()) {
            return Err(refused(py, "the spike factor", "a number", factor));
        }
        if let Some(spike) = spike {
            check_base(py, spike, settled.is_some())?;
        }
        if let Some((t_off, _, _)) = settled.filter(|s| s.0.is_nan()) {
            // no time is after it: the run would never stop as settled
            return Err(refused(py, "the settled t_off", "a number", t_off));
        }
        if let Some((_, _, level)) = settled.filter(|s| s.2.is_nan()) {
            return Err(refused(py, "the settled level", "a number", level));
        }
        let y0 = to_vec(&y0)?;
        let n = self.nv.min(y0.len());
        let events = integrate::Events {
            spike: spike.map(|SpikeArg(axon_col, factor, base)| integrate::Spike {
                axon_col,
                factor,
                base,
            }),
            settled: settled.map(|(t_off, axon_col, threshold)| {
                integrate::Settled::new(t_off, axon_col, threshold)
            }),
        };
        events
            .check(n)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if edges.len() < 2 {
            return Err(PyValueError::new_err(format!(
                "need two edges or more, got {}",
                edges.len()
            )));
        }
        Ok((y0, events))
    }
}

/// `Table::interp` at one point: `np.interp(x, xs, ys, 0.0, 0.0)`, the
/// contract of `synaptic.interp_g`. Exposed so the tests can hold the port
/// of numpy's interpolation to numpy (tests/test_fast.py).
#[pyfunction]
fn interp(xs: Arr1<'_, f64>, ys: Arr1<'_, f64>, x: f64) -> PyResult<f64> {
    let table = core::Table {
        x: to_vec(&xs)?,
        y: to_vec(&ys)?,
    };
    if table.x.is_empty() || table.x.len() != table.y.len() {
        return Err(PyValueError::new_err(
            "xs and ys must be non-empty and the same length",
        ));
    }
    if table.x[0].is_nan() {
        // no sample is at or below x then: `Table::interp` would panic
        return Err(PyValueError::new_err("xs must not start with nan"));
    }
    Ok(table.interp(x))
}

/// `channel::curves`, for the tests that hold the gates of channel files
/// to `msoaxon._channel_file` (#615): the steady state of a gate's table,
/// its time constant [ms] and the slopes of both [per mV] at the voltages
/// `v`. Private, and no part of the general cell's binding (#618).
#[pyfunction]
fn _channel_curves<'py>(
    py: Python<'py>,
    table: Arr1<'py, f64>,
    v: Arr1<'py, f64>,
) -> PyResult<Bound<'py, PyList>> {
    let out = channel::curves(&to_vec(&table)?, &to_vec(&v)?).map_err(py_err)?;
    // four arrays: numpy's crate panics if one cannot be made
    list(
        py,
        out.into_iter()
            .map(|c| Ok(PyArray1::from_vec(py, c).into_any())),
    )
}

/// `coincidence.half_width` (`half_width::half_width`), raising what the
/// Python function raises.
#[pyfunction(name = "half_width")]
fn half_width_py(
    py: Python<'_>,
    delays: Arr1<'_, f64>,
    thresholds: Arr1<'_, f64>,
    margin: f64,
) -> PyResult<f64> {
    use half_width::HalfWidthError::*;
    half_width::half_width(&to_vec(&delays)?, &to_vec(&thresholds)?, margin).map_err(|e| match e {
        Margin(m) => match PyFloat::new(py, m).repr() {
            Ok(r) => PyValueError::new_err(format!("margin must be >= 0, got {r}")),
            Err(e) => e,
        },
        Empty => PyIndexError::new_err("index 0 is out of bounds for axis 0 with size 0"),
        NoSamples => PyValueError::new_err("array of sample points is empty"),
        Lengths => PyValueError::new_err("fp and xp are not of the same length."),
    })
}

/// The most derivatives `cubic_spline` gives in a call: a cubic has four.
const MAX_NUS: usize = 16;

/// scipy's `CubicSpline(x, y)(at, nu)` for each `nu` in `nus`
/// (`spline::Spline`, not-a-knot ends): one array per derivative.
#[pyfunction]
fn cubic_spline<'py>(
    py: Python<'py>,
    x: Arr1<'py, f64>,
    y: Arr1<'py, f64>,
    at: Arr1<'py, f64>,
    nus: Seq<usize>,
) -> PyResult<Bound<'py, PyList>> {
    if nus.len() > MAX_NUS {
        return Err(PyValueError::new_err(format!(
            "nus must be at most {MAX_NUS}, got {}",
            nus.len()
        )));
    }
    if let Some(nu) = nus.iter().find(|&&nu| nu > 3) {
        return Err(PyValueError::new_err(format!(
            "a cubic has derivatives 0 to 3, not {nu}"
        )));
    }
    let sp = spline::Spline::not_a_knot(&to_vec(&x)?, &to_vec(&y)?).map_err(spikes_err)?;
    let at = to_vec(&at)?;
    // each array's room asked for first, and the room for them all (#435)
    let out = py.detach(|| -> Result<Vec<Vec<f64>>, String> {
        let mut out = integrate::room(nus.len())?;
        for &nu in nus.iter() {
            out.push(integrate::gather(
                at.len(),
                at.iter().map(|&a| sp.eval(a, nu)),
            )?);
        }
        Ok(out)
    });
    let out = out.map_err(spikes_err)?;
    // at most `MAX_NUS` arrays: numpy's crate panics if one cannot be made
    list(
        py,
        out.into_iter()
            .map(|v| Ok(PyArray1::from_vec(py, v).into_any())),
    )
}

/// The last `n` numbers of `run.y`, its last state, as a search's prefix;
/// an error over [0, b] if the copy does not fit.
fn last_state(run: &integrate::Run, n: usize, b: f64) -> Result<Vec<f64>, integrate::RunError> {
    try_copy(&run.y[run.y.len() - n..]).map_err(|_| (0.0, b, integrate::no_memory(n)))
}

/// A trial's quiet prefix, for its run to start from: `last_state`, or
/// None where a spike with a base drifted above the criterion in it
/// (`integrate::Run::drifts`), so that the trial runs from 0 and stops
/// there, as the run it stands for does.
fn usable(
    run: &integrate::Run,
    n: usize,
    b: f64,
    spike: &integrate::Spike,
) -> Result<Option<Vec<f64>>, integrate::RunError> {
    if run.drifts(n, spike) {
        return Ok(None);
    }
    last_state(run, n, b).map(Some)
}

/// `initiation::find_spikes`'s error, or a spline's: MemoryError for what
/// does not fit, ValueError for anything else.
fn spikes_err(e: String) -> PyErr {
    if e.starts_with(integrate::NO_MEMORY) {
        PyMemoryError::new_err(e)
    } else {
        PyValueError::new_err(e)
    }
}

/// `find_spikes`'s (sites, times, every compartment's times).
type Spikes<'py> = (
    Bound<'py, PyList>,
    Bound<'py, PyList>,
    Bound<'py, PyArray2<f64>>,
);

/// One spike per row: `initiation.find_spikes`'s (0-indexed site, time,
/// every compartment's time), from a run's t and its first `n` columns of
/// x (`initiation::find_spikes`; the solver's repeated times are dropped
/// here, as Python drops them).
#[pyfunction]
#[pyo3(signature = (t, x, n, eligible, reference, soma, rise, lead))]
#[allow(clippy::too_many_arguments)]
fn find_spikes<'py>(
    py: Python<'py>,
    t: Arr1<'py, f64>,
    x: Arr2<'py, f64>,
    n: usize,
    eligible: Seq<usize>,
    reference: usize,
    soma: Option<usize>,
    rise: f64,
    lead: f64,
) -> PyResult<Spikes<'py>> {
    // Of t and x only the shapes are read here: the checks below run
    // Python for an error's text, so the arrays are borrowed after them.
    let shape = "x must have a row per time and n columns or more";
    let (t_len, (rows, columns)) = (t.read(|t| t.len())?, x.read(|x| x.dim())?);
    if rows != t_len || columns < n || t_len == 0 {
        return Err(PyValueError::new_err(shape));
    }
    if eligible
        .iter()
        .chain([&reference])
        .chain(&soma)
        .any(|&c| c >= n)
    {
        return Err(PyValueError::new_err(format!(
            "compartments must be below n = {n}"
        )));
    }
    // as initiation.find_spikes checks them: NaN compares false with all
    if rise.is_nan() {
        return Err(refused(py, "rise", "a number", rise));
    }
    if lead.is_nan() || lead < 0.0 {
        return Err(refused(py, "lead", ">= 0", lead));
    }
    // The copies, each with its room asked for first: a trace that only
    // just fits must raise MemoryError, as a run does, not end the process
    // (#435). The rows kept grow as `collect` grew them; the other copies
    // have their number of entries. In the same pass, the times are
    // refused that `initiation.find_spikes` refuses (`_checks.check_run`):
    // one that is not finite, or one before the time before it. The filter
    // below dropped such rows in silence, and no spike was found.
    //
    // Each array is read while it is borrowed, by Rust's code alone; what
    // an error needs from Python (a float's repr) is made after.
    enum Unread {
        Time(&'static str, &'static str, f64),
        Said(String),
    }
    let kept = t.read(|t| -> Result<(Vec<usize>, Vec<f64>), Unread> {
        if t.len() != t_len {
            return Err(Unread::Said(shape.to_string()));
        }
        let mut keep: Vec<usize> = Vec::new();
        for i in 0..t.len() {
            if !t[i].is_finite() {
                return Err(Unread::Time("every time", "finite", t[i]));
            }
            if i > 0 && t[i] < t[i - 1] {
                return Err(Unread::Time("t", "increasing: after another", t[i]));
            }
            if i == 0 || t[i] > t[i - 1] {
                integrate::put(&mut keep, i).map_err(Unread::Said)?;
            }
        }
        let mut tk: Vec<f64> = integrate::room(keep.len()).map_err(Unread::Said)?;
        tk.extend(keep.iter().map(|&i| t[i])); // as many as the room
        Ok((keep, tk))
    })?;
    let (keep, tk) = kept.map_err(|e| match e {
        Unread::Time(name, must, v) => refused(py, name, must, v),
        Unread::Said(text) => spikes_err(text),
    })?;
    let v = x.read(|x| -> Result<Vec<Vec<f64>>, String> {
        // x as it is now: its shape was read before the checks above
        if x.nrows() != t_len || x.ncols() < n {
            return Err(shape.to_string());
        }
        let mut v: Vec<Vec<f64>> = integrate::room(n)?;
        for c in 0..n {
            let from = x.column(c);
            let mut column: Vec<f64> = integrate::room(keep.len())?;
            column.extend(keep.iter().map(|&i| from[i])); // as many as the room
            v.push(column); // within the room for n
        }
        Ok(v)
    })?;
    let v = v.map_err(spikes_err)?;
    let sites = initiation::Sites {
        eligible: &eligible,
        reference,
        soma,
    };
    let spikes = py
        .detach(|| initiation::find_spikes(&tk, &v, &sites, rise, lead))
        .map_err(spikes_err)?;
    let mut times = Vec::new();
    times
        .try_reserve_exact(spikes.len() * n)
        .map_err(|_| no_memory(spikes.len() * n))?;
    for s in &spikes {
        times.extend_from_slice(&s.times);
    }
    let times = PyArray1::from_vec(py, times).reshape([spikes.len(), n])?;
    Ok((
        list(py, spikes.iter().map(|s| py_index(py, s.compartment)))?,
        list(py, spikes.iter().map(|s| py_float(py, s.time)))?,
        times,
    ))
}

/// The crate's shared constants (`msoaxon_engine::consts`) by their Python
/// names, so tests/test_fast.py can hold them equal to Python's.
#[pyfunction(name = "consts")]
fn shared_consts() -> HashMap<&'static str, f64> {
    consts::ALL.into_iter().collect()
}

/// `segments::breakpoints`, for the P5 test against `_solve.breakpoints`.
#[pyfunction]
#[pyo3(signature = (stim, start, stop, t_end, onsets=Seq::default()))]
fn breakpoints<'py>(
    py: Python<'py>,
    stim: &str,
    start: f64,
    stop: f64,
    t_end: f64,
    onsets: Seq<f64>,
) -> PyResult<Bound<'py, PyList>> {
    let cuts = segments::breakpoints(stim, start, stop, t_end, &onsets).map_err(spikes_err)?;
    list(py, cuts.into_iter().map(|cut| py_float(py, cut)))
}

/// `segments::input_end`, for the P5 test against `_solve.input_end`.
#[pyfunction]
#[pyo3(signature = (stim, start, stop, t_end, epsg_tau, ev_decay=None))]
fn input_end(
    stim: &str,
    start: f64,
    stop: f64,
    t_end: f64,
    epsg_tau: (f64, f64),
    ev_decay: Option<Seq<f64>>,
) -> PyResult<f64> {
    segments::input_end(stim, start, stop, t_end, epsg_tau, ev_decay.as_deref())
        .map_err(PyValueError::new_err)
}

/// `segments::pre_stimulus_is_quiet`, for the P5 test.
#[pyfunction]
fn pre_stimulus_is_quiet(cuts: Seq<f64>, start: f64, stop: f64) -> bool {
    segments::pre_stimulus_is_quiet(&cuts, start, stop)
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
        Invalid(name, v) => {
            let must = match name {
                "ceiling" => "finite or inf",
                _ if v == f64::INFINITY => "finite",
                _ => "> 0",
            };
            PyValueError::new_err(format!("{name} must be {must}, got {}", repr(v)))
        }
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

/// `searches::smallest_firing` over a Python fires(x).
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

/// The most points `crossing` takes to start from.
const MAX_POINTS: usize = 1024;

/// `searches::crossing` over Python respond(x) and tol(x_no, x_yes).
#[pyfunction]
#[pyo3(signature = (respond, x_no, x_yes, tol, level, points=Seq::default(), log=false))]
#[allow(clippy::too_many_arguments)]
fn crossing(
    py: Python<'_>,
    respond: &Bound<'_, PyAny>,
    x_no: f64,
    x_yes: f64,
    tol: &Bound<'_, PyAny>,
    level: f64,
    points: Seq<(f64, f64)>,
    log: bool,
) -> PyResult<(f64, f64)> {
    // the search copies them and looks through them all at every probe:
    // the searches of msoaxon pass a few
    if points.len() > MAX_POINTS {
        return Err(PyValueError::new_err(format!(
            "points must be at most {MAX_POINTS}, got {}",
            points.len()
        )));
    }
    let tol = |a: f64, b: f64| tol.call1((a, b))?.extract::<f64>();
    searches::crossing(py_respond(respond), x_no, x_yes, tol, level, &points, log)
        .map_err(|e| search_err(py, e))
}

/// `searches::matlab_round`, held to `spiking.matlab_round` by the tests.
/// OverflowError, as there, where a power of ten is not a float (more than
/// `searches::MATLAB_DIGITS` digits either way).
#[pyfunction]
fn matlab_round(x: f64, digits: i32) -> PyResult<f64> {
    if digits.unsigned_abs() > searches::MATLAB_DIGITS {
        return Err(PyOverflowError::new_err(format!(
            "ten to the power {} is too large for a float",
            digits.unsigned_abs()
        )));
    }
    Ok(searches::matlab_round(x, digits))
}

/// `searches::smallest_crossing` over a Python respond(x); without `below`
/// it does not look below a guess that fires nowhere up to the ceiling.
#[pyfunction]
#[pyo3(signature = (respond, guess, ceiling, rel_tol, level, *, descent=searches::DESCENT, below=true))]
#[allow(clippy::too_many_arguments)]
fn smallest_crossing(
    py: Python<'_>,
    respond: &Bound<'_, PyAny>,
    guess: f64,
    ceiling: f64,
    rel_tol: f64,
    level: f64,
    descent: f64,
    below: bool,
) -> PyResult<f64> {
    let respond = py_respond(respond);
    searches::search_crossing(respond, guess, ceiling, rel_tol, level, descent, below)
        .map_err(|e| search_err(py, e))
}

/// `searches::halving` over a Python fires(x).
#[pyfunction]
fn halving(py: Python<'_>, fires: &Bound<'_, PyAny>, max_i: f64, zoom: f64) -> PyResult<f64> {
    if max_i.is_nan() {
        // as Integrator::halving: no comparison with it holds, so the search
        // would call `fires` not once and give 0 as the answer
        return Err(refused(py, "max_i", "a number", max_i));
    }
    let fires = |x: f64| fires.call1((x,))?.is_truthy();
    searches::halving(fires, max_i, zoom).map_err(|e| search_err(py, e))
}

/// `searches::lowest_crossing` over a Python respond(x).
#[pyfunction]
fn lowest_crossing(
    py: Python<'_>,
    respond: &Bound<'_, PyAny>,
    guess: f64,
    ceiling: f64,
    rel_tol: f64,
    level: f64,
) -> PyResult<f64> {
    searches::lowest_crossing(py_respond(respond), guess, ceiling, rel_tol, level)
        .map_err(|e| search_err(py, e))
}

/// This crate's version as Python's tools write it: Cargo's 2.0.0-rc.1 is
/// 2.0.0rc1 and 2.0.0-dev.0 is 2.0.0.dev0 (tests/test_version.py).
fn python_version(cargo: &str) -> String {
    let (base, pre) = cargo.split_once('-').unwrap_or((cargo, ""));
    let tail = pre.split('.').map(|part| match part {
        "alpha" => "a",
        "beta" => "b",
        "dev" => ".dev",
        other => other,
    });
    base.to_string() + &tail.collect::<String>()
}

/// The Rust right-hand sides of msoaxon's 45- and two-compartment models.
///
/// Memory, for a direct caller: what the caller sets the size of (arrays,
/// sequences, tables, keys, a trajectory, the answers) raises MemoryError
/// if it does not fit. Two things are not covered, and can end the
/// process when memory is short. The solver's own matrices and vectors,
/// whose size is the number of compartments. And the few small objects of
/// fixed size that every call makes for Python (an array's header, a
/// float for an error's text, what is made while the arguments are read
/// or an error is raised).
// `gil_used = true`: what pyo3 0.25 declared for every module. From 0.28 a
// module says by default that it is safe without the GIL; that was never
// tested here, so a free-threaded Python turns its GIL on for this module.
#[pymodule(gil_used = true)]
fn msoaxon_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", python_version(env!("CARGO_PKG_VERSION")))?;
    let main = m.py().import("threading")?.call_method0("main_thread")?;
    MAIN.store(main.getattr("ident")?.extract()?, Relaxed);
    m.add("INTERFACE", INTERFACE)?;
    m.add("SolverBuildError", m.py().get_type::<SolverBuildError>())?;
    m.add("SolverError", m.py().get_type::<SolverError>())?;
    m.add_class::<MultiRhs>()?;
    m.add_class::<TwoCptRhs>()?;
    m.add_class::<GeneralRhs>()?;
    m.add_class::<Integrator>()?;
    m.add_function(wrap_pyfunction!(interp, m)?)?;
    m.add_function(wrap_pyfunction!(quiet_cache_len, m)?)?;
    m.add_function(wrap_pyfunction!(quiet_cache_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(quiet_cache_clear, m)?)?;
    m.add_function(wrap_pyfunction!(shared_consts, m)?)?;
    m.add_function(wrap_pyfunction!(breakpoints, m)?)?;
    m.add_function(wrap_pyfunction!(input_end, m)?)?;
    m.add_function(wrap_pyfunction!(pre_stimulus_is_quiet, m)?)?;
    m.add_function(wrap_pyfunction!(smallest_firing, m)?)?;
    m.add_function(wrap_pyfunction!(crossing, m)?)?;
    m.add_function(wrap_pyfunction!(smallest_crossing, m)?)?;
    m.add_function(wrap_pyfunction!(lowest_crossing, m)?)?;
    m.add_function(wrap_pyfunction!(halving, m)?)?;
    m.add_function(wrap_pyfunction!(matlab_round, m)?)?;
    m.add_function(wrap_pyfunction!(cubic_spline, m)?)?;
    m.add_function(wrap_pyfunction!(find_spikes, m)?)?;
    m.add_function(wrap_pyfunction!(half_width_py, m)?)?;
    m.add_function(wrap_pyfunction!(_channel_curves, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::python_version;

    #[test]
    fn the_version_is_spelt_as_python_spells_it() {
        for (cargo, python) in [
            ("2.0.0", "2.0.0"),
            ("2.0.0-dev.0", "2.0.0.dev0"),
            ("2.0.0-rc.1", "2.0.0rc1"),
            ("2.0.0-rc.2.dev.0", "2.0.0rc2.dev0"),
            ("2.1.0-beta.3", "2.1.0b3"),
        ] {
            assert_eq!(python_version(cargo), python);
        }
    }
}
