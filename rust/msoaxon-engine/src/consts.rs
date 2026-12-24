//! The constants Python and the crate share (#28, PR 3), one place each.
//!
//! Each is the Python name and value it mirrors; `tests/test_fast.py` holds
//! the two equal through the binding's `consts()`. The segment rules (PR 4),
//! the whole-run driver and spike decision (PRs 5, 7) and the searches
//! (PR 8) read them from here as they move into the crate.

/// `_common.START`: the stimulus onset of the EPSG sweeps [ms].
pub const START: f64 = 5.0;
/// `_common.T_END`: the run length of the EPSG sweeps [ms].
pub const T_END: f64 = 20.0;
/// `_common.FACTOR`: the spike criterion, a compartment's rise above the
/// soma [mV].
pub const FACTOR: f64 = 10.0;

/// `synaptic.EPSG_T_FLOOR`: the unitary EPSG's exponentials see t no lower
/// than this, or than minus the shorter time constant if that is higher [ms].
pub const EPSG_T_FLOOR: f64 = -1.0;
/// `synaptic.EPSG_NEAR`: time constants closer than this share of the
/// shorter take the waveform's difference from `exp_m1`.
pub const EPSG_NEAR: f64 = 0.25;

/// `_solve.RAMP_RISE`: the 5 ms msoAxon.m and TwoCptODE.m hardcode in the
/// ramp stimuli [ms].
pub const RAMP_RISE: f64 = 5.0;
/// The first step after an EPSG's or an event's onset ends at most this
/// fraction of the way to its peak: from rest at the onset, the step diffsol
/// chose could pass a whole short input unseen (deep review B1).
pub const ONSET_STEP: f64 = 0.5;
/// Where that is less than this fraction of the decay (a rise far shorter
/// than the decay), the first step ends at most this far into the decay: the
/// input is still near its peak there, and a step as short as the rise could
/// be one that diffsol cannot take.
pub const ONSET_DECAY: f64 = 1e-3;
/// The shortest first step after an onset that the two above ask for [ms]:
/// diffsol's own shortest is 1e-13, and it may have to shorten this one.
pub const ONSET_LEAST: f64 = 1e-12;
/// Every step while a sine is on is at most its period over this, so that
/// no lobe can be stepped over (deep review B1).
pub const SINE_STEPS: f64 = 4.0;
/// `_solve.EPSG_TAIL`: `input_end` ends an EPSG this many decay constants
/// after its last onset.
pub const EPSG_TAIL: f64 = 20.0;
/// `_solve.SETTLED_FRACTION`: a settled stop needs axon - soma below this
/// fraction of the criterion.
pub const SETTLED_FRACTION: f64 = 0.5;
/// `_solve.SETTLED_BELOW`: and every voltage below this [mV].
pub const SETTLED_BELOW: f64 = -50.0;
/// `_solve.SPIKE_TEST_FRACTION`: a stopped run spiked when axon - soma ends
/// above this fraction of the criterion.
pub const SPIKE_TEST_FRACTION: f64 = 0.75;

/// `_bisect.HEDGE`: after a prediction spikes, `crossing` probes this
/// fraction of the bracket back from it.
pub const HEDGE: f64 = 0.25;
/// `_bisect.PREDICT_MARGIN`: `crossing` keeps a prediction this fraction of
/// the tolerance inside the bracket.
pub const PREDICT_MARGIN: f64 = 0.4;
/// `_bisect.STALL_PROBES`: `crossing` bisects after this many probes in a
/// row land on one side without halving the bracket.
pub const STALL_PROBES: usize = 3;

/// `_bisect.LEAST`: the searches step down to no input below it.
pub const LEAST: f64 = 1e-300;
/// `_bisect.MOST`: no guess or ceiling is above it.
pub const MOST: f64 = 1e300;
/// `_bisect.MIN_WIDTH`: the narrowest firing range `lowest_crossing` reports,
/// over its lower edge (#305).
pub const MIN_WIDTH: f64 = 1e-3;
/// `_bisect.WIDTH_PROBES`: the points over that width which must spike.
pub const WIDTH_PROBES: usize = 5;
/// `_bisect.EDGE_TOL`: the bracket of a range's edge when its width is tested.
pub const EDGE_TOL: f64 = 1e-4;
/// `_bisect.SCAN_STEP`: the scan's points are `exp(k * SCAN_STEP)`.
pub const SCAN_STEP: f64 = 8e-4;
/// `_bisect.SCAN_COARSE`: fine steps in a coarse one.
pub const SCAN_COARSE: i64 = 4;
/// `_bisect.SCAN_STEPS`: fine steps scanned below the lowest range found.
pub const SCAN_STEPS: i64 = 68;
/// `_bisect.SCAN_QUIET`: a step is passed over if the peak rises over it to
/// less than this fraction of the level.
pub const SCAN_QUIET: f64 = 0.8;
/// `_bisect.SCAN_END`: the scan ends at a peak below this fraction.
pub const SCAN_END: f64 = 0.6;
/// `_bisect.PEAK_FLOOR`: `_predict` floors a peak here [mV] before its log.
pub const PEAK_FLOOR: f64 = 1e-3;
/// `_bisect.LOG_SLOPE`: `_predict`'s dh/dlog(x) with one point.
pub const LOG_SLOPE: f64 = 6.0;
/// `_bisect.MIN_STEP_UP`: `smallest_crossing` steps up by at least this
/// ratio while nothing spikes.
pub const MIN_STEP_UP: f64 = 1.01;
/// `_bisect.BELOW_STEPS`: where nothing spikes from its guess up to the
/// ceiling, `smallest_crossing` halves the guess at most this many times.
pub const BELOW_STEPS: usize = 10;
/// `_solve._QUIET_CACHE_SIZE`: the quiet-prefix cache keeps this many
/// prefixes, the one used longest ago dropped first.
pub const QUIET_CACHE_SIZE: usize = 64;
/// `_solve._QUIET_CACHE_BYTES`: and at most this many bytes of them
/// (256 MiB), the one used longest ago dropped first; a larger prefix is not
/// kept (#432).
pub const QUIET_CACHE_BYTES: usize = 256 << 20;

/// `initiation.REACH`: a spike's wide window reaches this far either side
/// of the reference's rise [ms].
pub const REACH: f64 = 1.5;
/// `initiation.LAG`: the compartments' steepest rises are sought up to this
/// long after the reference's [ms].
pub const LAG: f64 = 0.1;
/// `initiation.PEAK_FRAC`: the last rise is the last slope
/// peak at least this fraction of the highest.
pub const PEAK_FRAC: f64 = 0.5;
/// `initiation.PAD`: the samples on each side of a window that its spline
/// goes through.
pub const PAD: usize = 8;
/// `initiation.STAND_OUT`: a slope peak counts if it stands out by more than
/// this share of the reference's steepest rise.
pub const STAND_OUT: f64 = 1e-7;
/// `initiation.SPACING`: the least time between two samples of a spline [ms].
pub const SPACING: f64 = 1e-5;

/// Every constant above as (Python's module.name, value), for the binding's
/// equality test, which reads only this list: a new constant goes here too.
pub const ALL: [(&str, f64); 35] = [
    ("_common.START", START),
    ("_common.T_END", T_END),
    ("_common.FACTOR", FACTOR),
    ("synaptic.EPSG_T_FLOOR", EPSG_T_FLOOR),
    ("synaptic.EPSG_NEAR", EPSG_NEAR),
    ("_solve.RAMP_RISE", RAMP_RISE),
    ("_solve.EPSG_TAIL", EPSG_TAIL),
    ("_solve.SETTLED_FRACTION", SETTLED_FRACTION),
    ("_solve.SETTLED_BELOW", SETTLED_BELOW),
    ("_solve.SPIKE_TEST_FRACTION", SPIKE_TEST_FRACTION),
    ("_bisect.HEDGE", HEDGE),
    ("_bisect.PREDICT_MARGIN", PREDICT_MARGIN),
    ("_bisect.STALL_PROBES", STALL_PROBES as f64),
    ("_bisect.LEAST", LEAST),
    ("_bisect.MOST", MOST),
    ("_bisect.MIN_WIDTH", MIN_WIDTH),
    ("_bisect.WIDTH_PROBES", WIDTH_PROBES as f64),
    ("_bisect.EDGE_TOL", EDGE_TOL),
    ("_bisect.SCAN_STEP", SCAN_STEP),
    ("_bisect.SCAN_COARSE", SCAN_COARSE as f64),
    ("_bisect.SCAN_STEPS", SCAN_STEPS as f64),
    ("_bisect.SCAN_QUIET", SCAN_QUIET),
    ("_bisect.SCAN_END", SCAN_END),
    ("_bisect.PEAK_FLOOR", PEAK_FLOOR),
    ("_bisect.LOG_SLOPE", LOG_SLOPE),
    ("_bisect.MIN_STEP_UP", MIN_STEP_UP),
    ("_bisect.BELOW_STEPS", BELOW_STEPS as f64),
    ("_solve._QUIET_CACHE_SIZE", QUIET_CACHE_SIZE as f64),
    ("_solve._QUIET_CACHE_BYTES", QUIET_CACHE_BYTES as f64),
    ("initiation.REACH", REACH),
    ("initiation.LAG", LAG),
    ("initiation.PEAK_FRAC", PEAK_FRAC),
    ("initiation.PAD", PAD as f64),
    ("initiation.STAND_OUT", STAND_OUT),
    ("initiation.SPACING", SPACING),
];
