//! The four measurements of the trial (#614), each about a minute:
//!
//!     cargo run --release -- gates    # the gates alone, on a grid of voltages
//!     cargo run --release -- rhs      # the equations and Jacobian, random states
//!     cargo run --release -- run      # the same on the states of a real run
//!     cargo run --release -- search   # a whole threshold search
//!
//! Every measurement runs its variants in turn, round after round, in one
//! process, so a change of the machine's load reaches all of them alike; a
//! ratio is taken within a round. A time is the thread's own processor time
//! (on macOS; elsewhere the clock on the wall), which leaves out the time
//! the thread waited for a processor on a busy machine. `hard` is msoaxon's
//! own `MultiRhs`; `data, calls` is [`DataRhs`] deciding what a gate
//! computes once per compartment, `data, columns` once per block of gates.
//! Both take a power of a gate from libm's `pow`, as `MultiRhs` does: the
//! like-for-like comparison. `mul` is `columns` with the power by repeated
//! multiplication, which the hand-written equations could have as well
//! (#589) and which moves last digits; it is no cost of reading from data.

use channel_data::{Cell, DataRhs};
use msoaxon_engine::core::MultiRhs;
use msoaxon_engine::integrate::{Events, Integrator, Model, Settled, Spike, H0};
use std::hint::black_box;
use std::time::Instant;

/// The processor time this thread has used [s].
#[cfg(target_os = "macos")]
fn clock() -> f64 {
    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanoseconds: i64,
    }
    extern "C" {
        fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
    }
    /// CLOCK_THREAD_CPUTIME_ID of macOS's <time.h>
    const THREAD: i32 = 16;
    let mut time = Timespec {
        seconds: 0,
        nanoseconds: 0,
    };
    // SAFETY: clock_gettime writes one timespec, two 64-bit integers on
    // macOS, through a pointer that is valid for it.
    let failed = unsafe { clock_gettime(THREAD, &mut time) };
    assert_eq!(failed, 0, "clock_gettime");
    time.seconds as f64 + time.nanoseconds as f64 * 1e-9
}

/// The clock on the wall [s], where the thread's own is not known.
#[cfg(not(target_os = "macos"))]
fn clock() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/");
/// How long one measurement runs its rounds [s].
const SECONDS: f64 = 45.0;

fn read(name: &str) -> String {
    std::fs::read_to_string(format!("{DATA}{name}")).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Numbers in [0, 1): a fixed sequence, so every run times the same states.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// States of the cell: the voltages from -120 to +60 mV, in steps of 0.1 mV
/// along the compartments (`grid`) or drawn at random, and gates in [0, 1).
fn states(n: usize, nstates: usize, grid: bool) -> Vec<Vec<f64>> {
    let mut rng = Lcg(614);
    let count = if grid { 1801usize.div_ceil(n) } else { 64 };
    (0..count)
        .map(|s| {
            (0..nstates)
                .map(|j| match j {
                    _ if j >= n => rng.next(),
                    _ if grid => -120.0 + 0.1 * ((s * n + j) % 1801) as f64,
                    _ => -120.0 + 180.0 * rng.next(),
                })
                .collect()
        })
        .collect()
}

/// Runs the variants in turn until `SECONDS` have passed (at least 7
/// rounds), starting each round with another one; returns their times [s]
/// by variant, then round.
fn rounds(fs: &mut [&mut dyn FnMut()]) -> Vec<Vec<f64>> {
    let mut times = vec![Vec::new(); fs.len()];
    let begin = Instant::now();
    let mut round = 0;
    while round < 7 || begin.elapsed().as_secs_f64() < SECONDS {
        for k in 0..fs.len() {
            let i = (k + round) % fs.len();
            let t = clock();
            fs[i]();
            times[i].push(clock() - t);
        }
        round += 1;
    }
    times
}

/// The least value, the quartiles and the median.
fn spread(xs: &[f64]) -> [f64; 4] {
    let mut s = xs.to_vec();
    s.sort_by(f64::total_cmp);
    let at = |q: f64| s[((s.len() - 1) as f64 * q).round() as usize];
    [s[0], at(0.25), at(0.5), at(0.75)]
}

/// Prints one variant's time per call (`scale` turns seconds into the
/// unit) and its ratio to `base`, round by round.
fn row(name: &str, unit: &str, scale: f64, xs: &[f64], base: &[f64]) {
    let [least, q1, median, q3] = spread(xs).map(|x| x * scale);
    let ratios: Vec<f64> = xs.iter().zip(base).map(|(x, b)| x / b).collect();
    let [_, r1, r2, r3] = spread(&ratios);
    let of_least = spread(xs)[0] / spread(base)[0];
    println!(
        "{name:<22} {least:>9.2} {median:>9.2} [{q1:>8.2}, {q3:>8.2}] {unit}   \
         x{of_least:.3} of the least, x{r2:.3} [{r1:.3}, {r3:.3}] in a round"
    );
}

fn head(what: &str) {
    let load = std::process::Command::new("uptime").output().ok();
    let load = load.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    println!("{what}\n{}", load.unwrap_or_default());
    println!(
        "{:<22} {:>9} {:>9} {:>20}",
        "", "least", "median", "[quartiles]"
    );
}

fn differences(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

/// Which states a measurement of the equations is taken on.
#[derive(Clone, Copy, PartialEq)]
enum States {
    /// Voltages on the grid from -120 to +60 mV, gates at random.
    Grid,
    /// Voltages and gates at random: every compartment far from the next.
    Random,
    /// Every accepted step of one run just above the threshold: the states
    /// that a search calls the equations on.
    OfARun,
}

/// The states of one run of the hand-written cell, 4000 pA from 5 to 15 ms.
fn of_a_run(cell: &Cell) -> Vec<Vec<f64>> {
    let (y0, edges, tols) = (cell.array("y0"), cell.array("edges"), cell.array("tols"));
    let mut it = Integrator::new(cell.hard(4000.0)).unwrap();
    let len = it.nstates();
    let (rtol, atol, max_step) = (tols[0], tols[1], tols[2]);
    let Ok(run) = it.run_segments(&y0, &edges, rtol, atol, max_step, H0, &Events::default()) else {
        panic!("the run failed")
    };
    run.y.chunks(len).map(<[f64]>::to_vec).collect()
}

/// `gates`, `rhs` and `run`: time per call of the right-hand side, of the
/// voltages' part of it, and of the Jacobian, on one kind of states.
fn equations(kind: States) {
    let (cell, channels) = (Cell::read(&read("cell.txt")), read("channels.txt"));
    let hard: MultiRhs = cell.hard(0.0);
    let calls: DataRhs = cell.data(&channels, 0.0, false, true);
    let columns: DataRhs = cell.data(&channels, 0.0, true, true);
    let mul: DataRhs = cell.data(&channels, 0.0, true, false);
    let (n, len) = (Model::nv(&hard), Model::nstates(&hard));
    let xs = match kind {
        States::Grid => states(n, len, true),
        States::Random => states(n, len, false),
        States::OfARun => of_a_run(&cell),
    };
    let nnz = Model::pattern(&hard).unwrap().0.len();
    let passes = 512usize.div_ceil(xs.len());
    let count = (passes * xs.len()) as f64;

    fn all<R: Model>(rhs: &R, xs: &[Vec<f64>], passes: usize, v_only: bool, len: usize) {
        let mut out = vec![0.0; len];
        for _ in 0..passes {
            for x in xs {
                if v_only {
                    rhs.eval_v(1.0, black_box(x), &mut out[..rhs.nv()]);
                } else {
                    rhs.eval(1.0, black_box(x), &mut out);
                }
                black_box(&mut out);
            }
        }
    }
    fn jac<R: Model>(rhs: &R, xs: &[Vec<f64>], passes: usize, nnz: usize) {
        let mut out = vec![0.0; nnz];
        for _ in 0..passes {
            for x in xs {
                rhs.jacobian(1.0, black_box(x), &mut out);
                black_box(&mut out);
            }
        }
    }
    let t = rounds(&mut [
        &mut || all(&hard, &xs, passes, false, len),
        &mut || all(&calls, &xs, passes, false, len),
        &mut || all(&columns, &xs, passes, false, len),
        &mut || all(&mul, &xs, passes, false, len),
        &mut || all(&hard, &xs, passes, true, len),
        &mut || all(&calls, &xs, passes, true, len),
        &mut || all(&mul, &xs, passes, true, len),
        &mut || jac(&hard, &xs, passes, nnz),
        &mut || jac(&calls, &xs, passes, nnz),
        &mut || jac(&columns, &xs, passes, nnz),
        &mut || all(&columns, &xs, passes, true, len),
    ]);
    let per_call = 1e9 / count;
    let what = match kind {
        States::Grid => "voltages on -120 to +60 mV in 0.1 mV steps",
        States::Random => "64 random states",
        States::OfARun => "the states of a run at 4000 pA",
    };
    if kind == States::Grid {
        // a gate's part of a call: the whole of it less the voltages' part
        let gates = [
            differences(&t[0], &t[4]),
            differences(&t[1], &t[5]),
            differences(&t[2], &t[10]),
        ];
        let per_gate = per_call / (len - n) as f64;
        head(&format!(
            "gates: one gate's rate, ns per call, {what} ({} rounds)",
            t[0].len()
        ));
        row("hard", "ns", per_gate, &gates[0], &gates[0]);
        row("data, calls", "ns", per_gate, &gates[1], &gates[0]);
        row("data, columns", "ns", per_gate, &gates[2], &gates[0]);
    }
    head(&format!(
        "the 45-compartment cell, ns per call, {what} ({} states, {} rounds)",
        xs.len(),
        t[0].len()
    ));
    row("equations, hard", "ns", per_call, &t[0], &t[0]);
    row("equations, calls", "ns", per_call, &t[1], &t[0]);
    row("equations, columns", "ns", per_call, &t[2], &t[0]);
    row("equations, col. mul", "ns", per_call, &t[3], &t[0]);
    row("voltages, hard", "ns", per_call, &t[4], &t[4]);
    row("voltages, calls", "ns", per_call, &t[5], &t[4]);
    row("voltages, columns", "ns", per_call, &t[10], &t[4]);
    row("voltages, col. mul", "ns", per_call, &t[6], &t[4]);
    row("Jacobian, hard", "ns", per_call, &t[7], &t[7]);
    row("Jacobian, calls", "ns", per_call, &t[8], &t[7]);
    row("Jacobian, columns", "ns", per_call, &t[9], &t[7]);
}

/// `search`: BinarySearch.m's halving search for the step threshold, as
/// `threshold.halving_threshold` makes it, whole in the engine's integrator.
fn search() {
    let (cell, channels) = (Cell::read(&read("cell.txt")), read("channels.txt"));
    let (y0, edges, tols) = (cell.array("y0"), cell.array("edges"), cell.array("tols"));
    let (spike, limits) = (cell.array("spike"), cell.array("search"));
    let events = Events {
        spike: Some(Spike {
            axon_col: spike[0] as usize,
            factor: spike[1],
        }),
        settled: cell
            .arrays
            .get("settled")
            .map(|s| Settled::new(s[0], s[1] as usize, s[2])),
    };
    let tols = (tols[0], tols[1], tols[2]);
    let limits = (limits[0], limits[1]);
    fn halve<R: Model>(
        it: &mut Integrator<R>,
        y0: &[f64],
        edges: &[f64],
        tols: (f64, f64, f64),
        events: &Events,
        limits: (f64, f64),
    ) -> f64 {
        match it.halving(black_box(y0), edges, tols, events, limits) {
            Ok(found) => found,
            Err(_) => panic!("the search failed"),
        }
    }
    let mut hard = Integrator::new(cell.hard(limits.0)).unwrap();
    let data = |columns, powf| Integrator::new(cell.data(&channels, limits.0, columns, powf));
    let mut calls = data(false, true).unwrap();
    let mut columns = data(true, true).unwrap();
    let mut mul = data(true, false).unwrap();
    let mut found = [0.0f64; 4];
    let [f0, f1, f2, f3] = found.each_mut();
    let t = rounds(&mut [
        &mut || *f0 = halve(&mut hard, &y0, &edges, tols, &events, limits),
        &mut || *f1 = halve(&mut calls, &y0, &edges, tols, &events, limits),
        &mut || *f2 = halve(&mut columns, &y0, &edges, tols, &events, limits),
        &mut || *f3 = halve(&mut mul, &y0, &edges, tols, &events, limits),
    ]);
    head(&format!(
        "search: the step threshold by halving from {} pA to a step of {} pA, \
         ms per search ({} rounds)",
        limits.0,
        limits.1,
        t[0].len()
    ));
    row("hard", "ms", 1e3, &t[0], &t[0]);
    row("data, calls", "ms", 1e3, &t[1], &t[0]);
    row("data, columns", "ms", 1e3, &t[2], &t[0]);
    row("data, columns, mul", "ms", 1e3, &t[3], &t[0]);
    println!(
        "found [pA]: hard {}, data calls {}, columns {}, columns mul {}; Python's {}",
        found[0],
        found[1],
        found[2],
        found[3],
        cell.array("python_threshold")[0]
    );
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("gates") => equations(States::Grid),
        Some("rhs") => equations(States::Random),
        Some("run") => equations(States::OfARun),
        Some("search") => search(),
        _ => eprintln!("usage: channel-data gates | rhs | run | search"),
    }
}
