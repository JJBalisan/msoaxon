//! The data-driven cell computes what msoaxon's own does: checked before
//! anything is timed.

use channel_data::{Cell, Func};
use msoaxon_engine::integrate::{Events, Integrator, Model, Spike};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/");

fn read(name: &str) -> String {
    std::fs::read_to_string(format!("{DATA}{name}")).unwrap()
}

/// 2,000 states: voltages from -120 to +60 mV, gates from 0 to 1.
fn states(n: usize, len: usize) -> Vec<Vec<f64>> {
    let mut seed = 616u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..2000)
        .map(|_| {
            (0..len)
                .map(|j| {
                    if j < n {
                        -120.0 + 180.0 * next()
                    } else {
                        next()
                    }
                })
                .collect()
        })
        .collect()
}

/// The largest |a - b| over the largest |a| of a block, over the blocks.
fn worst(a: &[f64], b: &[f64], block: usize) -> f64 {
    a.chunks(block)
        .zip(b.chunks(block))
        .map(|(a, b)| {
            let size = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let apart = a
                .iter()
                .zip(b)
                .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
            apart / size
        })
        .fold(0.0, f64::max)
}

#[test]
fn the_equations_are_the_hand_written_ones_within_1e_12() {
    let (cell, channels) = (Cell::read(&read("cell.txt")), read("channels.txt"));
    let hard = cell.hard(900.0);
    let (n, len) = (Model::nv(&hard), Model::nstates(&hard));
    for (columns, powf) in [(false, true), (true, true), (true, false)] {
        let data = cell.data(&channels, 900.0, columns, powf);
        assert_eq!(data.nstates(), len);
        let (mut most, mut same) = (0.0f64, 0);
        let (mut a, mut b) = (vec![0.0; len], vec![0.0; len]);
        for (k, x) in states(n, len).iter().enumerate() {
            // inside the step and outside it
            let t = if k % 2 == 0 { 7.0 } else { 20.0 };
            Model::eval(&hard, t, x, &mut a);
            data.eval(t, x, &mut b);
            // each block (the voltages, then gate by gate) against its largest
            most = most.max(worst(&a, &b, n));
            same += a.iter().zip(&b).filter(|(x, y)| x == y).count();
        }
        println!(
            "columns {columns}, pow {powf}: largest difference {most:e}; {same} of {} equal",
            2000 * len
        );
        assert!(most < 1e-12, "{most:e}");
    }
}

#[test]
fn the_jacobian_is_the_hand_written_one() {
    let (cell, channels) = (Cell::read(&read("cell.txt")), read("channels.txt"));
    let hard = cell.hard(900.0);
    let (calls, data) = (
        cell.data(&channels, 900.0, false, true),
        cell.data(&channels, 900.0, true, false),
    );
    let (n, len) = (Model::nv(&hard), Model::nstates(&hard));
    let pattern = Model::pattern(&hard).unwrap();
    assert_eq!(pattern, data.pattern().unwrap());
    let nnz = pattern.0.len();
    let (mut a, mut b) = (vec![0.0; nnz], vec![0.0; nnz]);
    let mut most = 0.0f64;
    for x in states(n, len).iter().take(500) {
        Model::jacobian(&hard, 7.0, x, &mut a);
        for rhs in [&calls, &data] {
            rhs.jacobian(7.0, x, &mut b);
            for (x, y) in a.iter().zip(&b) {
                most = most.max((x - y).abs() / x.abs().max(y.abs()).max(1e-6));
            }
        }
    }
    println!("largest difference {most:e}");
    assert!(most < 1e-9, "{most:e}");
}

#[test]
fn the_slopes_of_the_functions_are_those_of_finite_differences() {
    let fs = [
        Func::Sigmoid {
            base: 0.27,
            scale: 0.73,
            mid: -67.0,
            slope: 6.16,
            power: 1.0,
        },
        Func::Sigmoid {
            base: 0.0,
            scale: 1.0,
            mid: -48.0,
            slope: -6.0,
            power: 0.25,
        },
        Func::Exponential {
            scale: 5.0,
            mid: -60.0,
            slope: -22.0,
        },
        Func::Linoid {
            scale: 7.4,
            mid: -60.0,
            slope: 0.8,
        },
        Func::Linoid {
            scale: -0.001,
            mid: -30.0,
            slope: -9.0,
        },
        Func::Gaussian {
            base: 79.0,
            scale: 417.0,
            mid: -61.5,
            width: 800.0,
        },
        Func::Constant { value: 0.8 },
    ];
    for f in fs {
        for k in 0..=1800 {
            let v = -120.0 + 0.1 * k as f64;
            let (value, slope) = f.slope(v);
            let h = 1e-4;
            let around = (f.value(v + h) - f.value(v - h)) / (2.0 * h);
            let size = slope.abs().max(f.value(v).abs() * 1e-3).max(1e-12);
            assert!(
                (value - f.value(v)).abs() <= 1e-12 * value.abs(),
                "{f:?} at {v}"
            );
            assert!(
                (slope - around).abs() <= 1e-6 * size,
                "{f:?} at {v}: {slope} {around}"
            );
        }
    }
    // the linoid at its zero point: scale * slope, and half of scale
    let f = Func::Linoid {
        scale: 7.4,
        mid: -60.0,
        slope: 0.8,
    };
    assert_eq!(f.slope(-60.0), (7.4 * 0.8, 7.4 * 0.5));
}

#[test]
fn the_search_finds_the_threshold_of_msoaxon() {
    let (cell, channels) = (Cell::read(&read("cell.txt")), read("channels.txt"));
    let (y0, edges, tols) = (cell.array("y0"), cell.array("edges"), cell.array("tols"));
    let (spike, limits) = (cell.array("spike"), cell.array("search"));
    assert!(
        !cell.arrays.contains_key("settled"),
        "main.rs passes it on; add it here"
    );
    let events = Events {
        spike: Some(Spike {
            axon_col: spike[0] as usize,
            factor: spike[1],
        }),
        settled: None,
    };
    let (tols, limits) = ((tols[0], tols[1], tols[2]), (limits[0], limits[1]));
    let python = cell.array("python_threshold")[0];
    let mut hard = Integrator::new(cell.hard(limits.0)).unwrap();
    let found = hard
        .halving(&y0, &edges, tols, &events, limits)
        .ok()
        .unwrap();
    assert_eq!(found, python);
    for (columns, powf) in [(false, true), (true, true), (true, false)] {
        let rhs = cell.data(&channels, limits.0, columns, powf);
        let mut data = Integrator::new(rhs).unwrap();
        let found = data
            .halving(&y0, &edges, tols, &events, limits)
            .ok()
            .unwrap();
        assert_eq!(found, python, "columns {columns}, pow {powf}");
    }
}
