# msoaxon against the original MATLAB code: run 51400476439

This page has the tables of one run of the comparison and says how each number was measured. It does not explain the differences. For the headline results and the cause of each difference, see [msoaxon against the original MATLAB code](https://github.com/JJBalisan/msoaxon/blob/main/docs/compare-matlab.md), which discusses the run that it names.

Run 51400476439 of the `compare-matlab` workflow. MATLAB 2026b (GLNXA64) on AMD EPYC 9V74 80-Core Processor. msoaxon 2.0.0rc1, Python 3.13.18, numpy 2.5.3, on AMD EPYC 9V74 80-Core Processor (4 cores), Linux-7.0.0-1020-azure-x86_64-with-glibc2.39. MATLAB's products: MATLAB. Date of the msoaxon files: 2026-12-23.

No cause is given here: causes of differences are examined by hand from the raw files (the artifact). The candidates are the three known changes. (1) `gKHT`: TwoCpt.m's value against the one two.py computes (docs/validation.md, Deliberate differences); the columns 'with TwoCpt.m's gKHT' are msoaxon's 2-CPT with TwoCpt.m's value and tolerance, and the same holds for the same search and the rheobase. (2) `location1` in BinarySearch.m's second loop, which leaves a 2-CPT threshold at 0 where the 45-CPT search ended at the maximum: a 0 in MATLAB's 2-CPT column. (3) The tolerance: the columns 'msoaxon and its tight run' and 'change at tight tolerance' are msoaxon's own change between its tolerance and the tight one; the columns 'MATLAB and its tight run' and 'MATLAB, tight' are the 2020 files' own, from a scratch copy with only the tolerance edited; 'both tight runs' compares the two.

## Summary

Every row is from a section below, which says how it was measured. A time is the median over the rounds with their range in brackets, or, where it says so, the range over the inputs of each input's median. The ratio is MATLAB's value over msoaxon's: of each round, median and range; for the single runs the median over the inputs with the range over every input and round; for the error the median and range over the inputs (below 1: MATLAB's error is the smaller). The times are of the two codes as shipped, which do not do the same work per call: msoaxon stops a trial of a search at its first spike and keeps the stretch before the input from one run to the next, MATLAB does neither (the speed section says more). MATLAB's computational threads are its own choice on this machine, 1, except where a row says otherwise.

|  | MATLAB | msoaxon | MATLAB over msoaxon |
|---|---|---|---|
| One run, 45 compartments: range over the 8 inputs | 141–556 ms | 4.09–19.9 ms | 32.6× (24.3–36.8) |
| One run, two compartments: range over the 8 inputs | 15.1–32 ms | 0.919–1.57 ms | 19.7× (16.1–24) |
| Sweep of 5 delays, both models, bisection: MATLAB serial, msoaxon on one core | 16.77 (16.59–16.86) s | 0.1955 (0.1953–0.1999) s | 85.8 (83.89–85.9)× |
| Sweep of 5 delays, both models, bisection: MATLAB serial, msoaxon on all cores | 16.77 (16.59–16.86) s | 0.3973 (0.3921–0.4041) s | 42.26 (41.05–42.73)× |
| Sweep of 25 delays, both models, bisection: MATLAB serial, msoaxon on one core | 84.98 (83.97–85.02) s | 1.094 (1.093–1.095) s | 77.63 (76.74–77.75)× |
| Sweep of 25 delays, both models, bisection: MATLAB serial, msoaxon on all cores | 84.98 (83.97–85.02) s | 0.5067 (0.505–0.5072) s | 167.7 (166.3–167.8)× |
| Sweep of 100 delays, both models, bisection: MATLAB on one thread, msoaxon on one core | 443.3 (441.8–445.8) s | 5.984 (5.973–6.013) s | 73.97 (73.72–74.5)× |
| Sweep of 100 delays, both models, bisection: MATLAB on 4 threads, msoaxon on all cores | 366 (364.9–369.8) s | 2.837 (2.825–2.849) s | 129 (128.1–130.9)× |
| A new process: start, one 45-compartment run, stop | 3.501 (3.364–3.58) s | 0.3603 (0.3577–0.3718) s | 9.506 (9.328–9.966)× |
| Peak memory of that process | 797.3 (796.6–799.2) MiB | 87.54 (87.43–87.76) MiB | 9.113 (9.083–9.131)× |
| Solver's error at its own tolerance, 45 compartments: range over the 8 inputs | 3.05e-06–1.52e-05 mV | 1.91e-05–0.000205 mV | 0.0994× (0.0649–0.251) |
| Solver's error at its own tolerance, two compartments: range over the 8 inputs | 0.000167–0.00175 mV | 4.08e-06–6.42e-05 mV | 43.5× (7.95–169) |

## Voltage, peaks and differences

Peaks of the soma and axon voltage [mV] and their times [ms]. A peak is the largest sample of the run, and its time is that sample's: each solver chooses its own time points, so a time is only as fine as the points are close. After the inputs: Synaptic on MATLAB's saved noise trace, and the rest run (no input, 100 ms).

| input | model | soma peak, MATLAB | soma peak, msoaxon | time of the soma peak, MATLAB | time of the soma peak, msoaxon | axon peak, MATLAB | axon peak, msoaxon | time of the axon peak, MATLAB | time of the axon peak, msoaxon |
|---|---|---|---|---|---|---|---|---|---|
| 1: EPSGpair 60, node 3 | multi | -47.42 | -47.42 | 5.486 | 5.487 | -10.9 | -10.9 | 5.494 | 5.493 |
| 1: EPSGpair 60, node 3 | two | -47.72 | -47.76 | 5.467 | 5.467 | -10.39 | -10.42 | 5.464 | 5.466 |
| 2: EPSGpair 30, node 3 | multi | -58.05 | -58.04 | 5.422 | 5.42 | -57.57 | -57.57 | 5.43 | 5.433 |
| 2: EPSGpair 30, node 3 | two | -57.89 | -57.89 | 5.416 | 5.418 | -57.59 | -57.59 | 5.435 | 5.427 |
| 3: EPSGpair 60, node 5 | multi | -57.83 | -57.83 | 5.366 | 5.363 | -59.34 | -59.34 | 5.411 | 5.413 |
| 3: EPSGpair 60, node 5 | two | -57.71 | -57.71 | 5.371 | 5.366 | -59.11 | -59.11 | 5.371 | 5.376 |
| 4: EPSG 60, node 3 | multi | -57.83 | -57.83 | 5.366 | 5.363 | -57.31 | -57.31 | 5.383 | 5.383 |
| 4: EPSG 60, node 3 | two | -57.69 | -57.69 | 5.376 | 5.37 | -57.32 | -57.33 | 5.376 | 5.37 |
| 5: EPSG 120, node 3 | multi | -46.2 | -46.2 | 5.443 | 5.444 | -9.036 | -9.036 | 5.431 | 5.431 |
| 5: EPSG 120, node 3 | two | -46.83 | -46.87 | 5.417 | 5.416 | -9.059 | -9.089 | 5.402 | 5.403 |
| 6: step 2000, node 3 | multi | -59.71 | -59.71 | 5.552 | 5.555 | -59.5 | -59.5 | 5.552 | 5.555 |
| 6: step 2000, node 3 | two | -59.46 | -59.47 | 5.561 | 5.555 | -59.48 | -59.48 | 5.561 | 5.555 |
| 7: step 6000, node 3 | multi | -34.23 | -34.23 | 5.485 | 5.485 | -1.195 | -1.195 | 5.415 | 5.415 |
| 7: step 6000, node 3 | two | -37.46 | -37.59 | 5.474 | 5.475 | -4.615 | -4.643 | 5.387 | 5.386 |
| 8: ramp 6000, node 3 | multi | -52.3 | -52.3 | 5.5 | 5.5 | -50.66 | -50.66 | 5.524 | 5.524 |
| 8: ramp 6000, node 3 | two | -52.17 | -52.18 | 5.5 | 5.5 | -50.59 | -50.6 | 5.523 | 5.522 |
| synaptic | multi | -36.22 | -36.22 | 14.75 | 14.75 | -5.193 | -5.193 | 14.69 | 14.69 |
| synaptic | two | -38.92 | -38.89 | 14.73 | 14.73 | -8.285 | -8.23 | 11.83 | 11.83 |
| rest | multi | -67.78 | -67.78 | 0.4218 | 0.4334 | -67.75 | -67.75 | 0.4218 | 0.4334 |
| rest | two | -68 | -68 | 0 | 0 | -68 | -68 | 0 | 0 |

Largest difference [mV] between two runs, over time, soma and axon. The two solvers save different time points, so one run has to be read between its points: by a cubic spline through its samples, on each stretch between the times at which the input starts and stops. Two runs are compared on the time points of both, and the larger difference is given; a run and its own tight run on the run's time points only, so that column is the solver's error at the points it saved. The column 'straight lines' is the first comparison with straight lines between the samples in place of the spline: what joining a run's saved points adds. A tight run is the same code at a tolerance of 1e-11 (MATLAB: a scratch copy with only the tolerance edited). The last three columns are `two` only: msoaxon's 2-CPT cell with TwoCpt.m's gKHT, 0.01143 nS, from MATLAB's Area.mat, and at its own tolerance TwoCpt.m's 1e-6.

| input | model | MATLAB and msoaxon, straight lines | MATLAB and msoaxon | MATLAB and its tight run | msoaxon and its tight run | both tight runs | MATLAB and msoaxon with TwoCpt.m's gKHT | msoaxon with TwoCpt.m's gKHT and its tight run | both tight runs, msoaxon with TwoCpt.m's gKHT |
|---|---|---|---|---|---|---|---|---|---|
| 1: EPSGpair 60, node 3 | multi | 0.005373 | 7.448e-05 | 1.521e-05 | 7.879e-05 | 2.24e-07 | - | - | - |
| 1: EPSGpair 60, node 3 | two | 0.1051 | 0.1045 | 0.001747 | 1.467e-05 | 0.1029 | 0.00136 | 0.0006732 | 1.845e-06 |
| 2: EPSGpair 30, node 3 | multi | 0.004573 | 4.402e-05 | 3.903e-06 | 4.246e-05 | 4.649e-08 | - | - | - |
| 2: EPSGpair 30, node 3 | two | 0.01643 | 0.01372 | 0.0007103 | 4.215e-06 | 0.014 | 0.0006093 | 0.0002335 | 6.782e-07 |
| 3: EPSGpair 60, node 5 | multi | 0.00306 | 2.993e-05 | 3.971e-06 | 3.124e-05 | 3.552e-08 | - | - | - |
| 3: EPSGpair 60, node 5 | two | 0.01737 | 0.0164 | 0.0002964 | 7.517e-06 | 0.01665 | 0.000308 | 0.0002582 | 6.775e-07 |
| 4: EPSG 60, node 3 | multi | 0.002707 | 2.993e-05 | 3.045e-06 | 3.124e-05 | 2.86e-07 | - | - | - |
| 4: EPSG 60, node 3 | two | 0.01686 | 0.01434 | 0.000287 | 4.082e-06 | 0.0144 | 0.0002668 | 0.0002455 | 6.782e-07 |
| 5: EPSG 120, node 3 | multi | 0.005611 | 0.0002177 | 1.329e-05 | 0.0002046 | 3.556e-07 | - | - | - |
| 5: EPSG 120, node 3 | two | 0.08654 | 0.08608 | 0.0005322 | 6.424e-05 | 0.08601 | 0.000754 | 0.001263 | 1.747e-06 |
| 6: step 2000, node 3 | multi | 0.00321 | 1.646e-05 | 4.793e-06 | 1.907e-05 | 3.383e-08 | - | - | - |
| 6: step 2000, node 3 | two | 0.01531 | 0.01374 | 0.0001674 | 1.346e-05 | 0.01389 | 0.0006331 | 0.0006076 | 6.782e-07 |
| 7: step 6000, node 3 | multi | 0.006315 | 0.0001164 | 9.016e-06 | 0.0001242 | 9.016e-08 | - | - | - |
| 7: step 6000, node 3 | two | 0.1954 | 0.1949 | 0.0004709 | 5.925e-05 | 0.1948 | 0.001939 | 0.001685 | 2.253e-06 |
| 8: ramp 6000, node 3 | multi | 0.004141 | 3.165e-05 | 3.096e-06 | 3.056e-05 | 4.328e-08 | - | - | - |
| 8: ramp 6000, node 3 | two | 0.03396 | 0.03382 | 0.0002647 | 5.574e-06 | 0.03406 | 0.0004385 | 0.0003219 | 6.782e-07 |
| synaptic | multi | 0.007132 | 0.002995 | 0.0003133 | 0.002716 | 3.475e-05 | - | - | - |
| synaptic | two | 0.7213 | 0.7214 | 0.007517 | 0.002806 | 0.7168 | 0.00338 | 0.004206 | 1.673e-05 |
| rest | multi | 0.0002183 | 4.128e-06 | 1.994e-06 | 6.06e-06 | 1.174e-08 | - | - | - |
| rest | two | 6.416e-07 | 6.416e-07 | 3.929e-08 | 0 | 6.782e-07 | 6.416e-07 | 0 | 6.782e-07 |

## Resting potential and drift

No input, from -68 mV for 100 ms [mV]. The drift is the voltage at the end minus the voltage at the start; the last column shows how far it still moves at the end. The axon is node 3 of the 45 compartments and the second of the two. The largest difference between the two sides over the whole run is in the table above (rest).

| model | side | soma at the start | soma at the end | axon at the end | soma, end minus start | axon, end minus start | soma, change in the last 10 ms |
|---|---|---|---|---|---|---|---|
| multi | MATLAB | -68 | -68.1 | -68.07 | -0.103 | -0.07038 | 0.002452 |
| multi | msoaxon | -68 | -68.1 | -68.07 | -0.103 | -0.07038 | 0.002459 |
| two | MATLAB | -68 | -68 | -68 | -3.261e-07 | -2.995e-07 | 1.701e-09 |
| two | msoaxon | -68 | -68 | -68 | 0 | 0 | 0 |

## Thresholds, window, rheobase

Rheobase [pA] (`halving_threshold`, BinarySearch.m's search, one 10 ms step, rounded to 10 pA):

| model | MATLAB | MATLAB, tight | msoaxon | msoaxon, tight | msoaxon with TwoCpt.m's gKHT |
|---|---|---|---|---|---|
| multi | 3780 | 3780 | 3780 | 3780 | - |
| two | 3850 | 3850 | 3850 | 3850 | 3850 |

Threshold [nS] of an EPSG pair against the delay between the two. MATLAB's column is its sweep in round 1 of 5; the largest spread between MATLAB's rounds (maximum minus minimum, over all delays and both models) is 0 nS. 'Same search' is `halving_threshold`, the port of BinarySearch.m's bisection: it stops once its step is at most 1 nS (0.59 nS here) and then rounds the result to a whole nS, so the values are whole nS and are not on a 1 nS grid of tested points; 'own search' is the package's, to a relative 1e-4. 'Tight' is the same search with every run at a tolerance of 1e-11. With TwoCpt.m's gKHT the same search is written out in compare_python.py, as `halving_threshold` takes no cell.

`multi`:

| delay [ms] | MATLAB | MATLAB, tight | msoaxon same search | msoaxon same search, tight | msoaxon own search |
|---|---|---|---|---|---|
| 0.00 | 48 | 48 | 48 | 48 | 48.01 |
| 0.04 | 48 | 48 | 48 | 48 | 48.23 |
| 0.08 | 48 | 48 | 48 | 48 | 48.91 |
| 0.12 | 50 | 50 | 50 | 50 | 50.08 |
| 0.16 | 53 | 53 | 53 | 53 | 51.81 |
| 0.20 | 55 | 55 | 55 | 55 | 54.18 |
| 0.24 | 57 | 57 | 57 | 57 | 57.35 |
| 0.28 | 62 | 62 | 62 | 62 | 61.54 |
| 0.32 | 67 | 67 | 67 | 67 | 67.08 |
| 0.36 | 74 | 74 | 74 | 74 | 74.36 |
| 0.40 | 83 | 83 | 83 | 83 | 83.01 |
| 0.44 | 90 | 90 | 90 | 90 | 89.86 |
| 0.48 | 95 | 95 | 95 | 95 | 93.9 |
| 0.52 | 95 | 95 | 95 | 95 | 95.93 |
| 0.56 | 95 | 95 | 95 | 95 | 96.03 |
| 0.60 | 95 | 95 | 95 | 95 | 96.01 |
| 0.64 | 95 | 95 | 95 | 95 | 96.01 |
| 0.68 | 95 | 95 | 95 | 95 | 96.01 |
| 0.72 | 95 | 95 | 95 | 95 | 96.01 |
| 0.76 | 95 | 95 | 95 | 95 | 96.01 |
| 0.80 | 95 | 95 | 95 | 95 | 96.01 |
| 0.84 | 95 | 95 | 95 | 95 | 96.01 |
| 0.88 | 95 | 95 | 95 | 95 | 96.01 |
| 0.92 | 95 | 95 | 95 | 95 | 96.01 |
| 0.96 | 95 | 95 | 95 | 95 | 96.01 |

`two`:

| delay [ms] | MATLAB | MATLAB, tight | msoaxon same search | msoaxon same search, tight | msoaxon same search, with TwoCpt.m's gKHT | msoaxon own search | msoaxon own search, with TwoCpt.m's gKHT |
|---|---|---|---|---|---|---|---|
| 0.00 | 48 | 48 | 48 | 48 | 48 | 47.76 | 47.72 |
| 0.04 | 48 | 48 | 48 | 48 | 48 | 47.98 | 47.95 |
| 0.08 | 48 | 48 | 48 | 48 | 48 | 48.67 | 48.64 |
| 0.12 | 50 | 50 | 50 | 50 | 50 | 49.87 | 49.83 |
| 0.16 | 53 | 53 | 53 | 53 | 53 | 51.63 | 51.59 |
| 0.20 | 55 | 55 | 55 | 55 | 55 | 54.08 | 54.03 |
| 0.24 | 57 | 57 | 57 | 57 | 57 | 57.39 | 57.32 |
| 0.28 | 62 | 62 | 62 | 62 | 62 | 61.84 | 61.76 |
| 0.32 | 67 | 67 | 67 | 67 | 67 | 67.92 | 67.82 |
| 0.36 | 76 | 76 | 76 | 76 | 76 | 76.36 | 76.22 |
| 0.40 | 88 | 88 | 88 | 88 | 88 | 87.01 | 86.86 |
| 0.44 | 93 | 93 | 95 | 95 | 93 | 93.79 | 93.68 |
| 0.48 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.52 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.56 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.60 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.64 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.68 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.72 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.76 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.80 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.84 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.88 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.92 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |
| 0.96 | 95 | 95 | 95 | 95 | 95 | 95.52 | 95.44 |

Delays at which two same-search curves differ, of all delays, and the largest difference [nS]:

| model | MATLAB and msoaxon same search | MATLAB and MATLAB, tight | msoaxon same search and its tight | both tight | MATLAB and msoaxon with TwoCpt.m's gKHT |
|---|---|---|---|---|---|
| multi | 0 of 25 (largest 0) | 0 of 25 (largest 0) | 0 of 25 (largest 0) | 0 of 25 (largest 0) | - |
| two | 1 of 25 (largest 2) | 0 of 25 (largest 0) | 0 of 25 (largest 0) | 1 of 25 (largest 2) | 0 of 25 (largest 0) |

Coincidence window at 10% [ms], read off each curve the same way (a same-search curve is in whole nS; the delays are 0.04 ms apart). A window that cannot be read is 'undefined' and a gap at the top:

| model | MATLAB | MATLAB, tight | msoaxon, same search | msoaxon, own search | msoaxon, own search, tight |
|---|---|---|---|---|---|
| multi | 0.3147 | 0.3147 | 0.3147 | 0.3538 | 0.3538 |
| two | 0.3147 | 0.3147 | 0.3147 | 0.3495 | 0.3494 |
| two, msoaxon with TwoCpt.m's gKHT | 0.3147 | 0.3147 | 0.3147 | 0.3496 | 0.3496 |

## Accuracy for the time spent

Error: the largest difference [mV], soma or axon, between the run at the time points it saved and the same code at a tolerance of 1e-11 (MATLAB: scratch copy, only abstol and reltol edited), the tight run read between its points by cubic splines as in the first section. 'With straight lines' is the same on both runs' time points with straight lines between the samples: it adds what joining the saved points of the run itself costs, which is larger where fewer points are saved. Each side's own tolerance: msoAxon.m 1e-8, TwoCpt.m 1e-6 (absolute and relative); msoaxon's are its cells' defaults, 1e-8 for both. Times: median (range) of the repeats.

| input | model | side | error [mV] | error with straight lines [mV] | time points saved | time of the run | time of the tight run |
|---|---|---|---|---|---|---|---|
| 1: EPSGpair 60 | multi | MATLAB | 1.521e-05 | 0.00272 | 1758 | 446.4 (433.7–451.3) ms | 911.5 (907.3–943.4) ms |
| 1: EPSGpair 60 | multi | msoaxon | 7.879e-05 | 0.005872 | 1313 | 16.75 (15.89–17.91) ms | 42.96 (41.86–48.3) ms |
| 1: EPSGpair 60 | two | MATLAB | 0.001747 | 0.01996 | 430 | 30.26 (29.37–34.81) ms | 102.4 (100.6–105.7) ms |
| 1: EPSGpair 60 | two | msoaxon | 1.467e-05 | 0.005314 | 740 | 1.278 (1.26–1.299) ms | 2.48 (2.463–2.611) ms |
| 2: EPSGpair 30 | multi | MATLAB | 3.903e-06 | 0.002406 | 570 | 158.2 (154.4–158.7) ms | 356 (355.5–357.9) ms |
| 2: EPSGpair 30 | multi | msoaxon | 4.246e-05 | 0.004583 | 479 | 4.551 (4.31–4.769) ms | 11.49 (11.45–12.88) ms |
| 2: EPSGpair 30 | two | MATLAB | 0.0007103 | 0.009187 | 303 | 15.03 (15.01–16.76) ms | 56.83 (56.65–56.89) ms |
| 2: EPSGpair 30 | two | msoaxon | 4.215e-06 | 0.002829 | 510 | 0.941 (0.9402–0.9478) ms | 1.64 (1.634–1.648) ms |
| 3: EPSGpair 60 | multi | MATLAB | 3.971e-06 | 0.001967 | 632 | 168.7 (168.2–169.7) ms | 437.3 (436.1–443.2) ms |
| 3: EPSGpair 60 | multi | msoaxon | 3.124e-05 | 0.003031 | 537 | 4.85 (4.773–5.347) ms | 13.31 (13.23–13.88) ms |
| 3: EPSGpair 60 | two | MATLAB | 0.0002964 | 0.008663 | 331 | 16.73 (16.69–16.75) ms | 70.57 (70.11–71.85) ms |
| 3: EPSGpair 60 | two | msoaxon | 7.517e-06 | 0.003278 | 556 | 0.9725 (0.9708–1.001) ms | 1.812 (1.796–1.832) ms |
| 4: EPSG 60 | multi | MATLAB | 3.045e-06 | 0.002144 | 523 | 141 (140.4–141) ms | 331.4 (330.9–336.1) ms |
| 4: EPSG 60 | multi | msoaxon | 3.124e-05 | 0.002832 | 472 | 4.138 (4.106–4.155) ms | 11.05 (11.03–11.06) ms |
| 4: EPSG 60 | two | MATLAB | 0.000287 | 0.009415 | 283 | 14.06 (13.9–14.12) ms | 49.24 (49.08–49.46) ms |
| 4: EPSG 60 | two | msoaxon | 4.082e-06 | 0.003572 | 497 | 0.9135 (0.907–0.9274) ms | 1.548 (1.54–1.551) ms |
| 5: EPSG 120 | multi | MATLAB | 1.329e-05 | 0.002972 | 1708 | 404.3 (403.9–416.4) ms | 861.2 (855.6–871.3) ms |
| 5: EPSG 120 | multi | msoaxon | 0.0002046 | 0.006689 | 1331 | 15.82 (15.64–15.9) ms | 45.34 (41.82–46.73) ms |
| 5: EPSG 120 | two | MATLAB | 0.0005322 | 0.0207 | 409 | 40.57 (24.33–46.36) ms | 81.54 (81.08–81.79) ms |
| 5: EPSG 120 | two | msoaxon | 6.424e-05 | 0.005366 | 720 | 1.257 (1.23–1.26) ms | 2.402 (2.378–2.407) ms |
| 6: step 2000 | multi | MATLAB | 4.793e-06 | 0.00237 | 775 | 225.8 (220.7–226.2) ms | 489.7 (489.4–490) ms |
| 6: step 2000 | multi | msoaxon | 1.907e-05 | 0.003165 | 620 | 6.534 (6.184–7.283) ms | 16.68 (16.57–18.18) ms |
| 6: step 2000 | two | MATLAB | 0.0001674 | 0.01213 | 364 | 20.69 (20.26–21.39) ms | 78.06 (77.42–88.77) ms |
| 6: step 2000 | two | msoaxon | 1.346e-05 | 0.003143 | 644 | 1.152 (1.131–1.155) ms | 2.205 (2.203–2.224) ms |
| 7: step 6000 | multi | MATLAB | 9.016e-06 | 0.003256 | 2051 | 545 (543.2–546.6) ms | 1098 (1097–1104) ms |
| 7: step 6000 | multi | msoaxon | 0.0001242 | 0.007662 | 1547 | 18.74 (18.61–18.85) ms | 52.76 (49.13–54.98) ms |
| 7: step 6000 | two | MATLAB | 0.0004709 | 0.0142 | 550 | 32.04 (31.2–36.05) ms | 123.9 (123.4–136.5) ms |
| 7: step 6000 | two | msoaxon | 5.925e-05 | 0.00599 | 991 | 1.546 (1.544–1.568) ms | 3.309 (3.293–3.383) ms |
| 8: ramp 6000 | multi | MATLAB | 3.096e-06 | 0.002037 | 689 | 209.4 (205.7–280.5) ms | 470.1 (468.6–472.5) ms |
| 8: ramp 6000 | multi | msoaxon | 3.056e-05 | 0.004124 | 571 | 5.99 (5.692–6.223) ms | 15.24 (14.66–16.83) ms |
| 8: ramp 6000 | two | MATLAB | 0.0002647 | 0.009812 | 357 | 21.66 (21.46–22.53) ms | 82.8 (82.48–83.02) ms |
| 8: ramp 6000 | two | msoaxon | 5.574e-06 | 0.003289 | 608 | 1.081 (1.071–1.089) ms | 1.919 (1.917–1.928) ms |

## Speed and cost

5 rounds. Each round's time is the median of its repeats (a sweep is timed once per round); the table gives the median over the rounds and, in brackets, their range. The ratio is MATLAB's time over msoaxon's, of each round.

**Not the same work per call.** The times compare the two codes as they are shipped, and msoaxon does less integration for a result. (1) In a search MATLAB integrates every trial to its end time and then scans the saved trace for a spike (BinarySearch.m); msoaxon stops a trial at its first spike. Equal numbers of model runs per threshold (below) are therefore not equal amounts of integration. (2) msoaxon keeps the stretch before the input starts, which is the same for every run of one cell with the same settings, and does not integrate it again; MATLAB integrates it every time. That holds for the trials of a search with an EPSG pair, and for the timed repeats of a single run after the first of them (a round's time is the median of its repeats). It does not hold everywhere: the two-compartment model keeps nothing for a step or a Synaptic input, and so not for the rheobase search either. How much of each ratio comes from these two was not measured.

| one run | model | MATLAB | msoaxon | ratio |
|---|---|---|---|---|
| 1: EPSGpair 60, node 3 | multi | 440.3 (429.3–486.2) ms | 16.78 (16.62–16.89) ms | 26.19 (25.58–29.26)× |
| 1: EPSGpair 60, node 3 | two | 28.48 (26.73–28.89) ms | 1.304 (1.276–1.308) ms | 21.87 (20.46–22.08)× |
| 2: EPSGpair 30, node 3 | multi | 154 (153.1–155.1) ms | 4.8 (4.756–4.843) ms | 32.12 (31.63–32.47)× |
| 2: EPSGpair 30, node 3 | two | 15.7 (15.57–16) ms | 0.9585 (0.9429–0.9675) ms | 16.27 (16.23–16.91)× |
| 3: EPSGpair 60, node 5 | multi | 167.9 (167.2–168.9) ms | 4.832 (4.82–4.971) ms | 34.76 (33.76–35.04)× |
| 3: EPSGpair 60, node 5 | two | 17.09 (16.95–17.47) ms | 0.999 (0.9873–1.015) ms | 17.07 (16.69–17.69)× |
| 4: EPSG 60, node 3 | multi | 140.5 (139.8–142.2) ms | 4.086 (4.081–4.124) ms | 34.43 (33.94–34.55)× |
| 4: EPSG 60, node 3 | two | 15.05 (14.74–15.26) ms | 0.9192 (0.9135–0.9261) ms | 16.37 (16.13–16.6)× |
| 5: EPSG 120, node 3 | multi | 417.7 (406.3–424.2) ms | 16.75 (16.64–16.91) ms | 24.72 (24.27–25.49)× |
| 5: EPSG 120, node 3 | two | 25.19 (24.81–25.57) ms | 1.25 (1.245–1.269) ms | 20.15 (19.56–20.51)× |
| 6: step 2000, node 3 | multi | 227.4 (226.4–236.1) ms | 6.914 (6.853–6.932) ms | 33.01 (32.74–34.46)× |
| 6: step 2000, node 3 | two | 22.14 (21.82–22.55) ms | 1.156 (1.144–1.171) ms | 19.2 (18.66–19.5)× |
| 7: step 6000, node 3 | multi | 555.6 (544.9–561.8) ms | 19.9 (19.67–19.92) ms | 27.89 (27.71–28.39)× |
| 7: step 6000, node 3 | two | 32 (31.43–32.78) ms | 1.574 (1.564–1.618) ms | 20.4 (19.43–20.69)× |
| 8: ramp 6000, node 3 | multi | 220.4 (211.4–235.1) ms | 6.431 (6.392–6.44) ms | 34.28 (32.83–36.79)× |
| 8: ramp 6000, node 3 | two | 22.58 (22.42–25.93) ms | 1.082 (1.074–1.106) ms | 20.87 (20.57–23.97)× |

| sweep | MATLAB | msoaxon | ratio |
|---|---|---|---|
| sweep of 5 delays, both models, bisection: MATLAB serial, msoaxon on one core | 16.77 (16.59–16.86) s | 0.1955 (0.1953–0.1999) s | 85.8 (83.89–85.9)× |
| sweep of 5 delays, both models, bisection: MATLAB serial, msoaxon on all cores | 16.77 (16.59–16.86) s | 0.3973 (0.3921–0.4041) s | 42.26 (41.05–42.73)× |
| sweep of 25 delays, both models, bisection: MATLAB serial, msoaxon on one core | 84.98 (83.97–85.02) s | 1.094 (1.093–1.095) s | 77.63 (76.74–77.75)× |
| sweep of 25 delays, both models, bisection: MATLAB serial, msoaxon on all cores | 84.98 (83.97–85.02) s | 0.5067 (0.505–0.5072) s | 167.7 (166.3–167.8)× |
| sweep of 25 delays, msoaxon's own search, one core | not measured | 1.886 (1.884–1.895) s | - |
| sweep of 25 delays, msoaxon's own search, all cores | not measured | 0.8782 (0.8762–0.8865) s | - |

Model runs per threshold. MATLAB's are the calls of msoAxon and TwoCpt that its profiler counted (the files cannot be edited to count). msoaxon's searches run inside Rust, where a run cannot be counted from outside: for the count the same search is made to call its runs one at a time, and its result is checked to be the usual one. MATLAB has no search of its own kind to set beside msoaxon's own search.

| search | model | MATLAB | msoaxon |
|---|---|---|---|
| bisection, EPSG pair, 5 delays | multi | 8.0 | 8.0 |
| bisection, EPSG pair, 5 delays | two | 8.0 | 8.0 |
| bisection, rheobase, one step | multi | 14.0 | 14.0 |
| bisection, rheobase, one step | two | 14.0 | 14.0 |
| msoaxon's own search, 5 delays | multi | - | 10.2 |
| msoaxon's own search, 5 delays | two | - | 9.4 |
| msoaxon's own search, 25 delays | multi | - | 9.6 |
| msoaxon's own search, 25 delays | two | - | 9.9 |

- **End times:** BinarySearch.m's own inner runs cannot be checked for reaching their end time without changing the file. 72 runs were run directly, in both models, at each threshold found at the first 5 delays and 1 nS either side, and at the rheobase and 10 pA either side; they reached their end time. The other 20 delays of the sweep were not checked. `MATLAB:ode15s:IntegrationTolNotMet` is an error.
- **Warm-up:** both sides time only the model call. Before the timed runs each side makes one call of each model and a one-point sweep (msoaxon: one with each of its two searches), which are not in the tables; MATLAB's first call is timed apart (below).
- **One core against all cores:** MATLAB's files are serial and unchanged. In the 'msoaxon on all cores' rows MATLAB's column is the same serial time as in the row above: MATLAB is not asked for more threads there (only the larger job does that). A pool's start-up is inside msoaxon's all-cores time.
- **First call inside a running process:** MATLAB's first call (loading the files) 0.619 (0.6092–0.8087) s; msoaxon, fresh process: import 0.254 (0.2524–0.2577) s, first run 0.02259 (0.02244–0.02305) s. Whole processes are timed in the start-up section.
- **Peak memory** of the speed part's process: MATLAB 872.9 (859–887.3) MiB; msoaxon 101.3 (101.1–101.6) MiB (its main process, not its pool's workers; MiB, 2^20 bytes).

## A larger job, one core and all cores

The sweep of 100 delays (0 to 3.96 ms), both models, by the bisection; 3 rounds, taking turns, each side on one core and on all in an order that changes with the round. MATLAB's files are serial and unchanged: its two rows are the same files with MATLAB's computational threads set to one (`maxNumCompThreads(1)`) and to 4, of the machine's 4 processors. MATLAB's own choice on this machine, as in every other part, is 1. msoaxon uses a pool of processes on 4 cores, whose start-up is inside its time. Median over the rounds (range). The last column is MATLAB's one-thread time of the same round over the row's.

|  | time | MATLAB on one thread over this |
|---|---|---|
| MATLAB, one thread | 443.3 (441.8–445.8) s | 1 (1–1)× |
| MATLAB, 4 threads | 366 (364.9–369.8) s | 1.211 (1.206–1.211)× |
| msoaxon, one core | 5.984 (5.973–6.013) s | 73.97 (73.72–74.5)× |
| msoaxon, all cores | 2.837 (2.825–2.849) s | 156.2 (155.1–157.8)× |
| msoaxon's own search, one core | 11 (10.95–11) s | - |
| msoaxon's own search, all cores | 4.668 (4.644–4.764) s | - |

Every round of a side gave the same thresholds on one core and on all (a difference is a gap at the top). Delays at which MATLAB's and msoaxon's thresholds differ, and the largest difference [nS]: `multi` 0 of 100 (largest 0); `two` 2 of 100 (largest 3); `two`, msoaxon with TwoCpt.m's gKHT and tolerance, 0 of 100 (largest 0).

## Start-up and peak memory

Each command in a new process, 5 rounds, taking turns. MATLAB is started with `/home/runner/work/_actions/matlab-actions/run-command/6ae2bf9f18a9a17cac2dea4f3b7c57b15ab36fde/dist/bin/glnxa64/run-matlab-command`; the run is input 1 (1: EPSGpair 60, node 3) of the unchanged msoAxon.m. The memory is the largest resident size of the process or of a child it waited for, so a helper that MATLAB leaves running is not in it. Memory is in MiB (2^20 bytes); the sizes on disk further down are in MB (10^6 bytes). Median (range).

| command | wall time | peak memory |
|---|---|---|
| MATLAB: start and stop | 2.656 (2.549–2.724) s | 672.4 (671.6–672.7) MiB |
| MATLAB: start, one 45-compartment run, stop | 3.501 (3.364–3.58) s | 797.3 (796.6–799.2) MiB |
| Python: start and stop | 0.01046 (0.01026–0.01062) s | 14.55 (14.55–14.55) MiB |
| Python: start, `import msoaxon`, stop | 0.3391 (0.3328–0.3481) s | 81.3 (81.16–81.5) MiB |
| msoaxon: start, import, the same one run, stop | 0.3603 (0.3577–0.3718) s | 87.54 (87.43–87.76) MiB |

## Where MATLAB does as well or better

Speed: MATLAB was as fast as msoaxon or faster in 0 of the 20 timed rows above (a row counts if any round's ratio is 1 or less). The smallest ratio of any round in those rows is 16.13×, in '4: EPSG 60, node 3, two'. Those rows are the single runs and the sweeps of the speed section, in a process that is already running. The other timed comparisons: the larger job, smallest ratio of any round 73.72× (each side on one, and each on all); a new process to its first result, smallest ratio of any round 9.328×, the smallest on this page. MATLAB was the faster in 0 of these.

Accuracy: at each side's own tolerance MATLAB's error is the smaller or the same in 8 of the 16 rows of the accuracy table:

| input | model | MATLAB's error [mV] | msoaxon's [mV] |
|---|---|---|---|
| 1: EPSGpair 60 | multi | 1.521e-05 | 7.879e-05 |
| 2: EPSGpair 30 | multi | 3.903e-06 | 4.246e-05 |
| 3: EPSGpair 60 | multi | 3.971e-06 | 3.124e-05 |
| 4: EPSG 60 | multi | 3.045e-06 | 3.124e-05 |
| 5: EPSG 120 | multi | 1.329e-05 | 0.0002046 |
| 6: step 2000 | multi | 4.793e-06 | 1.907e-05 |
| 7: step 6000 | multi | 9.016e-06 | 0.0001242 |
| 8: ramp 6000 | multi | 3.096e-06 | 3.056e-05 |

## Size of the two projects

A code line is a line that is not blank and does not begin with the language's line-comment sign (`%`, `#`, `//`). So a line inside a block comment (`%{ ... %}`) or inside a docstring counts as code, and so do the unit tests written inside the Rust files; 'tests' is the Python files under `tests/` only. The 2020 code has 3 data files (`.mat`) and no tests; pytest collects 7449 tests of msoaxon.

|  | files | lines | code lines |
|---|---|---|---|
| the 2020 MATLAB files (`.m`) | 11 | 1691 | 1326 |
| msoaxon, Python package | 26 | 20597 | 17299 |
| msoaxon, Rust | 13 | 12818 | 10070 |
| msoaxon, tests | 153 | 47820 | 37972 |

On disk, on the machine of this run (10^6 bytes):

|  | size |
|---|---|
| MATLAB as installed for this run | 4478 MB |
| msoaxon's environment (every package, with the test tools and without the documentation tools) | 295 MB |
| the Python it runs on | 97 MB |

msoaxon's environment holds 24 packages; msoaxon itself requires: matplotlib>=3.9.0, msoaxon-core==2.0.0rc1, numpy>=2.0.0, scipy>=1.13.0, threadpoolctl>=3.1.0.

