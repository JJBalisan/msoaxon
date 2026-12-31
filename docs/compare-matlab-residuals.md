# What remains between the tight runs: run 51400476439

This page looks at what still differs when both codes run at a tight tolerance and the two-compartment model has the `gKHT` of `TwoCpt.m`. The first table puts MATLAB's treatment of resting KHT back into msoaxon's two-compartment model. The second runs the synaptic noise input at tighter solver tolerances. For what the results mean, see [msoaxon against the original MATLAB code](compare-matlab.md#every-difference-and-its-cause).

Written by `scripts/compare_matlab/residuals.py` from MATLAB's tight runs in the files of run 51400476439 of the `compare-matlab` workflow. msoaxon's runs on this page were made again for it, on another machine than the run's: msoaxon 2.0.0rc1, Python 3.13.18, numpy 2.5.3, Windows AMD64, on 2026-12-23. On another processor the last digits may change. A run is read between its points by splines, as on the run's page.

## The two-compartment model with TwoCpt.m's gKHT

Largest difference [mV] from MATLAB's tight run, soma or axon, of msoaxon's two-compartment model with TwoCpt.m's gKHT (0.01143 nS) at a tolerance of 1e-11. As shipped, two.py subtracts KHT's current at rest and takes its resting conductance off the leak; TwoCptODE.m does neither. In the last column TwoCptODE.m's way is put back, in memory.

| run | msoaxon as shipped | with TwoCptODE.m's resting KHT |
|---|---|---|
| rest | 6.782e-07 | 5.424e-10 |
| 1: EPSGpair 60, node 3 | 1.845e-06 | 8.2e-08 |
| 2: EPSGpair 30, node 3 | 6.782e-07 | 9.792e-09 |
| 3: EPSGpair 60, node 5 | 6.775e-07 | 1.397e-08 |
| 4: EPSG 60, node 3 | 6.782e-07 | 1.023e-07 |
| 5: EPSG 120, node 3 | 1.747e-06 | 1.175e-07 |
| 6: step 2000, node 3 | 6.782e-07 | 1.501e-08 |
| 7: step 6000, node 3 | 2.253e-06 | 2.825e-08 |
| 8: ramp 6000, node 3 | 6.782e-07 | 2.075e-08 |

The soma's voltage at the end of the rest run minus at its start: MATLAB's tight run -3.26094e-07 mV; msoaxon as shipped 0 mV; msoaxon with TwoCptODE.m's resting KHT -3.26094e-07 mV.

## Synaptic at tighter tolerances

The Synaptic run on MATLAB's saved noise trace. MATLAB's tight run is at 1e-11 throughout (the artifact has no tighter one); msoaxon runs at that tolerance and at two tighter ones. The second row of each model is msoaxon's own change from its tightest run: its solver's error at that tolerance.

| model | largest difference [mV] | msoaxon at 1e-11 | msoaxon at 1e-12 | msoaxon at 1e-13 |
|---|---|---|---|---|
| 45 compartments | from MATLAB's tight run | 3.198e-05 | 2.637e-06 | 6.457e-07 |
| 45 compartments | from msoaxon at 1e-13 | 3.263e-05 | 3.283e-06 | 0 |
| two compartments, TwoCpt.m's gKHT | from MATLAB's tight run | 1.604e-05 | 1.033e-05 | 9.886e-06 |
| two compartments, TwoCpt.m's gKHT | from msoaxon at 1e-13 | 6.18e-06 | 4.441e-07 | 0 |
| two compartments, TwoCpt.m's gKHT and TwoCptODE.m's resting KHT | from MATLAB's tight run | 5.037e-06 | 5.522e-07 | 1.106e-06 |
| two compartments, TwoCpt.m's gKHT and TwoCptODE.m's resting KHT | from msoaxon at 1e-13 | 6.142e-06 | 5.539e-07 | 0 |

This machine against the run's: msoaxon's runs at 1e-11 made here differ from msoaxon's own runs in the run's files, made on its machine, by 2.809e-06 mV (45 compartments) and 6.907e-07 mV (two compartments, TwoCpt.m's gKHT).

