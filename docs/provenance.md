# Provenance of the published tables

Each published table was made by one run of a script. This page records the
command, the date, the machine and the commit of each run, so that you can
make the table again and see which code gave it.

Where the values of the models' parameters come from is on another page:
[The models](models.md) gives a source for every parameter.

| Table | On the page |
|---|---|
| Inhibition (`dt_inh`), the four event protocols, Na availability | [Events](events.md), [Somatic spike and resonance](spike-and-resonance.md#somatic-spike) |
| Coupling sweep | [Comparison with the literature](literature.md#lineage) |
| Deprivation | [Events](events.md#jing-et-al-2025s-deprivation-scenario) |
| Axon geometry | [Axon geometry and dendrites](geometry.md#sweeps-of-the-axon-geometry) |

<a id="provenance-of-the-77-78-and-79-tables"></a>

## Provenance of the inhibition, event and spike tables

`uv run scripts/publish_tables.py --out-dir figures/tables` reruns all three
and writes
`figures/tables/provenance.json` (not tracked: `figures/` is ignored, so the
record is copied here). It exits with 1 if a script fails. All three ran on 30
Nov 2026, from a clean tree, on 4 vCPUs:

| Table | Script | Wall time |
|---|---|---|
| 2 × 2 | `scripts/na_availability.py` | 3.5 s |
| `dt_inh` | `scripts/inhibition_window.py` | 18.8 s |
| four protocols | `scripts/event_protocols.py` | 37.9 s |

Commit `454cecd`, tree
`758d820837a66158765f3b417930d928c90e439b`. That is main `1522ff8` plus the
somatic Na setting, which changes no default, and the driver; nothing else in the
models differs. A squash merge orphans the commit; the tree hash still
names these exact files (`git rev-parse HEAD^{tree}`), and later commits on
the branch change only documentation. An earlier run on the branch's first commit (`46ae9b0`)
printed the same tables, digit for digit.

<a id="provenance-of-the-84-row"></a>

## Provenance of the coupling sweep

`uv run scripts/publish_tables.py --only coupling_plane_ref --out-dir
figures/tables` ran on 6 Dec 2026 from a clean tree, on 4 vCPUs,
in 2.1 s: commit `a241210`, tree `286da3ee417a46448d3f45769f2b93b724269d58`.

Rerun after `calibrate_gna2` began sampling its bracket for
the first crossing (`samples=`, 6 Dec): every published cell, node 3's
point, the 45-compartment placement and the end thresholds of the two
"none" points are identical; unrounded, g_Na^ref and the window move by at
most 1.6e-5 and 1.9e-5 relative, inside the 1e-4 tolerance.

Rerun on 7 Dec after `calibrate_gna2` began refusing a low
end already at or below the target (a rising crossing) and guessing below a
ceiling under 50 nS: the row's text and JSON are identical to the 6 Dec
rerun's, every published cell included: no point's low end (1 nS) is at
or below the 26.70 nS target, and every ceiling is 106.8 nS, so the guess
stays 50 nS.

Rerun on 7 Dec after `calibrate_gna2` began refusing a
threshold that misses the target by more than `rel_tol` (a jump, not a
root): the row's text and JSON are identical to the run before it, every
published cell included; every point's threshold is within 1.6e-5 of the
26.70 nS target, under the 1e-4 tolerance, and the two "none" points are
refused as before, between samples.

<a id="provenance-of-the-85-table"></a>

## Provenance of the deprivation table

`uv run scripts/publish_tables.py --only jing_deprivation --out-dir
figures/tables` ran on 6 Dec 2026 from a clean tree, on 4 vCPUs,
in 0.9 s: commit `c9e4772`, tree `ceeba2d9173805356d943fa1a8dc9636ee16ef2e`.

<a id="provenance-of-the-81-tables"></a>

## Provenance of the geometry tables

`uv run scripts/publish_tables.py --only axon_geometry --out-dir figures/tables -- --workers 3`
ran on 17 Dec 2026 from a clean tree, on Windows with 3 workers,
in 55.6 s: commit `f4d8900` on the branch
`docs/issue-81-geometry-rows`, tree `5b4113f6605b058e9005676fc090340701ce84f6`.
Two more runs, with `-- --workers 3 --rows lehnert ld --lead 0.5` and the same
with `--lead 0.7`, gave the table of margins. No run had to be repeated at a finer tolerance.

The counts by seed, the comparison of the two detectors spike by spike and the
changes when a choice is varied come from the script's functions on the same runs,
not from its output.
