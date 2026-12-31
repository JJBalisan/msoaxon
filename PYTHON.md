# Python port

This page's text moved to the documentation's pages in `docs/` (#324),
which the website shows. Each section below says where it went; its own
sections keep their names and their anchors there. 1.x's PYTHON.md is in
the 1.x releases ([v1.14.0](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/PYTHON.md)).

## The new API

In [docs/port.md](docs/port.md#the-new-api). The details of how inputs are
checked are in [docs/input-checks.md](docs/input-checks.md#how-inputs-are-checked).

## Agreement contract

In [docs/rust.md](docs/rust.md#agreement-contract).

## Model descriptions

In [docs/models.md](docs/models.md#model-descriptions).

- <a id="shared-channels-and-gates"></a>[Shared channels and gates](docs/models.md#shared-channels-and-gates)
- <a id="45-compartment-model-multimso_axon-msoaxonm"></a>[45-compartment model (`multi.mso_axon`, `msoAxon.m`)](docs/models.md#45-compartment-model-multimso_axon-msoaxonm)
- <a id="two-compartment-model-twotwo_cpt-twocptm"></a>[Two-compartment model (`two.two_cpt`, `TwoCpt.m`)](docs/models.md#two-compartment-model-twotwo_cpt-twocptm)
- <a id="whole-cell-h-and-kht-presets"></a>[Whole-cell h and KHT presets](docs/models.md#whole-cell-h-and-kht-presets)
- <a id="dendritic-variant-multiwith_dendrites"></a>[Dendritic variant (`multi.with_dendrites`)](docs/models.md#dendritic-variant-multiwith_dendrites)
- <a id="neuroml-export-scriptsexport_neuromlpy"></a>[NeuroML export (`scripts/export_neuroml.py`)](docs/models.md#neuroml-export-scriptsexport_neuromlpy)
- <a id="stimuli"></a>[Stimuli](docs/models.md#stimuli)

## The Rust right-hand sides

In [docs/rust.md](docs/rust.md#the-rust-right-hand-sides). How a release and
the website are published is in [docs/releasing.md](docs/releasing.md#releasing).

- <a id="the-bdf-integrator-in-rust"></a>[The BDF integrator in Rust](docs/rust.md#the-bdf-integrator-in-rust)

## Port contract

In [docs/rust.md](docs/rust.md#port-contract).

## Validation

In [docs/validation.md](docs/validation.md#validation). The comparison
with the original MATLAB code, run for run on one machine, is in
[docs/compare-matlab.md](docs/compare-matlab.md).

## Deliberate differences

In [docs/validation.md](docs/validation.md#deliberate-differences).

## Quirks kept on purpose

In [docs/validation.md](docs/validation.md#quirks-kept-on-purpose).

## Comparison with the literature

In [docs/literature.md](docs/literature.md#comparison-with-the-literature).

- <a id="lineage"></a>[Lineage](docs/literature.md#lineage)
- <a id="coincidence-window"></a>[Coincidence window](docs/literature.md#coincidence-window)
  - <a id="spike-criterion"></a>[Spike criterion](docs/spike-criterion.md#spike-criterion)
- <a id="other-benchmarks"></a>[Other benchmarks](docs/literature.md#other-benchmarks)
- <a id="missing-relative-to-current-models"></a>[Missing relative to current models](docs/literature.md#missing-relative-to-current-models)
- <a id="somatic-spike"></a>[Somatic spike](docs/spike-and-resonance.md#somatic-spike)
- <a id="resonance"></a>[Resonance](docs/spike-and-resonance.md#resonance)

## Event-list input

In [docs/events.md](docs/events.md#event-list-input).

- <a id="events-from-the-searches-and-the-protocols-78"></a>[Events from the searches and the protocols (#78)](docs/events.md#events-from-the-searches-and-the-protocols)
- <a id="inhibition-the-ipsg-and-dt_inh-77"></a>[Inhibition: the IPSG and `dt_inh` (#77)](docs/events.md#inhibition-the-ipsg-and-dt_inh)
- <a id="jing-et-al-2025s-deprivation-scenario-85"></a>[Jing et al. 2025's deprivation scenario (#85)](docs/events.md#jing-et-al-2025s-deprivation-scenario)
- <a id="provenance-of-the-77-78-and-79-tables"></a>[Provenance of the #77, #78 and #79 tables](docs/provenance.md#provenance-of-the-inhibition-event-and-spike-tables)
- <a id="provenance-of-the-84-row"></a>[Provenance of the #84 row](docs/provenance.md#provenance-of-the-coupling-sweep)
- <a id="provenance-of-the-85-table"></a>[Provenance of the #85 table](docs/provenance.md#provenance-of-the-deprivation-table)

## Axon geometry

In [docs/geometry.md](docs/geometry.md#axon-geometry).

- <a id="sweeps-of-the-axon-geometry-81"></a>[Sweeps of the axon geometry (#81)](docs/geometry.md#sweeps-of-the-axon-geometry)
  - <a id="lehnert-et-als-ranges"></a>[Lehnert et al.'s ranges](docs/geometry.md#lehnert-et-als-ranges)
  - <a id="ld-60-against-120"></a>[L/d 60 against 120](docs/geometry.md#ld-60-against-120)
  - <a id="the-goethals-brette-slope"></a>[The Goethals-Brette slope](docs/geometry.md#the-goethals-brette-slope)
  - <a id="myelin-capacitance"></a>[Myelin capacitance](docs/geometry.md#myelin-capacitance)
- <a id="provenance-of-the-81-tables"></a>[Provenance of the #81 tables](docs/provenance.md#provenance-of-the-geometry-tables)

## Dendrites

In [docs/geometry.md](docs/geometry.md#dendrites).

- <a id="dendritic-axial-resistivity-200-ωcm"></a>[Dendritic axial resistivity 200 Ω·cm](docs/geometry.md#dendritic-axial-resistivity-200-ωcm)
