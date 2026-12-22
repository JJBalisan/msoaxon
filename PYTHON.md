# Python port

This page's text moved to the documentation's pages in `docs/` (#324),
which the website shows. Each section below says where it went; its own
sections keep their names and their anchors there. 1.x's PYTHON.md is in
the 1.x releases ([v1.14.0](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/PYTHON.md)).

## The new API

In [docs/port.md](docs/port.md#the-new-api).

## Agreement contract

In [docs/rust.md](docs/rust.md#agreement-contract).

## Model descriptions

In [docs/models.md](docs/models.md#model-descriptions).

- [Shared channels and gates](docs/models.md#shared-channels-and-gates)
- [45-compartment model (`multi.mso_axon`, `msoAxon.m`)](docs/models.md#45-compartment-model-multimso_axon-msoaxonm)
- [Two-compartment model (`two.two_cpt`, `TwoCpt.m`)](docs/models.md#two-compartment-model-twotwo_cpt-twocptm)
- [Whole-cell h and KHT presets](docs/models.md#whole-cell-h-and-kht-presets)
- [Dendritic variant (`multi.with_dendrites`)](docs/models.md#dendritic-variant-multiwith_dendrites)
- [NeuroML export (`scripts/export_neuroml.py`)](docs/models.md#neuroml-export-scriptsexport_neuromlpy)
- [Stimuli](docs/models.md#stimuli)

## The Rust right-hand sides

In [docs/rust.md](docs/rust.md#the-rust-right-hand-sides).

- [The BDF integrator in Rust](docs/rust.md#the-bdf-integrator-in-rust)

## Port contract

In [docs/rust.md](docs/rust.md#port-contract).

## Validation

In [docs/validation.md](docs/validation.md#validation).

## Deliberate differences

In [docs/validation.md](docs/validation.md#deliberate-differences).

## Quirks kept on purpose

In [docs/validation.md](docs/validation.md#quirks-kept-on-purpose).

## Comparison with the literature

In [docs/literature.md](docs/literature.md#comparison-with-the-literature).

- [Lineage](docs/literature.md#lineage)
- [Coincidence window](docs/literature.md#coincidence-window)
- [Other benchmarks](docs/literature.md#other-benchmarks)
- [Missing relative to current models](docs/literature.md#missing-relative-to-current-models)
- [Somatic spike](docs/spike-and-resonance.md#somatic-spike)
- [Resonance](docs/spike-and-resonance.md#resonance)

## Event-list input

In [docs/events.md](docs/events.md#event-list-input).

- [Events from the searches and the protocols (#78)](docs/events.md#events-from-the-searches-and-the-protocols-78)
- [Inhibition: the IPSG and `dt_inh` (#77)](docs/events.md#inhibition-the-ipsg-and-dt_inh-77)
- [Jing et al. 2025's deprivation scenario (#85)](docs/events.md#jing-et-al-2025s-deprivation-scenario-85)
- [Provenance of the #77, #78 and #79 tables](docs/events.md#provenance-of-the-77-78-and-79-tables)
- [Provenance of the #84 row](docs/events.md#provenance-of-the-84-row)
- [Provenance of the #85 table](docs/events.md#provenance-of-the-85-table)

## Axon geometry

In [docs/geometry.md](docs/geometry.md#axon-geometry).

- [Sweeps of the axon geometry (#81)](docs/geometry.md#sweeps-of-the-axon-geometry-81)
- [Provenance of the #81 tables](docs/geometry.md#provenance-of-the-81-tables)

## Dendrites

In [docs/geometry.md](docs/geometry.md#dendrites).

- [Dendritic axial resistivity 200 Ω·cm](docs/geometry.md#dendritic-axial-resistivity-200-ωcm)
