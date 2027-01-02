"""Every read of a field of an input object, and why it is safe (#431).

The rule of #431 for objects that hold numbers (an Event, an Inhibition,
a source, a SynParams, a Relative, a Spike, a cell), since the eleventh
review of #465:

- An object of msoaxon's own class, the class itself, is read ONCE by a
  function that computes with it: each field into a local, the locals
  checked as plain, and the computing done with the locals (thirteenth
  review of #465: what is read a second time may have been changed in
  between, by a property of another object in the same list or by a
  source that a search calls). There are two ways. A few small readers
  (synaptic._event_read, _inhibition_read, coincidence._fraction, the
  call of a PairSource) read each field exactly once: reason ONCE, and
  this test counts the reads. Or the function reads msoaxon's own copy,
  made once where the object came in (_checks.own_copy: a SynParams in
  _common.own_syn, a PairSource in coincidence._source, a cell in
  models._own_cell), which the caller cannot reach.
- An object of a class of the caller's own, derived from one of these or
  only like one, is outside what 2.0 promises. No check reads it, and
  each function reads it where 1.x read it and as often
  (tests/field_read_counts.py holds every such call against `main`).

This test keeps the first from being a claim, and shows where the second
applies. It finds, in the package's source, every place where an
attribute with the name of such a field is read, and compares what it
finds with the table below, function by function. Each entry says why
the reads in that function are safe. A new read, in a new function or an
old one, fails this test until it is put in the table with its reason.
Reads by name through `_checks.fields_read` are the check of an object
of msoaxon's own class and need no entry.

The fields of a multi.Membrane and of a multi.Morphology are in FIELDS
too (#487). A public function reads an object of one of these two
classes itself once, into msoaxon's own checked copy
(multi._read_once), and the functions below it read the copy (reason
BUNDLE). The scan knows names, not objects: it cannot tell a copy from
the caller's object, so that each of these functions is given the copy
is what tests/test_membrane_morphology_fields.py and the table of
tests/bundle_values.py hold.
"""

import ast
import collections
import pathlib

import msoaxon

# the fields of Event, Inhibition, PairSource, Fixed, SynParams, Relative,
# Spike, Multi and Two
FIELDS = {
    *("t", "node", "g", "tau", "e_rev", "dt"),
    *("start", "node2", "pre", "inh", "events", "fraction"),
    *("t_end", "syn_freq", "gE", "VsynE", "random_in", "diff"),
    *("sine_freq", "epsg_tau"),
    *("compartment", "time", "times"),
    *("v0", "model_type", "morph", "membrane", "tol", "params"),
    # and of Membrane and Morphology (#487)
    *(
        "cap",
        "chain",
        "child",
        "fits",
        "g_ax",
        "g_h",
        "g_kht",
        "g_klt",
        "g_lk",
        "g_m",
        "g_na",
        "ih_rate",
        "ih_vhalf",
        "jac",
        "key",
        "labels",
        "lateral",
        "medial",
        "n",
        "na_act_k",
        "na_act_vhalf",
        "na_vhalf",
        "parent",
        "rate",
        "reversals",
        "sa",
        "settings",
        "v_rest",
        "vlk",
        "y0_gates",
    ),
}

ONCE = (
    "an object of msoaxon's own class (the caller asks type() first, or "
    "this is its own method): each field is read exactly once in this "
    "function, into a local, checked there, and computed with as read. "
    "Counted by test_what_is_read_once_is_read_once. Reads of an object "
    "of a class of the caller's that it holds are as in 1.x"
)
CELL = (
    "a cell: of a Multi or a Two itself, msoaxon's own copy, made once by "
    "models._own_cell; a cell of a class of the caller's is read as in 1.x"
)
OWN_SYN = (
    "the run's syn. Of a SynParams itself, msoaxon's own copy, made once "
    "by _common.own_syn or synaptic._own_copy and checked as a copy; or "
    "one that msoaxon made (event_syn, sweep_setting). A syn of a class of "
    "the caller's is read as in 1.x"
)
AS_1X = (
    "an object of a class of the caller's, in the branch that is 1.x's "
    "code statement for statement. An object of msoaxon's own class is "
    "not read in this function: its reader (ONCE) is called for it"
)
OWN_EVENTS = "events that msoaxon made itself (fibre_events, _train)"
OWN_SOURCE = (
    "a PairSource of the class itself (the functions that read these "
    "fields ask type(source) first): msoaxon's own copy, made once by "
    "coincidence._source (its Inhibition too, if of the class itself) and "
    "checked as a copy, or one that msoaxon made. Its Inhibition, if of a "
    "class of the caller's, is read as in 1.x"
)
REFERENCE = "msoaxon's own _Reference, made of checked numbers"
STIMULUS = "msoaxon's own Stimulus, made by _common.stimulus of the run's syn"
RESOLVED = "msoaxon's own _Resolved: the cell as read once by models._resolve"
OWN_SPIKES = "spikes that spike_sites made in the same call"
SELF_CHECK = (
    "the class's own check: it computes nothing. What it passes is read "
    "again, once, where it is used"
)
TEXT = "for the text of a message, or the names of keywords, only"
BUNDLE = (
    "a Membrane or a Morphology. One of the class itself is msoaxon's own "
    "copy, made once by multi._read_once in the public function that was "
    "entered and checked as a copy (#487), or a membrane that msoaxon made "
    "itself of the copy (mso_axon's default one, a cell's). One of a class "
    "of the caller's is read as in 1.x"
)
MADE = (
    "what msoaxon made itself: the densities that membrane() computed of "
    "a checked morphology, the membrane that it has just built of them, "
    "LUMPED, a module's own parameters"
)
IS_NONE = (
    "asks only whether a field is None (Membrane.blocks, a property of "
    "any object of the class): no value of it is computed with"
)
OTHER = "no input object: a module, a NumPy function, a range, a result"

READS = {
    "_card.py::<module>": (OTHER, ["pathlib.Path(__file__).parent"]),
    "_checks.py::_safely_shown": (OTHER, ["value.start"]),
    "_checks.py::check_increasing": (OTHER, ["np.diff"]),
    "_common.py::<module>": (OTHER, ["synaptic.SynParams.t_end"]),
    "_common.py::_stops": (
        STIMULUS,
        ["s.epsg_tau", "s.events", "s.start", "s.t_end"],
    ),
    "_common.py::_timing_quirk": (OWN_SYN, ["syn.epsg_tau", "syn.sine_freq"]),
    "_common.py::check_stimulus": (OWN_SYN, ["syn.epsg_tau"]),
    "_common.py::input_error": (OWN_SYN, ["syn.gE"]),
    "_common.py::own_syn": (OWN_SYN, ["syn.events"]),
    "_common.py::stimulus": (
        OWN_SYN,
        [
            "syn.VsynE",
            "syn.diff",
            "syn.epsg_tau",
            "syn.events",
            "syn.sine_freq",
        ],
    ),
    "_common.py::warn_short_input": (OWN_SYN, ["syn.t_end"]),
    "_dispatch.py::Stretch.of": (AS_1X, ["e.g", "e.t"]),
    "_dispatch.py::Stretch._inert_1x": (
        AS_1X,
        ["e.e_rev", "e.node", "e.t", "e.tau"],
    ),
    "_dispatch.py::_warn_if_proximal_ais": (
        BUNDLE,
        ["mem.morph", "shape.labels"],
    ),
    "_dispatch.py::_node": (ONCE, ["cell.node"]),
    "_dispatch.py::response": (OWN_SYN, ["syn.events"]),
    "_fast.py::_build": (
        STIMULUS,
        [
            "mem.cap",
            "mem.fits",
            "mem.g_h",
            "mem.g_kht",
            "mem.g_klt",
            "mem.g_lk",
            "mem.g_m",
            "mem.g_na",
            "mem.ih_rate",
            "mem.na_vhalf",
            "mem.vlk",
            "morph.child",
            "morph.g_ax",
            "morph.parent",
            "morph.sa",
        ],
    ),
    "_fast.py::stimulus": (
        STIMULUS,
        ["s.VsynE", "s.diff", "s.epsg_tau", "s.events", "s.start"],
    ),
    "_general_cell.py::Cell.__post_init__": (
        SELF_CHECK,
        ["self.node", "self.tol"],
    ),
    "_cell.py::Cell.__post_init__": (
        SELF_CHECK,
        ["self.node", "self.tol", "self.v0"],
    ),
    "_cell.py::_built": (
        CELL,
        ["cell.v0"],
    ),
    "_cell.py::_shaped": (
        CELL,
        ["cell.node"],
    ),
    "_cell.py::_channels": (
        CELL,
        ["cell.node", "cell.v0"],
    ),
    "_general_cell.py::_CellKind.resolve": (
        CELL,
        ["cell.node", "cell.tol"],
    ),
    "_general_cell.py::_GeneralKind.resolve": (
        CELL,
        ["cell.node", "cell.tol"],
    ),
    "_general_cell.py::run_cell": (
        OWN_SYN,
        ["s.events", "s.start", "syn.events"],
    ),
    # compare's question "has it sodium": of what models._resolve made
    "comparison.py::_dense": (BUNDLE, ["morph.g_na"]),
    "comparison.py::_drives": (BUNDLE, ["kw['mem'].morph"]),
    "_fast.py::_build_two": (
        STIMULUS,
        ["s.VsynE", "s.diff", "s.epsg_tau", "s.events", "s.start", "s.t_end"],
    ),
    "_fast.py::_set_fits": (BUNDLE, ["cell.fits", "cell.ih_vhalf"]),
    "_fast.py::_gating": (
        BUNDLE,
        [
            "mem.fits",
            "mem.ih_rate",
            "mem.na_act_k",
            "mem.na_act_vhalf",
            "mem.rate",
        ],
    ),
    "_parallel.py::worker_init": (
        OTHER,  # the watcher's Thread.start method
        ["threading.Thread(target=_exit_with_parent, daemon=True).start"],
    ),
    "chains.py::Link.__post_init__": (ONCE, ["self.e_rev", "self.tau"]),
    "chains.py::_link_events": (ONCE, ["link.e_rev", "link.tau"]),
    "coincidence.py::Relative.__post_init__": (SELF_CHECK, ["self.fraction"]),
    "coincidence.py::_Largest.run": (OWN_SYN, ["e.g", "syn.events"]),
    "coincidence.py::_check_elsewhere": (
        BUNDLE,
        ["morph.lateral", "morph.medial", "morph.n"],
    ),
    "coincidence.py::_first_event": (OWN_SYN, ["syn.events"]),
    "coincidence.py::_silenced": (OWN_SYN, ["syn.events"]),
    "coincidence.py::_peaks": (OTHER, ["np.diff"]),
    "coincidence.py::_compartments": (OTHER, ["np.diff"]),
    "coincidence.py::_as_floats": (
        OWN_SOURCE,
        [
            "inh.dt",
            "inh.e_rev",
            "inh.g",
            "inh.node",
            "inh.tau",
            "source.inh",
            "source.pre",
            "source.start",
        ],
    ),
    "coincidence.py::_best_delay": (OWN_SOURCE, ["source.inh", "source.pre"]),
    "coincidence.py::_check_in_run": (OWN_SOURCE, ["source.inh"]),
    "coincidence.py::_driving": (
        OWN_SOURCE,
        ["inh.g", "source.inh", "source.pre"],
    ),
    "coincidence.py::_fired_by": (
        TEXT,
        ["source.inh", "source.inh.dt", "source.inh.g", "source.pre"],
    ),
    "coincidence.py::_fires_alone": (TEXT, ["criterion.fraction"]),
    "coincidence.py::_has_sodium": (BUNDLE, ["held.g_na"]),
    "coincidence.py::_height_key": (OTHER, ["_watch.key"]),
    "coincidence.py::_held": (
        OWN_SOURCE,
        ["inh.tau", "source.inh", "source.pre", "source.tau"],
    ),
    "coincidence.py::_reference": (
        OWN_SOURCE,
        [
            "pair.inh",
            "pair.pre",
            "source.events",
            "source.node",
            "source.node2",
            "source.tau",
        ],
    ),
    "coincidence.py::_reference_threshold": (
        REFERENCE,
        ["ref.node", "ref.node2", "ref.tau"],
    ),
    "coincidence.py::_events_pair": (
        AS_1X,
        ["e.e_rev", "e.g", "e.node", "e.tau"],
    ),
    "coincidence.py::_jittered": (AS_1X, ["e.e_rev", "e.t"]),
    "coincidence.py::_probability_events": (AS_1X, ["e.t"]),
    "coincidence.py::_resolve_criterion": (
        AS_1X,
        ["criterion.fraction", "ref.node", "ref.node2", "ref.tau"],
    ),
    "coincidence.py::_respond": (OWN_SYN, ["syn.events"]),
    "coincidence.py::_source": (
        OWN_SOURCE,
        ["inh.node", "inh.tau", "source.inh"],
    ),
    "coincidence.py::_source_height": (
        OWN_SOURCE,
        ["source.node", "source.tau"],
    ),
    "coincidence.py::_source_height.key": (OWN_SOURCE, ["source.tau"]),
    "coincidence.py::_source_key": (
        OWN_SOURCE,
        [
            "inh.dt",
            "inh.e_rev",
            "inh.g",
            "inh.node",
            "inh.tau",
            "source.inh",
            "source.node",
            "source.node2",
            "source.pre",
            "source.start",
            "source.tau",
        ],
    ),
    "coincidence.py::_threshold": (OTHER, ["_bisect.start"]),
    "constants.py::<module>": (OTHER, ["pathlib.Path(__file__).parent"]),
    "initiation.py::Fractions.distal": (OTHER, ["self.node2"]),
    # the cell's connections, for the order along the axon (#666): of
    # msoaxon's copy only, a class of the caller's is not asked
    "initiation.py::_along": (BUNDLE, ["morph.labels", "morph.n"]),
    "initiation.py::_by_numbers": (BUNDLE, ["morph.chain"]),
    "initiation.py::_rank": (BUNDLE, ["morph.labels", "morph.n"]),
    "initiation.py::_towards_soma": (
        BUNDLE,
        ["morph.child", "morph.n", "morph.parent"],
    ),
    "initiation.py::_ais_led": (
        OWN_SPIKES,
        ["s.compartment", "s.times", "wide.compartment", "wide.times"],
    ),
    "initiation.py::_at_start": (
        OWN_SPIKES,
        ["morph.labels", "s.compartment", "s.time", "s.times"],
    ),
    "initiation.py::_check_columns": (BUNDLE, ["morph.labels", "morph.n"]),
    "initiation.py::_doubts": (OWN_SPIKES, ["s.compartment", "w.compartment"]),
    "initiation.py::_risen": (OTHER, ["np.diff"]),
    "initiation.py::_sites": (BUNDLE, ["morph.labels"]),
    "initiation.py::_travelled_from": (
        OWN_SPIKES,
        ["s.compartment", "s.times", "wide.times"],
    ),
    "initiation.py::_window_starts": (
        OWN_SPIKES,
        ["np.diff", "s.time", "s.times"],
    ),
    "initiation.py::initiation_fractions": (BUNDLE, ["mem.morph"]),
    # and, once, the number of compartments of msoaxon's copy of the
    # morphology, against each Spike's times (#648)
    "initiation.py::site_fractions": (
        ONCE,
        ["morph.n", "s.compartment", "s.time", "s.times"],
    ),
    "initiation.py::spike_sites": (BUNDLE, ["morph.labels", "morph.n"]),
    "measure.py::train_resistance": (RESOLVED, ["cell.node", "cell.v0"]),
    "models.py::<module>": (OTHER, ["multi.membrane"]),
    "models.py::Multi.__post_init__": (
        SELF_CHECK,
        ["self.membrane", "self.morph", "self.node", "self.tol", "self.v0"],
    ),
    "models.py::Two.__post_init__": (
        SELF_CHECK,
        ["self.node", "self.params", "self.tol", "self.v0"],
    ),
    "models.py::_check_calibrated": (RESOLVED, ["cell.node"]),
    # of a Morphology itself, as a cell is made: its compartment count and
    # dendrite numbers, for its last node (#438, #606); the use reads its
    # own copy
    "models.py::_last_node": (
        SELF_CHECK,
        ["shape.lateral", "shape.medial", "shape.n"],
    ),
    "models.py::_membrane": (OTHER, ["_watch.key"]),
    # _resolve's reads, which each kind of cell now makes for itself (#619):
    # of the copy that _resolve hands it, as before
    "models.py::_MultiKind.described": (
        TEXT,
        ["cell.membrane", "cell.morph", "mem.settings"],
    ),
    "models.py::_TwoKind.described": (TEXT, ["cell.params"]),
    "models.py::_MultiKind.event_nodes": (BUNDLE, ["morph.n"]),
    "models.py::_MultiKind.owned": (TEXT, ["cell.membrane", "cell.morph"]),
    "models.py::_TwoKind.owned": (TEXT, ["cell.params"]),
    "models.py::_MultiKind.resolve": (
        CELL,
        [
            "_watch.key",
            "cell.membrane",
            "cell.model_type",
            "cell.morph",
            "cell.node",
            "cell.tol",
            "cell.v0",
            "kw['mem'].morph",
            "mem.morph",
        ],
    ),
    "models.py::_TwoKind.resolve": (
        CELL,
        [
            "cell.model_type",
            "cell.node",
            "cell.params",
            "cell.tol",
            "cell.v0",
        ],
    ),
    # of a Multi or a Two itself, as it is made (#438)
    "models.py::_runnable": (
        SELF_CHECK,
        ["cell.model_type", "cell.morph", "cell.node", "cell.tol"],
    ),
    "multi.py::_densities": (
        BUNDLE,
        [
            "morph.cap",
            "morph.g_h",
            "morph.g_kht",
            "morph.g_klt",
            "morph.g_lk",
            "morph.g_na",
            "morph.labels",
            "morph.n",
        ],
    ),
    "multi.py::_contents": (BUNDLE, ["bundle.labels"]),
    # msoaxon's copy; one of a class of the caller's, as in 1.x (#648)
    "multi.py::_has_dendrites": (BUNDLE, ["morph.lateral"]),
    # msoaxon's copy, as compartments() read it once (#609)
    "multi.py::_dendrite_places": (
        BUNDLE,
        ["morph.lateral", "morph.medial", "morph.n"],
    ),
    "multi.py::Membrane.blocks": (IS_NONE, ["self.fits", "self.g_m"]),
    "multi.py::_evolving": (
        BUNDLE,
        ["mem.fits", "mem.g_m", "mem.morph", "mem.morph.n"],
    ),
    "multi.py::_first_input": (STIMULUS, ["s.events"]),
    "multi.py::_in_order": (OTHER, ["np.diff"]),
    "multi.py::_instability": (
        BUNDLE,
        ["mem.morph", "mem.morph.labels", "mem.morph.n", "mem.v0"],
    ),
    "multi.py::moves_klt": (BUNDLE, ["mem.settings"]),
    "multi.py::_warns.wrapper": (MADE, ["mem.y0_gates"]),
    "multi.py::_morphology": (BUNDLE, ["mem.morph"]),
    "multi.py::_membrane_for": (BUNDLE, ["mem.morph"]),
    "multi.py::membrane": (
        BUNDLE,
        ["d.g_lk", "d.g_m", "morph.labels", "morph.n"],
    ),
    "multi.py::jac_sparsity": (
        BUNDLE,
        ["morph.child", "morph.jac", "morph.n", "morph.parent"],
    ),
    "multi.py::initial_state": (
        BUNDLE,
        ["mem.fits", "mem.g_m", "mem.v_rest", "mem.y0_gates", "morph.n"],
    ),
    "multi.py::check_built_now": (BUNDLE, ["_read_once(mem).reversals"]),
    "multi.py::_warn_not_at_rest": (BUNDLE, ["mem.settings"]),
    "multi.py::_unstable_rest": (
        BUNDLE,
        ["_watch.key", "mem.settings", "mem.y0_gates"],
    ),
    "multi.py::_solve_rest.unpack": (MADE, ["d.g_m"]),
    "multi.py::_solve_rest.residual": (BUNDLE, ["morph.n"]),
    "multi.py::_solve_rest": (BUNDLE, ["mem.vlk", "morph.n"]),
    "multi.py::_klt_to_leak": (MADE, ["d.g_klt", "d.g_lk"]),
    "multi.py::_ionic": (
        MADE,
        ["d.g_h", "d.g_kht", "d.g_klt", "d.g_m", "d.g_na"],
    ),
    "multi.py::mso_axon": (
        OWN_SYN,
        [
            "morph.labels",
            "morph.lateral",
            "morph.medial",
            "morph.n",
            "morph.sa",
            "s.events",
            "s.start",
            "syn.events",
        ],
    ),
    "multi.py::rest_jacobian": (BUNDLE, ["mem.morph", "mem.v0"]),
    "multi.py::starts_at_rest": (
        BUNDLE,
        ["mem.v0", "mem.v_rest", "mem.y0_gates"],
    ),
    "plotting.py::version.ask": (OTHER, ["pathlib.Path(__file__).parent"]),
    "multi.py::with_dendrites": (MADE, ["LUMPED.labels"]),
    "multi.py::with_axon": (MADE, ["LUMPED.jac", "LUMPED.labels"]),
    "resonance.py::_threshold": (OTHER, ["_bisect.start"]),
    "resonance.py::epsg_train_threshold_conductance": (
        OWN_EVENTS,
        ["events[-1].t"],
    ),
    "somatic.py::_response": (OWN_SYN, ["syn.events"]),
    "somatic.py::_rest": (RESOLVED, ["cell.v0"]),
    "somatic.py::_run_args": (OWN_SYN, ["syn.events"]),
    "_solve.py::start_up_spike": (OTHER, ["np.diff"]),
    "somatic.py::_sharpest": (OTHER, ["np.diff"]),
    "somatic.py::_shown": (TEXT, ["value.fraction"]),
    "somatic.py::ap_amplitude": (RESOLVED, ["cell.node", "cell.v0", "np.diff"]),
    "somatic.py::rheobase_current": (OTHER, ["_bisect.start"]),
    "synaptic.py::Event.__post_init__": (
        SELF_CHECK,
        ["self.e_rev", "self.g", "self.node", "self.t", "self.tau"],
    ),
    "synaptic.py::Fixed.__call__": (AS_1X, ["e.g", "self.events"]),
    "synaptic.py::PairSource.__call__": (
        ONCE,
        [
            "inh.dt",
            "inh.e_rev",
            "inh.g",
            "inh.node",
            "inh.tau",
            "self.inh",
            "self.node",
            "self.node2",
            "self.pre",
            "self.start",
            "self.tau",
        ],
    ),
    "synaptic.py::_pair_events": (
        AS_1X,
        [
            "i.dt",
            "i.e_rev",
            "i.g",
            "i.node",
            "i.tau",
            "self.inh",
            "self.node",
            "self.node2",
            "self.pre",
            "self.start",
            "self.tau",
        ],
    ),
    "synaptic.py::SynParams.__post_init__": (OWN_SYN, ["self.epsg_tau"]),
    "synaptic.py::Fixed.__post_init__": (SELF_CHECK, ["self.events"]),
    "synaptic.py::_event_read": (
        ONCE,
        ["e.e_rev", "e.g", "e.node", "e.t", "e.tau"],
    ),
    "synaptic.py::_inhibition_read": (
        ONCE,
        ["inh.dt", "inh.e_rev", "inh.g", "inh.node", "inh.tau"],
    ),
    "synaptic.py::_synaptic_1x": (AS_1X, ["syn.random_in"]),
    "synaptic.py::SynParams.only_plain": (
        OWN_SYN,
        [
            "self.events",
            "self.VsynE",
            "self.diff",
            "self.epsg_tau",
            "self.sine_freq",
            "self.syn_freq",
            "self.gE",
            "self.random_in",
            "self.t_end",
        ],
    ),
    "synaptic.py::bilateral_events": (OWN_EVENTS, ["e.t"]),
    "synaptic.py::check_events": (
        AS_1X,
        ["e.e_rev", "e.g", "e.node", "e.t", "e.tau"],
    ),
    "synaptic.py::event_arrays": (
        AS_1X,
        ["e.e_rev", "e.g", "e.node", "e.t", "e.tau"],
    ),
    "synaptic.py::synaptic": (ONCE, ["syn.random_in"]),
    "threshold.py::sweep_setting": (OWN_SYN, ["syn.sine_freq"]),
    "threshold.py::sweep_x": (OWN_SYN, ["syn.sine_freq"]),
    "two.py::_warn_if_unstable": (OTHER, ["_watch.key"]),
    "two.py::applied_current": (
        STIMULUS,
        ["s.VsynE", "s.diff", "s.epsg_tau", "s.start", "s.t_end"],
    ),
    "two.py::initial_state": (MADE, ["P.ih_vhalf"]),
    "two.py::two_cpt": (OWN_SYN, ["s.events", "s.start", "syn.events"]),
}


def found():
    """Every read of a field's name, by file and function, with its count."""
    out = {}
    for path in sorted(pathlib.Path(msoaxon.__file__).parent.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))

        def visit(node, inside, name=path.name):
            for child in ast.iter_child_nodes(node):
                here = inside
                if isinstance(
                    child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
                ):
                    here = f"{inside}.{child.name}" if inside else child.name
                if (
                    isinstance(child, ast.Attribute)
                    and isinstance(child.ctx, ast.Load)
                    and child.attr in FIELDS
                ):
                    read = f"{ast.unparse(child.value)}.{child.attr}"
                    key = f"{name}::{inside or '<module>'}"
                    counts = out.setdefault(key, collections.Counter())
                    counts[read.replace('"', "'")] += 1
                visit(child, here)

        visit(tree, "")
    return out


def test_every_read_of_a_field_is_in_the_table_with_its_reason():
    reads = {key: set(counts) for key, counts in found().items()}
    table = {key: set(names) for key, (_, names) in READS.items()}
    new = {
        key: sorted(names - table.get(key, set()))
        for key, names in reads.items()
        if names - table.get(key, set())
    }
    assert new == {}, "reads to check and to add to READS"
    gone = {
        key: sorted(names - reads.get(key, set()))
        for key, names in table.items()
        if names - reads.get(key, set())
    }
    assert gone == {}, "entries of READS that are read no more"


def test_every_reason_is_one_of_the_table_s():
    reasons = {
        *(ONCE, CELL, AS_1X, OWN_SYN, OWN_EVENTS, OWN_SOURCE),
        REFERENCE,
        *(STIMULUS, RESOLVED, OWN_SPIKES, SELF_CHECK, TEXT, BUNDLE, OTHER),
        *(MADE, IS_NONE),
    }
    assert {why for why, _ in READS.values()} <= reasons


# Why a function may name a field more than once: its object is not one
# that the caller holds (a copy, an object that msoaxon made), or it is
# one of a class of the caller's (as in 1.x), or nothing is computed
MANY = {
    *(AS_1X, CELL, OWN_SYN, OWN_SOURCE, OWN_EVENTS, OWN_SPIKES),
    *(REFERENCE, STIMULUS, RESOLVED, SELF_CHECK, TEXT, BUNDLE, OTHER),
    *(MADE, IS_NONE),
}


def test_what_is_read_once_is_read_once():
    # The thirteenth review, 3. A function that reads an object of
    # msoaxon's own class as the caller holds it names each field exactly
    # once: there is no second reading after the check
    reads = found()
    twice = {
        key: {name: n for name, n in reads[key].items() if n > 1}
        for key, (why, _) in READS.items()
        if why == ONCE
    }
    assert {key: many for key, many in twice.items() if many} == {}
    # and every function that names a field more than once has a reason
    # that allows it
    unexplained = {
        key: sorted(name for name, n in counts.items() if n > 1)
        for key, counts in reads.items()
        if any(n > 1 for n in counts.values()) and READS[key][0] not in MANY
    }
    assert unexplained == {}
    assert ONCE not in MANY


def test_the_readers_of_an_object_of_msoaxon_s_own_are_in_the_table():
    # the functions that the rule rests on are there, and are counted
    for key in (
        "synaptic.py::_event_read",
        "synaptic.py::_inhibition_read",
        "synaptic.py::PairSource.__call__",
        "initiation.py::site_fractions",
        "_dispatch.py::_node",
    ):
        assert READS[key][0] == ONCE


def test_the_scan_finds_a_read():
    # so that an empty scan does not pass
    assert "e.t" in found()["synaptic.py::event_arrays"]


# --- a holder that is gone through more than once ---------------------------
# The fourteenth review of #465. A holder of the caller's (a tuple class
# with an __iter__ of its own) may give something else each time it is
# gone through. Where 1.x went through one twice, 2.0 does too, so that
# the numbers are 1.x's; but what one pass gave must never be paired with
# a check made in another (40be939e zipped the second pass of the events
# with what it had read and checked in the first). This scan finds every
# function that goes through something with the name of a holder more than
# once; each must be listed here with why that is safe.
#
# It is an inventory of the code that a reviewer has to read, and no
# guarantee (the fifteenth review): it goes by the names of the holders
# and by the call `zip`, so it does not see a function that keeps one
# pass (saved = tuple(events)) and pairs it with another by index. That
# the numbers and the checks are right is held by the tests that run such
# holders: tests/test_unusual_inputs_fourteenth.py.

HOLDERS = {
    *("events", "spikes", "pre", "trials", "tau", "times", "epsg_tau"),
    "delays",
}
WRAPPERS = {
    *("enumerate", "zip", "tuple", "list", "sorted", "reversed", "iter"),
    *("set", "dict", "sum", "min", "max", "any", "all"),
}
EACH_TIME = (
    "the events, gone through twice as in 1.x. Each pass reads for itself: "
    "an Event of msoaxon's own through synaptic._event_read, which checks "
    "what it read, an event of a class of the caller's as in 1.x. Nothing "
    "of one pass is paired with the other: the function has no zip"
)
OWN_TUPLE = (
    "msoaxon's own tuple: the function reads the holder once into it "
    "(tuple(events)) and goes through that"
)
PLAIN = (
    "a plain argument (delays, time constants) after the gate: a list, a "
    "tuple or an array itself, or msoaxon's own, which gives the same each "
    "time; or the trials, which msoaxon made or checked when they came in"
)
TWICE = {
    "_common.py::stimulus": (OWN_SYN, ["syn.epsg_tau"]),
    "_dispatch.py::Stretch.of": (EACH_TIME, ["events"]),
    "coincidence.py::_prepulse_thresholds": (PLAIN, ["epsg_tau"]),
    "coincidence.py::_probability_events": (EACH_TIME, ["events"]),
    "coincidence.py::_probability_trials": (PLAIN, ["delays"]),
    "coincidence.py::_spike_height": (PLAIN, ["epsg_tau"]),
    "coincidence.py::_threshold_curve": (PLAIN, ["delays"]),
    "coincidence.py::_trial_chunk": (PLAIN, ["trials"]),
    "synaptic.py::event_arrays": (OWN_TUPLE, ["events"]),
}


def _gone_through(node):
    """The holders that an expression goes through, by their text."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in WRAPPERS
    ):
        return [name for arg in node.args for name in _gone_through(arg)]
    if isinstance(node, ast.Starred):
        return _gone_through(node.value)
    if isinstance(node, ast.Name | ast.Attribute):
        last = node.id if isinstance(node, ast.Name) else node.attr
        if last in HOLDERS:
            return [ast.unparse(node)]
    return []


def passes():
    """How often each function goes through each holder; and its zips."""
    out, zips = {}, set()
    for path in sorted(pathlib.Path(msoaxon.__file__).parent.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))

        def visit(node, inside, name=path.name):
            for child in ast.iter_child_nodes(node):
                here = inside
                if isinstance(
                    child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
                ):
                    here = f"{inside}.{child.name}" if inside else child.name
                key = f"{name}::{inside or '<module>'}"
                names = []
                if isinstance(child, ast.For | ast.comprehension):
                    names = _gone_through(child.iter)
                elif (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id in WRAPPERS
                    and not isinstance(node, ast.For | ast.comprehension)
                ):
                    names = _gone_through(child)
                elif isinstance(child, ast.Starred):
                    names = _gone_through(child.value)
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id == "zip"
                ):
                    zips.add(key)
                for found in names:
                    out.setdefault(key, collections.Counter())[found] += 1
                visit(child, here)

        visit(tree, "")
    return out, zips


def test_a_holder_gone_through_twice_is_in_the_table_with_its_reason():
    counts, zips = passes()
    twice = {
        key: sorted(name for name, n in found.items() if n > 1)
        for key, found in counts.items()
        if any(n > 1 for n in found.values())
    }
    assert twice == {key: names for key, (_, names) in TWICE.items()}
    # where the caller's holder itself is gone through twice, nothing
    # pairs the passes
    for key, (why, _) in TWICE.items():
        if why == EACH_TIME:
            assert key not in zips, key


def test_the_scan_of_passes_finds_a_second_pass_and_a_zip():
    # so that an empty scan does not pass: on a source with the fault
    tree = ast.parse(
        "def f(events):\n"
        "    first = [e.t for e in events]\n"
        "    return [e for e, t in zip(events, first)]\n"
    )
    found = [
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.comprehension)
        for name in _gone_through(node.iter)
    ]
    assert found == ["events", "events"]
    counts, zips = passes()
    assert counts["_dispatch.py::Stretch.of"]["events"] == 2
    assert "synaptic.py::event_arrays" in zips
