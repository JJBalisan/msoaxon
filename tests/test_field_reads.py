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

Not covered, a listed limit of 2.0 (docs/port.md): the fields of a
multi.Membrane and of a multi.Morphology. Their names (rate, ih_rate,
g_klt and the others) are not in FIELDS below, their reads are not
listed, and their values are not checked as plain: a membrane made by
hand with rate="2" runs as rate=2.0, as on `main`. Only `morph` and
`v0`, which a Multi has too, are found here (reason BUNDLE).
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
    *("t_end", "freq", "gE", "VsynE", "random_in", "diff", "f", "epsg_tau"),
    *("compartment", "time", "times"),
    *("v0", "model_type", "morph", "membrane", "tol", "params"),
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
    "a Membrane or a Morphology: known by isinstance. Its fields are not "
    "checked as plain and not read once, in any object of these classes: a "
    "listed limit of 2.0"
)
OTHER = "no input object: a module, a NumPy function, a range, a result"

READS = {
    "_checks.py::_safely_shown": (OTHER, ["value.start"]),
    "_checks.py::check_increasing": (OTHER, ["np.diff"]),
    "_common.py::<module>": (OTHER, ["synaptic.SynParams.t_end"]),
    "_common.py::_stops": (
        STIMULUS,
        ["s.epsg_tau", "s.events", "s.start", "s.t_end"],
    ),
    "_common.py::_timing_quirk": (OWN_SYN, ["syn.epsg_tau", "syn.f"]),
    "_common.py::check_stimulus": (OWN_SYN, ["syn.epsg_tau"]),
    "_common.py::input_error": (OWN_SYN, ["syn.gE"]),
    "_common.py::own_syn": (OWN_SYN, ["syn.events"]),
    "_common.py::stimulus": (
        OWN_SYN,
        ["syn.VsynE", "syn.diff", "syn.epsg_tau", "syn.events", "syn.f"],
    ),
    "_common.py::warn_short_input": (OWN_SYN, ["syn.t_end"]),
    "_dispatch.py::Stretch.of": (AS_1X, ["e.g", "e.t"]),
    "_dispatch.py::_cells_own": (
        TEXT,
        ["cell.membrane", "cell.morph", "cell.params"],
    ),
    "_dispatch.py::_removed_keyword": (TEXT, ["cell.params"]),
    "_dispatch.py::_warn_if_proximal_ais": (BUNDLE, ["mem.morph"]),
    "_dispatch.py::_node": (ONCE, ["cell.node"]),
    "_dispatch.py::describe": (
        TEXT,
        ["cell.membrane", "cell.morph", "cell.params"],
    ),
    "_dispatch.py::response": (OWN_SYN, ["syn.events"]),
    "_fast.py::_build": (
        STIMULUS,
        ["s.VsynE", "s.diff", "s.epsg_tau", "s.events", "s.f", "s.start"],
    ),
    "_fast.py::_build_two": (
        STIMULUS,
        ["s.VsynE", "s.diff", "s.epsg_tau", "s.events", "s.start", "s.t_end"],
    ),
    "coincidence.py::Relative.__post_init__": (SELF_CHECK, ["self.fraction"]),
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
    "coincidence.py::_driving": (
        OWN_SOURCE,
        ["inh.g", "source.inh", "source.pre"],
    ),
    "coincidence.py::_fired_by": (
        TEXT,
        ["source.inh", "source.inh.dt", "source.inh.g", "source.pre"],
    ),
    "coincidence.py::_fires_alone": (TEXT, ["criterion.fraction"]),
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
    "initiation.py::Fractions.distal": (OTHER, ["self.node2"]),
    "initiation.py::_ais_led": (
        OWN_SPIKES,
        ["s.compartment", "s.times", "wide.compartment", "wide.times"],
    ),
    "initiation.py::_at_start": (
        OWN_SPIKES,
        ["s.compartment", "s.time", "s.times"],
    ),
    "initiation.py::_doubts": (OWN_SPIKES, ["s.compartment", "w.compartment"]),
    "initiation.py::_risen": (OTHER, ["np.diff"]),
    "initiation.py::_travelled_from": (
        OWN_SPIKES,
        ["s.compartment", "s.times", "wide.times"],
    ),
    "initiation.py::_window_starts": (
        OWN_SPIKES,
        ["np.diff", "s.time", "s.times"],
    ),
    "initiation.py::initiation_fractions": (BUNDLE, ["mem.morph"]),
    "initiation.py::site_fractions": (
        ONCE,
        ["s.compartment", "s.time", "s.times"],
    ),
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
    "models.py::_resolve": (
        CELL,
        [
            "cell.membrane",
            "cell.model_type",
            "cell.morph",
            "cell.node",
            "cell.params",
            "cell.tol",
            "cell.v0",
            "kw['mem'].morph",
            "mem.morph",
        ],
    ),
    "multi.py::_evolving": (BUNDLE, ["mem.morph"]),
    "multi.py::_first_input": (STIMULUS, ["s.events"]),
    "multi.py::_in_order": (OTHER, ["np.diff"]),
    "multi.py::_instability": (BUNDLE, ["mem.morph", "mem.v0"]),
    "multi.py::mso_axon": (
        OWN_SYN,
        ["mem.morph", "s.events", "s.start", "syn.events"],
    ),
    "multi.py::rest_jacobian": (BUNDLE, ["mem.morph", "mem.v0"]),
    "multi.py::starts_at_rest": (BUNDLE, ["mem.v0"]),
    "resonance.py::_threshold": (OTHER, ["_bisect.start"]),
    "resonance.py::epsg_train_threshold_conductance": (
        OWN_EVENTS,
        ["events[-1].t"],
    ),
    "somatic.py::_response": (OWN_SYN, ["syn.events"]),
    "somatic.py::_rest": (RESOLVED, ["cell.v0"]),
    "somatic.py::_run_args": (OWN_SYN, ["syn.events"]),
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
            "self.f",
            "self.freq",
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
    "threshold.py::sweep_setting": (OWN_SYN, ["syn.f"]),
    "threshold.py::sweep_x": (OWN_SYN, ["syn.f"]),
    "two.py::applied_current": (
        STIMULUS,
        ["s.VsynE", "s.diff", "s.epsg_tau", "s.start", "s.t_end"],
    ),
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
    }
    assert {why for why, _ in READS.values()} <= reasons


# Why a function may name a field more than once: its object is not one
# that the caller holds (a copy, an object that msoaxon made), or it is
# one of a class of the caller's (as in 1.x), or nothing is computed
MANY = {
    *(AS_1X, CELL, OWN_SYN, OWN_SOURCE, OWN_EVENTS, OWN_SPIKES),
    *(REFERENCE, STIMULUS, RESOLVED, SELF_CHECK, TEXT, BUNDLE, OTHER),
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
