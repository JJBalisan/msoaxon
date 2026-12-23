"""Every read of a field of an input object, and why it is safe (#431).

The rule of #431 for objects that hold numbers (an Event, an Inhibition,
a source, a SynParams, a Relative, a Spike, a cell): read once, check,
compute with what was checked. A value of the caller's is read in one
place, there it is checked, and what is computed with is the value that
was read there, never a second reading (a property of a class of the
caller's may say another value each time, and a source that is called in
between may change an object that was checked when the call was entered).

This test keeps that from being a claim. It finds, in the package's
source, every place where an attribute with the name of such a field is
read, and compares what it finds with the table below, function by
function. Each entry says why the reads in that function are safe. A new
read, in a new function or an old one, fails this test until it is put in
the table with its reason. Reads by name through `_checks.fields_read`
are the rule itself and need no entry.

An object of a class of the caller's reaches these functions behind a view
(_checks.view_of): an object of msoaxon's own that reads a field of the
caller's object when it is first asked for, checks it then and keeps it.
So a read of a field of a view is the kept, checked value at every reading
but the first, which is the one reading; where a reason below says "a
SynParams itself" or "Events themselves", a view stands for it.
tests/test_field_read_counts.py counts the readings.

Not covered, a listed limit of 2.0 (docs/port.md): the fields of a
multi.Membrane and of a multi.Morphology. Their names (rate, ih_rate,
g_klt and the others) are not in FIELDS below, their reads are not
listed, and their values are not checked as plain: a membrane made by
hand with rate="2" runs as rate=2.0, as on `main`. Only `morph` and
`v0`, which a Multi has too, are found here (reason BUNDLE).
"""

import ast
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
    "read once here, checked here, and computed with as it was checked "
    "(a local; no second reading)"
)
MAKES_OWN = (
    "the one reading of an object of the caller's: each field once, into an "
    "object of msoaxon's own class (Inhibition, SynParams, Multi, Two "
    "themselves), whose making checks what was read; through a view if the "
    "object is of a class of the caller's"
)
OWN_SYN = (
    "the run's syn: a SynParams itself, from _common.own_syn or made by "
    "msoaxon (event_syn, sweep_setting), with events from _own_events; the "
    "run checks it (only_plain, check_events) and reads the same fields; or "
    "a view of the caller's syn, which checks each field as it is first read"
)
OWN_EVENTS = "events that msoaxon made itself (fibre_events, _train)"
OWN_SOURCE = (
    "a PairSource or a Fixed of the class itself, checked when the call was "
    "entered, with an Inhibition itself and Events themselves or views of "
    "the caller's (_checks.taken)"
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
    "_common.py::own_syn": (MAKES_OWN, ["syn.events"]),
    "_common.py::stimulus": (
        OWN_SYN,
        ["syn.VsynE", "syn.diff", "syn.epsg_tau", "syn.events", "syn.f"],
    ),
    "_common.py::warn_short_input": (OWN_SYN, ["syn.t_end"]),
    "_dispatch.py::Stretch.of": (ONCE, ["e.g", "e.t"]),
    "_dispatch.py::_cells_own": (
        TEXT,
        ["cell.membrane", "cell.morph", "cell.params"],
    ),
    "_dispatch.py::_removed_keyword": (TEXT, ["cell.params"]),
    "_dispatch.py::_warn_if_proximal_ais": (BUNDLE, ["mem.morph"]),
    "_dispatch.py::axon_column": (ONCE, ["cell.node"]),
    "_dispatch.py::check_spike_site": (ONCE, ["cell.node"]),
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
    "coincidence.py::_resolve_criterion": (
        REFERENCE,
        ["ref.node", "ref.node2", "ref.tau"],
    ),
    "coincidence.py::_respond": (OWN_SYN, ["syn.events"]),
    "coincidence.py::_source": (OWN_SOURCE, ["inh.node", "inh.tau"]),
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
    "initiation.py::site_fractions": (ONCE, ["s.compartment"]),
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
        MAKES_OWN,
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
    "synaptic.py::Fixed.__call__": (ONCE, ["own.events"]),
    "synaptic.py::PairSource.__call__": (ONCE, ["own.inh"]),
    "synaptic.py::SynParams.__post_init__": (OWN_SYN, ["self.epsg_tau"]),
    "synaptic.py::SynParams.only_plain": (
        OWN_SYN,
        [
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
        SELF_CHECK,
        ["e.e_rev", "e.g", "e.node", "e.t", "e.tau"],
    ),
    "synaptic.py::event_arrays": (
        ONCE,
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
    """Every read of a field's name, by file and function."""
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
                    out.setdefault(key, set()).add(read.replace('"', "'"))
                visit(child, here)

        visit(tree, "")
    return out


def test_every_read_of_a_field_is_in_the_table_with_its_reason():
    reads = found()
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
        *(ONCE, MAKES_OWN, OWN_SYN, OWN_EVENTS, OWN_SOURCE, REFERENCE),
        *(STIMULUS, RESOLVED, OWN_SPIKES, SELF_CHECK, TEXT, BUNDLE, OTHER),
    }
    assert {why for why, _ in READS.values()} <= reasons


def test_the_scan_finds_a_read():
    # so that an empty scan does not pass
    assert "e.t" in found()["synaptic.py::event_arrays"]
