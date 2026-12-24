"""Plain inputs give what they gave before #431; anything else is refused.

Where the package expects a number or numbers it takes plain ones only
(#431): an int or a float (NumPy's too), a list, a tuple and a NumPy array
of whole or real numbers. tests/holder_values.py has the calls, the
holders and the kinds of number, and (FORMS) every documented form that is
no number and stays as it is, at every argument that takes it: a NumPy
seed, an event source, a Relative, an Inhibition, a SynParams, a marker,
None as a default, a flag, a dict of settings, a result given back.

holder_values_main.json is the record of the code before #431 (main at
2d2bc3f, written by `python tests/holder_values.py`): every call with plain
inputs or such a form that worked there, and the others of the same call
that gave the same, bit for bit. No number is in the record, so it does not
depend on the machine. (On one machine the two versions are compared bit
for bit with the script's second output; the pull request has the count.)
"""

import functools
import json
import pathlib

import holder_values
import pytest

RECORD = json.loads(
    (pathlib.Path(__file__).parent / "holder_values_main.json").read_text(
        encoding="utf-8"
    )
)
outcome = functools.cache(holder_values.outcome)


@pytest.mark.parametrize("case", sorted(RECORD))
def test_a_plain_call_that_worked_gives_what_it_gave(case):
    got = outcome(case)
    assert holder_values.worked(got), got
    for other in RECORD[case]["same"]:  # as a list, so as a tuple
        assert outcome(other) == got, other


# A run reads its events once now (synaptic._own_events), so events given
# as an iterator are the events. Before, the check used the iterator up
# and the run failed on none: "zero-size array to reduction operation
# minimum which has no identity".
READ_ONCE = [
    "form | SynParams events | generator",
    "form | SynParams events | iterator",
]

# A NumPy array is taken where main computed with a list or a tuple only
# (the final review's search-3 and numbers-2): as the reference of
# coincidence_window_edges, and as the time constants of epsg_inv_peak,
# epsg_unitary and train_resistance's probe. Before, NumPy's error about
# the truth value of an array.
ARRAYS_TAKEN = [
    f"holder | {call} | {dtype}"
    for call, dtypes in {
        "coincidence_window_edges reference": ("float32", "float64", "int"),
        "epsg_inv_peak default": ("float32", "float64"),
        "epsg_inv_peak near": ("float32", "float64"),
        "epsg_inv_peak whole": ("float32", "float64", "int"),
        "epsg_inv_peak": ("float32", "float64"),
        "epsg_unitary tau by name": ("float32", "float64", "int"),
        "epsg_unitary tau default": ("float32", "float64"),
        "epsg_unitary tau": ("float32", "float64"),
        "train_resistance probe_tau": ("float32", "float64", "int"),
    }.items()
    for dtype in dtypes
]


def test_no_plain_call_works_that_did_not_work():
    # a plain call that was refused before #431 is still refused
    new = [
        case
        for case in holder_values.cases(plain=True)
        if case not in RECORD and holder_values.worked(outcome(case))
    ]
    assert sorted(new) == sorted(READ_ONCE + ARRAYS_TAKEN)


@pytest.mark.parametrize("case", holder_values.cases(plain=False))
def test_anything_else_is_refused_by_name(case):
    got = outcome(case)
    if got == "unfit":  # the holder cannot hold this call's numbers
        return
    assert not holder_values.worked(got), got
    _, kind, text = got
    assert kind in ("NotPlainError", "TypeError"), got
    assert " must be " in text, got
    assert "is not taken" in text, got


def test_every_plain_kind_has_calls_that_worked():
    counts = {}
    for case in RECORD:
        table, _, how = case.split(" | ")
        counts[table, how] = counts.get((table, how), 0) + 1
    for holder in holder_values.PLAIN_HOLDERS:
        assert counts.get(("holder", holder), 0) >= 40, holder
    for kind in holder_values.PLAIN_NUMBERS:
        assert counts.get(("number", kind), 0) >= 40, kind
    assert len(RECORD) > 1200
    # the forms that are no numbers: every kind of seed in every function
    # that draws from one, as main took them
    for call in (
        "spike_probability seed",
        "bilateral_spike_probability seed",
        "fibre_window seed",
        "itd_tuning seed",
        "fibre_events rng",
        "bilateral_events rng",
    ):
        for kind in holder_values.SEEDS:
            assert f"form | {call} | {kind}" in RECORD, (call, kind)
    assert sum(case.startswith("form | ") for case in RECORD) >= 390


def test_the_record_tells_a_tuple_from_a_list_where_the_code_does():
    # on main the default time constants as a tuple took the waveform's
    # stored normalisation, and as a list the calculated one, which
    # differs in the last digits: the record holds that. Both take the
    # stored one now (the final review's numbers-2)
    call = "holder | epsg_unitary tau default | {}"
    assert call.format("list") not in RECORD[call.format("tuple")]["same"]
    assert outcome(call.format("tuple")) == outcome(call.format("list"))
