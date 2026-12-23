"""Plain inputs give what they gave before #431; anything else is refused.

Where the package expects a number or numbers it takes plain ones only
(#431): an int or a float (NumPy's too), a list, a tuple and a NumPy array
of whole or real numbers. tests/holder_values.py has the calls, the
holders and the kinds of number.

holder_values_main.json is the record of the code before #431 (main at
7a73077, written by `python tests/holder_values.py`): every call with plain
inputs that worked there, and the other plain calls that gave the same,
bit for bit. No number is in the record, so it does not depend on the
machine. (On one machine the two versions are compared bit for bit with
the script's second output; the pull request has the count.)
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


def test_no_plain_call_works_that_did_not_work():
    # a plain call that was refused before #431 is still refused
    new = [
        case
        for case in holder_values.cases(plain=True)
        if case not in RECORD and holder_values.worked(outcome(case))
    ]
    assert new == []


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
    assert len(RECORD) > 800


def test_the_record_tells_a_tuple_from_a_list_where_the_code_does():
    # the default time constants as a tuple take the waveform's stored
    # normalisation, and anything else the calculated one, which differs
    # in the last digits
    call = "holder | epsg_unitary tau default | {}"
    assert call.format("list") not in RECORD[call.format("tuple")]["same"]
    assert outcome(call.format("tuple")) != outcome(call.format("list"))
