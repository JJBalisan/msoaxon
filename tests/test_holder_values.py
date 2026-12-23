"""A call that worked before #431 gives the same values after it.

The checks of #431 only look at an argument: they never convert it and
never read what can be read once. So whatever holds the numbers of a valid
call (a UserList, a deque, a memoryview, an array.array, a sequence that
can be iterated once, a list that is iterated from its end, a generator, a
number with only __float__), the call gives what it gave before.

holder_values_main.json is the record of the code before #431 (main at
7918e04, written by `python tests/holder_values.py`): for every call that
worked there, the plain call (a tuple, a list, an array, a float) that gave
the same. The test makes both calls and compares them, so no number in the
record depends on the machine.
"""

import json
import pathlib

import holder_values
import pytest

RECORD = json.loads(
    (pathlib.Path(__file__).parent / "holder_values_main.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("case", sorted(RECORD))
def test_a_call_that_worked_gives_what_it_gave(case):
    want = RECORD[case]
    got = holder_values.outcome(case)
    assert holder_values.worked(got), got
    if "same" in want:  # bit for bit, and of the same types
        assert got["exact"] == holder_values.outcome(want["same"])["exact"]
    elif "alike" in want:  # the result keeps the caller's own holder
        assert got["values"] == holder_values.outcome(want["alike"])["values"]
        assert got["kinds"] == want["kinds"]
    elif "value" in want:  # no plain call gave it: the caller's numbers only
        assert got["exact"] == want["value"]


def test_every_kind_of_holder_and_number_has_calls_that_worked():
    counts = {}
    for case in RECORD:
        table, _, how = case.split(" | ")
        counts[table, how] = counts.get((table, how), 0) + 1
    for holder in holder_values.HOLDERS:
        assert counts.get(("holder", holder), 0) >= 15, holder
    for kind in holder_values.KINDS:
        assert counts.get(("number", kind), 0) >= 15, kind
    assert len(RECORD) > 1900


def test_the_record_tells_a_tuple_from_a_list_where_the_code_does():
    # the default time constants as a tuple take the waveform's stored
    # normalisation, and anything else the calculated one, which differs
    # in the last digits: a UserList and a deque are "anything else", and a
    # check that made tuples of them changed the waveform
    call = "holder | epsg_unitary tau default | {}"
    plain = {
        how: holder_values.outcome(call.format(how))["exact"]
        for how in ("tuple", "list")
    }
    assert plain["tuple"] != plain["list"]
    for how in ("UserList", "deque", "memoryview", "array.array"):
        assert RECORD[call.format(how)] == {"same": call.format("list")}, how


def test_the_record_holds_the_order_that_numpy_reads():
    # NumPy iterates a list subclass, so one that is iterated from its end
    # is read from its end; a check that read its storage changed the order
    case = "holder | spike_indices both | reversed list"
    assert RECORD[case] == {
        "same": "holder | spike_indices both | tuple, reversed"
    }
    forwards = holder_values.outcome("holder | spike_indices both | list")
    assert holder_values.outcome(case)["exact"] != forwards["exact"]


def test_the_record_holds_what_a_sequence_read_once_gave():
    # a sequence with a length and items whose iterator is used up by the
    # first reading: the pre-pulse is there in the trial that reads it
    case = "holder | PairSource pre | one-reading sequence"
    assert RECORD[case] == {"same": "holder | PairSource pre | tuple"}
    events = holder_values.outcome(case)["exact"]
    assert len(events[1]) == 3  # the pre-pulse and the pair


def test_one_number_with_float_and_array_is_taken_by_position_and_by_name():
    for call in ("membrane v0", "membrane v0 by name"):
        assert f"number | {call} | __float__ and __array__" in RECORD, call
