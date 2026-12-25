"""The fields of a Membrane and a Morphology, held against `main` (#487).

The table is tests/bundle_values.py: 24,327 calls, each with one field
of a membrane or a morphology given a value of some kind, by one way of
making the object, in one function that takes it; and what is no
membrane or morphology where one is expected.
bundle_values_record.json.gz says how each call ended on `main`
(d469ade5) and how it ends here: that it ran, or the class of its error.
Three things are held:

- each call ends here as the record says (in 16 parts), but for 82
  with an object of a class of the caller's that an older NumPy or
  SciPy ends otherwise, each in the one way stated in OLDER (#502);
- the record itself: an object of a class of the caller's, a proxy of
  one, a copy, and an object of one of the two classes itself with
  plain values end as on `main`, but for the 112 calls with a list or
  a tuple set on the object after it was made, which failed on `main`
  and run; the calls that ran on `main` and are refused now are
  counted, by the way the object was made; and the fields of an
  object of a class of the caller's and of a proxy were read as often
  on `main` as here, each one, in every one of the 11,994 calls that
  read any (found by the script on one machine, each call starting
  with msoaxon's caches empty);
- a membrane or a morphology itself with a plain value gives, to the
  bit, what the object of a derived class with the same value gives in
  the same process. The derived class is read by 1.x's code, so this
  is "no number moved" on every machine.

The full comparison, with every result to the last bit and every
error's text, is the script run on both checkouts on one machine.
"""

import collections
import gzip
import json
import pathlib

import bundle_values as table
import numpy as np
import pytest
from scipy import sparse

HERE = pathlib.Path(__file__).parent
with gzip.open(
    HERE / "bundle_values_record.json.gz", "rt", encoding="utf-8"
) as f:
    RECORD = json.load(f)
NAMES = RECORD["cases"]
MAIN = dict(zip(NAMES, RECORD["main"], strict=True))
NOW = dict(zip(NAMES, RECORD["here"], strict=True))
CASES = table.cases()
PARTS = 16
REFUSALS = {"NotPlainError", "TypeError"}


def family(name):
    if name.startswith("nothing"):
        return "nothing"
    exact = "itself" if table.is_exact(name) else "a class of the caller's"
    return exact, "plain" if table.is_plain(name) else "not plain"


def moved(name):
    """How a case's end differs from main's, or None."""
    then, now = MAIN[name], NOW[name]
    if then == now:
        return None
    if then == "ran":
        return "ran on main, refused here"
    return "failed on main, runs here" if now == "ran" else "another error"


def end_of(call, *args):
    """How a call of NumPy's or SciPy's own ends: "ran" or its error."""
    try:
        call(*args)
    except (TypeError, ValueError) as error:
        return type(error).__name__
    return "ran"


def derived(given, end):
    """The names with this value in a class of the caller's, and this end."""
    return [
        name
        for name in NAMES
        if " | derived, " in name
        and name.split(" | ")[1].endswith(given)
        and NOW[name] == end
    ]


# The record was made with NumPy 2.5 and SciPy 1.18. An object of a class
# of the caller's is not checked but computed with, as in 1.x, so what
# refuses a wrong value there is NumPy or SciPy, and three of their
# refusals are newer than the oldest versions that msoaxon runs on. `main`
# before #487 (d469ade5) ends each of the 82 calls the same way with
# NumPy 2.0.0 and SciPy 1.13.0 (#502). What the installed version does is
# asked of the library's own call, not of its version number: (that call,
# its end now, its end in the older one, {name: the older end}). A call
# that ends in any other way fails.
OLDER = {
    # float() of an array of one: a warning before NumPy 2.4
    "array of one": (
        lambda: float(np.ones(1)),
        "TypeError",
        "ran",
        {
            name: "ran"
            for name in derived("= an array of one", "TypeError")
            if not name.split(" | ")[1].startswith("n = ")
        },
    ),
    # None as a shape: () before NumPy 2.3, so the arrays have no axis
    "no shape": (
        lambda: np.full(None, 1.0),
        "TypeError",
        "ran",
        {
            name: "ValueError"
            if name.endswith(" | initial_state")
            else "IndexError"
            for name in derived("n = None", "TypeError")
            if name.endswith(
                (" | initial_state", " | membrane", " | mso_axon, in its mem")
            )
        },
    ),
    # a sparse array of text: another error before SciPy 1.14
    "sparse text": (
        lambda: sparse.csc_array("text"),
        "ValueError",
        "TypeError",
        dict.fromkeys(derived("jac = text", "ValueError"), "TypeError"),
    ),
}


def ends_here():
    """The record, with the older ends that this NumPy and SciPy give."""
    ends = dict(NOW)
    for call, newer, older, names in OLDER.values():
        end = end_of(call)
        assert end in (newer, older)
        if end == older:
            ends.update(names)
    return ends


def test_the_ends_of_an_older_numpy_are_these():
    count = {why: len(names) for why, (*_, names) in OLDER.items()}
    assert count == {"array of one": 57, "no shape": 9, "sparse text": 16}
    for *_, names in OLDER.values():
        for name, end in names.items():
            # never an object of msoaxon's own class: those are checked by
            # msoaxon, and end alike with every NumPy
            assert not table.is_exact(name)
            assert end != NOW[name] == MAIN[name]


def test_the_record_is_of_this_table():
    assert sorted(CASES) == NAMES
    assert len(NAMES) == 24327


@pytest.mark.parametrize("part", range(PARTS))
def test_each_call_ends_as_the_record_says(part):
    wrong, want = {}, ends_here()
    for name in NAMES[part::PARTS]:
        end = table.ended(table.outcome(CASES[name]))
        if end != want[name]:
            wrong[name] = end, want[name]
    assert wrong == {}


def test_a_class_of_the_caller_s_ends_as_on_main():
    theirs = [
        name
        for name in NAMES
        if family(name) != "nothing" and not table.is_exact(name)
    ]
    # 11,928 with a field given, 64 copies and proxies, 3 on the
    # morphology that the cell holds too
    assert len(theirs) == 11995
    assert [name for name in theirs if moved(name)] == []
    # and each field of theirs was read as often as on main
    assert RECORD["reads"] == [11994, []]


def test_a_plain_value_ends_as_on_main_or_runs_now():
    plain = [name for name in NAMES if family(name) == ("itself", "plain")]
    assert len(plain) == 2913  # 2,832 with a field given, 81 copies
    other = {name: moved(name) for name in plain if moved(name)}
    # a list or a tuple set on the object after it was made: main never
    # made its array of it, and failed further on
    assert set(other.values()) == {"failed on main, runs here"}
    assert len(other) == 112
    for name in other:
        _, given, way, _ = name.split(" | ")
        assert way in ("set later", "set after a use")
        assert given.endswith(("a list", "a tuple")), name


def test_the_calls_that_ran_on_main_and_are_refused_now():
    refused = [n for n in NAMES if moved(n) == "ran on main, refused here"]
    assert {NOW[name] for name in refused} == REFUSALS
    by = collections.Counter(
        "nothing" if family(n) == "nothing" else n.split(" | ")[2]
        for n in refused
    )
    assert by == {
        "replace": 1538,
        "set later": 2015,
        "set after a use": 2189,
        "nothing": 48,
    }
    # 499 of them are plain numpy arrays of a dtype that the field does
    # not take, set on the object after it was made (main refuses these
    # when the object is made, as 2.0 does)
    dtype = [n for n in refused if "float32 array" in n or "int32 array" in n]
    assert len(dtype) == 499
    assert not any(" | replace | " in name for name in dtype)
    # none of them is a plain value, or an object of a class of the
    # caller's
    assert {family(name) for name in refused} == {
        "nothing",
        ("itself", "not plain"),
    }


def test_what_failed_on_main_and_runs_now_is_these():
    runs = [n for n in NAMES if moved(n) == "failed on main, runs here"]
    rest = [n for n in runs if family(n) != ("itself", "plain")]
    # the labels as a generator, set later: spike_sites and site_fractions
    # read the checked copy, whose labels are a tuple
    assert len(runs) == 114
    assert len(rest) == 2
    assert all("labels = " in name for name in rest)


TWINS = {"replace": "derived, replace", "set later": "derived, set later"}
PAIRS = [
    (name, name.replace(f" | {way} | ", f" | {TWINS[way]} | "))
    for name in NAMES
    for way in TWINS
    if family(name) == ("itself", "plain") and f" | {way} | " in name
]


@pytest.mark.parametrize("part", range(4))
def test_a_plain_value_gives_what_1x_s_code_gives_to_the_bit(part):
    assert len(PAIRS) == 1888
    wrong, ran = [], 0
    for name, twin in PAIRS[part::4]:
        theirs = table.outcome(CASES[twin])
        if "result" in theirs:  # (a list set later fails there, as in 1.x)
            ran += 1
            if table.outcome(CASES[name]).get("result") != theirs["result"]:
                wrong.append(name)
    assert wrong == []
    assert ran > 300
