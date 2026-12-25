"""A frequency is `freq` and a pair's size is `amp` (#438, group B).

2.0.0 renames the argument `f` of resonance.impedance_times, soma_impedance
and sine_threshold_current to `freq`, and `amplitude` of
coincidence.spike_probability to `amp`. The old keyword is a TypeError that
gives the new one. A call that gives the argument by position is as it was:
the numbers below are those of the commit before the rename.
"""

import dataclasses
import enum
import functools
import inspect
import pathlib
import re
from concurrent import futures

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _removed, coincidence, resonance

GUIDE = pathlib.Path(__file__).parent.parent / "docs" / "migration-2.0.md"
DELAYS = [-0.2, 0.0, 0.1, 0.3]
NOISE = {"n_trials": 30, "amp_cv": 0.2, "jitter": 0.05, "seed": 3}
PROBABILITY = [0.5666666666666667, 0.9666666666666667, 0.7666666666666667, 0.3]
SINE = {"dur": 20.0, "rel_tol": 1e-3}
# the impedance at 350 Hz [MOhm], on Windows with NumPy 2.5.3. It is not
# the same everywhere: NumPy 2.0.0 moves its eleventh digit and Linux its
# fourth (6.56173-2.11024j for the Two), and no test before these pinned
# it. So the tests here hold a call by position to the same call by
# keyword, to the bit and in one process, and to these values only as far
# as tests/test_resonance.py holds one impedance to another (LOOSE). The
# comparison to the bit, before and after the rename, is in the pull
# request
Z_TWO = complex(
    float.fromhex("0x1.a3e2419640375p+2"),
    float.fromhex("-0x1.0e0b4c7fb022fp+1"),
)
Z_MULTI = complex(
    float.fromhex("0x1.9e52a6f8f63d6p+2"),
    float.fromhex("-0x1.c738feb9eb3afp+0"),
)
LOOSE = 0.02

# function, the arguments before the renamed one, old name, new name, value
RENAMED = [
    (resonance.impedance_times, (), "f", "freq", 350.0),
    (resonance.soma_impedance, (Two(),), "f", "freq", 350.0),
    (resonance.sine_threshold_current, (Two(),), "f", "freq", 400.0),
    (coincidence.spike_probability, (Two(), [0.0]), "amplitude", "amp", 60.0),
]
IDS = [row[0].__name__ for row in RENAMED]
# keywords that keep each call short; none changes which argument is tested
SHORT = {
    "sine_threshold_current": SINE,
    "spike_probability": {"n_trials": 4, "workers": 1},
}


def same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize(
    ("fn", "before", "old", "new", "value"), RENAMED, ids=IDS
)
def test_the_argument_has_its_new_name(fn, before, old, new, value):
    names = list(inspect.signature(fn).parameters)
    assert names[len(before)] == new
    assert old not in names


@pytest.mark.parametrize(
    ("fn", "before", "old", "new", "value"), RENAMED, ids=IDS
)
def test_the_new_keyword_is_the_positional_call(fn, before, old, new, value):
    kw = SHORT.get(fn.__name__, {})
    by_keyword = fn(*before, **{new: value}, **kw)
    assert same(by_keyword, fn(*before, value, **kw))


@pytest.mark.parametrize(
    ("fn", "before", "old", "new", "value"), RENAMED, ids=IDS
)
def test_the_old_keyword_gives_the_new_one(fn, before, old, new, value):
    text = (
        f"{fn.__name__}() got an unexpected keyword argument {old!r}. "
        f"{old}= was renamed in msoaxon 2.0; use {new}= "
        f"(see {_removed.GUIDE}). The keywords are: "
    )
    with pytest.raises(TypeError, match=f"^{re.escape(text)}") as caught:
        fn(*before, **{old: value})
    listed = str(caught.value).removeprefix(text).rstrip(".").split(", ")
    assert new in listed
    assert old not in listed


@pytest.mark.parametrize(
    ("fn", "before", "old", "new", "value"), RENAMED, ids=IDS
)
def test_an_error_about_the_argument_gives_its_new_name(
    fn, before, old, new, value
):
    text = f"{new} must be finite, got inf ({new} of {fn.__name__}())"
    with pytest.raises(ValueError, match=f"^{re.escape(text)}$"):
        fn(*before, float("inf"))
    with pytest.raises(TypeError, match=f"^{new} must be a number, not a bool"):
        fn(*before, True)


def test_a_positional_frequency_gives_the_times_it_gave():
    t = resonance.impedance_times(350.0, cycles=2)
    assert t[[0, 1, -1]].tolist() == [
        35.0,
        35.044642857142854,
        40.66964285714286,
    ]


def test_a_positional_frequency_gives_the_impedance_it_gave():
    for cell, was in ((Two(), Z_TWO), (Multi(), Z_MULTI)):
        z = resonance.soma_impedance(cell, 350.0)
        assert z == resonance.soma_impedance(cell, freq=350.0)
        assert z == pytest.approx(was, rel=LOOSE)


def test_a_positional_frequency_gives_the_sine_threshold_it_gave():
    got = resonance.sine_threshold_current(Two(), 400.0, **SINE)
    assert got == pytest.approx(3512.077942489253, rel=LOOSE)
    assert resonance.sine_threshold_current(Two(), freq=400.0, **SINE) == got


def test_a_positional_amplitude_gives_the_probabilities_it_gave():
    got = coincidence.spike_probability(Two(), DELAYS, 60.0, workers=1, **NOISE)
    assert got.tolist() == PROBABILITY
    named = coincidence.spike_probability(
        Two(), DELAYS, amp=60.0, workers=1, **NOISE
    )
    assert named.tolist() == PROBABILITY


def test_a_scan_still_sets_the_frequency_itself():
    # the scan gives each run its frequency: a kw may not give one too
    with pytest.raises(TypeError, match="multiple values for argument 'freq'"):
        resonance.best_frequency(
            resonance.soma_impedance,
            Two(),
            (100.0, 200.0, 300.0),
            maximum=True,
            kw={"freq": 3.0},
            workers=1,
        )
    with pytest.raises(TypeError, match="unexpected keyword argument 'f'"):
        resonance.subthreshold_resonance_scan(Two(), f=3.0, workers=1)


class Pool(futures.Executor):
    """A pool of one's own that must get no work."""

    def map(self, *args, **kw):
        raise AssertionError("the pool got work")


@pytest.mark.parametrize(
    "fn", [resonance.soma_impedance, resonance.sine_threshold_current]
)
def test_an_old_f_in_a_scans_kw_is_refused_before_any_run(fn):
    # as "multiple values for argument 'f'" was, before the rename
    text = (
        f"{fn.__name__}() got an unexpected keyword argument 'f'. "
        f"f= was renamed in msoaxon 2.0; use freq= (see {_removed.GUIDE}). "
        "The keywords are: "
    )
    with pytest.raises(TypeError, match=f"^{re.escape(text)}"):
        resonance.best_frequency(
            fn,
            Two(),
            (280.0, 350.0),
            maximum=False,
            kw={"f": 1.0},
            executor=Pool(),
        )


@pytest.mark.parametrize(
    "scan",
    [resonance.subthreshold_resonance_scan, resonance.spike_resonance_scan],
)
def test_an_old_f_given_to_a_scan_is_refused_before_any_run(scan):
    text = f"{scan.__name__}() got an unexpected keyword argument 'f'. "
    with pytest.raises(TypeError, match=f"^{re.escape(text)}"):
        scan(Two(), f=1.0, executor=Pool())


@pytest.mark.parametrize(
    ("fn", "before", "old", "new", "value"), RENAMED[1:], ids=IDS[1:]
)
def test_batch_gives_the_new_keyword_for_the_old_one(
    fn, before, old, new, value
):
    # batch binds the keywords itself, before any row runs. What follows
    # the hint is batch's to choose (#513)
    text = (
        f"{fn.__name__}() got an unexpected keyword argument {old!r}. "
        f"{old}= was renamed in msoaxon 2.0; use {new}= "
        f"(see {_removed.GUIDE})."
    )
    given = {"delays": [0.0]} if fn is coincidence.spike_probability else {}
    with pytest.raises(TypeError, match=f"^{re.escape(text)}"):
        msoaxon.batch(fn, [Two()], executor=Pool(), **given, **{old: value})


def test_batch_takes_the_new_keyword():
    rows = msoaxon.batch(
        resonance.soma_impedance, [Two(), Multi()], workers=1, freq=350.0
    )
    assert [r["error"] for r in rows] == [None, None]
    assert rows[0]["value"] == resonance.soma_impedance(Two(), 350.0)
    assert rows[1]["value"] == resonance.soma_impedance(Multi(), 350.0)
    rows = msoaxon.batch(
        coincidence.spike_probability,
        [Two()],
        workers=1,
        seed=5,
        delays=DELAYS,
        amp=60.0,
        n_trials=4,
    )
    again = coincidence.spike_probability(
        Two(), DELAYS, 60.0, n_trials=4, seed=rows[0]["seed"], workers=1
    )
    assert rows[0]["error"] is None
    assert np.array_equal(rows[0]["value"], again)
    # a row's columns are the cell's fields and the result's: none is named
    # after an argument, so none changes with the rename
    assert set(rows[0]) == {
        "model",
        *(f.name for f in dataclasses.fields(Two())),
        "seed",
        "value",
        "error",
    }


# --- the review of #517 ------------------------------------------------------


@pytest.mark.parametrize(
    "scan",
    [resonance.subthreshold_resonance_scan, resonance.spike_resonance_scan],
)
def test_a_scan_given_an_old_f_says_where_the_frequency_comes_from(scan):
    with pytest.raises(TypeError) as caught:
        scan(Two(), f=1.0, executor=Pool())
    text = str(caught.value)
    assert f"{scan.__name__}() gives each run its freq itself" in text
    assert "freqs=" in text


def test_impedance_times_refuses_another_keyword_in_pythons_words():
    # as before the rename: only the old name gets more than Python says
    text = "impedance_times() got an unexpected keyword argument 'typo'"
    with pytest.raises(TypeError, match=f"^{re.escape(text)}$"):
        resonance.impedance_times(350.0, typo=3)


class Mine:
    """A quantity of the caller's own, with no name."""

    def __call__(self, cell):
        return 0


def wrapped(fn, times):
    for _ in range(times):
        fn = functools.partial(fn)
    return fn


BATCHED = [row for row in RENAMED if row[0] is not resonance.impedance_times]


@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize(
    ("fn", "before", "old", "new", "value"), BATCHED, ids=IDS[1:]
)
def test_batch_gives_the_new_keyword_through_a_partial(
    fn, before, old, new, value, times
):
    with pytest.raises(TypeError, match=re.escape(f"use {new}=")):
        msoaxon.batch(wrapped(fn, times), [], **{old: value})


@pytest.mark.parametrize(
    ("fn", "before", "old", "new", "value"), BATCHED, ids=IDS[1:]
)
def test_batch_gives_the_new_keyword_for_one_a_partial_holds(
    fn, before, old, new, value
):
    held = functools.partial(fn, **{old: value})
    with pytest.raises(TypeError, match=re.escape(f"use {new}=")):
        msoaxon.batch(held, [])
    with pytest.raises(TypeError, match=re.escape(f"use {new}=")):
        msoaxon.batch(functools.partial(held), [])


@pytest.mark.parametrize(
    ("quantity", "kw", "text"),
    [
        (
            lambda cell: 0,
            {"node": 3},
            "got an unexpected keyword argument 'node'",
        ),
        (Mine(), {"typo": 3}, "got an unexpected keyword argument 'typo'"),
        (
            functools.partial(resonance.soma_impedance),
            {"typo": 3},
            "missing a required argument: 'freq'",
        ),
        (
            functools.partial(resonance.soma_impedance),
            {"freq": 350.0, "typo": 3},
            "got an unexpected keyword argument 'typo'",
        ),
        (
            resonance.soma_impedance,
            {"freq": 350.0, "typo": 3},
            "got an unexpected keyword argument 'typo'",
        ),
    ],
    ids=["lambda", "instance", "partial", "partial, typo", "function, typo"],
)
def test_batch_leaves_every_other_refusal_as_it_was(quantity, kw, text):
    # main's type and text: a keyword of the caller's own function is no
    # removed keyword of msoaxon's, whatever its name
    with pytest.raises(TypeError, match=f"^{re.escape(text)}$"):
        msoaxon.batch(quantity, [], **kw)


def test_the_names_this_leaves_are_as_they_were():
    # JJ's decision of 24 Dec 2026 leaves these (#438)
    assert "f_res" in resonance.SubthresholdResonance._fields
    assert "f" in inspect.signature(coincidence.synaptic.SynParams).parameters
    assert coincidence.synaptic.SynParams(f=300.0).f == 300.0
    assert "amp" in inspect.signature(resonance.soma_impedance).parameters


@pytest.mark.repository("docs/migration-2.0.md")
@pytest.mark.parametrize(
    "row",
    [
        "`resonance.impedance_times(f=x)`",
        "`resonance.soma_impedance(cell, f=x)`",
        "`resonance.sine_threshold_current(cell, f=x)`",
        "`coincidence.spike_probability(cell, delays, amplitude=x)`",
    ],
)
def test_the_migration_guide_has_a_row_for_each_old_keyword(row):
    assert row in GUIDE.read_text(encoding="utf-8")


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    ("fn", "before", "old", "new", "value"), RENAMED[1:], ids=IDS[1:]
)
def test_batch_gives_the_new_keyword_at_one_worker_and_at_two(
    fn, before, old, new, value, workers
):
    given = {"delays": [0.0]} if fn is coincidence.spike_probability else {}
    with pytest.raises(TypeError, match=re.escape(f"use {new}=")):
        msoaxon.batch(
            fn, [Two(), Two()], workers=workers, **given, **{old: value}
        )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "scan",
    [resonance.subthreshold_resonance_scan, resonance.spike_resonance_scan],
)
def test_a_scan_refuses_an_old_f_at_one_worker_and_at_two(scan, workers):
    with pytest.raises(TypeError, match="freqs="):
        scan(Two(), f=1.0, workers=workers)


def test_batch_rows_by_the_new_keyword_are_the_same_at_two_workers():
    one, two = (
        msoaxon.batch(
            resonance.soma_impedance,
            [Two(), Multi()],
            workers=workers,
            freq=350.0,
        )
        for workers in (1, 2)
    )
    assert one == two
    assert [row["error"] for row in one] == [None, None]


# --- a keyword that equals an old name but is not a plain str ---------------
# Only a plain str is taken for the old name. Any other key, a NumPy string
# or an enum's member or a class of the caller's, gets what it got before
# the rename, when "f" was the function's own argument: that text.


class Header(enum.StrEnum):
    F = "f"


class Odd(str):
    __hash__ = str.__hash__

    def __eq__(self, other):
        return str.__eq__(self, other)

    def __repr__(self):
        return "<odd>"

    def __format__(self, spec):
        return "<formatted>"


class Raising(str):
    def lower(self):
        raise RuntimeError("lower called")


NOT_PLAIN = [np.str_("f"), Header.F, Odd("f"), Raising("f")]
NOT_PLAIN_IDS = ["numpy", "enum", "odd", "raising"]
SCANS = {
    resonance.subthreshold_resonance_scan: resonance.soma_impedance,
    resonance.spike_resonance_scan: resonance.sine_threshold_current,
}


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("scan", SCANS)
@pytest.mark.parametrize("key", NOT_PLAIN, ids=NOT_PLAIN_IDS)
def test_a_scan_leaves_a_key_that_is_not_a_plain_str_as_it_was(
    scan, workers, key
):
    text = f"{SCANS[scan].__name__}() got multiple values for argument {key!r}"
    with pytest.raises(TypeError, match=f"^{re.escape(text)}$"):
        scan(Two(), workers=workers, **{key: 350.0})


@pytest.mark.parametrize("fn", SCANS.values())
@pytest.mark.parametrize("key", NOT_PLAIN, ids=NOT_PLAIN_IDS)
def test_best_frequency_leaves_a_key_that_is_not_a_plain_str_as_it_was(fn, key):
    text = f"{fn.__name__}() got multiple values for argument {key!r}"
    with pytest.raises(TypeError, match=f"^{re.escape(text)}$"):
        resonance.best_frequency(
            fn, Two(), (280.0, 350.0), maximum=False, kw={key: 1.0}
        )


def test_impedance_times_has_the_wrapper_it_has_on_main_and_no_other():
    # main's numbers-only wrapper gives the new name for the old keyword
    # itself (#521): this pull request adds nothing around it, so what it
    # does with a key that is not a plain str is main's, whatever that is
    assert not hasattr(resonance.impedance_times.__wrapped__, "__wrapped__")


# --- nothing of the caller's runs to decide on a hint or to build one -------
# A key that is not a plain str is compared only as it was before the
# rename: with "model", "cell" and "f", in that order, and never with
# "freq" by this package's own code.


class Column(str):
    __hash__ = str.__hash__

    def __eq__(self, other):
        if other == "freq":
            raise RuntimeError("compared to freq")
        return str.__eq__(self, other)


class Recording(str):
    seen: list = []

    def __eq__(self, other):
        Recording.seen.append(("eq", str(other)))
        return str.__eq__(self, other)

    def __hash__(self):
        Recording.seen.append(("hash",))
        return str.__hash__(self)

    def __repr__(self):
        Recording.seen.append(("repr",))
        return str.__repr__(self)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("scan", SCANS)
def test_a_scan_does_not_compare_a_callers_key_with_the_new_name(scan, workers):
    text = f"{SCANS[scan].__name__}() got multiple values for argument 'f'"
    with pytest.raises(TypeError, match=f"^{re.escape(text)}$"):
        scan(Two(), workers=workers, **{Column("f"): 350.0})


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("fn", SCANS.values())
def test_best_frequency_does_not_compare_a_callers_key_with_the_new_name(
    fn, workers
):
    text = f"{fn.__name__}() got multiple values for argument 'f'"
    with pytest.raises(TypeError, match=f"^{re.escape(text)}$"):
        resonance.best_frequency(
            fn,
            Two(),
            (280.0, 350.0),
            maximum=True,
            kw={Column("f"): 350.0},
            workers=workers,
        )


@pytest.mark.parametrize("fn", SCANS.values())
def test_best_frequency_asks_of_a_callers_key_what_it_asked_before(fn):
    Recording.seen = []
    with pytest.raises(TypeError, match="multiple values"):
        resonance.best_frequency(
            fn, Two(), (280.0, 350.0), maximum=True, kw={Recording("f"): 1.0}
        )
    # main's own last four: no "freq" among them
    assert Recording.seen[-4:] == [
        ("eq", "model"),
        ("eq", "cell"),
        ("eq", "f"),
        ("repr",),
    ]
    assert ("eq", "freq") not in Recording.seen


class Separate(str):
    """A key that is no plain str's equal but has the hash of one."""

    log: list = []
    __hash__ = str.__hash__

    def __eq__(self, other):
        Separate.log.append(other)
        return type(other) is Separate and str.__eq__(self, other)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("scan", SCANS)
def test_a_scan_looks_up_no_name_among_the_callers_keys(scan, workers):
    # a lookup of "f" in the caller's dict would ask the other key, which
    # has the same hash, whether it is "f": once more than before the
    # rename, when the last things it was asked were these three
    given = {Separate("f"): 1.0, "f": 350.0}
    assert len(given) == 2
    Separate.log = []
    with pytest.raises(TypeError, match="freqs="):
        scan(Two(), workers=workers, **given)
    assert Separate.log[-3:] == ["model", "cell", "f"]
