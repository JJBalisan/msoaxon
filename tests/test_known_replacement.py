"""A refused call of 1.x gets what replaces it, and no guess beside it.

From the last review before 2.0.0rc1: the order of 1.14.0 for the two
functions that 2.0.0 turned round, a "Did you mean" after a sentence that
already names the new keyword, and two keywords without their sentence.
Only refused calls are looked at here; the error types are the ones the
same calls gave before.
"""

import re

import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _checks,
    _dispatch,
    _removed,
    coincidence,
    multi,
    resonance,
    somatic,
    threshold,
    two,
)

HALF = coincidence.Relative(0.5)
SWEEP = ("step", 1, 3, 10.0, 5000.0)


@pytest.fixture(autouse=True)
def no_run(monkeypatch):
    def ran(*_a, **_kw):
        pytest.fail("a model ran before the call was refused")

    monkeypatch.setattr(_dispatch, "_run", ran)


def said(call, kind=TypeError):
    with pytest.raises(kind) as caught:
        call()
    assert type(caught.value) is kind
    return str(caught.value)


# --- the order of 1.14.0 -----------------------------------------------------


def turned(name, second):
    return (
        f"{name}() takes the cell first in msoaxon 2.0: the order of its "
        f"first two arguments changed. Write coincidence.{name}(cell, "
        f"{second}) (see {_removed.GUIDE})"
    )


CRITERION = turned("spike_criterion", "criterion")
TARGET = turned("calibrated_gna2", "target")


class MyTwo(Two):
    """A cell class of the caller's."""


@pytest.mark.parametrize("cell", [Two(), Multi(), MyTwo()])
@pytest.mark.parametrize("criterion", [4, 4.0, HALF])
def test_spike_criterion_in_the_old_order_says_the_new(criterion, cell):
    text = said(
        lambda: coincidence.spike_criterion(criterion, cell),
        _checks.NotPlainError,
    )
    assert text == CRITERION
    text = said(
        lambda: coincidence.spike_criterion(criterion, cell, input_node=1),
        _checks.NotPlainError,
    )
    assert text == CRITERION


def test_calibrated_gna2_in_the_old_order_says_the_new():
    text = said(
        lambda: coincidence.calibrated_gna2(48.0, Two(node=3)),
        _checks.NotPlainError,
    )
    assert text == TARGET


def test_the_old_order_with_the_cell_by_name_says_the_new():
    # 1.14.0 took this too; Python's own text is about 'cell' given twice
    text = said(lambda: coincidence.spike_criterion(HALF, cell=Two()))
    assert text == CRITERION
    text = said(lambda: coincidence.calibrated_gna2(48.0, cell=Two()))
    assert text == TARGET


@pytest.mark.parametrize(
    ("call", "start"),
    [
        # two cells: the order is right, the criterion is not a number
        (
            lambda: coincidence.spike_criterion(Two(), Two()),
            "criterion must be a number, got a msoaxon.models.Two object",
        ),
        (
            lambda: coincidence.spike_criterion(4.0, "two"),
            "criterion must be a number, got 'two'",
        ),
        # a function whose order is what it was in 1.14.0
        (
            lambda: coincidence.coincident_threshold(0.0, Two()),
            "delay must be a number, got a msoaxon.models.Two object",
        ),
    ],
)
def test_another_refusal_says_nothing_of_the_order(call, start):
    text = said(call, _checks.NotPlainError)
    assert text.startswith(start)
    assert "order" not in text


def test_a_cell_given_twice_says_nothing_of_the_order():
    for call in (
        lambda: coincidence.spike_criterion(Two(), cell=Two()),
        lambda: coincidence.spike_criterion(4.0, cell=Two(), criterion=4.0),
        lambda: coincidence.spike_criterion(4.0, cell="two"),
    ):
        assert "got multiple values for argument 'cell'" in said(call)


class Asked:
    """An object that must not be asked what class it is."""

    @property
    def __class__(self):
        pytest.fail("the check ran the caller's code")


def test_the_order_is_told_by_the_type_alone():
    for first, second in ((4.0, Asked()), (Asked(), Asked())):
        text = said(
            lambda a=first, b=second: coincidence.spike_criterion(a, b),
            _checks.NotPlainError,
        )
        assert text.startswith("criterion must be a number")


# --- a known replacement, and no guess ---------------------------------------

RUN = {"start": 5.0, "stop": 10.0, "node": 3, "t_end": 12.0, "v0": -68.0}
MODEL = {**RUN, "amp": 60.0, "model_type": "active-full", "input_node": 1}
# (call, the old keyword). The run's, itd_tuning's and the scan's texts are
# made elsewhere and had no guess: they stay so
GUESSED = {
    "mso_axon stim_type": (
        lambda: multi.mso_axon(stim_type="EPSG", **MODEL),
        "stim_type",
    ),
    "two_cpt stim_type": (
        lambda: two.two_cpt(stim_type="EPSG", **MODEL),
        "stim_type",
    ),
    "coincident_threshold model": (
        lambda: coincidence.coincident_threshold(Two(), 0.0, model="two"),
        "model",
    ),
    "run node": (
        lambda: msoaxon.run(Two(), "step", 5.0, 10.0, 60.0, 12.0, node=3),
        "node",
    ),
    "itd_tuning mem": (
        lambda: coincidence.itd_tuning(Two(), [0.0], n_trials=1, mem={}),
        "mem",
    ),
    "scan mem": (
        lambda: resonance.subthreshold_resonance_scan(
            Two(), freqs=(300.0,), workers=1, mem={}
        ),
        "mem",
    ),
    "halving_threshold mode": (
        lambda: threshold.halving_threshold(*SWEEP, mode="exact"),
        "mode",
    ),
}


@pytest.mark.parametrize("case", GUESSED)
def test_a_known_replacement_stands_without_a_guess(case):
    call, old = GUESSED[case]
    text = said(call)
    assert f"got an unexpected keyword argument {old!r}. {old}= was " in text
    assert "Did you mean" not in text
    # the keywords follow the sentence at once
    assert f"(see {_removed.GUIDE}). The keywords are: " in text


def test_the_keywords_after_a_known_replacement_are_in_their_order():
    text = said(GUESSED["coincident_threshold model"][0])
    assert text.endswith(
        "The keywords are: cell, delay, epsg_tau, rel_tol, guess, ceiling, "
        "input_node, input_node2, criterion, events, max_step."
    )


def test_a_mistyped_keyword_keeps_its_guess():
    text = said(
        lambda: coincidence.coincident_threshold(Two(), 0.0, criterio=5.0)
    )
    assert "Did you mean 'criterion'? The keywords are: criterion, " in text


# --- the two keywords without a sentence -------------------------------------


@pytest.mark.parametrize("mode", ["exact", "native", None])
def test_halving_threshold_says_what_became_of_mode(mode):
    text = said(lambda: threshold.halving_threshold(*SWEEP, mode=mode))
    assert text.startswith(
        "halving_threshold() got an unexpected keyword argument 'mode'. "
        "mode= was removed in msoaxon 2.0; leave it out: native is the only "
        f"mode (see {_removed.GUIDE}). The keywords are: "
    )


def test_halving_threshold_says_no_other_keyword_of_a_cell_was_removed():
    # it takes no cell: "set it on the cell you pass" would mislead
    text = said(lambda: threshold.halving_threshold(*SWEEP, v0=-60.0))
    assert "removed" not in text


WHOLE = (
    "ap_amplitude() got an unexpected keyword argument 'stop_on_spike'. "
    "stop_on_spike= was removed in msoaxon 2.0; this function needs the "
    "whole spike, which a stop on a spike would cut short "
    f"(see {_removed.GUIDE})."
)


@pytest.mark.parametrize("value", [10.0, None])
def test_ap_amplitude_says_why_it_takes_no_stop_on_spike(value):
    text = said(
        lambda: somatic.ap_amplitude(Two(), 5000.0, stop_on_spike=value)
    )
    assert re.match(re.escape(WHOLE) + " The keywords are: cell, amp, ", text)
    # batch's binding refuses it before a cell is measured
    text = said(
        lambda: msoaxon.batch(
            somatic.ap_amplitude, [Two()], amp=5000.0, stop_on_spike=value
        )
    )
    assert text == WHOLE
