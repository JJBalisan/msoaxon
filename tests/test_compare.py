"""msoaxon.Compare: models side by side, one table (#626).

Every number that a test expects is from a direct call of the search or
measure that Compare uses, or from the exact solution of a passive
compartment: never from Compare itself.
"""

import csv
import dataclasses
import math
import pickle

import numpy as np
import pytest
import test_cell as made

import msoaxon
from msoaxon import (
    _bisect,
    coincidence,
    comparison,
    measure,
    multi,
    somatic,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::msoaxon.NotAtRestWarning",
    "ignore::msoaxon.UnstableRestWarning",
)

# a passive compartment of 20 um by 20 um: 1 ms and 79.6 MOhm, exactly
G_PAS, CM, REST = 1e-3, 1.0, -68.0
MOHM = 1e-6 / (G_PAS * math.pi * 20.0 * 20.0 * 1e-8)
TAU_MS = CM * 1e-6 / G_PAS * 1e3
PASSIVE = msoaxon.Cell(
    sections=[{"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}],
    **{"Ra": 150.0, "cm": CM, "g_pas": G_PAS, "e_pas": REST, "v0": REST},
)
MODELS = {
    "multi": msoaxon.Multi(),
    "two": msoaxon.Two(),
    "passive": PASSIVE,
    "cell": made.small(),
    "quiet": msoaxon.Multi(model_type="passive"),
}
COMMON = comparison.COMMON
QUANTITIES = (
    *("input_resistance_mohm", "time_constant_ms"),
    *("threshold_pa", "spiked", "window_ms"),
)


@pytest.fixture(scope="module")
def table():
    return msoaxon.Compare(MODELS).run()


def test_three_and_more_models_give_one_table(table):
    assert {row.model for row in table.rows} == set(MODELS)
    for name in MODELS:
        own = [row for row in table.rows if row.model == name]
        assert {row.quantity for row in own} == set(QUANTITIES)
        # the passive numbers once, the others by each of the two rules
        assert len(own) == 2 + 2 * 3
        assert {row.inputs for row in own} == {"common"}


def test_a_row_has_a_finite_value_or_a_reason_never_neither(table):
    for row in table.rows:
        if row.value is None:
            assert len(row.reason) > 20, row
        else:
            assert math.isfinite(row.value) and row.reason == "", row


def test_each_number_says_its_spike_rule_and_its_input_scale(table):
    for row in table.rows:
        assert "area" in row.input_scale and "none" in row.input_scale
        passive = row.quantity in QUANTITIES[:2]
        assert row.spike_rule in (("none",) if passive else comparison.RULES)
        height = {"none": None, "paper": 10.0, "common": 23.5}
        assert row.criterion_mv == height[row.spike_rule]


@pytest.mark.parametrize("name", ["multi", "two"])
def test_a_paper_s_model_has_the_numbers_of_the_direct_calls(table, name):
    cell = MODELS[name]
    want = measure.passive_response(cell)
    assert table.row(name, "input_resistance_mohm").value == want.rin_steady
    assert table.row(name, "time_constant_ms").value == want.tau
    threshold = somatic.rheobase_current(cell)
    assert table.row(name, "threshold_pa", "paper").value == threshold
    spiked = somatic.step_response(cell, COMMON.step_pa).spiked
    assert spiked == (COMMON.step_pa >= threshold)
    assert table.row(name, "spiked", "paper").value == float(spiked)
    window = coincidence.coincidence_window(cell, COMMON.margin)
    assert 0.05 < window.width < 1.0
    assert table.row(name, "window_ms", "paper").value == window.width


def _rises(cell, column, amp):
    """Whether a 100 ms step lifts the column 23.5 mV above its start."""
    _, x = msoaxon.run(cell, "step", 5.0, 105.0, amp, 110.0)
    return x[:, column].max() - x[0, column] >= 23.5


@pytest.mark.parametrize(("name", "column"), [("multi", 2), ("two", 1)])
def test_the_common_rule_reads_a_paper_s_model_above_its_start(
    table, name, column
):
    cell = MODELS[name]
    want = _bisect.smallest_firing(
        lambda amp: _rises(cell, column, amp), 2000.0, 1e6, 1e-4
    )
    got = table.row(name, "threshold_pa", "common")
    assert got.value == pytest.approx(want, rel=3e-4)
    # the two rules are not one number: within 2 % here, not equal
    paper = table.row(name, "threshold_pa", "paper").value
    assert 1e-3 < abs(got.value / paper - 1.0) < 0.02
    spiked = table.row(name, "spiked", "common")
    assert spiked.value == float(_rises(cell, column, COMMON.step_pa))
    window = table.row(name, "window_ms", "common")
    assert window.value is None and "#634" in window.reason


def test_a_passive_cell_has_the_exact_resistance_and_time_constant(table):
    assert round(MOHM, 3) == 79.577
    rin = table.row("passive", "input_resistance_mohm").value
    assert rin == pytest.approx(MOHM, rel=1e-6)
    # the time to 1 - 1/e of the response, read off a grid: seen 1.5 us
    # late, and 5 us are allowed
    tau = table.row("passive", "time_constant_ms").value
    assert tau == pytest.approx(TAU_MS, abs=5e-3)


def test_a_cell_s_own_rule_is_the_common_one(table):
    cell = MODELS["cell"]
    spiked = somatic.step_response(cell, COMMON.step_pa).spiked
    assert spiked == _adds_a_spike(cell, 3, COMMON.step_pa)
    assert table.row("cell", "spiked", "common").value == float(spiked)
    got = table.row("cell", "threshold_pa", "common")
    assert got.value == somatic.rheobase_current(cell)
    assert got.value == somatic.rheobase_current(cell, criterion=23.5)
    window = coincidence.coincidence_window(cell, COMMON.margin).width
    assert table.row("cell", "window_ms", "common").value == window
    for quantity in QUANTITIES[2:]:
        none = table.row("cell", quantity, "paper")
        assert none.value is None and "no paper" in none.reason


KLT_ONLY = msoaxon.Cell(
    sections=[made.SOMA, made.AXON],
    **{"Ra": 150.0, "cm": 1.0, "g_pas": 5e-5, "e_pas": REST, "v0": REST},
    channels=[{"channel": made.F["klt"], "gbar": 0.015}],
    **{"ek": -90.0, "node": 4},
)
NO_SODIUM = dataclasses.replace(
    multi.LUMPED, g_na=np.zeros_like(multi.LUMPED.g_na)
)
# nothing in these can drive a spike: no channel whose gates move has a
# reversal above 0 mV
CANNOT = {
    "passive": PASSIVE,
    "passive, started above its rest": dataclasses.replace(PASSIVE, v0=-35.0),
    "klt only": KLT_ONLY,
    "quiet": MODELS["quiet"],
    "quiet, started above": msoaxon.Multi(model_type="passive", v0=-50.0),
    "sodium frozen": msoaxon.Multi(model_type="active-KLT+H"),
    "sodium of density 0": msoaxon.Multi(morph=NO_SODIUM),
    "two, passive": msoaxon.Two(model_type="passive"),
    # TwoCpt.m's spelling is Active-sodium: this one has no sodium
    "two, no sodium by its name": msoaxon.Two(model_type="active-sodium"),
    "two, sodium of 0": msoaxon.Two(params={"na1": 0.0, "gNa2": 0.0}),
}
BY_COMMON = comparison.Protocol(spike_rules=("common",))


@pytest.mark.parametrize("name", CANNOT)
def test_a_cell_with_nothing_to_drive_a_spike_has_the_reason(name):
    """No height fits every cell: 23.5 mV over 79.6 MOhm is 295 pA."""
    got = msoaxon.Compare({name: CANNOT[name]}).run(BY_COMMON)
    assert len(got.rows) == 5
    for quantity in QUANTITIES[2:]:
        row = got.row(name, quantity, "common")
        assert row.value is None, row
        assert row.reason == comparison._CANNOT_SPIKE, row
    assert "reversal above 0 mV" in comparison._CANNOT_SPIKE
    assert got.row(name, "input_resistance_mohm").value > 0.0


def test_the_passive_cell_would_pass_the_height_all_the_same():
    """Why the reason is needed: the plain definition gives a number."""
    passed = somatic.rheobase_current(PASSIVE)
    assert passed == pytest.approx(23.5 / MOHM * 1e3, rel=2e-4)


def _rise(cell, column, amp):
    _, x = msoaxon.run(cell, "step", 5.0, 105.0, amp, 110.0)
    return x[:, column].max() - x[0, column]


def _adds_a_spike(cell, column, amp):
    """Whether the column passes 23.5 mV above its start from 5 ms on."""
    t, x = msoaxon.run(cell, "step", 5.0, 105.0, amp, 110.0)
    above = x[:, column] - x[0, column] >= 23.5
    return bool(np.any(above[1:] & ~above[:-1] & (t[1:] >= 5.0)))


# the review's cells (p626): each has sodium, so each has the plain number
PLAIN = {
    "soma": (msoaxon.Multi(node=1), 0),
    "first of the AIS": (msoaxon.Multi(node=2), 1),
    "node 26": (msoaxon.Multi(node=26), 25),
    "last node": (msoaxon.Multi(node=45), 44),
    "long axon": (
        msoaxon.Multi(morph=multi.with_axon(internode_length=300), node=25),
        24,
    ),
    "weak sodium": (msoaxon.Two(params={"gNa2": 70.0}), 1),
    "low rest": (
        msoaxon.Multi(v0=-80.0, membrane={"rebalance_rest": True}),
        2,
    ),
}


@pytest.mark.parametrize("name", PLAIN)
def test_a_cell_with_sodium_has_the_plain_number(name):
    """The smallest step that lifts `node` 23.5 mV above its start."""
    cell, column = PLAIN[name]
    got = msoaxon.Compare({name: cell}).run(BY_COMMON)
    for row in got.rows:
        assert "ZeroDivisionError" not in row.reason, row
    threshold = got.row(name, "threshold_pa", "common")
    assert threshold.reason == "" and math.isfinite(threshold.value)
    assert _rise(cell, column, threshold.value * (1.0 + 2e-4)) >= 23.5
    assert _rise(cell, column, threshold.value * (1.0 - 2e-4)) < 23.5
    spiked = got.row(name, "spiked", "common")
    assert spiked.value == float(_adds_a_spike(cell, column, COMMON.step_pa))
    assert spiked.value == float(COMMON.step_pa >= threshold.value)


@pytest.mark.parametrize("v0", [-85.0, -68.0])
def test_a_cell_with_a_low_rest_has_its_search_s_number(v0):
    cell = made.small(e_pas=-85.0, v0=v0)
    got = msoaxon.Compare({"low": cell}).run(BY_COMMON)
    threshold = got.row("low", "threshold_pa", "common")
    assert threshold.value == somatic.rheobase_current(cell)
    spiked = somatic.step_response(cell, COMMON.step_pa).spiked
    assert got.row("low", "spiked", "common").value == float(spiked)


def test_the_search_tries_the_largest_step_itself():
    """Doubling from 2000 pA stops at 512 000: the limit is 1e6 pA."""
    cell = msoaxon.Multi(membrane={"soma_klt_scale": 80000})
    assert _rise(cell, 2, 512e3) < 23.5 <= _rise(cell, 2, 1e6)
    got = msoaxon.Compare({"stiff": cell}).run(BY_COMMON)
    threshold = got.row("stiff", "threshold_pa", "common")
    assert 512e3 < threshold.value <= 1e6
    assert _rise(cell, 2, threshold.value * (1.0 + 2e-4)) >= 23.5
    assert _rise(cell, 2, threshold.value * (1.0 - 2e-4)) < 23.5


def test_the_reason_of_no_threshold_names_the_largest_step_tried(
    monkeypatch,
):
    monkeypatch.setattr(comparison, "_CEILING_PA", 100.0)
    got = msoaxon.Compare({"two": MODELS["two"]}).run()
    for rule in comparison.RULES:
        row = got.row("two", "threshold_pa", rule)
        assert row.value is None
        assert "100 pA, the largest step tried" in row.reason


EARLY = msoaxon.Multi(v0=-63.0, node=10, model_type="active-sodium")
# a Cell that fires by itself: its leak pulls it up to -40 mV
SPONTANEOUS = made.small(
    e_pas=-40.0, channels=made.GIVEN["channels"][:2], ek=None
)


@pytest.mark.parametrize(("step_pa", "spiked"), [(4000.0, 1.0), (1.0, 0.0)])
def test_spiked_by_the_common_rule_needs_no_threshold(step_pa, spiked):
    """A Multi that fires at 0.8 ms with no input: only a new spike."""
    assert somatic.step_response(EARLY, step_pa).spiked == bool(spiked)
    # node 10 rises above its start again every 1.65 ms with no input:
    # by the common rule a spike starts after 5 ms at any step
    assert _adds_a_spike(EARLY, 9, step_pa)
    assert _rise(EARLY, 9, step_pa) > 23.5  # the spike before the step
    both = comparison.Protocol(step_pa=step_pa)
    got = msoaxon.Compare({"early": EARLY}).run(both)
    assert got.row("early", "spiked", "paper").value == spiked
    assert got.row("early", "spiked", "common").value == 1.0
    for rule in comparison.RULES:
        threshold = got.row("early", "threshold_pa", rule)
        assert threshold.reason.startswith("FiresWithoutInputError")
    assert "#634" in got.row("early", "window_ms", "common").reason


def test_a_cell_that_fires_by_itself_has_its_spiked_row():
    with pytest.raises(msoaxon.FiresWithoutInputError):
        somatic.rheobase_current(SPONTANEOUS)
    # its one spike is at 2.4 ms, before the step: not counted
    assert _rise(SPONTANEOUS, 3, COMMON.step_pa) > 23.5
    assert not _adds_a_spike(SPONTANEOUS, 3, COMMON.step_pa)
    got = msoaxon.Compare({"own": SPONTANEOUS}).run(BY_COMMON)
    assert got.row("own", "spiked", "common").value == 0.0
    threshold = got.row("own", "threshold_pa", "common")
    assert threshold.reason.startswith("FiresWithoutInputError")


def test_spiked_is_a_spike_that_the_step_adds():
    """A cell that fires with no input: 1 only with a spike after 5 ms."""
    early = msoaxon.Multi(v0=-63.0, node=10, model_type="active-sodium")
    assert not somatic.step_response(early, 0.0).spiked
    assert somatic.step_response(early, COMMON.step_pa).spiked
    only = comparison.Protocol(spike_rules=("paper",))
    got = msoaxon.Compare({"early": early}).run(only)
    assert got.row("early", "spiked", "paper").value == 1.0
    weak = comparison.Protocol(spike_rules=("paper",), step_pa=1.0)
    got = msoaxon.Compare({"early": early}).run(weak)
    assert got.row("early", "spiked", "paper").value == 0.0


def test_a_model_without_a_threshold_gives_the_reason(table):
    assert somatic.rheobase_current(MODELS["quiet"]) == math.inf
    threshold = table.row("quiet", "threshold_pa", "paper")
    assert threshold.value is None
    assert "1e+06 pA, the largest step tried" in threshold.reason
    window = table.row("quiet", "window_ms", "paper")
    assert window.value is None and "no pair of EPSGs" in window.reason
    assert table.row("quiet", "spiked", "paper").value == 0.0
    assert table.row("quiet", "input_resistance_mohm").value > 0.0


def test_one_model_that_fails_does_not_lose_the_others(table):
    models = {
        "broken": msoaxon.Multi(node=1),
        "no cell": "a word",
        "two": MODELS["two"],
    }
    got = msoaxon.Compare(models).run()
    for row in got.rows:
        if row.model == "two":
            same = table.row("two", row.quantity, row.spike_rule)
            assert row == same
    no_test = got.row("broken", "threshold_pa", "paper")
    assert no_test.value is None
    assert "ValueError: Multi(node=1) has no spike test" in no_test.reason
    assert got.row("broken", "input_resistance_mohm").value > 0.0
    for row in got.rows:
        if row.model == "no cell":
            assert row.value is None and "Error" in row.reason


def test_a_search_s_error_names_the_search_s_call():
    """A cell that fires with no input: the call to paste is the search's."""
    early = msoaxon.Multi(v0=-63.0, node=10, model_type="active-sodium")
    with pytest.raises(msoaxon.FiresWithoutInputError) as raised:
        somatic.rheobase_current(early)
    only = comparison.Protocol(spike_rules=("paper",))
    got = msoaxon.Compare({"early": early}).run(only)
    threshold = got.row("early", "threshold_pa", "paper")
    assert threshold.value is None
    first = str(raised.value).splitlines()[0]
    assert threshold.reason == f"FiresWithoutInputError: {first}"
    assert "somatic.rheobase_current(Multi(v0=-63.0" in threshold.reason
    window = got.row("early", "window_ms", "paper")
    assert "coincidence.coincidence_window(Multi(v0=-63.0" in window.reason


def test_each_model_may_have_its_paper_s_own_inputs():
    own = {
        "multi": comparison.Protocol(name="of multi", margin=0.1),
        "two": comparison.Protocol(
            name="of two", step_pa=3000.0, small_step_pa=-5.0
        ),
    }
    models = {name: MODELS[name] for name in own}
    got = msoaxon.Compare(models).run(own)
    assert {(r.model, r.inputs) for r in got.rows} == {
        ("multi", "of multi"),
        ("two", "of two"),
    }
    wide = coincidence.coincidence_window(models["multi"], 0.1).width
    assert got.row("multi", "window_ms", "paper").value == wide
    assert got.row("two", "spiked", "paper").value == 0.0
    rin = measure.passive_response(models["two"], amp=-5.0).rin_steady
    assert got.row("two", "input_resistance_mohm").value == rin


def test_only_the_rules_asked_for_are_run():
    only = comparison.Protocol(spike_rules=("paper",))
    got = msoaxon.Compare({"two": MODELS["two"]}).run(only)
    assert {row.spike_rule for row in got.rows} == {"none", "paper"}
    assert len(got.rows) == 5


def test_the_table_is_written_as_csv(table, tmp_path):
    path = tmp_path / "table.csv"
    table.to_csv(path)
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file, strict=True))
    assert tuple(rows[0]) == comparison.CSV_COLUMNS
    assert len(rows) == 1 + len(table.rows)
    for line, row in zip(rows[1:], table.rows, strict=True):
        assert all(line[:3]) and line[:3] == [
            row.model,
            row.inputs,
            row.quantity,
        ]
        if row.value is None:
            assert line[3] == "none" and line[7] == row.reason
        else:
            assert float(line[3]) == row.value and line[7] == ""
    # line feeds only, on every system
    assert b"\r" not in path.read_bytes()
    with pytest.raises(ValueError, match=r"must end in \.csv") as no:
        table.to_csv(tmp_path / "table.txt")
    assert "Comparison.to_csv" in str(no.value)
    assert "save and load" not in str(no.value)


def test_the_table_reads_as_text(table):
    text = str(table)
    lines = text.splitlines()
    assert len(lines) == 1 + len(table.rows)
    assert "threshold_pa" in text and "the largest step tried" in text
    assert repr(np.float64(1.0)) not in text


@pytest.mark.parametrize(
    ("models", "protocol", "match"),
    [
        ({}, COMMON, "at least one model"),
        ([MODELS["two"]], COMMON, "a dict"),
        ({"two": MODELS["two"]}, {"multi": COMMON}, "no inputs for 'two'"),
        ({"two": MODELS["two"]}, "common", "a Protocol"),
        ({3: MODELS["two"]}, COMMON, "text"),
        ({"": MODELS["two"]}, COMMON, "name"),
        ({"a\nb": MODELS["two"]}, COMMON, "one line"),
    ],
)
def test_what_is_no_table_to_make_is_refused(models, protocol, match):
    with pytest.raises((ValueError, TypeError), match=match):
        msoaxon.Compare(models).run(protocol)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"spike_rules": ("paper", "mine")}, "spike_rules"),
        ({"spike_rules": ()}, "spike_rules"),
        ({"spike_rules": ("paper", "paper")}, "twice"),
        ({"spike_rules": 123}, "spike_rules"),
        ({"spike_rules": None}, "spike_rules"),
        ({"spike_rules": "paper"}, "spike_rules"),
        ({"name": ""}, "name"),
        ({"name": "a\nb"}, "one line"),
        ({"small_step_pa": 0.0}, "small_step_pa"),
        ({"small_step_pa": math.nan}, "small_step_pa"),
        ({"step_pa": math.nan}, "step_pa"),
        ({"step_pa": math.inf}, "step_pa"),
        ({"step_pa": True}, "step_pa"),
        ({"margin": math.nan}, "margin"),
        ({"margin": 0.0}, "margin"),
        ({"margin": -0.1}, "margin"),
        ({"epsg_tau_ms": (math.nan, 0.5)}, "epsg_tau"),
        ({"epsg_tau_ms": (0.5, 0.5)}, "epsg_tau"),
        ({"epsg_tau_ms": 0.5}, "epsg_tau"),
        ({"epsg_tau_ms": (0.1, 0.2, 0.3)}, "epsg_tau"),
        ({"max_delay_ms": -1.0}, "max_delay_ms"),
        ({"max_delay_ms": math.nan}, "max_delay_ms"),
        ({"max_delay_ms": math.inf}, "max_delay_ms"),
    ],
)
def test_a_protocol_is_checked_when_it_is_made(changes, match):
    with pytest.raises((ValueError, TypeError), match=match):
        comparison.Protocol(**changes)


def test_a_wrong_number_is_refused_also_where_no_measure_takes_it():
    """A Multi has no window by the common rule: nothing would say."""
    with pytest.raises(ValueError, match="margin"):
        comparison.Protocol(spike_rules=("common",), margin=math.nan)


def test_a_list_of_rules_is_kept_as_a_tuple():
    rules = comparison.Protocol(spike_rules=["common", "paper"])
    assert rules.spike_rules == ("common", "paper")


def test_every_model_has_its_inputs_before_the_first_run(monkeypatch):
    runs = []
    monkeypatch.setattr(
        measure, "passive_response", lambda *a, **kw: runs.append(a)
    )
    models = {"two": MODELS["two"], "multi": MODELS["multi"]}
    with pytest.raises(ValueError, match="no inputs for 'multi'"):
        msoaxon.Compare(models).run({"two": COMMON})
    with pytest.raises(TypeError, match="a Protocol"):
        msoaxon.Compare(models).run({"two": COMMON, "multi": "common"})
    assert runs == []


def test_the_window_has_the_protocol_s_epsg():
    tau = (0.2, 0.4)
    assert tau != COMMON.epsg_tau_ms
    two = MODELS["two"]
    want = coincidence.coincidence_window(two, COMMON.margin, epsg_tau=tau)
    usual = coincidence.coincidence_window(two, COMMON.margin)
    assert abs(want.width - usual.width) > 1e-3
    own = comparison.Protocol(spike_rules=("paper",), epsg_tau_ms=tau)
    got = msoaxon.Compare({"two": two}).run(own)
    assert got.row("two", "window_ms", "paper").value == want.width


def test_a_window_wider_than_was_tried_has_that_reason():
    """0.2 ms wide: 0.05 ms apart the pair still fires the model."""
    two = MODELS["two"]
    short = coincidence.coincidence_window(two, COMMON.margin, max_delay=0.05)
    assert math.isnan(short.width) and math.isfinite(short.threshold)
    own = comparison.Protocol(spike_rules=("paper",), max_delay_ms=0.05)
    row = (
        msoaxon.Compare({"two": two}).run(own).row("two", "window_ms", "paper")
    )
    assert row.value is None
    assert "still fires the model 0.05 ms apart" in row.reason


def test_the_names_are_where_the_docs_say():
    assert "Compare" in msoaxon.__all__
    assert msoaxon.Compare is comparison.Compare


# One object, many comparisons (the owner's wish, 2 January 2027)

PAPER = comparison.Protocol(spike_rules=("paper",))
STRONG = comparison.Protocol(
    name="strong", step_pa=5000.0, spike_rules=("paper",)
)


@pytest.fixture(scope="module")
def pair():
    return msoaxon.Compare({"two": MODELS["two"], "multi": MODELS["multi"]})


def test_one_object_gives_many_comparisons_of_the_same_models(pair, table):
    usual, strong = pair.run(PAPER), pair.run(STRONG)
    for name in ("two", "multi"):
        same = table.row(name, "threshold_pa", "paper")
        assert usual.row(name, "threshold_pa", "paper") == same
        got = strong.row(name, "threshold_pa", "paper")
        assert got.value == same.value and got.inputs == "strong"
    # nothing is kept from a run: the same again gives the same rows
    assert pair.run(PAPER) == usual
    assert [row.model for row in usual.rows[::5]] == ["two", "multi"]


def test_with_no_inputs_given_the_comparison_is_the_common_one(table):
    assert msoaxon.Compare(MODELS).run(COMMON) == table


def test_the_object_keeps_the_models_it_was_given():
    given = {"two": MODELS["two"]}
    models = msoaxon.Compare(given)
    given["multi"] = MODELS["multi"]
    del given["two"]
    assert models.models == (("two", MODELS["two"]),)
    assert {row.model for row in models.run(PAPER).rows} == {"two"}


def test_the_models_are_checked_when_the_object_is_made():
    with pytest.raises(ValueError, match="at least one model"):
        msoaxon.Compare({})
    with pytest.raises(TypeError, match="a dict"):
        msoaxon.Compare([MODELS["two"]])
    with pytest.raises(ValueError, match="one line"):
        msoaxon.Compare({"a\nb": MODELS["two"]})


def test_the_object_is_a_plain_value(pair):
    same = msoaxon.Compare({"two": MODELS["two"], "multi": MODELS["multi"]})
    assert pair == same and hash(pair) == hash(same)
    other = msoaxon.Compare({"multi": MODELS["multi"], "two": MODELS["two"]})
    assert pair != other  # another order is another table
    assert pickle.loads(pickle.dumps(pair)) == pair  # noqa: S301
    assert repr(pair).startswith("Compare({'two': Two(")
    names = {"Compare": msoaxon.Compare, "Two": msoaxon.Two}
    assert eval(repr(pair), {**names, "Multi": msoaxon.Multi}) == pair  # noqa: S307
    with pytest.raises(dataclasses.FrozenInstanceError):
        pair.models = ()


def test_comparisons_go_side_by_side_in_one_table(pair, tmp_path):
    usual, strong = pair.run(PAPER), pair.run(STRONG)
    both = usual + strong
    assert type(both) is comparison.Comparison
    assert both.rows == usual.rows + strong.rows
    # the label of a comparison is the name of its inputs
    assert {row.inputs for row in both.rows} == {"common", "strong"}
    got = both.row("two", "spiked", "paper", inputs="strong")
    assert got == strong.row("two", "spiked", "paper")
    assert both.row("two", "spiked", "paper", inputs="common") in usual.rows
    with pytest.raises(ValueError, match="inputs="):
        both.row("two", "spiked", "paper")
    with pytest.raises(KeyError):
        both.row("two", "spiked", "paper", inputs="weak")
    path = tmp_path / "both.csv"
    both.to_csv(path)
    with path.open(encoding="utf-8", newline="") as file:
        lines = list(csv.reader(file, strict=True))
    assert [line[1] for line in lines[1:]] == [r.inputs for r in both.rows]
    assert len(str(both).splitlines()) == 1 + len(both.rows)


def test_two_comparisons_with_one_label_are_not_joined(pair):
    usual = pair.run(PAPER)
    with pytest.raises(ValueError, match="its own name"):
        usual + usual
    with pytest.raises(TypeError):
        usual + usual.rows
    # other models with the same inputs are other rows
    more = msoaxon.Compare({"passive": PASSIVE}).run(PAPER)
    assert len((usual + more).rows) == len(usual.rows) + len(more.rows)


def test_the_function_form_is_gone():
    assert not hasattr(msoaxon, "compare")
    assert not hasattr(comparison, "compare")
