"""msoaxon.compare: models side by side, one table (#626).

Every number that a test expects is from a direct call of the search or
measure that compare uses, or from the exact solution of a passive
compartment: never from compare itself.
"""

import csv
import math

import numpy as np
import pytest
import test_cell as made

import msoaxon
from msoaxon import _bisect, coincidence, comparison, measure, somatic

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
    return msoaxon.compare(MODELS)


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
    got = table.row("cell", "threshold_pa", "common")
    assert got.value == somatic.rheobase_current(cell)
    assert got.value == somatic.rheobase_current(cell, criterion=23.5)
    window = coincidence.coincidence_window(cell, COMMON.margin).width
    assert table.row("cell", "window_ms", "common").value == window
    for quantity in QUANTITIES[2:]:
        none = table.row("cell", quantity, "paper")
        assert none.value is None and "no paper" in none.reason


def test_the_common_rule_counts_a_passive_rise_as_a_spike(table):
    """No height fits every cell: 23.5 mV over 79.6 MOhm is 295 pA."""
    got = table.row("passive", "threshold_pa", "common").value
    assert got == pytest.approx(23.5 / MOHM * 1e3, rel=2e-4)


def test_a_model_without_a_threshold_gives_the_reason(table):
    assert somatic.rheobase_current(MODELS["quiet"]) == math.inf
    threshold = table.row("quiet", "threshold_pa", "paper")
    assert threshold.value is None
    assert "no step up to 1e+06 pA" in threshold.reason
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
    got = msoaxon.compare(models)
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
    got = msoaxon.compare({"early": early}, only)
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
    got = msoaxon.compare(models, own)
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
    got = msoaxon.compare({"two": MODELS["two"]}, only)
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
    with pytest.raises(ValueError, match=r"must end in \.csv"):
        table.to_csv(tmp_path / "table.txt")


def test_the_table_reads_as_text(table):
    text = str(table)
    lines = text.splitlines()
    assert len(lines) == 1 + len(table.rows)
    assert "threshold_pa" in text and "no step up to" in text
    assert repr(np.float64(1.0)) not in text


@pytest.mark.parametrize(
    ("models", "protocol", "match"),
    [
        ({}, COMMON, "at least one model"),
        ([MODELS["two"]], COMMON, "a dict"),
        ({"two": MODELS["two"]}, {"multi": COMMON}, "no inputs for 'two'"),
        ({"two": MODELS["two"]}, "common", "a Protocol"),
        ({3: MODELS["two"]}, COMMON, "text"),
    ],
)
def test_what_is_no_table_to_make_is_refused(models, protocol, match):
    with pytest.raises((ValueError, TypeError), match=match):
        msoaxon.compare(models, protocol)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"spike_rules": ("paper", "mine")}, "spike_rules"),
        ({"spike_rules": ()}, "spike_rules"),
        ({"name": ""}, "name"),
    ],
)
def test_a_protocol_is_checked_when_it_is_made(changes, match):
    with pytest.raises(ValueError, match=match):
        comparison.Protocol(**changes)


def test_the_names_are_where_the_docs_say():
    assert "compare" in msoaxon.__all__
    assert msoaxon.compare is comparison.compare
