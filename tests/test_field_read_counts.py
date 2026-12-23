"""A call reads each field of a caller's input object once (#431).

The table is tests/field_read_counts.py: every public function that takes
a SynParams, events, an Inhibition, a PairSource, a Fixed or a Relative,
given objects whose fields count their readings.
tests/field_read_counts_main.json is what that script wrote on `main`
(51451386), for the comparison.
"""

import json
import pathlib

import field_read_counts as table
import numpy as np
import pytest

from msoaxon import Multi, Two, synaptic
from msoaxon.synaptic import SynParams

MAIN = json.loads(
    pathlib.Path(__file__)
    .with_name("field_read_counts_main.json")
    .read_text(encoding="utf-8")
)


def test_the_table_is_the_one_that_was_run_on_main():
    assert sorted(MAIN) == sorted(table.CASES)


@pytest.mark.parametrize("name", sorted(table.CASES))
def test_a_call_reads_each_field_once_for_each_object(name):
    found = table.outcome(name)
    # as_source hands a source back as it is, unread, as on main
    assert found["reads"] or not MAIN[name]["reads"]
    for field, reads in found["reads"].items():
        made = found["made"][field.split(".")[0]]
        # once for each object that the caller or its source made
        assert reads == made, (field, reads, made)
        # and so not more often than main, where main read the field at
        # all (main did not read a field that it did not use; here it is
        # read once, into the copy that is checked)
        before = MAIN[name]["reads"].get(field, 0)
        assert reads <= max(before, made), (field, reads, before)
    if "error" not in MAIN[name]:
        assert "error" not in found, found["error"]


def test_main_read_most_fields_more_than_once():
    # what the comparison is against: not a claim about this version
    over = [
        (name, field)
        for name, case in MAIN.items()
        for field, reads in case["reads"].items()
        if reads > case["made"][field.split(".")[0]]
    ]
    assert len(over) == 543


class Changing(SynParams):
    """A SynParams whose freq is 200 at the first reading, then 350."""

    reads = 0

    @property
    def freq(self):
        type(self).reads += 1
        return 200.0 if type(self).reads == 1 else 350.0

    @freq.setter
    def freq(self, value):
        pass


def test_synaptic_computes_with_its_one_reading_of_a_derived_syn():
    syn = Changing(t_end=2.0)
    Changing.reads = 0
    got = synaptic.synaptic(syn)
    assert Changing.reads == 1
    want = synaptic.synaptic(SynParams(t_end=2.0, freq=200.0))
    other = synaptic.synaptic(SynParams(t_end=2.0, freq=350.0))
    assert all(np.array_equal(g, w) for g, w in zip(got, want, strict=True))
    assert not np.array_equal(got[1], other[1])


class Growing:
    """Like an Event; its g is 3 nS at the first reading, then 200 nS."""

    t, node, e_rev = 0.3, 1, 0.0
    tau = synaptic.Event(0.3, 1, 3.0).tau

    def __init__(self):
        self.reads = 0

    @property
    def g(self):
        self.reads += 1
        return 3.0 if self.reads == 1 else 200.0


@pytest.mark.parametrize("cell", [Two, Multi])
def test_a_run_computes_with_its_one_reading_of_events_set_later(cell):
    def trace(event):
        syn = SynParams()
        syn.events = [event]
        return table.run(cell, "Events", syn)

    event = Growing()
    got = trace(event)
    assert event.reads == 1
    want = trace(synaptic.Event(0.3, 1, 3.0))
    other = trace(synaptic.Event(0.3, 1, 200.0))
    assert np.array_equal(got[0], want[0])
    assert not np.array_equal(got[0], other[0])
