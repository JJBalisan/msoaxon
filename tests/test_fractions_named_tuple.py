"""initiation.Fractions is a named tuple, as the other results are (#438).

It was a frozen dataclass. The fields, their order and the `distal`
property are as they were; what a named tuple gives is new: unpacking,
indexing, `_replace`, `_asdict`, equality with a tuple, and its fields as
columns of a row of msoaxon.batch.
"""

import copy
import dataclasses
import math
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, initiation

FIELDS = ("n_spikes", "ais", "node1", "node2", "other")
SOME = initiation.Fractions(8, 0.5, 0.25, 0.125, 0.125)
EMPTY = initiation.site_fractions([])


def test_it_is_a_named_tuple_with_the_fields_in_their_order():
    assert isinstance(SOME, tuple)
    assert initiation.Fractions._fields == FIELDS
    assert not dataclasses.is_dataclass(SOME)
    assert msoaxon.Fractions is initiation.Fractions


def test_it_is_made_by_position_and_by_name():
    by_name = initiation.Fractions(
        n_spikes=8, ais=0.5, node1=0.25, node2=0.125, other=0.125
    )
    assert by_name == SOME
    assert repr(SOME) == (
        "Fractions(n_spikes=8, ais=0.5, node1=0.25, node2=0.125, other=0.125)"
    )


def test_the_fields_and_distal_read_as_before():
    assert (SOME.n_spikes, SOME.ais, SOME.node1) == (8, 0.5, 0.25)
    assert (SOME.node2, SOME.other) == (0.125, 0.125)
    assert SOME.distal == 0.375  # node 1 and node 2


def test_it_unpacks_indexes_and_has_a_length():
    n_spikes, ais, node1, node2, other = SOME
    assert (n_spikes, ais, node1, node2, other) == (8, 0.5, 0.25, 0.125, 0.125)
    assert SOME[0] == 8 and SOME[-1] == 0.125 and len(SOME) == 5
    assert SOME[1:3] == (0.5, 0.25)


def test_replace_and_asdict():
    assert SOME._replace(ais=0.75).ais == 0.75
    assert SOME._replace(ais=0.75).n_spikes == 8
    assert SOME._asdict() == dict(zip(FIELDS, SOME, strict=True))
    if hasattr(copy, "replace"):  # Python 3.13 and later
        assert copy.replace(SOME, other=0.0).other == 0.0
    # a TypeError since Python 3.13, a ValueError before
    with pytest.raises((TypeError, ValueError), match="unexpected field"):
        SOME._replace(distal=0.5)  # a property, no field


def test_it_is_equal_to_its_tuple_and_hashes_as_it():
    assert SOME == (8, 0.5, 0.25, 0.125, 0.125)
    assert SOME != (8, 0.5, 0.25, 0.125, 0.0)
    assert hash(SOME) == hash((8, 0.5, 0.25, 0.125, 0.125))


def test_a_field_cannot_be_set():
    with pytest.raises(AttributeError):
        SOME.ais = 1.0
    with pytest.raises(AttributeError):
        SOME.new = 1.0  # no __dict__ either


def test_no_spikes_is_a_count_of_zero_and_four_nans():
    assert isinstance(EMPTY, initiation.Fractions)
    n_spikes, *shares = EMPTY
    assert n_spikes == 0 and len(shares) == 4
    assert all(math.isnan(share) for share in shares)
    assert math.isnan(EMPTY.distal)
    assert EMPTY._asdict().keys() == dict.fromkeys(FIELDS).keys()
    np.testing.assert_equal(tuple(EMPTY), (0, np.nan, np.nan, np.nan, np.nan))


@pytest.mark.parametrize("result", [SOME, EMPTY], ids=["some", "empty"])
def test_it_survives_a_pickle_and_a_copy(result):
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        back = pickle.loads(pickle.dumps(result, protocol))  # noqa: S301
        assert type(back) is initiation.Fractions
        np.testing.assert_equal(tuple(back), tuple(result))
    for copied in (copy.copy(result), copy.deepcopy(result)):
        assert type(copied) is initiation.Fractions
        np.testing.assert_equal(tuple(copied), tuple(result))


def test_a_pickle_of_the_dataclass_it_was_does_not_load(monkeypatch):
    # what 2.0.0rc1 and before wrote: the class by name and its __dict__
    @dataclasses.dataclass(frozen=True)
    class Fractions:
        n_spikes: int
        ais: float
        node1: float
        node2: float
        other: float

    Fractions.__module__ = "msoaxon.initiation"
    Fractions.__qualname__ = "Fractions"
    with monkeypatch.context() as patch:
        patch.setattr(initiation, "Fractions", Fractions)
        old = pickle.dumps(Fractions(8, 0.5, 0.25, 0.125, 0.125))
    with pytest.raises(TypeError, match="missing 5 required"):
        pickle.loads(old)  # noqa: S301


def test_site_fractions_gives_one():
    spike = initiation.Spike(2, 1.0, np.zeros(45))
    got = initiation.site_fractions([spike, spike])
    assert type(got) is initiation.Fractions
    assert got.n_spikes == 2 and sum(got[1:]) == 1.0


def test_a_row_of_batch_has_its_fields_as_columns():
    kw = {"t_end": 40.0, "g_e": 5e6}
    (row,) = msoaxon.batch(
        initiation.initiation_fractions, [Multi()], workers=1, **kw
    )
    assert row["error"] is None and "value" not in row
    again = initiation.initiation_fractions(Multi(), **kw)
    np.testing.assert_equal({k: row[k] for k in FIELDS}, again._asdict())
    assert again.n_spikes > 0  # a comparison of nans would hold nothing
