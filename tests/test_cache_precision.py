"""A cached result does not depend on the type of the number that came first.

np.float32(-68) == -68.0, and both have one hash, so the two share an entry in
a cache; computed in their own precision, whichever came first decided the
result of both.
"""

import numpy as np
import pytest

from msoaxon import (
    Multi,
    SynParams,
    Two,
    coincidence,
    models,
    synaptic,
    two,
)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("t_end", np.float32(15.005)),  # one sample less than in double
        ("syn_freq", np.float32(350.0)),
        ("gE", np.int32(100_000_000)),  # times 37 is past an int32
        ("gE", np.float16(2000.0)),
        ("gE", np.array(2e7, np.float32)),
        ("random_in", np.int16(1396)),
        ("random_in", 1396.0),
    ],
)
def test_a_synaptic_table_is_the_one_of_python_numbers(name, value):
    plain = SynParams(**{name: value.item() if name != "random_in" else 1396})
    synaptic._table.cache_clear()
    want = synaptic.synaptic(plain)
    synaptic._table.cache_clear()
    first = synaptic.synaptic(SynParams(**{name: value}))  # an entry of its own
    after = synaptic.synaptic(plain)
    for got in (first, after):
        for a, b in zip(got, want, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("seed", [None, 1.5, (1, 2)])
def test_a_seed_is_a_whole_number(seed):
    with pytest.raises(ValueError, match=r"syn\.random_in must be a whole"):
        synaptic.synaptic(SynParams(random_in=seed))


def test_a_seed_is_no_text():
    told = "^random_in must be a number, got '1396': text is not taken"
    with pytest.raises(TypeError, match=told):
        synaptic.synaptic(SynParams(random_in="1396"))


def test_a_table_needs_numbers():
    with pytest.raises(TypeError, match="^gE must be a number, got '1'"):
        synaptic.synaptic(SynParams(gE="1"))


F32 = np.float32
HEIGHTS = {
    "v0": (Two(v0=F32(-68)), Two(v0=-68.0), {}, {}),
    "v0, float16": (Two(v0=np.float16(-65)), Two(v0=-65.0), {}, {}),
    "r1": (Two(params={"r1": F32(7)}), Two(params={"r1": 7.0}), {}, {}),
    "tau": (
        Two(),
        Two(),
        {"epsg_tau": (F32(0.125), F32(0.25))},
        {"epsg_tau": (0.125, 0.25)},
    ),
    "membrane": (
        Multi(v0=F32(-68), membrane={"ais_klt_scale": F32(0.7)}),
        Multi(v0=-68.0, membrane={"ais_klt_scale": float(F32(0.7))}),
        {},
        {},
    ),
}


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("name", HEIGHTS)
def test_a_spike_height_is_the_one_of_python_numbers(name, order):
    given, plain, kw, plain_kw = HEIGHTS[name]

    def fresh():
        coincidence._HEIGHTS.clear()
        models._membrane.cache_clear()

    height = coincidence.axon_spike_height
    fresh()
    want = height(plain, **plain_kw)
    fresh()
    calls = [(given, kw), (plain, plain_kw)][::order]
    assert [height(cell, **k) for cell, k in calls] == [want, want]


def test_two_cpts_parameters_are_those_of_python_numbers():
    """So a verdict on their rest is too, cached by their values."""
    args = (3, 1, "active-full")
    given = two.get_params(F32(-65.5), *args, tau_est=F32(0.75), gM1=F32(2))
    plain = two.get_params(-65.5, *args, tau_est=0.75, gM1=2.0)
    assert vars(given) == vars(plain)
