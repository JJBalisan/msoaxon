"""A cached result does not depend on the type of the number that came first.

np.float32(-68) == -68.0, and both have one hash, so the two share an entry in
a cache; computed in their own precision, whichever came first decided the
result of both.
"""

import numpy as np
import pytest

from msoaxon import SynParams, synaptic


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("t_end", np.float32(15.005)),  # one sample less than in double
        ("freq", np.float32(350.0)),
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


@pytest.mark.parametrize("seed", [None, 1.5, (1, 2), "1396"])
def test_a_seed_is_a_whole_number(seed):
    with pytest.raises(ValueError, match=r"syn\.random_in must be a whole"):
        synaptic.synaptic(SynParams(random_in=seed))


def test_a_table_needs_numbers():
    with pytest.raises(ValueError, match=r"syn\.gE must be a number, got '1'"):
        synaptic.synaptic(SynParams(gE="1"))
