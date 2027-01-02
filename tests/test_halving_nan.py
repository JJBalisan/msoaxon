"""msoaxon_core.halving refuses a start that is not a number.

Integrator.halving does (tests/test_core_input.py). The search over a
Python function took a NaN: every comparison with it is false, so it
called the function not once and gave 0.0 as the answer.
"""

import math

import msoaxon_core
import pytest


@pytest.mark.parametrize("zoom", [1.0, 0.01])
def test_the_search_over_a_function_refuses_a_nan_start(zoom):
    seen = []

    def fires(x):
        seen.append(x)
        return True

    with pytest.raises(ValueError, match="^max_i must be a number, got nan$"):
        msoaxon_core.halving(fires, math.nan, zoom)
    assert seen == []  # refused before any call


def test_a_start_that_is_a_number_is_searched_as_before():
    assert msoaxon_core.halving(lambda x: x >= 3.0, 8.0, 0.5) == 3.0
