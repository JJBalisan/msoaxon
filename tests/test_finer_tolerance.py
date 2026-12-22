"""A finer solver tolerance changes no measurement (#342, T4).

Each readout of a cell at the default tolerance (1e-8) and at 1e-10, with the
largest change it may show. One that is taken from the solver's steps, not
from the solution, moves with them (#56, #310, #314).
"""

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    coincidence,
    measure,
    resonance,
    somatic,
    synaptic,
)

CELLS = {
    "multi": lambda **kw: Multi(membrane={"rebalance_rest": True}, **kw),
    "two": Two,
}
DIPPED = synaptic.PairSource(inh=synaptic.Inhibition(-0.2, g=40.0))
AT = {"rel_tol": 1e-6}  # of the searches, below every limit
# relative; the best delay's is in ms
LIMITS = {
    "rheobase": 2e-5,
    "pair threshold": 2e-5,
    "window": 5e-4,
    "best delay": 2e-3,
    "spike height at 2 rheobases": 2e-4,
    "spike height at 3 rheobases": 2e-4,
    "peak resistance": 4e-3,
    "steady resistance": 1e-4,
    "impedance at 350 Hz": 2e-3,
    "resistance to a slow probe": 1e-5,
    "resistance in a train": 1e-5,
}


def readouts(cell, rheobase):
    """The values of LIMITS, the spikes at multiples of the given rheobase."""
    passive = measure.passive_response(cell)
    train = measure.train_resistance(cell)
    return dict(
        zip(
            LIMITS,
            (
                somatic.rheobase_current(cell, **AT),
                coincidence.coincident_threshold(cell, **AT),
                coincidence.coincidence_window(
                    cell, 0.03, delay_tol=1e-6, **AT
                ).width,
                coincidence.lowest_threshold(cell, events=DIPPED, **AT).delay,
                somatic.ap_amplitude(cell, 2 * rheobase).amplitude,
                somatic.ap_amplitude(cell, 3 * rheobase).amplitude,
                passive.rin_peak,
                passive.rin_steady,
                abs(resonance.soma_impedance(cell, 350.0)),
                train.rin_rest,
                train.rin_train,
            ),
            strict=True,
        )
    )


@pytest.mark.parametrize("name", CELLS)
def test_a_finer_tolerance_moves_no_measurement(name):
    cell, finer = CELLS[name](), CELLS[name](tol=1e-10)
    rheobase = somatic.rheobase_current(finer, **AT)
    now, exact = readouts(cell, rheobase), readouts(finer, rheobase)
    assert np.isfinite([*now.values(), *exact.values()]).all()
    moved = {
        key: (now[key], exact[key])
        for key, limit in LIMITS.items()
        if abs(now[key] - exact[key])
        > limit * (1 if key == "best delay" else abs(exact[key]))
    }
    assert not moved
