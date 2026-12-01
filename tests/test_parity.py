"""Parity harness skeleton for the #28 Rust port (docs/design/rust-port.md).

Runs the Python reference (mode="exact") on a golden case and compares it
with the port at the golden-trace tolerance (decision A4). The port is the
crate driving a whole run, reached through the PyO3 binding (msoaxon_fast,
Q6): its entry point, PORT_ENTRY, arrives with the whole-run driver in PR 5.
Until then the comparison is a strict expected failure: it turns red the
day the port starts agreeing, and the xfail then comes off. PR 2 grows this
file into the full P1-P4 harness (Q2).

The port test needs the fast extra:

    uv sync --extra fast
    uv run pytest tests/test_parity.py -n 0 -rxXs
"""

import json

import numpy as np
import pytest
import test_golden

from msoaxon import _fast

CASE = "multi/EPSG"
# msoaxon_fast's whole-run entry point, added by PR 5 (name set there)
PORT_ENTRY = "run_case"


class PortMismatchError(AssertionError):
    """The port's trace is missing or differs from the reference."""


def compare(got, want):
    """Raise PortMismatchError unless got agrees with want (check P1)."""
    if got is None:
        raise PortMismatchError("the port produced no trace")
    if got["t_last"] != want["t_last"]:
        raise PortMismatchError(f"t_last {got['t_last']} != {want['t_last']}")
    for key in ("soma", "axon"):
        try:
            np.testing.assert_allclose(
                got[key], want[key], **test_golden.TOLERANCE
            )
        except AssertionError as e:
            raise PortMismatchError(f"{key}: {e}") from None


def port_trace(case):
    """The port's trace for case, or None when it is not ported."""
    entry = getattr(_fast._import_ext(), PORT_ENTRY, None)
    return None if entry is None else entry(case)


@pytest.fixture(scope="module")
def golden():
    return json.loads(test_golden.GOLDEN.read_text())


def test_compare_accepts_the_reference_itself(golden):
    compare(golden[CASE], golden[CASE])


def test_compare_rejects_a_perturbed_trace(golden):
    bad = dict(golden[CASE], soma=[v + 0.1 for v in golden[CASE]["soma"]])
    with pytest.raises(PortMismatchError, match="soma"):
        compare(bad, golden[CASE])
    with pytest.raises(PortMismatchError, match="t_last"):
        compare(dict(golden[CASE], t_last=19.0), golden[CASE])
    with pytest.raises(PortMismatchError, match="no trace"):
        compare(None, golden[CASE])


@pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)
@pytest.mark.xfail(
    raises=PortMismatchError, strict=True, reason="no whole-run port yet (PR 5)"
)
def test_port_matches_python_reference(golden):
    want = test_golden.sample(CASE, mode="exact")
    # the reference still matches the committed golden trace; a failure
    # here is a real one, not the expected PortMismatch
    try:
        compare(want, golden[CASE])
    except PortMismatchError as e:
        pytest.fail(f"reference drifted from the golden trace: {e}")
    compare(port_trace(CASE), want)
