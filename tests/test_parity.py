"""Parity harness skeleton for the #28 Rust port (docs/design/rust-port.md).

Runs the Python reference (mode="exact") on a golden case and compares it
with the port at the golden-trace tolerance (decision A4). The port is
reached through `parity-port`, a placeholder binary in rust/msoaxon-core
that stands in for the PyO3 front end until PR 1; today it is a stub, so
the comparison is a strict expected failure: it turns red the day the port
starts agreeing, and the xfail then comes off. PR 2 replaces this file with
the full P1-P4 harness.

The port test runs only when MSOAXON_PORT_BIN names the built binary:

    cargo build --manifest-path rust/Cargo.toml -p msoaxon-core
    MSOAXON_PORT_BIN=rust/target/debug/parity-port \
        uv run pytest tests/test_parity.py -n 0 -rxXs
"""

import json
import os
import subprocess

import numpy as np
import pytest
import test_golden

CASE = "multi/EPSG"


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


def port_trace(binary, case):
    """The port's trace for case, or None when it is not ported."""
    out = subprocess.run(
        [binary, case], capture_output=True, text=True, check=False
    )
    if out.returncode == 3:  # parity-port: not ported
        return None
    out.check_returncode()
    return json.loads(out.stdout)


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
    not os.environ.get("MSOAXON_PORT_BIN"), reason="MSOAXON_PORT_BIN not set"
)
@pytest.mark.xfail(
    raises=PortMismatchError, strict=True, reason="port is a stub (PR 0)"
)
def test_port_matches_python_reference(golden):
    want = test_golden.sample(CASE, mode="exact")
    # the reference still matches the committed golden trace; a failure
    # here is a real one, not the expected PortMismatch
    try:
        compare(want, golden[CASE])
    except PortMismatchError as e:
        pytest.fail(f"reference drifted from the golden trace: {e}")
    compare(port_trace(os.environ["MSOAXON_PORT_BIN"], CASE), want)
