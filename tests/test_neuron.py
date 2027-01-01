"""The rebuilt Multi and Two against NEURON: a second result (#635).

NEURON runs only in the nightly job `neuron` (Linux): without it the
tests that need it skip, and that job fails on a skip. The test of the
generated curves needs no NEURON and runs everywhere.

The same cell (tests/rebuilt_cells.py) and the same current step run in
msoaxon and in NEURON (tests/neuron_cell.py says how the cell is built
there). The voltages of every compartment are compared on a grid of
0.01 ms. The stated tolerance is SHARE of #623's rule: 0.0005 mV plus
1e-5 of the value.

Seen with NEURON 9.0.2 on Linux (1 Jan 2027): at most 3.8e-5 mV apart,
0.067 of the tolerance (a Multi's spike), and the same to 4e-7 mV with
NEURON's tolerance a hundred times smaller, so what is left is msoaxon's
own tolerance. With 1 % more KLT at the soma the two are 0.04 to 0.9 mV
apart, 38 to 1440 times the tolerance.

To see the job turn red, start nightly.yml by hand with neuron_plant
(NEURON_PLANT=1 here): the cell that NEURON gets then has that 1 % more
KLT, and the six comparisons fail.
"""

import os
import warnings

import neuron_cell
import numpy as np
import pytest
import rebuilt_cells
import rebuilt_compare as compare
import test_rebuilt_cells as core

from msoaxon import _general, models

CELLS = ("Multi, rebalanced", "Multi, dendrites", "Two")
SHARE = 0.1  # of #623's rule: the tolerance of this comparison
# of the tolerance: the least that a planted error must show; seen 38
PLANTED = 10.0
_quiet = core._quiet


def _made(name):
    """core.made() without the cells' warnings of their rest."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return core.made(name)


def _curve(text, v):
    """An NMODL expression of neuron_cell at the voltages v, by Python."""

    def linoid(x):
        series = 1.0 + x / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(x) < 1e-6, series, x / (1.0 - np.exp(-x)))

    names = {"exp": np.exp, "linoid": linoid, "v": v}
    # the text is neuron_cell's own: numbers, v, + - * / ^, exp, linoid
    source = text.replace("^", "**")
    return eval(source, {"__builtins__": {}}, names)  # noqa: S307


def _versions():
    files = dict(rebuilt_cells.FILES)
    for name in CELLS:
        files.update(_made(name)[1].files)
    for name, channel in files.items():
        for key, version in channel.versions.items():
            yield f"{name} {key}", version


def test_the_generated_curves_are_the_files():
    """Each gate's NMODL text gives the file's own curves.

    At 361 voltages from -120 to 60 mV, which has the midpoints where a
    linoid is 0 / 0, and with the rate of 35 C and of 25 C.
    """
    assert neuron_cell.FILES_C == _general.FILES_C
    assert neuron_cell.Q10 == _general.Q10
    v = np.linspace(-120.0, 60.0, 361)
    count = 0
    for where, version in _versions():
        for name, gate in version.gates.items():
            for rate in (1.0, 3.0**-1.0):
                inf, tau = neuron_cell.gate_text(gate, rate)
                np.testing.assert_allclose(
                    _curve(inf, v), gate.inf(v), rtol=1e-11, err_msg=where
                )
                np.testing.assert_allclose(
                    *(_curve(tau, v), gate.tau_ms(v) / rate),
                    rtol=1e-11,
                    err_msg=f"{where} {name}",
                )
                count += 1
    assert count >= 20  # 13 gates today, each at the two rates


def test_a_mod_file_has_every_gate_and_the_open_fraction():
    version = rebuilt_cells.FILES["na"].version()
    text = neuron_cell.mod_text(version, 1.0, "na_x")
    assert "SUFFIX na_x" in text
    assert "STATE { g_m g_h }" in text
    assert "0.993 * g_m^4 * g_h^1 + 0.007 * g_m^4" in text
    assert "celsius" not in text


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The cells, their mod files compiled and loaded once."""
    pytest.importorskip("neuron")
    cells = {name: _made(name) for name in CELLS}
    neuron_cell.build(
        [(rebuilt.data, rebuilt.files) for _, rebuilt in cells.values()],
        tmp_path_factory.mktemp("mods"),
    )
    return cells


def _apart(cell, rebuilt, in_neuron, spike):
    """How far NEURON's run of in_neuron is from msoaxon's of rebuilt.

    Returns:
        The largest difference as a share of the tolerance, and in mV.
    """
    low, high = core.STEPS[type(cell)]
    given = low.scaled(high if spike else low.amp)
    t, x = compare.run_rebuilt(
        rebuilt, given, isinstance(cell, models.Two), own_start=False
    )
    general = compare.equations(cell, rebuilt, given)[1]
    n = len(rebuilt.data["sa"])
    want = compare.on_grid(t, x, general, n, given.t_end)
    got = neuron_cell.run(
        *(in_neuron.data, in_neuron.files),
        (given.start, given.stop, given.amp),
        *(given.t_end, compare.STEP_MS),
    )
    assert got.shape == want.shape
    assert (want.max() > -20.0) == spike
    d = np.abs(got - want)
    room = SHARE * (compare.RULE_MV + compare.RULE_SHARE * np.abs(want))
    return (d / room).max(), d.max()


@pytest.mark.parametrize("spike", [False, True])
@pytest.mark.parametrize("name", CELLS)
def test_neuron_runs_a_rebuilt_cell_as_msoaxon_does(built, name, spike):
    cell, rebuilt = built[name]
    in_neuron = rebuilt
    if os.environ.get("NEURON_PLANT") == "1":
        in_neuron = compare.planted(rebuilt, "klt", 1)
    share, mv = _apart(cell, rebuilt, in_neuron, spike)
    print(f"{name}, spike {spike}: {mv:.2e} mV apart, {share:.3f} of it")
    assert share <= 1.0


@pytest.mark.parametrize("spike", [False, True])
@pytest.mark.parametrize("name", CELLS)
def test_one_conductance_1_percent_off_is_seen(built, name, spike):
    cell, rebuilt = built[name]
    wrong = compare.planted(rebuilt, "klt", 1)
    share, mv = _apart(cell, rebuilt, wrong, spike)
    print(f"{name}, spike {spike}: {mv:.2e} mV apart, {share:.1f} times")
    assert share > PLANTED
