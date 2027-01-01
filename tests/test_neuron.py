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

WARM is a cell for what the other three do not use: 30 C, the h of
Khurana 2011 and an M current (a linoid, rates alpha and beta), and an
axon that starts at another voltage than the soma. It has not run with
NEURON yet: its first run is the job's on GitHub, and the numbers above
are not of it.

To see the job turn red, start nightly.yml by hand on a branch, never on
main, with neuron_plant (NEURON_PLANT=1 here): the cell that NEURON gets
then has that 1 % more KLT, and the comparisons fail. The red run opens
an issue (nightly-report.yml).
"""

import copy
import os
import re
import warnings

import neuron_cell
import numpy as np
import pytest
import rebuilt_cells
import rebuilt_compare as compare
import test_rebuilt_cells as core

from msoaxon import _channel_file, _general, models, multi

WARM = "Multi, 30 C, Khurana 2011 h, M current, axon at its own rest"
OWN = {
    WARM: lambda: models.Multi(
        v0=-60.0,
        membrane={
            **multi.KHURANA_2011_H,
            **{"temperature": 30.0, "rebalance_rest": True},
            **{"axon_rest": -66.0, "soma_m_density": 1.0},
            "node_m_density": 1.0,
        },
    )
}
CELLS = ("Multi, rebalanced", "Multi, dendrites", "Two", WARM)
SHARE = 0.1  # of #623's rule: the tolerance of this comparison
# of the tolerance: the least that a planted error must show; seen 38
PLANTED = 10.0
_quiet = core._quiet


def _made(name):
    """core.made() without the cells' warnings of their rest."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name in OWN:
            cell = OWN[name]()
            return cell, rebuilt_cells.of(cell)
        return core.made(name)


def _eval(text, **names):
    """A piece of neuron_cell's own NMODL text as Python reads it."""
    names = {"exp": np.exp, "fabs": np.abs, **names}
    source = text.replace("^", "**")
    return eval(source, {"__builtins__": {}}, names)  # noqa: S307


def _linoid(x):
    """The FUNCTION linoid of the mod files, from its text as it is."""
    form = (
        r"FUNCTION linoid\(x\) \{\s*if \((.+?)\) \{\s*linoid = (.+?)\s*"
        r"\} else \{\s*linoid = (.+?)\s*\}\s*\}\s*"
    )
    test, small, large = re.fullmatch(form, neuron_cell._LINOID).groups()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(_eval(test, x=x), _eval(small, x=x), _eval(large, x=x))


def _curve(text, v):
    """An NMODL expression of neuron_cell at the voltages v, by Python."""
    return _eval(text, linoid=_linoid, v=v)


def test_the_linoid_of_the_mod_files_is_x_over_1_minus_exp_of_minus_x():
    x = np.array([-30.0, -1.0, -1e-5, -1e-7, 0.0, 1e-9, 2e-6, 0.5, 40.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = np.where(x == 0.0, 1.0, x / -np.expm1(-x))
    np.testing.assert_allclose(_linoid(x), exact, rtol=1e-11)
    used = [
        name
        for name, channel in rebuilt_cells.FILES.items()
        if "linoid("
        in neuron_cell.mod_text(channel.version(), 1.0).split(
            "FUNCTION linoid"
        )[0]
    ]
    assert sorted(used) == ["ih_khurana_2011", "kv7"]


def test_a_power_of_a_sigmoid_is_in_the_text():
    raw = copy.deepcopy(rebuilt_cells.RAW["klt"])
    raw["versions"]["code"]["gates"]["w"]["inf"]["power"] = 2.0
    gate = _channel_file.parse(raw, "klt").version().gates["w"]
    plain = rebuilt_cells.FILES["klt"].version().gates["w"]
    v = np.linspace(-120.0, 60.0, 361)
    inf, _ = neuron_cell.gate_text(gate, 1.0)
    assert "^(2.0)" in inf
    np.testing.assert_allclose(_curve(inf, v), gate.inf(v), rtol=1e-11)
    np.testing.assert_allclose(_curve(inf, v), plain.inf(v) ** 2, rtol=1e-11)


def _taus(placed):
    """Each time constant of a cell's mod files: (entry, gate) -> text."""
    return {
        (i, name): text
        for i, (_, mod, _, _) in enumerate(placed)
        for name, text in re.findall(r"(\w+)_tau = (.+)", mod)
    }


@pytest.mark.parametrize(("celsius", "q10"), [(25.0, 3.0), (45.0, 2.0)])
def test_a_cell_s_temperature_is_in_its_time_constants(celsius, q10):
    """Every time constant is the file's over q10 ** ((T - 35) / 10)."""
    _, rebuilt = _made("Multi, rebalanced")
    warm = {**rebuilt.data, "temperature_c": celsius, "q10": q10}
    placed = neuron_cell._placed(warm, rebuilt.files)
    plain = neuron_cell._placed(rebuilt.data, rebuilt.files)
    rate = q10 ** ((celsius - 35.0) / 10.0)
    v = np.linspace(-120.0, 60.0, 361)
    texts, at_35 = _taus(placed), _taus(plain)
    assert len(texts) == len(at_35) >= 6  # Na 2, KHT 1, KLT 2, h 1
    for key, text in texts.items():
        np.testing.assert_allclose(
            _curve(text, v) * rate, _curve(at_35[key], v), rtol=1e-12
        )
    for (suffix, _, e_mv, _), (was, _, e_was, _) in zip(
        placed, plain, strict=True
    ):
        assert suffix != was and e_mv == e_was


def test_the_warm_cell_is_what_the_other_cells_are_not():
    _, rebuilt = _made(WARM)
    data = rebuilt.data
    assert data["temperature_c"] == 30.0
    used = {entry["channel"] for entry in data["channels"]}
    assert {"ih_khurana_2011", "kv7"} <= used
    rest = np.asarray(data["rest_mv"])
    assert rest.min() < -65.0 and rest.max() == -60.0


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
    linoid is 0 / 0, and with the rate of 35 C and of 25 C. A linoid is
    the text of the mod files' own FUNCTION (_linoid).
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
