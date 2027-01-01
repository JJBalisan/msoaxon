"""msoaxon.Cell at rest: the exact passive solutions, drift and hold (#622).

The "done when" of #622: a passive cell matches the exact solution, and
the rest state does not drift. The exact solutions are worked out here,
from the cell's own numbers in NEURON's units.
"""

import math
import warnings

import general_cells as cells
import numpy as np
import pytest
import test_cell as made

import msoaxon
from msoaxon import _cell, _general, _general_cell, somatic

F = cells.FILES
RA, CM, G_PAS, REST = 150.0, 1.0, 5e-5, -68.0
PASSIVE = {"Ra": RA, "cm": CM, "g_pas": G_PAS, "e_pas": REST, "v0": REST}
TAU = CM * 1e-6 / G_PAS * 1e3  # [ms]
PA = 10.0  # the step [pA]
QUIET = ("step", 5.0, 10.0, 0.0, 50.0)  # no input


@pytest.fixture(autouse=True)
def _built_anew():
    _cell.built.cache_clear()
    yield
    _cell.built.cache_clear()


def test_a_passive_compartment_charges_as_the_exact_exponential():
    soma = {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}
    cell = msoaxon.Cell(sections=[soma], **PASSIVE)
    t, x = msoaxon.run(cell, "step", 5.0, 105.0, PA, 105.0)
    ohm = 1.0 / (G_PAS * math.pi * 20.0 * 20.0 * 1e-8)
    rise = PA * 1e-12 * ohm * 1e3  # [mV] at the end of time
    on = np.clip(t - 5.0, 0.0, None)
    want = REST + rise * (1.0 - np.exp(-on / TAU))
    assert rise == pytest.approx(15.915, rel=1e-4)
    assert np.abs(x[:, 0] - want).max() < 1e-5 * rise


def cable(n, length=1000.0, diam=2.0):
    """A sealed cylinder in n equal compartments, the first as its soma."""
    h = length / n
    sections = [
        {"role": "soma", "L": h, "diam": diam, "nseg": 1},
        {**made.DEND, "L": length - h, "diam": diam, "nseg": n - 1},
    ]
    return msoaxon.Cell(sections=sections, tol=1e-10, **PASSIVE)


def steady_cable(n, length=1000.0, diam=2.0):
    """The exact steady rise [mV] at each compartment's middle.

    Of a sealed cable with PA into the middle of its first compartment:
    I r lambda cosh(a / lambda) cosh((L - b) / lambda) / sinh(L / lambda),
    a the nearer and b the farther of the input and the place.
    """
    lam = math.sqrt(diam * 1e-4 / (4.0 * RA * G_PAS)) * 1e4  # [um]
    ohm_um = RA / (math.pi * (diam * 1e-4) ** 2 / 4.0) * 1e-4  # [Ohm/um]
    h = length / n
    at = (np.arange(n) + 0.5) * h
    near, far = np.minimum(at, h / 2), np.maximum(at, h / 2)
    shape = np.cosh(near / lam) * np.cosh((length - far) / lam)
    return PA * 1e-12 * ohm_um * lam * shape / math.sinh(length / lam) * 1e3


def test_a_passive_cable_settles_at_the_cable_equation_s_solution():
    errors = []
    for n in (10, 30, 90):
        _, x = msoaxon.run(cable(n), "step", 0.0, 400.0, PA, 400.0)
        rise = x[-1, :n] - REST
        errors.append(np.abs(rise / steady_cable(n) - 1.0).max())
    assert errors[-1] < 3e-5
    # the error falls with the square of a compartment's length
    orders = np.log(np.array(errors[:-1]) / errors[1:]) / math.log(3.0)
    assert np.all(np.abs(orders - 2.0) < 0.1), orders


def test_a_passive_cell_at_its_leak_reversal_does_not_drift():
    cell = cable(30)
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.NotAtRestWarning)
        warnings.simplefilter("ignore", msoaxon.StimulusWarning)
        _, x = msoaxon.run(cell, *QUIET)
    assert np.abs(x - REST).max() < 1e-9


def test_a_cell_that_starts_away_from_its_rest_says_so_in_its_own_words():
    cell = made.small()  # its KLT pulls it below -68 mV
    with pytest.warns(msoaxon.NotAtRestWarning) as seen:
        _, x = msoaxon.run(cell, *made.STEP)
    (warning,) = [w for w in seen if w.category is msoaxon.NotAtRestWarning]
    text = str(warning.message)
    assert "moves 3.88 mV from its start within 50 ms" in text
    assert text.endswith(
        'To start at rest, give the cell hold="offset", or the v0 that it '
        "settles at"
    )
    assert "rest_mv" not in text


@pytest.mark.filterwarnings("ignore::msoaxon.StimulusWarning")
def test_a_held_cell_does_not_drift_and_does_not_warn():
    held = made.small(hold="offset")
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.NotAtRestWarning)
        _, x = msoaxon.run(held, *QUIET)
        found = somatic.rheobase_current(held)
    assert np.abs(x[:, :4] - made.GIVEN["v0"]).max() < 1e-6
    assert np.array_equal(x[-1], x[0])  # the gates too
    # it is another cell than the one that drifts, and still fires
    with pytest.warns(msoaxon.NotAtRestWarning):
        drifting = somatic.rheobase_current(made.small())
    assert 0 < found < np.inf
    assert abs(found / drifting - 1.0) > 0.01


def test_the_offset_is_the_current_that_the_channels_pass_at_v0():
    plain, _ = _cell.built(made.small())
    held, _ = _cell.built(made.small(hold="offset"))
    for key in plain:
        if key != "vlk":
            assert (
                np.array_equal(plain[key], held[key]) or plain[key] == held[key]
            )
    v0 = made.GIVEN["v0"]
    # a constant current is a moved leak reversal: at v0 the leak then
    # passes what every channel passes, with the other sign
    want = np.full(4, v0)
    for entry in plain["channels"]:
        file = F[entry["channel"]]
        version = file.version(entry.get("version"))
        gates = {name: gate.inf(v0) for name, gate in version.gates.items()}
        reversal = {"na": 69.0, "k": -90.0}[file.ion]
        for k, density in entry["density"].items():
            current = density * version.open(gates) * (v0 - reversal)
            want[k] += current / plain["g_lk"][k]
    assert np.allclose(held["vlk"], want, rtol=1e-9)
    assert np.abs(held["vlk"] - v0).max() > 1.0  # it is no small change


def test_hold_is_none_or_offset_and_a_part_of_the_cell():
    assert made.small().hold is None
    assert made.small(hold="offset") != made.small()
    assert hash(made.small(hold="offset")) != hash(made.small())
    for bad in ("Offset", "rest", True, 1.0):
        with pytest.raises(ValueError, match='hold must be None or "offset"'):
            made.small(hold=bad)


def test_a_held_passive_cell_is_the_cell_itself():
    cell, held = cable(10), None
    held = msoaxon.Cell(
        **{**PASSIVE, "sections": [dict(s) for s in cell.sections]},
        tol=1e-10,
        hold="offset",
    )
    assert np.array_equal(
        _cell.built(held)[0]["vlk"], _cell.built(cell)[0]["vlk"]
    )


def test_the_private_cell_keeps_its_own_words_about_a_drift():
    moved = _general_cell.Cell(cells.small(rest_mv=-60.0), F, 3)
    with pytest.warns(msoaxon.NotAtRestWarning, match="give rest_mv the"):
        msoaxon.run(moved, *made.STEP)


# --- whether a held rest is stable -----------------------------------------

PUSH = ("step", 5.0, 5.2, 1.0, 60.0)  # 1 pA for 0.2 ms


def test_a_held_rest_that_is_unstable_warns_at_the_first_run():
    cell = made.small(v0=-60.0, hold="offset")  # making it warns of nothing
    with pytest.warns(msoaxon.UnstableRestWarning) as seen:
        _, x = msoaxon.run(cell, *PUSH)
    (warning,) = [w for w in seen if w.category is msoaxon.UnstableRestWarning]
    text = str(warning.message)
    assert text.startswith(
        'the rest that hold="offset" gives the cell at v0 = -60.0 mV is '
        "unstable: the leading eigenvalue is +0.25"
    )
    # and it is: the smallest push makes the cell fire
    assert (x[:, 3] + 60.0).max() > 80.0


@pytest.mark.filterwarnings("ignore::msoaxon.StimulusWarning")
def test_a_held_rest_that_is_stable_does_not_warn_and_comes_back():
    cell = made.small(hold="offset")
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.UnstableRestWarning)
        _, x = msoaxon.run(cell, *PUSH)
    assert np.abs(x[:, :4] + 68.0).max() < 0.1
    assert np.abs(x[-1, :4] + 68.0).max() < 1e-3


def test_only_a_held_cell_is_judged():
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.UnstableRestWarning)
        warnings.simplefilter("ignore", msoaxon.NotAtRestWarning)
        msoaxon.run(made.small(v0=-60.0), *PUSH)


def test_a_protocol_warns_of_it_too_and_once():
    cell = made.small(v0=-60.0, hold="offset")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        somatic.step_fires(cell, 100.0)
    unstable = [w for w in seen if w.category is msoaxon.UnstableRestWarning]
    assert len(unstable) == 1


def test_a_cell_of_many_states_is_not_judged(monkeypatch):
    monkeypatch.setattr(_general_cell, "STABILITY_STATES", 19)  # it has 20
    _general_cell._leading.cache_clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.UnstableRestWarning)
        msoaxon.run(made.small(v0=-60.0, hold="offset"), *PUSH)
    _general_cell._leading.cache_clear()


# --- review c622: a hold that holds ------------------------------------------


def test_a_hold_that_the_leak_cannot_pass_is_refused_when_the_cell_is_made():
    soma = [{"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}]
    given = {**PASSIVE, "sections": soma, "ek": -90.0, "hold": "offset"}
    channels = [{"channel": F["klt"], "gbar": 0.015}]
    text = r'hold="offset" cannot hold compartment 1 at v0 = -68\.0 mV'
    with pytest.raises(ValueError, match=text) as caught:
        msoaxon.Cell(**{**given, "g_pas": 1e-315}, channels=channels)
    assert "vlk" not in str(caught.value)
    assert "g_pas" in str(caught.value)
    msoaxon.Cell(**given, channels=channels)  # the same with a real leak


@pytest.mark.filterwarnings("ignore::msoaxon.StimulusWarning")
def test_a_held_cell_stays_at_v0_whatever_its_leak_reversal_is():
    soma = [{"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}]
    for e_pas in (1e308, -1e308, 0.0):
        held = msoaxon.Cell(
            **{**PASSIVE, "e_pas": e_pas, "sections": soma}, hold="offset"
        )
        assert _cell.built(held)[0]["vlk"].tolist() == [REST]
        with warnings.catch_warnings():
            warnings.simplefilter("error", msoaxon.NotAtRestWarning)
            _, x = msoaxon.run(held, *QUIET)
        assert np.abs(x[:, 0] - REST).max() < 1e-9


def test_a_held_cell_s_voltage_does_not_move_at_v0():
    data, files = _cell.built(made.small(hold="offset"))
    still = _general.General(data, files)
    slope = still(0.0, still.rest())[:4]
    assert np.abs(slope).max() < 1e-9  # [mV/ms]


def test_hold_is_kept_as_plain_text(tmp_path):
    cell = made.small(hold=np.str_("offset"))
    assert type(cell.hold) is str
    assert cell == made.small(hold="offset")

    class Text(str):
        __slots__ = ()

    with pytest.raises(ValueError, match='hold must be None or "offset"'):
        made.small(hold=Text("offset"))
    msoaxon.batch_part(
        somatic.rheobase_current, [cell], tmp_path / "parts", 0, 1, workers=1
    )
    (row,) = msoaxon.join_batch(tmp_path / "parts")
    assert (row["error"], row["hold"]) == (None, "offset")


def test_the_warning_of_an_unstable_held_rest_is_good_english():
    with pytest.warns(msoaxon.UnstableRestWarning) as seen:
        msoaxon.run(made.small(v0=-60.0, hold="offset"), *QUIET)
    (text,) = {str(w.message) for w in seen if "unstable" in str(w.message)}
    assert "and the cell can then fire with no input" in text


# --- review f22b: a held cell is never advised the hold it has ---------------


def kinds_of(cell):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        msoaxon.run(cell, *QUIET)
    return [(w.category, str(w.message)) for w in seen]


def strong(**more):
    """A cell with much sodium in its axon: at -50 mV it does not stay."""
    given = {
        "sections": [
            {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1},
            {"role": "axon", "L": 30.0, "diam": 1.0, "nseg": 3, "parent": 1},
        ],
        "Ra": 150.0,
        "cm": 1.0,
        "g_pas": 5e-5,
        "e_pas": -68.0,
        "v0": -50.0,
        "channels": [
            {"channel": "na", "gbar": 0.4, "role": "axon"},
            {"channel": "na", "gbar": 0.02, "role": "soma"},
            {"channel": "klt", "gbar": 0.015},
            {"channel": "ih", "gbar": 0.002},
        ],
        "ena": 69.0,
        "ek": -90.0,
        "node": 4,
    }
    return msoaxon.Cell(**{**given, **more})


def test_a_held_cell_at_an_unstable_rest_gets_that_warning_alone():
    # it moves 90 mV within 50 ms: of the unstable rest, not of no hold
    seen = kinds_of(strong(hold="offset"))
    assert [kind for kind, _ in seen] == [msoaxon.UnstableRestWarning]
    assert 'give the cell hold="offset"' not in seen[0][1]


def test_a_held_cell_that_drifts_is_not_advised_the_hold_it_has(monkeypatch):
    # as for a cell too large to look at its stability
    monkeypatch.setattr(_general_cell, "_leading", lambda held: None)
    ((kind, text),) = kinds_of(strong(hold="offset"))
    assert kind is msoaxon.NotAtRestWarning
    assert 'hold="offset"' not in text.split("To start at rest")[1]
    assert text.endswith("give the cell a v0 that it stays at")
    # a cell that is not held is advised the hold, as before
    ((kind, text),) = kinds_of(strong())
    assert text.endswith(
        'give the cell hold="offset", or the v0 that it settles at'
    )
