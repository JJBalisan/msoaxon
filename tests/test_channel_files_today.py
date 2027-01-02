"""Today's channels as channel files equal msoaxon.constants (#613).

msoaxon/data/channels has Na, KHT, KLT, Ih and the M current of `Multi` and
`Two` as files of #612's format, and two of the presets (Nabel et al. 2019's
KHT and Khurana et al. 2011's two-gate h) for the forms the five do not
need: a constant time constant, a squared gate, two gates in one channel and
the linoid. The other presets are the same forms with other numbers.

A plain Python evaluation of a file is compared with the rate functions from
-120 to +60 mV in steps of 0.001 mV, and at and around each zero point. 19
of the 24 curves are equal to the last bit: the file's form is the function's
own, operation for operation. Five are not, each for a reason, and are held
to 1e-14 (#613 asks for 1e-12); the largest differences measured (Apple M1,
NumPy 2.5.3) are beside them.
"""

import functools
import pathlib

import numpy as np
import pytest

from msoaxon import _channel_file, constants, multi

# of the package that is imported, which may be an installed one
FOLDER = pathlib.Path(_channel_file.__file__).parent / "data" / "channels"
# [mV]: the grid of #613, then every zero point of a linoid (-30, -60, -59)
# and two midpoints, each with neighbours an ulp or more away
GRID = np.round(np.arange(-120.0, 60.0005, 0.001), 3)
NEAR = [
    point + sign * step
    for point in (-30.0, -60.0, -59.0, -80.4, -61.5)
    for step in (0.0, 5e-15, 1e-12, 1e-9)
    for sign in (1, -1)
]
V = np.concatenate([GRID, NEAR])

TWO_GATE = constants.IH_TWO_GATE_KHURANA_2011
_KHURANA_INF = functools.partial(
    constants.ainf,
    vhalf=-constants.IH_KHURANA_2011[0],
    k=1 / constants.IH_KHURANA_2011[1],
)
# (file, version): the channel of scripts/export_neuroml.py's table
IN_THE_TABLE = {
    ("na", "code"): "na_inactivating",
    ("na", "scott_2010"): "na_inactivating_scott",
    ("kht", "code"): "kht",
    ("klt", "code"): "klt_inactivating",
    ("ih", "paper"): "ih",
    ("kv7", "paper"): "kv7",
}
# (file, version, gate): (steady state, time constant), for what the table
# does not have
PRESETS = {
    ("kht_nabel_2019", "paper", "p"): (
        functools.partial(constants.pinf, vhalf=44.9, k=30.0),
        functools.partial(constants.taup, tau=constants.KHT_TAU_NABEL_2019),
    ),
    ("ih_khurana_2011", "paper", "a"): (
        _KHURANA_INF,
        lambda v: constants.tau_ih(v, 1.0, TWO_GATE.fast),
    ),
    ("ih_khurana_2011", "paper", "b"): (
        _KHURANA_INF,
        lambda v: constants.tau_ih(v, 1.0, TWO_GATE.slow),
    ),
}
# The curves that are not equal to the last bit, and why; the number is the
# largest relative difference measured.
LAST_DIGITS = {
    # ainf multiplies by 1 / slope where a file divides by the slope
    ("ih", "paper", "a", "inf"): 2.1e-15,
    ("ih_khurana_2011", "paper", "a", "inf"): 3.9e-15,
    ("ih_khurana_2011", "paper", "b", "inf"): 3.9e-15,
    # uinf is a Boltzmann and tauu a closed form of the two rates that the
    # file has as the paper prints them
    ("kv7", "paper", "u", "inf"): 6.4e-16,
    ("kv7", "paper", "u", "tau"): 8.6e-16,
}
LIMIT = 1e-14


def curves(load_script):
    """Yields (file, version, gate, steady state, time constant)."""
    table = load_script("export_neuroml").CHANNELS
    for (name, version), channel in IN_THE_TABLE.items():
        for gate in table[channel][1]:
            # the table's s is z above its floor, with z's own functions
            yield name, version, gate.name.replace("s", "z"), gate.inf, gate.tau
    for (name, version, gate), (inf, tau) in PRESETS.items():
        yield name, version, gate, inf, tau


def gate_of(name, version, gate):
    return (
        _channel_file.load(FOLDER / f"{name}.json").version(version).gates[gate]
    )


def test_the_folder_has_these_files_and_each_is_named_for_its_channel():
    names = sorted(path.stem for path in FOLDER.iterdir())
    assert names == [
        *("ih", "ih_khurana_2011", "kht", "kht_nabel_2019", "klt", "kv7"),
        "na",
    ]
    for name in names:
        channel = _channel_file.load(FOLDER / f"{name}.json")
        assert channel.name == name
        assert channel.source


def test_every_gate_of_a_file_is_compared(load_script):
    compared = {(name, v, gate) for name, v, gate, _, _ in curves(load_script)}
    in_files = {
        (path.stem, version, gate)
        for path in FOLDER.iterdir()
        for version, content in _channel_file.load(path).versions.items()
        for gate in content.gates
    }
    assert compared == in_files
    assert {key[:3] for key in LAST_DIGITS} <= compared


def test_the_curves_are_those_of_constants(load_script):
    seen = 0
    for name, version, gate, inf, tau in curves(load_script):
        mine = gate_of(name, version, gate)
        for what, got, ref in (
            ("inf", mine.inf(V), inf(V)),
            ("tau", mine.tau_ms(V), tau(V)),
        ):
            key = (name, version, gate, what)
            want = np.broadcast_to(ref, V.shape)  # a constant is one number
            apart = np.max(np.abs(got - want) / np.abs(want))
            if key in LAST_DIGITS:
                assert 0 < apart <= LIMIT, key
            else:
                assert np.array_equal(got, want), (key, apart)
            seen += 1
    assert seen == 24


def test_the_file_of_a_table_channel_has_its_ion_and_its_powers(load_script):
    table = load_script("export_neuroml").CHANNELS
    for (name, version), channel in IN_THE_TABLE.items():
        ion, gates = table[channel]
        file = _channel_file.load(FOLDER / f"{name}.json")
        assert file.ion == ion.replace("_", "")
        (_, powers), *_ = file.version(version).terms
        assert dict(powers) == {
            gate.name.replace("s", "z"): gate.power for gate in gates
        }


def test_the_reversal_potentials_are_those_of_the_models():
    assert _channel_file.load(FOLDER / "ih.json").reversal_mv == multi.V_H
    two_gate = _channel_file.load(FOLDER / "ih_khurana_2011.json")
    assert two_gate.reversal_mv == constants.E_H_KHURANA_2011


def test_the_open_fractions_are_those_of_the_models():
    rng = np.random.default_rng(613)
    x, y = rng.random(20_000), rng.random(20_000)

    def opened(name, **gates):
        return _channel_file.load(FOLDER / f"{name}.json").version().open(gates)

    assert np.array_equal(opened("kht", p=x), constants.p_open(x))
    assert np.array_equal(opened("kht_nabel_2019", p=x), constants.p_open(x, 2))
    assert np.array_equal(opened("klt", w=x, z=y), x**4 * y)
    assert np.array_equal(opened("ih", a=x), x)
    assert np.array_equal(opened("kv7", u=x), x)
    # A sum of products has another float order than m^4 (0.993 h + 0.007)
    # and than b + 0.65 (a - b), core.rs's two-gate blend: measured 2.2e-16
    # and 1.1e-16 (open fractions are at most 1).
    na = opened("na", m=x, h=y)
    apart = np.max(np.abs(na - constants.na_open(x, y)))
    assert 0 < apart <= 1e-15
    blend = opened("ih_khurana_2011", a=x, b=y)
    apart = np.max(np.abs(blend - (y + TWO_GATE.fast_share * (x - y))))
    assert 0 < apart <= 1e-15


@pytest.mark.parametrize("version", ["code", "scott_2010"])
def test_the_two_sodium_versions_differ_in_one_midpoint(version):
    file = _channel_file.load(FOLDER / "na.json")
    assert file.default == "code" and "-62.5 mV" in file.why
    mid = file.version(version).gates["h"].parts["inf"]["mid_mv"]
    assert (
        mid
        == {
            "code": constants.NA_VHALF_DEFAULT,
            "scott_2010": constants.NA_VHALF_SCOTT_2010,
        }[version]
    )


# (file, version): the open fraction of the model, of the gates x and y in
# the order the file has them. The second number is how far the file's sum
# of products may be from it: another order of the same float operations.
OPEN = {
    ("ih", "paper"): (lambda a: a, 0.0),
    ("ih_khurana_2011", "paper"): (
        lambda a, b: b + TWO_GATE.fast_share * (a - b),
        1e-15,
    ),
    ("kht", "code"): (constants.p_open, 0.0),
    ("kht_nabel_2019", "paper"): (lambda p: constants.p_open(p, 2), 0.0),
    ("klt", "code"): (lambda w, z: w**4 * z, 0.0),
    ("kv7", "paper"): (lambda u: u, 0.0),
    ("na", "code"): (constants.na_open, 1e-15),
    ("na", "scott_2010"): (constants.na_open, 1e-15),
}


def test_every_version_of_every_file_has_the_open_fraction_of_its_model():
    # the default version alone left the other one of na.json unchecked
    rng = np.random.default_rng(613)
    values = rng.random((2, 20_000))
    in_files = {
        (path.stem, version): content
        for path in FOLDER.iterdir()
        for version, content in _channel_file.load(path).versions.items()
    }
    assert set(in_files) == set(OPEN)
    for key, content in in_files.items():
        model, room = OPEN[key]
        gates = dict(zip(content.gates, values, strict=False))
        apart = np.abs(content.open(gates) - model(*gates.values()))
        assert np.max(apart) <= room, key


def test_the_files_are_those_the_script_makes(load_script, tmp_path, capsys):
    # scripts/channel_files.py makes the files from constants.py: a number
    # changed in one of the two and not in the other fails here
    script = load_script("channel_files")
    on_disk = {
        path.name: path.read_text(encoding="utf-8") for path in FOLDER.iterdir()
    }
    assert script.files() == on_disk
    assert script.main(["--folder", str(FOLDER)]) == 0
    # a folder without them: it says so and writes only when asked to
    assert script.main(["--folder", str(tmp_path)]) == 1
    assert "would write na.json" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
    assert script.main(["--folder", str(tmp_path), "--write"]) == 0
    written = {
        path.name: path.read_text(encoding="utf-8")
        for path in tmp_path.iterdir()
    }
    assert written == on_disk
