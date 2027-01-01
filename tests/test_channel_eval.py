"""The gates of channel files in Rust equal the Python evaluation (#615).

msoaxon/_channel_file.py is the reference. A gate goes to Rust as a table of
numbers (rust/msoaxon-engine/src/channel.rs describes it; `table` below
writes it), and its curves come back from a function that is there for these
tests only.

Every gate of every file of tests/data/channels, of the example file and of
Hodgkin and Huxley's, every function of test_channel_file's list and 3,000
gates of chance are compared from -200 to +100 mV. The limit is 1e-12 of the
value, or of its function's base where that is larger: the float order is
the same, so only `exp` and `pow` differ, by a last digit or two, and a test
moves the reference's by two to show that the limit then holds. The slopes
are held to finite differences of the Python curves.
"""

import numpy as np
import pytest
import test_channel_file as files
import test_channel_files_today as today

from msoaxon import _channel_file, _fast

FIELDS = {
    "constant": ("value",),
    "sigmoid": ("base", "scale", "mid_mv", "slope_mv", "power"),
    "exponential": ("scale", "mid_mv", "slope_mv"),
    "linoid": ("scale_per_mv", "mid_mv", "slope_mv"),
    "gaussian": ("base", "scale", "mid_mv", "width_mv2"),
}
ORDER = {
    "inf_tau": ("inf", "tau_ms"),
    "inf_rates": ("inf", "terms"),
    "alpha_beta": ("alpha_per_ms", "beta_per_ms"),
}
ONE = {"function": "constant", "value": 1.0}
LIMIT = 1e-12
# [mV]: the range of a file's curves, every 0.01 mV
GRID = np.round(np.arange(-200.0, 100.005, 0.01), 2)


def row(f):
    numbers = [f.get(key, 1.0) for key in FIELDS[f["function"]]]
    kind = list(FIELDS).index(f["function"])
    return [kind, *numbers, *[0.0] * (5 - len(numbers))]


def table(mode, parts, scale=None):
    """The table of a gate, as channel.rs reads it."""
    functions = []
    for key in ORDER[mode]:
        functions += parts[key] if key == "terms" else [parts[key]]
    if scale is None:
        kind, factor = 0, 0.0
    elif scale["kind"] == "q10":
        degrees = scale["measured_c"] - scale["target_c"]
        kind, factor = 1, scale["q10"] ** (degrees / 10.0)
    else:
        kind, factor = 1 + (scale["kind"] == "over"), scale["value"]
    head = [
        list(ORDER).index(mode),
        kind,
        factor,
        parts.get("numerator_ms", 0.0),
        parts.get("base_ms", 0.0),
    ]
    return np.array(head + sum(map(row, functions), []), dtype=float)


def voltages(mids):
    """The grid, and each midpoint with neighbours on both sides."""
    near = [
        mid + sign * step
        for mid in mids
        for step in (0.0, 1e-13, 1e-9, 1e-6)
        for sign in (1, -1)
    ]
    v = np.concatenate([GRID, near])
    return v[(v >= -200.0) & (v <= 100.0)]


def mids_of(gate):
    parts = [gate.parts[key] for key in ORDER[gate.mode]]
    flat = sum((list(p) if isinstance(p, tuple) else [p] for p in parts), [])
    return [f["mid_mv"] for f in flat if "mid_mv" in f]


def same(got, want, what, base=0.0):
    """Asserts got is want to LIMIT of its size (1e-300: both round to 0).

    The size is the larger of the value and `base`, the base of its
    function: where base and scale cancel, the value is small, and a last
    digit of exp is a last digit of the base, not of the value.
    """
    assert np.all(np.isfinite(got)), what
    off = np.abs(got - want) - LIMIT * np.maximum(np.abs(want), abs(base))
    assert off.max() <= 1e-300, (what, off.max())


def base_of(f):
    return f.get("base", 0.0)


def compare(gate, what):
    v = voltages(mids_of(gate))
    numbers = table(gate.mode, gate.parts, gate.scale)
    inf, tau, *_ = _fast._ext._channel_curves(numbers, v)
    # the bases of x_inf and of an inf_tau gate's tau, the latter scaled
    # as the time constant is
    bases = [base_of(gate.parts.get(key, {})) for key in ("inf", "tau_ms")]
    kind, factor = numbers[1:3]
    scaled = {0: 1.0, 1: factor, 2: 1.0 / (factor or 1.0)}[int(kind)]
    same(inf, gate.inf(v), (what, "inf"), bases[0])
    same(tau, gate.tau_ms(v), (what, "tau"), bases[1] * scaled)


def file_gates():
    channels = [
        _channel_file.load(path) for path in sorted(today.FOLDER.glob("*.json"))
    ]
    channels.append(_channel_file.parse(files.channel()))
    for c in channels:
        for version, content in c.versions.items():
            for name, gate in content.gates.items():
                yield pytest.param(gate, id=f"{c.name}-{version}-{name}")
    for name, gate in files.hodgkin_huxley().items():
        parsed = _channel_file.parse(files.changed(files.X, gate))
        yield pytest.param(parsed.version().gates["x"], id=f"hh-{name}")


FILE_GATES = list(file_gates())


def test_the_files_of_today_are_all_there():
    # 7 files: 2 sodium versions of 2 gates, 5 files of 1 gate, KLT and the
    # two-gate h of 2; the example's gates and Hodgkin and Huxley's 3
    assert len(FILE_GATES) >= 4 + 5 + 4 + 3


@pytest.mark.parametrize("gate", FILE_GATES)
def test_a_files_gate_has_pythons_curves(gate):
    compare(gate, "a file's gate")


@pytest.mark.parametrize("gate", FILE_GATES)
def test_a_files_slopes_are_finite_differences_of_pythons_curves(gate):
    v = voltages(mids_of(gate))
    step = 1e-3
    _, _, d_inf, d_tau = _fast._ext._channel_curves(
        table(gate.mode, gate.parts, gate.scale), v
    )
    for curve, slope in ((gate.inf, d_inf), (gate.tau_ms, d_tau)):
        fd = (curve(v + step) - curve(v - step)) / (2 * step)
        room = 1e-5 * (np.abs(slope) + np.abs(curve(v)))
        assert np.all(np.abs(fd - slope) <= room)


# Beyond a file's bounds, where the exponents overflow and underflow: Python's
# `value` takes any numbers, and so does the table.
STEEP = [
    {**f, "slope_mv": slope}
    for slope in (0.05, -0.05)
    for f in (
        {**files.SIGMOID, "base": 0.3, "scale": -0.7, "power": 1.0},
        {**files.SIGMOID, "base": 0.3, "scale": 0.7, "power": 2.5},
        files.exponential(2.0, -50.5, 1.0),
        {**files.LINOID, "scale_per_mv": 0.1, "mid_mv": -50.5},
    )
] + [files.gaussian(2.0, 1.0, -50.5, 1e-9)]


def test_every_kind_of_function_has_pythons_values():
    functions = files.FUNCTIONS + STEEP
    assert {f["function"] for f in functions} == set(FIELDS)
    for f in functions:
        v = voltages([f["mid_mv"]] if "mid_mv" in f else [])
        got, *_ = _fast._ext._channel_curves(
            table("inf_tau", {"inf": f, "tau_ms": ONE}), v
        )
        with np.errstate(over="ignore"):
            same(got, _channel_file.value(f, v), f, base_of(f))


def test_gates_of_chance_have_pythons_curves(count=3000):
    rng = np.random.default_rng(615)
    loaded = 0
    for _ in range(count):
        gate = files._random_gate(rng)
        try:
            c = _channel_file.parse(files.changed(files.X, gate))
        except _channel_file.ChannelFileError:
            continue
        loaded += 1
        compare(c.version().gates["x"], gate)
    assert loaded >= count // 3


def _shifted(x, units):
    """x, its finite values but 0 moved `units` units in the last place."""
    x = np.asarray(x, dtype=float)
    out = x
    for _ in range(abs(units)):
        out = np.nextafter(out, np.inf if units > 0 else -np.inf)
    return np.where(np.isfinite(x) & (x != 0.0), out, x)


class _OffPower(np.ndarray):
    """An array whose power is `units` units in the last place off."""

    units = 0

    def __pow__(self, power):
        return _shifted(np.asarray(self) ** power, self.units)


class _OffNumpy:
    """numpy with an exp and an expm1 that are some units off.

    What exp returns has a power that is off too: the reference raises
    1 + exp(x) to a sigmoid's power.
    """

    def __init__(self, exp, expm1):
        self._exp, self._expm1 = exp, expm1

    def __getattr__(self, name):
        return getattr(np, name)

    def exp(self, x):
        return _shifted(np.exp(x), self._exp).view(_OffPower)

    def expm1(self, x):
        return _shifted(np.expm1(x), self._expm1)


@pytest.mark.parametrize("exp", [-2, 2])
@pytest.mark.parametrize("power", [-2, 2])
@pytest.mark.parametrize("expm1", [-2, 2])
def test_the_limit_holds_for_an_exp_and_a_pow_two_units_off(
    monkeypatch, exp, power, expm1
):
    # Rust's exp and pow are not numpy's on every system: the comparisons
    # must hold when the reference's are two units in the last place off
    monkeypatch.setattr(_channel_file, "np", _OffNumpy(exp, expm1))
    monkeypatch.setattr(_OffPower, "units", power)
    test_every_kind_of_function_has_pythons_values()
    for gate in FILE_GATES:
        compare(gate.values[0], gate.id)
    test_gates_of_chance_have_pythons_curves(300)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({0: 3.0}, "the mode must be a whole number from 0 to 2, got 3"),
        ({5: 7.0}, "a function's kind must be a whole number from 0 to 4"),
        ({9: 0.0}, "a slope must not be 0"),
        ({2: np.nan}, "every number must be finite, got nan"),
        ({3: 1.0}, "numerator_ms and base_ms are 0 but for mode 1"),
        (slice(0, 4), "is shorter than its five leading numbers"),
        (slice(0, 16), "must have 2 to 9 functions of six numbers each"),
    ],
)
def test_a_wrong_table_is_refused_with_a_text(change, said):
    good = table(
        "inf_tau", {"inf": {**files.SIGMOID, "power": 1.0}, "tau_ms": ONE}
    )
    if isinstance(change, slice):
        wrong = good[change]
    else:
        wrong = good.copy()
        for place, value in change.items():
            wrong[place] = value
    with pytest.raises(ValueError, match=f"gate table: {said}"):
        _fast._ext._channel_curves(wrong, GRID)
