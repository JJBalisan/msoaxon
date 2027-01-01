"""The channel file's schema and its plain Python evaluation (#612).

What the format is, and what was left out of it, is in the docstring of
msoaxon/_channel_file.py. Today's channels as such files are #613
(tests/test_channel_files_today.py).
"""

import copy
import json

import numpy as np
import pytest

from msoaxon import _channel_file

SIGMOID = {
    "function": "sigmoid",
    "base": 0.0,
    "scale": 1.0,
    "mid_mv": -40.0,
    "slope_mv": -5.0,
}
LINOID = {
    "function": "linoid",
    "scale_per_mv": 0.001,
    "mid_mv": -30.0,
    "slope_mv": 9.0,
}


def channel():
    """A valid file with every function and every gate mode."""
    return {
        "format": "msoaxon-channel",
        "version": 1,
        "name": "example",
        "ion": "nonspecific",
        "reversal_mv": -35.0,
        "source": "No paper: made for the tests.",
        "default": "paper",
        "why": "The paper's numbers are the ones its figures were made with.",
        "versions": {
            "paper": {
                "gates": {
                    "x": {
                        "mode": "inf_tau",
                        "inf": dict(SIGMOID),
                        "tau_ms": {
                            "function": "gaussian",
                            "base": 2.0,
                            "scale": 10.0,
                            "mid_mv": -60.0,
                            "width_mv2": 800.0,
                        },
                        "tau_scale": {
                            "kind": "q10",
                            "q10": 3.0,
                            "measured_c": 22.0,
                            "target_c": 35.0,
                        },
                    },
                    "y": {
                        "mode": "inf_rates",
                        "inf": {**SIGMOID, "slope_mv": 6.0, "power": 0.25},
                        "numerator_ms": 100.0,
                        "base_ms": 1.5,
                        "terms": [
                            {
                                "function": "exponential",
                                "scale": 6.0,
                                "mid_mv": -60.0,
                                "slope_mv": 6.0,
                            },
                            dict(LINOID),
                        ],
                    },
                    "u": {
                        "mode": "alpha_beta",
                        "alpha_per_ms": dict(LINOID),
                        "beta_per_ms": {
                            **LINOID,
                            "scale_per_mv": -0.001,
                            "slope_mv": -9.0,
                        },
                        "tau_scale": {"kind": "times", "value": 0.36},
                    },
                },
                "open": [
                    {"weight": 0.7, "powers": {"x": 4, "y": 1}},
                    {"weight": 0.3, "powers": {"u": 1}},
                ],
            },
            "code": {
                "note": "The code has no gate at all.",
                "gates": {},
                "open": [{"weight": 1.0, "powers": {}}],
            },
        },
    }


def changed(path, value):
    """channel() with the field at `path` set, or removed for value ...."""
    data = channel()
    *parents, last = path
    at = data
    for key in parents:
        at = at[key]
    if value is ...:
        del at[last]
    else:
        at[last] = value
    return data


GATES = ("versions", "paper", "gates")
X, Y, U = (*GATES, "x"), (*GATES, "y"), (*GATES, "u")
OPEN = ("versions", "paper", "open")

# (path, new value or ... to remove it, what the message must say)
REFUSED = [
    (("colour",), "red", "colour: unknown field"),
    (("format",), "neuroml", "format: must be 'msoaxon-channel'"),
    (("version",), 2, "version: this reader knows version 1, got 2"),
    (("version",), True, "version: this reader knows version 1"),
    (("version",), ..., "version: missing"),
    (("name",), "Na+", "name: must be a name"),
    (("ion",), "ca", "ion: must be one of na, k, nonspecific"),
    (("reversal_mv",), ..., "reversal_mv: missing"),
    (("reversal_mv",), 500, "reversal_mv: must be between -200 and 200"),
    (("source",), "", "source: must be text"),
    (("source",), ..., "source: missing"),
    (("notes",), 3, "notes: must be text"),
    (("default",), "matlab", "default: must be one of paper, code"),
    (("why",), ..., "why: missing"),
    (("versions",), {}, "versions: must have 1 to 8 entries"),
    (("versions",), [], "versions: must be an object"),
    (("versions", "code", "units"), "mV", "versions.code.units: unknown"),
    (("versions", "code", "gates"), ..., "versions.code.gates: missing"),
    ((*GATES, "X2"), {}, "versions.paper.gates.X2: must be a name"),
    ((*X, "mode"), "markov", "x.mode: must be one of inf_tau, inf_rates"),
    ((*X, "mode"), ..., "x.mode: missing"),
    ((*X, "tau_ms"), ..., "x.tau_ms: missing"),
    ((*X, "terms"), [], "x.terms: unknown field"),
    ((*X, "inf", "function"), "eval", "x.inf.function: must be one of"),
    ((*X, "inf", "function"), ..., "x.inf.function: missing"),
    ((*X, "inf", "mid_mv"), ..., "x.inf.mid_mv: missing"),
    ((*X, "inf", "mid"), -40.0, 'x.inf.mid: unknown field; with its unit'),
    ((*X, "inf", "mid_mv"), "-40", "x.inf.mid_mv: must be a number"),
    ((*X, "inf", "mid_mv"), True, "x.inf.mid_mv: must be a number"),
    ((*X, "inf", "mid_mv"), 1e999, "x.inf.mid_mv: must be between"),
    ((*X, "inf", "slope_mv"), 0, "x.inf.slope_mv: must be between 0.5"),
    ((*X, "inf", "slope_mv"), -0.1, "x.inf.slope_mv: must be between 0.5"),
    ((*X, "inf", "power"), 0, "x.inf.power: must be between"),
    ((*X, "inf", "scale"), 2.0, "x.inf: must stay between 0 and 1"),
    ((*X, "tau_ms", "base"), -20.0, "x.tau_ms: must stay between 1e-09"),
    ((*X, "tau_ms", "width_mv2"), 0, "x.tau_ms.width_mv2: must be between"),
    ((*X, "tau_scale", "kind"), "arrhenius", "tau_scale.kind: must be one"),
    ((*X, "tau_scale", "q10"), 0.5, "tau_scale.q10: must be between 1"),
    ((*X, "tau_scale", "value"), 2, "tau_scale.value: unknown field"),
    ((*Y, "numerator_ms"), 0, "y.numerator_ms: must be between"),
    ((*Y, "base_ms"), -1, "y.base_ms: must be between 0"),
    ((*Y, "terms"), [], "y.terms: must have 1 to 8 entries"),
    ((*Y, "terms"), {}, "y.terms: must be a list"),
    ((*Y, "terms", 0, "scale"), -6.0, "y.tau_ms: must stay between"),
    ((*U, "beta_per_ms"), ..., "u.beta_per_ms: missing"),
    ((*U, "beta_per_ms", "scale_per_mv"), 0.001, "u.inf: must stay"),
    (OPEN, [], "open: must have 1 to 8 entries"),
    ((*OPEN, 0, "weight"), 0, "open[0].weight: must be between"),
    ((*OPEN, 0, "weight"), 0.8, "open: the weights must not sum to more"),
    ((*OPEN, 0, "powers", "x"), 1.5, "powers.x: must be a whole number"),
    ((*OPEN, 0, "powers", "x"), True, "powers.x: must be a whole number"),
    ((*OPEN, 0, "powers", "x"), 0, "powers.x: must be a whole number from 1"),
    ((*OPEN, 0, "powers", "n"), 2, "powers.n: is not one of the gates"),
    ((*OPEN, 1, "powers"), {}, "gates.u: is in no term of open"),
    ((*OPEN, 0, "gates"), {}, "open[0].gates: unknown field"),
]


@pytest.mark.parametrize(
    ("path", "value", "said"),
    REFUSED,
    ids=[".".join(map(str, path)) + f"={v!r}"[:12] for path, v, _ in REFUSED],
)
def test_a_wrong_field_is_refused_by_name(path, value, said):
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.parse(changed(path, value), "example.json")
    assert str(error.value).startswith("example.json: ")
    assert said in str(error.value)


def test_the_example_is_valid_and_keeps_its_text():
    c = _channel_file.parse(channel(), "example.json")
    assert (c.name, c.ion, c.reversal_mv) == ("example", "nonspecific", -35.0)
    assert c.default == "paper" and list(c.versions) == ["paper", "code"]
    assert c.version() is c.versions["paper"]
    assert c.version("code").note == "The code has no gate at all."
    assert c.source.startswith("No paper") and c.why.startswith("The paper")
    assert c.notes == ""


def test_parsing_leaves_the_data_as_it_was():
    data = channel()
    before = copy.deepcopy(data)
    _channel_file.parse(data, "example.json")
    assert data == before


def test_an_ion_with_its_own_reversal_takes_none_from_the_file():
    data = changed(("ion",), "k")
    with pytest.raises(_channel_file.ChannelFileError, match="reversal_mv"):
        _channel_file.parse(data, "example.json")
    del data["reversal_mv"]
    assert _channel_file.parse(data, "example.json").reversal_mv is None


def test_one_version_needs_no_reason():
    data = changed(("why",), ...)
    del data["versions"]["code"]
    assert _channel_file.parse(data, "example.json").why == ""


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("[1, 2]", "must be an object"),
        ("{", "is not JSON"),
        ('{"name": NaN}', "NaN is not a number of JSON"),
        ('{"name": -Infinity}', "-Infinity is not a number of JSON"),
        ('{"name": "a", "name": "b"}', '"name" is there twice'),
        ("\xff", "is not JSON"),
    ],
)
def test_a_file_that_is_not_strict_json_is_refused(tmp_path, text, said):
    path = tmp_path / "bad.json"
    path.write_bytes(text.encode("latin-1"))
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.load(path)
    assert str(error.value).startswith("bad.json: ")
    assert said in str(error.value)


def test_a_file_is_read_and_a_large_one_is_not(tmp_path):
    path = tmp_path / "example.json"
    path.write_text(json.dumps(channel()), encoding="utf-8")
    assert _channel_file.load(path).name == "example"
    data = changed(("notes",), "x" * _channel_file.MAX_BYTES)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(_channel_file.ChannelFileError, match="larger than"):
        _channel_file.load(path)


# --- the evaluation -----------------------------------------------------------

V = np.array([-120.0, -60.0, -40.0, -30.0, 0.0, 60.0])


def gates():
    return _channel_file.parse(channel(), "example.json").version().gates


def test_the_sigmoid_and_the_gaussian_with_a_q10():
    x = gates()["x"]
    assert np.array_equal(x.inf(V), 1.0 / (1.0 + np.exp((V + 40.0) / -5.0)))
    factor = 3.0 ** ((22.0 - 35.0) / 10.0)
    tau = factor * (2.0 + 10.0 * np.exp(-((V + 60.0) ** 2) / 800.0))
    assert np.array_equal(x.tau_ms(V), tau)
    assert x.inf(-40.0) == 0.5 and isinstance(x.inf(-40.0), float)


def test_a_power_of_the_sigmoid_and_a_time_constant_from_rates():
    y = gates()["y"]
    np.testing.assert_allclose(
        y.inf(V), (1.0 + np.exp((V + 40.0) / 6.0)) ** -0.25, rtol=1e-15
    )
    x = (V + 30.0) / 9.0
    with np.errstate(invalid="ignore"):
        linoid = np.where(x == 0, 1.0, x / (1.0 - np.exp(-x)))
    total = 6.0 * np.exp((V + 60.0) / 6.0) + 0.001 * 9.0 * linoid
    np.testing.assert_allclose(y.tau_ms(V), 100.0 / total + 1.5, rtol=1e-14)


def test_two_rates_make_a_steady_state_and_a_time_constant():
    u = gates()["u"]
    x = (V + 30.0) / 9.0
    np.testing.assert_allclose(u.inf(V), 1 / (1 + np.exp(-x)), rtol=1e-14)
    # both rates are 0.001 * 9 at the linoid's zero point, -30 mV
    assert u.inf(-30.0) == 0.5
    assert u.tau_ms(-30.0) == 0.36 * (1.0 / (2 * 0.001 * 9.0))


@pytest.mark.parametrize("slope", [9.0, -9.0, 0.5])
def test_the_linoid_at_and_around_its_zero_point(slope):
    f = {**LINOID, "slope_mv": slope}
    at = -30.0
    steps = [0.0, 5e-15, 1e-12, 1e-9, 1e-6, 1e-3]
    v = np.array([at + s for s in steps] + [at - s for s in steps])
    got = _channel_file.value(f, v)
    x = (v - at) / slope
    # x / (1 - exp(-x)) = 1 + x / 2 + x^2 / 12 - x^4 / 720 + ...
    series = 1 + x / 2 + x**2 / 12 - x**4 / 720 + x**6 / 30240
    np.testing.assert_allclose(got, 0.001 * slope * series, rtol=1e-13)
    assert _channel_file.value(f, at) == 0.001 * slope
    # far from it, on both sides, no overflow and no NaN
    with np.errstate(all="raise"):
        far = _channel_file.value(f, np.array([-200.0, 200.0]))
    x = (np.array([-200.0, 200.0]) - at) / slope
    np.testing.assert_allclose(far, 0.001 * slope * x / -np.expm1(-x))


def test_a_constant_has_the_shape_of_the_voltages():
    f = {"function": "constant", "value": 0.8}
    assert _channel_file.value(f, -60.0) == 0.8
    assert np.array_equal(_channel_file.value(f, V), np.full(6, 0.8))


def test_the_open_fraction_is_a_sum_of_products():
    version = _channel_file.parse(channel(), "example.json").version()
    got = version.open({"x": 0.5, "y": 0.25, "u": 0.125})
    assert got == 0.7 * 0.5**4 * 0.25 + 0.3 * 0.125
    x = np.array([0.0, 0.5, 1.0])
    got = version.open({"x": x, "y": 1.0, "u": 1.0})
    np.testing.assert_allclose(got, 0.7 * x**4 + 0.3, rtol=1e-15)
    code = _channel_file.parse(channel(), "example.json").version("code")
    assert code.open({}) == 1.0
    with pytest.raises(KeyError):
        version.open({"x": 0.5})


def test_no_python_in_a_file_is_run():
    # a function is a name of a fixed table, never an expression
    data = changed((*X, "inf", "function"), "__import__('os').getcwd()")
    with pytest.raises(_channel_file.ChannelFileError, match="must be one of"):
        _channel_file.parse(data, "example.json")
    assert not hasattr(_channel_file, "eval")


def test_a_file_nested_too_deeply_is_refused(tmp_path):
    # deeper than Python's decoder goes: its RecursionError must not leave
    path = tmp_path / "deep.json"
    path.write_text("[" * 60000, encoding="utf-8")
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.load(path)
    assert str(error.value) == "deep.json: is nested too deeply"


# --- whole numbers too long to print ----------------------------------------


@pytest.mark.parametrize(
    "digits",
    ["9" * 4500, "-" + "9" * 4500, "9" * 40],
    ids=["4500", "negative", "40"],
)
@pytest.mark.parametrize("field", ["reversal_mv", "version"])
def test_a_file_with_a_huge_whole_number_is_refused_by_name(
    tmp_path, field, digits
):
    # Python refuses to read a whole number of more than 4300 digits with
    # a plain ValueError: it must not leave load() as that
    text = json.dumps(changed((field,), 12345)).replace("12345", digits)
    path = tmp_path / "huge.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.load(path)
    assert str(error.value).startswith(f"huge.json: {field}: ")
    assert len(str(error.value)) < 200


@pytest.mark.parametrize(
    "path",
    [
        ("reversal_mv",),
        ("version",),
        ("format",),
        ("source",),
        (*X, "inf", "mid_mv"),
        (*OPEN, 0, "weight"),
        (*OPEN, 0, "powers", "x"),
    ],
    ids=lambda path: str(path[-1]),
)
@pytest.mark.parametrize(
    "huge",
    [10**5000, -(10**5000), "x" * 5000],
    ids=["whole", "negative", "text"],
)
def test_parse_names_the_field_of_a_huge_value_and_prints_it_short(path, huge):
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.parse(changed(path, huge), "example.json")
    said = str(error.value)
    assert said.startswith("example.json: ") and f"{path[-1]}: " in said
    assert len(said) < 300
