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
    # deeper than Python's decoder goes: its RecursionError must not leave.
    # Python 3.14 goes as deep as its stack allows, on Linux to the end of
    # this file, which is then no JSON
    path = tmp_path / "deep.json"
    path.write_text("[" * 60000, encoding="utf-8")
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.load(path)
    assert str(error.value).startswith(
        ("deep.json: is nested too deeply", "deep.json: is not JSON in UTF-8:")
    )
    # and one that is JSON is refused for what it holds, at any depth
    path.write_text("[" * 60000 + "]" * 60000, encoding="utf-8")
    with pytest.raises(_channel_file.ChannelFileError, match="^deep.json"):
        _channel_file.load(path)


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


# --- a gate's limits hold at every voltage, not only at whole mV ------------

LOW, HIGH = -200.0, 100.0


def gaussian(base, scale, mid=-50.5, width=800.0):
    return {
        "function": "gaussian",
        "base": base,
        "scale": scale,
        "mid_mv": mid,
        "width_mv2": width,
    }


def exponential(scale, mid, slope):
    return {
        "function": "exponential",
        "scale": scale,
        "mid_mv": mid,
        "slope_mv": slope,
    }


def constant(value):
    return {"function": "constant", "value": value}


def rates(numerator, base, *terms):
    return {
        "mode": "inf_rates",
        "inf": dict(SIGMOID),
        "numerator_ms": numerator,
        "base_ms": base,
        "terms": list(terms),
    }


# Each passed the check at whole mV and then went wrong at -50.5 mV.
BETWEEN_WHOLE_MV = {
    "a pole": rates(0.01, 10.0, constant(-1.0), exponential(1.0, -50.5, 10.0)),
    "0 / 0": {
        "mode": "alpha_beta",
        "alpha_per_ms": gaussian(1.0, -1.0),
        "beta_per_ms": gaussian(1.0, -1.0),
    },
    "a narrow peak": {
        "mode": "inf_tau",
        "inf": gaussian(0.5, 1e9, width=1e-6),
        "tau_ms": gaussian(1.0, -1.0, width=1e-6),
    },
    "an overflow": rates(
        1e9, 0.0, gaussian(1.0, -1.0, width=1e-6), constant(1e-305)
    ),
}


@pytest.mark.parametrize(
    "gate", BETWEEN_WHOLE_MV.values(), ids=BETWEEN_WHOLE_MV
)
def test_a_gate_that_fails_between_two_whole_mv_is_refused(gate):
    with pytest.raises(_channel_file.ChannelFileError, match="must stay"):
        _channel_file.parse(changed(X, gate), "example.json")


def _voltages(rng, mids=()):
    """The range's ends, the midpoints, their neighbours and 2,000 others."""
    points = [LOW, HIGH, *mids]
    near = [p + s * d for p in points for d in (1e-13, 1e-9) for s in (1, -1)]
    near += [np.nextafter(LOW, 0.0), np.nextafter(HIGH, 0.0)]
    v = np.concatenate([points, near, rng.uniform(LOW, HIGH, 2000)])
    return v[(v >= LOW) & (v <= HIGH)]


MIDS = (LOW, -50.5, HIGH)  # a midpoint, or a linoid's zero point, at an end
SLOPES = (0.5, -0.5, 7.0, -7.0, 1000.0, -1000.0)
FUNCTIONS = [
    *(
        {
            **SIGMOID,
            "base": b,
            "scale": s,
            "mid_mv": m,
            "slope_mv": k,
            "power": p,
        }
        for b in (0.0, 0.3)
        for s in (1.0, -0.7)
        for m in MIDS
        for k in SLOPES
        for p in (1.0, 1e-3, 0.25, 3.0, 8.0)
    ),
    *(exponential(s, m, k) for s in (2.0, -2.0) for m in MIDS for k in SLOPES),
    *(
        {**LINOID, "scale_per_mv": s, "mid_mv": m, "slope_mv": k}
        for s in (0.1, -0.1)
        for m in MIDS
        for k in SLOPES
    ),
    *(
        gaussian(b, s, m, w)
        for b in (0.0, 2.0)
        for s in (1.0, -1.0)
        for m in MIDS
        for w in (1e-6, 1.0, 800.0, 1e6)
    ),
    constant(-3.0),
]


def test_the_range_of_each_function_on_each_piece_is_at_the_piece_s_ends():
    # The claim the check of a gate rests on. The range is cut at a few
    # fixed voltages and at the function's mid_mv; on each piece the
    # function rises or falls all the way.
    rng = np.random.default_rng(612)
    inside = np.concatenate([[0.0, 1e-15, 1e-9, 0.5], rng.random(200)])
    inside = np.concatenate([inside, 1.0 - inside])
    for f in FUNCTIONS:
        knots, lows, highs = _channel_file._pieces([f])
        assert {LOW, HIGH, f.get("mid_mv", LOW)} <= set(knots), f
        assert 7 <= len(knots) <= 8 and np.all(np.diff(knots) > 0), f
        assert np.all(np.isfinite(lows)) and np.all(np.isfinite(highs)), f
        for a, b, low, high in zip(
            knots[:-1], knots[1:], lows[0], highs[0], strict=True
        ):
            y = _channel_file.value(f, np.clip(a + (b - a) * inside, a, b))
            # A linoid's range has its own margin. The others are right to
            # the last bit with NumPy 2.5.3 on x86-64; the 2 ulp are for
            # another exp.
            room = 2 * np.spacing(max(abs(low), abs(high)))
            room *= f["function"] != "linoid"
            assert low - room <= y.min() and y.max() <= high + room, (f, a)
        assert _channel_file._range(f) == (lows.min(), highs.max()), f


def _random_function(rng, positive):
    sign = 1.0 if positive or rng.random() < 0.5 else -1.0
    size = sign * 10.0 ** rng.uniform(-4, 3)
    mid = float(rng.choice([*MIDS, rng.uniform(LOW, HIGH)]))
    slope = float(rng.choice([-1, 1]) * 10.0 ** rng.uniform(np.log10(0.5), 3))
    kind = rng.choice(list(_channel_file._FUNCTIONS))
    if kind == "constant":
        return constant(size)
    if kind == "exponential":
        return exponential(size, mid, slope)
    if kind == "linoid":
        # its sign is the one of scale_per_mv * slope_mv
        return {
            **LINOID,
            "scale_per_mv": size,
            "mid_mv": mid,
            "slope_mv": slope,
        }
    base = float(rng.choice([0.0, 10.0 ** rng.uniform(-4, 3)]))
    if kind == "gaussian":
        return gaussian(base, size, mid, 10.0 ** rng.uniform(-6, 6))
    power = float(rng.choice([1.0, rng.uniform(1e-3, 8.0)]))
    return {
        **SIGMOID,
        "base": base,
        "scale": size,
        "mid_mv": mid,
        "slope_mv": slope,
        "power": power,
    }


def _random_gate(rng):
    positive = rng.random() < 0.8
    inf = {
        **SIGMOID,
        "mid_mv": rng.uniform(LOW, HIGH),
        "slope_mv": float(rng.choice(SLOPES)),
        "power": float(rng.choice([1.0, 0.25, 4.0])),
    }
    if rng.random() < 0.2:
        inf = _random_function(rng, positive)
    mode = rng.choice(list(_channel_file._MODES))
    if mode == "inf_tau":
        gate = {"inf": inf, "tau_ms": _random_function(rng, positive)}
    elif mode == "inf_rates":
        terms = [
            _random_function(rng, positive) for _ in range(rng.integers(1, 4))
        ]
        gate = rates(10.0 ** rng.uniform(-3, 6), rng.choice([0.0, 1.5]), *terms)
        gate["inf"] = inf
    else:
        gate = {
            "alpha_per_ms": _random_function(rng, positive),
            "beta_per_ms": _random_function(rng, positive),
        }
    scales = [
        None,
        {"kind": "times", "value": 10.0 ** rng.uniform(-6, 6)},
        {"kind": "over", "value": 10.0 ** rng.uniform(-6, 6)},
        {"kind": "q10", "q10": 3.0, "measured_c": 22.0, "target_c": 37.0},
    ]
    scale = scales[rng.integers(4)]
    return {
        "mode": str(mode),
        **gate,
        **({"tau_scale": scale} if scale else {}),
    }


def test_whatever_gate_loads_is_finite_and_in_its_limits_at_any_voltage():
    rng = np.random.default_rng(612)
    loaded = 0
    for _ in range(3000):
        gate = _random_gate(rng)
        try:
            c = _channel_file.parse(changed(X, gate), "example.json")
        except _channel_file.ChannelFileError:
            continue
        loaded += 1
        x = c.version().gates["x"]
        mids = [f["mid_mv"] for f in _functions(gate) if "mid_mv" in f]
        v = _voltages(rng, mids)
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            inf, tau = x.inf(v), x.tau_ms(v)
        assert np.all((inf >= 0.0) & (inf <= 1.0)), gate
        assert np.all((tau >= 1e-9) & (tau <= 1e12)), gate
    # 1,687 of the 3,000 gates of this seed load
    assert loaded >= 1000


def _functions(gate):
    for part in gate.values():
        for f in part if isinstance(part, list) else [part]:
            if isinstance(f, dict) and "function" in f:
                yield f


def hodgkin_huxley():
    """The three gates of Hodgkin and Huxley 1952, at rest -65 mV."""

    def linoid(scale, mid):
        return {
            **LINOID,
            "scale_per_mv": scale,
            "mid_mv": mid,
            "slope_mv": 10.0,
        }

    def gate(alpha, beta):
        return {
            "mode": "alpha_beta",
            "alpha_per_ms": alpha,
            "beta_per_ms": beta,
        }

    return {
        "m": gate(linoid(0.1, -40.0), exponential(4.0, -65.0, -18.0)),
        "h": gate(
            exponential(0.07, -65.0, -20.0),
            {**SIGMOID, "mid_mv": -35.0, "slope_mv": -10.0},
        ),
        "n": gate(linoid(0.01, -55.0), exponential(0.125, -65.0, -80.0)),
    }


def test_the_equations_of_hodgkin_and_huxley_load():
    data = changed(GATES, hodgkin_huxley())
    data["versions"]["paper"]["open"] = [
        {"weight": 0.5, "powers": {"m": 3, "h": 1}},
        {"weight": 0.5, "powers": {"n": 4}},
    ]
    gates = _channel_file.parse(data, "hh.json").version().gates
    # at rest: m 0.0529, h 0.596, n 0.318
    rest = [gates[name].inf(-65.0) for name in "mhn"]
    np.testing.assert_allclose(rest, [0.05293, 0.59612, 0.31768], rtol=1e-4)


# (gate, what the refusal must say to change)
TOO_STRICT_FOR = [
    # never negative in total, but one term is
    (
        rates(1.0, 0.0, constant(2.0), gaussian(0.0, -1.0)),
        "terms[1] goes down to -1 there, and must not be negative",
    ),
    # exp((V + 75) / 0.5) + exp(-(V + 75) / 0.5), which is 2 or more,
    # written with midpoints at the ends: the two cross in the middle of a
    # piece, where the rule adds the lowest value that each has on it. The
    # time constant is 1 to 1.5 ms.
    (
        rates(
            1.0,
            1.0,
            exponential(np.exp(-250.0), -200.0, 0.5),
            exponential(np.exp(-350.0), 100.0, -0.5),
        ),
        "Cut the range where they cross: give one of them that mid_mv",
    ),
    # the rates are large enough; base_ms with its tau_scale is not
    (
        {
            **rates(1.0, 1e9, constant(1e9)),
            "tau_scale": {"kind": "times", "value": 1e6},
        },
        "base_ms with its tau_scale is 1e+15 ms",
    ),
    (
        {
            "mode": "alpha_beta",
            "alpha_per_ms": constant(1.0),
            "beta_per_ms": constant(-0.5),
        },
        "beta_per_ms goes down to -0.5 there, and must not be negative",
    ),
]


@pytest.mark.parametrize(("gate", "said"), TOO_STRICT_FOR)
def test_a_refused_gate_is_told_what_to_change(gate, said):
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.parse(changed(X, gate), "example.json")
    assert said in str(error.value)
    assert "from -200 to 100 mV" in str(error.value)


# --- the formula is the documented one over the whole range -----------------


def test_a_midpoint_is_inside_the_range_of_the_curves():
    # with one at 200 mV and a slope of 0.5 mV, an exponent passed 650 at
    # -200 mV and was held there: exp(-650) where the formula has exp(-800)
    for f in (SIGMOID, LINOID, exponential(1.0, -40.0, 5.0), gaussian(0, 1)):
        for mid in (100.001, 200.0, -200.001):
            with pytest.raises(_channel_file.ChannelFileError) as error:
                gate = {"mode": "inf_tau", "inf": SIGMOID, "tau_ms": f}
                gate["tau_ms"] = {**f, "mid_mv": mid}
                _channel_file.parse(changed(X, gate), "example.json")
            assert "x.tau_ms.mid_mv: must be between -200 and 100" in str(
                error.value
            )


@pytest.mark.parametrize("slope", [0.5, -0.5])
@pytest.mark.parametrize("mid", [LOW, HIGH])
def test_no_exponent_is_held_back_inside_the_range(mid, slope):
    v = np.array([LOW, HIGH])
    x = (v - mid) / slope  # up to 600 in size
    with np.errstate(all="raise"):
        got = _channel_file.value(exponential(3.0, mid, slope), v)
        assert np.array_equal(got, 3.0 * np.exp(x))
        f = {**LINOID, "mid_mv": mid, "slope_mv": slope}
        got = _channel_file.value(f, v)
    with np.errstate(invalid="ignore"):
        want = np.where(x == 0, 1.0, x / -np.expm1(-x))
    np.testing.assert_allclose(got, 0.001 * slope * want, rtol=1e-15)


# --- what parse() is given need not be from a JSON file ---------------------


@pytest.mark.parametrize(
    "key",
    [1, 10**5000, None, ("a", "b")],
    ids=["whole", "huge", "none", "tuple"],
)
@pytest.mark.parametrize(
    "path",
    [(), ("versions",), GATES, (*X, "inf"), (*OPEN, 0, "powers")],
    ids=lambda path: str(path[-1]) if path else "top",
)
def test_a_key_that_is_not_text_is_refused(path, key):
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.parse(changed((*path, key), {}), "example.json")
    field = ".".join(str(part) for part in path[-1:])
    assert str(error.value).startswith("example.json: ")
    assert (
        f"{field}: the key " in str(error.value) and len(str(error.value)) < 200
    )


@pytest.mark.parametrize(
    ("scale", "factor"),
    [
        ({"kind": "times", "value": 4.0}, 4.0),
        ({"kind": "over", "value": 4.0}, 0.25),
        (
            {"kind": "q10", "q10": 2.0, "measured_c": 25.0, "target_c": 35.0},
            0.5,
        ),
    ],
    ids=["times", "over", "q10"],
)
def test_each_kind_of_tau_scale(scale, factor):
    gate = {"mode": "inf_tau", "inf": SIGMOID, "tau_ms": constant(3.0)}
    plain = _channel_file.parse(changed(X, gate), "example.json")
    gate["tau_scale"] = scale
    scaled = _channel_file.parse(changed(X, gate), "example.json")
    assert plain.version().gates["x"].tau_ms(-60.0) == 3.0
    assert scaled.version().gates["x"].tau_ms(-60.0) == 3.0 * factor
    assert np.array_equal(
        scaled.version().gates["x"].tau_ms(V), 6 * [3 * factor]
    )


# --- published gates load ---------------------------------------------------


def efun(z):
    """na.mod's own: z / (exp(z) - 1), and 1 - z / 2 next to z = 0."""
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(z) < 1e-6, 1 - z / 2, z / np.expm1(z))


def mainen_sejnowski_h(celsius):
    """Na inactivation of Mainen & Sejnowski 1996 (Nature 382:363).

    Read on 1 January 2027 in na.mod of their model as ModelDB has it
    (accession 2488): with vm = v + vshift and vshift = -10 mV,

        a = Rd * qi * efun((thi1 - vm) / qi)      Rd 0.024, thi1 -50, qi 5
        b = Rg * qi * efun((vm - thi2) / qi)      Rg 0.0091, thi2 -75
        htau = 1 / tadj / (a + b)                 tadj = 2.3^((celsius-23)/10)
        hinf = 1 / (1 + exp((vm - thinf) / qinf)) thinf -65, qinf 6.2

    so every midpoint is 10 mV higher here. Each rate is nearly 0 on one
    side of its midpoint, and the two midpoints are 25 mV apart.
    """
    gate = rates(
        1.0,
        0.0,
        {**LINOID, "scale_per_mv": 0.024, "mid_mv": -40.0, "slope_mv": 5.0},
        {**LINOID, "scale_per_mv": -0.0091, "mid_mv": -65.0, "slope_mv": -5.0},
    )
    gate["inf"] = {**SIGMOID, "mid_mv": -55.0, "slope_mv": 6.2}
    if celsius != 23.0:
        gate["tau_scale"] = {
            "kind": "q10",
            "q10": 2.3,
            "measured_c": 23.0,
            "target_c": celsius,
        }
    return gate


@pytest.mark.parametrize("celsius", [23.0, 37.0])
def test_the_sodium_inactivation_of_mainen_and_sejnowski_loads(celsius):
    data = changed(X, mainen_sejnowski_h(celsius))
    h = _channel_file.parse(data, "na_ms96.json").version().gates["x"]
    v = np.array([-120.0, -80.0, -65.0, -52.5, -40.0, 0.0, 100.0])
    vm = v - 10.0
    a = 0.024 * 5.0 * efun((-50.0 - vm) / 5.0)
    b = 0.0091 * 5.0 * efun((vm + 75.0) / 5.0)
    tadj = 2.3 ** ((celsius - 23.0) / 10.0)
    np.testing.assert_allclose(h.tau_ms(v), 1.0 / tadj / (a + b), rtol=1e-12)
    np.testing.assert_allclose(
        h.inf(v), 1.0 / (1.0 + np.exp((vm + 65.0) / 6.2)), rtol=1e-12
    )
    # the slowest it gets is 30.8 ms at 23 C (at -62.2 mV)
    assert h.tau_ms(np.linspace(LOW, HIGH, 3001)).max() * tadj < 31.0


# The h gate of Schmidt-Hieber & Bischofberger 2010 (J Neurosci 30:10233),
# read on 1 January 2027 in mod/hhmfb.mod of their model as ModelDB has it
# (accession 128079), with the file's own numbers (vShift 12 mV,
# vShift_inact 0, hScale 1) and vS = v - vShift:
#     alpha = ah0 * exp(-vS / ah1)                 ah0 3.53747e-4, ah1 18.706
#     beta = bh0 / (exp(-(vS + bh1) / bh2) + 1)    bh0 6.62694, bh1 17.6769,
#                                                  bh2 13.3097
# dat/axon_HH.txt has the axon's numbers for the same form. Its other
# sodium file, na8st.mod, has eight states and is no gate of this format.
SCHMIDT_HIEBER_H = {
    "hhmfb.mod": (3.53747e-4, 18.706, 6.62694, 17.6769, 13.3097),
    "axon_HH.txt": (
        9.895685665384495e-04,
        2.515519071452841e01,
        5.006584218578470e00,
        8.051721906309496e00,
        1.677980646415787e01,
    ),
}


@pytest.mark.parametrize(
    "numbers", SCHMIDT_HIEBER_H.values(), ids=SCHMIDT_HIEBER_H
)
def test_the_sodium_inactivation_of_schmidt_hieber_loads(numbers):
    ah0, ah1, bh0, bh1, bh2 = numbers
    gate = {
        "mode": "alpha_beta",
        "alpha_per_ms": exponential(ah0, 12.0, -ah1),
        "beta_per_ms": {
            **SIGMOID,
            "scale": bh0,
            "mid_mv": 12.0 - bh1,
            "slope_mv": -bh2,
        },
    }
    h = _channel_file.parse(changed(X, gate), "h.json").version().gates["x"]
    v = np.array([-120.0, -80.0, -40.0, 0.0, 100.0])
    alpha = ah0 * np.exp(-(v - 12.0) / ah1)
    beta = bh0 / (np.exp(-((v - 12.0) + bh1) / bh2) + 1.0)
    np.testing.assert_allclose(h.tau_ms(v), 1.0 / (alpha + beta), rtol=1e-12)
    np.testing.assert_allclose(h.inf(v), alpha / (alpha + beta), rtol=1e-12)


@pytest.mark.parametrize("slope", [5.0, 1.5, 0.5])
def test_two_steep_rates_that_cross_between_their_midpoints_load(slope):
    # No published gate: the form of Mainen and Sejnowski's with steeper
    # slopes, down to the steepest a file may have.
    gate = rates(
        1.0,
        0.0,
        {**LINOID, "scale_per_mv": 0.03, "mid_mv": -45.0, "slope_mv": slope},
        {**LINOID, "scale_per_mv": -0.01, "mid_mv": -45.0, "slope_mv": -slope},
    )
    x = _channel_file.parse(changed(X, gate), "steep.json").version().gates["x"]
    assert 0 < x.tau_ms(np.linspace(LOW, HIGH, 3001)).max() < 100.0


# --- small things a second review found --------------------------------------


@pytest.mark.parametrize(
    ("weights", "loads"),
    [
        ([0.5, 0.5], True),
        ([0.125] * 8, True),
        ([0.1, 0.2, 0.3, 0.4], True),
        ([0.5000000005, 0.5000000005], False),
        ([0.125 + 1.25e-10] * 8, False),
    ],
)
def test_the_weights_of_an_open_fraction_add_up_to_1_at_most(weights, loads):
    data = changed(OPEN, [{"weight": w, "powers": {"x": 1}} for w in weights])
    data["versions"]["paper"]["open"][0]["powers"] = {"x": 1, "y": 1, "u": 1}
    if loads:
        version = _channel_file.parse(data, "example.json").version()
        assert version.open({"x": 1.0, "y": 1.0, "u": 1.0}) <= 1.0 + 1e-15
    else:
        with pytest.raises(_channel_file.ChannelFileError, match="sum to more"):
            _channel_file.parse(data, "example.json")


# (gate, voltage): each loaded, and was one step of rounding outside its
# limit at that voltage: a linoid's quotient rounds up to 5 ulp off
LINOID_ROUNDING = [
    (
        {
            "mode": "inf_tau",
            "inf": {
                **LINOID,
                "scale_per_mv": 0.0009999999999999757,
                "mid_mv": 99.99999999995076,
                "slope_mv": 1000.0,
            },
            "tau_ms": constant(1.0),
        },
        99.9999999999998,
    ),
    (
        {
            "mode": "inf_tau",
            "inf": constant(0.5),
            "tau_ms": {
                **LINOID,
                "scale_per_mv": 1.0000000000000006e-12,
                "mid_mv": -199.9999999999988,
                "slope_mv": 1000.0,
            },
        },
        -199.9999999999999,
    ),
    (
        {
            **rates(
                1.0,
                0.0,
                {
                    **LINOID,
                    "scale_per_mv": 1.0000000000000007e-15,
                    "mid_mv": -199.9999999999988,
                    "slope_mv": 1000.0,
                },
            ),
            "inf": constant(0.5),
        },
        -199.9999999999999,
    ),
]


@pytest.mark.parametrize(
    ("gate", "v"), LINOID_ROUNDING, ids=["inf", "low", "high"]
)
def test_a_linoid_at_a_limit_has_a_margin_for_its_rounding(gate, v):
    with pytest.raises(_channel_file.ChannelFileError, match="must stay"):
        _channel_file.parse(changed(X, gate), "example.json")
    # and a linoid that is not at a limit loads as before
    gate = {"mode": "inf_tau", "inf": SIGMOID, "tau_ms": dict(LINOID)}
    gate["tau_ms"]["mid_mv"] = LOW - 1e-12 + 1.0
    _channel_file.parse(changed(X, gate), "example.json")


@pytest.mark.parametrize(
    "path", [(), ("format",), (*X, "inf", "mid_mv"), (*OPEN, 0, "powers", "x")]
)
@pytest.mark.parametrize(
    "holder", [list, tuple, lambda x: {"a": x}, lambda x: [[x]]]
)
def test_a_huge_whole_number_inside_a_wrong_value_is_not_printed(path, holder):
    wrong = holder([10**5000])
    data = changed(path, wrong) if path else wrong
    with pytest.raises(_channel_file.ChannelFileError) as error:
        _channel_file.parse(data, "example.json")
    assert str(error.value).startswith("example.json: ")
    assert len(str(error.value)) < 200
