"""The new API's names hand their arguments on to the old functions (#228).

Each new name turns its cell into the old function's model, v0, node and
model keywords, calls it, and may wrap the result. Here every old function
is a spy, so no model runs: TABLE has one row per new name, and each row
fails if an argument is dropped, renamed, reordered, given another default
or sent to another function, or if the result is wrapped differently.

That the results are equal on real runs is checked by test_api*.py: in
native mode on every pull request, in exact mode (the marker
exact_equivalence) by nightly.yml.
"""

import dataclasses
import inspect
import itertools
import types
import typing
from typing import Any
from unittest.mock import sentinel

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _deprecate,
    _fast,
    initiation as ini,
    measure,
    multi,
    somatic,
)

# the modules whose every public function is a new name with a row in TABLE
MODULES = (ini, measure, somatic)

# where the keywords for a ** end up
TAKES_STAR = (multi.mso_axon,)

MORPH = multi.with_axon(ais_start=4.0)
KNOBS = {"soma_na_vhalf": -70.0}
KNOBBED = multi.membrane(-68.0, **KNOBS)


class SameMembrane:
    """Equals a Membrane with the same settings (a Membrane has no ==)."""

    def __init__(self, mem):
        self.keys = (mem.key, mem.morph_key)

    def __eq__(self, other):
        return (other.key, other.morph_key) == self.keys

    __hash__ = None


# (cell, (model, v0, node), the old functions' model keywords for it): the
# defaults, then no field at its default
CELLS = {
    "multi": (
        Multi(),
        ("multi", -68.0, 3),
        {"model_type": "active-full", "tol": 1e-8},
    ),
    "two": (
        Two(),
        ("two", -68.0, 3),
        {"model_type": "active-full", "tol": 1e-8},
    ),
    "multi-set": (
        Multi(-62.0, 4, "passive", MORPH, KNOBS, 1e-6),
        ("multi", -62.0, 4),
        {
            "model_type": "passive",
            "tol": 1e-6,
            "morph": MORPH,
            "mem": SameMembrane(multi.membrane(-62.0, morph=MORPH, **KNOBS)),
        },
    ),
    "two-set": (
        Two(-65.0, 5, "passive", {"gC": 56.4, "r1": 9.0}, 1e-6),
        ("two", -65.0, 5),
        {"model_type": "passive", "tol": 1e-6, "gC": 56.4, "r1": 9.0},
    ),
}


# one field at a time off its default
for kind, field, value, kw in [
    ("multi", "v0", -62.0, {}),
    ("multi", "node", 4, {}),
    ("multi", "model_type", "passive", {"model_type": "passive"}),
    ("multi", "morph", MORPH, {"morph": MORPH}),
    ("multi", "membrane", KNOBS, {"mem": SameMembrane(KNOBBED)}),
    ("multi", "tol", 1e-6, {"tol": 1e-6}),
    ("two", "v0", -62.0, {}),
    ("two", "node", 5, {}),
    ("two", "model_type", "passive", {"model_type": "passive"}),
    ("two", "params", {"gC": 56.4}, {"gC": 56.4}),
    ("two", "tol", 1e-6, {"tol": 1e-6}),
]:
    default, (_, v0, node), old_kw = CELLS[kind]
    site = {"v0": v0, "node": node} | {field: value}
    CELLS[f"{kind} {field}"] = (
        dataclasses.replace(default, **{field: value}),
        (kind, site["v0"], site["node"]),
        {**old_kw, **kw},
    )


@dataclasses.dataclass
class Row:
    """How one new name calls its old function."""

    old: str
    params: str
    """The new signature, "*" and "**" as in a def; then what goes in the **."""
    to: dict[str, str | None] = dataclasses.field(default_factory=dict)
    """New parameter -> old one, where the names differ; None: not sent."""
    defaults: dict[str, Any] = dataclasses.field(default_factory=dict)
    """The new defaults that are not the old ones."""
    sent: dict[str, Any] = dataclasses.field(default_factory=dict)
    """What the old function gets for one left out, if not its default."""
    result: type | None = None  # None: the old result itself
    fields: str = ""  # the result's, in the order the old function has them
    raw: type = tuple  # what the old function returns: tuple or dict
    only_if: dict[str, str] = dataclasses.field(default_factory=dict)
    """Result field -> the option without which it is None."""
    cells: str = "multi two"


TABLE = {
    "msoaxon.run": Row(
        "_dispatch.run_model",
        "cell stim start stop amp t_end * input_node syn input_node2 ** "
        "max_step stop_on_spike stop_when_settled",
        to={"amp": "I"},
        defaults={"input_node": 1},
    ),
    "somatic.step_fires": Row(
        "somatic.fires", "cell amp * criterion events", to={"amp": "I"}
    ),
    "somatic.step_response": Row(
        "somatic.response",
        "cell amp * criterion events",
        to={"amp": "I"},
        result=somatic.Response,
        fields="spiked peak",
    ),
    "somatic.rheobase_current": Row(
        "somatic.rheobase", "cell * criterion rel_tol guess events"
    ),
    "somatic.ap_amplitude": Row(
        "somatic.spike_amplitude",
        "cell amp * criterion with_trace",
        to={"amp": "I", "with_trace": None},
        defaults={"with_trace": False},
        result=somatic.SpikeAmplitude,
        fields="amplitude distinct peak_above_rest t_spike t_inflection "
        "v_inflection trace",
        raw=dict,
        only_if={"trace": "with_trace"},
    ),
    "measure.passive_response": Row(
        "measure.passive_step",
        "cell * amp n_grid",
        to={"amp": "I"},
        result=measure.Passive,
        fields="rin_steady rin_peak tau",
        raw=dict,
    ),
    "measure.soma_voltage": Row(
        "measure.soma_on_grid",
        "t x v0 t0 t1 dt",
        result=measure.SomaGrid,
        fields="t v",
    ),
    "measure.tuning_summary": Row(
        "measure.curve_summary",
        "x p",
        result=measure.Tuning,
        fields="peak width centre centroid lo hi",
        raw=dict,
    ),
    "measure.train_resistance": Row(
        "measure.train_rin",
        "cell * rate n amp probe probe_tau",
        result=measure.TrainResistance,
        fields="rin_rest rin_train change depolarisation",
        raw=dict,
    ),
    "initiation.spike_sites": Row(
        "initiation.find_spikes",
        "t x morph * reference rise labels lead",
        defaults={"morph": None},
        sent={"morph": multi.LUMPED},
    ),
    "initiation.site_fractions": Row(
        "initiation.group_fractions",
        "spikes morph",
        defaults={"morph": None},
        sent={"morph": multi.LUMPED},
    ),
    "initiation.initiation_fractions": Row(
        "initiation.sustained_input",
        "cell * freq g_e t_end random_in",
        cells="multi",
    ),
}
CASES = [
    (name, cell)
    for name, row in TABLE.items()
    for cell in (
        [
            c
            for c in ("multi", "two", "multi-set", "two-set")
            if c.split("-")[0] in row.cells.split()
        ]
        if "cell" in row.params.split()
        else [None]
    )
]


def where(name):
    """Returns (module, attribute) of a name such as "somatic.fires"."""
    module, attr = name.rsplit(".", 1)
    path = "msoaxon" if module == "msoaxon" else f"msoaxon.{module}"
    return __import__(path, fromlist=[attr]), attr


def resolve(name):
    return getattr(*where(name))


OLD = {name: resolve(name) for name in _deprecate.RENAMED}  # not the spies


def parameters(fn):
    """Returns fn's parameters by name, a ** one left out."""
    ps = inspect.signature(fn).parameters
    return {k: p for k, p in ps.items() if p.kind is not p.VAR_KEYWORD}


def spelled(fn):
    """Returns fn's signature as Row.params spells it."""
    ps = list(inspect.signature(fn).parameters.values())
    words = [p.name for p in ps if p.kind is p.POSITIONAL_OR_KEYWORD]
    only = [p.name for p in ps if p.kind is p.KEYWORD_ONLY]
    words += ["*", *only] if only else []
    return " ".join(words + ["**"] * any(p.kind is p.VAR_KEYWORD for p in ps))


@pytest.fixture
def spied(monkeypatch):
    """Replaces every old function by a spy; returns (calls, results).

    calls gets (old name, its arguments by name, defaults filled in);
    results holds what the spy of a name returns.
    """
    calls, results = [], {}

    def spy(name, signature):
        def called(*args, **kw):
            bound = signature.bind(*args, **kw)
            bound.apply_defaults()
            got = dict(bound.arguments)
            for p in signature.parameters.values():
                if p.kind is p.VAR_KEYWORD:
                    got |= got.pop(p.name)
            calls.append((name, got))
            return results[name]

        return called

    for name, fn in OLD.items():
        monkeypatch.setattr(*where(name), spy(name, inspect.signature(fn)))
    return calls, results


def expected(row, cell, given):
    """Returns the arguments the old function must get, by name.

    Every parameter counts: one the table does not mention must keep its
    old default.
    """
    old = parameters(OLD[row.old])
    want = {k: p.default for k, p in old.items()}
    for k, value in {**row.defaults, **row.sent}.items():
        if row.to.get(k, k) is not None:
            want[row.to.get(k, k)] = value
    if row.to.get("cell"):
        want[row.to["cell"]] = CELLS[cell][0]
    elif cell is not None:
        _, (model, v0, node), kw = CELLS[cell]
        site = {"model": model, "v0": v0, "node": node}
        want |= {k: v for k, v in site.items() if k != "model" or k in old}
        want |= {"model_kw": kw} if "model_kw" in old else kw
    for k, value in given.items():
        if value is None and k in row.sent:
            continue  # as if left out
        if row.to.get(k, k) is not None:
            want[row.to.get(k, k)] = value
    return want


class Falsy:
    """A marker like mock.sentinel's, but false: `x or default` drops it."""

    def __init__(self, name):
        self.name = name

    def __bool__(self):
        return False

    def __repr__(self):
        return f"Falsy({self.name})"


def annotation(name, k):
    """Returns a parameter's type; one for a ** has it further down."""
    for fn in (resolve(name), OLD[TABLE[name].old], *TAKES_STAR):
        if k in parameters(fn):
            return parameters(fn)[k].annotation
    return None


def marker(k, kind, truth=True):
    """Returns the value to pass for k: a bool for a bool."""
    if kind is bool:
        return truth
    # a Morphology is never false
    return getattr(sentinel, k) if truth or k == "morph" else Falsy(k)


def others(k, kind):
    """Returns the values worth passing for k beside its true marker."""
    union = isinstance(kind, types.UnionType)
    kinds = typing.get_args(kind) if union else (kind,)
    real = {int: [0, 1], float: [0.0, 1.0], str: [""], type(None): [None]}
    return [marker(k, kind, False)] + [
        x for t in kinds for x in real.get(t, [])
    ]


def spread_names(name):
    """Returns the words of Row.params, and an unknown keyword for a **."""
    names = TABLE[name].params.split()
    return names + ["further"] * ("**" in names)


def choices(options):
    """Yields each one of options alone, each two, all but each, and all.

    So a fault shows that depends on another option being given or not.
    """
    n = len(options)
    for k in sorted({1, 2, n - 1, n} & set(range(1, n + 1))):
        yield from itertools.combinations(options, k)


def check(name, cell, spied, options=(), truth=True, values=None):
    """Calls a new name with a marker per argument; checks the old call.

    options are the optional arguments to pass; truth says whether the
    markers, the old result's too, are true; values are passed instead of
    the markers of their names.
    """
    row, (calls, results), new = TABLE[name], spied, resolve(name)
    names = spread_names(name)
    defaults = {k: p.default for k, p in parameters(new).items()}
    given = {
        k: marker(k, annotation(name, k), truth)
        for k in names
        if k not in ("cell", "*", "**")
        and (k in options or defaults.get(k) is inspect.Parameter.empty)
    }
    given |= values or {}
    values = {**given, "cell": cell and CELLS[cell][0]}
    n = names.index("*") if "*" in names else len(names)
    first = list(itertools.takewhile(values.__contains__, names[:n]))
    args = [values.pop(k) for k in first]
    kw = {k: v for k, v in values.items() if k in given}

    fields = {k: marker(f"old_{k}", None, truth) for k in row.fields.split()}
    raw = marker("old_result", None, truth)
    if row.result:
        raw = fields if row.raw is dict else tuple(fields.values())
    results[row.old] = raw
    calls.clear()
    got = new(*args, **kw)
    assert calls == [(row.old, expected(row, cell, given))], given
    if row.result is None:
        assert got is raw
        return
    assert type(got) is row.result and got._fields == tuple(fields)
    off = {
        k: None for k, option in row.only_if.items() if not given.get(option)
    }
    assert got._asdict() == {**fields, **off}


def optional(name):
    """Returns a new name's optional arguments, those for its ** too."""
    empty = inspect.Parameter.empty
    required = {
        k for k, p in parameters(resolve(name)).items() if p.default is empty
    }
    return [
        k
        for k in spread_names(name)
        if k not in required and k not in ("*", "**")
    ]


@pytest.fixture(params=[None, "native", "exact"])
def environment(request, monkeypatch):
    """MSOAXON_MODE unset and set: the new names must not look at it."""
    if request.param is None:
        monkeypatch.delenv("MSOAXON_MODE", raising=False)
    else:
        monkeypatch.setenv("MSOAXON_MODE", request.param)


@pytest.mark.usefixtures("environment")
@pytest.mark.parametrize(("name", "cell"), CASES)
def test_every_argument_reaches_the_old_function(name, cell, spied):
    for options in choices(optional(name)):
        check(name, cell, spied, options)
        check(name, cell, spied, options, truth=False)


@pytest.mark.usefixtures("environment")
@pytest.mark.parametrize(("name", "cell"), CASES)
def test_left_out_arguments_get_the_old_defaults(name, cell, spied):
    check(name, cell, spied)
    check(name, cell, spied, truth=False)


@pytest.mark.parametrize("name", TABLE)
def test_every_value_reaches_the_old_function(name, spied):
    # one argument at a time with its other values (False, 0, 1, None, ...)
    # and the others true, then one true and the others false: so a fault
    # shows that depends on the value of the argument or of another one
    row = TABLE[name]
    cell = row.cells.split()[0] if "cell" in row.params.split() else None
    every = optional(name)
    kinds = {
        k: annotation(name, k)
        for k in spread_names(name)
        if k not in ("cell", "*", "**")
    }
    required = [k for k in kinds if k not in every]
    for options in ((), *choices(every)):
        # the required ones too, but not for each two
        vary = options if 0 < len(options) < len(every) else required + every
        for k in (k for k in vary if k in options or k in required):
            for value in others(k, kinds[k]):
                check(name, cell, spied, options, values={k: value})
            true = {k: marker(k, kinds[k])}
            check(name, cell, spied, options, truth=False, values=true)


@pytest.mark.parametrize(
    "name", [k for k, row in TABLE.items() if "cell" in row.params.split()]
)
def test_each_cell_field_alone_reaches_the_old_function(name, spied):
    for cell in (c for c in CELLS if c.split()[0] in TABLE[name].cells.split()):
        check(name, cell, spied)
        check(name, cell, spied, optional(name))


@pytest.mark.parametrize(
    "name", [k for k, row in TABLE.items() if row.result is None]
)
def test_none_comes_back_as_none(name, spied):
    row, cell = TABLE[name], TABLE[name].cells.split()[0]
    required = {
        k: CELLS[cell][0] if k == "cell" else getattr(sentinel, k)
        for k, p in parameters(resolve(name)).items()
        if p.default is inspect.Parameter.empty
    }
    spied[1][row.old] = None
    assert resolve(name)(**required) is None


@pytest.mark.parametrize("name", TABLE)
def test_signature(name):
    row, new = TABLE[name], resolve(name)
    assert _deprecate.RENAMED[row.old] == name
    named, stars, _ = row.params.partition("**")
    assert spelled(new) == named + stars
    old = {k: p.default for k, p in parameters(OLD[row.old]).items()}
    for k, p in parameters(new).items():
        if k == "cell":
            assert p.default is inspect.Parameter.empty
        else:
            assert p.default == row.defaults.get(k, old.get(row.to.get(k, k)))


def test_every_new_name_has_a_row():
    public = {
        f"{m.__name__.removeprefix('msoaxon.')}.{k}"
        for m in MODULES
        for k, f in vars(m).items()
        if inspect.isfunction(f) and f.__module__ == m.__name__
        if not k.startswith("_")
    }
    modules = {m.__name__.removeprefix("msoaxon.") for m in MODULES}
    renamed = {
        new
        for old, new in _deprecate.RENAMED.items()
        if old.split(".")[0] in {*modules, "_dispatch"}
    }
    assert public - set(OLD) | renamed == set(TABLE)


def test_a_step_that_does_not_fire_has_no_amplitude(spied):
    spied[1]["somatic.spike_amplitude"] = None
    assert somatic.ap_amplitude(Two(), 1.0) is None


def test_refusals():
    with pytest.raises(TypeError, match="no mode"):
        msoaxon.run(Two(), "step", 5.0, 10.0, 1.0, 15.0, mode="exact")
    with pytest.raises(TypeError, match="needs a Multi"):
        ini.initiation_fractions(Two())


# without a mode, the old functions take MSOAXON_MODE's: exact runs must not
# reach the Rust extension, which the spies above cannot show
CHEAP = {
    "run": lambda: msoaxon.run(TWO, "step", 5.0, 6.0, 1.0, 7.0),
    "step_fires": lambda: somatic.step_fires(TWO, 6000.0),
    "step_response": lambda: somatic.step_response(TWO, 6000.0),
    "ap_amplitude": lambda: somatic.ap_amplitude(TWO, 6000.0),
    "rheobase_current": lambda: somatic.rheobase_current(TWO, rel_tol=0.1),
    "passive_response": lambda: measure.passive_response(TWO, n_grid=2001),
    "train_resistance": lambda: measure.train_resistance(TWO, n=1),
    "spike_sites": lambda: ini.spike_sites(
        np.array([0.0, 1.0]), np.zeros((2, 315))
    ),
}
TWO = Two()


@pytest.mark.skipif(not _fast.available(), reason="no native extension")
@pytest.mark.parametrize("name", CHEAP)
def test_the_exact_environment_runs_no_rust(
    name, monkeypatch, fresh_quiet_cache
):
    class Rust:
        def __getattr__(self, attr):
            raise AssertionError(f"reached msoaxon_fast.{attr}")

    with monkeypatch.context() as m:
        m.setattr(_fast, "_ext", Rust())
        m.setenv("MSOAXON_MODE", "exact")
        CHEAP[name]()
        m.setenv("MSOAXON_MODE", "native")  # the stand-in is in the way
        with pytest.raises(AssertionError, match="reached msoaxon_fast"):
            CHEAP[name]()
