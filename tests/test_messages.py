"""Messages that a new user can act on (#345).

The first run says nothing; a cell that fires with no input is named as code
to paste and the fix is 2.0's; an unknown keyword gets the valid names,
closest first; a refused import is reported once, whichever process.
"""

import ast
import errno
import importlib.util
import inspect
import multiprocessing
import os
import subprocess
import sys
import textwrap
import time
import traceback
import typing
from concurrent import futures
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _bisect,
    _checks,
    _dispatch,
    _keywords,
    _pages,
    _parallel,
    _removed,
    coincidence,
    constants,
    initiation,
    measure,
    models,
    multi,
    resonance,
    somatic,
    threshold,
)

# --- the first run -----------------------------------------------------------


def test_the_first_run_of_a_new_process_issues_no_warning():
    code = textwrap.dedent(
        """
        import warnings
        warnings.simplefilter("error")
        import msoaxon
        for cell in (msoaxon.Two(), msoaxon.Multi()):
            msoaxon.run(cell, "step", 5.0, 10.0, 3000.0, 15.0)
        """
    )
    done = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    assert done.stdout == ""


# --- a cell that fires with no input -----------------------------------------


def pasted(message: str, name: str) -> object:
    """Evaluates the cell that a message gives as the call's first argument."""
    head = message.split("): ", maxsplit=1)[0] + ")"
    call = ast.parse(head, mode="eval").body
    assert isinstance(call, ast.Call)
    assert ast.unparse(call.func) == name
    cell = ast.Expression(call.args[0])
    return eval(  # noqa: S307  (our own message, a Multi or a Two)
        compile(ast.fix_missing_locations(cell), "<message>", "eval"),
        {
            "Multi": Multi,
            "Two": Two,
            "multi": multi,
            "constants": constants,
        },
    )


CELLS = [
    Multi(),
    Multi(v0=-65.0, node=4, membrane={"soma_klt_scale": 0.0}),
    Multi(model_type="passive", tol=1e-6),
    Two(),
    Two(v0=-60.0, params={"gC": 56.4}, tol=1e-6),
]


@pytest.mark.parametrize("cell", CELLS, ids=repr)
def test_a_cell_that_fires_alone_is_named_as_code_to_paste(cell, monkeypatch):
    def response(cell, amp, *args, **kw):
        return True, 10.0

    monkeypatch.setattr(somatic, "_response", response)
    monkeypatch.setattr(_dispatch, "search", lambda *a, **k: None)
    with pytest.raises(_bisect.FiresWithoutInputError) as err:
        somatic.rheobase_current(cell)
    message = str(err.value)
    assert pasted(message, "somatic.rheobase_current") == cell
    # the names of 2.0, not of 1.x
    assert "multi.membrane(" not in message
    assert "model_kw" not in message
    assert 'Multi(membrane={..., "rebalance_rest": True})' in message


def test_the_threshold_names_its_cell_the_same_way(monkeypatch):
    cell = Multi(node=5, membrane={"ais_klt_scale": 0.0, "soma_klt_scale": 0.0})

    def respond(*args, **kw):
        return True, 10.0

    monkeypatch.setattr(coincidence, "_respond", respond)
    with pytest.raises(_bisect.FiresWithoutInputError) as err:
        coincidence.coincident_threshold(cell, 0.1)
    message = str(err.value)
    assert pasted(message, "coincidence.coincident_threshold") == cell
    assert "delay=0.1" in message
    assert "model_kw" not in message


def test_a_real_cell_that_fires_alone_is_named_in_2_0_terms():
    cell = Multi(membrane={"soma_klt_scale": 0.0, "ais_klt_scale": 0.0})
    with pytest.raises(_bisect.FiresWithoutInputError) as err:
        somatic.rheobase_current(cell)
    assert pasted(str(err.value), "somatic.rheobase_current") == cell


def fires_alone(cell, monkeypatch):
    monkeypatch.setattr(somatic, "_response", lambda *a, **k: (True, 10.0))
    monkeypatch.setattr(_dispatch, "search", lambda *a, **k: None)
    with pytest.raises(_bisect.FiresWithoutInputError) as err:
        somatic.rheobase_current(cell)
    return str(err.value)


PASTEABLE = [
    Multi(morph=multi.LUMPED),
    Multi(membrane={"soma_klt_scale": 1.0}),  # the default, given
    Multi(membrane={"ih_two_gate": constants.IH_TWO_GATE_KHURANA_2011}),
    Multi(membrane={**multi.KHURANA_2011_H, "soma_klt_scale": 0.0}),
    Multi(v0=np.float64(-65.0), node=np.int64(4)),
    Multi(membrane={"soma_klt_scale": np.float64(0.0)}),
    Two(params={"gC": np.float64(56.4)}),
    Two(v0=np.float64(-60.0)),
    Multi(v0=-50.0, membrane={}),
    Two(params={}),
    Multi(membrane={"rebalance_rest": True, "axon_rest": None}),
    Multi(membrane={np.str_("soma_klt_scale"): 0.0}),
]


def same_to_run(a, b) -> None:
    """a and b resolve to the same settings and run to the same bits."""
    ra, rb = models._resolve(a), models._resolve(b)
    assert ra[:3] == rb[:3]
    assert ra.kw.keys() == rb.kw.keys()
    for key, value in ra.kw.items():
        if key == "mem":
            assert multi._contents(value) == multi._contents(rb.kw[key])
        elif key != "morph":
            assert value == rb.kw[key], key
    args = ("step", 5.0, 10.0, 3000.0, 15.0)
    (ta, xa), (tb, xb) = msoaxon.run(a, *args), msoaxon.run(b, *args)
    assert np.array_equal(ta, tb)
    assert np.array_equal(xa, xb)


@pytest.mark.parametrize(
    "cell", PASTEABLE, ids=[f"cell{i}" for i in range(len(PASTEABLE))]
)
def test_the_cell_in_a_message_is_valid_python_that_runs_the_same(
    cell, monkeypatch
):
    message = fires_alone(cell, monkeypatch)
    assert "np." not in message
    assert "<" not in message.split("): ")[0]
    assert "np." not in message and "str_" not in message
    same_to_run(pasted(message, "somatic.rheobase_current"), cell)


def test_explicit_defaults_run_as_they_did(monkeypatch):
    # the settings a cell holds are what runs: a default given as None too
    cell = Multi(membrane={"rebalance_rest": True, "axon_rest": None})
    t, x = msoaxon.run(cell, "step", 5.0, 10.0, 3000.0, 15.0)
    assert np.isfinite(x).all()


def test_an_empty_mapping_is_shown_as_given(monkeypatch):
    assert "membrane={}" in fires_alone(
        Multi(v0=-50.0, membrane={}), monkeypatch
    )
    assert "params={}" in fires_alone(Two(params={}), monkeypatch)


def test_an_internal_argument_is_not_reachable_by_keyword():
    e = refused(
        lambda: msoaxon.run(Two(), "step", 5.0, 10.0, 3000.0, 15.0, held=1)
    )
    assert type(e) is TypeError
    assert "_simulate" not in str(e)
    assert str(e).startswith("msoaxon.run() got an unexpected keyword")
    assert "held" in str(e).split("The keywords")[0]


def test_a_morphology_is_a_module_constant_by_name(monkeypatch):
    message = fires_alone(Multi(morph=multi.LUMPED), monkeypatch)
    assert "morph=multi.LUMPED" in message


def test_what_the_user_gave_is_kept_default_or_not(monkeypatch):
    message = fires_alone(Multi(membrane={"soma_klt_scale": 1.0}), monkeypatch)
    assert "'soma_klt_scale': 1.0" in message


def test_a_value_with_no_short_form_is_not_code_and_the_message_says_so(
    monkeypatch,
):
    cell = Multi(morph=multi.with_axon())
    message = fires_alone(cell, monkeypatch)
    assert "morph=<your morphology>" in message
    assert "angle brackets" in message
    with pytest.raises(SyntaxError):
        pasted(message, "somatic.rheobase_current")


def test_a_message_with_pasteable_code_has_no_note_about_brackets(monkeypatch):
    assert "angle brackets" not in fires_alone(Multi(), monkeypatch)


# --- an unknown keyword ------------------------------------------------------


def refused(call) -> Exception:
    with pytest.raises((TypeError, ValueError)) as err:
        call()
    return err.value


def listed(message: str) -> list[str]:
    """The keywords a message lists, in its order."""
    text = message.split("The keywords are: ")[1].rstrip(".")
    return text.split(", ")


def test_a_cell_class_lists_its_keywords_closest_first():
    for cls, wrong, close in (
        (Multi, "nod", "node"),
        (Two, "paramz", "params"),
    ):
        e = refused(lambda cls=cls, wrong=wrong: cls(**{wrong: 1}))
        assert type(e) is TypeError
        assert f"{cls.__name__}() got an unexpected keyword argument" in str(e)
        assert f"Did you mean {close!r}?" in str(e)
        names = listed(str(e))
        assert names[0] == close
        assert sorted(names) == sorted(
            f.name for f in __import__("dataclasses").fields(cls)
        )


def test_a_far_keyword_lists_them_in_their_order():
    e = refused(lambda: Multi(qqqqqq=1))
    assert "Did you mean" not in str(e)
    assert listed(str(e)) == [
        "v0",
        "node",
        "model_type",
        "morph",
        "membrane",
        "tol",
    ]


@pytest.mark.parametrize(
    ("make", "kind", "known"),
    [
        (
            lambda k: Multi(membrane={k: 1.0}),
            "multi.membrane",
            models._MEMBRANE_KW,
        ),
        (lambda k: Two(params={k: 1.0}), "two.get_params", models._PARAMS_KW),
    ],
)
def test_a_wrong_membrane_or_params_name_lists_the_valid_ones(
    make, kind, known
):
    wrong = "SOMA_KLT_SCAL" if kind == "multi.membrane" else "gc"
    e = refused(lambda: make(wrong))
    assert type(e) is ValueError  # as before
    assert str(e).startswith(f"unknown {kind} keywords: {wrong}.")
    names = listed(str(e))
    assert sorted(names) == sorted(known)
    assert names[0].lower().startswith(wrong[:2].lower())
    assert "Did you mean" in str(e)


@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
def test_run_lists_the_keywords_a_run_takes(cell):
    e = refused(
        lambda: msoaxon.run(cell, "step", 5.0, 10.0, 3000.0, 15.0, max_stp=0.1)
    )
    assert type(e) is TypeError
    assert "Did you mean 'max_step'?" in str(e)
    names = listed(str(e))
    assert names[0] == "max_step"
    assert {"stop_on_spike", "input_node", "syn"} <= set(names)
    # what the cell holds, and the run's own arguments, are not offered
    assert not {
        "v0",
        "node",
        "model_type",
        "tol",
        "mem",
        "morph",
        "stim",
    } & set(names)
    assert not [n for n in names if n.startswith("_")]


def takes_cell(fn) -> bool:
    """Whether fn has a parameter for a cell, under any name or place.

    By its annotation: a Multi, a Two or either (models.Cell).
    """
    cells = {models.Multi, models.Two}
    for p in inspect.signature(inspect.unwrap(fn)).parameters.values():
        hint = p.annotation
        if hint in cells or set(typing.get_args(hint)) & cells:
            return True
    return False


def cell_functions() -> list[tuple[str, object]]:
    found = []
    for module in (somatic, measure, initiation, coincidence, resonance):
        for name, fn in vars(module).items():
            wrapped = getattr(fn, "__wrapped__", None)
            if (
                name[0] == "_"
                or wrapped is None
                or fn.__module__ != module.__name__
            ):
                continue
            if takes_cell(wrapped):
                found.append((f"{module.__name__}.{name}", fn))
    return found


ALL_FUNCTIONS = cell_functions()
# these take **, which they hand on: the events code (part 5's) and the
# function a resonance scan runs, which refuses an unknown keyword itself
TAKE_STARS = {
    "msoaxon.coincidence.bilateral_spike_probability",
    "msoaxon.coincidence.fibre_window",
    "msoaxon.coincidence.itd_tuning",
    "msoaxon.resonance.subthreshold_resonance_scan",
    "msoaxon.resonance.spike_resonance_scan",
    "msoaxon.resonance.epsg_resonance_scan",
}
FUNCTIONS = [
    (n, f)
    for n, f in ALL_FUNCTIONS
    if not any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(f).parameters.values()
    )
]


def test_the_functions_that_take_stars_are_these():
    stars = {n for n, _ in ALL_FUNCTIONS} - {n for n, _ in FUNCTIONS}
    assert stars == TAKE_STARS


def test_every_public_function_that_takes_a_cell_is_checked():
    names = {n for n, _ in ALL_FUNCTIONS}
    assert {
        "msoaxon.somatic.step_fires",
        "msoaxon.somatic.rheobase_current",
        "msoaxon.measure.passive_response",
        "msoaxon.initiation.initiation_fractions",
        "msoaxon.coincidence.coincident_threshold",
        "msoaxon.coincidence.itd_tuning",
        "msoaxon.resonance.soma_impedance",
        "msoaxon.resonance.sine_threshold_current",
        "msoaxon.resonance.epsg_train_threshold_conductance",
        # the cell is not their first argument
        "msoaxon.coincidence.spike_criterion",
        "msoaxon.coincidence.calibrated_gna2",
    } <= names
    for module in (somatic, measure, initiation, coincidence, resonance):
        for name, fn in vars(module).items():
            if name[0] == "_" or not inspect.isfunction(fn):
                continue
            if takes_cell(fn) and fn.__module__ == module.__name__:
                assert (f"{module.__name__}.{name}", fn) in ALL_FUNCTIONS, name


@pytest.mark.parametrize(
    ("name", "fn"), FUNCTIONS, ids=[n for n, _ in FUNCTIONS]
)
def test_a_function_that_takes_a_cell_names_what_replaces_a_1x_keyword(
    name, fn
):
    # the changelog says each of these errors says what to do instead
    taken = inspect.signature(fn).parameters
    if next(iter(taken)) != "cell":
        pytest.skip("its first argument is a function, not the cell")
    assert _removed._takes_a_cell(fn)
    for key, instead in _removed.CELL_KEYWORDS.items():
        if key in taken:
            continue
        e = refused(lambda key=key: fn(Two(), **{key: 1}))
        assert type(e) is TypeError, key
        assert (
            f"{key}= was removed in msoaxon 2.0; {instead} "
            f"(see {_removed.GUIDE})."
        ) in str(e), key
    assert set(_removed.CELL_KEYWORDS) == {
        "mem",
        "model_kw",
        "model",
        "v0",
        "node",
        "mode",
    }


STARS = {
    "subthreshold_resonance_scan": lambda **k: (
        resonance.subthreshold_resonance_scan(
            Two(), freqs=(100.0, 200.0, 300.0), workers=1, **k
        )
    ),
    "spike_resonance_scan": lambda **k: resonance.spike_resonance_scan(
        Two(), freqs=(100.0, 200.0, 300.0), workers=1, **k
    ),
    "epsg_resonance_scan": lambda **k: resonance.epsg_resonance_scan(
        Two(), freqs=(100.0, 200.0, 300.0), workers=1, **k
    ),
    "bilateral_spike_probability": lambda **k: (
        coincidence.bilateral_spike_probability(
            Two(), [0.0], n_trials=1, workers=1, **k
        )
    ),
    "fibre_window": lambda **k: coincidence.fibre_window(
        Two(), [0.0], n_trials=1, repeats=1, **k
    ),
    "itd_tuning": lambda **k: coincidence.itd_tuning(
        Two(), [0.0], n_trials=1, **k
    ),
}
OLD_VALUES = {
    "mem": None,
    "model_kw": {"tol": 1e-5},
    "model": "two",
    "v0": -60.0,
    "node": 5,
}


@pytest.mark.parametrize("name", STARS)
@pytest.mark.parametrize("key", OLD_VALUES)
def test_a_function_with_stars_names_what_replaces_a_1x_keyword(name, key):
    # these hand their ** on, so the refusal comes from further in
    assert {f"msoaxon.{m}.{name}" for m in ("resonance", "coincidence")} & (
        TAKE_STARS
    )
    e = refused(lambda: STARS[name](**{key: OLD_VALUES[key]}))
    assert type(e) is TypeError
    assert str(e).startswith(f"{name}() got ")
    assert (
        f"{key}= was removed in msoaxon 2.0; {_removed.CELL_KEYWORDS[key]} "
        f"(see {_removed.GUIDE})."
    ) in str(e)
    # mode= has its own text there
    e = refused(lambda: STARS[name](mode="native"))
    assert "native is the only mode" in str(e)
    assert set(STARS) == {n.rsplit(".", 1)[1] for n in TAKE_STARS}


@pytest.mark.parametrize(
    ("name", "fn"), FUNCTIONS, ids=[n for n, _ in FUNCTIONS]
)
def test_a_function_that_takes_a_cell_lists_its_keywords(name, fn):
    short = name.rsplit(".", 1)[1]
    wrong = inspect.signature(fn).parameters
    typo = next(p for p in wrong if p != "cell") + "_"
    e = refused(lambda: fn(Two(), **{typo: 1}))
    assert type(e) is TypeError
    assert f"{short}() got an unexpected keyword argument {typo!r}" in str(e)
    names = listed(str(e))
    assert names[0] == typo[:-1]
    assert sorted(names) == sorted(wrong)


def test_best_frequency_lists_its_keywords():
    # it takes the function to scan first, then the cell
    e = refused(
        lambda: resonance.best_frequency(
            resonance.soma_impedance, Two(), (100, 200), maximum=True, n_fin=1
        )
    )
    assert type(e) is TypeError
    assert "best_frequency() got an unexpected keyword argument 'n_fin'" in str(
        e
    )
    names = listed(str(e))
    assert names[0] == "n_fine"
    wrapped = resonance.best_frequency.__wrapped__
    assert sorted(names) == sorted(inspect.signature(wrapped).parameters)


@pytest.mark.parametrize(
    ("scan", "typo", "runs"),
    [
        ("subthreshold_resonance_scan", "ampp", "soma_impedance"),
        ("spike_resonance_scan", "rel_toll", "sine_threshold_current"),
        ("epsg_resonance_scan", "dur_", "epsg_train_threshold_conductance"),
    ],
)
@pytest.mark.parametrize("workers", [1, 2])
def test_a_scan_names_a_wrong_keyword_with_its_own_and_those_it_hands_on(
    scan, typo, runs, workers
):
    # the scan's ** goes to the function it runs, whose own call refuses a
    # wrong one, in a worker too; the scan says so in its own name, with its
    # keywords first and then those it hands on (not the cell, f or rate)
    fn = getattr(resonance, scan)
    e = refused(
        lambda: fn(Two(), freqs=(100, 200), workers=workers, **{typo: 1})
    )
    assert type(e) is TypeError
    assert str(e).startswith(
        f"{scan}() got an unexpected keyword argument {typo!r}. "
    )
    names = listed(str(e))
    assert names[0] == typo[:-1]
    own = [p for p in inspect.signature(fn).parameters if p != "kw"]
    inner = inspect.signature(getattr(resonance, runs)).parameters
    handed = [p for p in inner if p not in {*own, "freq", "rate"}]
    assert sorted(names) == sorted([*own, *handed])
    assert len(names) == len(set(names))


def test_only_a_refusal_by_the_run_function_itself_is_the_scans():
    # Python's own words, or another function's, are not checked()'s
    plain = TypeError("soma_impedance() got an unexpected keyword argument 'x'")
    assert _keywords.refused_by(plain, resonance.soma_impedance) is None
    worded = TypeError(
        "soma_impedance() got an unexpected keyword argument 'x'. "
        "The keywords are: amp."
    )
    assert _keywords.refused_by(worded, resonance.soma_impedance) == "x"
    assert (
        _keywords.refused_by(worded, resonance.sine_threshold_current) is None
    )
    # a keyword the scan was not given stays fn's error
    error = resonance._scan_refusal(
        worded, resonance.soma_impedance, "subthreshold_resonance_scan", {}
    )
    assert error is None


def test_the_errors_keep_their_order(monkeypatch):
    # an unknown keyword is Python's refusal at the call, before MSOAXON_MODE
    # and everything else, as before
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        somatic.step_fires(Two(), 3000.0, bogus=1)
    with pytest.raises(ValueError, match="MSOAXON_MODE"):
        somatic.step_fires(Two(), 3000.0)


def test_other_type_errors_are_not_touched(monkeypatch):
    def refuse(*args, **kwargs):
        raise TypeError("spikes() got an unexpected keyword argument 'q'")

    monkeypatch.setattr(_dispatch, "spikes", refuse)
    with pytest.raises(TypeError) as err:
        somatic.step_fires(Two(), 3000.0)
    assert str(err.value) == "spikes() got an unexpected keyword argument 'q'"
    with pytest.raises(TypeError, match="missing 1 required"):
        somatic.step_fires(Two())


def test_a_call_that_works_never_reads_the_signature(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("read after a call that worked")

    for name in ("explain", "keywords", "describe", "nearest_first"):
        monkeypatch.setattr(_keywords, name, fail)
    assert somatic.step_fires(Two(), 3000.0) in (True, False)
    assert isinstance(Multi(node=4), Multi)
    msoaxon.run(Two(), "step", 5.0, 10.0, 3000.0, 15.0)


def test_a_callback_calling_a_function_of_the_same_name_keeps_its_error():
    def step_fires():
        pass

    with pytest.raises(TypeError) as err:
        somatic.step_fires(
            Two(), 3000.0, events=lambda *a, **k: step_fires(typo=1)
        )
    # Python's own message, with the callback's frame in the traceback
    assert str(err.value) == (
        "test_a_callback_calling_a_function_of_the_same_name_keeps_its_error"
        ".<locals>.step_fires() got an unexpected keyword argument 'typo'"
    )
    assert "The keywords are" not in str(err.value)
    assert err.value.__cause__ is None
    assert any(
        frame.name == "<lambda>"
        for frame in traceback.extract_tb(err.value.__traceback__)
    )


def test_a_function_called_from_the_function_body_keeps_its_error(monkeypatch):
    def refuse(*args, **kwargs):
        return somatic.step_fires(typo=1)

    monkeypatch.setattr(_dispatch, "spikes", refuse)
    with pytest.raises(TypeError) as err:
        somatic.step_fires(Two(), 3000.0)
    # the inner call's own refusal is the inner call's, named once
    assert str(err.value).count("The keywords are") <= 1


def test_run_does_not_offer_what_the_cell_sets():
    cell = Two(params={"gC": 56.4})
    e = refused(
        lambda: msoaxon.run(cell, "step", 5.0, 10.0, 3000.0, 15.0, gc=1.0)
    )
    names = listed(str(e))
    assert "gC" not in names
    assert str(e).startswith("msoaxon.run() got an unexpected keyword")
    assert "two_cpt" not in str(e) and "mso_axon" not in str(e)
    # a name that only a call can give is still offered
    assert "max_step" in names


def test_the_signature_and_docstring_are_the_functions_own():
    fn = somatic.step_fires
    assert inspect.signature(fn).parameters["max_step"].default is None
    assert fn.__doc__ and fn.__wrapped__.__doc__ == fn.__doc__
    assert fn.__name__ == "step_fires"


def test_close_names_come_first_whatever_the_case():
    assert _keywords.nearest_first("gc", ["area", "gC", "gh"])[0] == "gC"
    assert _keywords.nearest_first("zzz", ["b", "a"]) == ["b", "a"]


# --- the message of #325 and the pool -----------------------------------------

WRONG_CORE = textwrap.dedent(
    """\
    Metadata-Version: 2.1
    Name: msoaxon-core
    Version: 0.0.1
    """
)


def run_script(tmp_path, body: str, wrong_core: bool):
    script = tmp_path / "script.py"
    script.write_text(textwrap.dedent(body))
    env = None
    if wrong_core:
        # a dist-info first on the path: the installed msoaxon-core then reads
        # as another version than msoaxon's, which refuses it (#325)
        meta = tmp_path / "shadow" / "msoaxon_core-0.0.1.dist-info"
        meta.mkdir(parents=True)
        (meta / "METADATA").write_text(WRONG_CORE)
        env = {**os.environ, "PYTHONPATH": str(tmp_path / "shadow")}
    return subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
        check=False,
    )


MESSAGE = "cannot use the installed msoaxon-core 0.0.1"

POOL = """\
    import msoaxon

    def task(x):
        return x * 2

    if __name__ == "__main__":
        print(msoaxon.map_tasks(task, [1, 2, 3], workers=2))
    """


def test_a_pool_run_prints_nothing_to_stderr(tmp_path):
    done = run_script(tmp_path, POOL, wrong_core=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[2, 4, 6]"
    assert done.stderr == ""


def test_a_refused_import_is_reported_once_and_starts_no_pool(tmp_path):
    # the script's import fails before a pool exists; on Linux a server
    # process that imported the script again would print the message a
    # second time (#325), and Python 3.14's forkserver is the default there
    done = run_script(tmp_path, POOL, wrong_core=True)
    assert done.returncode != 0
    assert done.stderr.count(MESSAGE) == 1, done.stderr


FORKSERVER = "forkserver" in multiprocessing.get_all_start_methods()
# pool_context() as it is on this platform, and as it is on one whose default
# is fork (Linux up to 3.13): the same call, with the preload set
METHODS = [None, *(["fork"] if FORKSERVER else [])]


@pytest.mark.parametrize("method", METHODS, ids=lambda m: m or "default")
def test_a_refused_import_in_a_worker_is_reported_once_per_worker(
    tmp_path, method
):
    # the parent imports msoaxon fine, and the pool it starts inherits the
    # wrong msoaxon-core: its one worker cannot import msoaxon, which is
    # reported once, by that worker. On Linux the forkserver also preloads
    # _PRELOAD: a second message from the server process would make two, and
    # fail here (#325). Through msoaxon's own process_pool, as users do.
    shadow = tmp_path / "shadow"
    meta = shadow / "msoaxon_core-0.0.1.dist-info"
    meta.mkdir(parents=True)
    (meta / "METADATA").write_text(WRONG_CORE)
    body = f"""\
        import os, sys

        def task(x):
            return x

        if __name__ == "__main__":
            import msoaxon
            from concurrent.futures.process import BrokenProcessPool
            from msoaxon import _parallel

            # a worker takes the parent's sys.path, not its environment
            sys.path.insert(0, {str(shadow)!r})
            os.environ["PYTHONPATH"] = {str(shadow)!r}
            real = _parallel.pool_context
            _parallel.pool_context = lambda method=None: real({method!r})
            with _parallel.process_pool(1) as pool:
                print("START", pool._mp_context.get_start_method())
                try:
                    pool.submit(task, 1).result()
                except BrokenProcessPool:
                    print("BROKEN")
        """
    done = run_script(tmp_path, body, wrong_core=False)
    assert "BROKEN" in done.stdout, done.stderr
    if method == "fork":
        assert "START forkserver" in done.stdout
    assert done.stderr.count(MESSAGE) == 1, done.stderr


def _die(_task):
    os._exit(3)


def test_a_worker_that_dies_later_is_not_blamed_on_the_script():
    with _parallel.process_pool(1) as pool:
        for _ in range(3):  # the pool stays broken, and so does the reason
            with pytest.raises(BrokenProcessPool) as error:
                _parallel.map_tasks(_die, [1, 2], executor=pool)
            assert "could start" not in str(error.value)


def _lose_connection(_task):
    raise ConnectionResetError("the task's own")


def test_a_tasks_own_connection_error_stays():
    with pytest.raises(ConnectionResetError, match="the task's own"):
        _parallel.map_tasks(_lose_connection, [1, 2], workers=2)


class _CannotBeSent:
    def __call__(self, task):
        return task

    def __reduce__(self):
        raise EOFError("the function's own")


def test_a_function_that_cannot_be_sent_is_not_blamed_on_the_script():
    with _parallel.process_pool(1) as pool:
        with pytest.raises(EOFError, match="the function's own"):
            _parallel.map_tasks(_CannotBeSent(), [1, 2], executor=pool)
        assert _parallel.map_tasks(abs, [-1], executor=pool) == [1]


@pytest.mark.parametrize(
    "cause", [BrokenProcessPool, ConnectionResetError, EOFError]
)
def test_no_worker_at_all_names_the_usual_cause(monkeypatch, cause):
    # ConnectionResetError, EOFError: the forkserver died (Python 3.14)
    def fail(*args, **kwargs):
        raise cause("why")

    with _parallel.process_pool(1) as pool:
        monkeypatch.setattr(pool, "map", fail)
        for _ in range(2):
            with pytest.raises(BrokenProcessPool, match="usual cause") as e:
                _parallel.map_tasks(abs, [1, 2], executor=pool)
            assert type(e.value.__cause__) is cause


# What starting a worker can raise once the pool's own thread has found the
# pool broken: Python 3.11 closes the pipes while submit() still uses them.
AFTER_THE_BREAK = [
    OSError("handle is closed"),
    OSError(errno.EBADF, "Bad file descriptor"),
    TypeError("an integer is required"),  # the pipe's number is None by then
    ValueError("Queue is closed"),
    RuntimeError("cannot schedule new futures after shutdown"),
]


def _fail_to_start(monkeypatch, pool, error, broken=True):
    """Makes the pool's next start of a worker raise error."""

    def start():
        if broken:
            pool._broken = "a worker ended"
        raise error

    monkeypatch.setattr(pool, "_spawn_process", start)


@pytest.mark.parametrize("error", AFTER_THE_BREAK, ids=repr)
def test_a_pool_that_breaks_while_a_worker_starts_names_the_cause(
    monkeypatch, error
):
    with _parallel.process_pool(2) as pool:
        _fail_to_start(monkeypatch, pool, error)
        with pytest.raises(BrokenProcessPool, match="usual cause") as e:
            _parallel.map_tasks(abs, [1, 2], executor=pool)
    assert e.value.__cause__.__cause__ is error


def test_the_pool_that_map_tasks_makes_says_so_too(monkeypatch):
    error = OSError("handle is closed")
    make = _parallel.process_pool

    def broken_pool(workers):
        pool = make(workers)
        _fail_to_start(monkeypatch, pool, error)
        return pool

    monkeypatch.setattr(_parallel, "process_pool", broken_pool)
    with pytest.raises(BrokenProcessPool, match="usual cause"):
        _parallel.map_tasks(abs, [1, 2], workers=2)


@pytest.mark.parametrize(
    "error",
    [OSError(errno.EMFILE, "Too many open files"), MemoryError("no memory")],
    ids=repr,
)
def test_a_worker_that_cannot_start_in_a_whole_pool_says_why(
    monkeypatch, error
):
    with _parallel.process_pool(2) as pool:
        _fail_to_start(monkeypatch, pool, error, broken=False)
        with pytest.raises(type(error)) as e:
            _parallel.map_tasks(abs, [1, 2], executor=pool)
        assert e.value is error


def _submit_breaks(monkeypatch, outcome):
    """Makes the standard library's submit() find its pool broken.

    It then raises outcome, or returns it if it is a future. No process
    starts, so nothing depends on what a worker or the pool's thread did.
    """

    def submit(self, fn, /, *args, **kwargs):
        self._broken = "a worker ended"
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(futures.ProcessPoolExecutor, "submit", submit)


def test_a_pool_with_a_worker_that_was_ready_gets_no_advice(monkeypatch):
    error = OSError("handle is closed")
    _submit_breaks(monkeypatch, error)
    with _parallel.process_pool(2) as pool:
        pool._msoaxon_started.value = 1  # what a worker sets when it is ready
        with pytest.raises(BrokenProcessPool) as e:
            _parallel.map_tasks(abs, [1, 2], executor=pool)
    assert "could start" not in str(e.value)
    assert e.value.__cause__ is error


@pytest.mark.parametrize("answered", [True, False])
def test_a_task_sent_as_the_pool_breaks_is_answered_or_refused(
    monkeypatch, answered
):
    # 3.11: the pool's thread answers the tasks it knows of. A later one
    # would wait for ever, and its worker would never end
    class Worker:
        ended = 0

        def terminate(self):
            self.ended += 1

    future, worker = futures.Future(), Worker()
    if answered:
        future.set_result(1)
    _submit_breaks(monkeypatch, future)
    with _parallel.process_pool(2) as pool:
        pool._processes[1] = worker
        if answered:
            assert pool.submit(abs, -1) is future
        else:
            with pytest.raises(BrokenProcessPool, match="a worker ended"):
                pool.submit(abs, -1)
        assert worker.ended == 1


def test_a_pool_of_the_callers_own_keeps_its_error(monkeypatch):
    context = multiprocessing.get_context("spawn")
    with futures.ProcessPoolExecutor(2, mp_context=context) as pool:
        error = OSError("handle is closed")
        _fail_to_start(monkeypatch, pool, error)
        with pytest.raises(OSError, match="handle is closed") as e:
            _parallel.map_tasks(abs, [1, 2], executor=pool)
        assert e.value is error


def test_an_error_of_the_callers_tasks_stays_in_a_broken_pool():
    def tasks():
        raise OSError("the tasks' own")
        yield

    with _parallel.process_pool(2) as pool:
        pool._broken = "a worker ended"
        with pytest.raises(OSError, match="the tasks' own"):
            _parallel._map(pool, abs, tasks(), 1)


def test_a_broken_pool_shuts_down_though_its_pipe_closes(monkeypatch):
    # 3.11: the pool's thread closes the pipe between the look and the use
    pool = _parallel.process_pool(1)
    calls = []

    def wakeup():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("handle is closed")

    monkeypatch.setattr(pool._executor_manager_thread_wakeup, "wakeup", wakeup)
    pool._broken = "a worker ended"
    pool.shutdown()
    assert len(calls) == 2
    assert pool._processes is None


def test_a_whole_pools_error_at_its_shutdown_stays(monkeypatch):
    pool = _parallel.process_pool(1)
    error = OSError("the pipe's own")
    calls = []

    def wakeup():
        calls.append(1)
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(pool._executor_manager_thread_wakeup, "wakeup", wakeup)
        with pytest.raises(OSError, match="the pipe's own") as e:
            pool.shutdown()
    assert e.value is error
    assert len(calls) == 1  # not tried again
    pool.shutdown()


def _without(monkeypatch, pool, *names):
    """Takes attributes away that a later Python's pool may not have."""
    for name in names:
        monkeypatch.delattr(pool, name)


@pytest.mark.parametrize("answered", [True, False])
def test_a_pool_without_the_private_names_takes_a_task(monkeypatch, answered):
    future = futures.Future()
    if answered:
        future.set_result(1)
    monkeypatch.setattr(
        futures.ProcessPoolExecutor, "submit", lambda *args, **kw: future
    )
    with _parallel.process_pool(1) as pool, monkeypatch.context() as patch:
        _without(patch, pool, "_broken", "_processes")
        assert pool.submit(abs, -1) is future


def test_a_pool_without_the_private_names_keeps_submits_error(monkeypatch):
    error = OSError("no worker")

    def submit(self, fn, /, *args, **kw):
        raise error

    monkeypatch.setattr(futures.ProcessPoolExecutor, "submit", submit)
    with _parallel.process_pool(1) as pool, monkeypatch.context() as patch:
        _without(patch, pool, "_broken", "_processes")
        with pytest.raises(OSError, match="no worker") as e:
            pool.submit(abs, -1)
    assert e.value is error


def test_a_broken_pool_without_a_list_of_workers_refuses_the_task(monkeypatch):
    _submit_breaks(monkeypatch, futures.Future())
    with _parallel.process_pool(1) as pool, monkeypatch.context() as patch:
        _without(patch, pool, "_processes")
        with pytest.raises(BrokenProcessPool, match="a worker ended"):
            pool.submit(abs, -1)


def _shutdown_raises(monkeypatch, error):
    """Makes the standard library's shutdown() raise; returns its calls."""
    calls = []

    def shutdown(self, wait=True, *, cancel_futures=False):
        calls.append((wait, cancel_futures))
        raise error

    monkeypatch.setattr(futures.ProcessPoolExecutor, "shutdown", shutdown)
    return calls


def test_a_pool_without_the_private_names_keeps_shutdowns_error(monkeypatch):
    pool = _parallel.process_pool(1)
    error = OSError("the pipe's own")
    with monkeypatch.context() as patch:
        _without(patch, pool, "_broken", "_processes")
        calls = _shutdown_raises(patch, error)
        with pytest.raises(OSError, match="the pipe's own") as e:
            pool.shutdown()
    assert e.value is error
    assert calls == [(True, False)]  # not tried again
    pool.shutdown()


@pytest.mark.parametrize(
    ("error", "times"),
    [
        (OSError("handle is closed"), 2),
        (TypeError("an integer is required"), 2),
        (ValueError("of another kind"), 1),
        (RuntimeError("of another kind"), 1),
    ],
    ids=repr,
)
def test_a_broken_pools_shutdown_is_tried_again_for_a_closed_pipe_only(
    monkeypatch, error, times
):
    pool = _parallel.process_pool(1)
    with monkeypatch.context() as patch:
        patch.setattr(pool, "_broken", "a worker ended")
        calls = _shutdown_raises(patch, error)
        with pytest.raises(type(error)) as e:
            pool.shutdown(False, cancel_futures=True)
    assert e.value is error
    assert calls == [(False, True)] * times
    pool.shutdown()


def _end_when_told(go):
    go.wait(60)
    os._exit(3)


@pytest.mark.skipif(
    sys.version_info >= (3, 12),
    reason="the pool's thread waits for submit() there",
)
@pytest.mark.parametrize("late", [False, True], ids=["fails", "starts"])
def test_the_order_of_python_3_11_itself(monkeypatch, late):
    # The first worker ends once the start of the second has begun. That one
    # waits until the pool's thread has closed the queue, and then fails, as
    # it did in CI; or it had just got through, and nobody would end that
    # worker or answer its task.
    pool = _parallel.process_pool(2)
    go = pool._mp_context.Event()
    pool._initializer, pool._initargs = _end_when_told, (go,)
    start = pool._spawn_process
    begun, closed = [], []

    def second():
        if not begun:
            begun.append(1)
            return start()
        go.set()
        end = time.monotonic() + 60
        while not pool._call_queue._closed and time.monotonic() < end:
            time.sleep(0.01)
        closed.append(pool._call_queue._closed)
        if not late:
            return start()
        worker = pool._mp_context.Process(target=time.sleep, args=(60,))
        worker.start()
        pool._processes[worker.pid] = worker
        begun.append(worker)
        return None

    monkeypatch.setattr(pool, "_spawn_process", second)
    monkeypatch.setattr(_parallel, "process_pool", lambda workers: pool)
    with pytest.raises(BrokenProcessPool, match="usual cause"):
        _parallel.map_tasks(abs, [1, 2], workers=2)
    assert closed == [True]  # the order was this one
    assert len(begun) == 1 + late
    # ended, and not waited for until it had slept enough: that gives 0
    assert all(worker.exitcode for worker in begun[1:])


def test_the_preload_is_msoaxon_modules_that_import_cleanly():
    for name in _parallel._PRELOAD:
        assert name.startswith("msoaxon.")
        assert importlib.util.find_spec(name) is not None, name


# --- keywords of the coincidence functions (#323 part 5) ----------------------

STIM_TOOK = {
    "coincident_threshold": lambda **kw: coincidence.coincident_threshold(
        Two(), **kw
    ),
    "coincident_threshold_curve": lambda **kw: (
        coincidence.coincident_threshold_curve(Two(), [0.0], **kw)
    ),
    "coincidence_window": lambda **kw: coincidence.coincidence_window(
        Two(), 0.1, **kw
    ),
    "axon_spike_height": lambda **kw: coincidence.axon_spike_height(
        Two(), **kw
    ),
    "spike_criterion": lambda **kw: coincidence.spike_criterion(
        Two(), 10.0, **kw
    ),
    "spike_probability": lambda **kw: coincidence.spike_probability(
        Two(), [0.0], 50.0, **kw
    ),
}


@pytest.mark.parametrize("name", STIM_TOOK)
def test_stim_says_what_replaces_it(name):
    e = refused(lambda: STIM_TOOK[name](stim="EPSGbilateral"))
    assert type(e) is TypeError
    assert str(e).startswith(
        f"{name}() got an unexpected keyword argument 'stim'. stim= was "
        "removed in msoaxon 2.0; leave it out: a second site, input_node2, "
        "makes the pair bilateral (see the migration guide, "
        f"{_pages.named('migration-2.0.md')}). The keywords are: "
    )
    fn = getattr(coincidence, name)
    assert listed(str(e)) == list(inspect.signature(fn).parameters)


def test_only_the_functions_that_took_stim_say_it_was_removed():
    e = refused(lambda: coincidence.lowest_threshold(Two(), stim="EPSGpair"))
    assert "removed" not in str(e)
    assert "The keywords are: " in str(e)


# bilateral_spike_probability, fibre_window and itd_tuning hand ** on to
# the fibres' drive (synaptic.bilateral_events, then fibre_events): what each
# hands on beyond its own keywords, written out here
DRIVES = {
    "bilateral_spike_probability": (
        lambda **kw: coincidence.bilateral_spike_probability(
            Two(), [0.0], n_trials=1, **kw
        ),
        ("n", "nodes", "t0", "g", "g_sd", "jitter", "tau", "release_p")
        + ("rate", "duration"),
    ),
    "fibre_window": (
        lambda **kw: coincidence.fibre_window(
            Two(), [0.0], n_trials=1, repeats=1, **kw
        ),
        ("workers", "executor", "criterion", "nodes", "t0", "g", "g_sd")
        + ("tau", "release_p", "rate", "duration"),
    ),
    "itd_tuning": (
        lambda **kw: coincidence.itd_tuning(Two(), [0.0], n_trials=1, **kw),
        ("repeats", "workers", "executor", "criterion", "nodes", "t0")
        + ("g_sd", "tau", "rate", "duration"),
    ),
}


@pytest.mark.parametrize("name", DRIVES)
@pytest.mark.parametrize(("typo", "close"), [("jiter", "jitter"), ("stim", "")])
def test_a_drive_names_a_wrong_keyword_with_its_own_and_those_it_hands_on(
    name, typo, close, monkeypatch
):
    def ran(*_a, **_kw):
        pytest.fail("a model ran before the keyword was refused")

    monkeypatch.setattr(coincidence, "_trial_spikes", ran)
    call, handed = DRIVES[name]
    e = refused(lambda: call(**{typo: 1}))
    assert type(e) is TypeError
    guess = f"Did you mean {close!r}? " if close else ""
    assert str(e).startswith(
        f"{name}() got an unexpected keyword argument {typo!r}. {guess}"
        "The keywords are: "
    )
    names = listed(str(e))
    own = [
        p
        for p, x in inspect.signature(
            getattr(coincidence, name)
        ).parameters.items()
        if x.kind is not inspect.Parameter.VAR_KEYWORD
    ]
    assert sorted(names) == sorted([*own, *handed])
    assert len(names) == len(set(names))
    assert "removed" not in str(e)  # no drive took stim


def test_a_drive_keeps_any_other_error():
    worded = TypeError("fibre_events() got an unexpected keyword argument 'x'")
    # not a keyword the public name was given, or not raised by the drive
    assert coincidence._drive_refusal(worded, "fibre_window", {}, ()) is None
    assert (
        coincidence._drive_refusal(worded, "fibre_window", {"x": 1}, ()) is None
    )
    twice = TypeError("bilateral_events() got multiple values for argument 'x'")
    # not given, or raised by another call than the drive's
    assert coincidence._drive_refusal(twice, "fibre_window", {}, ()) is None
    assert (
        coincidence._drive_refusal(twice, "fibre_window", {"x": 1}, ()) is None
    )


# what each sets itself, in the drive below it: given, it is "got multiple
# values" in the public name, as for the cell's keywords (models._enter)
SETS = [
    (name, key)
    for name, keys in (
        ("bilateral_spike_probability", ("delay", "rng")),
        ("fibre_window", ("n", "delay", "rng")),
        ("itd_tuning", ("n", "delay", "rng", "delays")),
    )
    for key in keys
]


@pytest.mark.parametrize(("name", "key"), SETS)
def test_a_drive_names_a_keyword_it_sets_itself(name, key, monkeypatch):
    def ran(*_a, **_kw):
        pytest.fail("a model ran before the keyword was refused")

    monkeypatch.setattr(coincidence, "_trial_spikes", ran)
    e = refused(lambda: DRIVES[name][0](**{key: 1}))
    assert type(e) is TypeError
    assert str(e) == (
        f"{name}() got multiple values for keyword argument {key!r}"
    )


class Disguised(str):
    """A keyword whose printed name belongs to a different call."""

    def __str__(self):
        return self[1:]


class Alias(str):
    """A key that compares and hashes like an old name."""

    def __hash__(self):
        return hash(self[1:])

    def __eq__(self, other):
        return self[1:] == other


@pytest.mark.parametrize("cell", [Two(), Multi()])
def test_run_does_not_rename_the_printed_name(cell):
    with pytest.raises(TypeError) as caught:
        msoaxon.run(cell, "step", 1, 2, 3, 4, **{Disguised("_I"): 1})
    assert "unexpected keyword" in str(caught.value)
    assert "use amp=" not in str(caught.value)


@pytest.mark.parametrize("cell", [Two, Multi])
def test_cell_does_not_explain_the_printed_name(cell):
    with pytest.raises(TypeError) as caught:
        cell(**{Disguised("_I"): 1})
    assert "unexpected keyword" in str(caught.value)
    assert "The keywords are" not in str(caught.value)


@pytest.mark.parametrize("name", DRIVES)
def test_drive_does_not_rename_a_subclass_key(name):
    call, _ = DRIVES[name]
    with pytest.raises(TypeError) as caught:
        call(**{Disguised("_mem"): 1, "mem": 2})
    assert "unexpected keyword" in str(caught.value)
    assert "a Multi holds" not in str(caught.value)


def test_scan_does_not_rename_a_key_equal_to_model():
    with pytest.raises(TypeError) as caught:
        resonance.subthreshold_resonance_scan(Two(), **{Alias("_model"): 1})
    assert "the cell you pass says" not in str(caught.value)


def test_search_does_not_rename_a_key_equal_to_i():
    with pytest.raises(TypeError) as caught:
        _dispatch.refuse_handed_on({Alias("_I"): 1})
    assert "use amp=" not in str(caught.value)


@pytest.mark.parametrize("cell", [Two(), Multi()])
@pytest.mark.parametrize("name", ["model", "node", "model_kw", "v0"])
def test_run_refuses_a_key_equal_to_a_removed_name_at_once(cell, name):
    key = Alias(f"_{name}")
    with pytest.raises(TypeError) as caught:
        msoaxon.run(cell, "step", 1, 2, 3, 4, **{key: 1})
    # before the arguments are bound, as a plain key is
    assert "_removed_keyword" in [entry.name for entry in caught.traceback]
    assert str(caught.value) == (
        f"msoaxon.run() got an unexpected keyword argument {key!r}"
    )


@pytest.mark.parametrize("name", ["I", "stim_type", "amp"])
def test_search_refuses_a_key_equal_to_a_run_name_at_once(name):
    key = Alias(f"_{name}")
    with pytest.raises(TypeError) as caught:
        threshold.halving_threshold(
            "step", 1, 3, 10.0, 15000.0, workers=1, model_kw={key: 1}
        )
    # before any run, as a plain key is
    assert "refuse_handed_on" in [entry.name for entry in caught.traceback]
    assert str(caught.value) == (
        f"msoaxon.run() got an unexpected keyword argument {key!r}"
    )


class Mute(Alias):
    """An Alias that no message may ask for its text."""

    __hash__ = Alias.__hash__

    def __str__(self):
        raise RuntimeError("called str")

    def __repr__(self):
        raise RuntimeError("called repr")

    def __format__(self, spec):
        raise RuntimeError("called format")


TAKES_KEYS = {
    "run of a Two": lambda kw: msoaxon.run(Two(), "step", 1, 2, 3, 4, **kw),
    "run of a Multi": lambda kw: msoaxon.run(Multi(), "step", 1, 2, 3, 4, **kw),
    "search": lambda kw: threshold.halving_threshold(
        "step", 1, 3, 10.0, 15000.0, workers=1, model_kw=kw
    ),
    "subthreshold scan": lambda kw: resonance.subthreshold_resonance_scan(
        Two(), **kw
    ),
    "spike scan": lambda kw: resonance.spike_resonance_scan(Two(), **kw),
    **{
        name: lambda kw, call=call: call(**kw)
        for name, (call, _) in DRIVES.items()
    },
}


@pytest.mark.parametrize("kind", [Alias, Mute])
@pytest.mark.parametrize("where", TAKES_KEYS)
def test_a_key_equal_to_mode_is_refused_without_its_advice(where, kind):
    with pytest.raises(TypeError) as caught:
        TAKES_KEYS[where]({kind("_mode"): 1})
    assert "unexpected keyword argument '_mode'" in str(caught.value)
    assert "removed" not in str(caught.value)


@pytest.mark.parametrize("name", ["model", "node", "model_kw", "v0"])
@pytest.mark.parametrize("where", [w for w in TAKES_KEYS if w != "search"])
def test_no_message_asks_a_key_equal_to_an_old_name_for_its_text(where, name):
    with pytest.raises(TypeError) as caught:
        TAKES_KEYS[where]({Mute(f"_{name}"): 1})
    assert f"argument '_{name}'" in str(caught.value)
    assert "removed" not in str(caught.value)


@pytest.mark.parametrize("name", ["I", "stim_type", "amp"])
def test_a_search_does_not_ask_a_key_for_its_text(name):
    with pytest.raises(TypeError, match=f"argument '_{name}'$"):
        TAKES_KEYS["search"]({Mute(f"_{name}"): 1})


def test_a_plain_mode_beside_a_key_equal_to_it_keeps_its_advice():
    # two keys: equal, but with hashes that differ
    key = type("Other", (Alias,), {"__hash__": lambda _: 1})("_mode")
    with pytest.raises(TypeError, match="^mode= was removed"):
        _checks.refuse_mode({key: 1, "mode": 1})
