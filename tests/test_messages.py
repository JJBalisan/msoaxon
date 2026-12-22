"""Messages that a new user can act on (#345).

The first run says nothing; a cell that fires with no input is named as code
to paste and the fix is 2.0's; an unknown keyword gets the valid names,
closest first; a refused import is reported once, whichever process.
"""

import ast
import inspect
import os
import subprocess
import sys
import textwrap
from types import ModuleType

import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _bisect,
    _dispatch,
    _keywords,
    coincidence,
    initiation,
    measure,
    models,
    somatic,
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
        {"Multi": Multi, "Two": Two},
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


def cell_functions() -> list[tuple[str, object]]:
    found = []
    for module in (somatic, measure, initiation, coincidence):
        for name, fn in vars(module).items():
            wrapped = getattr(fn, "__wrapped__", None)
            if (
                name[0] == "_"
                or wrapped is None
                or fn.__module__ != module.__name__
            ):
                continue
            if next(iter(inspect.signature(wrapped).parameters)) == "cell":
                found.append((f"{module.__name__}.{name}", fn))
    return found


ALL_FUNCTIONS = cell_functions()
# these take **, which they hand to the events code (part 5's): an unknown
# keyword is refused further in, by another function
TAKE_STARS = {
    "msoaxon.coincidence.bilateral_spike_probability",
    "msoaxon.coincidence.fibre_window",
    "msoaxon.coincidence.itd_tuning",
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
    } <= names
    for module in (somatic, measure, initiation, coincidence):
        for name, fn in vars(module).items():
            if name[0] == "_" or not inspect.isfunction(fn):
                continue
            params = list(inspect.signature(fn).parameters)
            if params[:1] == ["cell"] and fn.__module__ == module.__name__:
                assert (f"{module.__name__}.{name}", fn) in ALL_FUNCTIONS, name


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


def test_a_refused_import_in_a_task_reaches_the_caller_once(tmp_path):
    body = """\
        import sys

        def task(x):
            import msoaxon
            return x

        if __name__ == "__main__":
            from concurrent import futures
            import multiprocessing
            linux = sys.platform.startswith("linux")
            ctx = multiprocessing.get_context(
                "forkserver" if linux else "spawn"
            )
            with futures.ProcessPoolExecutor(1, mp_context=ctx) as pool:
                try:
                    pool.submit(task, 1).result()
                except ImportError as e:
                    print("CAUGHT", "msoaxon-core 0.0.1" in str(e))
        """
    done = run_script(tmp_path, body, wrong_core=True)
    assert "CAUGHT True" in done.stdout, done.stderr
    # the worker's traceback is the caller's exception, not a second print
    assert done.stderr.count(MESSAGE) == 0, done.stderr


def test_the_preload_never_imports_what_is_not_there():
    assert isinstance(sys.modules["msoaxon"], ModuleType)
