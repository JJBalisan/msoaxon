"""An old name with a new name "was renamed"; one without "was removed".

The owner's rule of 25 December 2026 for every sentence a user gets for a
name of 1.x. The lists here are written out, not read from the wording of
msoaxon._removed, and each of its tables must be covered by them: a new
entry there fails here until it is put in one list.
"""

import importlib

import pytest

import msoaxon
from msoaxon import _common, _removed, multi, threshold

RENAMED = "was renamed in msoaxon 2.0"
REMOVED = "was removed in msoaxon 2.0"

# old keyword -> new keyword, wherever KEYWORDS has it
NEW_KEYWORD = {
    "I": "amp",
    "stim_type": "stim",
    "factor": "criterion",
    "max_I": "max_amp",
}
# keywords of KEYWORDS that nothing replaces
NO_KEYWORD = {"stim", "stop_on_spike"}
# names of GONE and FIELDS with a new name -> what the sentence says to use
NEW_NAME = {
    "multi.Applied": "Membrane.settings",
    "Membrane.key": "Membrane.settings, or Membrane.v0 for the voltage",
    "Membrane.morph_key": "Membrane.morph",
    "Morphology.applied": "Membrane.settings",
}

KEYWORD_CASES = [
    (where, name)
    for where, names in _removed.KEYWORDS.items()
    for name in names
]
RENAMED_CASES = [
    (where, old, new)
    for where, names in _removed.RENAMED_KEYWORDS.items()
    for old, new in names.items()
]


def resolve(where):
    module, name = where.rsplit(".", 1)
    return getattr(importlib.import_module(f"msoaxon.{module}"), name)


def said(call):
    with pytest.raises((AttributeError, ImportError, TypeError)) as caught:
        call()
    return str(caught.value)


def one_wording(text, wording):
    other = REMOVED if wording == RENAMED else RENAMED
    return wording in text and other not in text


@pytest.mark.parametrize("old", _removed.REMOVED)
def test_an_old_function_name_was_renamed(old):
    module, name = old.rsplit(".", 1)
    mod = importlib.import_module(f"msoaxon.{module}")
    text = said(lambda: getattr(mod, name))
    new = _removed.REMOVED[old]
    assert text == f"{old} {RENAMED}; use {new} (see {_removed.GUIDE})"


@pytest.mark.parametrize("name", _removed.PACKAGE)
def test_an_old_name_of_the_package_was_renamed(name):
    new = _removed.REMOVED[_removed.PACKAGE[name]]
    text = said(lambda: getattr(msoaxon, name))
    assert text.startswith(f"msoaxon.{name} {RENAMED}; use {new} (see ")


def test_an_import_of_an_old_function_name_says_renamed():
    with pytest.raises(ImportError) as caught:
        from msoaxon.somatic import spike_amplitude  # noqa: F401, PLC0415
    assert str(caught.value).startswith(
        f"somatic.spike_amplitude {RENAMED}; use somatic.ap_amplitude (see "
    )


@pytest.mark.parametrize(("where", "name"), KEYWORD_CASES)
def test_an_old_keyword_says_renamed_only_with_a_new_name(where, name):
    assert (name in NEW_KEYWORD) is not (name in NO_KEYWORD), name
    text = _removed.keyword(resolve(where), name)
    if name in NEW_KEYWORD:
        new = NEW_KEYWORD[name]
        assert text == f"{name}= {RENAMED}; use {new}= (see {_removed.GUIDE})."
    else:
        assert text.startswith(f"{name}= {REMOVED}; ")
        assert one_wording(text, REMOVED)


@pytest.mark.parametrize(("where", "old", "new"), RENAMED_CASES)
def test_a_renamed_keyword_says_renamed(where, old, new):
    text = _removed.keyword(resolve(where), old)
    assert text == f"{old}= {RENAMED}; use {new}= (see {_removed.GUIDE})."


@pytest.mark.parametrize("name", _removed.CELL_KEYWORDS)
def test_a_keyword_that_the_cell_holds_was_removed(name):
    text = _removed.cell_keyword(name)
    assert text.startswith(f"{name}= {REMOVED}; ")
    assert one_wording(text, REMOVED)


@pytest.mark.parametrize("old", _removed.GONE)
def test_an_old_helper_says_renamed_only_with_a_new_name(old):
    module, name = old.rsplit(".", 1)
    mod = msoaxon if module == "msoaxon" else getattr(msoaxon, module)
    assert mod.__name__.endswith(module)
    text = said(lambda: getattr(mod, name))
    if old in NEW_NAME:
        assert text.startswith(f"{old} {RENAMED}; use {NEW_NAME[old]} (see ")
    elif old == "msoaxon.DriftWarning":
        assert text.startswith(f"{old} is gone: ")
        assert RENAMED not in text and REMOVED not in text
    else:
        assert text.startswith(f"{old} {REMOVED}; ")
        assert one_wording(text, REMOVED)
        assert "nothing replaces it" in text or "delete the call" in text


@pytest.mark.parametrize("old", _removed.FIELDS)
def test_an_old_field_says_renamed_only_with_a_new_name(old):
    owner, name = old.split(".")
    text = said(lambda: _removed.field(type(owner, (), {})(), name))
    if old in NEW_NAME:
        assert text.startswith(f"{old} {RENAMED}; use {NEW_NAME[old]} (see ")
    else:
        assert text.startswith(f"{old} {REMOVED}; nothing replaces it: ")
    assert one_wording(text, RENAMED if old in NEW_NAME else REMOVED)


@pytest.mark.parametrize("old", _removed.RENAMED_FIELDS)
def test_a_renamed_field_of_a_result_says_renamed(old):
    owner, name = old.split(".")
    new = f"{owner}.{_removed.RENAMED_FIELDS[old]}"
    text = said(lambda: _removed.field(type(owner, (), {})(), name))
    assert text == f"{old} {RENAMED}; use {new} (see {_removed.GUIDE})"


def test_the_removed_field_of_a_stimulus_by_position_was_removed():
    text = said(lambda: _common.Stimulus(*range(14)))
    assert f"Stimulus.t_end_local {REMOVED}; nothing replaces it" in text
    assert one_wording(text, REMOVED)


@pytest.mark.parametrize(
    ("fn", "kw", "sentence"),
    [
        (multi.mso_axon, {"I": 1}, f"I= {RENAMED}; use amp= (see "),
        (
            threshold.halving_threshold,
            {"max_I": 1},
            f"max_I= {RENAMED}; use max_amp= (see ",
        ),
        (msoaxon.run, {"node": 1}, f"node= {REMOVED}; set it on the cell"),
    ],
    ids=["I", "max_I", "node"],
)
def test_batch_gives_the_same_wording(fn, kw, sentence):
    text = said(lambda: msoaxon.batch(fn, [msoaxon.Two()], workers=1, **kw))
    assert sentence in text
    assert one_wording(text, RENAMED if RENAMED in sentence else REMOVED)
