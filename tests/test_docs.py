"""The website's reference has every public name and no deprecated one (#324).

docs/_ext/public_api.py takes the list from the package: what msoaxon exports
and what the analysis modules define, less the old names that 2.0.0 removes.
These tests fail when a new name or module needs a decision, and (with
DOCS_HTML set to a built site) when the built reference lacks a name.
"""

import importlib
import importlib.util
import inspect
import os
import pathlib
import pkgutil
import re

import pytest

import msoaxon
from msoaxon._deprecate import RENAMED

ROOT = pathlib.Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.repository("docs/")


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "public_api", ROOT / "docs" / "_ext" / "public_api.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def listed(api):
    """Every (module path, name) the reference lists."""
    return {(path, name) for path in api.sections() for name in api.names(path)}


def test_every_exported_name_is_listed_or_deprecated(api):
    where = {name for _, name in listed(api)}
    for name in msoaxon.__all__:
        obj = getattr(msoaxon, name)
        module = getattr(obj, "__module__", "").removeprefix("msoaxon.")
        old = f"{module}.{getattr(obj, '__name__', '')}" in RENAMED
        assert name in where or old or name in api.NOT_LISTED, (
            f"msoaxon.{name} is neither in the reference nor deprecated"
        )


def test_no_deprecated_name_is_listed(api):
    for path, name in listed(api):
        module = path.removeprefix("msoaxon").removeprefix(".")
        key = f"{module}.{name}" if module else name
        obj = getattr(importlib.import_module(path), name)
        home = getattr(obj, "__module__", "").removeprefix("msoaxon.")
        assert key not in RENAMED
        assert f"{home}.{obj.__name__}" not in RENAMED, key
        assert not name.startswith("_") or name == "__version__"


def test_every_public_name_of_an_analysis_module_is_listed(api):
    for module in api.MODULES:
        mod = importlib.import_module(f"msoaxon.{module}")
        for name, obj in vars(mod).items():
            if (
                name.startswith("_")
                or getattr(obj, "__module__", "") != mod.__name__
            ):
                continue
            if not callable(obj):
                continue
            key = f"{module}.{name}"
            if key in RENAMED or key in api.NOT_PUBLIC:
                continue
            assert (f"msoaxon.{module}", name) in listed(api), key


def test_the_exclusions_still_name_something(api):
    for key in api.NOT_PUBLIC:
        module, name = key.split(".")
        assert module in api.MODULES
        assert hasattr(importlib.import_module(f"msoaxon.{module}"), name), key
    for name in api.NOT_LISTED:
        assert hasattr(msoaxon, name), name


def test_every_module_is_in_the_reference_or_has_a_reason(api):
    modules = {
        m.name
        for m in pkgutil.iter_modules(msoaxon.__path__)
        if not m.name.startswith("_")
    }
    assert modules == set(api.MODULES) | set(api.INTERNAL_MODULES)
    assert not set(api.MODULES) & set(api.INTERNAL_MODULES)


def test_the_reference_page_has_a_section_for_each_module(api):
    page = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    assert (
        re.findall(r"^```\{public-api\} (\S+)$", page, re.M) == api.sections()
    )


def test_every_listed_name_has_a_docstring(api):
    for path, name in listed(api):
        obj = getattr(importlib.import_module(path), name)
        assert (obj.__doc__ or "").strip(), f"{path}.{name}"


def deprecated_names():
    """The old names, qualified as the inventory spells them."""
    names = {f"msoaxon.{key}" for key in RENAMED}
    for name in msoaxon.__all__:
        obj = getattr(msoaxon, name)
        module = getattr(obj, "__module__", "").removeprefix("msoaxon.")
        if f"{module}.{getattr(obj, '__name__', '')}" in RENAMED:
            names.add(f"msoaxon.{name}")
    return names


def built_inventory():
    sphinx_inventory = pytest.importorskip("sphinx.util.inventory")
    with open(
        pathlib.Path(os.environ["DOCS_HTML"]) / "objects.inv", "rb"
    ) as stream:
        return sphinx_inventory.InventoryFile.load(stream, "", os.path.join)


needs_site = pytest.mark.skipif(
    not os.environ.get("DOCS_HTML"), reason="needs a built site: DOCS_HTML"
)


@needs_site
def test_the_built_reference_has_every_listed_name(api):
    inventory = built_inventory()
    known = set(inventory.get("py:function", {})) | set(
        inventory.get("py:class", {})
    )
    missing = [
        f"{path}.{name}"
        for path, name in listed(api)
        if f"{path}.{name}" not in known
    ]
    assert not missing


@needs_site
def test_the_built_reference_has_no_deprecated_name(api):
    """Whatever put one there, a line of api.md included."""
    inventory = built_inventory()
    documented = {
        name
        for kind in ("py:function", "py:class", "py:method", "py:attribute")
        for name in inventory.get(kind, {})
    }
    assert sorted(documented & deprecated_names()) == []


def pointing_at_deprecated_names(api):
    """(listed name, old name) for each docstring that mentions an old one.

    An old name counts as `module.old`, as a call `old(`, and, when it has an
    underscore (so it is no common word), by itself.
    """
    names = sorted(listed(api))  # imports the modules, which fills RENAMED
    patterns = {}
    for key in RENAMED:
        module, old = key.split(".")
        pattern = rf"\b{module.removeprefix('_')}\.{old}\b|\b{old}\("
        if "_" in old:
            pattern += rf"|\b{old}\b"
        patterns[key] = re.compile(pattern)
    found = []
    for path, name in names:
        obj = getattr(importlib.import_module(path), name)
        texts = [obj.__doc__ or ""]
        if inspect.isclass(obj):
            texts += [
                inspect.getdoc(member) or ""
                for key, member in vars(obj).items()
                if not key.startswith("_")
            ]
        text = "\n".join(texts)
        found += [
            (f"{path}.{name}", key)
            for key, pattern in patterns.items()
            if pattern.search(text)
        ]
    return found


@pytest.mark.xfail(
    strict=True,
    reason="#323: the new names' docstrings still send the reader to the old "
    "functions for arguments and errors; the texts move when the old names go",
)
def test_no_public_docstring_points_at_a_deprecated_name(api):
    found = pointing_at_deprecated_names(api)
    assert not found, "\n".join(f"{where} -> {old}" for where, old in found)
