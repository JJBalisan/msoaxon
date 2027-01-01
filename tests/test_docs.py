"""The website's reference has every public name and no removed one (#324).

docs/_ext/public_api.py takes the list from the package: what msoaxon exports
and what the analysis modules define. No docstring of it points at a name
2.0.0 removed (removed_names.GONE). These tests fail when a new name or
module needs a decision, and (with DOCS_HTML set to a built site) when the
built reference lacks a name.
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
from msoaxon._removed import REMOVED as GONE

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


def test_every_exported_name_is_listed(api):
    where = {name for _, name in listed(api)}
    for name in msoaxon.__all__:
        assert name in where or name in api.NOT_LISTED, (
            f"msoaxon.{name} is not in the reference"
        )


def test_no_private_name_is_listed(api):
    for _, name in listed(api):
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
            if key in api.NOT_PUBLIC:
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


def test_the_reference_lists_the_builders(api):
    assert {
        ("msoaxon.multi", "membrane"),
        ("msoaxon.multi", "with_axon"),
        ("msoaxon.multi", "with_dendrites"),
        ("msoaxon.two", "get_params"),
        ("msoaxon.synaptic", "PairSource"),
        ("msoaxon.synaptic", "Inhibition"),
    } <= listed(api)
    assert set(api.BUILDERS) <= set(api.INTERNAL_MODULES)


def test_every_listed_name_has_a_docstring(api):
    for path, name in listed(api):
        obj = getattr(importlib.import_module(path), name)
        assert (obj.__doc__ or "").strip(), f"{path}.{name}"


def results(api):
    """The reference's result classes: "module.Name" -> the named tuple."""
    found = {
        f"{path}.{name}": getattr(importlib.import_module(path), name)
        for path, name in listed(api)
    }
    return {
        key: obj
        for key, obj in found.items()
        if inspect.isclass(obj) and issubclass(obj, tuple)
    }


def test_every_result_says_what_its_fields_are(api):
    """In its docstring, which help() and the website show (#550).

    A field is said where a line of the docstring starts with its name and
    goes on: an entry of "Attributes:" or a row of a table.
    """
    known = {"msoaxon.coincidence.Window", "msoaxon.somatic.SpikeAmplitude"}
    assert known <= set(results(api))
    missing = [
        f"{key}.{field}"
        for key, cls in sorted(results(api).items())
        for field in cls._fields
        if not re.search(
            rf"^ *{field}(?::| {{2}}) *\S", inspect.getdoc(cls), re.M
        )
    ]
    assert not missing


def takes_events(api):
    """The reference's functions with an argument for events."""
    for path, name in sorted(listed(api)):
        fn = getattr(importlib.import_module(path), name)
        if inspect.isfunction(fn) and {"events", "event_lists"} & set(
            inspect.signature(fn).parameters
        ):
            yield f"{path}.{name}", fn


def test_every_function_that_takes_events_says_their_time_matters(api):
    """The default Multi is still settling early in a run (#560)."""
    found = {**dict(takes_events(api)), "msoaxon.run": msoaxon.run}
    assert "msoaxon.coincidence.coincident_threshold" in found
    for name, fn in found.items():
        text = " ".join(inspect.getdoc(fn).split())
        for words in ("time the events start matters", "usual 5 ms"):
            assert words in text, name
        assert '{"rebalance_rest": True} removes this' in text, name
    # its events are in syn=, and its membrane is mem=
    text = " ".join(inspect.getdoc(msoaxon.mso_axon).split())
    assert "time the events start matters" in text
    assert "rebalance_rest=True) removes this" in text


def removed_names():
    """The removed names, qualified as the inventory spells them."""
    return {
        key if key.startswith("msoaxon.") else f"msoaxon.{key}" for key in GONE
    }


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
def test_the_built_reference_lists_a_field_once(api):
    """Not also as "Alias for field number 0" (#550)."""
    listed_again = set(built_inventory().get("py:attribute", {}))
    for key, cls in results(api).items():
        if "Attributes:" in cls.__doc__:
            assert not {f"{key}.{f}" for f in cls._fields} & listed_again


@needs_site
def test_the_built_reference_has_no_removed_name(api):
    """Whatever put one there, a line of api.md included."""
    inventory = built_inventory()
    documented = {
        name
        for kind in ("py:function", "py:class", "py:method", "py:attribute")
        for name in inventory.get(kind, {})
    }
    assert sorted(documented & removed_names()) == []


def pointing_at_removed_names(api):
    """(listed name, old name) for each docstring that mentions a removed one.

    An old name counts as `module.old`, as a call `old(`, and, when it has an
    underscore (so it is no common word), by itself.
    """
    names = sorted(listed(api))
    patterns = {}
    for key in GONE:
        module, old = key.rsplit(".", 1)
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


def test_no_public_docstring_points_at_a_removed_name(api):
    found = pointing_at_removed_names(api)
    assert not found, "\n".join(f"{where} -> {old}" for where, old in found)


def test_the_reference_lists_no_removed_name_and_no_hook(api):
    for path, name in listed(api):
        module = path.removeprefix("msoaxon").removeprefix(".")
        assert f"{module}.{name}" not in GONE, (path, name)
        assert name != "__getattr__"


# --- PYTHON.md, split into pages of docs/ (#324) ------------------------------


def manual():
    spec = importlib.util.spec_from_file_location(
        "manual", ROOT / "scripts" / "manual.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slug(heading: str) -> str:
    """A heading's anchor, as GitHub and MyST make it (before -1, -2)."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def anchors(page: pathlib.Path) -> set[str]:
    """The anchors of a page's headings, as GitHub and MyST make them: a
    repeated one gets -1, -2, ..."""
    text, code, out = page.read_text(encoding="utf-8"), False, set()
    seen: dict[str, int] = {}
    for line in text.splitlines():
        if line.startswith("```"):
            code = not code
        elif not code and (m := re.match(r"#{1,6} (.*)", line)):
            base = slug(m[1])
            n = seen.get(base, 0)
            seen[base] = n + 1
            out.add(base if not n else f"{base}-{n}")
    return out


def test_the_pages_of_python_md_are_on_the_site_in_its_order():
    toctree = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    listed = re.search(r"```\{toctree\}\n(.*?)```", toctree, re.S)[1]
    names = [x for x in listed.splitlines() if x and not x.startswith(":")]
    pages = list(manual().PAGES)
    assert [n for n in names if n in pages] == [
        "port",
        "models",
        "rust",
        "validation",
        "literature",
        "spike-criterion",
        "spike-and-resonance",
        "events",
        "geometry",
        "provenance",
        "input-checks",
        "releasing",
    ]
    assert sorted(pages) == sorted(n for n in names if n in pages)
    assert not (ROOT / "docs" / "python.md").exists()


def test_python_md_points_at_sections_that_exist():
    # the 1.x releases and papers link to PYTHON.md: each of its old ##
    # headings stays there, with links to where its text went
    text = (ROOT / "PYTHON.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(docs/([\w.-]+\.md)#([\w-]+)\)", text)
    assert len(links) > 30
    for page, anchor in links:
        assert anchor in anchors(ROOT / "docs" / page), (page, anchor)
    for page in manual().paths(ROOT):
        assert f"docs/{page.name}" in text, page.name


def test_python_md_keeps_the_anchors_of_its_old_sections():
    # each old ### and #### heading of PYTHON.md is now an <a id> with its
    # old anchor (GitHub serves it as user-content-<id> and finds #<id>),
    # beside a link to the same heading on its new page
    text = (ROOT / "PYTHON.md").read_text(encoding="utf-8")
    items = re.findall(
        r'^( *)- <a id="([^"]+)"></a>\[(.+)\]\(docs/([\w.-]+\.md)#([\w-]+)\)$',
        text,
        re.M,
    )
    assert len(items) >= 27
    ids = [i for _, i, _, _, _ in items]
    assert len(ids) == len(set(ids))
    assert not set(ids) & anchors(ROOT / "PYTHON.md")
    for indent, id_, heading, page, anchor in items:
        assert indent in ("", "  "), heading
        assert re.fullmatch(re.escape(slug(heading)) + r"(-\d+)?", id_), heading
        assert anchor in anchors(ROOT / "docs" / page), (page, anchor)
    assert {"resonance", "somatic-spike", "spike-criterion"} <= set(ids)
