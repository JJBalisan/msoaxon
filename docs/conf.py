"""The website's settings (#324).

Build it from the repository's root:

    uv sync --group docs
    uv run sphinx-build -W --keep-going -b html docs docs/_build/html

To add a page, put its file in docs/ and one line in the toctree of index.md.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).parent / "_ext"))

project = "msoaxon"
author = "Julius John Balisanyuka-Smith"
copyright = "msoaxon authors (GPL-3.0-only)"  # noqa: A001 -- Sphinx's name
repository = "https://github.com/JJBalisan/msoaxon"

from msoaxon._version import __version__ as release  # noqa: E402

version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # Google-style docstrings
    "sphinx.ext.intersphinx",
    "public_api",
]

# Pages that are files of the repository's root: docname -> the file. The
# site shows them as they are; only their relative links are made to work
# (rewrite_links below). PYTHON.md's text is in pages of docs/ since #324;
# what is left of it points there, and is not a page of the site.
MIRRORED = {
    "changelog": "CHANGELOG.md",
    "contributing": "CONTRIBUTING.md",
}

exclude_patterns = ["_build", "quickstart.py", "README.md"]
source_suffix = {".md": "markdown"}
root_doc = "index"

# the build fails on any warning: a dead link, an unknown cross reference, a
# docstring that does not parse
nitpicky = True
# Types that signatures name and the reference does not list: the setting
# objects of msoaxon.multi and msoaxon.synaptic, which Multi's arguments
# take, the version of a channel that msoaxon.channels.Channel.version
# gives, a target that msoaxon.cards.Card.targets gives, and the
# standard library's own spelling of its pool. Each is a
# class that stays out of the reference (or is not msoaxon's); the rest of
# the cross references are checked.
nitpick_ignore = [
    ("py:class", "msoaxon.multi.Morphology"),
    ("py:class", "msoaxon.multi.Membrane"),
    ("py:class", "msoaxon.two.TwoCptParams"),
    ("py:class", "msoaxon.constants.TwoGateH"),
    ("py:class", "msoaxon._solve.Decision"),
    ("py:class", "msoaxon._channel_file.Version"),
    ("py:class", "msoaxon._card.Target"),
    ("py:class", "concurrent.futures._base.Executor"),
    ("py:class", "concurrent.futures.process.ProcessPoolExecutor"),
]
default_role = "literal"  # the docstrings' `single backticks` are code

# MyST: tables, math and heading anchors, so that links to a section work
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 4
myst_links_external_new_tab = False
suppress_warnings = []

# the model functions' docstrings are Google style
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_param = True
napoleon_use_ivar = True  # "Attributes:" of a result: no second entry per field
napoleon_use_rtype = False
napoleon_attr_annotations = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_format = "short"
# a dataclass or a NamedTuple lists its fields from its "Attributes:" section,
# and not again as the parameters of its constructor
autodoc_typehints_description_target = "documented_params"
autodoc_default_options = {"show-inheritance": False}

# Each site's live list, then the copy in docs/_inventories/: when a site is
# down the build uses the copy, so an unrelated pull request does not fail for
# it. The cross references are checked either way. To renew the copies (a
# missing reference, or once a year): uv run --group docs python
# docs/renew_inventories.py
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", (None, "_inventories/python.inv")),
    "numpy": (
        "https://numpy.org/doc/stable/",
        (None, "_inventories/numpy.inv"),
    ),
    "scipy": (
        "https://docs.scipy.org/doc/scipy/",
        (None, "_inventories/scipy.inv"),
    ),
}
intersphinx_timeout = 10

html_theme = "furo"
html_title = f"msoaxon {release}"
html_static_path = ["_static"]
html_css_files = ["site.css"]
# no "view source" or "edit this page": the pages that mirror a file of the
# repository's root would point at their stub in docs/
html_theme_options = {}
html_copy_source = False
html_show_sourcelink = False
html_show_sphinx = False

# ---- links of the mirrored files -------------------------------------------

_LINK = re.compile(r"(?<!\!)(\[[^\]\n]*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")


def _target(base, link):
    """The page or URL a relative link of a file in `base` should be."""
    path, hash_, anchor = link.partition("#")
    if not path:
        return link
    file = (base / path).resolve()
    try:
        relative = file.relative_to(ROOT)
    except ValueError:
        return link
    for name, source in MIRRORED.items():
        if relative.as_posix() == source:
            return f"{name}.md{hash_}{anchor}"
    docs = (
        file.relative_to(ROOT / "docs")
        if file.is_relative_to(ROOT / "docs")
        else None
    )
    if docs is not None and file.suffix == ".md" and file.exists():
        return f"{docs.as_posix()}{hash_}{anchor}"
    return f"{repository}/blob/main/{relative.as_posix()}{hash_}{anchor}"


def rewrite_links(text, base):
    """Points the relative links outside fenced code at the site or GitHub."""
    out, fence = [], None
    for line in text.splitlines(keepends=True):
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if mark:
            if fence is None:
                fence = mark.group(1)[0]
            elif mark.group(1)[0] == fence:
                fence = None
        if fence is None and not mark:

            def one(m):
                link = m.group(2)
                if re.match(r"[a-z][a-z0-9+.-]*:|#|/", link, re.I):
                    return m.group(0)
                return f"{m.group(1)}{_target(base, link)}{m.group(3)}"

            line = _LINK.sub(one, line)
        out.append(line)
    return "".join(out)


def _source_read(app, docname, source):
    if docname in MIRRORED:
        file = ROOT / MIRRORED[docname]
        # a change of the file rebuilds the page (incremental builds)
        app.env.note_dependency(file)
        source[0] = rewrite_links(file.read_text(encoding="utf-8"), file.parent)
    else:
        file = pathlib.Path(app.env.doc2path(docname))
        source[0] = rewrite_links(source[0], file.parent)


def setup(app):
    app.connect("source-read", _source_read)
