"""The public API, taken from the package itself (#324).

The reference lists what stays in 2.0.0: the names `msoaxon` exports, and the
new functions, cells and results of the analysis modules. A name is left out
only here, by a reason (`NOT_PUBLIC`), or because it is a deprecated old name
(the registry `msoaxon._deprecate.RENAMED` knows them all). So a new public
name appears in the reference by itself, and tests/test_docs.py fails when
one needs a decision.

Used by the `public-api` directive of docs/api.md; the tests import it too, and
it needs only msoaxon, not Sphinx, until the directive runs.
"""

import importlib
import inspect

# the analysis modules, in the order of the reference; each lists the public
# names it defines itself
MODULES = (
    "somatic",
    "measure",
    "coincidence",
    "resonance",
    "initiation",
    "threshold",
)

# defined in a module above, public in spelling, and not for users
NOT_PUBLIC = {
    "threshold.sweep_setting": "settings of one BinarySearch.m sweep point",
    "threshold.sweep_x": "the x axis of one sweep point, for the scripts",
}

# the modules of the package that are not in the reference, each with its
# reason; a new module has to be listed here or in MODULES (tests/test_docs.py)
INTERNAL_MODULES = {
    "constants": "the channels' gate functions, as MATLAB's Constants.m",
    "multi": "the 45-compartment model's own functions; Multi is the cell",
    "two": "the two-compartment model's own functions; Two is the cell",
    "models": "the cells Multi and Two, which msoaxon exports",
    "synaptic": "the input; SynParams and Event are exported by msoaxon",
    "spiking": "spike counting, for the scripts",
    "plotting": "the scripts' figures",
}

# exported by msoaxon, and not in the reference
NOT_LISTED = {
    "__version__": "a string, not an object to document",
}


def _deprecated():
    import msoaxon  # noqa: F401 -- fills RENAMED as the modules load
    from msoaxon._deprecate import RENAMED

    for module in MODULES:
        importlib.import_module(f"msoaxon.{module}")
    return RENAMED


def defined_in(module):
    """Public functions and classes `msoaxon.<module>` defines, as names."""
    deprecated = _deprecated()
    mod = importlib.import_module(f"msoaxon.{module}")
    return [
        name
        for name, obj in vars(mod).items()
        if not name.startswith("_")
        and (inspect.isfunction(obj) or inspect.isclass(obj))
        and getattr(obj, "__module__", None) == mod.__name__
        and f"{module}.{name}" not in deprecated
        and f"{module}.{name}" not in NOT_PUBLIC
    ]


def exported():
    """The names `msoaxon.__all__` lists, without the deprecated ones.

    The old initiation names (`find_spikes`, ...) are exported by msoaxon too,
    and their new names stay in `msoaxon.initiation`.
    """
    import msoaxon

    deprecated = _deprecated()

    def old(name):
        obj = getattr(msoaxon, name)
        module = getattr(obj, "__module__", "").removeprefix("msoaxon.")
        return f"{module}.{getattr(obj, '__name__', '')}" in deprecated

    return [
        name
        for name in msoaxon.__all__
        if name not in NOT_LISTED and not old(name)
    ]


def names(path):
    """What the reference lists under the module `path` ("msoaxon" itself too).

    msoaxon's own section lists what it exports and the analysis modules do
    not define; the others (a result type, say) stand under their module.
    """
    if path != "msoaxon":
        return defined_in(path.removeprefix("msoaxon."))
    here = {name for module in MODULES for name in defined_in(module)}
    return [
        name
        for name in exported()
        if getattr(
            getattr(importlib.import_module("msoaxon"), name), "__name__", name
        )
        not in here
        or getattr(importlib.import_module("msoaxon"), name).__module__
        not in {f"msoaxon.{module}" for module in MODULES}
    ]


def sections():
    """The module paths of docs/api.md, in its order."""
    return ["msoaxon"] + [f"msoaxon.{module}" for module in MODULES]


def kind(path, name):
    obj = getattr(importlib.import_module(path), name)
    return "autoclass" if inspect.isclass(obj) else "autofunction"


def rst(path):
    lines = [f".. py:currentmodule:: {path}", ""]
    for name in names(path):
        directive = kind(path, name)
        lines.append(f".. {directive}:: {name}")
        if directive == "autoclass":
            lines.append("   :members:")
        lines.append("")
    return lines


def setup(app):
    from docutils.parsers.rst import Directive, Parser
    from sphinx.util.docutils import new_document

    class PublicApi(Directive):
        required_arguments = 1

        def run(self):
            # the page is Markdown: its parser would read these lines as
            # Markdown, so parse them as reStructuredText, in a document
            # of their own
            document = new_document("public-api", self.state.document.settings)
            Parser().parse("\n".join(rst(self.arguments[0])), document)
            return document.children

    app.add_directive("public-api", PublicApi)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
