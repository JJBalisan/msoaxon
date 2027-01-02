"""The public API, taken from the package itself (#324).

The reference lists the names `msoaxon` exports, and the functions, cells and
results of the analysis modules. A name is left out only here, by a reason
(`NOT_PUBLIC`, `NOT_LISTED`). So a new public name appears in the reference
by itself, and tests/test_docs.py fails when one needs a decision.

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
    "trains",
    "chains",
    "populations",
    "channels",
    "cards",
    "comparison",
)

# What a cell's or a search's settings are made with, in modules that are not
# for users otherwise (INTERNAL_MODULES): the reference lists these names only.
# multi.ROLES is public with compartments() and tree() (#609): a tuple of
# words, which the docstring of compartments() explains.
BUILDERS = {
    "multi": (
        "membrane",
        "with_axon",
        "with_dendrites",
        "tree",
        "compartments",
    ),
    "two": ("get_params",),
    "synaptic": ("PairSource", "Inhibition"),
}

# defined in a module above, public in spelling, and not for users
NOT_PUBLIC = {
    "threshold.sweep_setting": "settings of one BinarySearch.m sweep point",
    "threshold.sweep_x": "the x axis of one sweep point, for the scripts",
}

# the modules of the package that are not in the reference (but for their
# BUILDERS), each with its reason; a new module has to be listed here or in
# MODULES (tests/test_docs.py)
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


def defined_in(module):
    """Public functions and classes `msoaxon.<module>` defines, as names."""
    mod = importlib.import_module(f"msoaxon.{module}")
    return [
        name
        for name, obj in vars(mod).items()
        if not name.startswith("_")
        and (inspect.isfunction(obj) or inspect.isclass(obj))
        and getattr(obj, "__module__", None) == mod.__name__
        and f"{module}.{name}" not in NOT_PUBLIC
    ]


def exported():
    """The names `msoaxon.__all__` lists, but for NOT_LISTED."""
    import msoaxon

    return [name for name in msoaxon.__all__ if name not in NOT_LISTED]


def names(path):
    """What the reference lists under the module `path` ("msoaxon" itself too).

    msoaxon's own section lists what it exports and the analysis modules do
    not define; the others (a result type, say) stand under their module.
    """
    if (module := path.removeprefix("msoaxon.")) in BUILDERS:
        return list(BUILDERS[module])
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
    return ["msoaxon"] + [f"msoaxon.{m}" for m in (*MODULES, *BUILDERS)]


def kind(path, name):
    obj = getattr(importlib.import_module(path), name)
    return "autoclass" if inspect.isclass(obj) else "autofunction"


def told_fields(path, name):
    """A named tuple's fields, if its docstring has them in "Attributes:".

    autodoc would list each again, as "Alias for field number 0" (#550).
    """
    obj = getattr(importlib.import_module(path), name)
    told = "Attributes:" in (obj.__doc__ or "")
    return getattr(obj, "_fields", ()) if told else ()


def rst(path):
    lines = [f".. py:currentmodule:: {path}", ""]
    for name in names(path):
        directive = kind(path, name)
        lines.append(f".. {directive}:: {name}")
        if directive == "autoclass":
            lines.append("   :members:")
            if fields := told_fields(path, name):
                lines.append(f"   :exclude-members: {', '.join(fields)}")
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
