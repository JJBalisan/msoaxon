"""The names msoaxon 2.0.0 removed, each with what replaces it (#323).

1.x kept them for one release with a DeprecationWarning. Each module that
had one hands an unknown attribute to `attribute`, which names the
replacement: `somatic.spike_amplitude was renamed in msoaxon 2.0; use
somatic.ap_amplitude (see ...)`, as an AttributeError (so hasattr stays
False) or, for `from msoaxon.somatic import spike_amplitude`, an ImportError
with the same text. Any other name gets Python's own message. Not public:
the reference lists none of these (docs/_ext/public_api.py).
"""

import dataclasses
import dis
import functools
import inspect
import sys
from collections.abc import Callable
from typing import Any, NoReturn

from msoaxon import _pages

# where the old names and their new calls are listed
GUIDE = f"the migration guide, {_pages.named('migration-2.0.md')}"

# old name, as "module.name" -> its new name, as a user calls it
REMOVED: dict[str, str] = {
    "_dispatch.run_model": "msoaxon.run",
    "resonance.sample_times": "resonance.impedance_times",
    "resonance.impedance": "resonance.soma_impedance",
    "resonance.sine_threshold": "resonance.sine_threshold_current",
    "resonance.epsg_train": "resonance.epsg_train_events",
    "resonance.epsg_train_threshold": (
        "resonance.epsg_train_threshold_conductance"
    ),
    "resonance.scan": "resonance.best_frequency",
    "resonance.subthreshold": "resonance.subthreshold_resonance_scan",
    "resonance.spike_resonance": "resonance.spike_resonance_scan",
    "resonance.epsg_resonance": "resonance.epsg_resonance_scan",
    "threshold.binary_search": "threshold.halving_threshold",
    "somatic.fires": "somatic.step_fires",
    "somatic.response": "somatic.step_response",
    "somatic.rheobase": "somatic.rheobase_current",
    "somatic.spike_amplitude": "somatic.ap_amplitude",
    "measure.passive_step": "measure.passive_response",
    "measure.soma_on_grid": "measure.soma_voltage",
    "measure.curve_summary": "measure.tuning_summary",
    "measure.train_rin": "measure.train_resistance",
    "initiation.find_spikes": "initiation.spike_sites",
    "initiation.group_fractions": "initiation.site_fractions",
    "initiation.sustained_input": "initiation.initiation_fractions",
    "coincidence.threshold": "coincidence.coincident_threshold",
    "coincidence.calibrate_gna2": "coincidence.calibrated_gna2",
    "coincidence.threshold_curve": "coincidence.coincident_threshold_curve",
    "coincidence.half_width": "coincidence.threshold_curve_width",
    "coincidence.window": "coincidence.coincidence_window",
    "coincidence.best_delay": "coincidence.lowest_threshold",
    "coincidence.window_edges": "coincidence.coincidence_window_edges",
    "coincidence.trial_spikes": "coincidence.spiking_trials",
    "coincidence.probability_trials": "coincidence.spike_probability",
    "coincidence.spike_height": "coincidence.axon_spike_height",
    "coincidence.resolve_criterion": "coincidence.spike_criterion",
    "coincidence.bilateral_probability": (
        "coincidence.bilateral_spike_probability"
    ),
    "coincidence.fibre_window_trials": "coincidence.fibre_window",
    "coincidence.itd_sweep": "coincidence.itd_tuning",
    "coincidence.prepulse_thresholds": (
        "coincidence.prepulse_coincident_thresholds"
    ),
}

# keywords 2.0.0 removed, by "module.function": what to do instead (#323)
KEYWORDS: dict[str, dict[str, str]] = {
    f"coincidence.{fn}": {
        "stim": "leave it out: a second site, input_node2, makes the pair "
        "bilateral"
    }
    for fn in (
        "coincident_threshold",
        "coincident_threshold_curve",
        "coincidence_window",
        "axon_spike_height",
        "spike_criterion",
        "spike_probability",
    )
}
# keywords 2.0.0 renamed, by "module.function": old name -> new name (#438)
RENAMED_KEYWORDS: dict[str, dict[str, str]] = {
    "coincidence.coincidence_window": {"threshold0": "threshold"},
    # a frequency is freq and the size of an input is amp everywhere
    "resonance.impedance_times": {"f": "freq"},
    "resonance.soma_impedance": {"f": "freq"},
    "resonance.sine_threshold_current": {"f": "freq"},
    "coincidence.spike_probability": {"amplitude": "amp"},
    # and so is the frequency of a regular train (#550)
    "synaptic.epsc_train": {"rate": "freq"},
    "measure.train_resistance": {"rate": "freq"},
    "resonance.epsg_train_events": {"rate": "freq"},
    "resonance.epsg_train_threshold_conductance": {"rate": "freq"},
}
# the old entry points' arguments that 2.0.0 renamed, as msoaxon.run has
# them (#438)
KEYWORDS.update(
    {
        "multi.mso_axon": {"I": "use amp=", "stim_type": "use stim="},
        "two.two_cpt": {"I": "use amp=", "stim_type": "use stim="},
    }
)
# these read every run whole, which stop_on_spike would only cut short
KEYWORDS.update(
    {
        where: {
            "stop_on_spike": "this function reads its runs whole, which a "
            "stop on a spike would cut short"
        }
        for where in (
            "resonance.soma_impedance",
            "resonance.subthreshold_resonance_scan",
            "measure.passive_response",
            "measure.train_resistance",
            "initiation.initiation_fractions",
        )
    }
)
# this one reads two runs, and the soma's spike in both
KEYWORDS["somatic.ap_amplitude"] = {
    "stop_on_spike": "this function needs the whole spike, which a stop on a "
    "spike would cut short"
}
# the spike criterion is criterion in every public function (#438)
KEYWORDS.update(
    {
        where: {"factor": "use criterion="}
        for where in (
            "spiking.spiking",
            "spiking.spike_indices",
            "spiking.count_spikes",
        )
    }
)
# the helpers that called the stimulus stim_type (#438)
KEYWORDS.update(
    {
        where: {"stim_type": "use stim="}
        for where in (
            "threshold.sweep_setting",
            "threshold.sweep_x",
            "two.applied_current",
        )
    }
)
# one mapping for the function that has both renames: update() would
# replace one by the other
KEYWORDS["threshold.halving_threshold"] = {
    "factor": "use criterion=",
    "stim_type": "use stim=",
    "max_I": "use max_amp=",
}

# keywords of 1.x that every function taking a cell lost: the cell holds them
# now (#323), and native is the only mode (#321)
CELL_KEYWORDS: dict[str, str] = {
    "mem": "a Multi holds its settings, as in Multi(membrane={...}); a Two "
    "has no membrane, so leave it out there",
    "model_kw": "give its settings to the cell you pass: Two(params={...}) "
    "or Multi(membrane={...}), with tol and model_type as the cell's own "
    "arguments; max_step is a keyword of this function where it takes it, "
    "and msoaxon.run still takes stop_on_spike",
    "model": "the cell you pass says which model: a Multi or a Two",
    "v0": "set it on the cell you pass, as in Two(v0=...) or Multi(v0=...)",
    "node": "set it on the cell you pass, as in Two(node=...) or "
    "Multi(node=...)",
    "mode": "leave it out: native is the only mode",
}

# the public functions that take no cell and yet had 1.x's mode=, among the
# models' keywords: CELL_KEYWORDS' sentence for it is theirs too. (The
# models themselves refuse it first: _checks.refuse_mode.)
NATIVE_ONLY = ("threshold.halving_threshold",)

# The functions of 1.14.0 that 2.0.0 turned round (#323), by
# "module.function": what 1.14.0 took first, and 2.0.0 after the cell
TURNED: dict[str, str] = {
    "coincidence.spike_criterion": "criterion",
    "coincidence.calibrated_gna2": "target",
}


# The two wordings (#438): a name with a new name was renamed, one
# without was removed
_HELPER = "was removed in msoaxon 2.0"
_RENAMED = "was renamed in msoaxon 2.0"


def _fate(instead: str) -> str:
    """The wording for an old name, from what its table says to do.

    The tables write a new name as "use <name>", and nothing else so.
    """
    return _RENAMED if instead.startswith("use ") else _HELPER


def shown(key: object) -> str:
    """A refused key for a message: its letters, quoted.

    By str itself: a key of a class of the caller's may print another name,
    or raise, so none of its own __str__, __repr__ and __format__ runs.
    """
    if issubclass(type(key), str):
        return str.__repr__(key)  # type: ignore[arg-type]
    return "that is no text"


def matched(key: object, names: frozenset[str], where: str = "") -> bool:
    """Whether key is one of the old names, so that their advice is about it.

    The one rule for a key that only equals an old name, as one of a class
    derived from str can: it is refused as any unknown keyword is, before
    a message is made from it, and without the advice (#544).

    Args:
        key: A keyword of the caller's.
        names: The old names.
        where: What refuses it, as in "msoaxon.run() ".

    Raises:
        TypeError: If key equals one of the names but is no plain str.
    """
    if key not in names:
        return False
    if type(key) is not str:
        raise TypeError(
            f"{where}got an unexpected keyword argument {shown(key)}"
        )
    return True


def cell_keyword(name: str) -> str | None:
    """The sentence for a 1.x keyword that the cell holds now, or None."""
    instead = CELL_KEYWORDS.get(name)
    if instead is None:
        return None
    return f"{name}= {_fate(instead)}; {instead} (see {GUIDE})."


# 1.x exported these from msoaxon itself too
PACKAGE = {
    "find_spikes": "initiation.find_spikes",
    "group_fractions": "initiation.group_fractions",
    "sustained_input": "initiation.sustained_input",
}

# Other names 1.x's modules had, without a new function: "module.name"
# ("msoaxon.name" for msoaxon's own) -> the error's text after the name
_NO_CALL = f"{_HELPER}; nothing replaces it: msoaxon-core computes it"
_NO_VALUE = (
    f"{_HELPER}; nothing replaces it: it set nothing, the detector in "
    "msoaxon-core has its own value"
)
GONE: dict[str, str] = {
    "multi.axial_current": _NO_CALL,
    "multi.external_current": _NO_CALL,
    "multi.bilateral_current": _NO_CALL,
    "multi.events_current": _NO_CALL,
    "two.event_currents": _NO_CALL,
    # public names that no run read (#438)
    "synaptic.event_currents": _NO_CALL,
    "constants.h_open": _NO_CALL,
    "initiation.LAG": _NO_VALUE,
    "initiation.PEAK_FRAC": _NO_VALUE,
    "initiation.PAD": _NO_VALUE,
    "initiation.STAND_OUT": _NO_VALUE,
    "initiation.SPACING": _NO_VALUE,
    "multi.Applied": f"{_RENAMED}; use Membrane.settings",
    "multi.warn_if_unknown": f"{_HELPER}; delete the call",
    # 1.x told users to add a filter that names it
    "msoaxon.DriftWarning": "is gone: msoaxon 2.0.0 never issues it. "
    "Remove the warnings filter that names it",
}

# The same for the fields that 1.x's cells had, and one of a run's
# stimulus: "Class.field"
FIELDS: dict[str, str] = {
    "Membrane.key": f"{_RENAMED}; use Membrane.settings, or Membrane.v0 for "
    "the voltage",
    "Membrane.morph_key": f"{_RENAMED}; use Membrane.morph",
    "Morphology.applied": f"{_RENAMED}; use Membrane.settings",
    "Stimulus.t_end_local": _NO_CALL,
}
# The fields of a result (#438) and of SynParams (#550) that 2.0.0 renamed:
# "Class.field" -> new name
RENAMED_FIELDS: dict[str, str] = {
    "Window.th0": "threshold",
    "WindowEdges.th0": "threshold",
    "WindowEdges.best": "delay",
    "PrepulseThresholds.th0": "baseline",
    "SynParams.freq": "syn_freq",
    "SynParams.f": "sine_freq",
}

_IMPORT_FROM = dis.opmap["IMPORT_FROM"]


def message(old: str) -> str:
    """The error's text for an old name of REMOVED."""
    return f"{old} {_RENAMED}; use {REMOVED[old]} (see {GUIDE})"


def _takes_a_cell(fn: Callable[..., object]) -> bool:
    """Whether fn's first argument is a cell (`cell`)."""
    try:
        first = next(iter(inspect.signature(fn).parameters), None)
    except (TypeError, ValueError):
        return False
    return first == "cell"


def _where(fn: Callable[..., object]) -> str:
    """Returns fn's name in the tables here: "module.function"."""
    return f"{fn.__module__.removeprefix('msoaxon.')}.{fn.__name__}"


def old_order(
    fn: Callable[..., object], args: tuple[Any, ...], kw: dict[Any, Any]
) -> str | None:
    """The sentence for a refused call in the order of 1.14.0, or None.

    For the functions of TURNED, and only after the call failed: the cell
    came second there, by position or by name. The classes of the two are
    asked, not the objects (_checks.is_a), and kw's plain str keys.
    """
    second = TURNED.get(_where(fn))
    if second is None or not args:
        return None
    # here, after the error: models imports _keywords, which imports this
    from msoaxon import _checks, models  # noqa: PLC0415

    names = {key: value for key, value in kw.items() if type(key) is str}
    if second in names:
        return None
    cell = args[1] if len(args) == 2 else names.get("cell")
    kinds = (models.Multi, models.Two)
    if _checks.is_a(args[0], *kinds) or not _checks.is_a(cell, *kinds):
        return None
    return (
        f"{fn.__name__}() takes the cell first in msoaxon 2.0: the order of "
        f"its first two arguments changed. Write {_where(fn)}(cell, "
        f"{second}) (see {GUIDE})"
    )


def keyword(fn: Callable[..., object], name: str) -> str | None:
    """The sentence for a keyword of fn that 2.0.0 removed, or None.

    For _keywords.explain, which puts it before the keywords fn takes.
    """
    where = _where(fn)
    new = RENAMED_KEYWORDS.get(where, {}).get(name)
    if new is not None:
        return f"{name}= {_RENAMED}; use {new}= (see {GUIDE})."
    instead = KEYWORDS.get(where, {}).get(name)
    if instead is None:
        if _takes_a_cell(fn) or (name == "mode" and where in NATIVE_ONLY):
            return cell_keyword(name)
        return None
    return f"{name}= {_fate(instead)}; {instead} (see {GUIDE})."


def attribute(module: str, name: str) -> NoReturn:
    """Raises for a name `module` (msoaxon.x) lacks, as a module __getattr__.

    Args:
        module: The module's __name__.
        name: The attribute asked for.

    Raises:
        AttributeError: Naming the replacement of a removed name, or
            what became of one without (GONE), or Python's own
            text for any other name.
        ImportError: The same text for a removed name, when the caller is a
            `from module import name` (Python would replace an
            AttributeError there with its own text).
    """
    short = module.removeprefix("msoaxon.").removeprefix("msoaxon")
    here = f"{short or 'msoaxon'}.{name}"
    old = here if short else PACKAGE.get(name, "")
    if old in REMOVED:
        text = here + message(old).removeprefix(old)
    elif here in GONE:
        text = f"{here} {GONE[here]}"
        if here != "msoaxon.DriftWarning":
            text += f" (see {GUIDE})"
    else:
        raise AttributeError(f"module {module!r} has no attribute {name!r}")
    caller = sys._getframe(2)  # the line that asked, past __getattr__
    if caller.f_code.co_code[caller.f_lasti] == _IMPORT_FROM:
        raise ImportError(text, name=module)
    raise AttributeError(text)


def renamed_field(name: str, old: str) -> str:
    """The sentence for a field of the class `name` in RENAMED_FIELDS."""
    here = f"{name}.{old}"
    new = f"{name}.{RENAMED_FIELDS[here]}"
    return f"{here} {_RENAMED}; use {new} (see {GUIDE})"


def field(owner: object, name: str) -> NoReturn:
    """Raises for a field `owner` lacks, as its class's __getattr__.

    Raises:
        AttributeError: Saying what became of a field of FIELDS or of
            RENAMED_FIELDS, or Python's own text for any other name.
    """
    for cls in type(owner).__mro__:
        here = f"{cls.__name__}.{name}"
        if here in RENAMED_FIELDS:
            raise AttributeError(renamed_field(cls.__name__, name))
        if here in FIELDS:
            raise AttributeError(f"{here} {FIELDS[here]} (see {GUIDE})")
    raise AttributeError(
        f"{type(owner).__name__!r} object has no attribute {name!r}",
        name=name,
        obj=owner,
    )


def old_fields(name: str) -> dict[str, str]:
    """The renamed fields of the class `name`: old field -> new field."""
    start = f"{name}."
    return {
        key.removeprefix(start): new
        for key, new in RENAMED_FIELDS.items()
        if key.startswith(start)
    }


def _refuse_old(old: dict[str, str], names: Any, where: str) -> None:
    """Raises the TypeError for an old field among keywords."""
    for name in names:
        if name in old:
            hint = ""
            if name == "freq" and old[name] == "syn_freq":
                hint = " For a sine, use sine_freq=."
            raise TypeError(
                f"{where} got an unexpected keyword argument {name!r}. "
                f"{name}= {_RENAMED}; use {old[name]}= (see {GUIDE})."
                f"{hint}"
            )


def renamed_fields(cls: type) -> type:
    """Makes a result's class give the new name for a field's old one.

    For a NamedTuple with fields in RENAMED_FIELDS: its instances say so
    themselves (field(), as their __getattr__). Here the class and
    _replace (copy.replace's too, from Python 3.13) refuse the old name as
    a keyword with a TypeError that names the new one, worded as a
    renamed keyword's (keyword()). Everything else is the named tuple's
    own: these two are called as they were, by position or by the new
    names, and _make, pickles and copies do not pass through them at all.
    """
    make, replace = cls.__new__, cls._replace  # type: ignore[attr-defined]
    old = old_fields(cls.__name__)  # read once, here

    @functools.wraps(make)
    def __new__(_cls: type, *args: Any, **kw: Any) -> Any:  # noqa: N807
        if kw:
            _refuse_old(old, kw, f"{_cls.__name__}()")
        return make(_cls, *args, **kw)

    @functools.wraps(replace)
    def _replace(self: Any, /, **kw: Any) -> Any:
        _refuse_old(old, kw, f"{type(self).__name__}._replace()")
        return replace(self, **kw)

    cls.__new__ = staticmethod(__new__)  # type: ignore[assignment]
    cls._replace = _replace  # type: ignore[attr-defined]
    if hasattr(cls, "__replace__"):  # copy.replace() calls it
        cls.__replace__ = _replace  # type: ignore[attr-defined]
    return cls


class _OldField:
    """Stands in a class for a field under its old name: an error.

    Reading it, from an object or from the class, and setting it say what
    the new name is, so that setting it makes no attribute that nothing
    reads.
    """

    def __init__(self, cls: str, name: str) -> None:
        self._name, self._text = name, renamed_field(cls, name)

    def __get__(self, obj: object, owner: type | None = None) -> NoReturn:
        # with its name, or Python adds "Did you mean: 'of'?" for an f
        raise AttributeError(self._text, name=self._name)

    def __set__(self, obj: object, value: object) -> NoReturn:
        raise AttributeError(self._text, name=self._name)

    def __delete__(self, obj: object) -> NoReturn:
        raise AttributeError(self._text, name=self._name)


def _takes_keyword(cls: type, name: str) -> bool:
    """Whether a subclass can take name for its own use outside its fields."""
    if any(field.name == name for field in dataclasses.fields(cls)):
        return False
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        # Let a constructor without a signature decide what it accepts.
        return True
    return name in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def renamed_inputs(cls: type) -> type:
    """Makes a class of settings refuse the old names of its fields.

    For a dataclass that is not frozen, with fields in RENAMED_FIELDS. Its
    constructor (dataclasses.replace calls it too) refuses an old name as
    a keyword, worded as a renamed keyword's (keyword()), and an old name
    is no attribute (_OldField).

    A pickle that an older msoaxon wrote still loads, with its values under
    the new names: without that they would be the defaults, in silence.
    """
    old = old_fields(cls.__name__)
    init = cls.__init__  # type: ignore[misc]

    # A dataclass subclass gets its own __init__ but inherits __new__.
    @functools.wraps(init)
    def __new__(_cls: type, *_args: Any, **kw: Any) -> Any:  # noqa: N807
        if _cls is not cls and kw:
            for name in kw:
                if name in old and not _takes_keyword(_cls, name):
                    _refuse_old(old, (name,), f"{_cls.__name__}()")
        return object.__new__(_cls)

    @functools.wraps(init)
    def __init__(self: Any, *args: Any, **kw: Any) -> None:  # noqa: N807
        if kw:
            _refuse_old(old, kw, f"{type(self).__name__}()")
        init(self, *args, **kw)

    def __setstate__(self: Any, state: Any) -> None:  # noqa: N807
        # (fields, slots) for a derived class that has __slots__
        fields, slots = state if type(state) is tuple else (state, None)
        fields = dict(fields or {})
        for before, after in old.items():
            if before in fields:
                value = fields.pop(before)
                if after in fields and fields[after] != value:
                    raise ValueError(
                        f"Conflicting values for {before!r} and {after!r} "
                        f"in a {cls.__name__} pickle."
                    )
                fields.setdefault(after, value)
        vars(self).update(fields)
        for name, value in (slots or {}).items():
            setattr(self, name, value)

    cls.__new__ = staticmethod(__new__)  # type: ignore[assignment]
    cls.__init__ = __init__  # type: ignore[misc]
    cls.__setstate__ = __setstate__  # type: ignore[attr-defined]
    for name in old:
        setattr(cls, name, _OldField(cls.__name__, name))
    return cls


# The fields a class took by position before one of FIELDS left it:
# "Class" -> (how many it takes by position now, the field that left).
# Those after it are given by name, so no old call changes its meaning.
POSITIONAL: dict[str, tuple[int, str]] = {"Stimulus": (13, "t_end_local")}


class Fields(type):
    """The metaclass of a class that lost a field (FIELDS).

    The class's own __getattr__ answers for an object; this answers for
    the class and for its constructor.
    """

    def __getattr__(cls, name: str) -> NoReturn:
        """Says what became of a removed field asked of the class."""
        here = f"{cls.__name__}.{name}"
        if here in FIELDS:
            raise AttributeError(f"{here} {FIELDS[here]} (see {GUIDE})")
        raise AttributeError(
            f"type object {cls.__name__!r} has no attribute {name!r}",
            name=name,
            obj=cls,
        )

    @property
    def __signature__(cls) -> inspect.Signature:
        """The constructor's own signature, which __call__ below hides."""
        own = inspect.signature(cls.__init__)
        return own.replace(parameters=list(own.parameters.values())[1:])

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        """Refuses a removed field, by name or by its old position."""
        for name in kwargs:
            here = f"{cls.__name__}.{name}"
            if here in FIELDS:
                raise TypeError(f"{here} {FIELDS[here]} (see {GUIDE})")
        most, old = POSITIONAL.get(cls.__name__, (len(args), ""))
        if len(args) > most:
            here = f"{cls.__name__}.{old}"
            raise TypeError(
                f"{cls.__name__}() takes {most} arguments by position, got "
                f"{len(args)}: the {most + 1}th was {old}, and {here} "
                f"{FIELDS[here]} (see {GUIDE}). Give the fields after it "
                "by name"
            )
        return super().__call__(*args, **kwargs)


def kept(owner: object, state: dict[str, Any]) -> None:
    """Sets `state` on owner without its removed fields, as __setstate__.

    So an object that an older msoaxon pickled or copied loads as one of
    today: the field is not there, and asking for it says what became of
    it.
    """
    gone = {
        name
        for cls in type(owner).__mro__
        for name in state
        if f"{cls.__name__}.{name}" in FIELDS
    }
    vars(owner).update({k: v for k, v in state.items() if k not in gone})


# The dict of each msoaxon module that holds quantities, put here by the
# module itself as it is imported (register). batch asks these, and nothing
# else, whether a function is msoaxon's: it reads sys.modules at no time,
# so nothing that another thread or a finalizer imports can disturb it.
NAMESPACES: list[dict[str, Any]] = []


def register(module: str) -> None:
    """Notes the dict of `module` (msoaxon.x) in NAMESPACES, once.

    Called by the module while it is imported, the only time sys.modules
    is read (one lookup, no scan). A reload gives the same dict, and it is
    not added twice: by identity, since == would compare the contents.
    """
    found = sys.modules.get(module)
    if found is None:
        return
    namespace = vars(found)
    if not any(held is namespace for held in NAMESPACES):
        NAMESPACES.append(namespace)


def hook(module: str) -> Callable[[str], NoReturn]:
    """Returns the __getattr__ of `module` (msoaxon.x), which calls attribute.

    Made here, so that the module needs no import of its own for it, and
    `from msoaxon.x import *` gives the names it gave before. It also
    registers the module's dict (register).
    """
    register(module)

    def getattr_hook(name: str) -> NoReturn:
        """Names what replaces a name 2.0.0 removed (msoaxon._removed)."""
        attribute(module, name)

    return getattr_hook
