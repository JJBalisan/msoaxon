"""The model objects of the new API: Multi (mso_axon) and Two (two_cpt).

A model object carries what the old functions take as model, v0, node,
model_kw and mem: one frozen, hashable, picklable value per cell. The new
entry points (somatic.rheobase_current, measure.passive_response, ...)
take one as their first argument. `_resolve` turns it into a _Resolved
cell, the form msoaxon's own functions pass on (_dispatch takes either),
so each new entry point computes what the old function does.
"""

import dataclasses
import decimal
import fractions
import functools
import inspect
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from msoaxon import (
    _cell,
    _checks,
    _common,
    _keywords,
    _watch,
    constants,
    multi,
    two,
)

# what a cell keeps as given: nothing can change it
_FIXED = (
    bool,
    int,
    float,
    np.float64,
    str,
    bytes,
    fractions.Fraction,
    decimal.Decimal,
    type(None),
)


def _is_fixed(value: Any) -> bool:
    """Whether a value's class is one of _FIXED, the class itself."""
    kind = type(value)
    return any(kind is fixed for fixed in _FIXED)


def _kept(name: str, value: Any) -> Any:
    """Returns a cell's setting as a value nothing outside can change.

    A sequence, an array or an iterator is a tuple of its items, at any
    depth, and a 0-d array what it holds. NumPy's other numbers are Python's,
    so that equal cells hold the same digits. Python's numbers (np.float64 is
    one), text and tuples of them (constants.TwoGateH) are returned as they
    are.

    Raises:
        ValueError: For anything else, which could change (a dict, a set, an
            object of a class of your own), and for a masked value.
    """
    if np.ma.is_masked(value):
        raise ValueError(f"{name} has a masked value: {value!r}")
    if hasattr(value, "__array__") and not isinstance(value, np.generic):
        value = np.asarray(value).tolist()
    if isinstance(value, tuple):
        items = [_kept(name, item) for item in value]
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        return value._make(items) if hasattr(value, "_make") else tuple(items)
    if isinstance(value, Iterator | Sequence) and not isinstance(
        value, str | bytes
    ):
        return tuple(_kept(name, item) for item in value)
    if _is_fixed(value):
        return value
    if isinstance(value, np.generic):
        value = value.item()
        if isinstance(value, np.longdouble):  # is its own item
            value = float(value)
    # an enum, or a class that can change: the plain value it holds, whatever
    # its own conversions say (str() of a text enum is its member's name)
    for plain, own in (
        (int, int.__int__),
        (float, float.__float__),
        (str, str.__str__),
    ):
        if isinstance(value, plain) and type(value) is not bool:
            value = own(value)
    if not _is_fixed(value):
        raise ValueError(
            f"{name} must be a number, a string or a sequence of them, which "
            f"a cell can keep unchanged, got {value!r}"
        )
    return value


def _frozen(
    knobs: Mapping[str, Any] | Iterable[tuple[str, Any]] | None,
    allowed: frozenset[str],
    what: str,
    numeric: _checks.Numbers | None = None,
    cell: str = "",
) -> tuple[tuple[str, Any], ...] | None:
    """Returns knobs as sorted (name, value) pairs, checked against allowed.

    Each value is the cell's own (_kept). A value of one of the `numeric`
    names that is not plain (_checks.only_plain) is refused here, as an
    argument of `cell`, and not at the first run, in the builder's name
    (#431).
    """
    if knobs is None:
        return None
    pairs = tuple(sorted(dict(knobs).items()))
    unknown = [k for k, _ in pairs if k not in allowed]
    if unknown:
        valid = sorted(allowed)
        raise ValueError(
            f"unknown {what} keywords: {', '.join(unknown)}. "
            f"{_keywords.describe(unknown[0], valid)}"
        )
    for k, v in pairs:
        if numeric is not None and k in numeric.numeric:
            try:
                _checks.only_plain(
                    k,
                    v,
                    cell,
                    whole=k in numeric.whole,
                    single=k in numeric.single,
                )
            except (TypeError, ValueError) as error:
                _checks.let_handlers_pass()
                _checks.settle(error)
                raise
    try:
        return tuple((k, _kept(k, v)) for k, v in pairs)
    except RecursionError:
        _checks.let_handlers_pass()
        raise ValueError(
            f"a {what} keyword must not contain itself, got "
            f"{', '.join(sorted(k for k, _ in pairs))}"
        ) from None


def _keyword_names(fn: Any, skip: set[str]) -> frozenset[str]:
    return frozenset(inspect.signature(fn).parameters) - skip


_MEMBRANE_KW = _keyword_names(multi.membrane, {"v0", "morph"})
_PARAMS_KW = _keyword_names(
    two.get_params, {"v0", "node", "input_node", "model_type"}
)


# the builders' numbers: a flag among the keywords stays a bool
_MEMBRANE_NUMBERS = _checks.numeric_arguments(multi.membrane)
_PARAMS_NUMBERS = _checks.numeric_arguments(two.get_params)


_V0_LOW, _V0_HIGH = _common.V0_RANGE


@dataclasses.dataclass(frozen=True)
class Multi:
    """The 45-compartment model (multi.mso_axon) and its options.

    Multi.of(obj) makes one from an object of a class of your own.

    Attributes:
        v0: Initial potential [mV], from -150 to 50, and the rest only with
            membrane={"rebalance_rest": True}: without it the membrane's
            leak reversal is v0 but the cell rests near -68 mV whatever v0
            is, so another v0 drifts first, and warns
            (msoaxon.NotAtRestWarning).
        node: The readout compartment, 1-indexed, of the cell's own
            morphology: 1 to 45, to 46 with a hillock, and to the last
            compartment of a Morphology built by hand. A dendrite is no
            node: with dendrites, the last is the one before them.
        model_type: Which channels are active (multi.ACTIVE_GATES).
        morph: multi.LUMPED, with_dendrites(...) or with_axon(...); None
            is LUMPED. Two with the same contents are equal, so the
            cells are too.
        membrane: Keywords of multi.membrane(v0, ...), stored as sorted
            (name, value) pairs, a list or array in them as a tuple; None
            is the default membrane. Settings of a class of your own whose
            `rebalance_rest` changes from one read to the next are not
            supported: the result can then depend on what ran before.
        tol: The BDF's rtol = atol (multi.RTOL), > 0; None is the model's.

    Raises:
        ValueError: When a Multi is made with a node outside that range,
            an unknown model_type or a tol that is not > 0 (#438), beside
            what __post_init__ refuses. A cell of a class of your own is
            checked at its first use, as each cell is at every use;
            Multi.of() checks it at once.
    """

    v0: float = -68.0
    node: int = 3
    model_type: str = "active-full"
    morph: multi.Morphology | None = None
    membrane: Any = None
    tol: float = multi.RTOL

    of = _checks.of

    def __post_init__(self) -> None:
        """Keeps the settings as the cell's own, and checks v0 and morph.

        Raises:
            ValueError: For a v0 that is not finite or outside
                _common.V0_RANGE, a node that is not a whole number, or
                an unknown membrane keyword.
            TypeError: For True or False as v0, node or tol, or a morph
                that is no multi.Morphology (#431).
        """
        # floats and an int, v0 in its range: what nearly every cell is. None
        # is a bool then, and v0 needs no further look (a cell is made in
        # about a microsecond, so this is one test and no call)
        if type(self) is not Multi:
            # a cell of a class of the caller's: as in 1.x
            mem = _frozen(self.membrane, _MEMBRANE_KW, "multi.membrane")
            object.__setattr__(self, "membrane", mem)
            object.__setattr__(self, "v0", _checks.scalar(self.v0))
            object.__setattr__(self, "tol", _checks.scalar(self.tol))
            node = _checks.whole_1x("node", self.node)
            object.__setattr__(self, "node", node)
            return
        v0 = self.v0
        usual = (
            type(v0) is float
            and type(self.node) is int
            and type(self.tol) is float
            and _V0_LOW <= v0 <= _V0_HIGH
        )
        if not usual:
            _checks.plain_fields(self)
        if self.morph is not None and not isinstance(
            self.morph, multi.Morphology
        ):
            raise TypeError(
                "morph must be a morphology: multi.LUMPED, or one made by "
                "multi.with_dendrites() or multi.with_axon(); None is "
                f"multi.LUMPED. Got {self.morph!r}"
            )
        mem = _frozen(
            self.membrane,
            _MEMBRANE_KW,
            "multi.membrane",
            _MEMBRANE_NUMBERS,
            "Multi",
        )
        object.__setattr__(self, "membrane", mem)
        object.__setattr__(self, "v0", _checks.scalar(self.v0))
        object.__setattr__(self, "tol", _checks.scalar(self.tol))
        object.__setattr__(
            self, "node", _checks.whole("node", self.node, "Multi")
        )
        if not usual:
            _common.check_v0(self.v0, "Multi")


@dataclasses.dataclass(frozen=True)
class Two:
    """The two-compartment model (two.two_cpt) and its options.

    Two.of(obj) makes one from an object of a class of your own.

    Attributes:
        v0: Rest and initial potential [mV], from -150 to 50. Not every
            value in that range runs: far below rest a gate is shut, and
            get_params then says which (at -150 mV, the KHT gate).
        node: The axon compartment whose coupling constants and channel
            fractions set the second compartment (see two.two_cpt), 2 to
            45. Only 3 and 5 are calibrated: TwoCpt.m gives them their own
            axonal Na conductance (gNa2), and every other node 140 nS. A
            Two at another node whose model_type has axonal Na
            ('active-full' and 'Active-sodium') is refused where it is
            used, unless params gives gNa2; coincidence.calibrated_gna2
            finds a value (#438). The other types do not use gNa2, and
            run at any node without it.
        model_type: Which channels are active, as text. The check for
            gNa2 expects text: an object whose own == changes its answer
            from one comparison to the next can pass it without a gNa2,
            and then runs with 140 nS.
        params: two.get_params keywords (r1, tau_est, gC, couple12,
            gNa2, ...), stored as sorted (name, value) pairs, a list or
            array in them as a tuple.
        tol: The BDF's rtol = atol (two.RTOL), > 0; None is the model's.

    Raises:
        ValueError: When a Two is made with a node outside that range, an
            unknown model_type or a tol that is not > 0 (#438), beside
            what __post_init__ refuses. A cell of a class of your own is
            checked at its first use, as each cell is at every use;
            Two.of() checks it at once.
    """

    v0: float = -68.0
    node: int = 3
    model_type: str = "active-full"
    params: Any = None
    tol: float = two.RTOL

    of = _checks.of

    def __post_init__(self) -> None:
        """Keeps the settings as the cell's own, and checks v0.

        Raises:
            ValueError: For a v0 that is not finite or outside
                _common.V0_RANGE, a node that is not a whole number, or
                an unknown get_params keyword.
            TypeError: For True or False as v0, node or tol (#431).
        """
        # floats and an int, v0 in its range: what nearly every cell is. None
        # is a bool then, and v0 needs no further look (a cell is made in
        # about a microsecond, so this is one test and no call)
        if type(self) is not Two:
            # a cell of a class of the caller's: as in 1.x
            params = _frozen(self.params, _PARAMS_KW, "two.get_params")
            object.__setattr__(self, "params", params)
            object.__setattr__(self, "v0", _checks.scalar(self.v0))
            object.__setattr__(self, "tol", _checks.scalar(self.tol))
            node = _checks.whole_1x("node", self.node)
            object.__setattr__(self, "node", node)
            return
        v0 = self.v0
        usual = (
            type(v0) is float
            and type(self.node) is int
            and type(self.tol) is float
            and _V0_LOW <= v0 <= _V0_HIGH
        )
        if not usual:
            _checks.plain_fields(self)
        params = _frozen(
            self.params, _PARAMS_KW, "two.get_params", _PARAMS_NUMBERS, "Two"
        )
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "v0", _checks.scalar(self.v0))
        object.__setattr__(self, "tol", _checks.scalar(self.tol))
        object.__setattr__(
            self, "node", _checks.whole("node", self.node, "Two")
        )
        if not usual:
            _common.check_v0(self.v0, "Two")


# the model types of both models by hash: what nearly every new cell is
# asked (_runnable). A Two has one more, TwoCpt.m's own 'Active-sodium'
_MODEL_TYPES = frozenset(multi.ACTIVE_GATES)


def _last_node(shape: Any) -> int | None:
    """Returns the last node of a Multi with this morphology, if known.

    That of the cell's own morphology (multi._last_node): 45 for the
    default chain, one more with a hillock, the number of compartments
    of one built by hand, and the one before the first dendrite. It is
    read of a Morphology itself whose `n` is an int, a whole float or a
    whole number of NumPy's own (a scalar or an array of no dimensions)
    and whose dendrites are arrays of whole numbers, so that nothing of
    a caller's is asked.
    None for any other: the use reads it, once, and checks the node then.
    """
    if shape is None:
        return constants.N_CPT
    if type(shape) is not multi.Morphology:
        return None
    n, dendrites = shape.n, (shape.lateral, shape.medial)  # each read once
    if type(n) is np.ndarray and n.ndim == 0 and n.dtype.kind in "iuf":
        n = n[()]  # NumPy's own scalar
    if _checks.is_numpy_integer(type(n)):
        n = int(n)  # a count that NumPy made, as np.sum gives it
    elif (
        type(n) is not int
        and n is not None
        and id(type(n)) in _checks._PLAIN_IDS
    ):  # a float: a Morphology takes a whole one, any other is the use's
        n = int(n) if math.isfinite(n) and n == int(n) else None
    if type(n) is not int:
        return None
    for dendrite in dendrites:
        if dendrite is not None and not (
            type(dendrite) is np.ndarray and dendrite.dtype.kind in "iu"
        ):
            return None
    return multi._last_node(n, *dendrites)


def _runnable(cell: Any) -> None:
    """Refuses a new Multi or Two that no run takes (#438).

    A node out of the model's range, an unknown model_type and a tol that
    is not one finite number > 0, each as the first run would refuse
    it, here where the cell is written. For a cell of the class itself,
    once, as it is made (_names_keywords): the check at each use is the
    models' own, as it was (_own_cell does not come here), so a cell
    that was changed behind the dataclass's back, or came out of a
    pickle, is refused at its use.

    Nothing of a caller's is asked. The fields are the cell's own, plain
    by __post_init__. A model_type that is neither text, bytes, a bool
    nor a plain number is left to the use, which compares it as it always did. A
    Multi's last node is that of its own morphology (_last_node, #606):
    a cell with no morphology has the default chain's 45. A morphology
    of a class of the caller's is not read before the use, which then
    checks the node.

    Raises:
        ValueError: For one of the three.
    """
    node, mode, tol = cell.node, cell.model_type, cell.tol
    # a Two's node is one of the default chain's, whose coupling it takes
    top = _last_node(cell.morph) if type(cell) is Multi else constants.N_CPT
    if (
        type(mode) is str
        and mode in _MODEL_TYPES
        and top is not None
        and 2 <= node <= top
        and (tol is None or (type(tol) is float and 0 < tol < math.inf))
    ):  # what nearly every cell is: a cell is made in about a microsecond
        return
    where = type(cell).__name__
    low = 1 if where == "Multi" else 2
    if top is not None and not low <= node <= top:
        raise ValueError(
            f"node must be {low}..{top} (1-indexed), got {node}"
            f"{_checks._of('node', where)}"
        )
    plain = id(type(mode)) in _checks._PLAIN_IDS or any(
        type(mode) is own for own in (str, bool, np.bool_, bytes)
    )
    if plain and mode not in _common.MODEL_TYPES:
        listed = _common.MULTI_MODEL_TYPES if low == 1 else _common.MODEL_TYPES
        raise ValueError(
            f"unknown model type {mode!r}; expected one of "
            f"{listed}{_checks._of('model_type', where)}"
        )
    if low == 1 and type(mode) is str and mode not in multi.ACTIVE_GATES:
        # a Two's own spelling, which mso_axon refuses in these words
        raise ValueError(
            f"unknown model type {mode!r}; did you mean 'active-sodium'?"
            f"{_checks._of('model_type', where)}"
        )
    if isinstance(tol, list | tuple | np.ndarray):  # plain_fields let it by
        raise ValueError(
            f"tol must be one number, got {tol!r}{_checks._of('tol', where)}"
        )
    if tol is not None and not tol > 0:
        raise ValueError(
            f"tol must be > 0, got {tol!r}{_checks._of('tol', where)}"
        )
    if tol is not None and not math.isfinite(tol):
        raise ValueError(
            f"tol must be finite, got {tol!r}{_checks._of('tol', where)}"
        )


def _names_keywords(cls: type) -> None:
    """Makes the cell class say which keywords it takes when given another.

    And refuse, made, what no run takes (_runnable): a cell of the class
    itself only, one of a class of the caller's is made as in 1.x.
    """
    init = cls.__init__

    @functools.wraps(init)
    def named(self: Any, *args: Any, **kwargs: Any) -> None:
        try:
            init(self, *args, **kwargs)
        except TypeError as error:
            _checks.let_handlers_pass()
            better = _keywords.explain(error, init, skip=("self",))
            if better is None:
                raise
            raise better from None
        if type(self) is cls:
            _runnable(self)

    cls.__init__ = named  # type: ignore[misc]


_names_keywords(Multi)
_names_keywords(Two)

Cell = Multi | Two | _cell.Cell


@_checks.own
class _Resolved(NamedTuple):
    """A cell as the runs take it: its membrane built, its options keywords.

    What _resolve gives for a Multi or a Two, and what msoaxon's own
    functions hand on to _dispatch, which takes a cell in either form.
    Built once per call of a new entry point, so the membrane is looked
    up, and an unstable rest warned of, once and not on every run.

    Attributes:
        model: "multi" (mso_axon) or "two" (two_cpt).
        v0: Rest and initial potential [mV].
        node: The compared compartment, 1-indexed.
        kw: The run keywords: model_type and tol, for "multi" morph and
            mem (the membrane built at v0) when given, for "two" the
            params. It is the model_kw of the caches' keys, as before.
    """

    model: str
    v0: float
    node: int
    kw: dict[str, Any]


AnyCell = Cell | _Resolved


class _Kind:
    """What a run asks of a kind of cell, in place of its class (#619).

    One object per kind, in _KINDS under its name, which is a _Resolved's
    `model`. Private, and not for users to add to. The prepared run
    itself (the compiled model for a stimulus, the start state and the
    cache key) is the work of `run`, which hands it as a
    _common.Prepared to _common.run_prepared.

    Attributes:
        name: The kind's name: "multi" or "two".
        cls: The public class of its cells. Its __post_init__ checks a
            cell's fields, and is run again at each use (_own_cell).
        run: The model's function, with mso_axon's first ten arguments:
            (stim, start, stop, amp, node, model_type, t_end, v0,
            input_node, syn, **keywords). A Multi's and a Two's are
            looked up in their modules at each use, as rest_warning is:
            one who replaces multi.mso_axon or two.two_cpt is heard.
        bundles: Whether its runs take a Membrane and a Morphology (mem=,
            morph= and the cell's own `morph`), which a run captures and
            reads once (#487).
        column: The state column of the compared compartment, where the
            node does not set it; None: node - 1.
        rest_warning: (v0, node, input_node, keywords), which issues the
            warning about the rest that a run would; None: the cell was
            warned of when it was resolved.
        silent_events: Whether a search's probe at zero runs with the
            protocol's events at no conductance (_dispatch.Stretch).
        typed: Whether its cells have a model_type. False: a run's
            model_type is refused as a keyword that no such cell has.
        from_start: What a spike criterion in mV is measured from (#621).
            False: the soma's voltage at that time, the papers' rule of
            Multi and Two. True: the voltage that the compared
            compartment has at the start of the run, so a cell read at
            its soma has a spike test too. That is the voltage at
            t = 0, not the one just before the input: a cell that drifts
            above the criterion with no input stops a run with
            stop_on_spike there, and a search refuses it
            (_bisect.check_drift). A protocol of one run watches from
            the start of its input, as for a Multi: a crossing before
            it is in the peak and not in spiked (#280). Its run says so
            as well (_common.Prepared.from_start).
        height_mv: The criterion [mV] of a protocol that was given
            none (_height); None: the papers' 10 mV, _common.FACTOR.
        lacks: What a protocol needs and the kind's cells cannot do
            (#620): the ability (_SPIKE_TEST, _AXON, _SECOND_SITE,
            _GNA2, _PARTS) with the reason in words, which the protocol
            raises
            before any run (lack).
    """

    name: str
    cls: type
    run: Callable[..., Any]
    bundles = False
    column: int | None = None
    rest_warning: Callable[..., None] | None = None
    silent_events = False
    typed = True
    from_start = False
    height_mv: float | None = None
    lacks: Mapping[str, str] = {}

    def of(self, kw: Mapping[str, Any]) -> "_Kind":
        """The kind of a resolved cell whose `model` is this kind's name.

        Itself, but for a name that two kinds share: a msoaxon.Cell runs
        as a general cell, and batch's `model` column says "general".
        `kw` is the resolved cell's, or a run's keywords, which hold it.
        """
        del kw
        return self

    def rest_advice(self, cell: Any) -> str | None:
        """What to give `cell` so that it starts at rest, after "give".

        None: a Multi's own advice, _bisect.REST_HINT, stands
        (_dispatch.named).
        """
        del cell
        return None

    def lack(self, ability: str, fn: str = "", cell: Any = None) -> str | None:
        """Returns why the kind's cells lack an ability, or None if not.

        The reason may name the protocol that asks ({fn}) and the cell
        as the caller gave it ({cell!r}).
        """
        reason = self.lacks.get(ability)
        return None if reason is None else reason.format(fn=fn, cell=cell)

    def site(self, node: int) -> int:
        """Returns the compartment that an input at `node` enters."""
        return node

    def rests(self, v0: float, kw: Mapping[str, Any]) -> bool:  # noqa: ARG002
        """Whether a run of the cell starts at rest, so stays at v0.

        False where the kind does not say: the voltage just before an
        input is then read from the run, which is right for every cell.
        """
        return False

    def described(
        self,
        cell: Any,  # noqa: ARG002
        kw: dict[str, Any],
    ) -> tuple[list[str], dict[str, Any]]:
        """Returns what _dispatch.describe shows after v0 and node.

        Args:
            cell: The cell as given, or its _Resolved.
            kw: The resolved cell's keywords, a copy to take from.

        Returns:
            The cell's further fields as "name=value", and the keywords
            to show after the cell. Where the kind does not say: none of
            the first, and every keyword.
        """
        return [], kw

    def event_nodes(self, given: Callable[[], Mapping[str, Any]]) -> int:
        """Returns the largest node that an event of a cell may name.

        Args:
            given: Returns the resolved cell's keywords, with a run's
                own: a kind whose cells all have one number asks nothing.
        """
        raise NotImplementedError

    def owned(self, cell: Any) -> tuple[tuple[str, ...], dict[str, str]]:  # noqa: ARG002
        """Returns what a cell of the kind's own class sets itself.

        For msoaxon.run, which refuses such a keyword by name
        (_dispatch._cells_own): v0 and node are every cell's, tol and
        model_type a cell's of the class itself.

        Returns:
            The names that the cell holds among its run's keywords (a
            Two's params), and for each further keyword that is the
            cell's, where the cell sets it, as code.
        """
        return (), {}

    def resolve(
        self,
        cell: Any,
        mem: multi.Membrane | None,
        seen: dict[int, list[Any]],
        uncalibrated: bool,
    ) -> _Resolved:
        """Returns the cell that _own_cell gave as a _Resolved (_resolve)."""
        raise NotImplementedError

    def keywords(
        self, mem: Any, morph: Any, input_node2: Any, input_scaling: Any
    ) -> dict[str, Any]:
        """Returns those of a run's four that `run` takes, as keywords.

        Each kind says so itself: none is dropped without a word.

        Raises:
            ValueError: For one that was given and is not the kind's.
        """
        raise NotImplementedError


# what a public function takes for the run itself and hands on among the
# cell's keywords (_enter): a message shows them as the call's
_RUN_OPTIONS = ("max_step",)

# what a protocol can need of a kind (_Kind.lacks)
_SPIKE_TEST = "spike test"  # a compartment to compare with the soma
_AXON = "axon"  # an axon of several compartments, in a Morphology
_SECOND_SITE = "second site"  # a second site of the plain pair
_GNA2 = "gNa2"  # an axonal sodium conductance to calibrate
_PARTS = "parts"  # fields that batch_part can save in a file


def _differing(
    fields: dict[str, Any], kw: dict[str, Any], name: str
) -> list[str]:
    """Pops name from kw: ["name=value"] if it is not the class's default."""
    value = kw.pop(name, fields[name])
    return [] if value == fields[name] else [f"{name}={_code(value)}"]


def _own_kind(cell: Any) -> _Kind | None:
    """Returns the kind whose class the cell's class is, itself, or None."""
    for kind in _KINDS.values():
        if type(cell) is kind.cls:
            return kind
    return None


def _class_kind(cell: Any) -> _Kind | None:
    """Returns the kind of a cell of a kind's class or of one derived, or None.

    A class derived from the classes of two kinds is not supported.
    """
    for kind in _KINDS.values():
        if isinstance(cell, kind.cls):
            return kind
    return None


def _a_kind(cell: Any) -> _Kind | None:
    """As _class_kind, read from the class of the cell alone (is_a)."""
    for kind in _KINDS.values():
        if _checks.is_a(cell, kind.cls):
            return kind
    return None


def _named(model: Any) -> _Kind | None:
    """Returns the kind of that name, or None: also for what is no name."""
    return _KINDS.get(model) if isinstance(model, str) else None


def _by_name(model: Any) -> _Kind:
    """Returns the kind of that name.

    Raises:
        ValueError: For a model that is no kind's name.
    """
    kind = _named(model)
    if kind is None:
        raise ValueError(f'model must be "multi" or "two", got {model!r}')
    return kind


NO_CELL = "cell must be a Multi, a Two or a Cell"  # for what is none


def _of(cell: AnyCell) -> _Kind:
    """Returns the kind of a cell in either form, building nothing.

    Raises:
        TypeError: If cell is neither a Multi, a Two nor a _Resolved.
        ValueError: For a _Resolved of a model that is no kind's name.
    """
    if isinstance(cell, _Resolved):
        return _by_name(cell.model).of(cell.kw)
    kind = _class_kind(cell)
    if kind is None:
        raise TypeError(f"{NO_CELL}, got {cell!r}")
    return kind


def _height(cell: AnyCell, criterion: Any) -> Any:
    """Returns the criterion of a call, the kind's own if it gave none.

    A criterion that is _common.FACTOR itself is the default of a
    protocol: no caller's 10.0 is that object. Every protocol asks here.
    What comes back is never that object: a Multi's and a Two's height
    is the plain float 10.0, which means 10 mV to a Cell too.
    """
    if criterion is not _common.FACTOR:
        return criterion
    own = _of(cell).height_mv
    return float(criterion) if own is None else own


class _ConstantChangedError(Exception):
    """A module constant changed while _membrane built: keep nothing."""


def _exact(value: Any, deep: int = 3) -> bool:
    """Returns whether a setting's value is of an exact plain kind.

    A float, an int, None or one of NumPy's real numbers (_checks.PLAIN),
    text, or a tuple of these: a tuple itself or one of msoaxon's own
    named tuples (constants.TwoGateH), three deep at most. Each by the
    class itself (type() and id()): nothing of the value is called, and
    only what is one of those tuples is iterated.
    """
    kind = type(value)
    if id(kind) in _checks._PLAIN_IDS or kind is str:
        return True
    if not deep or not (kind is tuple or id(kind) in _checks._OWN_IDS):
        return False
    if not issubclass(kind, tuple):  # msoaxon's own float (DefaultTEnd)
        return False
    return all(_exact(inner, deep - 1) for inner in value)


def _kept_for(v0: Any, knobs: Any) -> bool:
    """Returns whether the kept membranes may be asked for these settings.

    Only if v0 and every name and value of the settings are of an exact
    plain kind (_exact; a flag for rebalance_rest). _membrane's key takes
    1 for True, for a Fraction(1) and for whatever says that it equals 1
    and has its hash, so a setting that multi.membrane() refuses found
    the membrane kept for a plain cell (#519). What is not exact is not
    looked up and not kept: it is built as with nothing kept.
    """
    if id(type(v0)) not in _checks._PLAIN_IDS or type(knobs) is not tuple:
        return False
    for pair in knobs:
        if type(pair) is not tuple or len(pair) != 2:
            return False
        name, value = pair
        if type(name) is not str:
            return False
        if not _exact(value) and not (
            name == "rebalance_rest"
            and (type(value) is bool or type(value) is np.bool_)
        ):
            return False
    return True


@functools.lru_cache(maxsize=32)
def _membrane(
    _kind: int,
    v0: float,
    morph: multi.Morphology | None,
    knobs: tuple[tuple[str, Any], ...],
    _contents: tuple[Any, ...],
    constants: tuple[Any, ...],
) -> multi.Membrane:
    """Returns the membrane, built silently.

    _resolve judges its rest, with the run's channels, and warns on every
    use of the cell, also when the membrane comes from the cache (#317).
    `_kind` is id() of morph's class, first in the key: a Morphology
    itself is msoaxon's own checked copy here, which the membrane then
    holds, and it is never compared with an object of a class of the
    caller's, whose == would be handed it. Nor is a membrane that holds
    a caller's object, which the caller can change, given for a
    Morphology itself. The id is a plain int, and not the class, which
    a metaclass can give a == and a hash of its own: no code of the
    caller's decides whether two keys are of the same class. It is the
    class's own while the key holds the morphology (#487).
    `_contents` is morph's (multi._contents): a subclass's own == may go by
    less (#322). `constants` is _watch.key(), read once by the caller, so
    that a membrane is never reused under other constants (#321): an entry
    under constants since changed is right should they come back.
    _resolve asks this only for settings of exact plain kinds (_kept_for);
    for any other it calls the function itself (__wrapped__), after
    hashing the arguments as this cache does (#519).

    Raises:
        _ConstantChangedError: If they are no longer those, as lru_cache keeps
            no result then.
    """
    mem = multi._silent_membrane(v0, morph=morph, **dict(knobs))
    if _watch.key() != constants:
        raise _ConstantChangedError
    return mem


def _built(*key: Any) -> multi.Membrane:
    """Returns _membrane's result with nothing kept and nothing looked up.

    What that cache does when it holds nothing: it hashes its arguments,
    then builds. For settings that are not of exact plain kinds
    (_kept_for), which so end as they do in a first call (#519).
    """
    hash(key)
    return _membrane.__wrapped__(*key)


def _captured(cell: Any, seen: dict[int, list[Any]], *first: Any) -> Any:
    """Returns the cell that a function computes with, captured first.

    A Multi or a Two itself as msoaxon's own copy of its fields as they
    are now (_checks.own_copy), and a Multi's Morphology itself taken
    into `seen` (multi._take): before the settings, a keyword or any
    labels are looked at. Their names and values can be objects of the
    caller's, whose code runs when they are hashed, compared or read,
    and finds nothing of the cell left to change. `first` are a run's
    own `mem=` and `morph=`, taken before the cell's morphology, in the
    order in which _dispatch._run checks them. Nothing is checked here
    and nothing is raised: an object that cannot be read (a field of it
    deleted) is left to the function, which says so where it always
    did. A cell of a class of the caller's is returned as it is.
    """
    kind = _own_kind(cell)
    if kind is not None:
        cell = _checks.own_copy(cell)
    held = kind is not None and kind.bundles
    for bundle in (*first, cell.__dict__.get("morph") if held else None):
        try:
            multi._take(bundle, seen)
        except AttributeError:
            _checks.let_handlers_pass()
    return cell


def _handed(kw: dict[str, Any], executor: Any) -> dict[str, Any]:
    """Returns a resolved cell's keywords for the tasks of `executor`.

    A call in place and a pool of msoaxon's own (None) get them as they
    are. An executor of the caller's is another matter: its map is
    handed the tasks before anything is pickled, and can keep and
    change what they hold. So the membrane, which msoaxon keeps between
    calls (_membrane), and the morphology go to it as new objects of
    this call (multi._handed), which its tasks read and check as their
    own. Nothing that a later run computes with leaves msoaxon this
    way, and nothing else in the keywords is looked at.
    """
    if executor is None:
        return kw
    made: dict[int, Any] = {}
    return {
        name: multi._handed(value, made) if name in ("mem", "morph") else value
        for name, value in kw.items()
    }


def _own_cell(cell: Any, seen: dict[int, list[Any]], taken: bool) -> Any:
    """Returns the cell that _resolve reads.

    A Multi or a Two itself is frozen and was checked when it was made.
    It is read here once, into msoaxon's own copy with its morphology
    (_captured), the copy is checked as a new cell is, and _resolve
    reads the copy: a field that was changed all the same is refused as
    it is now, before anything is done with it. A cell of a class of
    the caller's is returned as it is, and read as in 1.x. With `taken`
    the cell is that copy already (_dispatch._run makes it before
    anything else).
    """
    kind = _own_kind(cell)
    if kind is None:
        return cell
    if not taken:
        cell = _captured(cell, seen)
    # every field as it is now, by the checks of a new cell: before the
    # cache of membranes is asked, whose key hashes v0, morph and the
    # settings, and takes 1 for True and for whatever says it equals 1
    type(cell).__post_init__(cell)
    if kind.bundles:  # its morphology: read once, checked (#487)
        cell.__dict__["morph"] = multi._read_once(cell.__dict__["morph"], seen)
    return cell


def _check_calibrated(cell: _Resolved) -> _Resolved:
    """Returns a resolved Two, refused if it has an uncalibrated axonal Na.

    TwoCpt.m calibrated gNa2 for nodes 3 and 5, and gives every other
    node 140 nS, which ran without a word (#438). At its use and not
    where the cell is made, since coincidence.calibrated_gna2, which
    finds the value to give, takes the cell that has none. A gNa2 of None
    is none given. A model_type without axonal Na does not use the value,
    so its cell passes as it is: nothing is filled in, and
    two.get_params gives it 0 nS. The type is compared as two._channels
    compares it, with the same names. Both expect text: an object whose own
    == changes its answer between the two is not supported (#563).
    Asked of what _resolve read, so no field of the cell is read for it;
    a node or a model_type that no run takes is left to the model's own
    check.

    Raises:
        ValueError: For another node than 3 and 5, a model_type with
            axonal Na and no gNa2.
    """
    node = cell.node
    if (
        node is None
        or id(type(node)) not in _checks._PLAIN_IDS
        or not 2 <= node <= constants.N_CPT
        or node in (3, 5)
        or cell.kw.get("gNa2") is not None
        or cell.kw["model_type"] not in _common.TWO_NA_MODEL_TYPES
    ):
        return cell
    raise ValueError(
        f"a Two at node {node} has no calibrated axonal Na conductance: "
        "TwoCpt.m gives one for nodes 3 and 5 only, and 140 nS, "
        'uncalibrated, to every other. Give it as params={"gNa2": ...} '
        "[nS]; coincidence.calibrated_gna2(cell, target) finds the one at "
        "which this cell's pair threshold is `target`"
    )


def _resolve(
    cell: AnyCell,
    mem: multi.Membrane | None = None,
    seen: dict[int, list[Any]] | None = None,
    taken: bool = False,
    uncalibrated: bool = False,
) -> _Resolved:
    """Returns cell as a _Resolved: (model, v0, node, kw).

    mem is the membrane a run of a Multi was given with `mem=`: the rest
    warning is then about that one, not the cell's default (#446). seen
    are the copies of the run that asks (multi._read_once), which the
    cell's morphology and membrane join; without it they are read anew,
    whatever call this one is in the middle of (#487). taken: _own_cell.
    uncalibrated: a Two need not have its gNa2 (_check_calibrated); only
    coincidence.calibrated_gna2, which searches it, says so.

    kw holds model_type and tol, and for Multi morph and mem (the
    membrane built at v0), for Two the params. A _Resolved comes back
    as it is.

    Raises:
        TypeError: If cell is neither a Multi, a Two nor a _Resolved.
        ValueError: For a Two whose axonal Na is not calibrated.

    Warns:
        UnstableRestWarning: If a Multi's rebalanced rest is unstable with
            its model_type's channels, at the first caller outside
            msoaxon. A Two's runs warn themselves.
        NotAtRestWarning: If a Multi's v0 is not -68 mV and its membrane
            has no rebalance_rest, likewise (from a pool worker's task, once
            in the parent).
    """
    if isinstance(cell, _Resolved):
        return cell
    kind = _class_kind(cell)
    if kind is None:
        raise TypeError(f"{NO_CELL}, got {cell!r}")
    seen = {} if seen is None else seen
    return kind.resolve(_own_cell(cell, seen, taken), mem, seen, uncalibrated)


class _MultiKind(_Kind):
    """The 45-compartment model as a kind of cell."""

    name = "multi"
    cls = Multi
    bundles = True
    silent_events = True
    lacks = {_GNA2: "{fn} needs a Two, got {cell!r}"}

    def rests(self, v0: float, kw: Mapping[str, Any]) -> bool:
        """At -68 mV or with rebalance_rest (multi.starts_at_rest)."""
        return multi.starts_at_rest(v0, kw.get("mem"))

    def described(
        self, cell: Any, kw: dict[str, Any]
    ) -> tuple[list[str], dict[str, Any]]:
        """A Multi's fields as given; a resolved cell's as not at default."""
        fields = {f.name: f.default for f in dataclasses.fields(Multi)}
        parts = _differing(fields, kw, "model_type")
        morph, mem = kw.pop("morph", None), kw.pop("mem", None)
        if isinstance(cell, Multi):
            morph = cell.morph
        if morph is not None:
            parts.append(f"morph={_code(morph)}")
        if isinstance(cell, Multi):  # as the user gave it
            if cell.membrane is not None:
                parts.append(f"membrane={_code(dict(cell.membrane))}")
        elif mem is not None:  # a resolved cell: what is not at its default
            knobs = {k: v for k, v in mem.settings if k not in ("v0", "morph")}
            if knobs:
                parts.append(f"membrane={_code(knobs)}")
        parts += _differing(fields, kw, "tol")
        return parts, kw

    @property
    def run(self) -> Callable[..., Any]:  # type: ignore[override]
        """multi.mso_axon, as it is now."""
        return multi.mso_axon

    def event_nodes(self, given: Callable[[], Mapping[str, Any]]) -> int:
        """The compartments of the morphology that the run uses."""
        kw = given()
        morph = multi._read_once(
            kw.get("morph")
            or getattr(multi._read_once(kw.get("mem")), "morph", multi.LUMPED)
        )
        return morph.n

    def owned(self, cell: Any) -> tuple[tuple[str, ...], dict[str, str]]:
        """A morphology and a membrane, where the cell has them."""
        own = {}
        if cell.morph is not None:
            own["morph"] = "Multi(morph=...)"
        if cell.membrane is not None:
            own["mem"] = "Multi(membrane={...})"
        return (), own

    def keywords(
        self, mem: Any, morph: Any, input_node2: Any, input_scaling: Any
    ) -> dict[str, Any]:
        """mso_axon takes the four."""
        return {
            "mem": mem,
            "morph": morph,
            "input_node2": input_node2,
            "input_scaling": input_scaling,
        }

    def resolve(
        self,
        cell: Any,
        mem: multi.Membrane | None,
        seen: dict[int, list[Any]],
        uncalibrated: bool,  # noqa: ARG002  (a Two's)
    ) -> _Resolved:
        """The cell with its membrane built, and warned of its rest."""
        kw: dict[str, Any] = {"model_type": cell.model_type, "tol": cell.tol}
        if cell.morph is not None:
            kw["morph"] = cell.morph
        if cell.membrane is not None:
            # a Morphology itself as msoaxon's copy of this call, also
            # where the cell is of a class of the caller's: what is
            # kept holds no object of that class that the caller has
            given = (
                cell.v0,
                multi._read_once(cell.morph, seen),
                cell.membrane,
            )
            # before the cache: its key takes 1 for True (#446)
            _checks.check_flags(
                rebalance_rest=dict(cell.membrane).get("rebalance_rest", False)
            )
            contents = multi._contents(
                multi._read_once(cell.morph or multi.LUMPED, seen)
            )
            try:
                kept = _kept_for(given[0], given[2])
                build = _membrane if kept else _built
                kw["mem"] = build(
                    id(type(given[1])), *given, contents, _watch.key()
                )
            except _ConstantChangedError:  # built again, and not kept
                _checks.let_handlers_pass()
                kw["mem"] = multi._silent_membrane(
                    given[0], morph=given[1], **dict(given[2])
                )
            # the run's channels: the others' gates stay at rest (A23)
            gates = multi.ACTIVE_GATES.get(cell.model_type, multi.ALL_GATES)
            unstable = multi._unstable_rest(
                multi._read_once(kw["mem"], seen),
                tuple(bool(g) for g in gates),
            )
            if unstable is not None:
                _common.warn_outside(unstable, _common.UnstableRestWarning)
            if cell.morph is not None:  # the one it was built for
                kw["morph"] = kw["mem"].morph
        if mem is not None and cell.membrane is None:
            # the run's own membrane decides, and is the one to rebuild
            if not multi.starts_at_rest(cell.v0, mem):
                multi._warn_not_at_rest(cell.v0, mem, mem.morph)
        elif not multi.starts_at_rest(
            cell.v0, multi._read_once(kw.get("mem"), seen)
        ):
            _common.warn_deferred(
                _common.not_at_rest(
                    float(cell.v0),
                    _rebalanced(cell),
                    multi.moves_klt(multi._read_once(kw.get("mem"), seen)),
                ),
                _common.NotAtRestWarning,
            )
        return _Resolved("multi", cell.v0, cell.node, kw)


class _TwoKind(_Kind):
    """The two-compartment model as a kind of cell."""

    name = "two"
    cls = Two
    column = 1  # the axon compartment, whatever the node
    lacks = {
        _AXON: "{fn} needs a Multi, got {cell!r}",
        _SECOND_SITE: "input_node2 only apply to the multi-compartment model",
    }

    def site(self, node: int) -> int:
        """1 is the soma, any other the one axon compartment."""
        return node if node == 1 else 2

    def rests(self, v0: float, kw: Mapping[str, Any]) -> bool:  # noqa: ARG002
        """Every Two starts at rest (two.initial_state)."""
        return True

    def described(
        self, cell: Any, kw: dict[str, Any]
    ) -> tuple[list[str], dict[str, Any]]:
        """A Two's params as given; a run's own keywords after the cell."""
        run = {k: kw.pop(k) for k in _RUN_OPTIONS if k in kw}
        fields = {f.name: f.default for f in dataclasses.fields(Two)}
        parts = _differing(fields, kw, "model_type")
        tol = _differing(fields, kw, "tol")
        if isinstance(cell, Two):  # as the user gave it
            if cell.params is not None:
                parts.append(f"params={_code(dict(cell.params))}")
        elif kw:
            parts.append(f"params={_code(kw)}")
        return parts + tol, run

    @property
    def run(self) -> Callable[..., Any]:  # type: ignore[override]
        """two.two_cpt, as it is now."""
        return two.two_cpt

    @property
    def rest_warning(self) -> Callable[..., None]:  # type: ignore[override]
        """two.warn_rest, as it is now."""
        return two.warn_rest

    def event_nodes(self, given: Callable[[], Mapping[str, Any]]) -> int:  # noqa: ARG002
        """1 is the soma, any other to 45 the axon compartment (two_cpt)."""
        return two.C.N_CPT

    def owned(self, cell: Any) -> tuple[tuple[str, ...], dict[str, str]]:
        """Its params, which are keywords of its run."""
        held = tuple(dict(cell.params or ()))
        return held, {name: f"Two(params={{{name!r}: ...}})" for name in held}

    def keywords(
        self, mem: Any, morph: Any, input_node2: Any, input_scaling: Any
    ) -> dict[str, Any]:
        """two_cpt takes none of the four, and a run says so."""
        given = [
            k
            for k, v in (
                ("mem", mem),
                ("morph", morph),
                ("input_node2", input_node2),
            )
            if v is not None
        ]
        if given:
            raise _checks.fault(
                ValueError,
                f"{', '.join(given)} only apply to the multi-compartment model",
                given[0],
            )
        if _common.whole_input(input_scaling):
            option = _common.INPUT_SCALING
            raise _checks.fault(
                ValueError,
                f"{option}={input_scaling!r} applies to a Multi only: a Two "
                f"does not scale its inputs by compartment area. Leave "
                f"{option} out",
                option,
            )
        return {}

    def resolve(
        self,
        cell: Any,
        mem: multi.Membrane | None,  # noqa: ARG002  (a Multi's)
        seen: dict[int, list[Any]],  # noqa: ARG002
        uncalibrated: bool,
    ) -> _Resolved:
        """The cell with its params as keywords, its gNa2 checked."""
        kw: dict[str, Any] = {"model_type": cell.model_type, "tol": cell.tol}
        resolved = _Resolved(
            "two", cell.v0, cell.node, {**kw, **dict(cell.params or ())}
        )
        return resolved if uncalibrated else _check_calibrated(resolved)


# the kinds of cell by name. A Multi's is first: _class_kind asks in this
# order, as _resolve always did
_KINDS: dict[str, _Kind] = {
    kind.name: kind for kind in (_MultiKind(), _TwoKind())
}


def _rebalanced(cell: Multi) -> str:
    """Returns cell with rebalance_rest added, as code to paste.

    Fields at their default are left out, but v0, which is never at it here.
    """
    parts = []
    for field in dataclasses.fields(Multi):
        value = getattr(cell, field.name)
        if field.name == "membrane":
            value = {**dict(value or ()), "rebalance_rest": True}
        elif field.name != "v0" and value == field.default:
            continue
        parts.append(f"{field.name}={_code(value)}")
    return f"Multi({', '.join(parts)})"


def _kind(cell: AnyCell) -> str:
    """Returns "multi" or "two" for a cell in either form, building nothing."""
    if isinstance(cell, _Resolved):
        return cell.model
    return _of(cell).name


def _enter(
    cell: AnyCell,
    given: Mapping[str, Any] | None = None,
    *,
    fn: str = "",
    early: tuple[str, ...] = (),
    late: tuple[str, ...] = (),
    run: Mapping[str, Any] | None = None,
    uncalibrated: bool = False,
    takes: Any = None,
) -> _Resolved:
    """Resolves a public function's cell and checks its further keywords.

    A function that takes a ** hands the cell's parts on as arguments of
    the function behind it, so a part among `given`, the call's further
    keywords, is a TypeError: one it passes by keyword (`early`) before
    MSOAXON_MODE is checked (_checks.check_environment), and one it
    passes by position (`late`) after that. The first such keyword in
    given's order is named, with fn as the function.

    `takes` is the public function itself: a keyword among `given` that
    it does not take (_keywords.unknown) is refused here, after
    MSOAXON_MODE and before anything runs.

    `uncalibrated` is _resolve's: calibrated_gna2's alone.

    `run` holds the run options the function takes itself (max_step,
    stop_on_spike): each one not None joins the cell's keywords, and so
    every cache key its runs make; None leaves the cell's as they are, so
    the function's own
    default holds. One the cell's keywords already hold is refused first,
    as Python refuses a keyword given twice at the call (#323,
    briefs/run-options-323.md).

    Raises:
        TypeError: As _resolve, for a keyword of given in early or
            late or one that `takes` does not take, or for a run option
            the cell's keywords already hold.
        ValueError: For an MSOAXON_MODE other than "native".
    """
    resolved = _resolve(cell, uncalibrated=uncalibrated)
    options = {k: v for k, v in (run or {}).items() if v is not None}
    _twice(fn, options, tuple(resolved.kw), "keyword argument")
    if options:
        resolved = resolved._replace(kw={**resolved.kw, **options})
    given = given or {}
    _twice(fn, given, early, "keyword argument")
    _checks.check_environment()
    if takes is not None:
        refusal = _keywords.unknown(takes, given)
        if refusal is not None:
            raise refusal
    _twice(fn, given, late, "argument")
    return resolved


def _twice(
    fn: str, given: Mapping[str, Any], names: tuple[str, ...], what: str
) -> None:
    """Raises Python's TypeError for the first of names among given."""
    for name in given:
        if name in names:
            raise TypeError(f"{fn}() got multiple values for {what} {name!r}")


def _constant_name(value: object) -> str | None:
    """Returns "multi.LUMPED" and the like for a constant of a module."""
    for module in (multi, two, constants):
        for name, obj in vars(module).items():
            if name.isupper() and obj is value:
                return f"{module.__name__.rsplit('.', 1)[-1]}.{name}"
    return None


def _scalar(value: object) -> str | None:
    """Returns a plain Python spelling of None, a bool, str or number.

    Of Python's own types and NumPy's only, by the type itself: a class of
    the caller's has methods of its own (__str__, __int__, __float__),
    which must not decide what a message shows (#460).
    """
    kind = type(value)
    if kind is str or kind is np.str_:
        return repr(str(value))  # not np.str_('x')
    if value is None or kind is bool:
        return repr(value)
    if kind is np.bool_:
        return repr(bool(value))
    if kind is int or _checks.is_numpy_integer(kind):
        return repr(int(value))
    # not a float16 or float32: it computes in its own type, and 0.1 as one
    # is another number, so it is no plain Python one (review of #453);
    # np.float64 is a float
    if kind is float or kind is np.float64 or kind is _common._PapersHeight:
        number = float(value)
        return repr(number) if math.isfinite(number) else f"float('{number}')"
    return None


def _code(value: object) -> str:
    """Returns value as code to paste, or as <a ...> where it has no short form.

    Numbers as plain Python ones, a module's constant by its name
    (multi.LUMPED), a constants.TwoGateH or HTau as its call. A value with no
    short form (a morphology built by with_axon(), an array) is "<your
    morphology>" or "<a ...>": that is not code, and the message that holds
    it says so (_dispatch.named).
    """
    try:
        text = _scalar(value) or _constant_name(value)
        if text is None:
            text = _container(value)
    except Exception:  # noqa: BLE001  (a message's text must not fail)
        _checks.let_handlers_pass()
        # an int too long for Python to print (#460): no short form either
        text = None
    if text is None:
        shown = (
            "your morphology"
            if isinstance(value, multi.Morphology)
            else (f"a {type(value).__name__}")
        )
        text = f"<{shown}>"
    return text


def _container(value: object) -> str | None:
    """Returns the code of a tuple, list, dict or constants tuple, or None."""
    if isinstance(value, tuple) and hasattr(type(value), "_fields"):
        if type(value).__module__ != constants.__name__:
            return None
        args = ", ".join(
            f"{k}={_code(v)}" for k, v in zip(value._fields, value, strict=True)
        )
        return f"constants.{type(value).__name__}({args})"
    if type(value) is tuple or type(value) is list:  # not the caller's
        inner = ", ".join(_code(v) for v in value)
        if type(value) is list:
            return f"[{inner}]"
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if type(value) is dict:
        inner = ", ".join(f"{_code(k)}: {_code(v)}" for k, v in value.items())
        return f"{{{inner}}}"
    return None


PLACEHOLDER = re.compile(r"<(?:your|an?) [^<>]*>")
