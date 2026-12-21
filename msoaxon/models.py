"""The model objects of the new API: Multi (mso_axon) and Two (two_cpt).

A model object carries what the old functions take as model, v0, node,
model_kw and mem: one frozen, hashable, picklable value per cell. The new
entry points (somatic.rheobase_current, measure.passive_response, ...)
take one as their first argument; `_args` turns it into the old
arguments, so each new entry point computes what the old function does.
"""

import dataclasses
import functools
import inspect
from collections.abc import Iterable, Mapping
from typing import Any

from msoaxon import _checks, _common, multi, two


def _frozen(
    knobs: Mapping[str, Any] | Iterable[tuple[str, Any]] | None,
    allowed: frozenset[str],
    what: str,
) -> tuple[tuple[str, Any], ...] | None:
    """Returns knobs as sorted (name, value) pairs, checked against allowed."""
    if knobs is None:
        return None
    pairs = tuple(sorted(dict(knobs).items()))
    unknown = [k for k, _ in pairs if k not in allowed]
    if unknown:
        raise ValueError(f"unknown {what} keywords: {', '.join(unknown)}")
    return pairs


def _keywords(fn: Any, skip: set[str]) -> frozenset[str]:
    return frozenset(inspect.signature(fn).parameters) - skip


_MEMBRANE_KW = _keywords(multi.membrane, {"v0", "morph"})
_PARAMS_KW = _keywords(
    two.get_params, {"v0", "node", "input_node", "model_type"}
)


@dataclasses.dataclass(frozen=True)
class Multi:
    """The 45-compartment model (multi.mso_axon) and its options.

    Attributes:
        v0: Rest and initial potential [mV]; the membrane is built at it.
        node: The readout compartment, 1-indexed.
        model_type: Which channels are active (multi.ACTIVE_GATES).
        morph: multi.LUMPED, with_dendrites(...) or with_axon(...); None
            is LUMPED. Two with the same contents are equal, so the
            cells are too.
        membrane: Keywords of multi.membrane(v0, ...), stored as sorted
            (name, value) pairs; None is the default membrane.
        tol: The BDF's rtol = atol (multi.RTOL).
    """

    v0: float = -68.0
    node: int = 3
    model_type: str = "active-full"
    morph: multi.Morphology | None = None
    membrane: Any = None
    tol: float = multi.RTOL

    def __post_init__(self) -> None:
        mem = _frozen(self.membrane, _MEMBRANE_KW, "multi.membrane")
        object.__setattr__(self, "membrane", mem)
        object.__setattr__(self, "node", _checks.whole("node", self.node))


@dataclasses.dataclass(frozen=True)
class Two:
    """The two-compartment model (two.two_cpt) and its options.

    Attributes:
        v0: Rest and initial potential [mV].
        node: The axon compartment whose coupling constants and channel
            fractions set the second compartment (see two.two_cpt).
        model_type: Which channels are active.
        params: two.get_params keywords (r1, tau_est, gC, couple12,
            gNa2, ...), stored as sorted (name, value) pairs.
        tol: The BDF's rtol = atol (two.RTOL).
    """

    v0: float = -68.0
    node: int = 3
    model_type: str = "active-full"
    params: Any = None
    tol: float = two.RTOL

    def __post_init__(self) -> None:
        params = _frozen(self.params, _PARAMS_KW, "two.get_params")
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "node", _checks.whole("node", self.node))


Cell = Multi | Two


class _ConstantChangedError(Exception):
    """A module constant changed while _membrane built: keep nothing."""


@functools.lru_cache(maxsize=32)
def _membrane(
    v0: float,
    morph: multi.Morphology | None,
    knobs: tuple[tuple[str, Any], ...],
    _contents: tuple[Any, ...],
    constants: tuple[Any, ...],
) -> tuple[multi.Membrane, str | None]:
    """Returns the membrane and, if its rest is unstable, the warning due.

    The build itself is silent: _args warns on every use of the cell, also
    when the membrane comes from the cache (#317). `_contents` is morph's
    (multi._contents): a subclass's own == may go by less (#322).
    `constants` is multi._constants(), read once by the caller, so that a
    membrane is never reused under other constants (#321): an entry under
    constants since changed is right should they come back.

    Raises:
        _ConstantChangedError: If they are no longer those, as lru_cache keeps
            no result then.
    """
    mem = multi._silent_membrane(v0, morph=morph, **dict(knobs))
    unstable = multi._unstable_rest(mem)
    if multi._constants() != constants:
        raise _ConstantChangedError
    return mem, unstable


def _args(cell: Cell) -> tuple[str, float, int, dict[str, Any]]:
    """Returns (model, v0, node, model_kw): the old functions' arguments.

    model_kw holds model_type and tol, and for Multi morph and mem (the
    membrane built at v0), for Two the params.

    Raises:
        TypeError: If cell is neither a Multi nor a Two.

    Warns:
        UnstableRestWarning: If a Multi's rebalanced rest is unstable, at
            the first caller outside msoaxon. A Two's runs warn themselves.
    """
    if not isinstance(cell, Multi | Two):
        raise TypeError(f"cell must be a Multi or a Two, got {cell!r}")
    kw: dict[str, Any] = {"model_type": cell.model_type, "tol": cell.tol}
    if isinstance(cell, Multi):
        if cell.morph is not None:
            kw["morph"] = cell.morph
        if cell.membrane is not None:
            given = cell.v0, cell.morph, cell.membrane
            contents = multi._contents(cell.morph or multi.LUMPED)
            try:
                kw["mem"], unstable = _membrane(
                    *given, contents, multi._constants()
                )
            except _ConstantChangedError:  # built again, and not kept
                kw["mem"] = multi._silent_membrane(
                    given[0], morph=given[1], **dict(given[2])
                )
                unstable = multi._unstable_rest(kw["mem"])
            if unstable is not None:
                _common.warn_outside(unstable, _common.UnstableRestWarning)
            if cell.morph is not None:  # the one it was built for
                kw["morph"] = kw["mem"].morph
        return "multi", cell.v0, cell.node, kw
    return "two", cell.v0, cell.node, {**kw, **dict(cell.params or ())}
