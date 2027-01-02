"""A one-way chain of cells, linked by their spikes (#611).

A Chain holds cells and input fibres by name, and the links between them.
A Link says: each spike of its source gives its target one synaptic event
(msoaxon.Event), `delay` ms later, with a peak of `strength` nS, in
compartment `site`. The chain runs every cell once, each after all the
cells that drive it, so a loop of links is refused. A cell's spikes are
trains.crossing_times at the cell's own `node`, by the cell's own rule:
for a Multi and a Two the node above the soma, for a msoaxon.Cell the
node above its voltage at the start of the run.

Nothing here is new physics. A cell's run is msoaxon.run with the "Events"
stimulus: first the cell's own events, then the events of the links, link
after link in the order given, spike after spike. The same events given to
msoaxon.run by hand give the same bits (tests/test_chains.py).

What a link stands for, and what msoaxon does not know:

- delay and strength have no default. They are the modeller's numbers.
- A link's event is excitatory, with Event's own kinetics and reversal,
  unless the link gives its own `tau` and `e_rev`. An inhibitory link is
  made with synaptic.IPSG_TAU and synaptic.IPSG_E_REV, or the modeller's
  own numbers.
- A link does not tire, unless it gives `u` and `recovery_ms`: then it
  has short-term depression, by the rule of trains.depressing_events.
  Its events are those of depressing_events for the times at which its
  spikes arrive, with `strength` as the peak of the rested link. Each
  link tires by itself, also two links from one source, and starts
  every run rested.
- Multi and Two are models of MSO cells. In the models and abstracts
  that were read for #608, no published evidence of functional synapses
  from one mature MSO cell to another was found. That was a study of
  models, not a survey of the anatomy. So such a link is a hypothesis. It
  is taken only with hypothesis=True, and Chain.hypotheses lists every
  link that is marked so. A link between two msoaxon.Cell objects is
  treated the same: msoaxon does not know which neurons they stand for.

Units are not checked against biology: delay and times are in ms, strength
in nS, the criterion in mV. One thing is reported, once in a run
(msoaxon.StimulusWarning): a link from a fibre that fires, whose events
would all start at or after the end of the run. That can be meant, and
it is also what a time or a delay in another unit gives.
"""

import dataclasses
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from msoaxon import (
    _checks,
    _common,
    _dispatch,
    models,
    synaptic,
    trains,
)
from msoaxon._namespaces import register as _register

_register(__name__)  # batch_part saves a Link and a Run

# The "Events" stimulus needs an event. A cell that gets none is run with
# this one, which is no input: 0 nS.
NO_INPUT = synaptic.Event(t=0.0, node=1, g=0.0)


@dataclasses.dataclass(frozen=True)
class Link:
    """One connection: the source's spikes become events in the target.

    Attributes:
        source: The name of the cell or the fibre whose spikes it carries.
        target: The name of the cell that it drives.
        delay: From a spike of the source to the event's onset [ms], 0 or
            more. No default.
        strength: The event's peak conductance for each spike [nS], 0 or
            more. No default.
        site: The compartment of the target that the event enters,
            1-indexed, as Event.node: 1 is the soma.
        hypothesis: True marks a link that no published evidence supports.
            A link from one cell to another needs it (see the module's
            docstring).
        tau: The event's (rise, decay) time constants [ms], as Event.tau:
            an EPSG's by default.
        e_rev: The event's reversal potential [mV], as Event.e_rev: 0, an
            EPSG's, by default. Below rest, the link is inhibitory.
        u: With recovery_ms, the link has short-term depression: the part
            of its strength that it uses at each spike, from 0 to 1 (no
            unit), as the u of trains.depressing_events. `strength` is
            then the peak of the rested link. No default: None, with
            recovery_ms None, is a link that does not tire.
        recovery_ms: The time constant with which the link comes back
            [ms], above 0, as that of trains.depressing_events. Given
            with u, or not at all.

    Raises:
        ValueError: For a delay or a strength that is negative or not
            finite, a site below 1 or not whole, a tau that is not
            0 < rise < decay, an e_rev that is not finite, a name that
            trains.Train would refuse, only one of u and recovery_ms, or
            a u or a recovery_ms that trains.depressing_events refuses.
        TypeError: For True or False as a number, another value than True
            or False as hypothesis, a tau that is not two numbers, or a
            name that is not text.
    """

    source: str
    target: str
    delay: float
    strength: float
    site: int = 1
    hypothesis: bool = False
    tau: tuple[float, float] = synaptic.EPSG_TAU
    e_rev: float = 0.0
    u: float | None = None
    recovery_ms: float | None = None

    def __post_init__(self) -> None:
        """Checks the fields; keeps the numbers as floats and an int."""
        trains._name("source", self.source)
        trains._name("target", self.target)
        delay, strength, e_rev = self.delay, self.strength, self.e_rev
        _checks.finite("Link", delay=delay, strength=strength, e_rev=e_rev)
        tau = self.tau
        _checks.only_plain("tau", tau, "Link")
        synaptic._check_pair(tau, "tau", "Link")
        rise, decay = (float(x) for x in tau)
        _checks.check_tau("tau", (rise, decay))
        if delay < 0 or strength < 0:
            raise ValueError(
                "a Link's delay and strength must be 0 or more, got "
                f"delay={delay!r}, strength={strength!r}"
            )
        site = _checks.whole("site", self.site, "Link")
        if site < 1:
            raise ValueError(f"site must be 1 or more (1-indexed), got {site}")
        if type(self.hypothesis) is not bool:
            raise TypeError(
                f"hypothesis must be True or False, got {self.hypothesis!r}"
            )
        object.__setattr__(self, "delay", float(delay))
        object.__setattr__(self, "strength", float(strength))
        object.__setattr__(self, "site", site)
        object.__setattr__(self, "tau", (rise, decay))
        object.__setattr__(self, "e_rev", float(e_rev))
        u, recovery_ms = self.u, self.recovery_ms
        if (u is None) != (recovery_ms is None):
            raise ValueError(
                "a Link that tires needs both u and recovery_ms, or neither, "
                f"got u={u!r}, recovery_ms={recovery_ms!r}"
            )
        if u is not None:
            # the one place that knows the rule also checks its numbers
            trains.depressing_events((), strength, u, recovery_ms)
            object.__setattr__(self, "u", float(u))
            object.__setattr__(self, "recovery_ms", float(recovery_ms))


@dataclasses.dataclass(frozen=True, eq=False)
class Run:
    """One cell's run in a chain.

    Two runs are equal only if they are the same object: t and x are
    arrays, so compare them with np.array_equal.

    Attributes:
        t: The run's times [ms].
        x: The run's state, compartment voltages [mV] in the first columns.
        train: The cell's spikes (trains.Train): its source is the cell's
            name.
        events: Every event the cell was given, in order: its own, then
            those of its links. msoaxon.run with them gives t and x again.
    """

    t: np.ndarray
    x: np.ndarray
    train: trains.Train
    events: tuple[synaptic.Event, ...]


def _link_events(
    links: Iterable[Link], spikes: Mapping[str, trains.Train], t_end: float
) -> tuple[synaptic.Event, ...]:
    """Returns the events that links make of their sources' spikes.

    Link after link in the order given, spike after spike. An event that
    would start at t_end or later is left out: the run is over by then.
    A link with u and recovery_ms tires by itself, from rested, in the
    order in which its spikes arrive (trains.depressing_events).

    Args:
        links: The links into one cell.
        spikes: The train of each link's source, by its name.
        t_end: End of the run [ms].

    Returns:
        The events, each at its spike's time plus the link's delay.
    """
    out = []
    for link in links:
        delay, strength, site = link.delay, link.strength, link.site
        tau, e_rev = link.tau, link.e_rev
        if link.u is not None:
            arrive = [t + delay for t in spikes[link.source].times_ms]
            tired = trains.depressing_events(
                arrive, strength, link.u, link.recovery_ms, site, tau, e_rev
            )
            out += [
                event
                for t, event in zip(arrive, tired, strict=True)
                if _checks.starts_in_run(t, t_end)
            ]
            continue
        for spike in spikes[link.source].times_ms:
            if _checks.starts_in_run(spike + delay, t_end):
                out.append(
                    synaptic.Event(spike + delay, site, strength, tau, e_rev)
                )
    return tuple(out)


# one text for every run, so that it is shown once (_common.warn_deferred)
_LATE = (
    "a link from a fibre that fires gives no input: every event of it would "
    "start at or after the end of the run. Times and delays are in ms. A "
    "run's events (Run.events, Population.inputs) show what each cell got."
)


def _warn_late(
    links: Iterable[Link], fibres: Mapping[str, trains.Train], t_end: float
) -> None:
    """Warns once if a link from a fibre that fires makes no event.

    Not for a link of strength 0, which gives no input at any time, and
    not for a link from a cell: when a cell fires is a result.
    """
    for link in links:
        fired = fibres[link.source].times_ms if link.source in fibres else ()
        # the times rise: if the first is late, all are
        late = fired and not _checks.starts_in_run(fired[0] + link.delay, t_end)
        if late and link.strength:
            _common.warn_deferred(_LATE, _common.StimulusWarning)
            return


def _drive(
    cell: models.Cell,
    events: tuple[synaptic.Event, ...],
    t_end: float,
    criterion: float = _common.FACTOR,
) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """Runs one cell with events, and returns t, x and its spike times.

    The run is msoaxon.run(cell, "Events", 0.0, 0.0, 1.0, t_end, syn=
    SynParams(t_end=t_end, events=events)), with NO_INPUT if there is no
    event. The spikes are trains.crossing_times at the cell's node,
    measured from what the cell's kind says (models._Kind.from_start).

    The time the events start matters: a default Multi is still settling
    early in a run, so events before the usual 5 ms can give another
    answer. membrane={"rebalance_rest": True} removes this (docs/events.md).
    """
    syn = synaptic.SynParams(t_end=t_end, events=events or (NO_INPUT,))
    t, x = _dispatch.run(cell, "Events", 0.0, 0.0, 1.0, t_end, syn=syn)
    read, column = _dispatch.compared(cell, x)
    criterion = models._height(cell, criterion)
    times = trains.crossing_times(t, read, column + 1, criterion=criterion)
    return t, x, times


def _compartments(cell: models.Cell) -> int:
    """The number of compartments of a cell, as its run checks an event.

    A Two takes an event at 1 to 45 (two_cpt: 1 is the soma, any other
    the axon compartment), a Multi at a compartment of its morphology.
    """
    # the keywords of the cell's run: also a morphology of its class
    return models._of(cell).event_nodes(lambda: models._resolve(cell).kw)


def _by_target(links: Iterable[Link]) -> dict[str, list[Link]]:
    """The links into each target, in their order: one pass."""
    into: dict[str, list[Link]] = {}
    for link in links:
        into.setdefault(link.target, []).append(link)
    return into


def _is_cell(node: Any) -> bool:
    """Whether a chain's member is a cell: today, always an MSO cell."""
    return models._class_kind(node) is not None


class Chain:
    """Cells and input fibres, linked one way by their spikes.

    Attributes:
        cells: The members by name, as given: cells and fibres.
        links: The links, as given.
        inputs: Each cell's own events, by its name.
        population: The population of the cells' trains.
        order: The names of the cells in the order they run.
    """

    def __init__(
        self,
        cells: Mapping[str, models.Cell | trains.Train],
        links: Iterable[Link],
        inputs: Mapping[str, Iterable[synaptic.Event]] | None = None,
        *,
        population: str = "chain",
    ) -> None:
        """Checks the members and the links, and finds the order of the runs.

        Args:
            cells: The members by name: a Multi, a Two or a msoaxon.Cell
                is a cell, and a
                trains.Train is an input fibre with fixed spike times. A
                link names a member by its name here.
            links: The Link objects. Their order is the order of a cell's
                events.
            inputs: A cell's own events (msoaxon.Event), by its name; a
                cell that is left out has none.
            population: The population of the cells' trains.

        Raises:
            ValueError: If a link names a member that is not there, ends
                in a fibre, names a site that its target does not have,
                or goes from one cell to another without
                hypothesis=True; if the links make a loop; if inputs
                names no cell; or for a Multi with node=1, which has no
                spike test.
            TypeError: For a member that is no cell and no Train, a link
                that is no Link, or an input that is no Event.
        """
        self.cells = dict(cells)
        self.links = tuple(links)
        self.population = trains._name("population", population)
        for name, node in self.cells.items():
            trains._name("a member's name", name)
            if _is_cell(node):
                _dispatch.check_spike_site(node)
            elif type(node) is not trains.Train:
                raise TypeError(
                    f"{name!r} must be a Multi, a Two, a Cell or a Train, "
                    f"got {node!r}"
                )
        self.inputs = {
            name: tuple(events) for name, events in (inputs or {}).items()
        }
        for name, own in self.inputs.items():
            if not _is_cell(self.cells.get(name)):
                raise ValueError(f"inputs names {name!r}, which is no cell")
            for event in own:
                if not isinstance(event, synaptic.Event):
                    raise TypeError(
                        f"the inputs of {name!r} must be Events, got {event!r}"
                    )
        sizes: dict[str, int] = {}
        for link in self.links:
            self._check(link, sizes)
        self._into = _by_target(self.links)
        self.order = self._order()

    def _check(self, link: Link, sizes: dict[str, int]) -> None:
        """Raises for a link that this chain cannot take.

        sizes: the number of compartments of the targets seen so far.
        """
        if type(link) is not Link:
            raise TypeError(f"links must be Link objects, got {link!r}")
        for name in (link.source, link.target):
            if name not in self.cells:
                raise ValueError(f"a link names {name!r}, which is no member")
        if not _is_cell(self.cells[link.target]):
            raise ValueError(
                f"a link ends in {link.target!r}, which is a fibre: its "
                "spike times are fixed"
            )
        if _is_cell(self.cells[link.source]) and not link.hypothesis:
            raise ValueError(
                f"the link from {link.source!r} to {link.target!r} joins two "
                "cells. In the models and abstracts read for #608, no "
                "published evidence of functional synapses between mature "
                "MSO cells was found, and msoaxon does not know which "
                "neurons a Cell stands for. So it is a hypothesis: say so with "
                "hypothesis=True"
            )
        if link.target not in sizes:
            sizes[link.target] = _compartments(self.cells[link.target])
        if link.site > sizes[link.target]:
            raise ValueError(
                f"the link from {link.source!r} to {link.target!r} has site "
                f"{link.site}, and its target takes an event at 1 to "
                f"{sizes[link.target]}"
            )

    def _order(self) -> tuple[str, ...]:
        """The cells, each after every cell that drives it (Kahn's sort)."""
        waiting = {
            name: {
                link.source
                for link in self._into.get(name, ())
                if _is_cell(self.cells[link.source])
            }
            for name, node in self.cells.items()
            if _is_cell(node)
        }
        order: list[str] = []
        while waiting:
            ready = [name for name, needs in waiting.items() if not needs]
            if not ready:
                raise ValueError(
                    "the links make a loop, which a one-way chain refuses: "
                    f"among {sorted(waiting)}"
                )
            order += ready
            for name in ready:
                del waiting[name]
            for needs in waiting.values():
                needs.difference_update(ready)
        return tuple(order)

    @property
    def hypotheses(self) -> tuple[Link, ...]:
        """The links that are marked as a hypothesis."""
        return tuple(link for link in self.links if link.hypothesis)

    def run(
        self, t_end: float, *, criterion: float = _common.FACTOR
    ) -> dict[str, Run]:
        """Runs every cell once, in `order`.

        Args:
            t_end: End of every run [ms], above 0. The time the events start
                matters: a default Multi is still settling early in a run,
                so events before the usual 5 ms can give another answer.
                membrane={"rebalance_rest": True} removes this
                (docs/events.md).
            criterion: The spike criterion at each cell's node:
                node - soma [mV].

        Returns:
            The Run of each cell, by its name, in the order of the runs.

        Raises:
            ValueError: If t_end is not above 0, and as msoaxon.run.

        Warns:
            msoaxon.StimulusWarning: Once, if a link from a fibre that
                fires has a strength above 0 and no event before the end
                of the run.
        """
        _checks.finite("Chain.run", t_end=t_end, criterion=criterion)
        if not t_end > 0:
            raise ValueError(f"t_end must be above 0, got {t_end!r}")
        t_end = float(t_end)
        spikes = {
            name: node
            for name, node in self.cells.items()
            if not _is_cell(node)
        }
        _warn_late(self.links, spikes, t_end)
        runs = {}
        for name in self.order:
            events = (
                *self.inputs.get(name, ()),
                *_link_events(self._into.get(name, ()), spikes, t_end),
            )
            t, x, times = _drive(self.cells[name], events, t_end, criterion)
            spikes[name] = trains.Train(name, self.population, times)
            runs[name] = Run(t, x, spikes[name], events)
        return runs
