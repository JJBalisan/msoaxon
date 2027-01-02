"""A population of cells with shared input fibres (#633).

A Population holds cells by name, each with settings of its own and on one
side, the input fibres that they share (trains.Train: fixed spike times),
and the links from fibres to cells (chains.Link). It runs every cell once,
through msoaxon.batch, and returns each cell's spikes and the summed rate
of each side.

Nothing here is new physics. A cell's run is the run of a chain's cell:
msoaxon.run with the "Events" stimulus and the events of the cell's links,
link after link in the order given, spike after spike. So a population of
one cell is a single run, and two cells with the same links from the same
fibres get the same events (tests/test_populations.py). The cells do not
act on each other: a link between cells belongs in a chains.Chain.

The summed rate of a side is the number of spikes of all its cells, over
the length of the run: spikes per second, summed over the cells.

How it runs. Each cell is one row of msoaxon.batch: the same check of
the arguments, the same row, the same pool (map_tasks) and the same
errors. batch itself gives every row the same keywords, and a row here
needs the events of its own cell only. So the rows are made here, each
with its cell's events, and go to the pool that batch uses. What is sent
to the workers grows with the number of cells, not with its square.

Units are not checked against biology. Times and delays are in ms and
strengths in nS. As a chain, a run warns once (msoaxon.StimulusWarning) if
a link from a fibre that fires gives no input before the end of the run.
"""

import dataclasses
from collections.abc import Iterable, Mapping
from concurrent import futures

from msoaxon import (
    _batch,
    _checks,
    _common,
    _parallel,
    chains,
    models,
    synaptic,
    trains,
)
from msoaxon._namespaces import register as _register

_register(__name__)  # batch_part saves Rates


@dataclasses.dataclass(frozen=True)
class Rates:
    """What a population fired.

    Attributes:
        spikes: Each cell's spikes (trains.Train), in the order of the
            cells: its source is the cell's name and its population the
            cell's side.
        summed: The summed rate of each side [spikes/s], by the side's
            name: the spikes of all its cells, over the length of the run.
    """

    spikes: tuple[trains.Train, ...]
    summed: dict[str, float]


def _spike_times(
    cell: models.Cell,
    *,
    events: tuple[synaptic.Event, ...],
    t_end: float,
    criterion: float,
) -> tuple[float, ...]:
    """One row: the spike times of a cell that gets these events."""
    return chains._drive(cell, events, t_end, criterion)[2]


class Population:
    """Cells with settings of their own, driven by shared input fibres.

    Attributes:
        cells: The cells by name, as given.
        sides: Each cell's side, by the cell's name.
        fibres: The input fibres, by their source.
        links: The links from fibres to cells, as given.
    """

    def __init__(
        self,
        cells: Mapping[str, models.Cell],
        sides: Mapping[str, str],
        fibres: Iterable[trains.Train],
        links: Iterable[chains.Link],
    ) -> None:
        """Checks the cells, the fibres and the links.

        Args:
            cells: The cells by name: each a Multi, a Two or a
                msoaxon.Cell with its own settings.
            sides: The side of each cell, by the cell's name: any text,
                for example "left" and "right".
            fibres: The input fibres (trains.Train). A link names a fibre
                by its source, so a source is there once.
            links: The chains.Link objects, each from a fibre to a cell.
                Their order is the order of a cell's events. Two cells
                that share a fibre each have a link from it.

        Raises:
            ValueError: If a cell has no side or a side names no cell, a
                fibre's source is there twice or is a cell's name, a
                link's source is no fibre or its target no cell, a link
                tires (u and recovery_ms: not in a population yet), a link's
                site is not a compartment of its target, or for a Multi
                with node=1, which has no spike test.
            TypeError: For a cell that is no Multi, Two or msoaxon.Cell, a
                fibre that is no Train, a link that is no Link, or a side
                that is not text.
        """
        self.cells = dict(cells)
        self.sides = dict(sides)
        self.links = tuple(links)
        for name, cell in self.cells.items():
            if models._class_kind(cell) is None:
                raise TypeError(
                    f"cells must be Multi, Two or Cell, got {cell!r} "
                    f"for {name!r}"
                )
        self.fibres = {}
        for fibre in fibres:
            if type(fibre) is not trains.Train:
                raise TypeError(f"fibres must be Train objects, got {fibre!r}")
            if fibre.source in self.fibres or fibre.source in self.cells:
                raise ValueError(
                    f"{fibre.source!r} names more than one fibre or cell"
                )
            self.fibres[fibre.source] = fibre
        for link in self.links:
            if type(link) is chains.Link and link.u is not None:
                raise ValueError(
                    f"the link from {link.source!r} to {link.target!r} is a "
                    "tiring link (u and recovery_ms). A population does not "
                    "take one yet: only a chains.Chain does"
                )
            if type(link) is not chains.Link or link.source in self.fibres:
                continue  # the chain below refuses what is no Link
            if link.source in self.cells:
                raise ValueError(
                    f"the link from {link.source!r} to {link.target!r} "
                    "starts at a cell. A population's cells do not act on "
                    "each other: use a chains.Chain for that"
                )
            raise ValueError(
                f"the link from {link.source!r} to {link.target!r} starts "
                f"at no fibre: the fibres are {sorted(self.fibres)}"
            )
        # a chain of these members checks the cells, their names and the
        # links; it has no link between cells, so it has no order to find
        chains.Chain(self.cells | self.fibres, self.links)
        self._into = chains._by_target(self.links)
        if set(self.sides) != set(self.cells):
            odd = sorted(set(self.sides) ^ set(self.cells))
            raise ValueError(f"each cell needs one side; see {odd}")
        for side in self.sides.values():
            trains._name("a side", side)

    def inputs(self, t_end: float) -> dict[str, tuple[synaptic.Event, ...]]:
        """Returns the events that each cell gets in a run to t_end.

        msoaxon.run(cell, "Events", 0.0, 0.0, 1.0, t_end, syn=SynParams(
        t_end=t_end, events=...)) with a cell's events is that cell's run
        here. A cell without events is run with chains.NO_INPUT.

        Args:
            t_end: End of the run [ms], above 0.

        Returns:
            The events by the cell's name, in the order of the cells.

        Raises:
            ValueError: If t_end is not above 0.

        Warns:
            msoaxon.StimulusWarning: Once, if a link from a fibre that
                fires has a strength above 0 and no event before the end
                of the run.
        """
        _checks.finite("Population.inputs", t_end=t_end)
        if not t_end > 0:
            raise ValueError(f"t_end must be above 0, got {t_end!r}")
        chains._warn_late(self.links, self.fibres, float(t_end))
        return {
            name: chains._link_events(
                self._into.get(name, ()), self.fibres, float(t_end)
            )
            for name in self.cells
        }

    def run(
        self,
        t_end: float,
        *,
        criterion: float = _common.FACTOR,
        workers: int | None = None,
        executor: futures.Executor | None = None,
    ) -> Rates:
        """Runs every cell once, as a row of msoaxon.batch.

        The result does not depend on workers or on the executor.

        Args:
            t_end: End of every run [ms], above 0. The time the events
                start matters: a default Multi is still settling early in
                a run, so events before the usual 5 ms can give another
                answer. membrane={"rebalance_rest": True} removes this
                (docs/events.md).
            criterion: The spike criterion at each cell's node:
                node - soma [mV].
            workers: As msoaxon.batch: the size of a pool made for this
                call, None for all CPUs, 1 to run in this process.
            executor: As msoaxon.batch: an existing pool.

        Returns:
            The cells' spikes and the summed rate of each side.

        Raises:
            ValueError: If t_end is not above 0, and as msoaxon.batch
                for workers and for MSOAXON_MODE.
            RuntimeError: If a cell's run fails; the message names the
                cell and gives the run's own error.

        Warns:
            msoaxon.StimulusWarning: As inputs().
        """
        _checks.finite("Population.run", t_end=t_end, criterion=criterion)
        t_end = float(t_end)
        if criterion is not _common.FACTOR:  # the default stays itself
            criterion = float(criterion)
        same = {"t_end": t_end, "criterion": criterion}
        # batch's own checks, then its row for each cell and its pool. Not
        # batch itself: that gives every row the same keywords, so every
        # task would carry the events of all cells
        _batch.checked(
            "Population.run",
            _spike_times,
            self.cells.values(),
            0,
            workers,
            {"events": (), **same},
        )
        # as map_tasks will, but before inputs() warns
        _checks.check_environment()
        _parallel._whole(workers)
        tasks = [
            (_spike_times, self.cells[name], None, {"events": events, **same})
            for name, events in self.inputs(t_end).items()
        ]
        rows = _parallel.map_tasks(
            _parallel.About(_batch._row, "quantity", _spike_times),
            tasks,
            workers,
            executor,
        )
        spikes = []
        summed = dict.fromkeys(self.sides[name] for name in self.cells)
        summed = dict.fromkeys(summed, 0.0)
        for name, row in zip(self.cells, rows, strict=True):
            if row["error"] is not None:
                raise RuntimeError(f"cell {name!r} failed: {row['error']}")
            side = self.sides[name]
            spikes.append(trains.Train(name, side, row["value"]))
            summed[side] += len(row["value"])
        # spikes/s; not n / (t_end / 1000): that divides by 0 for a t_end
        # of 1e-322 ms
        return Rates(
            tuple(spikes),
            {side: 1000.0 * n / t_end for side, n in summed.items()},
        )
