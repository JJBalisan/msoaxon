"""One sweep in parts, for a cluster: by a job array or with Dask (#346).

    python cluster_sweep.py part 0 4 --folder sweep   # and 1 4, 2 4, 3 4
    python cluster_sweep.py join --folder sweep
    python cluster_sweep.py dask --folder sweep-dask  # needs `distributed`

docs/cluster.md has the job scripts and what a sweep in parts cannot do. The
sweep is the threshold of a coincident EPSG pair over the length of the axon
initial segment and the soma's low-threshold potassium conductance (KLT). Put
your own sweep in cells() and QUANTITY. Every part needs the same
--lengths, and so does dask: batch_part refuses a folder that holds another
sweep. join ignores --lengths and --workers: it reads what the folder holds.
"""

import argparse
from collections.abc import Sequence
from typing import Any

import numpy as np

import msoaxon
from msoaxon import coincidence, multi

# A function at the top level of a module. For Dask, of another file than
# this one, which its workers can import.
QUANTITY = coincidence.coincident_threshold  # nS


def cells(lengths: int) -> list[msoaxon.Multi]:
    """Two cells, with half and with all of the KLT, for each AIS length."""
    return [
        msoaxon.Multi(
            morph=multi.with_axon(ais_length=float(length)),  # um
            membrane={"soma_klt_scale": klt, "rebalance_rest": True},
        )
        for length in np.linspace(15.0, 25.0, lengths)
        for klt in (0.5, 1.0)
    ]


def with_dask(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Computes the whole sweep on a Dask cluster, and saves it.

    Without --scheduler-file the cluster is --workers processes on this
    computer. One thread each: a worker is one core.
    """
    try:
        from dask import distributed
    except ImportError as e:
        raise SystemExit(f"this needs Dask, `distributed` on PyPI: {e}") from e
    if args.scheduler_file:
        where = {"scheduler_file": args.scheduler_file}
    else:
        where = {
            "n_workers": args.workers,
            "threads_per_worker": 1,
            # Dask's web page: for this computer only, on any free port
            "dashboard_address": "127.0.0.1:0",
        }
    with distributed.Client(**where) as client:
        return msoaxon.batch_part(
            QUANTITY,
            cells(args.lengths),
            args.folder,
            0,
            1,
            # by default Dask computes equal calls once, also random ones
            executor=client.get_executor(pure=False),
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Runs one command."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--folder", default="sweep", help="of this sweep alone")
    common.add_argument("--lengths", type=int, default=4, help="2 cells each")
    common.add_argument("--workers", type=int, help="default: all CPUs")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    part = commands.add_parser("part", parents=[common], help="part K of N")
    part.add_argument("k", type=int, help="from 0 to N - 1")
    part.add_argument("n", type=int)
    commands.add_parser(
        "join",
        parents=[common],
        help="read all parts",
        description="Reads all parts. It ignores --lengths and --workers.",
    )
    dask = commands.add_parser("dask", parents=[common], help="all, with Dask")
    dask.add_argument("--scheduler-file", help="of a cluster that runs")
    args = parser.parse_args(argv)
    if args.command == "part":
        rows = msoaxon.batch_part(
            QUANTITY,
            cells(args.lengths),
            args.folder,
            args.k,
            args.n,
            workers=args.workers,
        )
    elif args.command == "dask":
        rows = with_dask(args)
    else:
        rows = msoaxon.join_batch(args.folder)
    failed = sum(row["error"] is not None for row in rows)
    print(f"{len(rows)} rows, {failed} with an error")
    # Only this quantity gives one number in nS, as "value". Print what
    # suits your own: a NamedTuple gives a key for each of its fields.
    if QUANTITY is coincidence.coincident_threshold and failed < len(rows):
        good = [row["value"] for row in rows if row["error"] is None]
        print(f"thresholds from {min(good):.1f} to {max(good):.1f} nS")


if __name__ == "__main__":
    main()
