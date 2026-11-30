"""Reruns the PYTHON.md tables of #79, #77 and #78 and records provenance.

    uv run scripts/publish_tables.py --out-dir figures/tables

Each table is one of the repo's own scripts, run here as a subprocess in
native mode (--mode native, so the run fails loudly if the extension is
missing rather than falling back to the reference):

- na_availability: scripts/na_availability.py, the 2 x 2 of #79 (rest
  {-68, -58} x somatic Na V-half {-62.5, -77}, both models);
- inhibition_window: scripts/inhibition_window.py, window width and centre
  against dt_inh for #77;
- event_protocols: scripts/event_protocols.py, the four protocol tables of
  #78.

For each it writes <out-dir>/<name>.txt (the script's output) and adds an
entry to <out-dir>/provenance.json: the commit (and whether the tree was
clean), the exact command, the wall time, the host's CPU count and the exit
status. --only runs a subset; extra arguments after -- go to every script
(for example -- --quick for a smoke test).
"""

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
TABLES = {
    "na_availability": "scripts/na_availability.py",
    "inhibition_window": "scripts/inhibition_window.py",
    "event_protocols": "scripts/event_protocols.py",
}


def git(*args: str) -> str:
    """Returns the output of a git command in the repo, stripped."""
    # git from PATH, with fixed arguments: not untrusted input
    cmd = ["git", *args]
    return subprocess.run(  # noqa: S603
        cmd,  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def run_one(
    name: str, out: pathlib.Path, mode: str, extra: list[str]
) -> dict[str, object]:
    """Runs one table's script and returns its provenance record.

    Args:
        name: A key of TABLES.
        out: The output directory.
        mode: The solver mode passed to the script.
        extra: Further arguments for the script.

    Returns:
        The provenance record of the run.
    """
    sub = out / name
    cmd = [
        sys.executable,
        TABLES[name],
        "--out-dir",
        str(sub),
        "--mode",
        mode,
        *extra,
    ]
    started = datetime.datetime.now(datetime.UTC)
    t0 = time.perf_counter()
    with open(out / f"{name}.txt", "w") as log:
        # this interpreter on the repo's own scripts
        status = subprocess.run(  # noqa: S603
            cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=False
        ).returncode
    wall = time.perf_counter() - t0
    print(f"{name}: exit {status}, {wall / 60:.1f} min", flush=True)
    return {
        "command": " ".join(["uv run", *cmd[1:2], *(str(c) for c in cmd[2:])]),
        "started_utc": started.isoformat(timespec="seconds"),
        "wall_time_s": round(wall, 1),
        "exit_status": status,
        "output": str(out / f"{name}.txt"),
    }


def main() -> None:
    """Parses the command line and runs the tables."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/tables")
    ap.add_argument(
        "--mode", default="native", choices=("native", "fast", "exact")
    )
    ap.add_argument("--only", nargs="+", choices=tuple(TABLES))
    ap.add_argument("extra", nargs="*", help="arguments after --")
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prov_path = out / "provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    head = {
        "commit": git("rev-parse", "HEAD"),
        "tree_clean": git("status", "--porcelain") == "",
        "cpus": os.cpu_count(),
    }
    for name in a.only or tuple(TABLES):
        prov[name] = {**head, **run_one(name, out, a.mode, a.extra)}
        prov_path.write_text(json.dumps(prov, indent=1))
    print(f"saved {prov_path}")


if __name__ == "__main__":
    main()
