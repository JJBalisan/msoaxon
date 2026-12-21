"""Reruns PYTHON.md's tables of #77-#79, #81, #84, #85; records provenance.

    uv run scripts/publish_tables.py --out-dir figures/tables

Each table is one of the repo's own scripts, run here as a subprocess in
native mode by default:

- na_availability: scripts/na_availability.py, the 2 x 2 of #79 (rest
  {-68, -58} x somatic Na V-half {-62.5, -77}, both models);
- inhibition_window: scripts/inhibition_window.py, window width and centre
  against dt_inh for #77;
- event_protocols: scripts/event_protocols.py, the four protocol tables of
  #78;
- coupling_plane_ref: scripts/coupling_plane_ref.py, g_Na^ref and the 3%
  window over Goldwyn's coupling plane for #84;
- jing_deprivation: scripts/jing_deprivation.py, Jing et al 2025's
  deprivation scenario in the two-compartment model for #85;
- axon_geometry: scripts/axon_geometry.py, the sweeps of the axon's geometry
  for #81;
- text_numbers: scripts/text_numbers.py, the numbers in the running text that
  are in no table (#28); it fails if one is outside its tolerance;
- random_sweep: scripts/random_sweep.py, native against exact mode on 400
  random runs (#28); with --mode native only.

A table published as native must have run native. msoaxon falls back to
mode="exact" with a warning when the extension cannot run, so this driver

- refuses to start (exit 2, nothing run) when the asked-for mode would not
  run in this environment (msoaxon._fast.effective);
- turns that fallback warning into an error in every child and its pool
  workers (PYTHONWARNINGS), and also fails a child whose log shows it;
- records the mode asked for and the mode that ran, and exits 1 if any
  table failed.

For each table it writes <out-dir>/<name>.txt (the script's output) and an
entry in <out-dir>/provenance.json: the commit, its tree hash (which a
squash merge keeps, though it orphans the commit), whether the tree was
clean, the exact command, the wall time, the CPU count, the exit status
and the modes. --out-dir resolves against the caller's working directory.
--only runs a subset; arguments after -- go to every script (for example
-- --quick for a smoke test).
"""

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys
import time

from msoaxon import _fast

REPO = pathlib.Path(__file__).resolve().parents[1]
TABLES = {
    "na_availability": "scripts/na_availability.py",
    "inhibition_window": "scripts/inhibition_window.py",
    "event_protocols": "scripts/event_protocols.py",
    "coupling_plane_ref": "scripts/coupling_plane_ref.py",
    "jing_deprivation": "scripts/jing_deprivation.py",
    "axon_geometry": "scripts/axon_geometry.py",
    "text_numbers": "scripts/text_numbers.py",
    "random_sweep": "scripts/random_sweep.py",
}
# these compare native mode with another, so no other --mode runs them
NATIVE_ONLY = frozenset({"random_sweep"})
# the start of _fast.resolve's warning when a mode falls back to "exact",
# which the filter matches as a prefix (PYTHONWARNINGS splits on commas, so
# it must hold none); the log scan looks for FALLBACK_RAN anywhere
FALLBACK = "{} asked for"
FALLBACK_RAN = 'running mode="exact"'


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
        out: The output directory, absolute.
        mode: The solver mode passed to the script.
        extra: Further arguments for the script.

    Returns:
        The provenance record of the run; exit_status is nonzero if the
        script failed or fell back from mode.
    """
    sub = out / name
    log_path = out / f"{name}.txt"
    script = REPO / TABLES[name]  # an absolute entry stays as it is
    cmd = [sys.executable, str(script), "--out-dir", str(sub)]
    cmd += ["--mode", mode, *extra]
    env = dict(os.environ)
    if mode != "exact":
        asked = FALLBACK.format(f'mode="{mode}"')
        flt = f"error:{asked}:UserWarning"
        env["PYTHONWARNINGS"] = ",".join(
            w for w in (env.get("PYTHONWARNINGS"), flt) if w
        )
    started = datetime.datetime.now(datetime.UTC)
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        # this interpreter on the repo's own scripts
        status = subprocess.run(  # noqa: S603
            cmd,
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    wall = time.perf_counter() - t0
    fell_back = mode != "exact" and FALLBACK_RAN in log_path.read_text()
    if fell_back and status == 0:
        status = 1
    ran = "exact" if fell_back else mode
    print(f"{name}: exit {status}, mode {ran}, {wall / 60:.1f} min", flush=True)
    rel = script.relative_to(REPO) if script.is_relative_to(REPO) else script
    return {
        "command": " ".join(["uv run", str(rel), *cmd[2:]]),
        "started_utc": started.isoformat(timespec="seconds"),
        "wall_time_s": round(wall, 1),
        "exit_status": status,
        "mode_asked": mode,
        "mode_ran": ran,
        "output": str(log_path),
    }


def main(argv: list[str] | None = None) -> None:
    """Parses the command line and runs the tables.

    Args:
        argv: The arguments, or None for sys.argv.

    Raises:
        SystemExit: 2 if the mode cannot run here (nothing is run), 1 if
            any table failed or fell back.
    """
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
    a = ap.parse_args(argv)
    skipped = NATIVE_ONLY if a.mode != "native" else frozenset()
    if wrong := sorted(skipped.intersection(a.only or ())):
        ap.error(f"--mode {a.mode} cannot run {wrong}: native mode only")
    names = a.only or [name for name in TABLES if name not in skipped]
    if (got := _fast.effective(a.mode)) != a.mode:
        print(
            f"--mode {a.mode} would run mode={got!r} here (is the fast "
            "extra built? uv sync --extra fast); nothing was run",
            file=sys.stderr,
        )
        sys.exit(2)
    out = pathlib.Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prov_path = out / "provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    head = {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "tree_clean": git("status", "--porcelain") == "",
        "cpus": os.cpu_count(),
    }
    failed = []
    for name in names:
        prov[name] = {**head, **run_one(name, out, a.mode, a.extra)}
        prov_path.write_text(json.dumps(prov, indent=1))
        if prov[name]["exit_status"] != 0:
            failed.append(name)
    print(f"saved {prov_path}")
    if failed:
        sys.exit(f"failed or fell back from mode={a.mode!r}: {failed}")


if __name__ == "__main__":
    main()
