"""Writes the reference fixtures of every setting, with provenance (#28).

    uv run scripts/parity_settings.py --out settings_fixtures.json

The runs and searches are tests/settings_cases.py's, in mode="exact". As for
scripts/parity.py, the "parity fixtures" workflow is the only place where the
file is generated: run it by hand on main, then commit its artifact as
tests/settings_fixtures.json. Never commit a file this wrote on a laptop: the
provenance says where it ran, and tests/test_settings_fixtures.py refuses it.

Once recorded, a value stays: the script only adds the cases that the file in
tests/ does not have, each batch with the provenance of its own run. So
it cannot move a reference, and adding a setting cannot either. Each value is
kept with a fingerprint of what was run (settings_cases.fingerprint), and the
script stops if a recorded name now stands for something else.
"""

import argparse
import functools
import json
import os
import pathlib
import runpy
import sys
import time
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
COMMITTED = REPO / "tests" / "settings_fixtures.json"
KEYS = ("definitions", "traces", "searches")


def record(old: dict[str, Any], argv: list[str]) -> dict[str, Any]:
    """Returns old with the cases and searches it lacks."""
    parity = runpy.run_path(str(REPO / "scripts" / "parity.py"))
    cases = runpy.run_path(str(REPO / "tests" / "settings_cases.py"))
    prov = parity["provenance"](argv)
    prov["command"] = " ".join(["uv run scripts/parity_settings.py", *argv])
    start = time.perf_counter()
    out = {k: dict(old.get(k, {})) for k in KEYS}
    changed = [
        k for k, v in out["definitions"].items() if v != cases["fingerprint"](k)
    ]
    if changed:
        sys.exit(f"recorded for another definition, use new names: {changed}")
    batches = list(old.get("provenance", []))
    added = []
    runs = {
        "traces": {
            k: functools.partial(cases["sample"], k) for k in cases["CASES"]
        },
        "searches": cases["SEARCHES"],
    }
    for key, todo in runs.items():
        for name, run in todo.items():
            if name in out[key]:
                continue
            value = run()
            if wrong := cases["problems"](name, value):
                sys.exit("\n".join(wrong))
            out[key][name] = value
            out["definitions"][name] = cases["fingerprint"](name)
            added.append(name)
    if added:
        wall = round(time.perf_counter() - start, 1)
        batches.append({**prov, "wall_time_s": wall, "added": added})
    return {"provenance": batches, **out}


def dumps(fixtures: dict[str, Any]) -> str:
    """JSON with one line per case, so that a diff shows what was added."""
    # allow_nan=False: NaN and Infinity are no JSON, and no result either
    dump = functools.partial(json.dumps, allow_nan=False)
    parts = [f'"provenance": {dump(fixtures["provenance"], indent=1)}']
    for key in KEYS:
        lines = [f" {dump(k)}: {dump(v)}" for k, v in fixtures[key].items()]
        parts.append(f'"{key}": {{\n' + ",\n".join(lines) + "\n}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def main(argv: list[str] | None = None) -> None:
    """Parses the command line and writes the fixtures.

    Args:
        argv: The arguments, or None for sys.argv[1:].
    """
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.environ["MSOAXON_MODE"] = "exact"
    old = (
        json.loads(COMMITTED.read_text(encoding="utf-8"))
        if COMMITTED.exists()
        else {}
    )
    fixtures = record(old, argv)
    out = pathlib.Path(a.out).resolve()
    out.write_text(dumps(fixtures), encoding="utf-8", newline="\n")
    batches = len(fixtures["provenance"]) - len(old.get("provenance", []))
    added = len(fixtures["provenance"][-1]["added"]) if batches else 0
    print(
        f"added {added} to the {len(old.get('traces', {}))} traces and "
        f"{len(old.get('searches', {}))} searches recorded; saved {out}"
    )


if __name__ == "__main__":
    main()
