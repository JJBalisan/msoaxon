"""The size of the two projects and of what each needs installed (issue #329).

    uv run scripts/compare_matlab/size.py OUT.json /path/to/2020/files \
        [--matlab-results matlab_results.json]

Counts the lines of the 2020 MATLAB files and of msoaxon (Python package,
Rust, tests), the tests pytest collects, and the bytes on disk of this
environment and, when MATLAB's results part names its folder, of MATLAB. A
"code" line is one that is not blank and does not begin with the line-comment
sign (`%` in MATLAB, `#` in Python, `//` in Rust). So a line inside a block
comment (`%{ ... %}`) or a docstring counts as code, and so do the unit tests
inside the Rust files. Sizes on disk are in MB (10^6 bytes). Needs no MATLAB.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m
"""

import argparse
import datetime
import importlib.metadata
import json
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
COMMENT = {".m": "%", ".py": "#", ".rs": "//"}


def lines(files: list[pathlib.Path]) -> dict[str, int]:
    """Returns the files, lines and code lines of some source files."""
    total = code = 0
    for f in files:
        mark = COMMENT[f.suffix]
        for line in f.read_text(errors="replace").splitlines():
            total += 1
            text = line.strip()
            code += bool(text) and not text.startswith(mark)
    return {"files": len(files), "lines": total, "code": code}


def disk_mb(path: pathlib.Path) -> float:
    """Returns the bytes of the files under a folder, in MB (10^6 bytes)."""
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:  # a file that went away, or may not be read
            continue
    return total / 1e6


def collected() -> int:
    """Returns the number of tests pytest collects in this checkout."""
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-n", "0"]
        + ["-p", "no:cacheprovider", str(REPO / "tests")],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
    )
    m = re.search(r"(\d+) tests? collected", res.stdout)
    if not m:
        sys.exit(f"pytest collected nothing: {res.stdout[-300:]}")
    return int(m.group(1))


def main() -> None:
    """Counts and writes the JSON file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("orig")
    ap.add_argument("--matlab-results")
    a = ap.parse_args()
    t0 = time.perf_counter()
    orig = pathlib.Path(a.orig)
    rust = [
        f
        for f in (REPO / "rust").rglob("*.rs")
        if not {"target", "third-party"} & set(f.relative_to(REPO).parts)
    ]
    body: dict[str, Any] = {
        "part": "size",
        "round": 1,
        "date": datetime.date.today().isoformat(),
        "matlab_code": lines(sorted(orig.glob("*.m"))),
        "matlab_data_files": len(list(orig.glob("*.mat"))),
        "python_code": lines(sorted((REPO / "msoaxon").rglob("*.py"))),
        "rust_code": lines(sorted(rust)),
        "test_code": lines(sorted((REPO / "tests").rglob("*.py"))),
        "tests_collected": collected(),
        "environment_mb": disk_mb(pathlib.Path(sys.prefix)),
        "python_mb": disk_mb(pathlib.Path(sys.base_prefix)),
        "requires": sorted(importlib.metadata.requires("msoaxon") or []),
        "packages": len(list(importlib.metadata.distributions())),
    }
    mr = pathlib.Path(a.matlab_results or "")
    root = ""
    if a.matlab_results and mr.exists():
        root = json.loads(mr.read_text()).get("matlabroot", "")
    if root and pathlib.Path(root).is_dir():
        body["matlab_root"] = root
        body["matlab_mb"] = disk_mb(pathlib.Path(root))
    body["part_seconds"] = time.perf_counter() - t0
    pathlib.Path(a.out).write_text(json.dumps(body))
    print(json.dumps(body, indent=1))


if __name__ == "__main__":
    main()
