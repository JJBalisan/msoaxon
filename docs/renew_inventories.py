"""Renews docs/_inventories/*.inv, the copies the build falls back to (#324).

The build reads the live object lists of Python, NumPy and SciPy and, when a
site is down, these copies, so that an unrelated pull request does not fail
for it. Renew them when the build reports a missing reference or once a year:

    uv run --group docs python docs/renew_inventories.py

Each copy keeps only the `py:class`, `py:function`, `py:exception` and
`py:module` entries, which is all msoaxon's cross references use.
"""

import pathlib
import urllib.request
import zlib

SITES = {
    "python": "https://docs.python.org/3",
    "numpy": "https://numpy.org/doc/stable",
    "scipy": "https://docs.scipy.org/doc/scipy",
}
KEEP = {"py:class", "py:function", "py:exception", "py:module"}
HERE = pathlib.Path(__file__).parent / "_inventories"


def renewed(raw: bytes) -> bytes:
    """Returns the object list `raw` (Sphinx v2) with its KEEP entries."""
    lines = raw.split(b"\n", 4)
    head, body = b"\n".join(lines[:4]) + b"\n", zlib.decompress(lines[4])
    kept = [
        line
        for line in body.decode("utf-8").splitlines()
        if len(line.split(None, 2)) > 1 and line.split(None, 2)[1] in KEEP
    ]
    return head + zlib.compress(("\n".join(kept) + "\n").encode("utf-8"), 9)


def main() -> None:
    """Downloads each list and writes its copy."""
    for name, site in SITES.items():
        request = urllib.request.Request(  # noqa: S310
            f"{site}/objects.inv", headers={"User-Agent": "docs-renew"}
        )
        with urllib.request.urlopen(request, timeout=30) as page:  # noqa: S310
            (HERE / f"{name}.inv").write_bytes(renewed(page.read()))


if __name__ == "__main__":
    main()
