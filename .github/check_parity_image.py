"""Reject alternate-image fixtures if any result has changed."""

import json
import logging
import pathlib
import sys

REFERENCE = pathlib.Path("review")
FOLDER = pathlib.Path("tests")
FILENAME = "parity_fixtures.json"
MADE_HERE = {"P1"}  # P2 to P4 are the committed ones (#321)


def main() -> int:
    """Compare numerical results and leave all provenance in the artifact."""
    expected = json.loads((REFERENCE / FILENAME).read_text(encoding="utf-8"))
    actual = json.loads((FOLDER / FILENAME).read_text(encoding="utf-8"))
    checks = {"P1", "P2", "P3", "P4"}
    keys = checks | {"provenance"}
    if set(actual) != keys or set(expected) != keys:
        sys.exit("Unexpected parity fixture keys")
    for check in sorted(checks):
        first = expected["provenance"][check]
        second = actual["provenance"][check]
        if check in MADE_HERE:
            for key in ("commit", "github_run"):
                if not first.get(key) or first[key] != second.get(key):
                    sys.exit(f"{check} came from a different {key}")
            images = {p["runner_image"]["ImageOS"] for p in (first, second)}
            if len(images) != 2 or not all(images):
                sys.exit(f"{check} needs two distinct runner images")
        elif first != second:
            sys.exit(f"{check} is not the committed one")
        if json.dumps(actual[check], sort_keys=True) != json.dumps(
            expected[check], sort_keys=True
        ):
            sys.exit(f"{check} differs across images")
        logging.info("%s matches exactly", check)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
