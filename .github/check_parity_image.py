"""Reject alternate-image fixtures if any exact result has changed."""

import json
import logging
import pathlib
import sys

REFERENCE = pathlib.Path(__file__).resolve().parents[1] / "tests"
FILENAME = "parity_fixtures.json"


def main() -> int:
    """Compare numerical results and leave all provenance in the artifact."""
    expected = json.loads((REFERENCE / FILENAME).read_text(encoding="utf-8"))
    actual = json.loads(pathlib.Path(FILENAME).read_text(encoding="utf-8"))
    checks = {"P1", "P2", "P3", "P4"}
    if set(actual) != checks | {"provenance"}:
        sys.exit("Unexpected parity fixture keys")
    for check in sorted(checks):
        if json.dumps(actual[check], sort_keys=True) != json.dumps(
            expected[check], sort_keys=True
        ):
            sys.exit(f"{check} differs from the committed reference")
        logging.info("%s matches exactly", check)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
