"""The dicts of msoaxon's own modules, for what asks whether a name is theirs.

Each module that holds quantities puts its dict here as it is imported
(register). batch_part asks these, and nothing else, whether a function
is msoaxon's: it reads sys.modules at no time for that, so nothing that
another thread or a finalizer imports can disturb it.
"""

import sys
from typing import Any

NAMESPACES: list[dict[str, Any]] = []


def register(module: str) -> None:
    """Notes the dict of `module` (msoaxon.x) in NAMESPACES, once.

    Called by the module while it is imported, the only time sys.modules
    is read (one lookup, no scan). A reload gives the same dict, and it is
    not added twice: by identity, since == would compare the contents.
    """
    found = sys.modules.get(module)
    if found is None:
        return
    namespace = vars(found)
    if not any(held is namespace for held in NAMESPACES):
        NAMESPACES.append(namespace)
