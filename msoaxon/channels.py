"""Ion channels as files: the ones msoaxon ships, and your own.

A channel file is strict JSON that holds one ion channel: its gates, their
steady states and time constants as functions of the voltage, its open
fraction, the paper the numbers are from and the licence of the file.

    from msoaxon import channels

    channels.names()              # ('ih', 'ih_khurana_2011', 'kht', ...)
    klt = channels.get("klt")     # a channel that msoaxon ships
    kx = channels.load("kx.json")  # your own file, checked the same way

    klt.ion, klt.source, klt.licence
    list(klt.versions)            # ['code']; klt.default names one
    gate = klt.version().gates["w"]
    gate.inf(-60.0), gate.tau_ms(-60.0)

The format, field by field, with a file to copy, is in the docs: "Write
a channel file" (docs/channel-files.md). In short: a file has format
("msoaxon-channel"), version (1), name, ion ("na", "k", or "nonspecific"
with reversal_mv), source, default and versions, and may have notes,
licence and why. A version has gates and open, a list of {weight,
powers}. A gate has a mode, "inf_tau", "inf_rates" or "alpha_beta", whose
fields are functions of the voltage: "constant", "sigmoid",
"exponential", "linoid" or "gaussian". The files that msoaxon ships are
examples: they are in the folder data/channels of the package.

A file that is not as the format says is refused with a ChannelFileError,
which is a ValueError. Its message names the file and the place in it, as
"kx.json: versions.fit.gates.n.inf.slope_mv: must be between ...".

A Channel is plain data: two are equal when their content is, they can be
keys of a dict, and they can be pickled. It cannot be changed, and neither
can a mapping inside it: each is a dict that refuses a change. For another
channel, load another file or use dataclasses.replace.
"""

import os
from importlib import resources
from typing import Any

from msoaxon import _channel_file

Channel = _channel_file.Channel
ChannelFileError = _channel_file.ChannelFileError

__all__ = ["Channel", "ChannelFileError", "get", "load", "names"]


def load(path: str | os.PathLike[str]) -> Channel:
    """Reads and checks a channel file of your own.

    Args:
        path: The file: JSON in UTF-8 of at most 65,536 bytes, in which
            no key is there twice and no number is NaN or infinite.

    Returns:
        The channel.

    Raises:
        ChannelFileError: If it is not such a file, or its content is not
            as the format says. The message names the file and the place.
        OSError: If the file cannot be read.
    """
    return _channel_file.load(path)


def _folder() -> Any:
    """The folder of the files in the installed package."""
    return resources.files("msoaxon") / "data" / "channels"


def names() -> tuple[str, ...]:
    """Returns the names of the channels that msoaxon ships, sorted."""
    found = (item.name for item in _folder().iterdir())
    return tuple(sorted(n[:-5] for n in found if n.endswith(".json")))


def get(name: str) -> Channel:
    """Returns a channel that msoaxon ships, read and checked anew.

    Args:
        name: One of names().

    Raises:
        ValueError: For a name that is none of them.
        ChannelFileError: If the file in the installed package is damaged.
    """
    if type(name) is not str or name not in names():
        raise ValueError(
            f"msoaxon ships no channel {name!r}: it has "
            f"{', '.join(names())}. Your own file: channels.load(path)"
        )
    file = f"{name}.json"
    return _channel_file.read((_folder() / file).read_bytes(), file)
