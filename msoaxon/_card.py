"""Model cards: what a model is, where it is from, how far checked (#624).

Private: no name here is public before the general cell is (#622). A card
is strict JSON, read as a channel file is (_channel_file), one model:

    format, version   "msoaxon-model-card" and 1
    name, title       the name a model is found by, and one line on it
    paper             citation and doi
    licence           the licence of the source the values were taken from
    sources           one or more texts: where the values are from, and
                      which text was read (journal, manuscript, code)
    level             how far the model was checked, one of LEVELS
    changed           every value that is not the source's: value, from,
                      to, why. An empty list says that none is.
    cell              the cell as plain data, in one of two forms

A card without paper, licence or sources is refused, as is any unknown
field. These may be left out:

    erratum           what was found, and when it was looked for
    versions, default each version with one line, and the one a cell gets
    readings          what the source leaves open and the card chose
    measured          what, how: how each number of the card was measured
    targets           what, accepted, value, met (true or false)
    parity            what the model was compared with, and where
    not_built         the parts of the source's model that are not here
    notes             anything else

The cell is either the keywords that msoaxon's general cell will take
(`sections` and the names of _CELL, NEURON's names and units), or, for a
model that is a class of msoaxon, `model` (its class), `settings` (its
keywords) and `values` (its numbers, by name, for a reader and for the
test that compares them with the code). This module checks the cell's
form only; the cell's own checks are the general cell's.

The levels, each with the ones before it:

    values    every value is from the sources, and `changed` is complete
    runs      the cell runs and rests; finer compartments and a smaller
              tolerance do not move its numbers
    targets   the card names at least one target, and each is met
    parity    it gives what another implementation gives; `parity` says
              which, and where that is tested

A card with a target that is not met cannot be at "targets" or above. A
card at "parity" may have no target.
"""

import dataclasses
import pathlib
import re
from typing import Any

from msoaxon import _channel_file, _checks

FORMAT = "msoaxon-model-card"
VERSION = 1
LEVELS = ("values", "runs", "targets", "parity")
MODELS = ("Multi", "Two")
MAX_ITEMS = 64  # of any list of a card
FOLDER = pathlib.Path(__file__).parent / "data" / "cards"
_DOI = re.compile(r"10\.\d{4,9}/\S+")
_NEEDED = (
    "format",
    "version",
    "name",
    "title",
    "paper",
    "licence",
    "sources",
    "level",
    "changed",
    "cell",
)
_TEXTS = ("erratum", "default", "parity", "notes")
_LISTS = ("readings", "not_built")
_OTHER = ("versions", "measured", "targets")
# the general cell's keywords (plan of #622, section 2)
_CELL = (
    "sections",
    "Ra",
    "cm",
    "g_pas",
    "e_pas",
    "channels",
    "ena",
    "ek",
    "celsius",
    "v0",
    "node",
    "hold",
    "spike",
)
_CELL_NEEDED = ("sections", "Ra", "cm", "g_pas", "e_pas", "v0")
_SIZE = (1e-9, 1e9)


class CardError(ValueError):
    """A card is refused: the card, the field, then what is wrong."""


_fields, _text, _number = (
    _channel_file._fields,
    _channel_file._text,
    _channel_file._number,
)


@dataclasses.dataclass(frozen=True)
class Target:
    """One number of the source that the model was compared with.

    Attributes:
        what: The number, with its unit.
        accepted: The range that counts as met.
        value: What the model gives.
        met: Whether that is within the range.
    """

    what: str
    accepted: str
    value: str
    met: bool


@dataclasses.dataclass(frozen=True)
class Card:
    """One checked card. The fields are the file's (see the module)."""

    name: str
    title: str
    citation: str
    doi: str
    licence: str
    sources: tuple[str, ...]
    level: str
    changed: tuple[dict[str, Any], ...]
    cell: dict[str, Any]
    erratum: str = ""
    versions: dict[str, str] = dataclasses.field(default_factory=dict)
    default: str = ""
    readings: tuple[str, ...] = ()
    measured: tuple[dict[str, str], ...] = ()
    targets: tuple[Target, ...] = ()
    parity: str = ""
    not_built: tuple[str, ...] = ()
    notes: str = ""

    def at_least(self, level: str) -> bool:
        """Returns whether the card's level is `level` or above."""
        return LEVELS.index(self.level) >= LEVELS.index(level)


def _items(obj: dict, key: str, least: int = 0) -> list:
    """Returns the list obj[key] of `least` to MAX_ITEMS entries."""
    x = obj[key]
    if not isinstance(x, list) or not least <= len(x) <= MAX_ITEMS:
        raise CardError(
            f"{key}: must be a list of {least} to {MAX_ITEMS} entries, got "
            f"{_channel_file._show(x)}"
        )
    return x


def _texts(obj: dict, key: str, least: int = 0) -> tuple[str, ...]:
    """Returns the list of texts obj[key]."""
    items = _items(obj, key, least)
    return tuple(_text({i: x}, i, f"{key}.") for i, x in enumerate(items))


def _rows(obj: dict, key: str, needed: tuple[str, ...]) -> list[dict]:
    """Returns the list of objects obj[key], each with `needed` only."""
    items = _items(obj, key)
    return [_fields(x, f"{key}.{i}", needed) for i, x in enumerate(items)]


def _paper(obj: Any) -> tuple[str, str]:
    """Returns the citation and the DOI of the object `paper`."""
    _fields(obj, "paper", ("citation", "doi"))
    doi = _text(obj, "doi", "paper.")
    if not _DOI.fullmatch(doi):
        raise CardError(
            f"paper.doi: must be a DOI such as 10.1000/xyz, without "
            f"https://doi.org/, got {doi!r}"
        )
    return _text(obj, "citation", "paper."), doi


def _changed(data: dict) -> tuple[dict[str, Any], ...]:
    """Returns the changed values: each has value, from, to and why."""
    rows = _rows(data, "changed", ("value", "from", "to", "why"))
    for i, row in enumerate(rows):
        where = f"changed.{i}."
        _text(row, "value", where)
        _text(row, "why", where)
        for key in ("from", "to"):
            if isinstance(row[key], bool) or not isinstance(
                row[key], (int, float, str)
            ):
                raise CardError(f"{where}{key}: must be a number or text")
    return tuple(rows)


def _targets(data: dict, level: str) -> tuple[Target, ...]:
    """Returns the targets; an unmet one keeps the level below "targets"."""
    keys = ("what", "accepted", "value", "met")
    rows = _rows(data, "targets", keys) if "targets" in data else []
    for i, row in enumerate(rows):
        for key in keys[:3]:
            _text(row, key, f"targets.{i}.")
        if not isinstance(row["met"], bool):
            raise CardError(f"targets.{i}.met: must be true or false")
    high = LEVELS.index(level) >= LEVELS.index("targets")
    if level == "targets" and not rows:
        raise CardError("level: 'targets' needs at least one target")
    for i, row in enumerate(rows):
        if high and not row["met"]:
            raise CardError(
                f"level: {level!r} is refused while targets.{i} "
                f"({row['what']}) is not met; the highest is 'runs'"
            )
    return tuple(Target(**row) for row in rows)


def _sections(cell: dict) -> None:
    """Checks the form of a cell that is written as sections."""
    _fields(cell, "cell", _CELL_NEEDED, _CELL)
    for i, section in enumerate(_items(cell, "sections", 1)):
        where = f"cell.sections.{i}"
        _fields(section, where, ("L", "diam", "nseg"), ("role", "parent", "at"))
        for key in ("L", "diam", "nseg"):
            _number(section[key], f"{where}.{key}", _SIZE)
    for i, channel in enumerate(cell.get("channels", [])):
        where = f"cell.channels.{i}"
        _fields(channel, where, ("channel",), ("version", "gbar", "g", "role"))
        _text(channel, "channel", f"{where}.")
        if ("gbar" in channel) == ("g" in channel):
            raise CardError(f"{where}: must have gbar or g, and not both")


def _cell(cell: Any) -> dict[str, Any]:
    """Returns the cell: sections, or a model with settings and values."""
    _fields(cell, "cell", (), None)
    if ("sections" in cell) == ("model" in cell):
        raise CardError("cell: must have sections or model, and not both")
    if "sections" in cell:
        _sections(cell)
        return cell
    _fields(cell, "cell", ("model", "settings", "values"))
    _channel_file._choice(cell, "model", "cell", MODELS)
    _fields(cell["settings"], "cell.settings", (), None)
    for key, x in _fields(cell["values"], "cell.values", (), None).items():
        one = x if isinstance(x, list) else [x]
        for y in one:
            if y is not None and not isinstance(y, (str, int, float)):
                raise CardError(
                    f"cell.values.{key}: must be a number, text, null or "
                    "a list of them"
                )
    return cell


def _card(data: Any) -> Card:
    """Returns the card of what a file holds."""
    _fields(data, "", _NEEDED, _TEXTS + _LISTS + _OTHER)
    if data["format"] != FORMAT or data["version"] != VERSION:
        raise CardError(
            f"format: must be {FORMAT!r} with version {VERSION}, got "
            f"{_channel_file._show((data['format'], data['version']))}"
        )
    name = _text(data, "name", "")
    if not _channel_file._NAME.fullmatch(name):
        raise CardError(
            "name: must be a lower-case letter, then up to 31 letters, "
            "digits or _"
        )
    citation, doi = _paper(data["paper"])
    level = _channel_file._choice(data, "level", "", LEVELS)
    versions = _fields(data.get("versions", {}), "versions", (), None)
    for key in versions:
        _text(versions, key, "versions.")
    if versions and data.get("default") not in versions:
        raise CardError(
            f"default: must be one of the versions ({', '.join(versions)})"
        )
    if "default" in data and not versions:
        raise CardError("default: needs versions")
    measured = []
    if "measured" in data:
        measured = _rows(data, "measured", ("what", "how"))
    for i, row in enumerate(measured):
        for key in row:
            _text(row, key, f"measured.{i}.")
    if level == "parity" and "parity" not in data:
        raise CardError("parity: missing: level 'parity' needs it")
    return Card(
        name=name,
        title=_text(data, "title", ""),
        citation=citation,
        doi=doi,
        licence=_text(data, "licence", ""),
        sources=_texts(data, "sources", 1),
        level=level,
        changed=_changed(data),
        cell=_cell(data["cell"]),
        versions=dict(versions),
        measured=tuple(measured),
        targets=_targets(data, level),
        **{k: _text(data, k, "") for k in _TEXTS if k in data},
        **{k: _texts(data, k) for k in _LISTS if k in data},
    )


def parse(data: Any, name: str = "card") -> Card:
    """Checks the content of a card.

    Args:
        data: What json.load returned.
        name: The card's file name, for the messages.

    Returns:
        The card.

    Raises:
        CardError: If anything in it is not as the format says; the
            message names the card, the field and what is wrong.
    """
    try:
        return _card(data)
    except (CardError, _channel_file.ChannelFileError) as error:
        _checks.let_handlers_pass()
        text = str(error).removeprefix(": ").removeprefix(".")
        raise CardError(f"{name}: {text}") from None


def load(path: str | pathlib.Path) -> Card:
    """Reads and checks a card.

    Args:
        path: The file, strict JSON as _channel_file._read takes it. Its
            name without ".json" must be the card's `name`.

    Raises:
        CardError: If it is not such a file, or as parse.
    """
    path = pathlib.Path(path)
    try:
        data = _channel_file._read(path)
    except _channel_file.ChannelFileError as error:
        _checks.let_handlers_pass()
        raise CardError(str(error)) from None
    card = parse(data, path.name)
    if card.name != path.stem:
        raise CardError(
            f"{path.name}: name: must be the file's, {path.stem!r}, got "
            f"{card.name!r}"
        )
    return card


def names() -> tuple[str, ...]:
    """Returns the names of the cards that msoaxon has, sorted."""
    return tuple(sorted(path.stem for path in FOLDER.glob("*.json")))


def get(name: str) -> Card:
    """Returns the card of one of msoaxon's models.

    Raises:
        ValueError: For a name that is not one of names().
        CardError: If the card's file is refused.
    """
    if name not in names():
        raise ValueError(
            f"no model card {name!r}; there are {', '.join(names())}"
        )
    return load(FOLDER / f"{name}.json")
