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
test that compares them with the code).

Two rules hold for the whole document, whatever the field (_walk):
every value is text of 1 to 2,000 characters, a finite number of at most
1e15 in size, a list or an object; true and false stand only in a
target's `met`; null stands nowhere; a count (version, nseg, parent, at,
node) is a whole number; nothing is nested deeper than MAX_DEPTH, and no
list or object has more than MAX_ITEMS entries. And every name that can
become a path (the card's, a version's, a channel's and its version's)
is a name as a channel file's is: a lower-case letter, then up to 31
letters, digits or _.

Beyond that, this module checks the cell's form only: which fields it
has. What a length, a density or a rule may be is the general cell's to
check, when the cell is built, and is not checked twice.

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
MAX_ITEMS = 256  # of any list or object of a card
MAX_DEPTH = 8  # lists and objects inside each other
MAX_SIZE = 1e15  # of any number
# where a whole number must stand, and where true or false may
_COUNT = re.compile(r"version|cell\.node|cell\.sections\.\d+\.(nseg|parent|at)")
_BOOL = re.compile(r"targets\.\d+\.met")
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


class CardError(ValueError):
    """A card is refused: the card, the field, then what is wrong."""


_fields, _text, _show = (
    _channel_file._fields,
    _channel_file._text,
    _channel_file._show,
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


def _walk(x: Any, where: str = "", depth: int = 0) -> None:
    """Checks every value of a card by the rules of the module's text."""
    if isinstance(x, (dict, list)):
        if depth == MAX_DEPTH:
            raise CardError(f"{where}: is nested deeper than {MAX_DEPTH}")
        if len(x) > MAX_ITEMS:
            raise CardError(
                f"{where}: must have at most {MAX_ITEMS} entries, got {len(x)}"
            )
        for key in x if isinstance(x, dict) else ():
            if not isinstance(key, str) or not 0 < len(key) <= 2000:
                raise CardError(
                    f"{where}: the key {_show(key)} must be text of 1 to "
                    "2,000 characters"
                )
        items = x.items() if isinstance(x, dict) else enumerate(x)
        for key, y in items:
            _walk(y, f"{where}.{key}" if where else str(key), depth + 1)
    else:
        _leaf(x, where)


def _leaf(x: Any, where: str) -> None:
    """Checks one value that is no list and no object."""
    if isinstance(x, bool):
        if not _BOOL.fullmatch(where):
            raise CardError(f"{where}: must not be true or false")
    elif isinstance(x, str):
        if not 0 < len(x) <= 2000:
            raise CardError(
                f"{where}: must be text of 1 to 2,000 characters, got "
                f"{_show(x)}"
            )
    elif isinstance(x, (int, float)):
        if not abs(x) <= MAX_SIZE:  # not for NaN either
            raise CardError(
                f"{where}: must be a finite number of at most "
                f"{MAX_SIZE:g} in size, got {_show(x)}"
            )
        if _COUNT.fullmatch(where) and type(x) is not int:
            raise CardError(f"{where}: must be a whole number, got {_show(x)}")
    elif x is None:
        raise CardError(f"{where}: must not be null")
    else:  # not from JSON: given to parse()
        raise CardError(
            f"{where}: must be text, a number, a list or an object, got "
            f"{_show(x)}"
        )


def _name(x: Any, where: str) -> str:
    """Returns the name x: the only text that may become a path."""
    if not isinstance(x, str) or not _channel_file._NAME.fullmatch(x):
        raise CardError(
            f"{where}: must be a name: a lower-case letter, then up to 31 "
            f"letters, digits or _, got {_show(x)}"
        )
    return x


def _items(obj: dict, key: str, least: int = 0, where: str = "") -> list:
    """Returns the list obj[key] of `least` to MAX_ITEMS entries."""
    x = obj[key]
    if not isinstance(x, list) or not least <= len(x) <= MAX_ITEMS:
        raise CardError(
            f"{where}{key}: must be a list of {least} to {MAX_ITEMS} "
            f"entries, got {_show(x)}"
        )
    return x


def _texts(obj: dict, key: str, least: int = 0) -> tuple[str, ...]:
    """Returns the list of texts obj[key]."""
    items = _items(obj, key, least)
    return tuple(_text({i: x}, i, f"{key}.") for i, x in enumerate(items))


def _rows(
    obj: dict, key: str, needed: tuple[str, ...], where: str = ""
) -> list[dict]:
    """Returns the list of objects obj[key], each with `needed` only."""
    items = _items(obj, key, 0, where)
    allowed = () if needed else None
    return [
        _fields(x, f"{where}{key}.{i}", needed, allowed)
        for i, x in enumerate(items)
    ]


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
        for key in ("value", "why"):
            _text(row, key, f"changed.{i}.")
        for key in ("from", "to"):
            if isinstance(row[key], (dict, list)):
                raise CardError(f"changed.{i}.{key}: must be a number or text")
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


def _cell(cell: Any) -> dict[str, Any]:
    """Returns the cell: sections, or a model with settings and values."""
    _fields(cell, "cell", (), None)
    if ("sections" in cell) == ("model" in cell):
        raise CardError("cell: must have sections or model, and not both")
    if "model" in cell:
        _fields(cell, "cell", ("model", "settings", "values"))
        _channel_file._choice(cell, "model", "cell", MODELS)
        for key in ("settings", "values"):
            _fields(cell[key], f"cell.{key}", (), None)
        return cell
    _fields(cell, "cell", _CELL_NEEDED, _CELL)
    for i, section in enumerate(_items(cell, "sections", 1, "cell.")):
        _fields(section, f"cell.sections.{i}", (), None)
    channels = (
        _rows(cell, "channels", (), "cell.") if "channels" in cell else []
    )
    for i, channel in enumerate(channels):
        where = f"cell.channels.{i}"
        _name(
            _fields(channel, where, ("channel",), None)["channel"],
            f"{where}.channel",
        )
        if "version" in channel:
            _name(channel["version"], f"{where}.version")
    return cell


def _card(data: Any) -> Card:
    """Returns the card of what a file holds."""
    _fields(data, "", _NEEDED, _TEXTS + _LISTS + _OTHER)
    _walk(data)
    if data["format"] != FORMAT or data["version"] != VERSION:
        raise CardError(
            f"format: must be {FORMAT!r} with version {VERSION}, got "
            f"{_show((data['format'], data['version']))}"
        )
    name = _name(data["name"], "name")
    citation, doi = _paper(data["paper"])
    level = _channel_file._choice(data, "level", "", LEVELS)
    versions = {}
    if "versions" in data:
        versions = _channel_file._named(data["versions"], "versions")
        for key in versions:
            _text(versions, key, "versions.")
        _channel_file._choice(data, "default", "", versions)
    elif "default" in data:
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
