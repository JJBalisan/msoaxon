"""Model cards: what a model is, where it is from, how far checked (#624).

The public names are in msoaxon.cards; this is the reader. A card is
strict JSON, read as a channel file is (_channel_file), one model:

    format, version   "msoaxon-model-card" and 1
    name, title       the name a model is found by, and one line on it
    paper             citation and doi
    sources           one or more, each with `what` (the text or code,
                      and the place in it), `licence` (its own) and
                      `read`: "yes", "part" or "no"
    level             how far the default version was checked (LEVELS)
    versions          one or more, by name; `default` names the one a
                      cell is made of

A version is one complete model:

    cell              the cell as plain data, in one of three forms
    changed           every value that is not the source's: value, from,
                      to, why. An empty list says that none is.
    about             one line on the version (may be left out)
    readings          what the source leaves open and the version chose
    targets           what, accepted, value, met (true or false), and
                      `protocol`: how the value was got (may be left out)

A card without paper or sources, or with a source without a licence, is
refused, as is any unknown field. These may be left out of a card:

    erratum           what was found, and when it was looked for
    measured          what, how: how each number of the card was measured
    parity            what the model was compared with, and where
    not_built         the parts of the source's model that are not here
    notes             anything else

The cell is either the keywords that msoaxon.Cell takes (a form of
`sections` with Ra, cm, g_pas and e_pas, or a form of whole
`compartments` with `links`, where a section or compartment may have a
`name` for people only), or, for a model that is a class of msoaxon,
`model` (its class), `settings` (its keywords) and `values` (its
numbers, by name, for a reader and for the test that compares them with
the code).

Two rules hold for the whole document, whatever the field (_walk): every
value is text of 1 to 2,000 characters, a finite number of at most 1e15
in size, a list or an object; true and false stand only in a target's
`met`; null stands nowhere; a count (version, nseg, parent, at, node,
and a link's from and to) is a whole number; nothing is nested deeper
than MAX_DEPTH, and no list or object has more than MAX_ITEMS entries.
And every name that can become a path (the card's, a version's, a
channel's and its version's) is a name as a channel file's is: a
lower-case letter, then up to 31 letters, digits or _.

Beyond that, this module checks the cell's form only: which fields it
has. What a length, a density or a rule may be is the general cell's to
check, when the cell is built, and is not checked twice.

The levels, each with the ones before it, are of the default version:

    values    every value is from the sources, and `changed` is complete
    runs      the cell runs and rests; finer compartments and a smaller
              tolerance do not move its numbers
    targets   it names at least one target, and each is met
    parity    it gives what another implementation gives; `parity` says
              which, and where that is tested

A card whose default version has a target that is not met cannot be at
"targets" or above. A card at "parity" may have no target.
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
READ = ("yes", "part", "no")
MAX_ITEMS = 256  # of any list or object of a card
MAX_DEPTH = 10  # lists and objects inside each other
MAX_SIZE = 1e15  # of any number
FOLDER = pathlib.Path(__file__).parent / "data" / "cards"
# where a whole number must stand, and where true or false may
_IN = r"versions\.[^.]+\."
_COUNT = re.compile(
    rf"version|{_IN}cell\.(node|sections\.\d+\.(nseg|parent|at)"
    rf"|links\.\d+\.(from|to))"
)
_BOOL = re.compile(rf"{_IN}targets\.\d+\.met")
_DOI = re.compile(r"10\.\d{4,9}/\S+")
_NEEDED = (
    "format",
    "version",
    "name",
    "title",
    "paper",
    "sources",
    "level",
    "versions",
    "default",
)
_TEXTS = ("erratum", "parity", "notes")
# msoaxon.Cell's keywords, without tol, which is the solver's
_SHARED = ("channels", "ena", "ek", "celsius", "v0", "node", "hold")
_SECTIONS = ("sections", "Ra", "cm", "g_pas", "e_pas", *_SHARED)
_COMPARTMENTS = ("compartments", "links", *_SHARED)
_CELL = (*_SECTIONS, "compartments", "links")
_CELL_NEEDED = ("sections", "Ra", "cm", "g_pas", "e_pas", "v0")
_COMPARTMENTS_NEEDED = ("compartments", "links", "v0")
_TARGET = ("what", "accepted", "value", "met")


class CardError(ValueError):
    """A card is refused: the card, the field, then what is wrong."""


_fields, _text, _show = (
    _channel_file._fields,
    _channel_file._text,
    _channel_file._show,
)


@dataclasses.dataclass(frozen=True)
class Source:
    """One text or piece of code that values were taken from.

    Attributes:
        what: The source, and the place in it.
        licence: Its licence.
        read: "yes", "part" or "no": how much of it was read.
    """

    what: str
    licence: str
    read: str


@dataclasses.dataclass(frozen=True)
class Target:
    """One number of the source that the model was compared with.

    Attributes:
        what: The number, with its unit.
        accepted: The range that counts as met.
        value: What the model gives.
        met: Whether that is within the range.
        protocol: How the value was got; "" if the card does not say.
    """

    what: str
    accepted: str
    value: str
    met: bool
    protocol: str = ""


@dataclasses.dataclass(frozen=True)
class Version:
    """One complete model of a card. The fields are the file's."""

    cell: dict[str, Any]
    changed: tuple[dict[str, Any], ...]
    about: str = ""
    readings: tuple[str, ...] = ()
    targets: tuple[Target, ...] = ()


@dataclasses.dataclass(frozen=True)
class Card:
    """One checked model card.

    It has the file's name, title, sources, level, versions and default.
    citation and doi are the file's `paper`. Each source has what,
    licence and read ("yes", "part" or "no"). Each version has cell,
    changed, about, readings and targets.

    What the file may leave out is empty here: erratum, parity and notes
    are then "", and measured and not_built are ().
    """

    name: str
    title: str
    citation: str
    doi: str
    sources: tuple[Source, ...]
    level: str
    versions: dict[str, Version]
    default: str
    erratum: str = ""
    measured: tuple[dict[str, str], ...] = ()
    parity: str = ""
    not_built: tuple[str, ...] = ()
    notes: str = ""

    @property
    def cell(self) -> dict[str, Any]:
        """The cell of the default version."""
        return self.versions[self.default].cell

    @property
    def changed(self) -> tuple[dict[str, Any], ...]:
        """The changed values of the default version."""
        return self.versions[self.default].changed

    @property
    def targets(self) -> tuple[Target, ...]:
        """The targets of the default version."""
        return self.versions[self.default].targets

    def at_least(self, level: str) -> bool:
        """Returns whether the card's level is `level` or above.

        Raises:
            ValueError: If `level` is none of LEVELS.
        """
        if type(level) is not str or level not in LEVELS:
            raise ValueError(
                f"level must be one of {', '.join(LEVELS)}, got {level!r}"
            )
        return LEVELS.index(self.level) >= LEVELS.index(level)


# public as msoaxon.cards.Card and CardError: a pickle and a traceback
# name them so
Card.__module__ = CardError.__module__ = "msoaxon.cards"


def _walk(x: Any, where: str = "", depth: int = 0) -> None:
    """Checks every value of a card by the rules of the module's text."""
    if not isinstance(x, (dict, list)):
        _leaf(x, where)
        return
    if depth == MAX_DEPTH:
        raise CardError(f"{where}: is nested deeper than {MAX_DEPTH}")
    if len(x) > MAX_ITEMS:
        raise CardError(
            f"{where}: must have at most {MAX_ITEMS} entries, got {len(x)}"
        )
    for key in x if isinstance(x, dict) else ():
        if not isinstance(key, str) or not 0 < len(key) <= 2000:
            raise CardError(
                f"{where}: the key {_show(key)} must be text of 1 to 2,000 "
                "characters"
            )
    for key, y in x.items() if isinstance(x, dict) else enumerate(x):
        _walk(y, f"{where}.{key}" if where else str(key), depth + 1)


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


def _items(obj: dict, key: str, where: str = "", least: int = 0) -> list:
    """Returns the list obj[key] of `least` to MAX_ITEMS entries."""
    x = obj[key]
    if not isinstance(x, list) or not least <= len(x) <= MAX_ITEMS:
        raise CardError(
            f"{where}{key}: must be a list of {least} to {MAX_ITEMS} "
            f"entries, got {_show(x)}"
        )
    return x


def _texts(obj: dict, key: str, where: str = "") -> tuple[str, ...]:
    """Returns the list of texts obj[key], or () if it is not there."""
    items = _items(obj, key, where) if key in obj else []
    return tuple(
        _text({i: x}, i, f"{where}{key}.") for i, x in enumerate(items)
    )


def _rows(
    obj: dict,
    key: str,
    where: str = "",
    needed: tuple[str, ...] | None = None,
    allowed: tuple[str, ...] = (),
) -> list[dict]:
    """Returns the list of objects obj[key], or [] if it is not there.

    Each has the fields `needed` and no more than `allowed`; with needed
    None it may have any field.
    """
    items = _items(obj, key, where) if key in obj else []
    if needed is None:
        needed, allowed = (), None
    for i, row in enumerate(items):
        _fields(row, f"{where}{key}.{i}", needed, allowed)
        for name in needed:
            if name != "met" and isinstance(row[name], (dict, list)):
                raise CardError(
                    f"{where}{key}.{i}.{name}: must be text or a number"
                )
    return items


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


def _sources(data: dict) -> tuple[Source, ...]:
    """Returns the sources: one or more, each with its licence."""
    _items(data, "sources", least=1)
    rows = _rows(data, "sources", "", ("what", "licence", "read"))
    for i, row in enumerate(rows):
        _channel_file._choice(row, "read", f"sources.{i}", READ)
        for key in ("what", "licence"):
            _text(row, key, f"sources.{i}.")
    return tuple(Source(**row) for row in rows)


def _targets(version: dict, where: str) -> tuple[Target, ...]:
    """Returns the targets of a version."""
    rows = _rows(version, "targets", where, _TARGET, ("protocol",))
    for i, row in enumerate(rows):
        if not isinstance(row["met"], bool):
            raise CardError(f"{where}targets.{i}.met: must be true or false")
        for key in row:
            if key != "met":
                _text(row, key, f"{where}targets.{i}.")
    return tuple(Target(**row) for row in rows)


def _cell(cell: Any, where: str) -> dict[str, Any]:
    """Returns the cell: sections, whole compartments, or a model class."""
    _fields(cell, where, (), None)
    forms = [k for k in ("sections", "compartments", "model") if k in cell]
    if len(forms) != 1:
        raise CardError(
            f"{where}: must have sections, compartments or model, and only one"
        )
    if "model" in cell:
        _fields(cell, where, ("model", "settings", "values"))
        _channel_file._choice(cell, "model", where, MODELS)
        for key in ("settings", "values"):
            _fields(cell[key], f"{where}.{key}", (), None)
        return cell
    if "sections" in cell:
        _fields(cell, where, _CELL_NEEDED, _SECTIONS)
        _items(cell, "sections", f"{where}.", 1)
        for i, section in enumerate(_rows(cell, "sections", f"{where}.")):
            if "name" in section:
                _text(section, "name", f"{where}.sections.{i}.")
    else:
        _fields(cell, where, _COMPARTMENTS_NEEDED, _COMPARTMENTS)
        _items(cell, "compartments", f"{where}.", 1)
        for i, comp in enumerate(_rows(cell, "compartments", f"{where}.")):
            if "name" in comp:
                _text(comp, "name", f"{where}.compartments.{i}.")
        _rows(cell, "links", f"{where}.")
    for i, channel in enumerate(_rows(cell, "channels", f"{where}.")):
        at = f"{where}.channels.{i}"
        _fields(channel, at, ("channel",), None)
        _name(channel["channel"], f"{at}.channel")
        if "version" in channel:
            _name(channel["version"], f"{at}.version")
    return cell


def _version(obj: Any, where: str) -> Version:
    """Returns one version of a card; `where` ends with a full stop."""
    allowed = ("about", "readings", "targets")
    _fields(obj, where[:-1], ("cell", "changed"), allowed)
    changed = _rows(obj, "changed", where, ("value", "from", "to", "why"))
    for i, row in enumerate(changed):
        for key in ("value", "why"):
            _text(row, key, f"{where}changed.{i}.")
    return Version(
        cell=_cell(obj["cell"], f"{where}cell"),
        changed=tuple(changed),
        about=_text(obj, "about", where) if "about" in obj else "",
        readings=_texts(obj, "readings", where),
        targets=_targets(obj, where),
    )


def _level(data: dict, default: Version) -> str:
    """Returns the card's level, which the default's targets allow."""
    level = _channel_file._choice(data, "level", "", LEVELS)
    if level == "targets" and not default.targets:
        raise CardError("level: 'targets' needs at least one target")
    if level == "parity" and "parity" not in data:
        raise CardError("parity: missing: level 'parity' needs it")
    for i, target in enumerate(default.targets):
        if LEVELS.index(level) >= LEVELS.index("targets") and not target.met:
            raise CardError(
                f"level: {level!r} is refused while target {i} of the "
                f"default version ({target.what}) is not met; the highest "
                "is 'runs'"
            )
    return level


def _card(data: Any) -> Card:
    """Returns the card of what a file holds."""
    _fields(data, "", _NEEDED, (*_TEXTS, "measured", "not_built"))
    _walk(data)
    if data["format"] != FORMAT or data["version"] != VERSION:
        raise CardError(
            f"format: must be {FORMAT!r} with version {VERSION}, got "
            f"{_show((data['format'], data['version']))}"
        )
    citation, doi = _paper(data["paper"])
    named = _channel_file._named(data["versions"], "versions")
    default = _channel_file._choice(data, "default", "", named)
    versions = {
        key: _version(version, f"versions.{key}.")
        for key, version in named.items()
    }
    measured = _rows(data, "measured", "", ("what", "how"))
    for i, row in enumerate(measured):
        for key in row:
            _text(row, key, f"measured.{i}.")
    return Card(
        name=_name(data["name"], "name"),
        title=_text(data, "title", ""),
        citation=citation,
        doi=doi,
        sources=_sources(data),
        level=_level(data, versions[default]),
        versions=versions,
        default=default,
        measured=tuple(measured),
        not_built=_texts(data, "not_built"),
        **{k: _text(data, k, "") for k in _TEXTS if k in data},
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
        path: The file, strict JSON as _channel_file.load takes it. Its
            name without ".json" must be the card's `name`.

    Raises:
        CardError: If it is not such a file, or as parse.
    """
    path = pathlib.Path(path)
    with path.open("rb") as file:
        raw = file.read(_channel_file.MAX_BYTES + 1)
    try:
        data = _channel_file._decode(raw, path.name)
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
    if type(name) is not str or name not in names():
        raise ValueError(
            f"no model card {name!r}; there are {', '.join(names())}"
        )
    return load(FOLDER / f"{name}.json")
