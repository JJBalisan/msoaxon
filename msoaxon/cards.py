"""Model cards: what each model of msoaxon is and how far it was checked.

A model card is strict JSON that holds one model: the paper it is from,
its sources with their licences, its versions (each a complete cell, the
values that are not the source's, and its targets) and the level to which
the default version was checked.

    from msoaxon import cards

    cards.names()                  # ('multi', 'two')
    card = cards.get("multi")      # the card of a model that msoaxon has
    mine = cards.load("mine.json")  # your own file, checked the same way

    card.title, card.citation, card.doi, card.level
    card.sources                   # each with what, licence and read
    list(card.versions)            # card.default names one
    card.cell, card.changed, card.targets   # of the default version
    card.at_least("targets")

    msoaxon.get_model("multi")     # the model itself: msoaxon.Multi

get_model gives the class for "multi" and "two", and a msoaxon.Cell for
any other card.

The levels, each with the ones before it: "values", "runs", "targets" and
"parity".

A file that is not as the format says is refused with a CardError, which
is a ValueError. Its message names the file and the place in it, as
"mine.json: versions.fit.targets.0.met: must be true or false".
"""

import os
from typing import Any

from msoaxon import _card, _cell, models

Card = _card.Card
CardError = _card.CardError

__all__ = ["Card", "CardError", "get", "get_model", "load", "names"]

# the models that are classes of msoaxon, by their card's name
_CLASSES = {"multi": models.Multi, "two": models.Two}


def load(path: str | os.PathLike[str]) -> Card:
    """Reads and checks a model card of your own.

    Args:
        path: The file: JSON in UTF-8 of at most 65,536 bytes, in which
            no key is there twice and no number is NaN or infinite. Its
            name without the ending (as ".json") must be the card's
            `name`.

    Returns:
        The card.

    Raises:
        CardError: If it is not such a file, or its content is not as
            the format says. The message names the file and the place.
        OSError: If the file cannot be read.
    """
    return _card.load(path)


def names() -> tuple[str, ...]:
    """Returns the names of the models that msoaxon has a card of, sorted."""
    return _card.names()


def get(name: str) -> Card:
    """Returns the card of one of msoaxon's models, read and checked anew.

    Args:
        name: One of names().

    Raises:
        ValueError: For a name that is none of them.
        CardError: If the file in the installed package is damaged.
    """
    if type(name) is not str or name not in names():
        raise ValueError(
            f"msoaxon has no model card {name!r}: it has "
            f"{', '.join(names())}. Your own file: cards.load(path)"
        )
    return _card.get(name)


def get_model(name: str) -> Any:
    """Returns the model that a card of msoaxon describes.

    For "multi" and "two" that is the class, msoaxon.Multi or msoaxon.Two:
    call it as before, as get_model("multi")(). For any other card it is
    a msoaxon.Cell, made from the cell of the card's default version. It
    is also msoaxon.get_model.

    Args:
        name: One of names().

    Returns:
        The class of the model, or its Cell.

    Raises:
        ValueError: For a name that is none of names().
        ValueError, TypeError: For a card whose cell msoaxon.Cell
            refuses, in Cell's own words.
        CardError: If the file in the installed package is damaged.
    """
    card = get(name)
    if card.name in _CLASSES:
        return _CLASSES[card.name]
    if "sections" in card.cell:
        sections = [  # a section's name is for people only
            {key: value for key, value in section.items() if key != "name"}
            for section in card.cell["sections"]
        ]
        return _cell.Cell(**{**card.cell, "sections": sections})
    if "compartments" in card.cell:
        compartments = [  # a compartment's name is for people only
            {key: value for key, value in comp.items() if key != "name"}
            for comp in card.cell["compartments"]
        ]
        return _cell.Cell(**{**card.cell, "compartments": compartments})
    raise ValueError(
        f"the model card {card.name!r} must hold a cell of sections or "
        f"compartments: only {', '.join(_CLASSES)} are classes of msoaxon"
    )
