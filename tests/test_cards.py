"""msoaxon.cards: the public names of the model cards (#624)."""

import dataclasses
import json
import pickle

import pytest

import msoaxon
from msoaxon import _card, cards


def test_public_names():
    assert cards.__all__ == [
        "Card",
        "CardError",
        "get",
        "get_model",
        "load",
        "names",
    ]
    assert cards.Card is _card.Card
    assert cards.CardError is _card.CardError
    assert issubclass(cards.CardError, ValueError)
    assert "cards" not in msoaxon.__all__  # as msoaxon.channels


def test_names_and_get():
    assert cards.names() == ("multi", "two")
    for name in cards.names():
        card = cards.get(name)
        assert isinstance(card, cards.Card) and card.name == name
        assert card == _card.get(name)


@pytest.mark.parametrize("name", ["three", "", None, 1, ["multi"], "MULTI"])
def test_get_refuses_other_names(name):
    with pytest.raises(ValueError, match="multi, two") as caught:
        cards.get(name)
    assert not isinstance(caught.value, cards.CardError)


def test_load_reads_a_file_of_your_own(tmp_path):
    data = json.loads((_card.FOLDER / "two.json").read_text(encoding="utf-8"))
    data["name"] = "mine"
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cards.load(path).name == "mine"
    assert cards.load(str(path)) == cards.load(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(cards.CardError, match=r"mine\.json: is not JSON"):
        cards.load(path)
    with pytest.raises(OSError):
        cards.load(tmp_path / "none.json")


def test_get_model_returns_the_class_of_a_card():
    # the owner, 1 January 2027: the classes until #634
    assert msoaxon.get_model("multi") is msoaxon.Multi
    assert msoaxon.get_model("two") is msoaxon.Two
    assert "get_model" in msoaxon.__all__
    assert msoaxon.get_model is cards.get_model


@pytest.mark.parametrize("name", ["three", "", None, 1, "Multi"])
def test_get_model_refuses_other_names(name):
    with pytest.raises(ValueError, match="multi, two"):
        msoaxon.get_model(name)


def other(monkeypatch, source="multi"):
    """Makes cards.get give a card named "other" with a shipped card's cell."""
    path = _card.FOLDER / f"{source}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    card = _card.parse({**data, "name": "other"}, "other.json")
    monkeypatch.setattr(cards, "get", lambda name: card)
    return card


def test_get_model_makes_a_cell_of_a_card_of_sections(monkeypatch):
    # the owner, 1 January 2027: a literature model is a Cell
    card = other(monkeypatch)
    cell = cards.get_model("other")
    assert type(cell) is msoaxon.Cell
    assert cell == msoaxon.Cell(**card.cell)
    assert cell.v0 == -68.0 and cell.node == 3 and len(cell.sections) == 45
    assert cell.ena == 69.0 and cell.ek == -90.0 and cell.celsius == 35.0
    assert cards.get_model("other") == cell  # made anew, and equal


def test_a_section_name_is_for_people_only(monkeypatch):
    card = other(monkeypatch)
    plain = msoaxon.Cell(**card.cell)
    named = json.loads(json.dumps(card.cell))
    named["sections"][0]["name"] = "soma"
    named["sections"][1]["name"] = "the tapering part"
    version = dataclasses.replace(card.versions[card.default], cell=named)
    card.versions[card.default] = version
    assert cards.get_model("other") == plain


def test_the_cards_cell_keywords_are_those_of_cell():
    names = {field.name for field in dataclasses.fields(msoaxon.Cell)}
    # tol is the solver's, not the model's: a card does not hold it
    assert set(_card._CELL) == names - {"tol"}
    assert set(_card._CELL_NEEDED) <= names


def test_get_model_refuses_a_class_without_its_name(monkeypatch):
    other(monkeypatch, "two")  # a cell of `model`, and not multi or two
    with pytest.raises(ValueError, match="'other'.*cell of sections"):
        cards.get_model("other")


def test_what_the_cell_refuses_comes_in_its_own_words(monkeypatch):
    card = other(monkeypatch)
    bad = json.loads(json.dumps(card.cell))
    bad["channels"][0]["channel"] = "kx"
    version = dataclasses.replace(card.versions[card.default], cell=bad)
    card.versions[card.default] = version
    with pytest.raises(ValueError) as caught:
        cards.get_model("other")
    with pytest.raises(ValueError) as own:
        msoaxon.Cell(**bad)
    assert "kx" in str(own.value) and str(caught.value) == str(own.value)


def test_a_card_is_named_and_pickled_as_the_public_class():
    assert cards.Card.__module__ == "msoaxon.cards"
    assert cards.CardError.__module__ == "msoaxon.cards"
    card = cards.get("two")
    assert pickle.loads(pickle.dumps(card)) == card  # noqa: S301
    assert b"msoaxon.cards" in pickle.dumps(card)
    raised = cards.CardError("x.json: name: no")
    back = pickle.loads(pickle.dumps(raised))  # noqa: S301
    assert type(back) is cards.CardError


class Named(str):
    """A text that is not exactly a str."""

    __slots__ = ()


class Equal:
    """An object that says it is equal to everything."""

    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("multi")

    def __str__(self):
        return "multi"


@pytest.mark.parametrize("name", [Named("multi"), Equal()])
@pytest.mark.parametrize("get", [cards.get, cards.get_model])
def test_a_name_is_a_plain_str(get, name):
    with pytest.raises(ValueError, match="multi, two"):
        get(name)
