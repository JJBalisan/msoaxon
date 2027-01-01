"""msoaxon.cards: the public names of the model cards (#624)."""

import json

import pytest

import msoaxon
from msoaxon import _card, cards


def test_public_names():
    assert cards.__all__ == ["Card", "CardError", "get", "load", "names"]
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
