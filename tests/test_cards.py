"""msoaxon.cards: the public names of the model cards (#624)."""

import json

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
    for name in cards.names():
        model = msoaxon.get_model(name)
        assert model.__name__ == cards.get(name).cell["model"]


@pytest.mark.parametrize("name", ["three", "", None, 1, "Multi"])
def test_get_model_refuses_other_names(name):
    with pytest.raises(ValueError, match="multi, two"):
        msoaxon.get_model(name)


def test_get_model_says_what_a_cell_of_sections_needs(monkeypatch):
    card = _card.parse(
        {
            **json.loads(
                (_card.FOLDER / "two.json").read_text(encoding="utf-8")
            ),
            "versions": {
                "code": {
                    "cell": {
                        "sections": [{"L": 1.0, "diam": 1.0, "nseg": 1}],
                        "Ra": 1.0,
                        "cm": 1.0,
                        "g_pas": 1.0,
                        "e_pas": 0.0,
                        "v0": 0.0,
                    },
                    "changed": [],
                }
            },
        },
        "two.json",
    )
    monkeypatch.setattr(cards, "get", lambda name: card)
    with pytest.raises(NotImplementedError, match="general cell"):
        cards.get_model("two")
