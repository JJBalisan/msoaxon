"""Model cards of whole compartments and get_model (#625, #627)."""

import copy
import dataclasses
import json

import pytest

import msoaxon
from msoaxon import _card, cards


def whole_card():
    """A valid model card whose cell uses compartments and links."""
    return {
        "format": "msoaxon-model-card",
        "version": 1,
        "name": "whole",
        "title": "Two whole compartments",
        "paper": {"citation": "A and B (2020) J 1:1", "doi": "10.1000/x.2"},
        "sources": [
            {
                "what": "Table 1 of the paper",
                "licence": "CC BY 4.0",
                "read": "yes",
            }
        ],
        "level": "values",
        "default": "only",
        "versions": {
            "only": {
                "changed": [],
                "cell": {
                    "compartments": [
                        {
                            "cap_pf": 30.0,
                            "g_leak_ns": 16.0,
                            "e_leak_mv": -58.0,
                        },
                        {
                            "cap_pf": 14.0,
                            "g_leak_ns": 4.0,
                            "e_leak_mv": -60.0,
                        },
                    ],
                    "links": [{"from": 1, "to": 2, "g_ns": 56.0}],
                    "channels": [
                        {"channel": "klt_khurana_2011", "g": [200.0, 50.0]},
                        {"channel": "ih_jing_2025", "g": [70.0, 20.0]},
                    ],
                    "ek": -106.0,
                    "v0": -58.0,
                    "node": 2,
                },
            }
        },
    }


def _cell(data):
    return data["versions"]["only"]["cell"]


def test_card_reader_accepts_compartments_with_links_and_empty_links():
    data = whole_card()
    card = _card.parse(data, "whole.json")
    assert card.name == "whole"
    assert len(card.cell["compartments"]) == 2
    assert card.cell["links"] == [{"from": 1, "to": 2, "g_ns": 56.0}]
    # one-compartment cell with empty links list
    one = copy.deepcopy(data)
    _cell(one)["compartments"] = [_cell(one)["compartments"][0]]
    _cell(one)["links"] = []
    _cell(one)["channels"] = [
        {"channel": "klt_khurana_2011", "version": "paper", "g": [190.0]}
    ]
    _cell(one)["node"] = 1
    parsed = _card.parse(one, "whole.json")
    assert parsed.cell["links"] == []


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: _cell(d).pop("links"), "cell.links: missing"),
        (lambda d: _cell(d).pop("v0"), "cell.v0: missing"),
        (
            lambda d: _cell(d).update(compartments=[]),
            "cell.compartments: must be a list of 1 to",
        ),
        (
            lambda d: _cell(d).update(sections=[{"L": 20.0}]),
            "must have sections, compartments or model",
        ),
        (
            lambda d: _cell(d).update(model="Two"),
            "must have sections, compartments or model",
        ),
        (
            lambda d: _cell(d).update(Ra=150.0),
            "cell.Ra: unknown field",
        ),
        (
            lambda d: _cell(d).update(cm=1.0),
            "cell.cm: unknown field",
        ),
        (
            lambda d: _cell(d).update(g_pas=1e-4),
            "cell.g_pas: unknown field",
        ),
        (
            lambda d: _cell(d).update(e_pas=-60.0),
            "cell.e_pas: unknown field",
        ),
        (
            lambda d: _cell(d)["links"][0].update({"from": 1.0}),
            "cell.links.0.from: must be a whole number",
        ),
        (
            lambda d: _cell(d)["links"][0].update({"to": 2.5}),
            "cell.links.0.to: must be a whole number",
        ),
        (
            lambda d: _cell(d)["channels"][0].update(channel="../bad"),
            "cell.channels.0.channel: must be a name",
        ),
        (
            lambda d: _cell(d)["channels"][0].update(version="../bad"),
            "cell.channels.0.version: must be a name",
        ),
        (
            lambda d: _cell(d)["compartments"][0].update(name=123),
            "compartments.0.name: must be text",
        ),
    ],
)
def test_card_reader_refuses_bad_compartment_cells(mutate, message):
    data = whole_card()
    mutate(data)
    with pytest.raises(_card.CardError) as caught:
        _card.parse(data, "whole.json")
    assert str(caught.value).startswith("whole.json: ")
    assert message in str(caught.value)


def test_get_model_builds_a_cell_from_a_compartment_card(monkeypatch):
    card = _card.parse(whole_card(), "whole.json")
    monkeypatch.setattr(cards, "get", lambda name: card)
    cell = cards.get_model("whole")
    assert type(cell) is msoaxon.Cell
    assert cell == msoaxon.Cell(**card.cell)
    assert len(cell.compartments) == 2 and cell.node == 2


def test_a_compartment_name_is_for_people_only(monkeypatch):
    data = whole_card()
    plain = msoaxon.Cell(**_cell(data))
    _cell(data)["compartments"][0]["name"] = "soma"
    _cell(data)["compartments"][1]["name"] = "ais"
    card = _card.parse(data, "whole.json")
    monkeypatch.setattr(cards, "get", lambda name: card)
    assert cards.get_model("whole") == plain


def test_compartment_cell_errors_pass_through_get_model(monkeypatch):
    card = _card.parse(whole_card(), "whole.json")
    bad = json.loads(json.dumps(card.cell))
    bad["links"] = [{"from": 1, "to": 1, "g_ns": 56.0}]
    version = dataclasses.replace(card.versions[card.default], cell=bad)
    card.versions[card.default] = version
    monkeypatch.setattr(cards, "get", lambda name: card)
    with pytest.raises(ValueError) as caught:
        cards.get_model("whole")
    with pytest.raises(ValueError) as own:
        msoaxon.Cell(**bad)
    assert str(caught.value) == str(own.value)
