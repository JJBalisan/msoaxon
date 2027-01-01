"""msoaxon.channels: the channel files in the package, and a user's own."""

import copy
import dataclasses
import importlib.resources
import json
import pickle
import subprocess
import sys
import zipfile

import pytest

from msoaxon import _channel_file, _parts, channels

NAMES = ("ih", "ih_khurana_2011", "kht", "kht_nabel_2019", "klt", "kv7", "na")


def test_the_module_has_five_names_and_the_seven_channels():
    assert channels.__all__ == [
        "Channel",
        "ChannelFileError",
        "get",
        "load",
        "names",
    ]
    assert channels.names() == NAMES
    assert issubclass(channels.ChannelFileError, ValueError)


@pytest.mark.parametrize("name", NAMES)
def test_every_file_is_found_loads_and_names_its_paper_and_licence(name):
    channel = channels.get(name)
    assert type(channel) is channels.Channel and channel.name == name
    assert channel.ion in ("na", "k", "nonspecific")
    assert channel.default in channel.versions
    # a paper: an author and a year; and the licence of the file
    assert any(str(year) in channel.source for year in range(2003, 2026))
    assert channel.licence.startswith("GPL-3.0-only")
    # the same content as the file of the checkout, read by its path
    folder = importlib.resources.files("msoaxon") / "data" / "channels"
    with importlib.resources.as_file(folder / f"{name}.json") as path:
        assert channels.load(path) == channel


def test_a_channel_is_plain_data():
    klt = channels.get("klt")
    again = channels.get("klt")
    assert klt is not again and klt == again and hash(klt) == hash(again)
    assert (
        klt != channels.get("kht")
        and len({klt, again, channels.get("na")}) == 2
    )
    back = pickle.loads(pickle.dumps(klt))  # noqa: S301
    for copied in (back, copy.deepcopy(klt)):
        assert copied == klt and hash(copied) == hash(klt)
    assert b"msoaxon.channels" in pickle.dumps(klt)
    with pytest.raises(AttributeError):
        klt.name = "other"
    assert repr(klt) == (
        "Channel(name='klt', ion='k', versions=['code'], default='code', "
        "source='Mathews et al. 2010, as msoAxon.m has it (constants.winf, "
        "tauw, zinf, tauz).', licence=\"GPL-3.0-only, as msoaxon: this file "
        "is msoaxon's. The equations and numbers are the paper's.\")"
    )
    na = channels.get("na")
    assert list(na.versions)[0] == na.default and len(na.versions) > 1


def inside(channel):
    """Every mapping inside a channel; nothing in it is a list."""
    found = [channel.versions]
    for version in channel.versions.values():
        found.append(version.gates)
        assert type(version.terms) is tuple
        for gate in version.gates.values():
            found.append(gate.parts)
            if gate.scale is not None:
                found.append(gate.scale)
            for part in gate.parts.values():
                assert not isinstance(part, list)
                if isinstance(part, dict):
                    found.append(part)
                elif isinstance(part, tuple):
                    found.extend(part)
    assert all(isinstance(mapping, dict) for mapping in found)
    return found


CHANGES = (
    lambda d: d.__setitem__("new", 1.0),
    lambda d: d.__setitem__(next(iter(d)), 1.0),
    lambda d: d.__setitem__(1, 2),
    lambda d: d.__delitem__(next(iter(d))),
    lambda d: d.pop(next(iter(d))),
    lambda d: d.pop("absent", None),
    lambda d: d.popitem(),
    lambda d: d.clear(),
    lambda d: d.setdefault("new", 1.0),
    lambda d: d.update(new=1.0),
    lambda d: d.update({}),
    lambda d: d.__ior__({"new": 1.0}),
)


@pytest.mark.parametrize("name", NAMES)
def test_nothing_inside_a_channel_can_be_changed(name):
    channel = channels.get(name)
    was, held = hash(channel), {channel: "held"}
    mappings = inside(channel)
    assert len(mappings) >= 4
    for mapping in mappings:
        for change in CHANGES:
            with pytest.raises(TypeError, match="cannot be changed"):
                change(mapping)
    assert channel == channels.get(name) and hash(channel) == was
    assert held[channels.get(name)] == "held"


def test_the_copies_of_a_channel_cannot_be_changed_either():
    na = channels.get("na")
    copies = [copy.copy(na), copy.deepcopy(na)]
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        copies.append(pickle.loads(pickle.dumps(na, protocol)))  # noqa: S301
    # one made by hand of plain dicts and lists keeps its own, fixed
    m = na.version().gates["m"]
    parts = {
        key: dict(part) if isinstance(part, dict) else part
        for key, part in m.parts.items()
    }
    by_hand = dataclasses.replace(m, parts=parts, scale=dict(m.scale))
    parts["inf"]["mid_mv"] = 0.0
    assert by_hand == m and by_hand.parts is not parts
    gates = {**na.version().gates, "m": by_hand}
    version = dataclasses.replace(na.version(), gates=gates)
    copies.append(dataclasses.replace(na, versions={na.default: version}))
    for copied in copies[:-1]:
        assert copied == na and hash(copied) == hash(na)
    for copied in copies:
        for mapping in inside(copied):
            with pytest.raises(TypeError, match="cannot be changed"):
                mapping["new"] = 1.0


def test_the_hash_tells_channels_versions_and_gates_apart():
    every = [channels.get(name) for name in NAMES]
    assert len({hash(channel) for channel in every}) == len(every)
    versions = [v for channel in every for v in channel.versions.values()]
    gates = [gate for version in versions for gate in version.gates.values()]
    assert len({hash(version) for version in versions}) == len(set(versions))
    assert len(set(versions)) == len(versions) == 8
    assert len({hash(gate) for gate in gates}) == len(set(gates)) > 8
    # equal to the plain dict of the same items, in any order
    parts = gates[0].parts
    assert parts == dict(parts) == dict(reversed(parts.items()))
    assert hash(parts) == hash(type(parts)(reversed(parts.items())))


def test_a_pickled_channel_is_the_same_in_a_new_process(tmp_path):
    every = [channels.get(name) for name in NAMES]
    (tmp_path / "every.pickle").write_bytes(pickle.dumps(every))
    code = (
        "import pickle, sys\n"
        "assert 'msoaxon' not in sys.modules\n"
        "every = pickle.loads(open('every.pickle', 'rb').read())\n"
        "from msoaxon import channels\n"
        "assert every == [channels.get(c.name) for c in every]\n"
        "assert len({*every, *map(channels.get, channels.names())}) == 7\n"
        "try:\n"
        "    every[0].versions['new'] = 1\n"
        "except TypeError:\n"
        "    print('refused')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=100,
        check=False,
    )
    assert done.stdout == "refused\n", done.stderr


@pytest.mark.parametrize("name", NAMES)
def test_a_channel_that_a_batch_saved_comes_back_as_it_was(name):
    channel = channels.get(name)
    saved = json.loads(json.dumps(_parts._pack(channel)))
    back = _parts._unpack(saved)
    assert back == channel and hash(back) == hash(channel)
    assert type(back.versions) is type(channel.versions)
    for mapping in inside(back):
        with pytest.raises(TypeError, match="cannot be changed"):
            mapping["new"] = 1.0
    # a plain dict stays one
    assert type(_parts._unpack(_parts._pack({"a": 1.0}))) is dict


def test_the_files_are_read_from_a_zip_as_from_a_folder(tmp_path, monkeypatch):
    # an installed package in a zip: only importlib.resources finds a file
    folder = importlib.resources.files("msoaxon") / "data" / "channels"
    with zipfile.ZipFile(tmp_path / "packed.zip", "w") as packed:
        packed.writestr("zipped/__init__.py", "")
        for item in folder.iterdir():
            packed.writestr(
                f"zipped/data/channels/{item.name}", item.read_bytes()
            )
    monkeypatch.syspath_prepend(str(tmp_path / "packed.zip"))
    inside = importlib.resources.files("zipped") / "data" / "channels"
    assert not hasattr(inside, "__fspath__")  # no file of the disk
    monkeypatch.setattr(channels, "_folder", lambda: inside)
    assert channels.names() == NAMES
    assert [channels.get(name) for name in NAMES] == [
        _channel_file.load(folder / f"{name}.json") for name in NAMES
    ]


@pytest.mark.parametrize("name", ["kx", "KLT", "klt.json", "", 3, None])
def test_a_name_that_is_not_shipped_is_refused_with_the_names(name):
    said = "it has ih, ih_khurana_2011, kht, kht_nabel_2019, klt, kv7, na. Your"
    with pytest.raises(ValueError, match=said):
        channels.get(name)


def test_a_wrong_file_is_refused_with_its_name_and_the_place(tmp_path):
    folder = importlib.resources.files("msoaxon") / "data" / "channels"
    text = (folder / "klt.json").read_text(encoding="utf-8")
    path = tmp_path / "kx.json"
    path.write_text(text.replace('"slope_mv": -11.7', '"slope_mv": 0.0'))
    said = "kx.json: versions.code.gates.w.inf.slope_mv: "
    with pytest.raises(channels.ChannelFileError, match=said):
        channels.load(path)
    path.write_text(text.replace('"licence"', '"license"'))
    with pytest.raises(ValueError, match="kx.json: .*license"):
        channels.load(path)
    path.write_text(text[:200])
    with pytest.raises(channels.ChannelFileError, match="kx.json: is not JSON"):
        channels.load(path)
    with pytest.raises(FileNotFoundError):
        channels.load(tmp_path / "none.json")
