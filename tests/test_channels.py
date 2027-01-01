"""msoaxon.channels: the channel files in the package, and a user's own."""

import copy
import importlib.resources
import pickle
import zipfile

import pytest

from msoaxon import _channel_file, channels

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
