"""Cells for the tests of the general cell (#618).

today's channel files, a small cell, and a cell of multi.mso_axon written
as a general cell: the same compartments, passive numbers and densities,
its channels from the files of msoaxon/data/channels.
"""

import pathlib

import numpy as np

from msoaxon import (
    _channel_file,
    _common,
    _fast,
    _general,
    constants as C,
    multi,
    synaptic,
)

# of the package that is imported, which may be an installed one
FOLDER = pathlib.Path(_channel_file.__file__).parent / "data" / "channels"
FILES = {
    path.stem: _channel_file.load(path)
    for path in sorted(FOLDER.glob("*.json"))
}


def forced(mapping, key, value):
    """Puts a value into a mapping of a file, past its guard.

    A loaded file cannot be changed by its own methods. Only dict's, on
    the class, still reach it: what a test of a cell's own copy needs.
    """
    dict.__setitem__(mapping, key, value)


# the sodium file's version for each midpoint that Na inactivation has in
# a Membrane (which holds it negated)
NA_VERSIONS = {
    -C.NA_VHALF_DEFAULT: "code",
    -C.NA_VHALF_SCOTT_2010: "scott_2010",
}


def small(**changes):
    """A soma, an initial segment and a node, with four channels."""
    cell = {
        "cap": [0.008, 0.008, 0.008],
        "sa": [8750.0, 36.0, 20.0],
        "g_lk": [0.0005, 0.0005, 0.0005],
        "vlk": [-68.0, -68.0, -68.0],
        "parent": [0, 1],
        "child": [1, 2],
        "g_ax": [2e-7, 5e-8],
        "channels": [
            {"channel": "na", "density": {0: 0.2, 1: 4.0, 2: 4.0}},
            {"channel": "kht", "density": {0: 0.1}},
            {"channel": "klt", "density": {0: 1.55, 1: 1.55, 2: 1.55}},
            {"channel": "ih", "density": {0: 0.02, 1: 0.02}},
        ],
        "e_na_mv": 69.0,
        "e_k_mv": -90.0,
        "rest_mv": -68.0,
    }
    return {**cell, **changes}


def _density(g):
    return {i: float(x) for i, x in enumerate(g) if x != 0.0}


def of_multi(mem, morph):
    """A cell of mso_axon as a general cell.

    Args:
        mem: The multi.Membrane of the run.
        morph: Its multi.Morphology.

    Returns:
        (cell, blocks): the cell, and for each of its channels the block
        of mso_axon's state that each of its gates is (1 is m: the blocks
        are n long, the voltages first).

    Raises:
        ValueError: For what today's channel files cannot say.
    """
    fits = mem.fits
    listed = []
    for vhalf in sorted(set(mem.na_vhalf.tolist())):
        if vhalf not in NA_VERSIONS:
            raise ValueError(f"no sodium version has the midpoint {-vhalf} mV")
        g = np.where(mem.na_vhalf == vhalf, mem.g_na, 0.0)
        listed.append(("na", NA_VERSIONS[vhalf], g, {"m": 1, "h": 2}))
    listed.append(("kht", None, mem.g_kht, {"p": 3}))
    listed.append(("klt", None, mem.g_klt, {"w": 4, "z": 5}))
    m = mem.g_m is not None
    if fits.two_gate is None:
        listed.append(("ih", None, mem.g_h, {"a": 6}))
    else:
        blocks = {"a": 6, "b": 7 + m}
        listed.append(("ih_khurana_2011", None, mem.g_h, blocks))
    if m:
        listed.append(("kv7", None, mem.g_m, {"u": 7}))
    listed = [entry for entry in listed if np.any(entry[2] != 0.0)]
    cell = {
        "cap": mem.cap,
        "sa": morph.sa,
        "g_lk": mem.g_lk,
        "vlk": mem.vlk,
        "parent": morph.parent,
        "child": morph.child,
        "g_ax": morph.g_ax,
        "channels": [
            {"channel": name, "version": version, "density": _density(g)}
            for name, version, g, _ in listed
        ],
        "e_na_mv": multi.V_NA,
        "e_k_mv": multi.V_K,
        "rest_mv": float(mem.v0),
    }
    return cell, [blocks for *_, blocks in listed]


def places_in_multi(general, blocks, n):
    """Where each number of a general cell's state is in mso_axon's."""
    places = np.arange(general.nstates)
    for (at, name), (where, start) in general.places.items():
        places[start : start + len(where)] = blocks[at][name] * n + where
    return places


def stimulus(stim, start, stop, amp, t_end, syn=None, nodes=(1, 1)):
    """A stimulus of mso_axon as the keywords of the Rust side.

    As _fast._build writes them: the compartments 0-based (`nodes` is
    mso_axon's input_node and input_node2).

    Returns:
        (the keywords, the _common.Stimulus they are from).
    """
    syn = syn or synaptic.SynParams()
    s = _common.stimulus(stim, start, stop, amp, t_end, syn)
    out = {
        "stim_type": stim,
        "start": float(s.start),
        "stop": float(s.stop),
        "amp": float(s.I),
        "k": nodes[0] - 1,
        "k2": nodes[1] - 1,
        "epsg": _fast._epsg(tuple(s.epsg_tau)),
    }
    if stim == "sine":
        out["f"] = float(s.f)
    if stim in ("Synaptic", "SynapticPair"):
        out.update(
            t_syn=s.t_syn,
            g_syn=s.g_syn,
            vsyn=float(s.VsynE),
            diff=float(s.diff),
        )
    if stim == "Events":
        out.update({f"ev_{name}": a for name, a in s.events.items()})
    return out, s


def build(mem, morph, stim=None):
    """The general cell of a Membrane, and its places in mso_axon's state."""
    cell, blocks = of_multi(mem, morph)
    general = _general.General(cell, FILES, stim)
    return general, places_in_multi(general, blocks, morph.n)
