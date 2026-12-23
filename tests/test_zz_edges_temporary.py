# ruff: noqa
"""Margins of every pinned read: how far each lead is from a change."""

import math
import os
import platform
import sys
import warnings

import numpy as np
import pytest

from msoaxon import Multi, initiation, multi

A = multi.with_axon
SPAN, COARSE = 0.06, 0.005


class _Got(Exception):
    pass


def trace(cell, **kw):
    """initiation_fractions' own run."""
    real = initiation.spike_sites

    def grab(t, x, morph, lead):
        raise _Got(t, x, morph)

    initiation.spike_sites = grab
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            initiation.initiation_fractions(cell, **kw)
    except _Got as got:
        return got.args
    finally:
        initiation.spike_sites = real
    raise AssertionError("no run")


def state(t, x, morph, lead, reference=None):
    if reference is not None:
        sp = initiation.spike_sites(t, x, morph, reference=reference, lead=lead)
        f = initiation.site_fractions(sp, morph)
        return f"{round(f.ais * f.n_spikes) if f.n_spikes else 0}/{f.n_spikes}"
    sp = initiation.spike_sites(t, x, morph, lead=lead)
    short, cut = initiation._doubts(t, x, morph, sp, lead)
    f = initiation.site_fractions(sp, morph)
    n = f.n_spikes
    parts = [
        round(v * n) if n else 0 for v in (f.ais, f.node1, f.node2, f.other)
    ]
    flag = ("S" if short else "") + ("C" if cut else "") or "q"
    return f"{parts[0]}/{n}({parts[1]},{parts[2]},{parts[3]}){flag}"


def margin(t, x, morph, lead, reference=None):
    """The read at lead, and the nearest change on each side [ms away]."""
    cache = {}

    def at(v):
        if v not in cache:
            cache[v] = state(t, x, morph, v, reference)
        return cache[v]

    here = at(lead)
    if math.isinf(lead):
        return f"inf:{here}"
    out = [f"{lead!r}:{here}"]
    for sign in (-1, 1):
        inside = lead
        for k in range(1, round(SPAN / COARSE) + 1):
            other = max(lead + sign * k * COARSE, 0.0)
            if at(other) != here:
                lo, hi = inside, other  # same, differs
                while abs(hi - lo) > 1e-6:
                    mid = (lo + hi) / 2
                    if at(mid) == here:
                        lo = mid
                    else:
                        hi = mid
                out.append(
                    f"{'LR'[sign > 0]}{abs(hi - lead) * 1000:.1f}us->{at(hi)}"
                )
                break
            inside = other
            if other == 0.0:
                break
    return " ".join(out)


U80 = dict(internode_length=80, internode_scale=np.r_[5.0, np.ones(20)])
U140 = dict(internode_length=140, internode_scale=np.r_[2.5, np.ones(20)])
S = dict(g_e=1.04e8)
# name: (cell, kw, leads, {reference: leads})
CASES = {
    "def": (Multi(), {}, [0.6], {}),
    "def g5e6": (Multi(), dict(g_e=5e6), [0.6], {}),
    "def 600 S": (Multi(), dict(freq=600.0, **S), [0.6], {}),
    "def seed7": (Multi(), dict(random_in=7), [0.6], {}),
    "def g5e6 seed7": (Multi(), dict(g_e=5e6, random_in=7), [0.6], {}),
    "def S t40": (Multi(), dict(t_end=40.0, **S), [0.3, 0.6], {}),
    "def S t20": (Multi(), dict(t_end=20.0, **S), [0.0, 0.6], {}),
    "def 200 seed7": (Multi(), dict(freq=200.0, random_in=7), [0.6], {}),
    "def tol g5e6 t40": (
        Multi(tol=1e-4),
        dict(g_e=5e6, t_end=40.0),
        [0.6, 0.7],
        {},
    ),
    "def 600 3e7": (
        Multi(),
        dict(freq=600.0, g_e=3e7),
        [0.6, 0.7, 1.0, math.inf],
        {7: [0.6, 1.0], 11: [0.6, 1.0], 15: [0.6, 1.0]},
    ),
    "def 550 4e7": (
        Multi(),
        dict(freq=550.0, g_e=4e7),
        [0.6, 0.9, 1.0, 1.2, math.inf],
        {7: [0.6, 1.0], 11: [0.6, 1.0], 15: [0.6, 1.0]},
    ),
    "def 450 S t30": (
        Multi(),
        dict(freq=450.0, t_end=30.0, **S),
        [0.6, 0.722],
        {},
    ),
    "dend": (Multi(morph=multi.with_dendrites()), {}, [0.6], {}),
    "dend 8e6 seed7": (
        Multi(morph=multi.with_dendrites()),
        dict(g_e=8e6, random_in=7),
        [0.6, 0.7, 1.0, 1.5],
        {},
    ),
    "ais24": (Multi(morph=A(ais_length=24)), {}, [0.6], {}),
    "100 t40": (
        Multi(morph=A(internode_length=100)),
        dict(t_end=40.0),
        [0.6],
        {},
    ),
    "135 450 t40": (
        Multi(morph=A(internode_length=135)),
        dict(freq=450.0, t_end=40.0),
        [0.585, 0.6, 0.65, 0.7, 0.8, 0.83, 0.835, math.inf],
        {9: [0.6, 1.0], 13: [0.6, 1.0], 17: [0.6, 1.0]},
    ),
    "135 300 seed1 t40": (
        Multi(morph=A(internode_length=135)),
        dict(freq=300.0, random_in=1, t_end=40.0),
        [0.5, 0.55, 0.6, 0.8, 0.85, 0.9, 1.0, math.inf],
        {9: [0.6, 1.0], 13: [0.6, 1.0], 17: [0.6, 1.0]},
    ),
    "140": (Multi(morph=A(internode_length=140)), {}, [0.6, 0.8, 1.5], {}),
    "150": (Multi(morph=A(internode_length=150)), {}, [0.6, 1.5], {}),
    "150 t40": (
        Multi(morph=A(internode_length=150)),
        dict(t_end=40.0),
        [0.6],
        {},
    ),
    "150 200 5e6": (
        Multi(morph=A(internode_length=150)),
        dict(freq=200.0, g_e=5e6),
        [0.6, 1.5],
        {},
    ),
    "150 600 S": (
        Multi(morph=A(internode_length=150)),
        dict(freq=600.0, **S),
        [1.5],
        {},
    ),
    "151 600 S t40": (
        Multi(morph=A(internode_length=151)),
        dict(freq=600.0, t_end=40.0, **S),
        [0.765, 0.795, 0.805],
        {},
    ),
    "165 450 S seed1 t40": (
        Multi(morph=A(internode_length=165)),
        dict(freq=450.0, random_in=1, t_end=40.0, **S),
        [0.6, 0.65, 0.8, 1.0, 1.5, 1.6, 2.0, math.inf],
        {9: [0.6, 1.0], 13: [0.6, 1.0], 17: [0.6, 1.0]},
    ),
    "200": (Multi(morph=A(internode_length=200)), {}, [0.6, 1.5], {}),
    "200 200": (
        Multi(morph=A(internode_length=200)),
        dict(freq=200.0),
        [0.6, 1.5],
        {},
    ),
    "200 200 5e6": (
        Multi(morph=A(internode_length=200)),
        dict(freq=200.0, g_e=5e6),
        [0.6, 1.5],
        {},
    ),
    "200 S": (Multi(morph=A(internode_length=200)), dict(**S), [0.6, 1.5], {}),
    "200 600 S": (
        Multi(morph=A(internode_length=200)),
        dict(freq=600.0, **S),
        [0.6, 1.5],
        {17: [1.5]},
    ),
    "200 200 S t6.245": (
        Multi(morph=A(internode_length=200)),
        dict(freq=200.0, t_end=6.245, **S),
        [0.6, 0.8],
        {},
    ),
    "200 200 S t6.25": (
        Multi(morph=A(internode_length=200)),
        dict(freq=200.0, t_end=6.25, **S),
        [0.6, 0.8],
        {},
    ),
    "250 200 S t40": (
        Multi(morph=A(internode_length=250)),
        dict(freq=200.0, t_end=40.0, **S),
        [1.035, 1.036, 1.0368065844364467, 1.03681, 1.037],
        {},
    ),
    "310 200 S t40": (
        Multi(morph=A(internode_length=310)),
        dict(freq=200.0, t_end=40.0, **S),
        [1.30, 1.31, 1.32],
        {},
    ),
    "360 300 S t10": (
        Multi(morph=A(internode_length=360)),
        dict(freq=300.0, t_end=10.0, **S),
        [1.5, 1.51, 2.0, math.inf],
        {},
    ),
    "277.5 350 S seed7 t9.15": (
        Multi(morph=A(internode_length=277.5)),
        dict(freq=350.0, random_in=7, t_end=9.15, **S),
        [0.6, 1.5, 2.0, math.inf],
        {},
    ),
    "400": (
        Multi(morph=A(internode_length=400)),
        {},
        [0.0, 0.01, 0.6, 0.9, 1.5, 2.0, math.inf],
        {9: [0.6, 1.0, 1.5], 15: [1.0], 17: [0.6, 1.0], 21: [1.0]},
    ),
    "caught u140": (
        Multi(morph=A(**U140)),
        dict(freq=200.0, t_end=20.0, **S),
        [0.6, 0.607, 0.608],
        {},
    ),
    "caught 230": (
        Multi(morph=A(internode_length=230)),
        dict(freq=650.0, random_in=73, t_end=30.0, **S),
        [1.077, 1.078],
        {},
    ),
    "caught 150 ais_start8": (
        Multi(morph=A(internode_length=150, ais_start=8)),
        dict(freq=550.0, g_e=2.6e7, random_in=17, t_end=30.0),
        [0.711, 0.82, 0.821],
        {},
    ),
    "caught ais5": (
        Multi(morph=A(ais_length=5)),
        dict(freq=200.0, t_end=40.0, **S),
        [0.427, 0.428],
        {},
    ),
    "ais10 t40": (
        Multi(morph=A(ais_length=10)),
        dict(t_end=40.0),
        [0.0, 0.1, 0.3, 0.416, 0.417, 0.5, 0.6, 1.0, math.inf],
        {7: [0.6, 1.0], 11: [0.6, 1.0], 15: [0.6, 1.0]},
    ),
    "u80": (
        Multi(morph=A(**U80)),
        dict(freq=200.0, t_end=20.0, **S),
        [0.4, 0.41, 0.42, math.inf],
        {9: [0.6, 1.0], 13: [0.6, 1.0], 17: [0.6, 1.0]},
    ),
    "ais16 start2": (
        Multi(morph=A(ais_length=16, ais_start=2)),
        dict(freq=475.0, random_in=31, t_end=16.75, **S),
        [0.6, 0.615, 0.616, math.inf],
        {10: [0.6, 1.0], 14: [0.6, 1.0], 18: [0.6, 1.0]},
    ),
    "151 ais24 650": (
        Multi(morph=A(internode_length=151, ais_length=24)),
        dict(freq=650.0, random_in=73, t_end=9.4, **S),
        [0.994, 0.995, math.inf],
        {9: [0.6, 1.0], 13: [0.6, 1.0], 17: [0.6, 1.0]},
    ),
}

EXTRA = {
    "150": [0.57, 0.58, 0.59, 0.61, 0.62, 0.63],
    "150 t40": [0.59, 0.61, 0.62],
    "ais10 t40": [0.2, 0.38, 0.45, 0.55, 0.75],
    "u80": [0.3, 0.38, 0.45],
    "151 ais24 650": [0.96, 1.03],
    "ais16 start2": [0.58, 0.65],
    "def 450 S t30": [0.69, 0.76, 0.8],
    "135 450 t40": [0.62, 0.75, 0.822, 0.87, 0.9],
    "135 300 seed1 t40": [0.7, 0.95],
    "250 200 S t40": [1.0, 1.0168065844364467, 1.07],
    "310 200 S t40": [1.27, 1.36],
    "151 600 S t40": [0.74, 0.84],
    "caught u140": [0.57, 0.64],
    "caught 230": [1.04, 1.11],
    "caught 150 ais_start8": [0.68, 0.86],
    "caught ais5": [0.39, 0.46],
    "def 550 4e7": [0.55, 0.65, 0.7, 0.8],
    "400": [0.02, 0.05],
    "def S t20": [0.01, 0.05],
    "165 450 S seed1 t40": [0.9],
}
EXTRA_REFS = {"400": {21: [0.6], 13: [0.6, 1.0]}}
CASES["200 t40"] = (
    Multi(morph=A(internode_length=200)),
    dict(t_end=40.0),
    [0.6],
    {},
)
HILL = A(ais_start=4.0)
CASES["hillock -62"] = (
    Multi(-62.0, 4, morph=HILL, membrane={"soma_na_vhalf": -70.0}),
    dict(t_end=20.0, g_e=1.04e8),
    [0.6],
    {},
)


@pytest.mark.skipif(
    sys.version_info[:2] != (3, 12) and not os.environ.get("EDGES"),
    reason="one job a platform",
)
@pytest.mark.parametrize("name", CASES)
def test_temporary_edges_of_this_platform(name):
    """TEMPORARY, for one CI round: fails with this platform's margins."""
    cell, kw, leads, refs = CASES[name]
    t, x, morph = trace(cell, **kw)
    row = [margin(t, x, morph, lead) for lead in [*leads, *EXTRA.get(name, [])]]
    for ref, at in {**refs, **EXTRA_REFS.get(name, {})}.items():
        row += [f"r{ref} " + margin(t, x, morph, lead, ref) for lead in at]
    pytest.fail(
        f"EDGES {platform.system()} {platform.machine()} [{name}] "
        + " | ".join(row)
    )
