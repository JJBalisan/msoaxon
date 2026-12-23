"""scripts/dendrites.py: what its figure shows (#448).

Panel E stopped at 2.05, though its curves go on to the search's ceiling
near 2.8. The legend of B and the label of F ran off the page.
"""

import warnings

import matplotlib.legend
import matplotlib.pyplot as plt
import numpy as np
import pytest

from msoaxon import plotting

B_LABELS = (
    "lumped, EPSG at soma",
    "dendritic, EPSG at soma",
    "dendritic, EPSG mid-dendrite (100 um)",
    "dendritic, EPSG distal (180 um)",
    "mid-dendrite, dendritic KLT removed",
)
KINETICS = ("model EPSG (0.18 ms)", "Myoga EPSG (0.3 ms)")


def results(top):
    """A run's results, with E's curves rising to `top` times the first."""
    t = np.linspace(-0.1, 2.5, 60)
    delays = np.round(np.arange(0, 0.6001, 0.05), 4)
    rise = 1 + (top - 1) * np.minimum(delays / 0.5, 1.0) ** 2
    fd = np.round(np.arange(0, 1.0001, 0.04), 4)
    return {
        "B_epsp": {k: {"amp": 4.0 + i / 10} for i, k in enumerate(B_LABELS)},
        "B_traces": {
            k: {"t_ms": t.tolist(), "v_norm": np.sin(t + i / 9).tolist()}
            for i, k in enumerate(B_LABELS)
        },
        "E_window_bilateral_dendritic_us": {
            k: {"margin_0.03": 166.0 + 16 * i} for i, k in enumerate(KINETICS)
        },
        "E_curves": {
            "delays_ms": delays.tolist(),
            KINETICS[0]: (42.5 * rise).tolist(),
            KINETICS[1]: (61.0 * (1 + 0.98 * (rise - 1))).tolist(),
        },
        "F_soma_pair_curve": {
            "delays_ms": fd.tolist(),
            "lumped": np.linspace(48, 97, fd.size).tolist(),
            "dendritic": np.linspace(42, 85, fd.size).tolist(),
        },
    }


@pytest.fixture
def draw(load_script):
    """Draws the figure of results(top) for a variant's arguments."""
    plotting.agg()
    figs = []

    def draw(top, first=None, **args):
        res = results(top)
        if first is not None:  # the coincident threshold of the first curve
            res["E_curves"][KINETICS[0]][0] = first
        figs.append(load_script("dendrites").draw(res, args))
        figs[-1].canvas.draw()
        return figs[-1]

    yield draw
    for fig in figs:
        plt.close(fig)


def panel(fig, letter):
    """Returns the panel that carries a letter."""
    for ax in fig.axes:
        if any(t.get_text() == letter for t in ax.texts):
            return ax
    raise AssertionError(letter)


@pytest.mark.parametrize("top", [2.3, 2.8093, 4.0])
def test_panel_e_shows_its_curves_to_their_end(draw, top):
    # old: ylim (0.98, 2.05), and the curves left the panel at 2.05
    ax = panel(draw(top), "E")
    low, high = ax.get_ylim()
    assert low == 0.98
    assert top < high < 1.05 * top
    for line in ax.lines[:2]:  # the two curves
        y = line.get_ydata()
        assert len(y) == 13 and y.max() <= high


def test_panel_e_keeps_the_shared_limits_for_curves_below_them(draw):
    assert panel(draw(1.6), "E").get_ylim() == (0.98, 2.05)


@pytest.mark.parametrize(
    "args",
    [{}, {"klt_from_soma": True, "dendrite_ra": 200.0}],
    ids=["default", "klt-from-soma-ra200"],
)
def test_no_text_runs_off_the_page(draw, args):
    # old: the legend of B left the page on the left and below, and the
    # label of F on the right
    fig = draw(2.8093, **args)
    renderer = fig.canvas.get_renderer()
    # all that is drawn, in inches, against the page
    drawn = fig.get_tightbbox(renderer)
    width, height = fig.get_size_inches()
    assert drawn.x0 >= 0 and drawn.x1 <= width
    assert drawn.y0 >= 0 and drawn.y1 <= height
    # and by name the two that ran off, and the other legends
    page = fig.bbox
    label = panel(fig, "F").xaxis.label
    assert label.get_text() == plotting.units("Delay between EPSGs", "us")
    legends = fig.findobj(matplotlib.legend.Legend)
    assert len(legends) == 3
    for artist in (label, *legends):
        box = artist.get_window_extent(renderer)
        assert box.width > 0 and box.height > 0
        assert box.x0 >= page.x0 and box.x1 <= page.x1, artist
        assert box.y0 >= page.y0 and box.y1 <= page.y1, artist


def test_the_legends_keep_every_entry(draw):
    fig = draw(2.8093)
    entries = {
        leg.get_title().get_text(): [t.get_text() for t in leg.get_texts()]
        for leg in fig.findobj(matplotlib.legend.Legend)
    }
    assert [e.split(" (")[0] for e in entries["B"]] == [
        b.split(" (")[0] for b in B_LABELS
    ]
    assert entries["E"] == [
        plotting.glyphs(f"bilateral dendritic, {k}: {w} us")
        for k, w in zip(KINETICS, (166, 182), strict=True)
    ]
    assert entries[""] == ["lumped", "dendritic"]


@pytest.mark.parametrize("first", [float("inf"), 0.0])
def test_a_curve_without_a_ratio_keeps_its_label_on_the_page(draw, first):
    # review of #480: the label grew by " (no coincident threshold)" and the
    # legend of E ended at pixel 2,209 of a page of 2,100, with a warning of
    # the layout
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = draw(2.8093, first=first)
    renderer = fig.canvas.get_renderer()
    drawn = fig.get_tightbbox(renderer)
    width, height = fig.get_size_inches()
    assert drawn.x0 >= 0 and drawn.x1 <= width
    assert drawn.y0 >= 0 and drawn.y1 <= height
    (key,) = (
        leg
        for leg in fig.findobj(matplotlib.legend.Legend)
        if leg.get_title().get_text() == "E"
    )
    box = key.get_window_extent(renderer)
    assert box.x0 >= 0 and box.x1 <= fig.bbox.x1
    assert box.y0 >= 0 and box.y1 <= fig.bbox.y1
    labels = [t.get_text() for t in key.get_texts()]
    assert labels[0].endswith("166 \N{MICRO SIGN}s\n(no coincident threshold)")
    assert labels[1] == "no value (nan)"
    # the other curve is drawn to its end as before
    assert panel(fig, "E").get_ylim()[1] > 2.7
