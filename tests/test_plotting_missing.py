"""Points without a finite value in the plotting helpers (#448).

A line leaves a nan or an inf out without a mark, and
threshold_ratio_panel divided by a first value that may be inf or 0. The
helpers now mark such points on the panel's edge.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from msoaxon import plotting

NAN, INF = float("nan"), float("inf")


@pytest.fixture
def ax():
    plotting.agg()
    fig = plotting.figure()
    yield fig.subplots()
    plt.close(fig)


def marks(ax):
    """Returns the marks on a panel's edges: (marker, x, edge) each."""
    edge = ax.get_xaxis_transform()
    return [
        (line.get_marker(), list(line.get_xdata()), list(line.get_ydata()))
        for line in ax.lines
        if line.get_transform() == edge and line.get_linestyle() == "None"
    ]


def test_a_curve_of_finite_values_is_drawn_as_before(ax):
    hit = plotting.plot_thresholds(ax, [1, 2, 3], [5.0, 6.0, 7.0], label="a")
    assert not hit.any()
    assert len(ax.lines) == 1 and marks(ax) == []
    assert ax.get_legend_handles_labels()[1] == ["a"]


def test_plot_thresholds_marks_nan_and_inf(ax):
    # old: three of the five points were left out, with nothing to say so
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    hit = plotting.plot_thresholds(
        ax, x, [5.0, NAN, INF, -INF, 7.0], label="a", color="C3"
    )
    assert not hit.any()  # no ceiling was given
    assert marks(ax) == [
        ("x", [2.0], [0.0]),
        ("^", [3.0], [1.0]),
        ("v", [4.0], [0.0]),
    ]
    curve = ax.lines[0]
    for line in ax.lines[1:]:
        assert line.get_color() == curve.get_color() == "C3"
    assert ax.get_legend_handles_labels()[1] == [
        "a",
        "no value (nan)",
        "infinite",
        "minus infinite",
    ]
    # the marks are on the edges: they do not stretch the y axis
    ax.figure.canvas.draw()
    low, high = ax.get_ylim()
    assert 4.5 < low < 5.0 and 7.0 < high < 7.5
    assert ax.get_xlim()[0] <= 1.0 and ax.get_xlim()[1] >= 5.0


def test_an_inf_at_the_ceiling_keeps_its_hollow_marker(ax):
    hit = plotting.plot_thresholds(ax, [1, 2, 3], [5.0, INF, NAN], ceiling=9.0)
    assert hit.tolist() == [False, True, False]
    assert marks(ax) == [("x", [3.0], [0.0])]  # the nan only
    hollow = ax.lines[1]
    assert hollow.get_ydata().tolist() == [9.0]
    assert hollow.get_markerfacecolor() == "none"


def test_two_curves_share_one_entry_in_the_legend(ax):
    plotting.plot_thresholds(ax, [1, 2], [NAN, 5.0], label="a")
    plotting.plot_thresholds(ax, [1, 2], [6.0, NAN], label="b")
    assert len(marks(ax)) == 2
    assert ax.get_legend_handles_labels()[1] == ["a", "no value (nan)", "b"]


def test_a_figure_with_a_missing_point_names_its_mark():
    plotting.agg()
    fig = plotting.threshold_figure(
        [1, 2, 3], [5.0, NAN, 7.0], [5.5, 6.0, 7.5], "t", "x"
    )
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels == ["Multi-Compartment", "no value (nan)", "Two-Compartment"]
    plt.close(fig)


@pytest.mark.parametrize("first", [INF, 0.0, NAN, -3.0])
def test_a_curve_without_a_coincident_threshold_has_no_ratio(ax, first):
    # old: inf / inf, or a division by 0 with numpy's warning, and a curve
    # that was not there or stood at inf
    delays = [0.0, 0.1, 0.2]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plotting.threshold_ratio_panel(
            ax,
            delays,
            [
                ([first, 44.0, 80.0], {"label": "a", "color": "C1"}),
                ([40.0, 44.0, 80.0], {"label": "b"}),
            ],
        )
    bad, good = ax.lines[0], ax.lines[2]
    assert np.isnan(bad.get_ydata()).all()
    np.testing.assert_allclose(good.get_ydata(), [1.0, 1.1, 2.0])
    assert marks(ax) == [("x", [0.0, 100.0, 200.0], [0.0, 0.0, 0.0])]
    assert ax.get_legend_handles_labels()[1] == [
        "a\n(no coincident threshold)",
        "no value (nan)",
        "b",
    ]
    assert ax.get_ylim() == (0.98, 2.05)


def test_a_ratio_marks_a_later_point_without_a_threshold(ax):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plotting.threshold_ratio_panel(
            ax, [0.0, 0.1, 0.2, 0.3], [([40.0, INF, NAN, 60.0], {})]
        )
    ratio = ax.lines[0].get_ydata()
    assert ratio[0] == 1.0 and ratio[3] == 1.5
    assert marks(ax) == [("x", [200.0], [0.0]), ("^", [100.0], [1.0])]


def painted(ax, colour):
    """Returns the columns and rows of the page's pixels near a colour."""
    fig = ax.figure
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    # near the colour: a mark's rim is mixed with the white behind it
    near = np.abs(rgba[..., :3].astype(int) - colour).max(axis=2) < 120
    rows, cols = np.nonzero(near)
    return cols, rgba.shape[0] - 1 - rows  # rows counted from below


def test_every_mark_lies_inside_the_x_limits(ax):
    # review of #480: the marks were not clipped at all
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    plotting.plot_thresholds(ax, x, [NAN, 5.0, INF, -INF, NAN])
    ax.figure.canvas.draw()
    low, high = ax.get_xlim()
    found = [v for _, xs, _ in marks(ax) for v in xs]
    assert sorted(found) == [1.0, 3.0, 4.0, 5.0]
    assert all(low <= v <= high for v in found)


def test_a_mark_outside_the_x_limits_is_not_drawn(ax):
    # review of #480: with x limits of 0 to 600 the triangle of a point at
    # 1000 was drawn beside the panel, and a row of crosses ran past it
    red, blue = (255, 0, 0), (0, 0, 255)
    delays = [0.0, 0.3, 0.6, 1.0]
    plotting.threshold_ratio_panel(
        ax,
        delays,
        [
            ([40.0, INF, 50.0, INF], {"color": "#ff0000"}),
            ([INF, 44.0, 80.0, 90.0], {"color": "#0000ff"}),
        ],
    )
    ax.set_xlim(0, 600)
    box = ax.get_window_extent()
    for colour in (red, blue):
        cols, rows = painted(ax, colour)
        assert cols.size  # something of this colour is drawn
        # nothing beside the panel, but for the antialiased rim of a pixel
        assert cols.min() >= box.x0 - 1 and cols.max() <= box.x1 + 1
    # the triangle at 300 straddles the upper edge, the crosses the lower
    cols, rows = painted(ax, red)
    assert rows.max() > box.y1 + 1
    at_300 = ax.transData.transform((300.0, 1.0))[0]
    above = cols[rows > box.y1 + 1]
    assert abs(above.mean() - at_300) < 2  # the one at 1000 is not there
    cols, rows = painted(ax, blue)
    assert rows.min() < box.y0 - 1
    for line in ax.lines:
        if line.get_linestyle() == "None":
            assert line.get_clip_on()


def test_marks_beside_the_panel_take_no_room_in_the_layout(ax):
    plotting.threshold_ratio_panel(
        ax, [0.0, 0.3, 1.0], [([40.0, 50.0, INF], {})]
    )
    ax.set_xlim(0, 600)
    fig = ax.figure
    fig.canvas.draw()
    drawn = ax.get_tightbbox(fig.canvas.get_renderer())
    assert drawn.x1 <= fig.bbox.x1


@pytest.mark.parametrize(
    "kw, said",
    [
        ({}, "no coincident threshold"),
        ({"label": None}, "no coincident threshold"),
        ({"label": 42}, "42\n(no coincident threshold)"),
        ({"label": "a"}, "a\n(no coincident threshold)"),
    ],
)
def test_a_curve_without_a_ratio_says_so_whatever_its_label(ax, kw, said):
    # review of #480: label=None and label=42 raised TypeError here; both
    # are labels that ax.plot takes, and worked before
    plotting.threshold_ratio_panel(ax, [0.0, 0.1], [([INF, 44.0], kw)])
    assert ax.get_legend_handles_labels()[1] == [said, "no value (nan)"]


@pytest.mark.parametrize("kw", [{}, {"label": None}, {"label": 42}])
def test_a_curve_with_a_ratio_keeps_its_label_as_given(ax, kw):
    plotting.threshold_ratio_panel(ax, [0.0, 0.1], [([40.0, 44.0], kw)])
    assert ax.get_legend_handles_labels()[1] == (
        ["42"] if kw.get("label") else []
    )
