"""The default Multi, written as a general cell, is Multi (#618).

multi.mso_axon's cell (45 compartments, its own numbers and start) is
written as a general cell with today's channel files (msoaxon/data/channels,
#613) and run by the general equations. It is compared with mso_axon
itself: at rest, below threshold, with a spike and with a pair of EPSGs;
and the same with the M current in place of KLT and with the two-gate h
current.

The derivatives agree to the last digits. The runs cannot agree to the
bit: the general cell stores only the gates that exist (145 numbers for
315), so the solver's error measure and its steps are others. They must
agree within what the tolerance explains: the general cell is within four
times as far from a run of mso_axon at 1e-11 as mso_axon's own run is, plus
2e-5 mV. #623's rule for a port (0.005 mV plus 1e-4 of the value) is held
too. On the PC these were written on, the nearest case uses a quarter of
the first limit and 6 % of the second; the derivatives use 3 % of theirs.

What today's files cannot say of a Multi is listed at the end.
"""

import general_cells as cells
import numpy as np
import pytest

from msoaxon import _fast, _general, _solve, multi, synaptic

T_END = 20.0
GRID = np.arange(0.0, T_END + 1e-4, 0.01)
ALL = (True,) * 6
M_FOR_KLT = {
    "soma_klt_scale": 0.0,
    "ais_klt_scale": 0.0,
    "soma_m_density": 1.55,
    "ais_m_density": 1.55,
    "node_m_density": 1.55,
}
CELLS = {
    "default": {},
    "M for KLT": M_FOR_KLT,
    "two-gate h": multi.KHURANA_2011_H,
}
# (stimulus, start, stop, amplitude): [pA] for a step, [nS] for the EPSGs
INPUTS = {
    "rest": ("step", 5.0, 15.0, 0.0),
    "below threshold": ("step", 5.0, 15.0, 2000.0),
    "spike": ("step", 5.0, 15.0, 8000.0),
    "EPSG pair": ("EPSGpair", 5.0, 5.2, 60.0),
}
# whether the cell fires: the M current in place of KLT holds the pair down
FIRES = {
    ("default", "spike"),
    ("default", "EPSG pair"),
    ("M for KLT", "spike"),
    ("two-gate h", "spike"),
    ("two-gate h", "EPSG pair"),
}


def traces(t, y, f, n):
    """The voltages on GRID: between two steps, the cubic through their
    voltages and slopes. The slopes are asked just inside the step, as a
    step's current jumps at a cut.
    """
    at = np.clip(np.searchsorted(t, GRID, side="left"), 1, len(t) - 1)
    out = np.empty((len(GRID), n))
    for i in np.unique(at):
        t0, h = t[i - 1], t[i] - t[i - 1]
        d0 = f(t0 + 1e-6 * h, y[i - 1])[:n]
        d1 = f(t0 + (1.0 - 1e-6) * h, y[i])[:n]
        s = ((GRID[at == i] - t0) / h)[:, None]
        out[at == i] = (
            (2 * s**3 - 3 * s**2 + 1) * y[i - 1, :n]
            + (s**3 - 2 * s**2 + s) * h * d0
            + (3 * s**2 - 2 * s**3) * y[i, :n]
            + (s**3 - s**2) * h * d1
        )
    return out


def both(mem, morph, stim, start, stop, amp, syn=None, nodes=(1, 1)):
    """mso_axon's right-hand side and the general cell's, for one run."""
    keywords, s = cells.stimulus(stim, start, stop, amp, T_END, syn, nodes)
    general, places = cells.build(mem, morph, keywords)
    node2 = nodes[1] if stim == "EPSGbilateral" else None
    rhs = _fast.build_native(stim, s, nodes[0], ALL, mem, morph, node2)
    return rhs, general, places


def rhs_apart(rhs, general, places, n, times=(6.0,), seed=618):
    """The largest difference of the two derivatives on states of chance,
    as a share of the largest derivative of the state.
    """
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(200):
        x = np.concatenate(
            [rng.uniform(-120.0, 60.0, n), rng.random(len(places) - n)]
        )
        # mso_axon's state: each gate where the general cell has it
        full = np.full(multi_states(rhs, n), 0.5)
        full[places] = x
        t = float(rng.choice(times))
        want, got = rhs(t, full)[places], general(t, x)
        worst = max(worst, np.abs(got - want).max() / np.abs(want).max())
    return worst


def multi_states(rhs, n):
    for blocks in (7, 8, 9):
        try:
            rhs(0.0, np.zeros(blocks * n))
        except ValueError:
            continue
        return blocks * n
    raise AssertionError("no state length fits")


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("given", INPUTS)
def test_a_run_is_mso_axons_within_what_the_tolerance_explains(cell, given):
    stim, start, stop, amp = INPUTS[given]
    morph = multi.LUMPED
    mem = multi.membrane(-68.0, **CELLS[cell])
    n = morph.n
    rhs, general, places = both(mem, morph, stim, start, stop, amp)
    y0 = multi.initial_state(morph, mem, -68.0)
    edges = [0.0, *_solve.breakpoints(stim, start, stop, T_END), T_END]

    def of_multi(tol):
        t, y, _ = rhs.run_segments(edges, y0, tol, tol, 0.1 * T_END)
        return t, y, traces(t, y, rhs, n)

    t, y, want = of_multi(multi.RTOL)
    # this is the run of the public call, to the bit
    public = multi.mso_axon(
        *(stim, start, stop, amp, 3, "active-full", T_END, -68.0, 1),
        mem=mem if CELLS[cell] else None,
    )
    assert np.array_equal(public[0], t)
    assert np.array_equal(public[1], y)
    *_, exact = of_multi(1e-11)
    t_got, y_got, stopped = general.run(edges, y0[places])
    got = traces(t_got, y_got, general, n)
    assert not stopped
    apart = np.abs(got - want)
    own, mine = np.abs(want - exact).max(), np.abs(got - exact).max()
    print(
        f"{cell}, {given}: highest voltage {want.max():.1f} mV; "
        f"{len(t)} and {len(t_got)} steps, {len(y0)} and {general.nstates} "
        f"numbers; the traces are {apart.max():.1e} mV apart; from a run "
        f"at 1e-11, mso_axon is {own:.1e} mV and the general cell "
        f"{mine:.1e} mV"
    )
    assert (want.max() > 0.0) == ((cell, given) in FIRES)
    assert mine <= 4.0 * own + 2e-5
    assert np.all(apart <= 0.005 + 1e-4 * np.abs(want))
    assert general.nstates < len(y0) / 2


@pytest.mark.parametrize("cell", CELLS)
def test_the_derivatives_are_mso_axons_to_the_last_digits(cell):
    morph = multi.LUMPED
    mem = multi.membrane(-68.0, **CELLS[cell])
    rhs, general, places = both(mem, morph, "step", 5.0, 15.0, 3000.0)
    apart = rhs_apart(rhs, general, places, morph.n)
    print(f"{cell}: {apart:.1e} of the largest derivative")
    assert apart <= 1e-14
    # and at mso_axon's own start. (Equal to the bit for the default
    # cell on this PC, but the two add the currents in another order.)
    y0 = multi.initial_state(morph, mem, -68.0)
    want, got = rhs(0.0, y0)[places], general(0.0, y0[places])
    # In mV/ms: the largest derivative is 70 there for the default cell
    # and 2e-14 for the two-gate h, which starts settled.
    start = np.abs(got - want).max()
    print(f"{cell}, at its start: {start:.1e} apart")
    assert start <= 1e-12


EVENTS = (
    synaptic.Event(5.0, 1, 40.0),
    synaptic.Event(5.4, 3, 25.0),
    synaptic.Event(6.0, 1, 30.0),
)
# every stimulus of mso_axon: (start, stop, amplitude, SynParams, nodes)
STIMULI = {
    "step": (5.0, 15.0, 3000.0, None, (1, 1)),
    "ramp": (5.0, 12.0, 4000.0, None, (1, 1)),
    "ramp2": (5.0, 12.0, 4000.0, None, (1, 1)),
    "sine": (5.0, 15.0, 2000.0, synaptic.SynParams(sine_freq=300.0), (1, 1)),
    "Synaptic": (5.0, 15.0, 1.0, None, (1, 1)),
    "SynapticPair": (5.0, 15.0, 1.0, None, (1, 1)),
    "EPSG": (5.0, 15.0, 40.0, None, (2, 1)),
    "EPSGpair": (5.0, 5.3, 40.0, None, (1, 1)),
    "EPSGbilateral": (5.0, 5.3, 40.0, None, (1, 4)),
    "Events": (5.0, 15.0, 1.0, synaptic.SynParams(events=EVENTS), (1, 1)),
}


def test_every_stimulus_of_mso_axon_is_listed():
    assert set(STIMULI) == set(multi.MSO_STIM_TYPES)


@pytest.mark.parametrize("stim", STIMULI)
def test_every_stimulus_gives_mso_axons_derivatives(stim):
    start, stop, amp, syn, nodes = STIMULI[stim]
    morph = multi.LUMPED
    mem = multi.membrane(-68.0)
    rhs, general, places = both(mem, morph, stim, start, stop, amp, syn, nodes)
    times = (4.0, 5.1, 5.5, 6.3, 9.0, 14.0, 16.0)
    apart = rhs_apart(rhs, general, places, morph.n, times)
    print(f"{stim}: {apart:.1e} of the largest derivative")
    assert apart <= 1e-14
    # and the stimulus is there: without it the derivatives are others
    quiet = _general.General(cells.of_multi(mem, morph)[0], cells.FILES)
    y0 = multi.initial_state(morph, mem, -68.0)[places]
    moved = [
        np.abs(general(t, y0) - quiet(t, y0)).max() for t in (5.5, 6.3, 9.0)
    ]
    assert max(moved) > 1e-3


def test_a_tree_with_dendrites_and_another_temperature_are_mso_axons():
    morph = multi.with_dendrites()
    mem = multi.membrane(-68.0, morph=morph, temperature=30.0)
    cell, blocks = cells.of_multi(mem, morph)
    assert morph.n > multi.LUMPED.n
    cell["temperature_c"] = 30.0
    general = _general.General(cell, cells.FILES)
    places = cells.places_in_multi(general, blocks, morph.n)
    _, s = cells.stimulus("step", 5.0, 15.0, 0.0, T_END)
    rhs = _fast.build_native("step", s, 1, ALL, mem, morph)
    # the rate factor divides in another order here: the last digits
    apart = rhs_apart(rhs, general, places, morph.n)
    print(f"dendrites at 30 C: {apart:.1e} of the largest derivative")
    assert apart <= 1e-13
    # and it is there: at 35 C the gates are faster
    warm = _general.General({**cell, "temperature_c": 35.0}, cells.FILES)
    y0 = multi.initial_state(morph, mem, -68.0)[places]
    n = morph.n
    ratio = warm(0.0, y0)[n:] / general(0.0, y0)[n:]
    assert np.allclose(ratio, 3.0**0.5, rtol=1e-12)


# What a Multi can be and today's channel files cannot say. Each is a
# setting of multi.membrane() or of a run; none is needed for the default
# cell, the M current or Khurana et al. 2011's two-gate h.
NOT_IN_THE_FILES = {
    "gates that are held": "model_type other than active-full: the "
    "general cell has no gate that stays at its start",
    "a curve moved or scaled by the cell": "ih_vhalf, ih_slope, "
    "ih_tau_fit, ih_reversal, na_act_vhalf, na_act_slope, kht_vhalf, "
    "kht_slope, kht_power, kht_tau and a soma_na_vhalf that is no "
    "version of na.json: each needs a file or a version of its own",
    "a rate factor of one channel": "ih_tau_scale: the cell has one "
    "temperature for every channel",
    "the other h presets": "KHURANA_2012_H and KO_2016_H: only "
    "Khurana et al. 2011's two-gate h has a file",
    "a start that is not settled": "mso_axon starts from gates rounded "
    "to two decimals (_GATE0): a run takes them as its y0, but the "
    "cell's rest_mv alone gives the settled gates",
}


def test_what_the_files_cannot_say_is_refused_or_differs():
    morph = multi.LUMPED
    with pytest.raises(ValueError, match="no sodium version has"):
        cells.of_multi(multi.membrane(-68.0, soma_na_vhalf=-60.0), morph)
    # a moved h curve is in no file: the general cell keeps the file's
    mem = multi.membrane(-68.0, ih_vhalf=-85.0)
    rhs, general, places = both(mem, morph, "step", 5.0, 15.0, 0.0)
    # (a share of the largest derivative, a voltage's: small, but a
    # million times what the agreement above is)
    assert rhs_apart(rhs, general, places, morph.n) > 1e-9
    # the settled start is not mso_axon's rounded one
    mem = multi.membrane(-68.0)
    general, places = cells.build(mem, morph)
    start = multi.initial_state(morph, mem, -68.0)[places]
    assert np.abs(general.rest() - start)[morph.n :].max() > 1e-3
    assert np.abs(general.rest() - start)[morph.n :].max() < 1e-2
    assert len(NOT_IN_THE_FILES) == 5
