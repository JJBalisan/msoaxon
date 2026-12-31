"""The stimuli. The two models differ on purpose, as their MATLAB files do."""

import numpy as np

from msoaxon.synaptic import synaptic as noise_table

RAMP = 5.0  # [ms], hardcoded in the ramps of msoAxon.m and TwoCptODE.m


def near(rise, decay):
    """Time constants within a quarter of the shorter: the difference of
    the two exponentials cancels there, so it is taken with expm1."""
    return np.abs(decay - rise) < 0.25 * np.minimum(rise, decay)


def difference(t, rise, decay):
    """exp(-t / decay) - exp(-t / rise), with expm1 for near pairs."""
    plain = np.exp(-t / decay) - np.exp(-t / rise)
    if not np.any(near(rise, decay)):
        return plain
    factored = -np.exp(-t / decay) * np.expm1(-t * (1 / rise - 1 / decay))
    return np.where(near(rise, decay), factored, plain)


def peak_factor(tau):
    """What makes the EPSG's peak 1; MATLAB's number for its own kinetics."""
    if tuple(tau) == (0.1, 0.18):
        return 1 / 0.21317
    rise, decay = tau
    if near(rise, decay):  # log(decay / rise) cancels too
        t = np.log1p((decay - rise) / rise) * rise * decay / (decay - rise)
    else:
        t = np.log(decay / rise) * rise * decay / (decay - rise)
    return float(1 / difference(t, rise, decay))


def epsg(t, tau, factor):
    """The unitary EPSG, t ms after its onset."""
    rise, decay = tau
    # exp(-t / rise) overflows long before onset: no exponential above e
    late = np.maximum(t, np.maximum(-1.0, -np.minimum(rise, decay)))
    return factor * (t > 0) * difference(late, rise, decay)


class Input:
    """One run's stimulus."""

    def __init__(self, stim, start, stop, I, t_end, syn, k=0, k2=None):
        self.stim, self.I, self.t_end, self.syn = stim, I, t_end, syn
        self.k, self.k2 = k, k2  # compartments, 0-based
        self.start, self.stop, self.onsets = start, stop, []
        if stim == "none":
            return
        self.factor = peak_factor(syn.epsg_tau)
        if stim == "Events":
            e = syn.events
            self.onsets = [float(x.t) for x in e]
            self.start, self.stop = min(self.onsets), max(self.onsets)
            self.t, self.g, self.e_rev = (
                np.array([getattr(x, name) for x in e], dtype=float)
                for name in ("t", "g", "e_rev")
            )
            self.at = np.array([x.node - 1 for x in e])
            self.tau = np.array([x.tau for x in e], dtype=float).T
            self.factor = np.array([peak_factor(x.tau) for x in e])
        if stim in ("Synaptic", "SynapticPair"):
            self.table = noise_table(syn)
        if stim in ("ramp", "ramp2"):
            self.slope = 1 / (stop - start)

    def cuts(self):
        """Where the solver restarts."""
        at = {self.start, self.stop, *self.onsets}
        if self.stim in ("ramp", "ramp2"):
            at |= {RAMP, self.stop + RAMP}
        return sorted(float(t) for t in at if 0 < t < self.t_end)

    def noise(self, t, until=np.inf):
        """The table at t, and for a pair once more; 0 outside it."""
        times = [t]
        if self.stim == "SynapticPair" and t + self.syn.diff < until:
            times.append(t + self.syn.diff)
        return sum(np.interp(times, *self.table, left=0.0, right=0.0))

    def unit(self, t):
        return epsg(t, self.syn.epsg_tau, self.factor)

    def events(self, t, V):
        """Each event's current [pA] for the voltages V where they enter."""
        wave = epsg(t - self.t, self.tau, self.factor)
        return self.I * self.g * (self.e_rev - V) * wave

    def density(self, t, V, sa):
        """msoAxon.m's input [pA/um^2] per compartment; < 0 depolarises."""
        return sum(self.densities(t, V, sa))

    def densities(self, t, V, sa):
        """density's terms, in the order the package and the crate add them.

        The two inputs of EPSGbilateral each on their own: where both enter
        one compartment, (total + a) + b is not total + (a + b) in the last
        bit, and tests/test_fast.py compares bit for bit on darwin-arm64.
        """
        if self.stim != "EPSGbilateral":
            return [self._density(t, V, sa)]
        out = []
        for k, at in ((self.k, self.start), (self.k2, self.stop)):
            late = t - self.start - (at - self.start)
            one = np.zeros(len(V))
            one[k] = self.I * (0 - V[k]) * self.unit(late) / -sa[k]
            out.append(one)
        return out

    def _density(self, t, V, sa):
        out = np.zeros(len(V))
        if self.stim == "Events":
            np.add.at(out, self.at, -self.events(t, V[self.at]) / sa[self.at])
        elif self.stim != "none":
            # a step always enters the soma
            k = 0 if self.stim == "step" else self.k
            out[k] = self.msoaxon(t, V[k], sa[0], sa[k])
        return out

    def msoaxon(self, t, V, soma, area):
        """msoAxon.m's input into one compartment at V."""
        start, stop, I = self.start, self.stop, self.I
        on = start < t <= stop
        late = t - start
        match self.stim:
            case "step":
                return -I / soma if on else 0.0
            case "ramp":
                if not RAMP < t <= stop + RAMP:
                    return 0.0
                up = start <= t <= start + 1 / self.slope
                return -(up * I * late * self.slope / 1000) * 1e3 / soma
            case "ramp2":
                up = (t >= start) * I * late * self.slope / 1000
                # a negative ramp falls to I and holds there
                return -(max if I < 0 else min)(up, I / 1000) * 1e3 / soma
            case "sine":
                wave = np.sin(2 * np.pi * self.syn.sine_freq * late / 1000)
                return -(I * max(wave, 0.0)) / soma if on else 0.0
            case "Synaptic" | "SynapticPair":
                i = self.noise(t) * (V - self.syn.VsynE)
                return i / soma if on else 0.0
            case "EPSG":
                return I * (0 - V) * self.unit(late) / -area if on else 0.0
            case "EPSGpair":
                both = self.unit(late) + self.unit(late - (stop - start))
                return I * (0 - V) * both / -area
        raise ValueError(f"the reference has no stimulus {self.stim!r}")

    def currents(self, t, V1, V2, into_soma):
        """TwoCptODE.m's input [pA] into (soma, axon); > 0 depolarises."""
        if self.stim == "Events":
            soma = self.at == 0
            i = self.events(t, np.where(soma, V1, V2))
            return float(i[soma].sum()), float(i[~soma].sum())
        voltage = V1 if into_soma else V2
        i = 0.0 if self.stim == "none" else self.twocpt(t, voltage)
        return (i, 0.0) if into_soma else (0.0, i)

    def twocpt(self, t, V1):
        """V1 is the local voltage, as in two.applied_current (#583)."""
        start, stop, I = self.start, self.stop, self.I
        on = start <= t <= stop
        late = t - start
        match self.stim:
            case "step":
                return I if start <= t < stop else 0.0
            case "ramp":
                up = start <= t <= start + 1 / self.slope
                return up * I * late * self.slope
            case "ramp2":  # from 5 ms, whatever start is
                ramp = (t >= RAMP) * I * (t - RAMP) * self.slope
                return (max if I < 0 else min)(I, ramp)
            case "sine":
                wave = np.sin(2 * np.pi * self.syn.sine_freq * late / 1000)
                return on * I * max(wave, 0.0)
            case "Synaptic" | "SynapticPair":
                return -(on * self.noise(t, self.t_end)) * (V1 - self.syn.VsynE)
            case "EPSG":  # not cut off at stop
                return I * (0 - V1) * self.unit(late)
            case "EPSGpair":
                both = self.unit(late) + self.unit(late - (stop - start))
                return I * (0 - V1) * both
        raise ValueError(f"the reference has no stimulus {self.stim!r}")
