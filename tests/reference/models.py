"""The right-hand sides of both models, f(t, x) -> dx/dt, and their starts."""

import functools

import numpy as np
from scipy import sparse

from reference.gates import h_open, na_open, p_open, steady, taus

E_NA, E_K, E_H = 69.0, -90.0, -35.0  # the 45-compartment model's [mV]
# msoAxon.m's starting gates (m, h, p, w, z, a), where nothing is rebalanced
START = (0.12, 0.67, 0.0, 0.28, 0.67, 0.22)
# the gates (m, h, p, w, z, a) that move; the others stay where they start
MOVES = {
    "passive": "",
    "active-sodium": "mh",
    "active-KHT": "p",
    "active-KLT": "wz",
    "active-H": "a",
    "active-KLT+H": "wza",
    "active-full": "mhpwza",
}


class Multi:
    """msoAxon.m: V, then a block per gate; u and b are there if they are on."""

    def __init__(self, mem, stimulus, model_type="active-full"):
        self.mem, self.stimulus, self.n = mem, stimulus, mem.morph.n
        # u moves with KLT's w, and the slow h gate with the fast one
        self.moves = MOVES[model_type] + "u" * ("w" in MOVES[model_type])
        self.moves += "b" * ("a" in self.moves)
        self.two_gate = mem.fits.two_gate
        self.gates = "mhpwza" + "u" * (mem.g_m is not None)
        self.gates += "b" * (self.two_gate is not None)
        self.e_h = E_H if mem.fits.e_h is None else mem.fits.e_h

    def mine(self, gates):
        """Those of all eight gates that this membrane has."""
        rows = zip("mhpwzaub", gates, strict=True)
        return [gate for name, gate in rows if name in self.gates]

    def currents(self, V, gates):
        """The channels' currents [pA/um^2]: all but M's, and M's."""
        mem, morph = self.mem, self.mem.morph
        m, h, p, w, z, a, *more = gates
        if self.two_gate is not None:
            a = h_open(a, more[-1], self.two_gate)
        total = (
            na_open(m, h, mem.g_na) * (V - E_NA)
            + morph.g_kht * p_open(p, mem.fits.kht_power) * (V - E_K)
            + mem.g_klt * w**4 * z * (V - E_K)
            + morph.g_h * a * (V - self.e_h)
        )
        return total, 0.0 if mem.g_m is None else mem.g_m * more[0] * (V - E_K)

    def voltage(self, t, x):
        """dV/dt [mV/ms]."""
        mem, morph = self.mem, self.mem.morph
        V, *gates = x.reshape(-1, self.n)
        total, m_type = self.currents(V, gates)
        total = total + morph.g_lk * (V - mem.vlk) + m_type
        for part in self.stimulus.densities(t, V, morph.sa):
            total = total + part
        flow = morph.g_ax * (V[morph.parent] - V[morph.child])  # [mA]
        axial = np.zeros(self.n)
        np.subtract.at(axial, morph.parent, flow)
        np.add.at(axial, morph.child, flow)
        return -(total + -axial * 1e9 / morph.sa) / morph.cap

    def steady(self, V):
        mem = self.mem
        na_act = mem.na_act_vhalf, mem.na_act_k
        gates = steady(V, mem.fits, mem.na_vhalf, mem.ih_vhalf, na_act)
        if mem.fits.ih_axon is not None:
            mid, slope = mem.fits.ih_axon
            own = 1 / (1 + np.exp(1 / slope * (V - mid)))
            k = np.arange(self.n)  # 1 to 44 are the axon, then dendrites
            a = np.where((k > 0) & (k < 45), own, gates[5])
            gates = (*gates[:5], a, gates[6], a)
        return self.mine(gates)

    def __call__(self, t, x):
        V, *now = x.reshape(-1, self.n)
        times = taus(V, self.mem.fits, self.mem.rate, self.mem.ih_rate)
        times = self.mine(times)
        out = [self.voltage(t, x)]
        for i, (gate, inf) in enumerate(zip(now, self.steady(V), strict=True)):
            moves = self.gates[i] in self.moves
            out.append((inf - gate) / times[i] if moves else np.zeros(self.n))
        return np.concatenate(out)

    def start(self, v0):
        """The starting state, from the rest that mem holds."""
        mem, n = self.mem, self.n
        V = np.full(n, float(v0)) if mem.v_rest is None else mem.v_rest
        gates = mem.y0_gates
        if gates is None:
            u = steady(float(v0), mem.fits, 0.0, 0.0)[6]
            gates = [np.full(n, g) for g in self.mine((*START, u, START[5]))]
        return np.concatenate([V, *gates])

    @functools.cached_property
    def pattern(self):
        """Which states each derivative depends on, for the solver."""
        n, morph, k = self.n, self.mem.morph, len(self.gates) + 1
        edges = np.zeros((n, n))
        edges[morph.parent, morph.child] = edges[morph.child, morph.parent] = 1
        arrow, corner = np.eye(k), np.zeros((k, k))
        arrow[0] = arrow[:, 0] = 1  # V on every gate, a gate on its V
        corner[0, 0] = 1
        blocks = np.kron(arrow, np.eye(n)) + np.kron(corner, edges)
        return sparse.csc_matrix(blocks)


class Two:
    """TwoCptODE.m: V1, V2, then w1 h1 w2 m1 m2 h2 p a1 a2 (u1 u2) (p2) (b1 b2).

    Compartment 1 is the soma, 2 the axon. Every current but the leak has its
    value at rest subtracted, and KLT's z stays at rest.
    """

    pattern = None  # every derivative may depend on every state

    def __init__(self, P, stimulus):
        self.P, self.stimulus = P, stimulus
        self.p2 = P.gKHT2 != 0
        self.u = P.gM1 != 0 or P.gM2 != 0 or self.p2
        self.two_gate = P.ih_two_gate
        self.fits = P.fits._replace(two_gate=self.two_gate)

    def voltage(self, t, x):
        """[dV1/dt, dV2/dt]; currents in pA."""
        P, z = self.P, self.P.z_rest
        V1, V2, w1, h1, w2, m1, m2, h2, p, a1, a2 = x[:11]
        if self.two_gate is not None:
            a1, a2 = (
                h_open(a, b, self.two_gate)
                for a, b in zip((a1, a2), x[-2:], strict=True)
            )
        IC = P.gC * (V1 - V2)
        I1, I2 = self.stimulus.currents(t, V1, V2, P.IappLoc == 1)
        soma = (
            -(P.glk1 * (V1 - P.Elk))
            - (P.gKLT1 * w1**4 * z * (V1 - P.EK) - P.IKLT0_1)
            - IC
            + I1
            - (na_open(m1, h1, P.gNa1) * (V1 - P.ENa) - P.INa0_1)
            - (P.gh1 * a1 * (V1 - P.Vh) - P.Ih0_1)
            - (P.gKHT * p_open(p, P.kht_power) * (V1 - P.VK) - P.IKHT0)
        )
        axon = (
            -(P.glk2 * (V2 - P.Elk))
            - (P.gKLT2 * w2**4 * z * (V2 - P.EK) - P.IKLT0_2)
            + IC
            + I2
            - (na_open(m2, h2, P.gNa2) * (V2 - P.ENa) - P.INa0_2)
            - (P.gh2 * a2 * (V2 - P.Vh) - P.Ih0_2)
        )
        if self.u:
            soma = soma - (P.gM1 * x[11] * (V1 - P.EK) - P.IM0_1)
            axon = axon - (P.gM2 * x[12] * (V2 - P.EK) - P.IM0_2)
        if self.p2:
            g = P.gKHT2 * p_open(x[13], P.kht_power)
            axon = axon - (g * (V2 - P.VK) - P.IKHT0_2)
        return [soma / P.cap1, axon / P.cap2]

    def in_order(self, soma, axon):
        """The state's gates, from all eight of each compartment."""
        m1, h1, p1, w1, _, a1, u1, b1 = soma
        m2, h2, p2, w2, _, a2, u2, b2 = axon
        out = [w1, h1, w2, m1, m2, h2, p1, a1, a2]
        out += [u1, u2] * self.u + [p2] * self.p2
        return out + [b1, b2] * (self.two_gate is not None)

    def steady(self, V1, V2):
        P, axon = self.P, self.fits._replace(ih_k=self.P.ih_k2)
        return self.in_order(
            steady(V1, self.fits, P.na_vhalf1, P.ih_vhalf),
            steady(V2, axon, P.na_vhalf2, P.ih_vhalf2),
        )

    def __call__(self, t, x):
        V1, V2, *now = x
        times = self.in_order(taus(V1, self.fits), taus(V2, self.fits))
        rows = zip(now, self.steady(V1, V2), times, strict=True)
        rates = [(inf - gate) / tau for gate, inf, tau in rows]
        return np.array([*self.voltage(t, x), *rates])

    def start(self):
        V = self.P.Vrest
        return np.array([V, V, *self.steady(V, V)])
