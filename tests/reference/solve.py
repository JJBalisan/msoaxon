"""A run of the reference, the rebalanced rest, and its stability."""

import dataclasses

import numpy as np
from scipy import integrate, optimize

from reference.gates import klt
from reference.inputs import Input
from reference.models import E_K, Multi


class _BDF(integrate.BDF):
    """scipy's BDF with the steps of its numerical Jacobian kept finite.

    For a gate that does not move they grow tenfold at every Jacobian, and
    would overflow in a long segment (#276).
    """

    @property
    def jac_factor(self):
        return self._factor

    @jac_factor.setter
    def jac_factor(self, factor):
        self._factor = None if factor is None else np.minimum(factor, 1e30)


def run(rhs, x0, max_step, tol=None, stop=None):
    """Every accepted step (t, x), restarting wherever the input switches.

    stop is (column, mV): end where that compartment is so far above the soma.
    """
    events = None
    if stop is not None:
        events = lambda t, x: x[stop[0]] - x[0] - stop[1]  # noqa: E731
        events.terminal, events.direction = True, 1
    edges = [0.0, *rhs.stimulus.cuts(), rhs.stimulus.t_end]
    ts, xs = [np.zeros(1)], [np.reshape(x0, (-1, 1))]
    given = {"method": _BDF, "max_step": max_step, "events": events}
    given |= {"rtol": tol or 1e-8, "atol": tol or 1e-8}
    for span in zip(edges[:-1], edges[1:], strict=True):
        sol = integrate.solve_ivp(
            rhs, span, xs[-1][:, -1], jac_sparsity=rhs.pattern, **given
        )
        if not sol.success:
            raise RuntimeError(f"no solution on {span}: {sol.message}")
        ts.append(sol.t[1:])
        xs.append(sol.y[:, 1:])
        if sol.status == 1:
            break
    return np.concatenate(ts), np.concatenate(xs, axis=1).T


def rest(mem, v0, axon_rest=-68.0):
    """(V, leak reversals) of membrane(v0, rebalance_rest=True).

    Each compartment's leak balances it by itself, the axon at axon_rest. If
    that is not v0, the voltages and the soma's leak are then solved for, with
    the soma at v0. mem must still have the KLT that klt_to_leak takes out.
    """
    quiet = Input("none", 0, 0, 0, 1, None)
    axon = np.isin(mem.morph.labels, ["internode", "node"])
    V = np.where(axon, axon_rest, float(v0))
    rhs = Multi(mem, quiet)
    leak = V + sum(rhs.currents(V, rhs.steady(V))) / mem.morph.g_lk
    if axon_rest == v0:
        return V, leak

    def unpack(y):
        return np.r_[v0, y[1:]], np.r_[y[:1], leak[1:]]

    def rates(y):
        V, vlk = unpack(y)
        at = Multi(dataclasses.replace(mem, vlk=vlk), quiet)
        return at.voltage(0.0, np.concatenate([V, *at.steady(V)]))

    start = np.r_[leak[:1], V[1:]]
    return unpack(optimize.root(rates, start, options={"xtol": 1e-14}).x)


def klt_as_leak(kind, g, V, e_k=E_K, z=None):
    """The (conductance, reversal) that klt_to_leak puts for a KLT of g at V.

    z is KLT's inactivation where the model holds it; None: it follows V.
    """

    def current(v):
        w, z_inf = klt(v)
        return g * w**4 * (z_inf if z is None else z) * (v - e_k)

    if kind == "chord":
        return g * klt(V)[0] ** 4 * (klt(V)[1] if z is None else z), e_k
    slope = (current(V + 1e-3) - current(V - 1e-3)) / (2 * 1e-3)
    return slope, V - current(V) / np.where(slope > 0, slope, 1.0)


def leading_eigenvalue(rhs, x):
    """The largest real part of the eigenvalues of rhs at x [1/ms]."""
    J = np.empty((x.size, x.size))
    for j in range(x.size):
        h = 1e-6 * max(1.0, abs(x[j]))
        up, down = x.copy(), x.copy()
        up[j] += h
        down[j] -= h
        J[:, j] = (rhs(0.0, up) - rhs(0.0, down)) / (2 * h)
    return float(np.linalg.eigvals(J).real.max())
