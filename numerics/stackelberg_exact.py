"""
Numerical solution of the leader-follower market making model.

The module implements the results of Section 2 of the paper. Labels in the
comments are the equation, theorem and section numbers of the revised paper.

Follower (Theorem 1)
    g solves the system of n^F ordinary differential equations (12),
    the optimal quotes are (7) and the fill intensities are
    (13).

Closed form (Proposition 1, Corollary 1)
    omega solves a linear system, g~ = log(omega) / kappa, and g~ = g if and
    only if condition (20) holds for each t.

Leader (Theorem 2)
    u = x + q^L s + z m + h_0 + h_1 q^L + h_2 (q^L)^2 with h_2(t) = -eta - zeta (T - t),
    and h_1, h_0, m solve the linear systems (25), (26), (27).
    The objective at time zero is (29).

All the systems are integrated in the backward time tau = T - t.

Two integrators are provided. `solve_point` uses an adaptive Runge-Kutta
method with tight tolerances and a continuous extension, for one set of
parameters. `solve_batch` uses the classical fourth order Runge-Kutta method
with a fixed step, vectorised over many sets of leader's parameters, and is
used for the parameter grids. `validate.py` measures the difference between
the two.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm


# --------------------------------------------------------------------------- parameters

@dataclass(frozen=True)
class Market:
    """Model parameters that are not chosen by the leader (Section 3 of the paper)."""

    T: float = 1.0             # time horizon
    lambda0_a: float = 10.0    # baseline intensity of ask market orders
    lambda0_b: float = 10.0    # baseline intensity of bid market orders
    kappa: float = 2.0         # decay rate of the fill intensity
    kappa_tilde: float = 2.0   # decay rate in the penalty P(beta, theta)
    phi: float = 0.1           # follower's running inventory penalty
    gamma: float = 0.1         # follower's terminal inventory penalty
    zeta: float = 0.1          # leader's running inventory penalty
    eta: float = 0.1           # leader's terminal inventory penalty
    q_min: int = -10           # follower's lowest inventory
    q_max: int = 10            # follower's highest inventory
    sigma_S: float = 1.0       # volatility of the fundamental price
    sigma_Z: float = 1.0       # volatility of Z
    S0: float = 100.0
    x0_F: float = 0.0
    x0_L: float = 0.0
    q0_F: int = 0
    q0_L: int = 0

    @property
    def n(self) -> int:
        return self.q_max - self.q_min + 1

    @property
    def q(self) -> np.ndarray:
        return np.arange(self.q_min, self.q_max + 1, dtype=float)


@dataclass(frozen=True)
class Coefficients:
    """Coefficients of the systems for a batch of B sets of leader's parameters.

    Arrays have shape (B, 1) or (B, n), with n the number of inventory levels
    of the follower, in increasing order of inventory.
    """

    mkt: Market
    shape: tuple          # shape of the input parameter arrays
    a: np.ndarray
    b: np.ndarray
    beta: np.ndarray
    theta: np.ndarray
    lam_a: np.ndarray     # lambda^a = lambda^a_0 exp(-kappa a - kappa~ (|beta| + |theta|))
    lam_b: np.ndarray
    k_a: np.ndarray       # k^a = (beta + theta) / 2 - a
    k_b: np.ndarray
    g_T: np.ndarray       # terminal condition for g
    drift: np.ndarray     # -phi q^2 + (lambda^a - lambda^b) beta q
    rev_a: np.ndarray     # a - theta q^F
    rev_b: np.ndarray     # b + theta q^F


def coefficients(mkt: Market, a, b, beta, theta) -> Coefficients:
    a, b, beta, theta = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (a, b, beta, theta)))
    shape = a.shape
    a, b, beta, theta = (x.reshape(-1, 1) for x in (a, b, beta, theta))
    q = mkt.q[None, :]
    penalty = mkt.kappa_tilde * (np.abs(beta) + np.abs(theta))
    lam_a = mkt.lambda0_a * np.exp(-mkt.kappa * a - penalty)
    lam_b = mkt.lambda0_b * np.exp(-mkt.kappa * b - penalty)
    return Coefficients(
        mkt=mkt, shape=shape, a=a, b=b, beta=beta, theta=theta,
        lam_a=lam_a, lam_b=lam_b,
        k_a=0.5 * (beta + theta) - a,
        k_b=0.5 * (beta + theta) - b,
        g_T=0.5 * (a - b) * q - (mkt.gamma + 0.5 * (theta - beta)) * q ** 2,
        drift=-mkt.phi * q ** 2 + (lam_a - lam_b) * beta * q,
        rev_a=a - theta * q,
        rev_b=b + theta * q,
    )


# --------------------------------------------------------------------------- building blocks

def hamiltonian(lam, k, p, kappa):
    """H(lambda, k, p) in (10)."""
    x = kappa * (p - k) - 1.0
    return lam / kappa * np.where(x <= 0.0, np.exp(np.minimum(x, 0.0)), 1.0 + x)


def _pad_low(v):
    """Put zeros at the lowest inventory: input (B, n-1) for q > q_min, output (B, n)."""
    return np.concatenate([np.zeros_like(v[..., :1]), v], axis=-1)


def _pad_high(v):
    """Put zeros at the highest inventory: input (B, n-1) for q < q_max, output (B, n)."""
    return np.concatenate([v, np.zeros_like(v[..., :1])], axis=-1)


def follower_exponents(c: Coefficients, g):
    """x^a = kappa (Delta g_- - k^a) - 1 for q > q_min and x^b = kappa (Delta g_+ - k^b) - 1 for q < q_max.

    The second argument of the maximum in (7) is the larger one
    on the ask (resp. bid) side if and only if x^a > 0 (resp. x^b > 0).
    """
    kap = c.mkt.kappa
    x_a = kap * (g[..., :-1] - g[..., 1:] - c.k_a) - 1.0   # Delta g_- = g(q-1) - g(q)
    x_b = kap * (g[..., 1:] - g[..., :-1] - c.k_b) - 1.0   # Delta g_+ = g(q+1) - g(q)
    return x_a, x_b


def follower_intensities(c: Coefficients, g):
    """Fill intensities of the follower (13), shape (B, n)."""
    x_a, x_b = follower_exponents(c, g)
    La_F = _pad_low(c.lam_a * np.exp(np.minimum(x_a, 0.0)))
    Lb_F = _pad_high(c.lam_b * np.exp(np.minimum(x_b, 0.0)))
    return La_F, Lb_F


def _generator(La_F, Lb_F, f):
    """(J_t f)(q) = Lambda^{a,F} [f(q-1) - f(q)] + Lambda^{b,F} [f(q+1) - f(q)]."""
    down = _pad_low(f[..., :-1] - f[..., 1:])
    up = _pad_high(f[..., 1:] - f[..., :-1])
    return La_F * down + Lb_F * up


def _leader_rhs(c: Coefficients, tau, La_F, Lb_F, h1, h0, m=None):
    """Right-hand sides of (25), (26) and (27) in the backward time tau."""
    La_L = c.lam_a - La_F
    Lb_L = c.lam_b - Lb_F
    mu = Lb_L - La_L
    nu = La_L + Lb_L
    h2 = -c.mkt.eta - c.mkt.zeta * tau
    dh1 = _generator(La_F, Lb_F, h1) + (c.beta + 2.0 * h2) * mu
    dh0 = _generator(La_F, Lb_F, h0) + mu * h1 + nu * h2 + La_L * c.rev_a + Lb_L * c.rev_b
    if m is None:
        return dh1, dh0
    return dh1, dh0, _generator(La_F, Lb_F, m) + mu


def rhs_exact(c: Coefficients, tau, y, with_m=False):
    """Backward system for (g, h_1, h_0[, m]) with the exact best response of the follower."""
    n = c.mkt.n
    g, h1, h0 = y[..., :n], y[..., n:2 * n], y[..., 2 * n:3 * n]
    x_a, x_b = follower_exponents(c, g)
    kap = c.mkt.kappa
    H_a = _pad_low(c.lam_a / kap * np.where(x_a <= 0.0, np.exp(np.minimum(x_a, 0.0)), 1.0 + x_a))
    H_b = _pad_high(c.lam_b / kap * np.where(x_b <= 0.0, np.exp(np.minimum(x_b, 0.0)), 1.0 + x_b))
    dg = c.drift + H_a + H_b                                   # (12)
    La_F = _pad_low(c.lam_a * np.exp(np.minimum(x_a, 0.0)))    # (13)
    Lb_F = _pad_high(c.lam_b * np.exp(np.minimum(x_b, 0.0)))
    if with_m:
        dh1, dh0, dm = _leader_rhs(c, tau, La_F, Lb_F, h1, h0, y[..., 3 * n:4 * n])
        return np.concatenate([dg, dh1, dh0, dm], axis=-1)
    dh1, dh0 = _leader_rhs(c, tau, La_F, Lb_F, h1, h0)
    return np.concatenate([dg, dh1, dh0], axis=-1)


def closed_form_ratios(c: Coefficients, w):
    """exp(x~^a) and exp(x~^b), with x~ the exponents computed with g~ = log(omega) / kappa."""
    kap = c.mkt.kappa
    r_a = w[..., :-1] / w[..., 1:] * np.exp(-1.0 - kap * c.k_a)
    r_b = w[..., 1:] / w[..., :-1] * np.exp(-1.0 - kap * c.k_b)
    return r_a, r_b


def rhs_closed_form(c: Coefficients, tau, y):
    """Backward system for (omega, h_1, h_0) when the follower uses the closed form.

    omega solves the linear system of Proposition 1. The
    follower quotes with (7) computed with g~, so her fill
    intensities are lambda min{exp(x~), 1} (Proposition remark_lead). The
    leader's systems are those of Theorem 2 with these intensities.
    """
    n = c.mkt.n
    kap = c.mkt.kappa
    w, h1, h0 = y[..., :n], y[..., n:2 * n], y[..., 2 * n:3 * n]
    dw = (kap * c.drift * w
          + _pad_low(c.lam_a * np.exp(-1.0 - kap * c.k_a) * w[..., :-1])
          + _pad_high(c.lam_b * np.exp(-1.0 - kap * c.k_b) * w[..., 1:]))
    r_a, r_b = closed_form_ratios(c, w)
    La_F = _pad_low(c.lam_a * np.minimum(r_a, 1.0))
    Lb_F = _pad_high(c.lam_b * np.minimum(r_b, 1.0))
    dh1, dh0 = _leader_rhs(c, tau, La_F, Lb_F, h1, h0)
    return np.concatenate([dw, dh1, dh0], axis=-1)


def leader_objective(mkt: Market, h1_0, h0_0):
    """Leader's objective at time zero (29); h1_0 and h0_0 are h_1(0, .) and h_0(0, .)."""
    i0 = mkt.q0_F - mkt.q_min
    return (mkt.x0_L + mkt.q0_L * mkt.S0 + h0_0[..., i0] + h1_0[..., i0] * mkt.q0_L
            - (mkt.eta + mkt.zeta * mkt.T) * mkt.q0_L ** 2)


# --------------------------------------------------------------------------- batch solver (fixed step)

def _rk4(f, y, T, n_steps, monitor=None):
    """Classical Runge-Kutta method of order four on [0, T] with n_steps steps.

    `monitor(y)` returns an array of shape (B,); its maximum over the n_steps + 1
    time nodes is returned together with the solution at T.
    """
    h = T / n_steps
    running = None if monitor is None else monitor(y)
    for i in range(n_steps):
        tau = i * h
        k1 = f(tau, y)
        k2 = f(tau + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(tau + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(tau + h, y + h * k3)
        y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if monitor is not None:
            running = np.maximum(running, monitor(y))
    return y, running


def solve_batch(mkt: Market, a, b, beta, theta, n_steps=1000, closed_form=False):
    """Leader's objective at time zero for a batch of leader's parameters.

    Returns a dictionary of arrays with the shape of the broadcast inputs:
      J       leader's objective at time zero (29);
      x_max   maximum over the time nodes, the inventories and the two sides of
              the exponent x (exact) or x~ (closed form). For the closed form,
              condition (20) holds at all the time nodes if and
              only if x_max <= 0. For the exact solution, the follower quotes at
              the leader's displacement somewhere if and only if x_max > 0;
      g0      g(0, q0_F) for the exact solution, g~(0, q0_F) for the closed form.
    """
    c = coefficients(mkt, a, b, beta, theta)
    n = mkt.n
    B = c.a.shape[0]
    zeros = np.zeros((B, 2 * n))
    if closed_form:
        y0 = np.concatenate([np.exp(mkt.kappa * c.g_T), zeros], axis=-1)
        f = lambda tau, y: rhs_closed_form(c, tau, y)

        def monitor(y):
            r_a, r_b = closed_form_ratios(c, y[..., :n])
            return np.log(np.maximum(r_a.max(axis=-1), r_b.max(axis=-1)))
    else:
        y0 = np.concatenate([c.g_T, zeros], axis=-1)
        f = lambda tau, y: rhs_exact(c, tau, y)

        def monitor(y):
            x_a, x_b = follower_exponents(c, y[..., :n])
            return np.maximum(x_a.max(axis=-1), x_b.max(axis=-1))

    y, x_max = _rk4(f, y0, mkt.T, n_steps, monitor)
    J = leader_objective(mkt, y[..., n:2 * n], y[..., 2 * n:3 * n])
    i0 = mkt.q0_F - mkt.q_min
    g0 = np.log(y[..., i0]) / mkt.kappa if closed_form else y[..., i0]
    return {"J": J.reshape(c.shape), "x_max": x_max.reshape(c.shape), "g0": g0.reshape(c.shape)}


def solve_batch_chunked(mkt: Market, a, b, beta, theta, n_steps=1000, closed_form=False, chunk=20000):
    """`solve_batch` on chunks of the flattened parameter arrays, to bound the memory used."""
    a, b, beta, theta = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (a, b, beta, theta)))
    shape = a.shape
    flat = [x.ravel() for x in (a, b, beta, theta)]
    out = {"J": [], "x_max": [], "g0": []}
    for start in range(0, flat[0].size, chunk):
        res = solve_batch(mkt, *(x[start:start + chunk] for x in flat), n_steps=n_steps, closed_form=closed_form)
        for key in out:
            out[key].append(res[key])
    return {key: np.concatenate(val).reshape(shape) for key, val in out.items()}


# --------------------------------------------------------------------------- single point (adaptive)

class Solution:
    """Solution of the follower's and leader's systems for one set of leader's parameters."""

    def __init__(self, mkt: Market, a, b, beta, theta, rtol=1e-11, atol=1e-13):
        self.mkt = mkt
        self.a, self.b, self.beta, self.theta = float(a), float(b), float(beta), float(theta)
        self.c = coefficients(mkt, a, b, beta, theta)
        n = mkt.n
        y0 = np.concatenate([self.c.g_T[0], np.zeros(3 * n)])
        self._sol = solve_ivp(lambda tau, y: rhs_exact(self.c, tau, y[None, :], with_m=True)[0],
                              (0.0, mkt.T), y0, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
        if not self._sol.success:
            raise RuntimeError(self._sol.message)

    def _y(self, t):
        """State at calendar time t (scalar or array); shape (4n,) or (len(t), 4n)."""
        tau = self.mkt.T - np.asarray(t, dtype=float)
        return self._sol.sol(tau).T

    def g(self, t):
        return self._y(t)[..., :self.mkt.n]

    def h1(self, t):
        return self._y(t)[..., self.mkt.n:2 * self.mkt.n]

    def h0(self, t):
        return self._y(t)[..., 2 * self.mkt.n:3 * self.mkt.n]

    def m(self, t):
        return self._y(t)[..., 3 * self.mkt.n:]

    def intensities(self, t):
        """(Lambda^{a,F}, Lambda^{b,F}, Lambda^{a,L}, Lambda^{b,L}) at time t, each of shape (n,)."""
        La_F, Lb_F = follower_intensities(self.c, self.g(t)[None, :])
        return La_F[0], Lb_F[0], self.c.lam_a[0, 0] - La_F[0], self.c.lam_b[0, 0] - Lb_F[0]

    def follower_quotes(self, t, q_L=0.0, z=0.0):
        """Optimal displacements (7) at time t for all q^F; entries are nan where she does not quote."""
        q = self.mkt.q
        g = self.g(t)
        half = 0.5 * (self.beta + self.theta)
        shift = self.beta * q_L + self.theta * q + z
        ask = np.full(q.shape, np.nan)
        bid = np.full(q.shape, np.nan)
        ask[1:] = np.maximum(1.0 / self.mkt.kappa - (g[:-1] - g[1:]) + half, self.a)[...] - shift[1:]
        bid[:-1] = np.maximum(1.0 / self.mkt.kappa - (g[1:] - g[:-1]) + half, self.b)[...] + shift[:-1]
        return ask, bid

    @property
    def J(self):
        """Leader's objective at time zero (29)."""
        y = self._y(0.0)
        n = self.mkt.n
        return float(leader_objective(self.mkt, y[n:2 * n], y[2 * n:3 * n]))

    @property
    def follower_value(self):
        """Follower's value function (5) at time zero, with Z_0 = 0."""
        mkt = self.mkt
        i0 = mkt.q0_F - mkt.q_min
        return float(mkt.x0_F + mkt.S0 * mkt.q0_F - 0.5 * (self.beta + self.theta) * mkt.q0_F ** 2
                     - self.beta * mkt.q0_F * mkt.q0_L + self.g(0.0)[i0])


# --------------------------------------------------------------------------- closed form with the matrix exponential

def closed_form_matrix(mkt: Market, a, b, beta, theta):
    """Matrix M and vector B such that omega(t) = exp{M (T - t)} B, with inventories in increasing order."""
    c = coefficients(mkt, a, b, beta, theta)
    n = mkt.n
    kap = mkt.kappa
    M = np.diag(kap * c.drift[0])
    idx = np.arange(1, n)
    M[idx, idx - 1] = c.lam_a[0, 0] * np.exp(-1.0 - kap * c.k_a[0, 0])   # ask side: column q - 1
    M[idx - 1, idx] = c.lam_b[0, 0] * np.exp(-1.0 - kap * c.k_b[0, 0])   # bid side: column q + 1
    return M, np.exp(kap * c.g_T[0])


def omega_closed_form(mkt: Market, a, b, beta, theta, t):
    M, B = closed_form_matrix(mkt, a, b, beta, theta)
    return expm(M * (mkt.T - t)) @ B


# --------------------------------------------------------------------------- Monte Carlo simulation of the model

def simulate(sol: Solution, n_paths, seed, chunk=200_000):
    """Exact simulation of the model when the follower uses the optimal strategy.

    The simulation does not use the reduction of Theorem 2, nor the formula
    for the intensities. Market orders arrive as two Poisson processes with
    intensities lambda^a and lambda^b. At each arrival the two displacements
    are computed from their definitions, (3) and (7), and
    the follower fills the order with probability min{exp(-kappa (delta^F - delta^L)), 1}.
    There is no time discretisation: S and Z are sampled at the arrival times
    and the inventory integrals are computed exactly.

    Returns the samples of the leader's and of the follower's objectives.
    """
    mkt = sol.mkt
    rng = np.random.default_rng(seed)
    lam_a, lam_b = float(sol.c.lam_a[0, 0]), float(sol.c.lam_b[0, 0])
    lam = lam_a + lam_b
    kap = mkt.kappa
    half = 0.5 * (sol.beta + sol.theta)
    obj_L, obj_F = [], []
    for start in range(0, n_paths, chunk):
        N = min(chunk, n_paths - start)
        n_orders = rng.poisson(lam * mkt.T, size=N)
        t_prev = np.zeros(N)
        S = np.full(N, mkt.S0)
        Z = np.zeros(N)
        X_L = np.full(N, mkt.x0_L)
        X_F = np.full(N, mkt.x0_F)
        Q_L = np.full(N, mkt.q0_L, dtype=float)
        Q_F = np.full(N, mkt.q0_F, dtype=np.int64)
        int_L = np.zeros(N)
        int_F = np.zeros(N)
        # arrival times: order statistics of n_orders uniforms on [0, T]
        times = np.full((N, n_orders.max() + 1), np.inf)
        mask = np.arange(times.shape[1])[None, :] < n_orders[:, None]
        times[mask] = rng.uniform(0.0, mkt.T, size=int(n_orders.sum()))
        times.sort(axis=1)
        for k in range(int(n_orders.max())):
            act = np.flatnonzero(n_orders > k)
            t = times[act, k]
            dt = t - t_prev[act]
            S[act] += mkt.sigma_S * np.sqrt(dt) * rng.standard_normal(act.size)
            Z[act] += mkt.sigma_Z * np.sqrt(dt) * rng.standard_normal(act.size)
            int_L[act] += Q_L[act] ** 2 * dt
            int_F[act] += Q_F[act] ** 2 * dt
            t_prev[act] = t
            g = sol.g(t)                                   # (n_act, n)
            i = Q_F[act] - mkt.q_min
            rows = np.arange(act.size)
            g_here = g[rows, i]
            is_ask = rng.uniform(size=act.size) < lam_a / lam
            u = rng.uniform(size=act.size)
            shift = sol.beta * Q_L[act] + sol.theta * Q_F[act] + Z[act]
            # ask side
            dL_a = sol.a - shift                                                  # (3)
            can_a = i > 0
            g_down = g[rows, np.maximum(i - 1, 0)]
            dF_a = np.maximum(1.0 / kap - (g_down - g_here) - shift + half, dL_a)  # (7)
            p_a = np.where(can_a, np.minimum(np.exp(-kap * (dF_a - dL_a)), 1.0), 0.0)
            # bid side
            dL_b = sol.b + shift
            can_b = i < mkt.n - 1
            g_up = g[rows, np.minimum(i + 1, mkt.n - 1)]
            dF_b = np.maximum(1.0 / kap - (g_up - g_here) + shift + half, dL_b)
            p_b = np.where(can_b, np.minimum(np.exp(-kap * (dF_b - dL_b)), 1.0), 0.0)

            f_ask = is_ask & (u < p_a)          # follower sells
            l_ask = is_ask & ~(u < p_a)         # leader sells
            f_bid = ~is_ask & (u < p_b)         # follower buys
            l_bid = ~is_ask & ~(u < p_b)        # leader buys
            s = S[act]
            X_F[act] += f_ask * (s + dF_a) - f_bid * (s - dF_b)
            X_L[act] += l_ask * (s + dL_a) - l_bid * (s - dL_b)
            Q_F[act] += f_bid.astype(np.int64) - f_ask.astype(np.int64)
            Q_L[act] += l_bid.astype(float) - l_ask.astype(float)
        dt = mkt.T - t_prev
        S += mkt.sigma_S * np.sqrt(dt) * rng.standard_normal(N)
        Z += mkt.sigma_Z * np.sqrt(dt) * rng.standard_normal(N)
        int_L += Q_L ** 2 * dt
        int_F += Q_F ** 2 * dt
        S_mid = S + 0.5 * (sol.a - sol.b) - sol.beta * Q_L - sol.theta * Q_F - Z
        obj_L.append(X_L + Q_L * S - mkt.eta * Q_L ** 2 - mkt.zeta * int_L)
        obj_F.append(X_F + Q_F * S_mid - mkt.gamma * Q_F ** 2 - mkt.phi * int_F)
    return np.concatenate(obj_L), np.concatenate(obj_F)
