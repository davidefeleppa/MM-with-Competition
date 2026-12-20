"""
Checks of stackelberg_exact.py. Run with:  python validate.py

1. Formula (10) against a direct maximisation over c.
2. Fixed-step batch solver against the adaptive solver, at random points of the leader's parameters.
3. Closed form: linear system for omega against the matrix exponential.
4. Corollary 1: g <= g~, with equality if and only if condition (20) holds.
5. Symmetry of the leader's objective when a and b are exchanged.
6. Monte Carlo simulation of the model against the leader's objective (29) and the follower's value function.

The results are written to results/validation.json.
"""

import json
import os
import time
from multiprocessing import Pool

import numpy as np

import stackelberg_exact as se

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N_STEPS = 500            # steps of the fixed-step solver used for the parameter grids
N_RANDOM = 400           # random parameter points for checks 2 to 5
N_PATHS = 16_000_000     # Monte Carlo paths per parameter point


def check_hamiltonian(rng, n=2000, kappa=2.0):
    """Direct maximisation over c by repeated refinement of a grid, without using the formula for the maximiser."""
    worst = 0.0
    for _ in range(n):
        lam = rng.uniform(0.1, 10.0)
        k = rng.uniform(-2.0, 2.0)
        p = rng.uniform(-3.0, 3.0)
        f = lambda c: lam * np.minimum(np.exp(-kappa * (c + k)), 1.0) * (c + p)
        # f is increasing for c below min{1/kappa - p, -k} and decreasing above max{1/kappa - p, -k}
        lo = min(1.0 / kappa - p, -k) - 1.0
        hi = max(1.0 / kappa - p, -k) + 1.0
        for _ in range(6):                      # final grid spacing below 1e-13
            grid = np.linspace(lo, hi, 2001)
            i = int(np.argmax(f(grid)))
            lo, hi = grid[max(i - 2, 0)], grid[min(i + 2, 2000)]
        worst = max(worst, abs(float(f(grid).max()) - float(se.hamiltonian(lam, k, p, kappa))))
    return {"points": n, "max_abs_difference": worst}


def check_solvers(mkt, P):
    adaptive = np.array([se.Solution(mkt, *p).J for p in P])
    g_adaptive = np.array([se.Solution(mkt, *p).follower_value for p in P])
    out = {"points": len(P), "n_steps": {}}
    for n_steps in (125, 250, 500, 1000):
        r = se.solve_batch(mkt, *P.T, n_steps=n_steps)
        out["n_steps"][str(n_steps)] = {
            "max_abs_difference_J": float(np.max(np.abs(r["J"] - adaptive))),
            "max_abs_difference_g0": float(np.max(np.abs(r["g0"] - g_adaptive))),
        }
    return out


def check_closed_form(mkt, P):
    r = se.solve_batch(mkt, *P.T, n_steps=N_STEPS, closed_form=True)
    i0 = mkt.q0_F - mkt.q_min
    g_expm = np.array([np.log(se.omega_closed_form(mkt, *p, 0.0)[i0]) / mkt.kappa for p in P])
    return {"points": len(P), "n_steps": N_STEPS,
            "max_abs_difference_g0_vs_matrix_exponential": float(np.max(np.abs(r["g0"] - g_expm)))}


def check_corollary(mkt, P):
    ex = se.solve_batch(mkt, *P.T, n_steps=N_STEPS)
    cf = se.solve_batch(mkt, *P.T, n_steps=N_STEPS, closed_form=True)
    gap = cf["g0"] - ex["g0"]                      # g~ - g at (0, q0_F), nonnegative by the corollary
    cond = cf["x_max"] <= 0.0                      # condition (20) at the time nodes
    never_caps = ex["x_max"] <= 0.0                # exact solution: first argument of the maximum everywhere
    return {
        "points": len(P),
        "condition_holds_at": int(cond.sum()),
        "min_gap_g_tilde_minus_g": float(gap.min()),
        "max_gap_g_tilde_minus_g": float(gap.max()),
        "max_abs_gap_where_condition_holds": float(np.abs(gap[cond]).max()) if cond.any() else None,
        "indicators_agree": bool(np.all(cond == never_caps)),
        "max_abs_difference_J_where_condition_holds": float(np.max(np.abs(cf["J"] - ex["J"])[cond])) if cond.any() else None,
    }


def check_symmetry(mkt, P):
    r1 = se.solve_batch(mkt, P[:, 0], P[:, 1], P[:, 2], P[:, 3], n_steps=N_STEPS)
    r2 = se.solve_batch(mkt, P[:, 1], P[:, 0], P[:, 2], P[:, 3], n_steps=N_STEPS)
    return {"points": len(P), "max_abs_difference_J": float(np.max(np.abs(r1["J"] - r2["J"])))}


MC_CASES = [
    # (label, market overrides, a, b, beta, theta)
    ("old ODE equilibrium for theta = 0.1", {}, 0.35, 0.35, 0.10, 0.10),
    ("Figure 1, theta = 0.1", {}, 0.10, 0.10, 0.10, 0.10),
    ("Figure 1, theta = 0", {}, 0.10, 0.10, 0.10, 0.00),
    ("Figure 1, theta = -0.1", {}, 0.10, 0.10, 0.10, -0.10),
    ("asymmetric a and b", {}, 0.20, 0.50, 0.30, 0.05),
    ("large theta, beta = 0", {}, 0.45, 0.45, 0.00, 0.50),
    ("nonzero initial inventories", {"q0_F": 3, "q0_L": -2, "x0_L": 1.5, "x0_F": -0.5}, 0.30, 0.25, 0.15, 0.10),
]


def _mc_case(args):
    k, (label, overrides, a, b, beta, theta) = args
    mkt = se.Market(**overrides)
    sol = se.Solution(mkt, a, b, beta, theta)
    t0 = time.time()
    obj_L, obj_F = se.simulate(sol, N_PATHS, seed=20261212 + k)
    out = {"case": label, "a": a, "b": b, "beta": beta, "theta": theta, "market_overrides": overrides,
           "paths": N_PATHS, "seconds": round(time.time() - t0, 1)}
    for name, sample, exact in (("leader", obj_L, sol.J), ("follower", obj_F, sol.follower_value)):
        mean = float(sample.mean())
        se_ = float(sample.std(ddof=1) / np.sqrt(sample.size))
        out[name] = {"ode": exact, "monte_carlo_mean": mean, "standard_error": se_,
                     "z_score": (mean - exact) / se_}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    mkt = se.Market()
    rng = np.random.default_rng(12345)
    P = rng.uniform(0.0, 1.0, size=(N_RANDOM, 4))
    res = {"market": mkt.__dict__, "leader_parameter_points": "uniform on [0, 1]^4, seed 12345"}
    res["1_hamiltonian"] = check_hamiltonian(rng)
    print("1", res["1_hamiltonian"], flush=True)
    res["2_solvers"] = check_solvers(mkt, P)
    print("2", res["2_solvers"], flush=True)
    res["3_closed_form"] = check_closed_form(mkt, P)
    print("3", res["3_closed_form"], flush=True)
    # Three samples: the points above; points near beta = theta + 2 gamma, where the terminal condition
    # for g is almost linear and condition (20) can hold; a market with a small inventory limit.
    theta = rng.uniform(0.0, 0.8, size=N_RANDOM)
    P_near = np.column_stack([rng.uniform(0.0, 0.5, size=N_RANDOM), rng.uniform(0.0, 0.5, size=N_RANDOM),
                              theta + 2.0 * mkt.gamma + rng.uniform(-0.02, 0.02, size=N_RANDOM), theta])
    small = se.Market(q_min=-2, q_max=2)
    res["4_corollary"] = {
        "uniform_points": check_corollary(mkt, P),
        "points_near_beta_equal_theta_plus_2gamma": check_corollary(mkt, P_near),
        "uniform_points_inventory_limit_2": check_corollary(small, P),
    }
    for key, val in res["4_corollary"].items():
        print("4", key, val, flush=True)
    res["5_symmetry"] = check_symmetry(mkt, P)
    print("5", res["5_symmetry"], flush=True)
    with Pool(4) as pool:
        res["6_monte_carlo"] = pool.map(_mc_case, list(enumerate(MC_CASES)), chunksize=1)
    for r in res["6_monte_carlo"]:
        print("6", json.dumps(r), flush=True)
    with open(os.path.join(OUT, "validation.json"), "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
