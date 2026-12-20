"""
Parameter grids for Figures 2 to 5 of the paper. Run with:  python compute.py

Every grid is computed with the exact best response of the follower
(Theorem 1). The arrays are written to results/*.npz and the maximisers drawn
as red stars in the figures are written to results/summary.json.
"""

import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

import stackelberg_exact as se

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MKT = se.Market()
N_STEPS = 500         # steps of the fixed-step solver (see validate.py for its accuracy)
N_PROC = 4


# --------------------------------------------------------------------------- parallel evaluation

def _work(args):
    a, b, beta, theta, closed_form = args
    return se.solve_batch(MKT, a, b, beta, theta, n_steps=N_STEPS, closed_form=closed_form)


def evaluate(a, b, beta, theta, closed_form=False, chunk=2000):
    """Leader's objective and diagnostics on arrays of leader's parameters, on N_PROC processes."""
    a, b, beta, theta = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (a, b, beta, theta)))
    shape = a.shape
    flat = [x.ravel() for x in (a, b, beta, theta)]
    jobs = [tuple(x[s:s + chunk] for x in flat) + (closed_form,) for s in range(0, flat[0].size, chunk)]
    with Pool(N_PROC) as pool:
        parts = pool.map(_work, jobs, chunksize=1)
    return {key: np.concatenate([p[key] for p in parts]).reshape(shape) for key in ("J", "x_max", "g0")}


# --------------------------------------------------------------------------- maximisation

def refine(x0, free, fixed, bounds=(0.0, 1.0)):
    """Maximise the leader's objective over the parameters named in `free`, starting from x0.

    `fixed` gives the values of the other parameters; `free` may contain "ab"
    for a = b. The objective is computed with the adaptive solver. The search
    is a bounded Nelder-Mead method followed by L-BFGS-B.
    """
    def unpack(x):
        p = dict(fixed)
        for name, val in zip(free, x):
            if name == "ab":
                p["a"] = p["b"] = float(val)
            else:
                p[name] = float(val)
        return p["a"], p["b"], p["beta"], p["theta"]

    neg = lambda x: -se.Solution(MKT, *unpack(np.clip(x, *bounds)), rtol=1e-10, atol=1e-12).J
    bnds = [bounds] * len(free)
    res = minimize(neg, x0, method="Nelder-Mead", bounds=bnds,
                   options={"xatol": 1e-7, "fatol": 1e-11, "maxiter": 4000, "maxfev": 4000})
    res2 = minimize(neg, res.x, method="L-BFGS-B", bounds=bnds, options={"ftol": 1e-14, "gtol": 1e-9})
    best = res2 if res2.fun <= res.fun else res
    x = np.clip(best.x, *bounds)
    a, b, beta, theta = unpack(x)
    return {"a": a, "b": b, "beta": beta, "theta": theta, "J": -float(best.fun)}


def grid_max(J, axes, names):
    idx = np.unravel_index(int(np.argmax(J)), J.shape)
    return {name: float(ax[i]) for name, ax, i in zip(names, axes, idx)} | {"J": float(J[idx])}


# --------------------------------------------------------------------------- grids

def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {"market": MKT.__dict__, "n_steps": N_STEPS}
    fine = np.linspace(0.0, 1.0, 101)          # step 0.01, for the two-dimensional figures
    coarse = np.linspace(0.0, 1.0, 21)         # step 0.05, the grid of the first submission
    thetas = [0.0, 0.1, 0.5]
    betas = [0.0, 0.1, 0.5]
    t_start = time.time()

    # Figure 2: objective over (a, b) for three values of theta, beta = 0.1
    A, B = np.meshgrid(fine, fine, indexing="ij")
    fig_ab_theta = {}
    summary["a_vs_b_by_theta"] = []
    for th in thetas:
        r = evaluate(A, B, 0.1, th)
        fig_ab_theta[f"J_theta_{th}"] = r["J"]
        gm = grid_max(r["J"], (fine, fine), ("a", "b"))
        gm05 = grid_max(r["J"][::5, ::5], (coarse, coarse), ("a", "b"))
        ref = refine([gm["a"], gm["b"]], ("a", "b"), {"beta": 0.1, "theta": th})
        summary["a_vs_b_by_theta"].append({"theta": th, "beta": 0.1, "grid_0.05": gm05, "grid_0.01": gm, "refined": ref})
        print("a vs b, theta", th, gm05, ref, flush=True)
    np.savez(os.path.join(OUT, "a_vs_b_by_theta.npz"), a=fine, b=fine, thetas=thetas, **fig_ab_theta)

    # Figure 3: objective over (a, b) for three values of beta, theta = 0.1
    fig_ab_beta = {}
    summary["a_vs_b_by_beta"] = []
    for be in betas:
        r = evaluate(A, B, be, 0.1)
        fig_ab_beta[f"J_beta_{be}"] = r["J"]
        gm = grid_max(r["J"], (fine, fine), ("a", "b"))
        gm05 = grid_max(r["J"][::5, ::5], (coarse, coarse), ("a", "b"))
        ref = refine([gm["a"], gm["b"]], ("a", "b"), {"beta": be, "theta": 0.1})
        summary["a_vs_b_by_beta"].append({"beta": be, "theta": 0.1, "grid_0.05": gm05, "grid_0.01": gm, "refined": ref})
        print("a vs b, beta", be, gm05, ref, flush=True)
    np.savez(os.path.join(OUT, "a_vs_b_by_beta.npz"), a=fine, b=fine, betas=betas, **fig_ab_beta)

    # Figure 4: objective over (a = b, beta) for three values of theta
    AB, BE = np.meshgrid(fine, fine, indexing="ij")
    fig_ab_be = {}
    summary["ab_vs_beta_by_theta"] = []
    for th in thetas:
        r = evaluate(AB, AB, BE, th)
        fig_ab_be[f"J_theta_{th}"] = r["J"]
        gm = grid_max(r["J"], (fine, fine), ("ab", "beta"))
        gm05 = grid_max(r["J"][::5, ::5], (coarse, coarse), ("ab", "beta"))
        ref = refine([gm["ab"], gm["beta"]], ("ab", "beta"), {"theta": th})
        summary["ab_vs_beta_by_theta"].append({"theta": th, "grid_0.05": gm05, "grid_0.01": gm, "refined": ref})
        print("a=b vs beta, theta", th, gm05, ref, flush=True)
    np.savez(os.path.join(OUT, "ab_vs_beta_by_theta.npz"), ab=fine, beta=fine, thetas=thetas, **fig_ab_be)

    # Figure 5: objective as a function of beta for three values of theta, a = b in {0.3, 0.5}
    lines = {}
    for ab in (0.3, 0.5):
        for th in thetas:
            lines[f"J_ab_{ab}_theta_{th}"] = evaluate(ab, ab, fine, th)["J"]
    np.savez(os.path.join(OUT, "objective_vs_beta.npz"), beta=fine, thetas=thetas, **lines)

    summary["seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
