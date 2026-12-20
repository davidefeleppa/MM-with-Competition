"""
Figures 1 to 5 of the paper. Run with:  python make_figures.py   (after compute.py)

The figures are written to figures/*.png. The style follows the figures of
the first submission: STIX fonts, one colour bar per panel, a red star at the
maximum of the leader's objective.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

import stackelberg_exact as se

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
MKT = se.Market()

plt.rcParams.update({"font.size": 20, "mathtext.fontset": "cm", "font.family": "STIXGeneral"})

# colours of the three line series: validated for colour-vision deficiencies; the line styles repeat the identity
SERIES = [("#257de0", "-", "o"), ("#f47230", "--", "s"), ("#00b894", "-.", "^")]

# same ticks on both axes of the contour panels, so that the symmetry in (a, b) can be read off
AXIS_TICKS = np.linspace(0.0, 1.0, 6)
# dashed diagonal a = b, drawn as in Figure 3 of the original submission (colour and width read from that PNG)
DIAGONAL_STYLE = dict(color="#ff2600", linestyle="--", linewidth=3, zorder=4)


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def _contour_panel(fig, ax, X, Y, Z, star, xlabel, ylabel, title, diagonal=False):
    cs = ax.contourf(X, Y, Z, levels=20, cmap="viridis")
    ax.contour(X, Y, Z, levels=20, colors="black", alpha=0.3, linewidths=0.5)
    fig.colorbar(cs, ax=ax, shrink=0.6, pad=0.08)
    if diagonal:
        ax.plot([0.0, 1.0], [0.0, 1.0], **DIAGONAL_STYLE)
    ax.plot(*star, "r*", markersize=15, clip_on=False, zorder=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=20)
    ax.set_xticks(AXIS_TICKS)
    ax.set_yticks(AXIS_TICKS)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)


def follower_quotes_vs_time():
    """Figure 1. Optimal quotes of the follower as functions of time, a = b = 0.1, beta = 0.1, q^L = 0, z = 0."""
    thetas = [-0.1, 0.0, 0.1]
    times = np.linspace(0.0, MKT.T, 201)
    q = MKT.q
    norm = Normalize(vmin=q[0], vmax=q[-1])
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, sharey=True)
    for row, th in enumerate(thetas):
        sol = se.Solution(MKT, 0.1, 0.1, 0.1, th)
        quotes = np.array([sol.follower_quotes(t) for t in times])      # (times, 2, n)
        for col, side in enumerate(("a", "b")):
            ax = axes[row, col]
            for i, qi in enumerate(q):
                ax.plot(times, quotes[:, col, i], color=cmap(norm(qi)), linewidth=1.5)
            ax.set_title(rf"$\theta = {th:.2f}$", fontsize=20)
            ax.set_ylabel(rf"$\delta^{{{side},F\star}}$")
            ax.grid(True, alpha=0.3)
            if row == 2:
                ax.set_xlabel("Time")
    fig.tight_layout()
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.8, pad=0.03, ticks=[-10, -5, 0, 5, 10])
    cbar.set_label("Inventory")
    _save(fig, "follower_quotes_vs_time.png")


def objective_a_vs_b(npz_name, key, values, symbol, summary_key, out_name, diagonal=False):
    data = np.load(os.path.join(RES, npz_name))
    summary = json.load(open(os.path.join(RES, "summary.json")))[summary_key]
    A, B = np.meshgrid(data["a"], data["b"], indexing="ij")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, val, info in zip(axes, values, summary):
        star = (info["refined"]["a"], info["refined"]["b"])
        _contour_panel(fig, ax, A, B, data[f"J_{key}_{val}"], star, r"$a$", r"$b$", rf"${symbol} = {val}$",
                       diagonal=diagonal)
    fig.tight_layout()
    _save(fig, out_name)


def objective_ab_vs_beta():
    data = np.load(os.path.join(RES, "ab_vs_beta_by_theta.npz"))
    summary = json.load(open(os.path.join(RES, "summary.json")))["ab_vs_beta_by_theta"]
    AB, BE = np.meshgrid(data["ab"], data["beta"], indexing="ij")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, th, info in zip(axes, data["thetas"], summary):
        star = (info["refined"]["a"], info["refined"]["beta"])
        _contour_panel(fig, ax, AB, BE, data[f"J_theta_{th}"], star, r"$a=b$", r"$\beta$", rf"$\theta = {th}$")
    fig.tight_layout()
    _save(fig, "leader_objective_ab_vs_beta_by_theta.png")


def objective_vs_beta():
    data = np.load(os.path.join(RES, "objective_vs_beta.npz"))
    beta = data["beta"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, ab in zip(axes, (0.3, 0.5)):
        for th, (color, style, marker) in zip(data["thetas"], SERIES):
            ax.plot(beta, data[f"J_ab_{ab}_theta_{th}"], color=color, linestyle=style, linewidth=2,
                    marker=marker, markevery=10, markersize=8, markeredgecolor="white", label=rf"$\theta = {th}$")
        ax.set_xlabel(r"$\beta$")
        ax.set_title(rf"$a=b={ab}$", fontsize=20)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True)
    axes[0].set_ylabel("Leader's objective")
    fig.tight_layout()
    _save(fig, "leader_objective_vs_beta.png")


if __name__ == "__main__":
    follower_quotes_vs_time()
    objective_a_vs_b("a_vs_b_by_theta.npz", "theta", [0.0, 0.1, 0.5], r"\theta", "a_vs_b_by_theta",
                     "leader_objective_a_vs_b_by_theta.png")
    objective_a_vs_b("a_vs_b_by_beta.npz", "beta", [0.0, 0.1, 0.5], r"\beta", "a_vs_b_by_beta",
                     "leader_objective_a_vs_b_by_beta.png", diagonal=True)
    objective_ab_vs_beta()
    objective_vs_beta()
