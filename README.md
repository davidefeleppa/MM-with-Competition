# Market Making with Competition

Code for the paper *Market Making with Competition* by Nehelo Chilenje, Mandisa Daba, Davide Feleppa, Cameron Fellner and Leandro Sánchez-Betancourt.

Preprint: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5505480

The repository contains only the code that produces the figures and tables of the paper. No results are stored here: every reader recomputes them.

## Contents

| Paper | Code | Output |
|---|---|---|
| Figure 1 | `numerics/make_figures.py` | `numerics/figures/follower_quotes_vs_time.png` |
| Figure 2 | `numerics/compute.py`, `numerics/make_figures.py` | `numerics/figures/leader_objective_a_vs_b_by_theta.png` |
| Figure 3 | `numerics/compute.py`, `numerics/make_figures.py` | `numerics/figures/leader_objective_a_vs_b_by_beta.png` |
| Figure 4 | `numerics/compute.py`, `numerics/make_figures.py` | `numerics/figures/leader_objective_ab_vs_beta_by_theta.png` |
| Figure 5 | `numerics/compute.py`, `numerics/make_figures.py` | `numerics/figures/leader_objective_vs_beta.png` |
| Table A1 | `appendix/competing-MMs.ipynb`, cell "Market makers" | strategy parameters of the market makers |
| Figure A1 | `appendix/competing-MMs.ipynb`, cell "select 3 random simulations to plot" | shown in the notebook |
| Figure A2 | `appendix/competing-MMs.ipynb`, cell with `bins = 45` and the density estimate commented out | shown in the notebook |
| Table A2 | `appendix/competing-MMs.ipynb`, last cell | printed in the notebook |

## Section 3: `numerics/`

- `stackelberg_exact.py` solves the model of Section 2. The follower's best response is the solution of the system of ordinary differential equations (12) in Theorem 1, with optimal quotes (7) and fill intensities (13). The leader's objective (29) is computed from the linear systems (25), (26) and (27) of Theorem 2. The module also contains the closed form of Proposition 1 and a Monte Carlo simulation of the model, which `validate.py` uses. The comments refer to the equation and theorem numbers of the paper.
- `compute.py` computes the leader's objective on the parameter grids of Figures 2 to 5 and finds the maxima drawn as red stars. It writes `results/*.npz` and `results/summary.json`.
- `make_figures.py` reads `results/` and writes the five figures to `figures/`.
- `validate.py` is not needed for the figures. It checks the solver: formula (10) against a direct maximisation, the fixed-step solver against an adaptive one, the closed form against the matrix exponential, Corollary 1, the symmetry in (a, b), and the leader's and follower's objectives against a Monte Carlo simulation of the model. It writes `results/validation.json`.

The model parameters are those of Section 3 and are set in the class `Market` of `stackelberg_exact.py`.

```bash
cd numerics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python compute.py        # about 3 minutes on 4 cores
python make_figures.py   # a few seconds
python validate.py       # optional, about 15 minutes on 4 cores
```

`compute.py` and `validate.py` use 4 processes (`N_PROC` in `compute.py`, `Pool(4)` in `validate.py`).

## Appendix A: `appendix/`

`competing-MMs.ipynb` simulates several market makers who quote linear strategies in their own inventory and in the aggregate inventory of the others, and regresses the best quotes in the market on the inventories. It imports `src/utils.py`.

```bash
cd appendix
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook competing-MMs.ipynb   # needs a Jupyter installation
```

With the number of simulations set in the notebook, the arrays allocated by `run_episode` in `src/utils.py` take about 68 GB of memory.

## License

MIT, see `LICENSE`.
