# Market Making with Competition: a Stackelberg Equilibrium

A comprehensive computational framework for analyzing market making competition with the Stackelberg equilibrium framework, featuring both ODE and Monte Carlo approaches.

The paper is available at: 
https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5505480

## Model Overview

The model analyzes a market making scenario with:
- **Leader**: Aggregate competition (other liquidity providers)
- **Follower**: Reference market maker (the one being analyzed)

The leader's strategy includes a theta parameter that depends on the follower's inventory:
- δ^{a,L}_t = a(t) - β(t)Q^L_t - θ(t)Q^F_t - Z_t
- δ^{b,L}_t = b(t) + β(t)Q^L_t + θ(t)Q^F_t + Z_t

## Repository Structure

### Core Implementation Files
- **`mm_stackelberg_with_theta.py`** - Complete implementation of the Stackelberg market making model with theta parameter
- **`simple_optimized_contours.py`** - Parallel computation functions for contour analysis and optimization

### Analysis Notebook
- **`comprehensive_contour_analysis.ipynb`** - Complete analysis notebook with ODE and Monte Carlo methods

### Generated Visualizations
Multiple PNG files showing contour plots and line analyses:
- `*_contours.png` - Various contour plot outputs
- `beta_vs_objective_*.png` - Beta parameter analysis plots

## Quick Start

### 1. Run Complete Analysis

Open the comprehensive analysis notebook:

```bash
jupyter notebook comprehensive_contour_analysis.ipynb
```

This generates six different analyses:
1. **ODE Method: a vs b** contours for θ ∈ {0.0, 0.1, 0.5}
2. **ODE Method: a=b vs β** contours for θ ∈ {0.0, 0.1, 0.5}
3. **ODE Method: β vs θ** parameter interaction
4. **Monte Carlo: a vs b** verification for θ ∈ {0.0, 0.1, 0.5}
5. **Monte Carlo: a=b vs β** verification for θ ∈ {0.0, 0.1, 0.5}
6. **Monte Carlo: β vs θ** verification

### 2. Standalone Computation

For command-line execution:

```bash
python simple_optimized_contours.py
```

## Key Features

### Dual Mathematical Methods
- **ODE-based solver**: Fast, deterministic backward PDE approach
- **Monte Carlo simulation**: Direct market simulation for validation
- **Parallel processing**: Multi-core computation for efficiency
- **Method comparison**: Cross-validation between approaches

### Analysis Capabilities
- Parameter optimization across multiple dimensions
- Contour plot generation with proper aspect ratios
- Square plot formatting with individual colorbars
- Optimal point identification and marking
- LaTeX-formatted mathematical notation

### Advanced Optimizations
- **Multiprocessing**: Parallel evaluation across parameter grids
- **Progress tracking**: Real-time computation monitoring with tqdm
- **Configurable resolution**: Adjustable grid sizes and time steps
- **Robust error handling**: Graceful handling of computation failures

## Model Parameters

### Market Parameters
- `sigma`: Volatility of fundamental price (default: 1.0)
- `S0`: Initial fundamental price (default: 100.0)
- `T`: Time horizon (default: 1.0)
- `lambda_a`, `lambda_b`: Market order arrival intensities (default: 10.0 each)
- `qmax`: Maximum inventory bounds (default: ±5)

### Strategy Parameters
- `a`, `b`: Leader's baseline bid/ask displacements
- `beta`: Leader's inventory skewing parameter
- `theta`: Leader's cross-inventory sensitivity (**key parameter**)
- `phi`, `gamma`: Follower's penalty parameters
- `eta_leader`, `zeta_leader`: Leader's penalty parameters

### Computational Parameters
- `n_points`: Grid resolution for parameter sweeps (default: 21)
- `ode_Nt`: Time steps for ODE solver (default: 100)
- `mc_sims`: Monte Carlo simulation paths (default: 10,000)
- `n_processes`: Parallel processes (default: up to 12)

## Analysis Functions

### Core Analysis Functions
```python
# ODE-based contour generation
compute_theta_contours_parallel(theta_values, n_points, bounds)
compute_ab_beta_contours_parallel(theta_values, n_points, bounds)
compute_beta_theta_contours(a_fixed, b_fixed, n_points, bounds)

# Monte Carlo verification
compute_theta_contours_montecarlo(theta_values, n_points, sims)
compute_ab_beta_contours_montecarlo(theta_values, n_points, sims)
compute_beta_theta_contours_montecarlo(a_fixed, b_fixed, n_points, sims)
```

### Performance Testing
```python
# Built-in performance comparison
performance_comparison(n_processes=4)  # Tests serial vs parallel speedup
```

## Performance Characteristics

### Computational Efficiency
- **ODE Method**: ~0.1-0.5 seconds per parameter point
- **Monte Carlo**: ~1-5 seconds per parameter point (with 10k simulations)
- **Parallel Speedup**: 2-8x depending on system (tested up to 12 cores)
- **Memory Usage**: ~2-4 GB for typical 21×21 parameter grids

### Timing Examples
- **21×21 ODE grid**: ~5-15 minutes (12 processes)
- **21×21 Monte Carlo grid**: ~30-90 minutes (12 processes)
- **Performance scales**: Approximately linear with grid size

## Output Formats

### Visualization Features
- **1×3 subplot layouts** for theta parameter comparisons
- **Square aspect ratio** maintained across all plots
- **Individual colorbars** for each subplot
- **Red star markers** indicating optimal parameter combinations
- **High-resolution PNG export** (300 DPI) with tight bounding boxes

### Console Output
- Real-time progress tracking with computation timing
- Optimal parameter values with objective function values
- Performance metrics including speedup measurements
- Warning messages for computation failures or edge cases

## Mathematical Foundation

### HJB Equation Solution
The model solves the Hamilton-Jacobi-Bellman equation using:
- **Affine ansatz**: u(t,s,x,q^L,q^F) = x + q^L·s + h(t,q^L,q^F)
- **Backward ODE**: Reduces to tractable system for h(t,q^L,q^F)
- **Price competition**: Exponential fill probabilities based on relative quotes
- **Inventory dynamics**: Jump processes with boundary conditions

### Monte Carlo Validation
- Direct simulation of market microstructure
- Poisson arrival processes for market orders
- Price competition resolution at each time step
- Statistical convergence with confidence intervals

## System Requirements

### Python Dependencies
```
numpy >= 1.20.0
matplotlib >= 3.3.0
scipy >= 1.7.0
tqdm >= 4.60.0
jupyter >= 1.0.0 (for notebooks)
multiprocessing (built-in)
```

### Hardware Recommendations
- **CPU**: Multi-core processor (8+ cores recommended for large analyses)
- **Memory**: 8+ GB RAM for complex parameter sweeps
- **Storage**: ~1 GB for output files and intermediate results

### Installation
```bash
pip install numpy matplotlib scipy tqdm jupyter
```

## Citation

If you use this implementation in your research, please cite:

*"Market making with competition: a Stackelberg equilibrium"*
Available at: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5505480

## Technical Notes

- **Theta parameter focus**: The key innovation captured in the leader's cross-inventory sensitivity
- **Dual validation approach**: Both analytical (ODE) and simulation (Monte Carlo) methods
- **Production-ready code**: Comprehensive error handling and performance optimization
- **Reproducible research**: Fixed random seeds and documented parameter configurations
