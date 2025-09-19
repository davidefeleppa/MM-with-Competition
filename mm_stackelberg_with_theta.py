import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from tqdm import tqdm

class MarketMakingStackelbergWithTheta:
    """
    Market making with competition: Stackelberg equilibrium with theta parameter.
    Based on the paper "Market making with competition: a Stackelberg equilibrium".
    
    Terminology from the paper:
    - Leader: Aggregate competition (rest of liquidity providers)  
    - Follower: Reference market maker (the one we analyze)
    
    The leader's strategy includes theta parameter that depends on follower's inventory:
    δ^{a,L}_t = a(t) - β(t)Q^L_t - θ(t)Q^F_t - Z_t
    δ^{b,L}_t = b(t) + β(t)Q^L_t + θ(t)Q^F_t + Z_t
    """
    
    def __init__(self, sigma=1, S0=100., T=1., lambda_a=10., lambda_b=10., 
                 qmax=5, sigma_Z=1., kappa=2., eta=0.01, a=0.1, b=0.1, beta=0.1, theta=0.1,
                 phi=0.1, gamma=0.1, eta_leader=0.1, zeta_leader=0.1, seed=12345):
        """
        Initialize the Stackelberg market making model with theta parameter.
        
        Parameters:
        - sigma: volatility of fundamental price
        - S0: initial fundamental price  
        - T: time horizon
        - lambda_a, lambda_b: market order intensities
        - qmax: maximum inventory (symmetric: [-qmax, qmax])
        - sigma_Z: volatility of Z process
        - kappa: exponential decay parameter
        - eta: tick size
        - a, b: baseline displacements for leader (constants)
        - beta: leader's inventory skewing parameter (constant)
        - theta: leader's sensitivity to follower's inventory (NEW PARAMETER)
        - phi, gamma: penalty parameters for follower
        - eta_leader, zeta_leader: penalty parameters for leader (η, ζ in PDF)
        - seed: random seed
        """
        # Model parameters
        self.sigma = sigma
        self.S0 = S0
        self.T = T
        self.lambda_a = lambda_a
        self.lambda_b = lambda_b
        
        # Inventory constraints
        self.qmax = qmax
        self.qmin = -qmax
        self.all_inventories = np.arange(qmax, -qmax-1, step=-1)
        
        # Market microstructure
        self.sigma_Z = sigma_Z
        self.kappa = kappa
        self.eta = eta
        
        # Leader strategy parameters (constants)
        self.a = a
        self.b = b
        self.beta = beta
        self.theta = theta  # NEW: Leader's sensitivity to follower inventory
        
        # Follower penalties
        self.phi = phi
        self.gamma = gamma
        
        # Leader penalties (from PDF equation 2.13)
        self.eta_leader = eta_leader  # η in PDF - terminal inventory penalty
        self.zeta_leader = zeta_leader  # ζ in PDF - running inventory penalty
        
        # Random number generator
        self.rng = np.random.default_rng(seed=seed)
        
    def _calculate_omega_t(self, t):
        """Calculate the omega function at time t for follower's value function."""
        A_matrix = np.zeros((2*self.qmax+1, 2*self.qmax+1))
        vector = np.zeros((2*self.qmax+1, 1))
        
        for i in range(2*self.qmax+1):
            inventory = self.qmax - i
            # Updated with theta parameter in the follower's problem
            # Use new arrival rate formula for base rates
            base_rate_a = self.lambda_a * np.exp(-self.kappa * (self.a + abs(self.beta) + abs(self.theta)))
            base_rate_b = self.lambda_b * np.exp(-self.kappa * (self.b + abs(self.beta) + abs(self.theta)))
            
            A_matrix[i, i] = (-self.phi * self.kappa * inventory**2 + 
                             self.beta * self.kappa * (base_rate_a - base_rate_b) * inventory)
            
            # Terminal condition (PDF Proposition 2.2):
            # B_q = exp( κ * ((a-b)/2) * q - (γ + (θ-β)/2) * q^2 )
            vector[i, 0] = np.exp(
                self.kappa * ((self.a - self.b)/2) * inventory -
                (self.gamma + (self.theta - self.beta)/2) * inventory**2
            )
            
            if i + 1 < (2*self.qmax+1):
                A_matrix[i, i + 1] = (base_rate_b * 
                                     np.exp(-1. + self.kappa * self.b - self.kappa * (self.beta + self.theta)/2))
            if i > 0:
                A_matrix[i, i - 1] = (base_rate_a * 
                                     np.exp(-1. + self.kappa * self.a - self.kappa * (self.beta + self.theta)/2))
        
        return np.matmul(expm(A_matrix * (self.T - t)), vector)
    
    def _calculate_gt(self, t):
        """Calculate g function at time t for follower's optimal strategy."""
        omega_function = self._calculate_omega_t(t)
        return (1 / self.kappa) * np.log(omega_function)
    
    def _calculate_follower_deltas(self, t, q_follower, q_leader, z, take_maximum=True):
        """
        Calculate optimal bid and ask displacements for the FOLLOWER.
        
        Parameters:
        - t: current time
        - q_follower: follower's inventory (Q^F)
        - q_leader: leader's inventory (Q^L) 
        - z: Z process value
        - take_maximum: whether to enforce minimum displacement constraints
        """
        g_qs = self._calculate_gt(t)
        
        # Handle inventory bounds and indexing
        indices = np.clip(self.qmax - q_follower, 0, 2 * self.qmax).astype(int)
        indices_minus_one = np.clip(indices + 1, 0, 2 * self.qmax)  # lower inventory
        indices_plus_one = np.clip(indices - 1, 0, 2 * self.qmax)   # higher inventory
        
        c_hat_a = 1/self.kappa - np.squeeze(g_qs[indices_minus_one]) + np.squeeze(g_qs[indices])
        c_hat_b = 1/self.kappa - np.squeeze(g_qs[indices_plus_one]) + np.squeeze(g_qs[indices])
        
        if take_maximum:
            c_a = np.maximum(c_hat_a, self.a - (self.beta + self.theta)/2)
            c_b = np.maximum(c_hat_b, self.b - (self.beta + self.theta)/2)
        else:
            c_a = c_hat_a
            c_b = c_hat_b
        
        # Follower's optimal displacements (responding to leader's strategy with theta)
        delta_a_follower = c_a - self.beta * q_leader - self.theta * q_follower - z + (self.beta + self.theta)/2
        delta_b_follower = c_b + self.beta * q_leader + self.theta * q_follower + z + (self.beta + self.theta)/2
        
        return delta_a_follower, delta_b_follower
    
    def _calculate_leader_deltas(self, q_follower, q_leader, z):
        """
        Calculate leader's displacements based on their strategy with theta parameter.
        
        Leader's strategy from equation (2.3) in the paper:
        δ^{a,L}_t = a(t) - β(t)Q^L_t - θ(t)Q^F_t - Z_t
        δ^{b,L}_t = b(t) + β(t)Q^L_t + θ(t)Q^F_t + Z_t
        """
        delta_a_leader = self.a - self.beta * q_leader - self.theta * q_follower - z
        delta_b_leader = self.b + self.beta * q_leader + self.theta * q_follower + z
        
        return delta_a_leader, delta_b_leader
    
    def get_arrival(self, sims, dt):
        """Generate Poisson arrivals for market orders with new arrival rate formula."""
        unif_a = self.rng.uniform(size=(sims,))
        unif_b = self.rng.uniform(size=(sims,))
        
        # New arrival rate formula: lambda_a * exp(-kappa * (a + abs(beta) + abs(theta)))
        arrival_rate_a = self.lambda_a * np.exp(-self.kappa * (self.a + abs(self.beta) + abs(self.theta)))
        arrival_rate_b = self.lambda_b * np.exp(-self.kappa * (self.b + abs(self.beta) + abs(self.theta)))
        
        return (unif_a < 1. - np.exp(-arrival_rate_a * dt), 
                unif_b < 1. - np.exp(-arrival_rate_b * dt))
    
    def simulate_stackelberg_game(self, Nt=1000, sims=10000, show_progress=True):
        """
        Simulate the Stackelberg market making game with theta parameter.
        
        Parameters:
        - Nt: number of time steps
        - sims: number of simulation paths
        - show_progress: whether to show progress bar
        
        Returns:
        - Dictionary containing all simulation results
        """
        dt = self.T / Nt
        time = np.linspace(0, self.T, Nt+1)
        
        # Initialize state variables
        X_follower = np.zeros((sims, Nt+1))     # Follower's cash
        X_leader = np.zeros((sims, Nt+1))       # Leader's cash (for objective)
        Q_follower = np.zeros((sims, Nt+1))     # Follower's inventory (Q^F)
        Q_leader = np.zeros((sims, Nt+1))       # Leader's inventory (Q^L)
        S = np.zeros((sims, Nt+1))              # Fundamental price
        Z = np.zeros((sims, Nt+1))              # Z process
        
        # Initialize pricing variables
        deltas_a_follower = np.zeros((sims, Nt+1))  # Follower's ask displacement
        deltas_b_follower = np.zeros((sims, Nt+1))  # Follower's bid displacement
        deltas_a_leader = np.zeros((sims, Nt+1))    # Leader's ask displacement
        deltas_b_leader = np.zeros((sims, Nt+1))    # Leader's bid displacement
        
        # Initialize arrival tracking
        arrivaltimes_a = np.zeros((sims, Nt+1))
        arrivaltimes_b = np.zeros((sims, Nt+1))
        
        # Set initial conditions
        S[:, 0] = self.S0
        
        iterator = tqdm(enumerate(time[:-1])) if show_progress else enumerate(time[:-1])
        
        for it, t in iterator:
            # Calculate leader's displacements (includes theta * Q^F)
            delta_a_leader, delta_b_leader = self._calculate_leader_deltas(
                Q_follower[:, it], Q_leader[:, it], Z[:, it])
            deltas_a_leader[:, it] = delta_a_leader
            deltas_b_leader[:, it] = delta_b_leader
            
            # Calculate follower's optimal response (knowing leader's strategy)
            delta_a_follower, delta_b_follower = self._calculate_follower_deltas(
                t, Q_follower[:, it], Q_leader[:, it], Z[:, it])
            deltas_a_follower[:, it] = delta_a_follower
            deltas_b_follower[:, it] = delta_b_follower
            
            # Update Z process (Brownian motion)
            aux_normal = self.rng.normal(0, 1, size=(sims,))
            Z[:, it+1] = Z[:, it] + self.sigma_Z * np.sqrt(dt) * aux_normal
            
            # Update fundamental price (Brownian motion)
            aux_normal = self.rng.normal(0, 1, size=(sims,))
            S[:, it+1] = S[:, it] + self.sigma * np.sqrt(dt) * aux_normal
            
            # Generate market order arrivals
            arrival_a, arrival_b = self.get_arrival(sims, dt)
            arrivaltimes_a[:, it] = arrival_a * t
            arrivaltimes_b[:, it] = arrival_b * t
            
            # Calculate fill probabilities based on price competition
            fill_a = self.rng.uniform(size=(sims,))
            fill_b = self.rng.uniform(size=(sims,))
            
            # Follower gets filled if they offer better price than leader
            prob_a_follower = np.minimum(np.exp(-self.kappa * (delta_a_follower - delta_a_leader)), 1)
            prob_b_follower = np.minimum(np.exp(-self.kappa * (delta_b_follower - delta_b_leader)), 1)
            
            # Determine filled trades (with inventory constraints)
            filled_trade_a_follower = ((fill_a <= prob_a_follower) * 
                                     (Q_follower[:, it] != (self.qmin + 1)) * arrival_a)
            filled_trade_b_follower = ((fill_b <= prob_b_follower) * 
                                     (Q_follower[:, it] != (self.qmax - 1)) * arrival_b)
            
            # Leader gets the remaining order flow
            filled_trade_a_leader = ((1 - filled_trade_a_follower) * arrival_a)
            filled_trade_b_leader = ((1 - filled_trade_b_follower) * arrival_b)
            
            # Update inventories
            Q_follower[:, it+1] = Q_follower[:, it] - filled_trade_a_follower + filled_trade_b_follower
            Q_leader[:, it+1] = Q_leader[:, it] - filled_trade_a_leader + filled_trade_b_leader
            
            # Update follower's cash position
            X_follower[:, it+1] = (X_follower[:, it] + 
                                 filled_trade_a_follower * (S[:, it] + delta_a_follower) - 
                                 filled_trade_b_follower * (S[:, it] - delta_b_follower))
            
            # Update leader's cash position
            X_leader[:, it+1] = (X_leader[:, it] + 
                               filled_trade_a_leader * (S[:, it] + delta_a_leader) - 
                               filled_trade_b_leader * (S[:, it] - delta_b_leader))
        
        # Calculate final values and objectives for follower
        # Follower's midprice includes both beta and theta effects from leader's strategy
        S_mid_T = (S[:, -1] + (deltas_a_leader[:, -1] - deltas_b_leader[:, -1])/2)
        
        pnl_follower = X_follower[:, -1] + Q_follower[:, -1] * S_mid_T
        
        # Calculate running inventory penalty
        intQ_follower = np.sum(Q_follower**2, axis=1) / Nt
        
        # Follower's total objective 
        objective_follower = (pnl_follower - self.gamma * Q_follower[:, -1]**2 - 
                            self.phi * intQ_follower)
        
        # Calculate leader's objective (from PDF equation 2.13)
        # E[X^L_T + Q^L_T * S_T - η(Q^L_T)² - ζ∫₀ᵀ(Q^L_s)² ds]
        pnl_leader = X_leader[:, -1] + Q_leader[:, -1] * S[:, -1]  # Note: S_T not midprice!
        intQ_leader = np.sum(Q_leader**2, axis=1) / Nt
        objective_leader = (pnl_leader - self.eta_leader * Q_leader[:, -1]**2 - 
                          self.zeta_leader * intQ_leader)
        
        # Set final displacements (copy from previous step)
        deltas_a_follower[:, -1] = deltas_a_follower[:, -2]
        deltas_b_follower[:, -1] = deltas_b_follower[:, -2]
        deltas_a_leader[:, -1] = deltas_a_leader[:, -2]
        deltas_b_leader[:, -1] = deltas_b_leader[:, -2]
        
        return {
            'time': time,
            'X_follower': X_follower,
            'X_leader': X_leader,
            'Q_follower': Q_follower,
            'Q_leader': Q_leader,
            'S': S,
            'Z': Z,
            'deltas_a_follower': deltas_a_follower,
            'deltas_b_follower': deltas_b_follower,
            'deltas_a_leader': deltas_a_leader,
            'deltas_b_leader': deltas_b_leader,
            'arrivaltimes_a': arrivaltimes_a,
            'arrivaltimes_b': arrivaltimes_b,
            'pnl_follower': pnl_follower,
            'objective_follower': objective_follower,
            'intQ_follower': intQ_follower,
            'pnl_leader': pnl_leader,
            'objective_leader': objective_leader,
            'intQ_leader': intQ_leader,
            'S_mid_T': S_mid_T
        }
  
    def print_results(self, results):
        """Print summary statistics of simulation results."""
        print("FOLLOWER RESULTS:")
        print(f"  Terminal Q^F mean = {np.round(np.mean(results['Q_follower'][:, -1]), 4)}")
        print(f"  Terminal Q^F std = {np.round(np.std(results['Q_follower'][:, -1]), 4)}")
        print(f"  Terminal X^F mean = {np.round(np.mean(results['X_follower'][:, -1]), 4)}")
        print(f"  Terminal X^F std = {np.round(np.std(results['X_follower'][:, -1]), 4)}")
        print(f"  Terminal PnL^F mean = {np.round(np.mean(results['pnl_follower']), 4)}")
        print(f"  Terminal PnL^F std = {np.round(np.std(results['pnl_follower']), 4)}")
        print(f"  Terminal objective^F mean = {np.round(np.mean(results['objective_follower']), 4)}")
        print(f"  Terminal objective^F std = {np.round(np.std(results['objective_follower']), 4)}")
        print()
        print("LEADER RESULTS:")
        print(f"  Terminal Q^L mean = {np.round(np.mean(results['Q_leader'][:, -1]), 4)}")
        print(f"  Terminal Q^L std = {np.round(np.std(results['Q_leader'][:, -1]), 4)}")
        print(f"  Terminal X^L mean = {np.round(np.mean(results['X_leader'][:, -1]), 4)}")
        print(f"  Terminal X^L std = {np.round(np.std(results['X_leader'][:, -1]), 4)}")
        print(f"  Terminal PnL^L mean = {np.round(np.mean(results['pnl_leader']), 4)}")
        print(f"  Terminal PnL^L std = {np.round(np.std(results['pnl_leader']), 4)}")
        print(f"  Terminal objective^L mean = {np.round(np.mean(results['objective_leader']), 4)}")
        print(f"  Terminal objective^L std = {np.round(np.std(results['objective_leader']), 4)}")
    
    def plot_sample_paths(self, results, n_paths=3, start_path=7, figsize=(12, 8)):
        """Plot sample paths of key variables with Stackelberg terminology."""
        time = results['time']
        nmin = start_path
        nmax = nmin + n_paths
        
        fig, ax = plt.subplots(3, 3, figsize=figsize, sharey=False, sharex=True)
        
        # Plot inventories and Z process
        ax[0, 0].plot(time, results['Q_follower'][nmin:nmax, :].T, '--', alpha=0.6)
        ax[0, 0].plot(time, np.repeat(self.qmax, len(time)), 'k--', alpha=0.6)
        ax[0, 0].plot(time, np.repeat(self.qmin, len(time)), 'k--', alpha=0.6)
        ax[0, 0].set_ylabel(r'$Q^F_t$ (Follower)')
        
        ax[0, 1].plot(time, results['Q_leader'][nmin:nmax, :].T, '--', alpha=0.6)
        ax[0, 1].set_ylabel(r'$Q^L_t$ (Leader)')
        
        ax[0, 2].plot(time, results['Z'][nmin:nmax, :].T, '--', alpha=0.6)
        ax[0, 2].set_ylabel(r'$Z_t$')
        
        # Plot displacements
        ax[1, 0].plot(time, results['deltas_a_follower'][nmin:nmax, :].T, '--', alpha=0.6)
        ax[1, 0].set_ylabel(r'$\delta^{a,F}_t$ (Follower Ask)')
        
        ax[1, 1].plot(time, results['deltas_a_leader'][nmin:nmax, :].T, '--', alpha=0.6)
        ax[1, 1].set_ylabel(r'$\delta^{a,L}_t$ (Leader Ask)')
        
        ax[1, 2].plot(time, (results['deltas_a_follower'][nmin:nmax, :] - 
                            results['deltas_a_leader'][nmin:nmax, :]).T, '--', alpha=0.6)
        ax[1, 2].set_ylabel(r'$\delta^{a,F}_t - \delta^{a,L}_t$')
        
        ax[2, 0].plot(time, results['deltas_b_follower'][nmin:nmax, :].T, '--', alpha=0.6)
        ax[2, 0].set_ylabel(r'$\delta^{b,F}_t$ (Follower Bid)')
        
        ax[2, 1].plot(time, results['deltas_b_leader'][nmin:nmax, :].T, '--', alpha=0.6)
        ax[2, 1].set_ylabel(r'$\delta^{b,L}_t$ (Leader Bid)')
        
        ax[2, 2].plot(time, (results['deltas_b_follower'][nmin:nmax, :] - 
                            results['deltas_b_leader'][nmin:nmax, :]).T, '--', alpha=0.6)
        ax[2, 2].set_ylabel(r'$\delta^{b,F}_t - \delta^{b,L}_t$')
        
        # Add trade markers
        for i in range(nmin, nmax):
            # Follower trades
            follower_bought = np.where(np.diff(results['Q_follower'][i, :]) == 1)[0]
            follower_sold = np.where(np.diff(results['Q_follower'][i, :]) == -1)[0]
            
            if len(follower_bought) > 0:
                ax[0, 0].scatter(time[follower_bought], results['Q_follower'][i, follower_bought], 
                               marker="^", color='tab:green', alpha=0.8, label='Follower Buy' if i == nmin else "")
            if len(follower_sold) > 0:
                ax[0, 0].scatter(time[follower_sold], results['Q_follower'][i, follower_sold], 
                               marker="v", color='tab:red', alpha=0.8, label='Follower Sell' if i == nmin else "")
            
            # Leader trades
            leader_bought = np.where(np.diff(results['Q_leader'][i, :]) == 1)[0]
            leader_sold = np.where(np.diff(results['Q_leader'][i, :]) == -1)[0]
            
            if len(leader_bought) > 0:
                ax[0, 1].scatter(time[leader_bought], results['Q_leader'][i, leader_bought], 
                               marker="^", color='tab:blue', alpha=0.8, label='Leader Buy' if i == nmin else "")
            if len(leader_sold) > 0:
                ax[0, 1].scatter(time[leader_sold], results['Q_leader'][i, leader_sold], 
                               marker="v", color='tab:orange', alpha=0.8, label='Leader Sell' if i == nmin else "")
        
        # Set labels
        for i in range(3):
            ax[2, i].set_xlabel(r'$t$')
            for j in range(3):
                ax[i, j].grid(alpha=0.3)
        
        # Add theta to title
        fig.suptitle(f'Stackelberg Market Making Game (θ = {self.theta})', fontsize=14)
        plt.tight_layout()
        return fig, ax
    
    def optimize_leader_objective(self, a_range, b_range, fixed_params=None, sims=1000, Nt=500):
        """
        Evaluate leader's objective function over a grid of (a, b) values.
        
        Parameters:
        - a_range: array of 'a' values to test
        - b_range: array of 'b' values to test  
        - fixed_params: dict of other parameters to override
        - sims: number of simulations per (a,b) point
        - Nt: number of time steps per simulation
        
        Returns:
        - Dictionary with grid results for leader's objective
        """
        if fixed_params is None:
            fixed_params = {}
        
        # Create meshgrid
        A, B = np.meshgrid(a_range, b_range)
        leader_objectives = np.zeros_like(A)
        follower_objectives = np.zeros_like(A)
        
        print(f"Optimizing leader objective over {len(a_range)}×{len(b_range)} grid...")
        print(f"Running {sims} simulations with {Nt} steps for each point...")
        
        # Store original values
        original_a = self.a
        original_b = self.b
        original_params = {}
        for key, value in fixed_params.items():
            if hasattr(self, key):
                original_params[key] = getattr(self, key)
                setattr(self, key, value)
        
        try:
            total_points = len(a_range) * len(b_range)
            point = 0
            
            for i, a_val in enumerate(a_range):
                for j, b_val in enumerate(b_range):
                    point += 1
                    print(f"Point {point}/{total_points}: a={a_val:.3f}, b={b_val:.3f}")
                    
                    # Set current a, b values
                    self.a = a_val
                    self.b = b_val
                    
                    # Run simulation
                    results = self.simulate_stackelberg_game(Nt=Nt, sims=sims, show_progress=False)
                    
                    # Store objectives
                    leader_objectives[i, j] = np.mean(results['objective_leader'])
                    follower_objectives[i, j] = np.mean(results['objective_follower'])
                    
                    print(f"  Leader obj: {leader_objectives[i, j]:.4f}, Follower obj: {follower_objectives[i, j]:.4f}")
        
        finally:
            # Restore original values
            self.a = original_a
            self.b = original_b
            for key, value in original_params.items():
                setattr(self, key, value)
        
        return {
            'a_range': a_range,
            'b_range': b_range, 
            'A': A,
            'B': B,
            'leader_objectives': leader_objectives,
            'follower_objectives': follower_objectives
        }
    
    def plot_leader_objective_contour(self, grid_results, figsize=(12, 5)):
        """
        Plot contour plots of leader's objective function.
        
        Parameters:
        - grid_results: output from optimize_leader_objective
        - figsize: figure size
        """
        A = grid_results['A']
        B = grid_results['B'] 
        leader_obj = grid_results['leader_objectives']
        follower_obj = grid_results['follower_objectives']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Leader's objective contour
        contour1 = ax1.contourf(A, B, leader_obj, levels=20, cmap='viridis')
        ax1.contour(A, B, leader_obj, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        fig.colorbar(contour1, ax=ax1)
        ax1.set_xlabel('a (Ask baseline displacement)')
        ax1.set_ylabel('b (Bid baseline displacement)')
        ax1.set_title(f'Leader Objective Function\n(θ = {self.theta})')
        ax1.grid(True, alpha=0.3)
        
        # Find and mark maximum
        max_idx = np.unravel_index(np.argmax(leader_obj), leader_obj.shape)
        optimal_a = A[max_idx]
        optimal_b = B[max_idx]
        max_value = leader_obj[max_idx]
        
        ax1.plot(optimal_a, optimal_b, 'r*', markersize=15, label=f'Max: ({optimal_a:.3f}, {optimal_b:.3f})')
        ax1.legend()
        
        # Follower's objective contour  
        contour2 = ax2.contourf(A, B, follower_obj, levels=20, cmap='plasma')
        ax2.contour(A, B, follower_obj, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        fig.colorbar(contour2, ax=ax2)
        ax2.set_xlabel('a (Ask baseline displacement)')
        ax2.set_ylabel('b (Bid baseline displacement)')
        ax2.set_title(f'Follower Objective Function\n(θ = {self.theta})')
        ax2.grid(True, alpha=0.3)
        
        # Mark leader's optimum on follower's plot
        follower_at_leader_opt = follower_obj[max_idx]
        ax2.plot(optimal_a, optimal_b, 'r*', markersize=15, 
                label=f'Leader opt: {follower_at_leader_opt:.3f}')
        ax2.legend()
        
        plt.tight_layout()
        
        print(f"\nOptimization Results:")
        print(f"Leader's optimal (a*, b*) = ({optimal_a:.4f}, {optimal_b:.4f})")
        print(f"Leader's maximum objective = {max_value:.4f}")
        print(f"Follower's objective at leader optimum = {follower_at_leader_opt:.4f}")
        
        # Check if symmetric
        if abs(optimal_a - optimal_b) < 0.01:
            print(f"Result: Optimal strategy is approximately SYMMETRIC (a* ≈ b*)")
        else:
            print(f"Result: Optimal strategy is ASYMMETRIC")
            
        return fig, (ax1, ax2), (optimal_a, optimal_b, max_value)
    

    
    def _compute_follower_intensities(self, t):
        """
        Compute follower's optimal trading intensities Λ^{s,F}(t, q^F, q^L).
        
        The follower's intensity is based on their fill probability in price competition:
        Λ^{s,F}(t, q^F, q^L) = λ^s × P(Follower gets filled)
                             = λ^s × min(exp(-κ(δ^{s,F} - δ^{s,L})), 1)
        
        Returns matrices of size (n_F, n_L) for each intensity type.
        """
        
        n_F = 2 * self.qmax + 1  # Follower states
        n_L = 2 * self.qmax + 1  # Leader states
        
        # Initialize intensity matrices: lambda[i_F, i_L] where i_F is follower state, i_L is leader state
        lambda_a_F = np.zeros((n_F, n_L))
        lambda_b_F = np.zeros((n_F, n_L))
        
        z_avg = 0.0  # Average Z process (still an approximation, but better than averaging inventories)
        
        # Compute for each (q^F, q^L) state combination
        for i_F in range(n_F):
            q_F = self.qmax - i_F
            for i_L in range(n_L):
                q_L = self.qmax - i_L
                
                # Calculate follower's optimal displacements for this state
                delta_a_F, delta_b_F = self._calculate_follower_deltas(t, q_F, q_L, z_avg, take_maximum=True)
                
                # Calculate leader's displacements (depends on both inventories via beta and theta)
                delta_a_L, delta_b_L = self._calculate_leader_deltas(q_F, q_L, z_avg)
                
                # Fill probabilities based on price competition
                prob_a_F = min(np.exp(-self.kappa * (delta_a_F - delta_a_L)), 1.0)
                prob_b_F = min(np.exp(-self.kappa * (delta_b_F - delta_b_L)), 1.0)
                
                # Follower intensities = base intensity × fill probability
                # Use new arrival rate formula: lambda * exp(-kappa * (displacement + abs(beta) + abs(theta)))
                base_rate_a = self.lambda_a * np.exp(-self.kappa * (self.a + abs(self.beta) + abs(self.theta)))
                base_rate_b = self.lambda_b * np.exp(-self.kappa * (self.b + abs(self.beta) + abs(self.theta)))
                
                lambda_a_F[i_F, i_L] = base_rate_a * prob_a_F
                lambda_b_F[i_F, i_L] = base_rate_b * prob_b_F
        
        return {
            'lambda_a_F': lambda_a_F,  # Shape: (n_F, n_L)
            'lambda_b_F': lambda_b_F   # Shape: (n_F, n_L)
        }
    
    def _build_sylvester_matrices(self, t, follower_intensities):
        """
        Build matrices A1(t), A2(t), B(t) for the Sylvester equation.
        
        From Proposition 2.5 in the PDF:
        ∂H/∂t = A1*H + H*A2 + B
        
        where H(t, q^L, q^F) is the leader's value function correction.
        Now with full state dependence on (q^L, q^F).
        """
        n_L = 2 * self.qmax + 1
        n_F = 2 * self.qmax + 1
        
        # Initialize matrices
        A1 = np.zeros((n_L, n_L))
        A2 = np.zeros((n_F, n_F))  
        B = np.zeros((n_L, n_F))
        
        lambda_a_F = follower_intensities['lambda_a_F']  # Shape: (n_F, n_L)
        lambda_b_F = follower_intensities['lambda_b_F']  # Shape: (n_F, n_L)
        
        # Build A1 matrix (leader inventory transitions)
        # Average over follower states to derive effective leader rates
        for i in range(n_L):
            q_L = self.qmax - i
            
            # Average leader transition rates over all follower states
            # This is still an approximation, but much better than using a fixed average
            avg_lambda_a_F_for_qL = np.mean(lambda_a_F[:, i])  # Average over follower states for this leader state
            avg_lambda_b_F_for_qL = np.mean(lambda_b_F[:, i])
            
            # Leader gets remaining market order flow from the new base arrival rates
            base_rate_a = self.lambda_a * np.exp(-self.kappa * (self.a + abs(self.beta) + abs(self.theta)))
            base_rate_b = self.lambda_b * np.exp(-self.kappa * (self.b + abs(self.beta) + abs(self.theta)))
            
            lambda_a_L = max(base_rate_a - avg_lambda_a_F_for_qL, 0)
            lambda_b_L = max(base_rate_b - avg_lambda_b_F_for_qL, 0)
            
            # Handle boundary conditions properly with index mapping i = qmax - qL
            # Ask (sell) reduces qL -> i increases (i -> i+1); not allowed at i == n_L-1
            # Bid (buy) increases qL -> i decreases (i -> i-1); not allowed at i == 0
            can_sell = (i < n_L - 1)
            can_buy = (i > 0)
            
            # Effective rates considering boundary conditions
            eff_lambda_a_L = lambda_a_L if can_sell else 0.0  # i -> i+1
            eff_lambda_b_L = lambda_b_L if can_buy else 0.0   # i -> i-1
            
            # Diagonal terms (outflow rate from state i)
            A1[i, i] = -(eff_lambda_a_L + eff_lambda_b_L)
            
            # Off-diagonal terms (inflow rates to state i)
            # Row-sum zero generator: A1[i, j] is rate from i -> j
            if can_sell:
                A1[i, i+1] = eff_lambda_a_L  # ask
            if can_buy:
                A1[i, i-1] = eff_lambda_b_L  # bid
        
        # Build A2 matrix (follower inventory transitions) as a row-sum zero generator
        for j in range(n_F):
            # Average follower intensities at current follower state j across leader states
            avg_lambda_a_F_at_j = np.mean(lambda_a_F[j, :])  # ask at j: j -> j+1
            avg_lambda_b_F_at_j = np.mean(lambda_b_F[j, :])  # bid at j: j -> j-1

            # Boundary-aware outgoing rates from state j
            out_ask = avg_lambda_a_F_at_j if j < n_F - 1 else 0.0
            out_bid = avg_lambda_b_F_at_j if j > 0 else 0.0

            # Off-diagonals: transitions from j to neighbors
            if j < n_F - 1:
                A2[j, j+1] = out_ask  # ask moves to higher index
            if j > 0:
                A2[j, j-1] = out_bid  # bid moves to lower index

            # Diagonal is negative total outflow
            A2[j, j] = -(out_ask + out_bid)
        
        # Build B matrix (source/running cost terms)
        # Now fully state-dependent
        for i in range(n_L):
            q_L = self.qmax - i
            for j in range(n_F):
                q_F = self.qmax - j
                
                # Initialize with running inventory penalty
                B[i, j] = -self.zeta_leader * (q_L**2)
                
                # Leader's strategy (depends on both q_L and q_F via theta)
                delta_a_L = self.a - self.beta * q_L - self.theta * q_F
                delta_b_L = self.b + self.beta * q_L + self.theta * q_F
                
                # Expected revenue from trading at this specific (q^L, q^F) state
                # Use new arrival rate formula for base rates
                base_rate_a = self.lambda_a * np.exp(-self.kappa * (self.a + abs(self.beta) + abs(self.theta)))
                base_rate_b = self.lambda_b * np.exp(-self.kappa * (self.b + abs(self.beta) + abs(self.theta)))
                
                lambda_a_L_eff = max(base_rate_a - lambda_a_F[j, i], 0)
                lambda_b_L_eff = max(base_rate_b - lambda_b_F[j, i], 0)
                
                # Revenue contribution (expected cash flow rate)
                B[i, j] += lambda_a_L_eff * delta_a_L + lambda_b_L_eff * (-delta_b_L)
        
        return A1, A2, B
    
    def _compute_pointwise_intensities(self, t):
        """
        Compute pointwise intensities for ODE solver.
        Returns dict with lambda_a_F, lambda_b_F, lambda_a_L, lambda_b_L of shape (n_F, n_L).
        """
        n_F = 2 * self.qmax + 1
        n_L = 2 * self.qmax + 1
        lambda_a_F = np.zeros((n_F, n_L))
        lambda_b_F = np.zeros((n_F, n_L))
        lambda_a_L = np.zeros((n_F, n_L))
        lambda_b_L = np.zeros((n_F, n_L))

        for i_F in range(n_F):
            q_F = self.qmax - i_F
            for i_L in range(n_L):
                q_L = self.qmax - i_L
                # follower deltas depend on both q_F, q_L
                delta_a_F, delta_b_F = self._calculate_follower_deltas(t, q_F, q_L, 0.0, take_maximum=True)
                # leader deltas depend on both q_F, q_L
                delta_a_L, delta_b_L = self._calculate_leader_deltas(q_F, q_L, 0.0)

                # Price competition probabilities
                prob_a_F = min(np.exp(-self.kappa * (delta_a_F - delta_a_L)), 1.0)
                prob_b_F = min(np.exp(-self.kappa * (delta_b_F - delta_b_L)), 1.0)

                # Use new arrival rate formula for base rates
                base_rate_a = self.lambda_a * np.exp(-self.kappa * (self.a + abs(self.beta) + abs(self.theta)))
                base_rate_b = self.lambda_b * np.exp(-self.kappa * (self.b + abs(self.beta) + abs(self.theta)))
                
                lambda_a_F[i_F, i_L] = base_rate_a * prob_a_F
                lambda_a_L[i_F, i_L] = base_rate_a - lambda_a_F[i_F, i_L]

                lambda_b_F[i_F, i_L] = base_rate_b * prob_b_F
                lambda_b_L[i_F, i_L] = base_rate_b - lambda_b_F[i_F, i_L]

        return {
            'lambda_a_F': lambda_a_F,
            'lambda_b_F': lambda_b_F,
            'lambda_a_L': lambda_a_L,
            'lambda_b_L': lambda_b_L,
        }
    
    




    def solve_leader_objective_odes_utils_style(self, Nt=400):
        """
        Solve leader's objective using utils.py backward ODE approach.
        
        Based on the HJB equation from the PDF:
        ∂u/∂t + (1/2)σ²∂²u/∂s² + r(s,x,q^L,q^F,t)∂u/∂x + Σ λ^i[u(jump_i) - u] + L[u] = 0
        
        For our affine ansatz u(t,s,x,q^L,q^F) = x + q^L·s + h(t,q^L,q^F),
        this reduces to a backward ODE for h(t,q^L,q^F).
        
        The generator includes:
        - Leader inventory transitions via ask/bid intensities  
        - Follower inventory transitions (affecting θ terms)
        - Running costs: -ζ(q^L)² and revenue from trading
        """
        timesteps = np.linspace(0.0, self.T, Nt + 1)
        n_L = 2 * self.qmax + 1
        n_F = 2 * self.qmax + 1
        
        # Build the backward ODE system: dH/dt = F(t, H)
        # where H is flattened as vector of size (n_L * n_F)
        def _Gt(t, H_vec):
            # Reshape vector back to matrix form
            H = H_vec.reshape((n_L, n_F))
            
            # Compute pointwise intensities at time t
            intens = self._compute_pointwise_intensities(t)
            
            # Initialize derivative
            dH = np.zeros((n_L, n_F))
            
            # Loop over all states (i,j) ≡ (q^L, q^F)
            for i in range(n_L):
                q_L = self.qmax - i
                for j in range(n_F):
                    q_F = self.qmax - j
                    
                    # Running cost: -ζ(q^L)²
                    running_cost = -self.zeta_leader * (q_L**2)
                    
                    # Revenue from leader's trading at this state
                    delta_a_L = self.a - self.beta * q_L - self.theta * q_F  
                    delta_b_L = self.b + self.beta * q_L + self.theta * q_F
                    
                    revenue = (intens['lambda_a_L'][j, i] * delta_a_L + 
                              intens['lambda_b_L'][j, i] * delta_b_L)
                    
                    # Generator action on H: Σ λ[H(next_state) - H(current_state)]
                    generator_term = 0.0
                    
                    # Leader ask: i -> i+1 (if boundary allows)
                    if i < n_L - 1:
                        lam_a_L = intens['lambda_a_L'][j, i]
                        generator_term += lam_a_L * (H[i+1, j] - H[i, j])
                    
                    # Leader bid: i -> i-1 (if boundary allows)  
                    if i > 0:
                        lam_b_L = intens['lambda_b_L'][j, i]
                        generator_term += lam_b_L * (H[i-1, j] - H[i, j])
                    
                    # Follower ask: j -> j+1 (if boundary allows)
                    if j < n_F - 1:
                        lam_a_F = intens['lambda_a_F'][j, i]
                        generator_term += lam_a_F * (H[i, j+1] - H[i, j])
                    
                    # Follower bid: j -> j-1 (if boundary allows)
                    if j > 0:
                        lam_b_F = intens['lambda_b_F'][j, i]
                        generator_term += lam_b_F * (H[i, j-1] - H[i, j])
                    
                    # Backward HJB: ∂h/∂t = -[running_cost + revenue + generator_term]
                    dH[i, j] = -(running_cost + revenue + generator_term)
            
            return dH.flatten()
        
        # Terminal condition: H(T, q^L, q^F) = -η(q^L)²
        H_T = np.zeros((n_L, n_F))
        for i in range(n_L):
            q_L_i = self.qmax - i
            H_T[i, :] = -self.eta_leader * (q_L_i**2)
        
        # Solve backward using utils.py style solve_ivp
        sol = solve_ivp(
            fun=_Gt,
            t_span=(self.T, 0.0),  # backward from T to 0
            y0=H_T.flatten(),
            t_eval=timesteps[::-1],  # decreasing times T, T-dt, ..., 0
            method='BDF',
            rtol=1e-6,
            atol=1e-8
        )
        
        # Reshape solution back to (n_L, n_F, Nt+1) format
        H = np.zeros((n_L, n_F, Nt + 1))
        for m in range(Nt + 1):
            H[:, :, m] = sol.y[:, m].reshape((n_L, n_F))
        
        # Flip to forward time order: 0, dt, 2dt, ..., T
        H = H[:, :, ::-1]
        
        return {
            'H': H,
            'timesteps': timesteps,
            'n_leader': n_L,
            'n_follower': n_F,
            'ode_success': sol.success,
            'ode_message': sol.message,
        }

    def evaluate_leader_objective_odes_kronecker(self, a_test, b_test, Nt=400, method='BDF'):
        """
        Evaluate leader's objective u(0, S0, 0, 0, 0) via the Kronecker ODE-based solver for a given (a,b).
        Returns the scalar H(0, qL=0, qF=0).
        """
        original_a, original_b = self.a, self.b
        try:
            self.a, self.b = a_test, b_test
            sol = self.solve_leader_objective_odes(Nt=Nt, method=method)
            H = sol['H']
            i_zero = self.qmax  # qL = 0
            j_zero = self.qmax  # qF = 0
            return H[i_zero, j_zero, 0]
        finally:
            self.a, self.b = original_a, original_b

    def evaluate_leader_objective_odes(self, a_test, b_test, Nt=400, method='BDF'):
        """
        Evaluate leader's objective u(0, S0, 0, 0, 0) via the corrected ODE-based solver.
        Returns the scalar H(0, qL=0, qF=0).
        """
        original_a, original_b = self.a, self.b
        try:
            self.a, self.b = a_test, b_test
            sol = self.solve_leader_objective_odes_utils_style(Nt=Nt)
            H = sol['H']
            i_zero = self.qmax  # qL = 0
            j_zero = self.qmax  # qF = 0
            return H[i_zero, j_zero, 0]
        finally:
            self.a, self.b = original_a, original_b

    def optimize_leader_objective_odes(self, a_range, b_range, Nt=400):
        """
        Optimize leader's objective using ODE (utils style) approach instead of Monte Carlo or PIDE.
        
        Parameters:
        - a_range: array of 'a' values to test
        - b_range: array of 'b' values to test
        - Nt: number of time steps for ODE solver
        
        Returns:
        - Dictionary with grid results
        """
        
        # Create meshgrid
        A, B = np.meshgrid(a_range, b_range)
        leader_objectives = np.zeros_like(A)
        
        print(f"Optimizing leader objective using ODE (utils style) over {len(a_range)}×{len(b_range)} grid...")
        
        total_points = len(a_range) * len(b_range)
        point = 0
        
        for i, a_val in enumerate(a_range):
            for j, b_val in enumerate(b_range):
                point += 1
                print(f"Point {point}/{total_points}: a={a_val:.3f}, b={b_val:.3f}")
                
                # Evaluate using ODE approach
                objective_value = self.evaluate_leader_objective_odes(a_val, b_val, Nt=Nt)
                leader_objectives[i, j] = objective_value
                
                print(f"  Leader objective (ODE): {objective_value:.4f}")
        
        return {
            'a_range': a_range,
            'b_range': b_range,
            'A': A, 
            'B': B,
            'leader_objectives': leader_objectives
        }

    def plot_leader_objective_contour_odes(self, grid_results, figsize=(6, 5)):
        """
        Plot contour for the leader's objective obtained via the ODE (utils style) approach.

        Parameters:
        - grid_results: output from optimize_leader_objective_odes
        - figsize: figure size
        """
        A = grid_results['A']
        B = grid_results['B']
        leader_obj = grid_results['leader_objectives']

        fig, ax = plt.subplots(1, 1, figsize=figsize)
        contour = ax.contourf(A, B, leader_obj, levels=20, cmap='viridis')
        ax.contour(A, B, leader_obj, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        fig.colorbar(contour, ax=ax)
        ax.set_xlabel('a (Ask baseline displacement)')
        ax.set_ylabel('b (Bid baseline displacement)')
        ax.set_title(f'Leader Objective (ODE - Utils Style)\n(θ = {self.theta})')
        ax.grid(True, alpha=0.3)

        # Mark maximum
        max_idx = np.unravel_index(np.argmax(leader_obj), leader_obj.shape)
        optimal_a = A[max_idx]
        optimal_b = B[max_idx]
        max_value = leader_obj[max_idx]
        ax.plot(optimal_a, optimal_b, 'r*', markersize=15, label=f'Max: ({optimal_a:.3f}, {optimal_b:.3f})')
        ax.legend()

        plt.tight_layout()
        return fig, ax, (optimal_a, optimal_b, max_value)