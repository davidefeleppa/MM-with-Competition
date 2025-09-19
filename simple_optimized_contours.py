import numpy as np
import matplotlib.pyplot as plt
from mm_stackelberg_with_theta import MarketMakingStackelbergWithTheta
from multiprocessing import Pool
from functools import partial
from tqdm import tqdm
import time

def evaluate_single_point(args):
    """Helper function for parallel evaluation - keeps original computation logic."""
    a_val, b_val, theta, beta, ode_Nt, seed = args
    
    # Create model instance for this worker
    mm = MarketMakingStackelbergWithTheta(
        a=a_val,
        b=b_val,
        beta=beta,
        theta=theta,
        seed=seed
    )
    
    try:
        objective_value = mm.evaluate_leader_objective_odes(a_val, b_val, Nt=ode_Nt)
        return (a_val, b_val, objective_value)
    except Exception as e:
        print(f"Error at (a={a_val:.3f}, b={b_val:.3f}): {e}")
        return (a_val, b_val, np.nan)

def compute_theta_contours_parallel(theta_values, n_points=11, a_bounds=(0.0, 1.0), 
                                  b_bounds=(0.0, 1.0), ode_Nt=200, n_processes=4, seed=12345, save_path=None):
    """
    Compute contours using parallel processing - simple version.
    """
    # Set font size
    plt.rcParams.update({
        'font.size': 20,
        'mathtext.fontset': 'cm',
        'font.family': 'STIXGeneral'
    })
    
    # Create grid
    a_range = np.linspace(a_bounds[0], a_bounds[1], n_points)
    b_range = np.linspace(b_bounds[0], b_bounds[1], n_points)
    
    # Create figure with square subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Calculate aspect ratio to force square plots regardless of data range
    a_range_size = a_bounds[1] - a_bounds[0]
    b_range_size = b_bounds[1] - b_bounds[0]
    aspect_ratio = a_range_size / b_range_size
    
    # Make plots square by setting proper aspect ratio
    for ax in axes:
        ax.set_aspect(aspect_ratio, adjustable='box')
    
    for idx, theta in enumerate(theta_values):
        print(f"\\nComputing contours for theta = {theta} using {n_processes} processes")
        
        # Create parameter combinations for parallel processing
        param_combinations = [(a, b, theta, 0.1, ode_Nt, seed) 
                            for a in a_range for b in b_range]
        
        start_time = time.time()
        
        # Parallel computation
        with Pool(processes=n_processes) as pool:
            results = list(tqdm(
                pool.imap(evaluate_single_point, param_combinations),
                total=len(param_combinations),
                desc=f"θ={theta}"
            ))
        
        computation_time = time.time() - start_time
        
        # Reconstruct grid
        A, B = np.meshgrid(a_range, b_range)
        leader_obj = np.zeros_like(A)
        
        for a_val, b_val, obj_val in results:
            i = np.argmin(np.abs(b_range - b_val))  # b corresponds to rows
            j = np.argmin(np.abs(a_range - a_val))  # a corresponds to columns
            leader_obj[i, j] = obj_val
        
        # Create contour plot
        ax = axes[idx]
        
        if not np.all(np.isnan(leader_obj)):
            contour = ax.contourf(A, B, leader_obj, levels=20, cmap='viridis')
            ax.contour(A, B, leader_obj, levels=20, colors='black', alpha=0.3, linewidths=0.5)
            
            # Add colorbar for each subplot with custom size
            cbar = fig.colorbar(contour, ax=ax, shrink=0.6, pad=0.15)
            
            # Find and mark maximum
            max_idx = np.unravel_index(np.nanargmax(leader_obj), leader_obj.shape)
            optimal_a = A[max_idx]
            optimal_b = B[max_idx]
            max_value = leader_obj[max_idx]
            
            ax.plot(optimal_a, optimal_b, 'r*', markersize=15)
            print(f"Theta = {theta}: Optimal (a*, b*) = ({optimal_a:.4f}, {optimal_b:.4f}), obj = {max_value:.4f}")
            print(f"Computation time: {computation_time/60:.2f} minutes")
        else:
            print(f"Warning: All values were NaN for theta = {theta}")
        
        ax.set_xlabel(r'$a$')
        ax.set_ylabel(r'$b$')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()
    
    print("\\nSimple optimized contour plots generated successfully!")

def compute_ab_beta_contours_parallel(theta_values=[0.0, 0.1, 0.5], n_points=11, 
                                    ab_bounds=(0.0, 1.0), beta_bounds=(0.0, 0.5), 
                                    ode_Nt=200, n_processes=4, seed=12345, save_path=None):
    """
    Compute a=b vs beta contours for multiple theta values using parallel processing.
    Creates 1x3 subplots for different theta values.
    """
    print(f"\\nComputing a=b vs beta contours for theta = {theta_values} using {n_processes} processes")
    
    # Create ranges
    ab_range = np.linspace(ab_bounds[0], ab_bounds[1], n_points)
    beta_range = np.linspace(beta_bounds[0], beta_bounds[1], n_points)
    
    # Create figure with 1x3 square subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Calculate aspect ratio to force square plots regardless of data range
    ab_range_size = ab_bounds[1] - ab_bounds[0]
    beta_range_size = beta_bounds[1] - beta_bounds[0]
    aspect_ratio = ab_range_size / beta_range_size
    
    # Make plots square by setting proper aspect ratio
    for ax in axes:
        ax.set_aspect(aspect_ratio, adjustable='box')
    
    for idx, theta in enumerate(theta_values):
        print(f"Computing a=b vs beta for theta = {theta}")
        
        # Create parameter combinations for this theta
        param_combinations = [(ab_val, ab_val, theta, beta_val, ode_Nt, seed)
                            for ab_val in ab_range for beta_val in beta_range]
        
        start_time = time.time()
        
        # Parallel computation
        with Pool(processes=n_processes) as pool:
            results = list(tqdm(
                pool.imap(evaluate_single_point, param_combinations),
                total=len(param_combinations),
                desc=f"θ={theta} a=b vs β"
            ))
        
        computation_time = time.time() - start_time
        
        # Reconstruct grid
        AB, BETA = np.meshgrid(ab_range, beta_range)
        leader_objectives = np.zeros_like(AB)
        
        # Fill the grid with results
        result_dict = {(r[0], combo[3]): r[2] for r, combo in zip(results, param_combinations)}
        
        for i, beta_val in enumerate(beta_range):
            for j, ab_val in enumerate(ab_range):
                leader_objectives[i, j] = result_dict.get((ab_val, beta_val), np.nan)
        
        # Create contour plot
        ax = axes[idx]
        
        if not np.all(np.isnan(leader_objectives)):
            contour = ax.contourf(AB, BETA, leader_objectives, levels=20, cmap='viridis')
            ax.contour(AB, BETA, leader_objectives, levels=20, colors='black', alpha=0.3, linewidths=0.5)
            
            # Add colorbar for each subplot with custom size
            cbar = fig.colorbar(contour, ax=ax, shrink=0.6, pad=0.15)
            
            # Find and mark maximum
            max_idx = np.unravel_index(np.nanargmax(leader_objectives), leader_objectives.shape)
            optimal_ab = AB[max_idx]
            optimal_beta = BETA[max_idx]
            max_value = leader_objectives[max_idx]
            
            ax.plot(optimal_ab, optimal_beta, 'r*', markersize=15)
            print(f"Theta = {theta}: Optimal a=b*={optimal_ab:.4f}, beta*={optimal_beta:.4f}, obj*={max_value:.4f}")
            print(f"Computation time: {computation_time/60:.2f} minutes")
        else:
            print(f"Warning: All values were NaN for theta = {theta}")
        
        # Fix LaTeX parsing error by using raw strings and simpler expressions
        ax.set_xlabel(r'$a = b$')  
        ax.set_ylabel(r'$\beta$')  # Use \beta instead of \\beta
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()
    
    print("a=b vs beta contour plots generated successfully!")

def performance_comparison(n_processes=4, seed=12345):
    """Compare serial vs parallel performance."""
    print("=== Performance Comparison ===")
    
    # Test parameters
    theta_test = 0.1
    n_points_test = 5  # Small grid for testing
    a_range_test = np.linspace(0.1, 0.5, n_points_test)
    b_range_test = np.linspace(0.1, 0.5, n_points_test)
    ode_Nt_test = 100
    
    total_evaluations = len(a_range_test) * len(b_range_test)
    
    # Serial computation
    print(f"\\nSerial computation ({total_evaluations} evaluations)...")
    mm_serial = MarketMakingStackelbergWithTheta(theta=theta_test, seed=seed)
    
    start_time = time.time()
    serial_results = []
    for a_val in a_range_test:
        for b_val in b_range_test:
            obj_val = mm_serial.evaluate_leader_objective_odes(a_val, b_val, Nt=ode_Nt_test)
            serial_results.append((a_val, b_val, obj_val))
    serial_time = time.time() - start_time
    
    # Parallel computation
    print(f"Parallel computation ({total_evaluations} evaluations, {n_processes} processes)...")
    param_combinations = [(a, b, theta_test, 0.1, ode_Nt_test, seed) 
                        for a in a_range_test for b in b_range_test]
    
    start_time = time.time()
    with Pool(processes=n_processes) as pool:
        parallel_results = pool.map(evaluate_single_point, param_combinations)
    parallel_time = time.time() - start_time
    
    # Results
    speedup = serial_time / parallel_time
    print(f"\\nResults:")
    print(f"Serial time: {serial_time:.2f}s")
    print(f"Parallel time: {parallel_time:.2f}s")
    print(f"Speedup: {speedup:.2f}x")
    print(f"Efficiency: {speedup/n_processes*100:.1f}%")
    
    # Verify results are similar
    serial_objs = [r[2] for r in serial_results]
    parallel_objs = [r[2] for r in parallel_results if not np.isnan(r[2])]
    
    if len(parallel_objs) == len(serial_objs):
        max_diff = max(abs(s - p) for s, p in zip(serial_objs, parallel_objs))
        print(f"Maximum result difference: {max_diff:.8f}")
    
    return speedup

def evaluate_single_point_montecarlo(args):
    """Helper function for Monte Carlo evaluation - uses simulation instead of ODE."""
    a_val, b_val, theta, beta, sims, Nt, seed = args
    
    # Create model instance for this worker
    mm = MarketMakingStackelbergWithTheta(
        a=a_val,
        b=b_val,
        beta=beta,
        theta=theta,
        seed=seed
    )
    
    try:
        # Use simulation instead of ODE
        results = mm.simulate_stackelberg_game(Nt=Nt, sims=sims, show_progress=False)
        objective_value = np.mean(results['objective_leader'])
        return (a_val, b_val, objective_value)
    except Exception as e:
        print(f"Error at (a={a_val:.3f}, b={b_val:.3f}): {e}")
        return (a_val, b_val, np.nan)

def evaluate_single_point_beta_theta(args):
    """Helper function for beta-theta parameter sweep."""
    beta_val, theta_val, a_fixed, b_fixed, ode_Nt, seed = args
    
    # Create model instance for this worker
    mm = MarketMakingStackelbergWithTheta(
        a=a_fixed,
        b=b_fixed,
        beta=beta_val,
        theta=theta_val,
        seed=seed
    )
    
    try:
        objective_value = mm.evaluate_leader_objective_odes(a_fixed, b_fixed, Nt=ode_Nt)
        return (beta_val, theta_val, objective_value)
    except Exception as e:
        print(f"Error at (β={beta_val:.3f}, θ={theta_val:.3f}): {e}")
        return (beta_val, theta_val, np.nan)

def evaluate_single_point_beta_theta_mc(args):
    """Helper function for beta-theta parameter sweep using Monte Carlo."""
    beta_val, theta_val, a_fixed, b_fixed, sims, Nt, seed = args
    
    # Create model instance for this worker
    mm = MarketMakingStackelbergWithTheta(
        a=a_fixed,
        b=b_fixed,
        beta=beta_val,
        theta=theta_val,
        seed=seed
    )
    
    try:
        results = mm.simulate_stackelberg_game(Nt=Nt, sims=sims, show_progress=False)
        objective_value = np.mean(results['objective_leader'])
        return (beta_val, theta_val, objective_value)
    except Exception as e:
        print(f"Error at (β={beta_val:.3f}, θ={theta_val:.3f}): {e}")
        return (beta_val, theta_val, np.nan)

def compute_theta_contours_montecarlo(theta_values, n_points=11, a_bounds=(0.0, 1.0), 
                                    b_bounds=(0.0, 1.0), sims=1000, Nt=200, n_processes=4, seed=12345, save_path=None):
    """
    Compute contours using Monte Carlo simulation instead of ODEs.
    """
    # Set font size
    plt.rcParams.update({
        'font.size': 20,
        'mathtext.fontset': 'cm',
        'font.family': 'STIXGeneral'
    })
    
    # Create grid
    a_range = np.linspace(a_bounds[0], a_bounds[1], n_points)
    b_range = np.linspace(b_bounds[0], b_bounds[1], n_points)
    
    # Create figure with square subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Calculate aspect ratio to force square plots regardless of data range
    a_range_size = a_bounds[1] - a_bounds[0]
    b_range_size = b_bounds[1] - b_bounds[0]
    aspect_ratio = a_range_size / b_range_size
    
    # Make plots square by setting proper aspect ratio
    for ax in axes:
        ax.set_aspect(aspect_ratio, adjustable='box')
    
    for idx, theta in enumerate(theta_values):
        print(f"\\nComputing Monte Carlo contours for theta = {theta} using {n_processes} processes")
        
        # Create parameter combinations for parallel processing
        param_combinations = [(a, b, theta, 0.1, sims, Nt, seed) 
                            for a in a_range for b in b_range]
        
        start_time = time.time()
        
        # Parallel computation
        with Pool(processes=n_processes) as pool:
            results = list(tqdm(
                pool.imap(evaluate_single_point_montecarlo, param_combinations),
                total=len(param_combinations),
                desc=f"θ={theta} (MC)"
            ))
        
        computation_time = time.time() - start_time
        
        # Reconstruct grid
        A, B = np.meshgrid(a_range, b_range)
        leader_obj = np.zeros_like(A)
        
        for a_val, b_val, obj_val in results:
            i = np.argmin(np.abs(b_range - b_val))  # b corresponds to rows
            j = np.argmin(np.abs(a_range - a_val))  # a corresponds to columns
            leader_obj[i, j] = obj_val
        
        # Create contour plot
        ax = axes[idx]
        
        if not np.all(np.isnan(leader_obj)):
            contour = ax.contourf(A, B, leader_obj, levels=20, cmap='viridis')
            ax.contour(A, B, leader_obj, levels=20, colors='black', alpha=0.3, linewidths=0.5)
            
            # Add colorbar for each subplot with custom size
            cbar = fig.colorbar(contour, ax=ax, shrink=0.6, pad=0.15)
            
            # Find and mark maximum
            max_idx = np.unravel_index(np.nanargmax(leader_obj), leader_obj.shape)
            optimal_a = A[max_idx]
            optimal_b = B[max_idx]
            max_value = leader_obj[max_idx]
            
            ax.plot(optimal_a, optimal_b, 'r*', markersize=15)
            print(f"Theta = {theta}: Optimal (a*, b*) = ({optimal_a:.4f}, {optimal_b:.4f}), obj = {max_value:.4f}")
            print(f"Computation time: {computation_time/60:.2f} minutes")
        else:
            print(f"Warning: All values were NaN for theta = {theta}")
        
        ax.set_xlabel(r'$a$')
        ax.set_ylabel(r'$b$')
        ax.set_title(f'θ = {theta} (Monte Carlo)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Monte Carlo plot saved to: {save_path}")
    
    plt.show()
    
    print("\\nMonte Carlo contour plots generated successfully!")

def compute_ab_beta_contours_montecarlo(theta_values=[0.0, 0.1, 0.5], n_points=11, 
                                      ab_bounds=(0.0, 1.0), beta_bounds=(0.0, 0.5), 
                                      sims=1000, Nt=200, n_processes=4, seed=12345, save_path=None):
    """
    Compute a=b vs beta contours using Monte Carlo simulation.
    """
    print(f"\\nComputing Monte Carlo a=b vs beta contours for theta = {theta_values} using {n_processes} processes")
    
    # Create ranges
    ab_range = np.linspace(ab_bounds[0], ab_bounds[1], n_points)
    beta_range = np.linspace(beta_bounds[0], beta_bounds[1], n_points)
    
    # Create figure with 1x3 square subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Calculate aspect ratio to force square plots regardless of data range
    ab_range_size = ab_bounds[1] - ab_bounds[0]
    beta_range_size = beta_bounds[1] - beta_bounds[0]
    aspect_ratio = ab_range_size / beta_range_size
    
    # Make plots square by setting proper aspect ratio
    for ax in axes:
        ax.set_aspect(aspect_ratio, adjustable='box')
    
    for idx, theta in enumerate(theta_values):
        print(f"Computing Monte Carlo a=b vs beta for theta = {theta}")
        
        # Create parameter combinations for this theta
        param_combinations = [(ab_val, ab_val, theta, beta_val, sims, Nt, seed)
                            for ab_val in ab_range for beta_val in beta_range]
        
        start_time = time.time()
        
        # Parallel computation
        with Pool(processes=n_processes) as pool:
            results = list(tqdm(
                pool.imap(evaluate_single_point_montecarlo, param_combinations),
                total=len(param_combinations),
                desc=f"θ={theta} a=b vs β (MC)"
            ))
        
        computation_time = time.time() - start_time
        
        # Reconstruct grid
        AB, BETA = np.meshgrid(ab_range, beta_range)
        leader_objectives = np.zeros_like(AB)
        
        # Fill the grid with results
        result_dict = {(r[0], combo[3]): r[2] for r, combo in zip(results, param_combinations)}
        
        for i, beta_val in enumerate(beta_range):
            for j, ab_val in enumerate(ab_range):
                leader_objectives[i, j] = result_dict.get((ab_val, beta_val), np.nan)
        
        # Create contour plot
        ax = axes[idx]
        
        if not np.all(np.isnan(leader_objectives)):
            contour = ax.contourf(AB, BETA, leader_objectives, levels=20, cmap='viridis')
            ax.contour(AB, BETA, leader_objectives, levels=20, colors='black', alpha=0.3, linewidths=0.5)
            
            # Add colorbar for each subplot with custom size
            cbar = fig.colorbar(contour, ax=ax, shrink=0.6, pad=0.15)
            
            # Find and mark maximum
            max_idx = np.unravel_index(np.nanargmax(leader_objectives), leader_objectives.shape)
            optimal_ab = AB[max_idx]
            optimal_beta = BETA[max_idx]
            max_value = leader_objectives[max_idx]
            
            ax.plot(optimal_ab, optimal_beta, 'r*', markersize=15)
            print(f"Theta = {theta}: Optimal a=b*={optimal_ab:.4f}, beta*={optimal_beta:.4f}, obj*={max_value:.4f}")
            print(f"Computation time: {computation_time/60:.2f} minutes")
        else:
            print(f"Warning: All values were NaN for theta = {theta}")
        
        # Fix LaTeX parsing error by using raw strings and simpler expressions
        ax.set_xlabel(r'$a = b$')  
        ax.set_ylabel(r'$\beta$')
        ax.set_title(f'θ = {theta} (Monte Carlo)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Monte Carlo plot saved to: {save_path}")
    
    plt.show()
    
    print("Monte Carlo a=b vs beta contour plots generated successfully!")

def compute_beta_theta_contours(a_fixed=0.5, b_fixed=0.5, n_points=15, 
                               beta_bounds=(0.0, 1.0), theta_bounds=(0.0, 1.0), 
                               ode_Nt=200, n_processes=4, seed=12345, save_path=None):
    """
    Compute beta vs theta contours for leader's objective using ODE method.
    """
    print(f"\\nComputing β vs θ contours using ODE method with fixed a={a_fixed}, b={b_fixed}")
    print(f"Using {n_points}×{n_points} grid and {n_processes} processes")
    
    # Set font size
    plt.rcParams.update({
        'font.size': 20,
        'mathtext.fontset': 'cm',
        'font.family': 'STIXGeneral'
    })
    
    # Create ranges
    beta_range = np.linspace(beta_bounds[0], beta_bounds[1], n_points)
    theta_range = np.linspace(theta_bounds[0], theta_bounds[1], n_points)
    
    # Create figure with square subplot
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    # Calculate aspect ratio to force square plots regardless of data range
    beta_range_size = beta_bounds[1] - beta_bounds[0]
    theta_range_size = theta_bounds[1] - theta_bounds[0]
    aspect_ratio = beta_range_size / theta_range_size
    
    # Make plot square
    ax.set_aspect(aspect_ratio, adjustable='box')
    
    # Create parameter combinations for parallel processing
    param_combinations = [(beta_val, theta_val, a_fixed, b_fixed, ode_Nt, seed)
                        for beta_val in beta_range for theta_val in theta_range]
    
    start_time = time.time()
    
    # Parallel computation
    with Pool(processes=n_processes) as pool:
        results = list(tqdm(
            pool.imap(evaluate_single_point_beta_theta, param_combinations),
            total=len(param_combinations),
            desc="β vs θ (ODE)"
        ))
    
    computation_time = time.time() - start_time
    
    # Reconstruct grid
    BETA, THETA = np.meshgrid(beta_range, theta_range)
    leader_objectives = np.zeros_like(BETA)
    
    # Fill the grid with results
    result_dict = {(r[0], r[1]): r[2] for r in results}
    
    for i, theta_val in enumerate(theta_range):
        for j, beta_val in enumerate(beta_range):
            leader_objectives[i, j] = result_dict.get((beta_val, theta_val), np.nan)
    
    # Create contour plot
    if not np.all(np.isnan(leader_objectives)):
        contour = ax.contourf(BETA, THETA, leader_objectives, levels=20, cmap='viridis')
        ax.contour(BETA, THETA, leader_objectives, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        
        # Add colorbar for each subplot with custom size
        cbar = fig.colorbar(contour, ax=ax, shrink=0.6, pad=0.15)
        
        # Find and mark maximum
        max_idx = np.unravel_index(np.nanargmax(leader_objectives), leader_objectives.shape)
        optimal_beta = BETA[max_idx]
        optimal_theta = THETA[max_idx]
        max_value = leader_objectives[max_idx]
        
        ax.plot(optimal_beta, optimal_theta, 'r*', markersize=15)
        print(f"Optimal (β*, θ*) = ({optimal_beta:.4f}, {optimal_theta:.4f}), obj* = {max_value:.4f}")
        print(f"Computation time: {computation_time/60:.2f} minutes")
    else:
        print("Warning: All values were NaN")
    
    ax.set_xlabel(r'$\beta$')
    ax.set_ylabel(r'$\theta$')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"β vs θ contour plot saved to: {save_path}")
    
    plt.show()
    
    print("β vs θ contour plot generated successfully!")

def compute_beta_theta_contours_montecarlo(a_fixed=0.5, b_fixed=0.5, n_points=15, 
                                         beta_bounds=(0.0, 1.0), theta_bounds=(0.0, 1.0), 
                                         sims=1000, Nt=200, n_processes=4, seed=12345, save_path=None):
    """
    Compute beta vs theta contours for leader's objective using Monte Carlo method.
    """
    print(f"\\nComputing β vs θ contours using Monte Carlo method with fixed a={a_fixed}, b={b_fixed}")
    print(f"Using {n_points}×{n_points} grid and {n_processes} processes")
    
    # Set font size
    plt.rcParams.update({
        'font.size': 20,
        'mathtext.fontset': 'cm',
        'font.family': 'STIXGeneral'
    })
    
    # Create ranges
    beta_range = np.linspace(beta_bounds[0], beta_bounds[1], n_points)
    theta_range = np.linspace(theta_bounds[0], theta_bounds[1], n_points)
    
    # Create figure with square subplot
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    # Calculate aspect ratio to force square plots regardless of data range
    beta_range_size = beta_bounds[1] - beta_bounds[0]
    theta_range_size = theta_bounds[1] - theta_bounds[0]
    aspect_ratio = beta_range_size / theta_range_size
    
    # Make plot square
    ax.set_aspect(aspect_ratio, adjustable='box')
    
    # Create parameter combinations for parallel processing
    param_combinations = [(beta_val, theta_val, a_fixed, b_fixed, sims, Nt, seed)
                        for beta_val in beta_range for theta_val in theta_range]
    
    start_time = time.time()
    
    # Parallel computation
    with Pool(processes=n_processes) as pool:
        results = list(tqdm(
            pool.imap(evaluate_single_point_beta_theta_mc, param_combinations),
            total=len(param_combinations),
            desc="β vs θ (MC)"
        ))
    
    computation_time = time.time() - start_time
    
    # Reconstruct grid
    BETA, THETA = np.meshgrid(beta_range, theta_range)
    leader_objectives = np.zeros_like(BETA)
    
    # Fill the grid with results
    result_dict = {(r[0], r[1]): r[2] for r in results}
    
    for i, theta_val in enumerate(theta_range):
        for j, beta_val in enumerate(beta_range):
            leader_objectives[i, j] = result_dict.get((beta_val, theta_val), np.nan)
    
    # Create contour plot
    if not np.all(np.isnan(leader_objectives)):
        contour = ax.contourf(BETA, THETA, leader_objectives, levels=20, cmap='viridis')
        ax.contour(BETA, THETA, leader_objectives, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        
        # Add colorbar for each subplot with custom size
        cbar = fig.colorbar(contour, ax=ax, shrink=0.6, pad=0.15)
        
        # Find and mark maximum
        max_idx = np.unravel_index(np.nanargmax(leader_objectives), leader_objectives.shape)
        optimal_beta = BETA[max_idx]
        optimal_theta = THETA[max_idx]
        max_value = leader_objectives[max_idx]
        
        ax.plot(optimal_beta, optimal_theta, 'r*', markersize=15)
        print(f"Optimal (β*, θ*) = ({optimal_beta:.4f}, {optimal_theta:.4f}), obj* = {max_value:.4f}")
        print(f"Computation time: {computation_time/60:.2f} minutes")
    else:
        print("Warning: All values were NaN")
    
    ax.set_xlabel(r'$\beta$')
    ax.set_ylabel(r'$\theta$')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"β vs θ Monte Carlo contour plot saved to: {save_path}")
    
    plt.show()
    
    print("β vs θ Monte Carlo contour plot generated successfully!")

if __name__ == "__main__":
    import os
    
    # Configuration
    theta_values = [0.0, 0.1, 0.5]
    n_points = 7  # Start small for testing
    n_processes = min(4, os.cpu_count())  # Use available cores
    ode_Nt = 150  # Moderate resolution
    
    print(f"Simple Optimized Contour Computation")
    print(f"Configuration:")
    print(f"  Grid size: {n_points}×{n_points}")
    print(f"  ODE time steps: {ode_Nt}")
    print(f"  Parallel processes: {n_processes}")
    print(f"  CPU cores available: {os.cpu_count()}")
    
    # Performance test
    speedup = performance_comparison(n_processes=n_processes)
    
    print(f"\\n" + "="*50)
    print("Starting main computations...")
    
    # Generate theta contours
    compute_theta_contours_parallel(
        theta_values=theta_values,
        n_points=n_points,
        a_bounds=(0.0, 1.0),
        b_bounds=(0.0, 1.0),
        ode_Nt=ode_Nt,
        n_processes=n_processes
    )
    
    # Generate a=b vs beta contours (1x3 for different theta values)
    compute_ab_beta_contours_parallel(
        theta_values=theta_values,
        n_points=n_points,
        ab_bounds=(0.0, 1.0),
        beta_bounds=(0.0, 0.5),
        ode_Nt=ode_Nt,
        n_processes=n_processes
    )
    
    print(f"\\n" + "="*50)
    print("All computations completed!")