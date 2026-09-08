import numpy as np
from scipy.optimize import differential_evolution
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

from racing.track import Track
from racing.vehicle import Vehicle
from racing.physics import simulate_lap

def interpolate_offsets(control_offsets: np.ndarray, N: int) -> np.ndarray:
    """
    Interpolate n_control_points to N points using periodic cubic splines,
    apply Gaussian smoothing, and clip boundaries.
    """
    n_control = len(control_offsets)
    
    # Create control points, wrapping the first point to the end for periodic boundary
    x_ctrl = np.linspace(0, 1, n_control + 1)
    y_ctrl = np.append(control_offsets, control_offsets[0])
    
    # Interpolate
    cs = CubicSpline(x_ctrl, y_ctrl, bc_type='periodic')
    
    # Evaluate at N track points
    x_eval = np.linspace(0, 1, N, endpoint=False)
    y_eval = cs(x_eval)
    
    # Smooth with gaussian filter (sigma=2)
    y_smooth = gaussian_filter1d(y_eval, sigma=2.0, mode='wrap')
    
    # Clip to avoid going perfectly on or outside the track boundary
    return np.clip(y_smooth, -0.95, 0.95)

def optimize_racing_line(
    track: Track, 
    vehicle: Vehicle, 
    n_control_points: int = 60, 
    max_generations: int = 100, 
    seed: int = 42, 
    verbose: bool = True,
    use_friction_circle: bool = False,
    strategy_mode: str = 'qualifying',
    progress_callback = None
) -> dict:
    """
    Find the optimal racing line offsets using differential evolution.
    
    strategy_mode:
        - 'qualifying': Pure lap-time minimization (aggressive, late apex, maximum G)
        - 'race_tire_saving': Multi-objective optimization balancing lap time and tire wear:
            Cost = Lap_Time + alpha * (Tire_Energy / 10000)
    """
    N = len(track.centerline)
    
    # Multi-objective weight for tire saving
    alpha_tire = 0.00015 if strategy_mode == 'race_tire_saving' else 0.0
    
    def objective(control_offsets):
        offsets = interpolate_offsets(control_offsets, N)
        sim_result = simulate_lap(track, vehicle, offsets, use_friction_circle=use_friction_circle)
        
        if strategy_mode == 'race_tire_saving':
            # Balance lap time against tire stress
            cost = sim_result['lap_time'] + (alpha_tire * sim_result['tire_energy'])
            return cost
        return sim_result['lap_time']
    
    # Track generations for callback
    generation_count = [0]
    
    def callback_fn(xk, convergence=None):
        generation_count[0] += 1
        best_time = objective(xk)
        if verbose and generation_count[0] % 10 == 0:
            print(f"Gen  {generation_count[0]:3d} | Best Metric: {best_time:.2f}")
        if progress_callback:
            progress_callback(generation_count[0], max_generations, best_time)
            
    bounds = [(-0.95, 0.95)] * n_control_points
    
    if verbose:
        fc_str = " (with Friction Circle)" if use_friction_circle else ""
        strat_str = f" [{strategy_mode.upper()} mode]"
        print(f"Optimizing racing line for {n_control_points} control points over {max_generations} generations{fc_str}{strat_str}...")
        
    result = differential_evolution(
        objective,
        bounds,
        seed=seed,
        maxiter=max_generations,
        popsize=15,
        mutation=(0.5, 1.0),
        recombination=0.7,
        tol=1e-6,
        callback=callback_fn if (verbose or progress_callback) else None,
        polish=False,
    )
    
    # Generate final interpolated offsets and run final simulation
    final_offsets = interpolate_offsets(result.x, N)
    best_sim_result = simulate_lap(track, vehicle, final_offsets, use_friction_circle=use_friction_circle)
    
    # Calculate centerline lap time for comparison
    centerline_sim = simulate_lap(track, vehicle, np.zeros(N), use_friction_circle=use_friction_circle)
    
    return {
        'offsets': final_offsets,
        'control_offsets': result.x,
        'result': best_sim_result,
        'generations': generation_count[0],
        'centerline_lap_time': centerline_sim['lap_time'],
        'strategy_mode': strategy_mode,
    }

def quick_optimize(
    track: Track, 
    vehicle: Vehicle, 
    verbose: bool = True, 
    seed: int = 42,
    use_friction_circle: bool = False,
    strategy_mode: str = 'qualifying',
    progress_callback = None
) -> dict:
    """
    A convenience wrapper with fewer control points and generations for fast results.
    """
    return optimize_racing_line(
        track=track,
        vehicle=vehicle,
        n_control_points=30,
        max_generations=50,
        seed=seed,
        verbose=verbose,
        use_friction_circle=use_friction_circle,
        strategy_mode=strategy_mode,
        progress_callback=progress_callback
    )
