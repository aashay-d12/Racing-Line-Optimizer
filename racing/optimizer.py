import numpy as np
from time import perf_counter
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
    cs = CubicSpline(x_ctrl, y_ctrl, bc_type="periodic")

    # Evaluate at N track points
    x_eval = np.linspace(0, 1, N, endpoint=False)
    y_eval = cs(x_eval)

    # Smooth with gaussian filter (sigma=2)
    y_smooth = gaussian_filter1d(y_eval, sigma=2.0, mode="wrap")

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
    strategy_mode: str = "qualifying",
    progress_callback=None,
    algorithm="DE",
    population=12,
) -> dict:
    """Equal budgets and identical initial candidates across all three searches."""
    if population < 4 or algorithm not in ("DE", "GA", "PSO") or max_generations < 0:
        raise ValueError("Invalid search settings")
    start = perf_counter()
    rng = np.random.default_rng(seed)
    n = len(track.centerline)
    weight = 0.00015 if strategy_mode == "race_tire_saving" else 0.0
    # Allow one metre either side of the car centre at each track sample.
    limit = np.minimum(0.95, np.maximum(0.0, 1 - 1 / track.widths))
    from racing.geometry import minimum_bend

    seed_line = minimum_bend(track)
    from scipy.ndimage import minimum_filter1d

    # Smooth the available space in metres to prevent width noise from
    # contaminating the second derivative. Keep room to move away from kerbs.
    spare = np.maximum(0.0, (limit - np.abs(seed_line)) * track.widths)
    sigma = max(1.0, 13 * n / track.total_length)
    envelope = gaussian_filter1d(
        minimum_filter1d(spare, 2 * int(3 * sigma) + 1, mode="wrap"),
        sigma,
        mode="wrap",
        truncate=3.0,
    )
    archive, history = [], []
    best_score = np.inf
    best = None

    def evaluate(x):
        nonlocal best_score, best
        # Preserve the exact baseline and search for smooth deviations from a
        # curvature-minimising path, tapering corrections near track limits.
        if np.all(x == -0.95):
            offsets = np.zeros(n)
        else:
            change = interpolate_offsets(x, n)
            offsets = np.clip(
                seed_line + change * envelope / track.widths * 0.38, -limit, limit
            )
        sim = simulate_lap(
            track, vehicle, offsets, use_friction_circle=use_friction_circle
        )
        lap, work = sim["lap_time"], sim["tire_energy"]
        archive.append((lap, work))
        score = lap + weight * work
        if score < best_score:
            best_score = score
            best = (x.copy(), offsets, sim)
        return score

    shape = (population, n_control_points)
    positions = rng.uniform(-0.65, 0.65, shape)
    positions[0] = -0.95
    positions[1] = 0.0
    scores = np.array([evaluate(x) for x in positions])
    history.append(best_score)
    personal = positions.copy()
    velocity = np.zeros(shape)
    for generation in range(1, max_generations + 1):
        if algorithm == "DE":
            trials = positions.copy()
            for i in range(population):
                a, b, c = rng.choice(
                    np.delete(np.arange(population), i), 3, replace=False
                )
                mutate = rng.random(n_control_points) < 0.65
                mutate[rng.integers(n_control_points)] = True
                donor = positions[a] + 0.55 * (positions[b] - positions[c])
                trials[i, mutate] = donor[mutate]
        elif algorithm == "GA":
            # Tournament selection, uniform crossover and Gaussian mutation.
            pool = rng.integers(population, size=(2, population, 3))
            parents = np.take_along_axis(
                pool, scores[pool].argmin(2)[..., None], axis=2
            )
            a, b = positions[parents[..., 0]]
            trials = np.where(rng.random(shape) < 0.5, a, b)
            trials += (rng.random(shape) < 0.16) * rng.normal(0, 0.18, shape)
        else:
            velocity = (
                0.68 * velocity
                + 1.45 * rng.random(shape) * (personal - positions)
                + 1.45 * rng.random(shape) * (best[0] - positions)
            )
            trials = positions + np.clip(velocity, -0.45, 0.45)
        trials = np.clip(trials, -0.95, 0.95)
        values = np.array([evaluate(x) for x in trials])
        improved = values < scores
        scores[improved] = values[improved]
        personal[improved] = trials[improved]
        positions = trials if algorithm == "PSO" else personal.copy()
        history.append(best_score)
        if progress_callback:
            progress_callback(generation, max_generations, best_score)
        if verbose and generation % 10 == 0:
            print(f"{algorithm} {generation}: {best_score:.3f}")
    front = []
    for point in sorted(archive):
        if not front or point[1] < front[-1][1]:
            front.append(point)
    controls, offsets, result = best
    return dict(
        offsets=offsets,
        control_offsets=controls,
        result=result,
        generations=max_generations,
        centerline_lap_time=archive[0][0],
        strategy_mode=strategy_mode,
        algorithm=algorithm,
        history=history,
        evaluations=len(archive),
        pareto=front,
        seconds=perf_counter() - start,
    )


def quick_optimize(
    track: Track,
    vehicle: Vehicle,
    verbose: bool = True,
    seed: int = 42,
    use_friction_circle: bool = False,
    strategy_mode: str = "qualifying",
    progress_callback=None,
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
        progress_callback=progress_callback,
    )
