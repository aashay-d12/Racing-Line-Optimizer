"""
Physics engine for the Racing Line Optimizer.
Computes curvature, cornering speeds, speed profiles, and lap times.
Supports aerodynamic downforce (v^2 scaling), DRS bonus, Kamm's friction circle,
F1 delta telemetry (dt vs distance), braking point detection, and stint strategy.
"""

import numpy as np
from racing.track import Track, get_segment_lengths, get_cumulative_distance
from racing.vehicle import Vehicle


def compute_curvature(points: np.ndarray) -> np.ndarray:
    """
    Compute the Menger curvature at each point of a closed-loop curve.
    
    Args:
        points: (N, 2) array of (x, y) coordinates.
        
    Returns:
        (N,) array of curvatures (1/m).
    """
    N = len(points)
    curvature = np.zeros(N)
    
    p1 = np.roll(points, 1, axis=0)  # P_{i-1}
    p2 = points                      # P_i
    p3 = np.roll(points, -1, axis=0) # P_{i+1}
    
    # Side lengths
    a = np.linalg.norm(p2 - p1, axis=1)
    b = np.linalg.norm(p3 - p2, axis=1)
    c = np.linalg.norm(p3 - p1, axis=1)
    
    # 2D cross product for triangle area
    v1 = p2 - p1
    v2 = p3 - p1
    cross_prod = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    area = 0.5 * np.abs(cross_prod)
    
    denom = a * b * c
    mask = denom > 1e-12
    curvature[mask] = 4 * area[mask] / denom[mask]
    curvature = np.clip(curvature, 1e-10, None)
    
    return curvature


def compute_corner_speeds(curvature: np.ndarray, vehicle: Vehicle) -> np.ndarray:
    """
    Compute maximum cornering speed at each point accounting for both mechanical
    grip and aerodynamic downforce (scaling with v^2):
        v^2 * kappa <= mu * (g + 0.5 * rho * C_LA * v^2 / mass)
        v^2 * (kappa - mu * rho * C_LA / (2 * mass)) <= mu * g
    """
    N = len(curvature)
    rho = 1.225
    mu = vehicle.mu_mechanical
    g = 9.81
    
    # Aero term = (mu * rho * C_LA) / (2 * mass)
    aero_denom = (mu * rho * getattr(vehicle, 'c_la', 0.0)) / (2.0 * vehicle.mass)
    
    # Denominator for v^2 = kappa - aero_denom
    net_curvature = curvature - aero_denom
    
    v_corner = np.zeros(N)
    for i in range(N):
        if net_curvature[i] <= 1e-6:
            # Downforce exceeds or balances curvature demand -> car is flat-out
            v_corner[i] = vehicle.max_speed
        else:
            v_sq = (mu * g) / net_curvature[i]
            v_corner[i] = np.sqrt(max(1.0, v_sq))
            
    return np.clip(v_corner, 1.0, vehicle.max_speed)


def compute_speed_profile(
    corner_speeds: np.ndarray,
    segment_lengths: np.ndarray,
    vehicle: Vehicle,
    use_friction_circle: bool = False,
    curvature: np.ndarray = None,
    use_drs: bool = False
) -> np.ndarray:
    """
    Compute achievable velocity profile using iterative forward (acceleration)
    and backward (braking) passes around the closed circuit with aero drag & friction ellipse.
    """
    N = len(corner_speeds)
    speeds = corner_speeds.copy()
    num_iterations = 4

    for _ in range(num_iterations):
        # 1. Forward Pass (Acceleration Limited)
        for i in range(N):
            next_i = (i + 1) % N
            ds = segment_lengths[i]
            v_curr = speeds[i]

            # Aero drag deceleration
            # DRS is active on straights when curvature is minimal (< 0.003) and speed is high
            is_straight = (curvature is not None and curvature[i] < 0.003)
            drs_on = use_drs and is_straight
            drag_decel = vehicle.aero_drag_decel(v_curr, drs_active=drs_on)

            if use_friction_circle and curvature is not None:
                # Aerodynamic grip limit at current velocity
                max_lat_at_v = vehicle.lateral_accel_at_speed(v_curr)
                a_lat_curr = curvature[i] * (v_curr ** 2)
                grip_ratio = min(1.0, a_lat_curr / max(1.0, max_lat_at_v))
                avail_lon_factor = np.sqrt(max(0.01, 1.0 - (grip_ratio ** 2)))
                eff_accel = max(0.0, (vehicle.max_accel * avail_lon_factor) - drag_decel)
            else:
                eff_accel = max(0.0, vehicle.max_accel - drag_decel)

            v_max_next = np.sqrt(v_curr**2 + 2 * eff_accel * ds)
            speeds[next_i] = min(speeds[next_i], v_max_next)

        # 2. Backward Pass (Braking Limited)
        for i in range(N - 1, -1, -1):
            prev_i = (i - 1) % N
            ds = segment_lengths[prev_i]
            v_curr = speeds[i]

            # Braking benefits from aerodynamic drag assistance
            drag_decel = vehicle.aero_drag_decel(v_curr, drs_active=False)

            if use_friction_circle and curvature is not None:
                max_lat_at_v = vehicle.lateral_accel_at_speed(v_curr)
                a_lat_curr = curvature[i] * (v_curr ** 2)
                grip_ratio = min(1.0, a_lat_curr / max(1.0, max_lat_at_v))
                avail_lon_factor = np.sqrt(max(0.01, 1.0 - (grip_ratio ** 2)))
                eff_brake = (vehicle.max_brake * avail_lon_factor) + drag_decel
            else:
                eff_brake = vehicle.max_brake + drag_decel

            v_max_prev = np.sqrt(v_curr**2 + 2 * eff_brake * ds)
            speeds[prev_i] = min(speeds[prev_i], v_max_prev)

    speeds = np.clip(speeds, 1.0, vehicle.max_speed)
    return speeds


def compute_lap_time(speeds: np.ndarray, segment_lengths: np.ndarray) -> float:
    """Compute total lap time based on speed profile and segment distances."""
    speeds_next = np.roll(speeds, -1)
    v_avg = np.maximum((speeds + speeds_next) / 2.0, 1.0)
    dt = segment_lengths / v_avg
    return float(np.sum(dt))


def classify_segments(speeds: np.ndarray, corner_speeds: np.ndarray) -> np.ndarray:
    """
    Classify each track segment into driving states:
    0 = Acceleration
    1 = Braking
    2 = Cornering limit
    """
    N = len(speeds)
    phases = np.zeros(N, dtype=int)
    speeds_next = np.roll(speeds, -1)
    cornering_threshold = 0.96

    for i in range(N):
        if speeds[i] >= corner_speeds[i] * cornering_threshold:
            phases[i] = 2  # cornering
        elif speeds_next[i] > speeds[i] + 0.05:
            phases[i] = 0  # acceleration
        else:
            phases[i] = 1  # braking

    return phases


def compute_telemetry(
    racing_line: np.ndarray,
    speeds: np.ndarray,
    segment_lengths: np.ndarray,
    curvature: np.ndarray
) -> dict:
    """Calculate detailed telemetry arrays: lateral G, longitudinal G, and acceleration."""
    speeds_next = np.roll(speeds, -1)
    v_avg = np.maximum((speeds + speeds_next) / 2.0, 1.0)
    dt = segment_lengths / v_avg

    # Longitudinal acceleration (dv / dt)
    a_lon = (speeds_next - speeds) / dt
    g_lon = a_lon / 9.81

    # Lateral acceleration (v^2 * kappa)
    a_lat = (speeds ** 2) * curvature
    g_lat = a_lat / 9.81

    # Total G resultant
    g_total = np.sqrt(g_lon**2 + g_lat**2)

    # Detect braking zones and calculate braking distances
    is_braking = a_lon < -1.5
    braking_events = []
    
    # Scan for discrete braking events
    in_zone = False
    start_dist = 0.0
    cum_d = get_cumulative_distance(racing_line)
    
    for i in range(len(speeds)):
        if is_braking[i] and not in_zone:
            in_zone = True
            start_dist = cum_d[i]
            entry_speed = speeds[i] * 3.6
        elif not is_braking[i] and in_zone:
            in_zone = False
            b_dist = cum_d[i] - start_dist
            if b_dist > 5.0:
                braking_events.append({
                    'index': i,
                    'start_distance': float(start_dist),
                    'end_distance': float(cum_d[i]),
                    'braking_distance': float(b_dist),
                    'entry_speed': float(entry_speed),
                    'min_speed': float(speeds[i] * 3.6)
                })

    return {
        'a_lon': a_lon,
        'g_lon': g_lon,
        'a_lat': a_lat,
        'g_lat': g_lat,
        'g_total': g_total,
        'braking_events': braking_events
    }


def compute_delta_telemetry(sim_ref: dict, sim_target: dict) -> dict:
    """
    Compute F1 broadcast-style delta time telemetry along track distance:
    delta_t(s) = t_target(s) - t_ref(s).
    Positive delta means target is slower; negative means target is faster.
    """
    dist_ref = sim_ref['cumulative_distance']
    
    # Cumulative elapsed time per segment
    dt_ref = sim_ref['segment_lengths'] / np.maximum(sim_ref['speeds'], 1.0)
    time_ref = np.concatenate([[0.0], np.cumsum(dt_ref)[:-1]])

    dt_target = sim_target['segment_lengths'] / np.maximum(sim_target['speeds'], 1.0)
    time_target = np.concatenate([[0.0], np.cumsum(dt_target)[:-1]])

    delta_time = time_target - time_ref

    return {
        'distance': dist_ref,
        'delta_time': delta_time,
        'final_delta': float(delta_time[-1]),
        'ref_time': float(sim_ref['lap_time']),
        'target_time': float(sim_target['lap_time']),
    }


def simulate_lap(
    track: Track,
    vehicle: Vehicle,
    offsets: np.ndarray,
    use_friction_circle: bool = False,
    use_drs: bool = True
) -> dict:
    """
    Run the full physics pipeline to simulate a single lap for given lateral offsets.
    """
    racing_line = track.get_racing_line(offsets)
    segment_lengths = get_segment_lengths(racing_line)
    curvature = compute_curvature(racing_line)
    corner_speeds = compute_corner_speeds(curvature, vehicle)
    speeds = compute_speed_profile(
        corner_speeds,
        segment_lengths,
        vehicle,
        use_friction_circle=use_friction_circle,
        curvature=curvature,
        use_drs=use_drs
    )
    lap_time = compute_lap_time(speeds, segment_lengths)
    phases = classify_segments(speeds, corner_speeds)
    telemetry = compute_telemetry(racing_line, speeds, segment_lengths, curvature)

    # Calculate single-lap tire work and fuel burned
    tire_energy = float(np.sum(telemetry['a_lat'] * segment_lengths))
    accel_distance = float(np.sum(segment_lengths[phases == 0]))
    fuel_used_kg = accel_distance * vehicle.fuel_burn_rate

    # Segment elapsed time array for real-time animations
    dt_array = segment_lengths / np.maximum(speeds, 1.0)
    cumulative_time = np.concatenate([[0.0], np.cumsum(dt_array)[:-1]])

    return {
        'racing_line': racing_line,
        'segment_lengths': segment_lengths,
        'curvature': curvature,
        'corner_speeds': corner_speeds,
        'speeds': speeds,
        'lap_time': lap_time,
        'phases': phases,
        'cumulative_distance': get_cumulative_distance(racing_line),
        'cumulative_time': cumulative_time,
        'total_distance': float(np.sum(segment_lengths)),
        'telemetry': telemetry,
        'tire_energy': tire_energy,
        'fuel_used_kg': fuel_used_kg,
    }


def simulate_stint(
    track: Track,
    vehicle: Vehicle,
    offsets: np.ndarray,
    num_laps: int = 15,
    use_friction_circle: bool = False
) -> dict:
    """
    Simulate a multi-lap race stint taking into account tire degradation and fuel burn mass reduction.
    """
    base_lap = simulate_lap(track, vehicle, offsets, use_friction_circle=use_friction_circle)
    
    lap_times = []
    tire_health = []
    fuel_remaining = []
    
    current_tire_pct = 100.0
    starting_fuel_kg = base_lap['fuel_used_kg'] * (num_laps + 2)
    current_fuel_kg = starting_fuel_kg
    
    for lap in range(1, num_laps + 1):
        deg_per_lap = (base_lap['tire_energy'] / 100000.0) * vehicle.tire_wear_factor * 0.8
        current_tire_pct = max(20.0, current_tire_pct - deg_per_lap)
        
        grip_mult = 0.82 + 0.18 * (current_tire_pct / 100.0)
        current_fuel_kg = max(1.0, current_fuel_kg - base_lap['fuel_used_kg'])
        
        weight_bonus = (starting_fuel_kg - current_fuel_kg) * 0.028 * (base_lap['total_distance'] / 5000.0)
        
        lap_vehicle = Vehicle(
            name=vehicle.name,
            mass=vehicle.mass - (starting_fuel_kg - current_fuel_kg),
            max_accel=vehicle.max_accel * (1.0 + (starting_fuel_kg - current_fuel_kg) / vehicle.mass * 0.3),
            max_brake=vehicle.max_brake * grip_mult,
            max_lateral=vehicle.max_lateral * grip_mult,
            max_speed=vehicle.max_speed,
            tire_wear_factor=vehicle.tire_wear_factor,
            fuel_burn_rate=vehicle.fuel_burn_rate,
            c_la=getattr(vehicle, 'c_la', 0.0),
            c_d=getattr(vehicle, 'c_d', 0.35),
            drs_bonus=getattr(vehicle, 'drs_bonus', 0.0)
        )
        
        sim = simulate_lap(track, lap_vehicle, offsets, use_friction_circle=use_friction_circle)
        adjusted_lap_time = sim['lap_time'] - weight_bonus
        
        lap_times.append(adjusted_lap_time)
        tire_health.append(current_tire_pct)
        fuel_remaining.append(current_fuel_kg)
        
    return {
        'num_laps': num_laps,
        'base_sim': base_lap,
        'lap_times': np.array(lap_times),
        'total_stint_time': float(np.sum(lap_times)),
        'best_lap_time': float(np.min(lap_times)),
        'avg_lap_time': float(np.mean(lap_times)),
        'final_tire_pct': float(tire_health[-1]),
        'total_fuel_burned': float(starting_fuel_kg - fuel_remaining[-1]),
        'tire_health': np.array(tire_health),
        'fuel_remaining': np.array(fuel_remaining),
    }
