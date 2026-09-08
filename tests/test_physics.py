import pytest
import numpy as np
from racing.track import Track, get_segment_lengths
from racing.vehicle import Vehicle, get_vehicle, VEHICLE_PRESETS
from racing.physics import (
    compute_curvature,
    compute_corner_speeds,
    compute_speed_profile,
    compute_lap_time,
    simulate_lap,
    simulate_stint,
    compute_delta_telemetry
)
from racing.optimizer import optimize_racing_line


def _make_vehicle(**overrides):
    defaults = dict(
        name='Test', mass=1000, max_accel=10.0, max_brake=10.0, max_lateral=9.0, max_speed=50.0,
        c_la=0.0, c_d=0.35, drs_bonus=0.0
    )
    defaults.update(overrides)
    return Vehicle(**defaults)


def test_curvature_circle():
    R = 50.0
    theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    points = np.column_stack((R * np.cos(theta), R * np.sin(theta)))
    curvature = compute_curvature(points)
    expected = 1.0 / R
    np.testing.assert_allclose(curvature, expected, rtol=0.20)


def test_curvature_straight():
    x = np.linspace(0, 100, 100)
    points = np.column_stack((x, np.zeros_like(x)))
    curvature = compute_curvature(points)
    assert np.all(curvature < 1e-4)


def test_corner_speed_known_curvature():
    vehicle = _make_vehicle(max_speed=100.0, c_la=0.0)
    kappa = np.array([0.01])
    v_corner = compute_corner_speeds(kappa, vehicle)
    expected = np.sqrt(9.0 / 0.01)  # = 30 m/s
    np.testing.assert_allclose(v_corner, expected, rtol=0.01)


def test_aero_downforce_speed_gain():
    """Verify that a car with aero downforce carries higher cornering speed in sweepers."""
    no_aero = _make_vehicle(max_speed=100.0, c_la=0.0)
    high_aero = _make_vehicle(max_speed=100.0, c_la=4.0)
    
    # Moderate sweeper corner (kappa = 0.005, radius = 200m)
    kappa = np.array([0.005])
    v_no_aero = compute_corner_speeds(kappa, no_aero)
    v_high_aero = compute_corner_speeds(kappa, high_aero)
    
    assert v_high_aero[0] > v_no_aero[0]


def test_speed_profile_straight():
    vehicle = _make_vehicle()
    track = Track.generate_oval(200, 50, 10, 100)
    offsets = np.zeros(len(track.centerline))
    racing_line = track.get_racing_line(offsets)
    curvature = compute_curvature(racing_line)
    v_corner = compute_corner_speeds(curvature, vehicle)
    lengths = get_segment_lengths(racing_line)
    speeds = compute_speed_profile(v_corner, lengths, vehicle)
    assert np.max(speeds) > 30.0


def test_friction_circle_coupling():
    vehicle = _make_vehicle(max_accel=10.0, max_lateral=10.0)
    track = Track.generate_oval(200, 50, 10, 100)
    offsets = np.zeros(len(track.centerline))
    
    sim_decoupled = simulate_lap(track, vehicle, offsets, use_friction_circle=False)
    sim_coupled = simulate_lap(track, vehicle, offsets, use_friction_circle=True)
    
    assert sim_coupled['lap_time'] >= sim_decoupled['lap_time'] - 0.01


def test_lap_time_positive():
    speeds = np.ones(100) * 10.0
    lengths = np.ones(100) * 5.0
    lt = compute_lap_time(speeds, lengths)
    assert lt > 0 and np.isfinite(lt)


def test_simulate_lap_returns_all_keys():
    track = Track.generate_oval(100, 50, 10, 100)
    vehicle = _make_vehicle()
    offsets = np.zeros(len(track.centerline))
    res = simulate_lap(track, vehicle, offsets)
    expected_keys = {
        'lap_time', 'speeds', 'racing_line', 'curvature', 'phases',
        'cumulative_distance', 'cumulative_time', 'total_distance',
        'corner_speeds', 'segment_lengths', 'telemetry', 'tire_energy', 'fuel_used_kg'
    }
    assert expected_keys.issubset(set(res.keys()))
    assert 'g_lat' in res['telemetry']
    assert 'g_lon' in res['telemetry']
    assert 'braking_events' in res['telemetry']


def test_delta_telemetry_computation():
    track = Track.generate_oval(100, 50, 10, 100)
    fast_car = get_vehicle('f1')
    slow_car = get_vehicle('street_car')
    offsets = np.zeros(len(track.centerline))

    sim_fast = simulate_lap(track, fast_car, offsets)
    sim_slow = simulate_lap(track, slow_car, offsets)

    delta = compute_delta_telemetry(sim_fast, sim_slow)
    assert len(delta['delta_time']) == len(track.centerline)
    # Slow car should have a positive delta (lost time) relative to fast car
    assert delta['final_delta'] > 0


def test_stint_simulation():
    track = Track.generate_oval(100, 50, 10, 100)
    vehicle = get_vehicle('gt3')
    offsets = np.zeros(len(track.centerline))
    stint_res = simulate_stint(track, vehicle, offsets, num_laps=5)
    
    assert stint_res['num_laps'] == 5
    assert len(stint_res['lap_times']) == 5
    assert stint_res['final_tire_pct'] < 100.0
    assert stint_res['total_fuel_burned'] > 0


def test_strategy_modes_in_optimizer():
    track = Track.generate_oval(100, 50, 10, 100)
    vehicle = _make_vehicle()
    
    opt_quali = optimize_racing_line(
        track, vehicle, n_control_points=15, max_generations=5, seed=42,
        verbose=False, strategy_mode='qualifying'
    )
    opt_race = optimize_racing_line(
        track, vehicle, n_control_points=15, max_generations=5, seed=42,
        verbose=False, strategy_mode='race_tire_saving'
    )
    
    assert opt_quali['strategy_mode'] == 'qualifying'
    assert opt_race['strategy_mode'] == 'race_tire_saving'
    assert opt_quali['result']['lap_time'] > 0
    assert opt_race['result']['lap_time'] > 0


def test_all_vehicle_presets():
    for name in VEHICLE_PRESETS:
        veh = get_vehicle(name)
        assert veh.mass > 0
        assert veh.max_accel > 0
        assert veh.max_lateral > 0
        assert veh.max_speed > 0
        assert hasattr(veh, 'c_la')
        assert hasattr(veh, 'drs_bonus')
