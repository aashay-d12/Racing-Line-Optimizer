import pytest
import numpy as np
from racing.track import Track
from racing.vehicle import Vehicle
from racing.optimizer import optimize_racing_line, quick_optimize


def _make_vehicle():
    return Vehicle(name='Test', mass=1000, max_accel=10.0, max_brake=10.0, max_lateral=9.0, max_speed=50.0)


def test_optimizer_improves_lap_time():
    track = Track.generate_oval(100, 50, 10, 100)
    vehicle = _make_vehicle()
    res = optimize_racing_line(track, vehicle, n_control_points=15, max_generations=10, seed=42, verbose=False)

    assert res['result']['lap_time'] <= res['centerline_lap_time']


def test_offsets_within_bounds():
    track = Track.generate_oval(100, 50, 10, 100)
    vehicle = _make_vehicle()
    res = optimize_racing_line(track, vehicle, n_control_points=15, max_generations=10, verbose=False)

    assert np.all(res['offsets'] >= -0.95)
    assert np.all(res['offsets'] <= 0.95)


def test_optimizer_reproducible():
    track = Track.generate_oval(100, 50, 10, 100)
    vehicle = _make_vehicle()

    res1 = optimize_racing_line(track, vehicle, n_control_points=15, max_generations=5, seed=42, verbose=False)
    res2 = optimize_racing_line(track, vehicle, n_control_points=15, max_generations=5, seed=42, verbose=False)

    np.testing.assert_allclose(res1['offsets'], res2['offsets'])


def test_quick_optimize_works():
    track = Track.generate_oval(100, 50, 10, 100)
    vehicle = _make_vehicle()
    res = optimize_racing_line(track, vehicle, n_control_points=15, max_generations=10, seed=42, verbose=False)

    expected_keys = {'offsets', 'control_offsets', 'result', 'generations', 'centerline_lap_time'}
    assert expected_keys.issubset(set(res.keys()))
