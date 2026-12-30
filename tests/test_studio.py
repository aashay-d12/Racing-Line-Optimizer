import numpy as np
import pandas as pd
import pytest
from racing.track import Track
from racing.vehicle import get_vehicle
from racing.physics import simulate_lap, compute_delta_telemetry, segment_times
from racing.optimizer import optimize_racing_line
from racing.validation import compare
from racing.replay import render


@pytest.fixture
def laps():
    track = Track.from_csv("tracks/silverstone_real.csv")
    return track, *[
        simulate_lap(track, get_vehicle(car), np.zeros(len(track.centerline)), True)
        for car in ("f1", "gt3")
    ]


def test_finish(laps):
    track, sim, ref = laps
    times = segment_times(sim["speeds"], sim["segment_lengths"])
    assert sim["cumulative_time"][-1] + times[-1] == pytest.approx(sim["lap_time"])
    delta = compute_delta_telemetry(ref, sim)
    assert delta["final_delta"] == pytest.approx(sim["lap_time"] - ref["lap_time"])
    assert delta["distance"][-1] == pytest.approx(ref["total_distance"])


def test_grip(laps):
    _, sim, _ = laps
    car = get_vehicle("f1")
    assert np.all(
        sim["telemetry"]["a_lat"] <= car.lateral_accel_at_speed(sim["speeds"]) + 1e-6
    )
    assert 3 < max(sim["telemetry"]["g_lat"]) < 6


@pytest.mark.parametrize("algorithm", ["PSO", "DE", "GA"])
def test_search(algorithm):
    track = Track.generate_oval(n_points=80)

    def run():
        return optimize_racing_line(
            track, get_vehicle("f1"), 10, 3, algorithm=algorithm, verbose=False
        )

    r = run()
    assert len(r["history"]) == 4 and r["evaluations"] == 48
    assert all(np.diff(r["history"]) <= 0)
    assert r["result"]["lap_time"] <= r["centerline_lap_time"]
    assert np.all(np.abs(r["offsets"]) * track.widths <= track.widths - 1 + 1.0e-8)
    assert all(np.diff(np.array(r["pareto"])[:, 1]) < 0)
    assert r["history"] == run()["history"]


def test_reference(laps):
    _, s, _ = laps
    frame = pd.DataFrame(
        {
            "Distance": np.r_[s["cumulative_distance"], s["total_distance"]],
            "Speed": np.r_[s["speeds"], s["speeds"][0]] * 3.6 + 5,
            "LapTime": s["lap_time"] + 1,
        }
    )
    r = compare(s, frame)
    assert r["mae"] == pytest.approx(5)
    assert r["rmse"] == pytest.approx(5)
    assert r["lap_error"] == pytest.approx(-1)
    with pytest.raises(ValueError):
        compare(s, frame.iloc[::-1])
    with pytest.raises(ValueError):
        compare(s, frame.iloc[:50])


def test_player(laps):
    t, s, r = laps
    doc = render(t, s, r, "<danger>", "gt3")
    assert (
        "<danger>" not in doc
        and "__DATA__" not in doc
        and "requestAnimationFrame" in doc
    )
