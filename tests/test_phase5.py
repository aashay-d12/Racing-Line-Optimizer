"""Offline checks for the solver, data split and recorded replay."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from racing.geometry import minimum_bend
from racing.openf1 import load_openf1
from racing.physics import simulate_lap
from racing.track import Track
from racing.validation import compare, reference_ghost
from racing.vehicle import Vehicle


@pytest.fixture(scope="module")
def silver():
    track = Track.from_csv("tracks/silverstone_real.csv", None)
    offset = minimum_bend(track)
    return track, offset, simulate_lap(track, Vehicle.f1(), offset, True)


def test_solver_geometry(silver):
    t, o, s = silver
    assert len(o) > 1000 and np.all(t.widths * (1 - np.abs(o)) >= 1 - 1.0e-6)
    abbey = (s["cumulative_distance"] > 340) & (s["cumulative_distance"] < 445)
    assert max(s["curvature"][abbey]) < 0.01
    assert min(s["speeds"][abbey]) * 3.6 > 260


def test_step_refinement(silver):
    t, o, s = silver
    half, quarter = [
        simulate_lap(t, Vehicle.f1(), o, True, step_m=h)["lap_time"]
        for h in (0.5, 0.25)
    ]
    assert abs(quarter - half) < 0.04
    assert abs(quarter - s["lap_time"]) < 0.1
    with pytest.raises(ValueError):
        simulate_lap(t, Vehicle.f1(), o, True, step_m=0)


def test_known_width_and_seam(tmp_path):
    path = tmp_path / "loop.csv"
    path.write_text(
        "# x_m,y_m,w_tr_right_m,w_tr_left_m\n0,0,7,5\n1,0,7,5\n1,0,7,5\n20,0,7,5\n20,20,7,5\n0,20,7,5\n0,0,7,5\n"
    )
    t = Track.from_csv(path)
    assert np.allclose(t.widths, 5)
    assert np.all(np.linalg.norm(np.diff(t.centerline, axis=0), axis=1) > 0)


def test_training_excludes_validation():
    report = pd.read_csv("validation.csv")
    fit = json.loads(Path("racing/fit.json").read_text())
    training = report[report.split == "training"]
    assert len(training) == 8 and len(report) == 27
    assert set(training.session) == set(fit["training_sessions"])
    assert not set(training.circuit) & set(
        report[report.split == "new circuit"].circuit
    )
    assert training.year.max() == 2024
    assert (report.matched_brakes > 0).all()
    assert (report.simulation_s - report.quarter_step_s).abs().max() < 0.1
    assert fit["objective_after"] < fit["objective_before"]


def test_trace_and_ghost(silver):
    _, _, s = silver
    t = np.r_[s["cumulative_time"], s["lap_time"]]
    df = pd.DataFrame(
        dict(
            Time=t,
            LapTime=t[-1],
            Distance=np.r_[s["cumulative_distance"], s["total_distance"]],
            Speed=np.r_[s["speeds"], s["speeds"][0]] * 3.6,
            Brake=np.r_[s["telemetry"]["g_lon"] < -0.25, False] * 100,
        )
    )
    result = compare(s, df)
    assert result["r2"] == pytest.approx(1)
    assert result["matched_brakes"] > 0
    ghost = reference_ghost(s, df)
    np.testing.assert_allclose(ghost["cumulative_time"], s["cumulative_time"])
    assert ghost["lap_time"] == s["lap_time"]


def test_openf1_selection(monkeypatch):
    origin = pd.Timestamp("2024-07-06T15:00:00Z")

    def mock(channel, key, driver=None, cache=None):
        assert key == 9554
        if channel == "laps":
            return [
                dict(
                    date_start=origin.isoformat(),
                    driver_number=n,
                    lap_duration=d,
                    lap_number=1,
                )
                for n, d in [(44, 86.0), (63, 85.0)]
            ]
        return [
            dict(
                date=(origin + pd.Timedelta(seconds=u)).isoformat(),
                rpm=10000,
                speed=216,
                brake=0,
                n_gear=5,
                throttle=100,
                drs=0,
            )
            for u in np.arange(-1, 87, 0.25)
        ]

    monkeypatch.setattr("racing.openf1.download", mock)
    f = load_openf1("silverstone", 2024)
    assert f.Driver.iloc[0] == 63
    assert f.Distance.iloc[-1] == pytest.approx(5100)
    assert load_openf1("silverstone", 2024, 44).Driver.iloc[0] == 44
    with pytest.raises(ValueError):
        load_openf1("silverstone", 2024, 1)
