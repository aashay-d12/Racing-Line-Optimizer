"""Rebuild the F1 preset from timed qualifying laps, with circuit-level holdouts."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from racing.geometry import minimum_bend
from racing.openf1 import SESSIONS, load_openf1
from racing.optimizer import optimize_racing_line
from racing.physics import simulate_lap
from racing.track import Track
from racing.validation import compare
from racing.vehicle import Vehicle

TRAIN = ("monza", "austin", "bahrain", "suzuka")
SEASONS = (2023, 2024)
PARAMS = (
    "max_lateral",
    "c_la",
    "load_exponent",
    "max_brake",
    "max_accel",
    "c_d",
    "power_w",
)
LOW = np.array([14, 3.5, 0.55, 34, 10, 0.85, 610000])
HIGH = np.array([22, 7.0, 0.87, 51, 19, 1.8, 810000])
FIT = Path("racing/fit.json")


def layout(c):
    suffix = "gp" if c in ("monaco", "melbourne") else "real"
    return Track.from_csv(f"tracks/{c}_{suffix}.csv", None)


def read(c, y, cache):
    return load_openf1(c, y, cache=cache, positions=True)


def calibrate(cache):
    original = Vehicle.uncalibrated_f1()
    prior = np.array([getattr(original, k) for k in PARAMS])
    tracks = {}
    training = []
    grid = np.arange(250) / 250.0
    for c in TRAIN:
        t = layout(c)
        refs = []
        for y in SEASONS:
            f = read(c, y, cache)
            refs.append(
                (
                    f.LapTime.iloc[0],
                    np.interp(grid, f.Distance / f.Distance.iloc[-1], f.Speed),
                )
            )
            training.append(int(f.Session.iloc[0]))
        tracks[c] = (t, minimum_bend(t), refs)

    def unpack(x):
        return dict(zip(PARAMS, LOW + x * (HIGH - LOW)))

    def residual(x):
        car = replace(original, **unpack(x))
        errors = []
        for t, o, refs in tracks.values():
            s = simulate_lap(t, car, o, True)
            v = np.interp(
                grid,
                s["cumulative_distance"] / s["total_distance"],
                s["speeds"] * 3.6,
                period=1,
            )
            for lap, ref in refs:
                errors.extend((v - ref) / (25 * np.sqrt(len(grid))))
                errors.append((s["lap_time"] - lap) / 3)
        # Penalize unrealistic high-speed grip rather than fitting timing at any cost.
        errors.append(5 * max(0.0, car.lateral_accel_at_speed(90.0) / 9.81 - 5.85))
        errors.extend(0.8 * ((x - x0)))
        return errors

    x0 = (prior - LOW) / (HIGH - LOW)
    result = least_squares(
        residual, x0, bounds=(0.0, 1.0), diff_step=0.001, max_nfev=70, ftol=1.0e-5
    )
    if not result.success:
        raise RuntimeError(result.message)
    params = {
        key: float(round(x, 5 if key != "power_w" else -3))
        for key, x in unpack(result.x).items()
    }
    model = dict(
        parameters=params,
        source="OpenF1",
        training_sessions=training,
        training_circuits=TRAIN,
        years=SEASONS,
        objective_before=float(np.sum(np.square(residual(x0)))),
        objective_after=float(
            np.sum(
                np.square(
                    residual((np.array(list(params.values())) - LOW) / (HIGH - LOW))
                )
            )
        ),
    )
    print(model, flush=True)
    FIT.write_text(json.dumps(model, indent=2) + "\n")


def report(cache):
    rows = []
    for circuit in SESSIONS:
        track = layout(circuit)
        v = Vehicle.f1()
        solution = optimize_racing_line(track, v, 30, 12, 42, False, True)
        s = solution["result"]
        base = simulate_lap(track, Vehicle.uncalibrated_f1(), solution["offsets"], True)
        fine = simulate_lap(track, v, solution["offsets"], True, step_m=0.5)
        finer = simulate_lap(track, v, solution["offsets"], True, step_m=0.25)
        for year in (2023, 2024, 2025):
            f = read(circuit, year, cache)
            r = compare(s, f)
            b = compare(base, f)
            lap = f.LapTime.iloc[0]
            split = (
                ("training" if year in SEASONS else "new season")
                if circuit in TRAIN
                else "new circuit"
            )
            if circuit in ("melbourne", "monaco"):
                split = "estimated widths"
            rec = dict(
                circuit=circuit,
                year=year,
                split=split,
                session=int(f.Session.iloc[0]),
                driver=int(f.Driver.iloc[0]),
                lap=int(f.Lap.iloc[0]),
                samples=len(f),
                reference_s=lap,
                before_fit_s=base["lap_time"],
                simulation_s=s["lap_time"],
                error_pct=100 * r["lap_error"] / lap,
                mae_kmh=r["mae"],
                rmse_kmh=r["rmse"],
                before_rmse_kmh=b["rmse"],
                r2=r["r2"],
                corner_mae_kmh=r["corner_mae"],
                brake_mae_m=r["brake_mae"],
                matched_brakes=r["matched_brakes"],
                half_step_s=fine["lap_time"],
                quarter_step_s=finer["lap_time"],
            )
            rows.append(rec)
        print(circuit, s["lap_time"], flush=True)
    pd.DataFrame(rows).to_csv("validation.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--export",
        type=Path,
        help="Optional destination for the normalized telemetry dataset",
    )
    parser.add_argument("--stage", choices=["fit", "evaluate", "all"], default="all")
    args = parser.parse_args()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        for circuit in SESSIONS:
            for year in (2023, 2024, 2025):
                read(circuit, year, args.cache).to_csv(
                    args.export / f"{circuit}-{year}.csv", index=False
                )
    if args.stage != "evaluate":
        calibrate(args.cache)
    if args.stage != "fit":
        report(args.cache)
