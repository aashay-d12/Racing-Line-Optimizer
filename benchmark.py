"""Run from the project root. Example: python benchmark.py --seeds 42 43 44"""

import argparse
import csv
from racing.track import Track
from racing.vehicle import get_vehicle
from racing.optimizer import optimize_racing_line


def run():
    args = argparse.ArgumentParser()
    args.add_argument("--seeds", type=int, nargs="+", default=[42])
    args.add_argument(
        "--tracks",
        nargs="+",
        default=["silverstone_real", "monza_real", "melbourne_gp"],
    )
    args.add_argument("--output", default="benchmark.csv")
    opts = args.parse_args()
    with open(opts.output, "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "circuit",
                "seed",
                "method",
                "evaluations",
                "baseline_s",
                "lap_s",
                "gain_s",
                "peak_lateral_g",
                "runtime_s",
            ]
        )
        for name in opts.tracks:
            track = Track.from_csv(f"tracks/{name}.csv", None)
            for seed in opts.seeds:
                for method in ("DE", "GA", "PSO"):
                    r = optimize_racing_line(
                        track,
                        get_vehicle("f1"),
                        30,
                        12,
                        seed,
                        False,
                        True,
                        algorithm=method,
                    )
                    sim = r["result"]
                    base = r["centerline_lap_time"]
                    writer.writerow(
                        [
                            name,
                            seed,
                            method,
                            r["evaluations"],
                            base,
                            sim["lap_time"],
                            base - sim["lap_time"],
                            max(sim["telemetry"]["g_lat"]),
                            r["seconds"],
                        ]
                    )
                    output.flush()


if __name__ == "__main__":
    run()
