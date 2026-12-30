import argparse
import sys
import os
from pathlib import Path
import numpy as np

from racing.track import Track
from racing.vehicle import Vehicle, get_vehicle, VEHICLE_PRESETS
from racing.optimizer import optimize_racing_line, quick_optimize
from racing.visualization import (
    plot_track_with_racing_line,
    plot_speed_profile,
    plot_curvature_profile,
    plot_comparison,
    show_all
)
from racing.interactive_viz import create_interactive_dashboard, create_interactive_comparison
from racing.physics import simulate_lap, simulate_stint

BUILTIN_TRACKS = {
    'oval': lambda: Track.generate_oval(100.0, 50.0, 10.0, 200),
    'figure_eight': lambda: Track.generate_figure_eight(100.0, 10.0, 400),
    'kart_circuit': lambda: Track.generate_kart_track(250),
    'suzuka_s': lambda: Track.generate_suzuka_s(250),
}

def load_track(track_arg: str) -> Track:
    """Resolve track argument to built-in generator or CSV file."""
    track_arg_clean = track_arg.lower().strip()
    if track_arg_clean in BUILTIN_TRACKS:
        return BUILTIN_TRACKS[track_arg_clean]()

    # Check direct file or tracks/ folder
    candidate_paths = [
        Path(track_arg),
        Path("tracks") / track_arg,
        Path("tracks") / f"{track_arg}.csv",
    ]
    for p in candidate_paths:
        if p.exists() and p.is_file():
            return Track.from_csv(p,None)

    available_builtins = ", ".join(BUILTIN_TRACKS.keys())
    print(f"Error: Track '{track_arg}' could not be resolved.")
    print(f"Built-in presets available: {available_builtins}")
    print("Or specify a CSV path (e.g. tracks/monza_real.csv, tracks/spa_real.csv)")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Racing Line Optimizer — Physics-based Lap Time Simulator")
    parser.add_argument('--track', type=str, default='oval',
                        help="Track name (oval, figure_eight, kart_circuit, suzuka_s) or CSV path (e.g. tracks/monza_real.csv)")
    parser.add_argument('--vehicle', type=str, default='street_car',
                        help=f"Vehicle preset name ({', '.join(VEHICLE_PRESETS.keys())})")
    parser.add_argument('--compare', nargs='+',
                        help="Compare multiple vehicles (e.g. --compare street_car gt3 f1)")
    parser.add_argument('--friction-circle', action='store_true',
                        help="Enable coupled Kamm friction circle physics for combined tire grip")
    parser.add_argument('--stint', type=int, default=0,
                        help="Run multi-lap race stint simulation (e.g. --stint 15) calculating tire degradation and fuel burn")
    parser.add_argument('--quick', action='store_true',
                        help="Quick optimization (fewer control points and generations)")
    parser.add_argument('--generations', type=int, default=100,
                        help="Custom generation count for differential evolution")
    parser.add_argument('--control-points', type=int, default=60,
                        help="Number of lateral offset control points")
    parser.add_argument('--save-plots', action='store_true',
                        help="Save output PNG plots to output/ directory")
    parser.add_argument('--interactive', action='store_true',
                        help="Generate standalone Plotly interactive HTML dashboard in output/")
    parser.add_argument('--no-show', action='store_true',
                        help="Do not display interactive matplotlib window")

    args = parser.parse_args()

    track = load_track(args.track)

    print("===================================================")
    print("  Racing Line Optimizer v2.0 (Phase 2 Enhanced)")
    print("===================================================\n")
    print(f"Circuit: {track.name} ({track.total_length:.1f} m)")
    if args.friction_circle:
        print("Tire Model: Coupled Kamm's Friction Circle (a_lat & a_lon combined)")
    else:
        print("Tire Model: Independent Kinematic Envelopes")

    os.makedirs("output", exist_ok=True)

    # 1. Multi-vehicle comparison mode
    if args.compare:
        results_list = []
        valid_vehicles = []
        for v_name in args.compare:
            try:
                veh = get_vehicle(v_name)
                valid_vehicles.append(veh.name)
            except KeyError as e:
                print(f"Warning: {e}. Skipping.")
                continue

            print(f"\n--- Optimizing: {veh.name} ---")
            if args.quick:
                opt_res = quick_optimize(track, veh, verbose=False, use_friction_circle=args.friction_circle)
            else:
                opt_res = optimize_racing_line(
                    track, veh,
                    n_control_points=args.control_points,
                    max_generations=args.generations,
                    verbose=False,
                    use_friction_circle=args.friction_circle
                )
            results_list.append(opt_res['result'])

        if valid_vehicles:
            print("\n===================================================")
            print("  COMPARISON SUMMARY")
            print("===================================================")
            print(f"{'Vehicle':<18} | {'Lap Time':<10} | {'Max Speed':<12} | {'Tire Energy':<12}")
            print("-" * 60)
            for name, res in zip(valid_vehicles, results_list):
                v_max = np.max(res['speeds']) * 3.6
                print(f"{name:<18} | {res['lap_time']:>7.2f}s  | {v_max:>8.1f} km/h | {res['tire_energy']:>10.0f} J")
            print("-" * 60)

            comp_png = "output/comparison.png" if args.save_plots else None
            plot_comparison(track, results_list, valid_vehicles, save_path=comp_png)

            if args.interactive or args.save_plots:
                html_path = "output/interactive_comparison.html"
                create_interactive_comparison(track, results_list, valid_vehicles, save_path=html_path)
                print(f"Interactive comparison dashboard saved -> {html_path}")

    # 2. Single vehicle mode
    else:
        try:
            vehicle = get_vehicle(args.vehicle)
        except KeyError as e:
            print(f"Error: {e}")
            sys.exit(1)

        print(f"\nVehicle: {vehicle.name}")
        print(str(vehicle))
        print()

        if args.quick:
            res = quick_optimize(track, vehicle, verbose=True, use_friction_circle=args.friction_circle)
        else:
            res = optimize_racing_line(
                track, vehicle,
                n_control_points=args.control_points,
                max_generations=args.generations,
                verbose=True,
                use_friction_circle=args.friction_circle
            )

        sim = res['result']
        imp = (res['centerline_lap_time'] - sim['lap_time']) / res['centerline_lap_time'] * 100

        print("\n===================================================")
        print("  OPTIMIZATION RESULTS")
        print("===================================================")
        print(f"Optimal lap time:    {sim['lap_time']:.2f}s")
        print(f"Centerline lap time: {res['centerline_lap_time']:.2f}s")
        print(f"Time Delta:         -{res['centerline_lap_time'] - sim['lap_time']:.2f}s ({imp:.1f}% faster)")
        print()

        max_speed = np.max(sim['speeds']) * 3.6
        min_speed = np.min(sim['speeds']) * 3.6
        avg_speed = np.mean(sim['speeds']) * 3.6
        max_g_lat = np.max(sim['telemetry']['g_lat'])
        max_g_lon = np.max(np.abs(sim['telemetry']['g_lon']))

        print(f"Max Speed:           {max_speed:.1f} km/h")
        print(f"Min Corner Speed:    {min_speed:.1f} km/h")
        print(f"Average Speed:       {avg_speed:.1f} km/h")
        print(f"Peak Lateral Grip:   {max_g_lat:.2f} g")
        print(f"Peak Longitudinal:   {max_g_lon:.2f} g")
        print(f"Est. Fuel per Lap:   {sim['fuel_used_kg']:.2f} kg")

        # Stint simulation if requested
        if args.stint > 0:
            print(f"\nSimulating {args.stint}-Lap Race Stint with Tire Wear & Fuel Burn...")
            stint_res = simulate_stint(
                track, vehicle, res['offsets'],
                num_laps=args.stint,
                use_friction_circle=args.friction_circle
            )
            print("\n===================================================")
            print(f"  STINT SIMULATION ({args.stint} LAPS)")
            print("===================================================")
            print(f"Total Stint Time:    {stint_res['total_stint_time']:.2f}s ({stint_res['total_stint_time']/60:.2f} min)")
            print(f"Fastest Lap:         {stint_res['best_lap_time']:.2f}s")
            print(f"Average Lap:         {stint_res['avg_lap_time']:.2f}s")
            print(f"Final Tire Health:   {stint_res['final_tire_pct']:.1f}%")
            print(f"Total Fuel Burned:   {stint_res['total_fuel_burned']:.1f} kg")
            delta_lap = stint_res['lap_times'][-1] - stint_res['lap_times'][0]
            sign_str = "+" if delta_lap >= 0 else ""
            print(f"Lap 1 -> Lap {args.stint} delta:       {sign_str}{delta_lap:.2f}s")

        # Visualizations
        save_path_track = "output/racing_line.png" if args.save_plots else None
        plot_track_with_racing_line(track, sim, title=f"{vehicle.name} @ {track.name}", save_path=save_path_track)

        save_path_speed = "output/speed_profile.png" if args.save_plots else None
        plot_speed_profile(sim, vehicle_name=vehicle.name, save_path=save_path_speed)

        save_path_curve = "output/curvature.png" if args.save_plots else None
        plot_curvature_profile(sim, save_path=save_path_curve)

        if args.interactive or args.save_plots:
            html_dash = "output/dashboard.html"
            create_interactive_dashboard(track, sim, vehicle_name=vehicle.name, save_path=html_dash)
            print(f"\nInteractive HTML dashboard generated -> {html_dash}")

    if not args.no_show:
        show_all()

if __name__ == '__main__':
    main()
