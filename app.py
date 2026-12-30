from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import streamlit as st
from racing.vehicle import get_vehicle, VEHICLE_PRESETS
from racing.track import Track
from racing.physics import simulate_lap, simulate_stint, compute_delta_telemetry
from racing.optimizer import optimize_racing_line
from racing.replay import render
from racing.interactive_viz import (
    create_interactive_dashboard,
    create_interactive_comparison,
)
from racing.validation import load_fastf1, compare, reference_ghost
from racing.openf1 import load_openf1

st.set_page_config(page_title="APEX | Lap studio", layout="wide")
st.markdown(
    """<style>.block-container{padding-top:3rem;max-width:1450px}
[data-testid="stMetric"]{background:#11191e;border:1px solid #273239;border-radius:12px;padding:10px 16px}
[data-testid="stMetricLabel"]{color:#acbabe}
h1,h2,h3{letter-spacing:-.04em}section[data-testid="stSidebar"]{border-right:1px solid #293439}
</style>""",
    unsafe_allow_html=True,
)
events = {
    "silverstone_real": "Great Britain",
    "melbourne_gp": "Australia",
    "monaco_gp": "Monaco",
    "suzuka_real": "Japan",
    "interlagos_real": "Brazil",
    "bahrain_real": "Bahrain",
    "monza_real": "Italy",
    "spa_real": "Belgium",
    "austin_real": "United States",
}
tracks = list(events) + [
    "melbourne_real",
    "kart_track",
    "suzuka_s",
    "silverstone_simple",
    "monza_simple",
    "oval",
]
algos = {
    "DE": "Differential evolution",
    "GA": "Genetic algorithm",
    "PSO": "Particle swarm",
}


def title(s):
    if s == "melbourne_real":
        return "Melbourne (legacy)"
    return s.replace("_gp", " GP").replace("_real", "").replace("_", " ").title()


@st.cache_data(max_entries=24, show_spinner=False)
def solve(track, car, n, gens, seed, fc, strategy, method):
    return optimize_racing_line(
        track, car, n, gens, seed, False, fc, strategy, algorithm=method
    )


def metrics(items):
    for c, (key, value) in zip(st.columns(len(items)), items.items()):
        c.metric(key, value)


with st.sidebar:
    st.markdown("## :green[///] APEX")
    st.caption("RACING LINE OPTIMIZER    /    05")
    choice = st.selectbox("Circuit", tracks, format_func=title)
    with st.expander("Import circuit"):
        uploaded = st.file_uploader("Circuit CSV", type=["csv"])
    try:
        if uploaded:
            with TemporaryDirectory() as folder:
                path = Path(folder) / "custom.csv"
                path.write_bytes(uploaded.getvalue())
                track = Track.from_csv(path)
        else:
            track = Track.from_csv("tracks/" + choice + ".csv", None)
        if (
            not np.isfinite(track.centerline).all()
            or track.total_length > 200000
            or not np.isfinite(track.widths).all()
            or np.min(
                np.linalg.norm(
                    np.roll(track.centerline, -1, axis=0) - track.centerline, axis=1
                )
            )
            < 1.0e-6
        ):
            raise ValueError("Check for missing values or duplicate points.")
    except (ValueError, IndexError, KeyError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    preset = st.selectbox(
        "Vehicle",
        ["f1"] + [key for key in VEHICLE_PRESETS if key != "f1"],
        format_func=str.upper,
    )
    base = get_vehicle(preset)
    if preset == "f1":
        st.caption("F1 preset fitted to eight OpenF1 qualifying laps • 2023–24")
    if not uploaded and choice.endswith("_gp"):
        st.caption(
            "Estimated constant track width. See the calibration report for limitations."
        )
    with st.expander("Vehicle setup"):

        def tune(name, attr, low, high, step):
            return st.slider(
                name, low, high, float(getattr(base, attr)), step, key=preset + attr
            )

        car = replace(
            base,
            mass=tune("Mass · kg", "mass", 100.0, 2300.0, 1.0),
            max_accel=tune("Acceleration · m/s²", "max_accel", 1.0, 25.0, 0.1),
            max_brake=tune("Braking · m/s²", "max_brake", 1.0, 55.0, 0.1),
            max_lateral=tune("Mechanical grip · m/s²", "max_lateral", 1.0, 35.0, 0.1),
            c_la=tune("Downforce area · m²", "c_la", 0.0, 7.0, 0.1),
            c_d=tune("Drag area · m²", "c_d", 0.0, 2.0, 0.01),
            drs_bonus=tune("DRS reduction fraction", "drs_bonus", 0.0, 0.5, 0.01),
            max_speed=tune("Speed limit · m/s", "max_speed", 15.0, 110.0, 0.5),
        )
        if np.isfinite(car.power_w):
            car.power_w = 1000 * st.slider(
                "Power · kW", 200, 1100, int(car.power_w / 1000)
            )
        fc = st.checkbox("Friction circle", True)
    st.divider()
    method = st.selectbox("Solver", list(algos), format_func=algos.get)
    strategy = st.radio(
        "Objective",
        ["qualifying", "race_tire_saving"],
        format_func=lambda v: "Fastest lap" if v == "qualifying" else "Preserve tyres",
        horizontal=True,
    )
    with st.expander("Search budget"):
        n = st.select_slider("Control points", [15, 30, 45, 60], value=30)
        gens = st.slider("Generations", 1, 100, 12)
        seed = int(st.number_input("Random seed", 0, 100000, 42))
    st.caption(f"{12*(gens+1):,} evaluations per solver · Changes apply automatically")
    st.button("Recalculate", on_click=solve.clear, width="stretch")
with st.spinner("Simulating the flying lap…"):
    res = solve(track, car, n, gens, seed, fc, strategy, method)
sim = res["result"]
ref = simulate_lap(track, car, np.zeros(len(track.centerline)), fc)
lap = sim["lap_time"]
st.caption(
    f"LAP STUDIO    /    {car.name.upper()}    /    {track.total_length/1000:.3f} KM    /    {algos[method].upper()}"
)
st.title(title(choice) if not uploaded else "Custom circuit")
report = pd.read_csv("validation.csv")
circuit = choice.split("_")[0]
if not uploaded and choice in events and preset == "f1":
    anchor = report[(report.circuit == circuit) & (report.year == 2024)].iloc[0]
    st.caption(
        f"2024 qualifying reference · car #{anchor.driver} · {anchor.reference_s:.3f} s   /   Current simulation {lap-anchor.reference_s:+.3f} s   /   OpenF1 session {anchor.session}"
    )
metrics(
    {
        "Simulated lap": f"{int(lap//60)}:{lap%60:06.3f}",
        "Δ vs centreline": f"{lap-ref['lap_time']:+.3f} s",
        "Top speed": f"{max(sim['speeds'])*3.6:.0f} km/h",
        "Peak lateral": f"{max(sim['telemetry']['g_lat']):.2f} G",
    }
)
tab = (
    st.segmented_control(
        "Workspace",
        [
            "Replay",
            "Telemetry",
            "Solvers",
            "Validation",
            "Head to head",
            "Stint",
            "Calibration",
        ],
        default="Replay",
        label_visibility="collapsed",
        selection_mode="single",
    )
    or "Replay"
)
if tab == "Replay":
    page = render(track, sim, ref, car.name + " · " + method)
    st.iframe(page, height=680)
    st.download_button("Save offline replay", page, "lap.html", "text/html")
elif tab == "Telemetry":
    st.plotly_chart(create_interactive_dashboard(track, sim, car.name), width="stretch")
    delta = compute_delta_telemetry(ref, sim)
    st.line_chart(
        pd.DataFrame(
            {"Distance (m)": delta["distance"], "Gap (s)": delta["delta_time"]}
        ),
        x="Distance (m)",
    )
    st.subheader("Braking zones")
    st.dataframe(pd.DataFrame(sim["telemetry"]["braking_events"]), hide_index=True)
    st.download_button(
        "Export lap data",
        pd.DataFrame(
            {
                "Distance": np.r_[sim["cumulative_distance"], sim["total_distance"]],
                "Speed": np.r_[sim["speeds"], sim["speeds"][0]] * 3.6,
                "Time": np.r_[sim["cumulative_time"], lap],
                "LapTime": lap,
                "LateralG": np.r_[
                    sim["telemetry"]["g_lat"], sim["telemetry"]["g_lat"][0]
                ],
            }
        ).to_csv(index=False),
        "simulation.csv",
    )
elif tab == "Solvers":
    st.subheader("Equal-budget comparison")
    st.caption(
        "Each method starts from the same population and includes the centreline. Runtime is measured during the original solve."
    )
    runs = {key: solve(track, car, n, gens, seed, fc, strategy, key) for key in algos}
    rows = pd.DataFrame(
        [
            {
                "Method": algos[key],
                "Lap (s)": r["result"]["lap_time"],
                "Runtime (s)": r["seconds"],
                "Evaluations": r["evaluations"],
                "Best score": r["history"][-1],
            }
            for key, r in runs.items()
        ]
    )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button("Export benchmark", rows.to_csv(index=False), "benchmark.csv")
    st.subheader("Best objective by evaluation count")
    st.line_chart(
        pd.DataFrame(
            {k: r["history"] for k, r in runs.items()},
            index=pd.Index(np.arange(1, gens + 2) * 12, name="Evaluations"),
        )
    )
    st.subheader("Lap time and tyre load")
    st.caption(
        "Non-dominated candidates sampled by the selected solver. Tyre load is a proxy from integrated lateral acceleration. Lower is better on both axes."
    )
    st.scatter_chart(
        pd.DataFrame(res["pareto"], columns=["Time (s)", "Tyre proxy (m²/s²)"]),
        x="Time (s)",
        y="Tyre proxy (m²/s²)",
    )
elif tab == "Validation":
    st.subheader("Compare with a recorded lap")
    source = st.radio("Reference", ["OpenF1", "FastF1", "CSV"], horizontal=True)
    frame = None
    if source == "OpenF1":
        if uploaded or choice not in events:
            st.info("Select a Grand Prix circuit or import a reference CSV.")
            st.stop()
        cols = st.columns(2)
        season = cols[0].selectbox("Qualifying season", [2024, 2025, 2023])
        driver = (
            cols[1]
            .text_input("Car number • blank for fastest timed lap", max_chars=3)
            .strip()
        )
        key = (circuit, season, driver)
        if st.button("Load recorded lap", type="primary"):
            try:
                with st.spinner("Loading OpenF1 session data…"):
                    recorded = load_openf1(
                        circuit, season, int(driver) if driver else None
                    )
                    st.session_state.recorded = (key, recorded)
            except Exception as exc:
                st.session_state.pop("recorded", None)
                st.error(
                    f"Could not load the recording. Try another car, FastF1 or CSV. {exc}"
                )
        if st.session_state.get("recorded", (None,))[0] == key:
            frame = st.session_state.recorded[1]
            label = f"#{frame.Driver.iloc[0]} · {season} Q"
            st.write(
                f"{label} • lap {frame.Lap.iloc[0]} • {frame.LapTime.iloc[0]:.3f} s"
            )
        else:
            st.caption(
                "Load the speed trace and braking points to race a recorded ghost. The calibration report works offline."
            )
    elif source == "FastF1":
        if uploaded or choice not in events:
            st.info("Select a real Grand Prix layout or use a CSV.")
            st.stop()
        cols = st.columns(3)
        year = cols[0].number_input("Season", 2018, 2026, 2024)
        session = cols[1].selectbox("Session", ["Q", "R", "FP1", "FP2", "FP3"])
        driver = cols[2].text_input("Driver code (optional)", max_chars=3)
        selection = (year, events[choice], session, driver)
        if st.button("Fetch fastest lap"):
            try:
                st.session_state.reference = (selection, load_fastf1(*selection))
            except Exception as exc:
                st.session_state.pop("reference", None)
                st.error(
                    f"FastF1 could not load this session. Check connectivity or use a CSV. {exc}"
                )
        if st.session_state.get("reference", (None,))[0] == selection:
            frame, label = st.session_state.reference[1]
            st.write(label)
    else:
        upload = st.file_uploader(
            "One lap with Distance (m), Speed (km/h), optional Time or LapTime (s) and Brake",
            type="csv",
        )
        if upload:
            try:
                frame = pd.read_csv(upload)
            except ValueError as exc:
                st.error(str(exc))
    if frame is not None:
        st.caption(
            "Match start lines and direction before interpreting errors. Distances are normalized to lap progress. Apexes are estimated from simulated speed minima."
        )
        shift = st.number_input(
            "Reference position at simulation start (%)", 0.0, 100.0, 0.0, 0.1
        )
        reverse = st.checkbox("Reverse reference direction")
        try:
            result = compare(sim, frame, shift, reverse)
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
            st.stop()
        gap = result["lap_error"]
        metrics(
            {
                "MAE": f"{result['mae']:.2f} km/h",
                "RMSE": f"{result['rmse']:.2f} km/h",
                "Lap error": "Unavailable" if gap is None else f"{gap:+.3f} s",
            }
        )
        st.line_chart(result["trace"], x="Distance (m)")
        metrics(
            {
                "Speed R²": f"{result['r2']:.3f}",
                "Apex MAE": (
                    f"{result['corner_mae']:.1f} km/h"
                    if np.isfinite(result["corner_mae"])
                    else "—"
                ),
                "Brake MAE": (
                    f"{result['brake_mae']:.1f} m" if result["matched_brakes"] else "—"
                ),
            }
        )
        if source == "OpenF1" and not reverse and shift == 0:
            with st.expander("Recorded channels"):
                st.dataframe(
                    frame[["Time", "Speed", "Gear", "Throttle", "Brake", "RPM", "DRS"]],
                    hide_index=True,
                )
            if st.checkbox("Replay against recorded driver"):
                st.caption(
                    "The ghost follows recorded timing mapped onto the APEX line by lap progress. Its lateral position is simulated."
                )
                ghost = reference_ghost(sim, frame)
                st.iframe(render(track, sim, ghost, car.name, label), height=680)
            splits = frame.loc[frame.index[0], ["S1", "S2", "S3"]].to_numpy(float)
            if (
                np.isfinite(splits).all()
                and abs(splits.sum() - frame.LapTime.iloc[0]) < 0.1
            ):
                progress = (
                    np.interp(np.cumsum(splits), frame.Time, frame.Distance)
                    / frame.Distance.iloc[-1]
                )
                elapsed = np.interp(
                    progress,
                    np.r_[sim["cumulative_distance"] / sim["total_distance"], 1.0],
                    np.r_[sim["cumulative_time"], lap],
                )
                predicted = np.diff(np.r_[0.0, elapsed])
                st.caption(
                    "Sector estimates use the recorded split positions on the normalized distance axis."
                )
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Sector": [1, 2, 3],
                            "Recorded (s)": splits,
                            "APEX (s)": predicted,
                            "Gap (s)": predicted - splits,
                        }
                    ),
                    hide_index=True,
                )
        st.caption(
            "Apexes use simulated speed minima. Brake MAE includes only apexes with a detected onset in both traces."
        )
        st.dataframe(result["corners"], hide_index=True)
        st.download_button(
            "Export speed comparison",
            result["trace"].to_csv(index=False),
            "validation.csv",
        )
elif tab == "Calibration":
    st.subheader("Qualifying validation · 2023–25")
    st.caption(
        "Frozen results for the default F1 setup and differential evolution, seed 42. Sidebar changes affect the live simulation above only."
    )
    st.write(
        "The fit used 2023–24 laps from Monza, Austin, Bahrain and Suzuka. Silverstone, Spa and Interlagos were excluded from fitting. Melbourne and Monaco use estimated widths."
    )
    group = st.radio(
        "Evaluation set",
        ["new circuit", "new season", "estimated widths", "training", "all"],
        horizontal=True,
    )
    subset = report if group == "all" else report[report.split == group]
    metrics(
        {
            "Laps": str(len(subset)),
            "Mean absolute error": f"{subset.error_pct.abs().mean():.2f}%",
            "Mean speed RMSE": f"{subset.rmse_kmh.mean():.1f} km/h",
        }
    )
    st.caption(
        "Each reference is the fastest timed lap returned for that session. Weather and track evolution are not modelled. Signed errors are positive when APEX is slower."
    )
    st.dataframe(
        subset[
            [
                "circuit",
                "year",
                "driver",
                "reference_s",
                "simulation_s",
                "error_pct",
                "rmse_kmh",
                "r2",
                "corner_mae_kmh",
                "brake_mae_m",
            ]
        ].round(3),
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Export all validation results",
        Path("validation.csv").read_bytes(),
        "validation.csv",
        "text/csv",
    )
    with st.expander("Calibration assumptions"):
        st.write(
            "A bounded least-squares fit uses lap time, speed and a high-speed grip penalty. Power and braking reached their lower bounds. These parameters describe the model, not a measured engine or brake system."
        )
        st.json(Path("racing/fit.json").read_text())
elif tab == "Head to head":
    opponents = st.multiselect(
        "Compare with stock presets",
        list(VEHICLE_PRESETS),
        default=["gt3" if preset != "gt3" else "f1"],
    )
    if opponents:
        others = [
            solve(track, get_vehicle(x), n, gens, seed, fc, strategy, method)["result"]
            for x in opponents
        ]
        ghost = st.selectbox("Ghost vehicle", opponents)
        st.iframe(
            render(track, sim, others[opponents.index(ghost)], car.name, ghost.upper()),
            height=680,
        )
        st.plotly_chart(
            create_interactive_comparison(
                track, [sim] + others, [car.name + " setup"] + opponents
            ),
            width="stretch",
        )
else:
    count = st.slider("Stint length (laps)", 2, 30, 10)
    stint = simulate_stint(
        track, car, res["offsets"], num_laps=count, use_friction_circle=fc
    )
    metrics(
        {
            "Total": f"{stint['total_stint_time']:.1f} s",
            "Best": f"{stint['best_lap_time']:.2f} s",
            "Fuel used": f"{stint['total_fuel_burned']:.1f} kg",
        }
    )
    st.caption("Illustrative tyre degradation and fuel estimates")
    table = pd.DataFrame(
        {"Lap time (s)": stint["lap_times"], "Tyre health (%)": stint["tire_health"]},
        index=pd.Index(range(1, count + 1), name="Lap"),
    )
    for column in table:
        st.line_chart(table[[column]], height=220)
