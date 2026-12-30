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
from racing.validation import load_fastf1, compare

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
    "melbourne_real": "Australia",
    "monza_real": "Italy",
    "spa_real": "Belgium",
    "austin_real": "United States",
}
tracks = list(events) + [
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
    return s.replace("_real", "").replace("_", " ").title()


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
    st.caption("RACING LINE OPTIMIZER    /    04")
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
            track = Track.from_csv("tracks/" + choice + ".csv")
        if (
            not np.isfinite(track.centerline).all()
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
st.title(track.name.replace(" Real", ""))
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
        ["Replay", "Telemetry", "Solvers", "Validation", "Head to head", "Stint"],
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
    source = st.radio("Reference", ["FastF1", "CSV"], horizontal=True)
    frame = None
    if source == "FastF1":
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
        st.dataframe(result["corners"], hide_index=True)
        st.download_button(
            "Export speed comparison",
            result["trace"].to_csv(index=False),
            "validation.csv",
        )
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
