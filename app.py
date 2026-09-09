import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import glob
import os
from pathlib import Path

from racing.track import Track
from racing.vehicle import Vehicle, get_vehicle, VEHICLE_PRESETS
from racing.physics import simulate_lap, simulate_stint, compute_delta_telemetry
from racing.optimizer import optimize_racing_line, quick_optimize
from racing.interactive_viz import create_interactive_dashboard, create_interactive_comparison
from racing.animation import create_animated_lap_player

st.set_page_config(
    page_title="Racing Line Optimizer | Pro Studio",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom dark theme CSS styling
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stMetric { background-color: #1a1e29; padding: 12px; border-radius: 8px; border: 1px solid #2d3748; }
    div[data-testid="stSidebar"] { background-color: #131722; }
    .title-banner { background: linear-gradient(90deg, #ff007f, #7928ca, #00f0ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800; font-size: 2.2rem; }
    .badge { background-color: #2b354f; color: #00f0ff; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ----------------- TRACK CATALOG -----------------
BUILTIN_CIRCUITS = {
    "Monza Grand Prix (Real GPS)": "tracks/monza_real.csv",
    "Spa-Francorchamps (Real GPS)": "tracks/spa_real.csv",
    "Silverstone Circuit (Real GPS)": "tracks/silverstone_real.csv",
    "Circuit of the Americas (Austin)": "tracks/austin_real.csv",
    "Albert Park Melbourne (Real GPS)": "tracks/melbourne_real.csv",
    "Karting Arena (Technical)": "tracks/kart_track.csv",
    "Suzuka S-Curves (Rhythm)": "tracks/suzuka_s.csv",
    "Monza (Simplified)": "tracks/monza_simple.csv",
    "Silverstone (Simplified)": "tracks/silverstone_simple.csv",
    "Test Oval (800m)": "tracks/oval.csv",
}

@st.cache_data
def get_cached_track(track_path: str):
    return Track.from_csv(track_path)

# ----------------- SIDEBAR CONTROLS -----------------
with st.sidebar:
    st.markdown('<div class="title-banner">🏁 APEX PRO</div>', unsafe_allow_html=True)
    st.caption("Motorsport Racing Line Optimization & Telemetry")
    st.divider()

    # Track Selection
    st.subheader("1. Circuit Selection")
    track_choice = st.selectbox("Select Race Circuit", list(BUILTIN_CIRCUITS.keys()))
    track_csv = BUILTIN_CIRCUITS[track_choice]
    
    uploaded_track = st.file_uploader("Or Upload Custom Circuit CSV", type=["csv"])
    if uploaded_track is not None:
        temp_path = f"tracks/custom_{uploaded_track.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_track.getbuffer())
        track = Track.from_csv(temp_path)
        st.success(f"Loaded custom: {track.name}")
    else:
        track = get_cached_track(track_csv)

    st.info(f"📍 **{track.name}** | Length: **{track.total_length:.1f} m** (~{track.total_length/1000:.2f} km)")
    st.divider()

    # Vehicle Garage & Tuning
    st.subheader("2. Vehicle Garage & Tuning")
    preset_choice = st.selectbox("Vehicle Preset", list(VEHICLE_PRESETS.keys()), index=list(VEHICLE_PRESETS.keys()).index('f1'))
    base_vehicle = get_vehicle(preset_choice)

    with st.expander("🛠️ Custom Aero & Engine Tuning", expanded=False):
        custom_mass = st.slider("Vehicle Mass (kg)", 100.0, 2200.0, float(base_vehicle.mass), step=25.0)
        custom_accel = st.slider("Max Traction Accel (m/s²)", 2.0, 20.0, float(base_vehicle.max_accel), step=0.5)
        custom_brake = st.slider("Max Braking (m/s²)", 5.0, 50.0, float(base_vehicle.max_brake), step=1.0)
        custom_lat = st.slider("Mechanical Grip (m/s²)", 5.0, 35.0, float(base_vehicle.max_lateral), step=0.5)
        custom_top_spd = st.slider("Top Speed (km/h)", 80.0, 380.0, float(base_vehicle.max_speed * 3.6), step=5.0) / 3.6
        custom_cla = st.slider("Aero Downforce (C_LA m²)", 0.0, 7.0, float(getattr(base_vehicle, 'c_la', 0.0)), step=0.1)
        custom_drs = st.slider("DRS Drag Reduction (%)", 0, 40, int(getattr(base_vehicle, 'drs_bonus', 0.0) * 100)) / 100.0

        vehicle = Vehicle(
            name=f"{base_vehicle.name} (Tuned)",
            mass=custom_mass,
            max_accel=custom_accel,
            max_brake=custom_brake,
            max_lateral=custom_lat,
            max_speed=custom_top_spd,
            c_la=custom_cla,
            drs_bonus=custom_drs
        )

    st.divider()
    # Optimizer Settings
    st.subheader("3. Optimization Engine")
    opt_speed = st.radio("Search Fidelity", ["⚡ Quick Mode (30 Control Points)", "🎯 High Precision (60 Control Points)"], index=0)
    use_fc = st.checkbox("Coupled Kamm Friction Circle", value=True, help="Couples lateral & longitudinal tire acceleration envelopes")
    strategy_mode = st.selectbox("Strategy Directive", ["qualifying", "race_tire_saving"], format_func=lambda x: "Qualifying (Time Attack)" if x == "qualifying" else "Race Pace (Tire Preserving)")

    n_ctrl = 30 if "Quick" in opt_speed else 60
    n_gens = 50 if "Quick" in opt_speed else 100

    run_opt_btn = st.button("🚀 SOLVE OPTIMAL RACING LINE", type="primary", use_container_width=True)

# ----------------- MAIN STUDIO DASHBOARD -----------------
st.title("🏁 Motorsport Racing Line Optimization Studio")
st.caption("Physics kinematics simulation, aerodynamic downforce mapping, and strategy analysis.")

tabs = st.tabs(["🏎️ Optimizer & Lap Telemetry", "⏱️ Multi-Car Head-to-Head", "🎥 Animated Lap Replay", "📊 Stint Strategy & Tires"])

# Session state initialization
if "opt_results" not in st.session_state:
    st.session_state.opt_results = None

if run_opt_btn:
    progress_bar = st.progress(0, text="Initializing differential evolution optimizer...")
    
    def on_prog(gen, total, score):
        pct = min(1.0, gen / total)
        progress_bar.progress(pct, text=f"Generation {gen}/{total} — Current Best Score: {score:.2f}s")

    with st.spinner("Finding optimal racing line trajectory..."):
        res = optimize_racing_line(
            track=track,
            vehicle=vehicle,
            n_control_points=n_ctrl,
            max_generations=n_gens,
            verbose=False,
            use_friction_circle=use_fc,
            strategy_mode=strategy_mode,
            progress_callback=on_prog
        )
        st.session_state.opt_results = {
            'res': res,
            'track': track,
            'vehicle': vehicle
        }
        progress_bar.progress(1.0, text="Optimization complete!")

# ----------------- TAB 1: OPTIMIZER & TELEMETRY -----------------
with tabs[0]:
    if st.session_state.opt_results is not None:
        data = st.session_state.opt_results
        sim = data['res']['result']
        centerline_time = data['res']['centerline_lap_time']
        opt_time = sim['lap_time']
        time_delta = centerline_time - opt_time
        pct_gain = (time_delta / centerline_time) * 100

        # KPI Metrics Row
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Optimal Lap Time", f"{opt_time:.2f} s", f"-{time_delta:.2f} s ({pct_gain:.1f}%)")
        col2.metric("Centerline Lap", f"{centerline_time:.2f} s")
        col3.metric("Top Speed", f"{np.max(sim['speeds']) * 3.6:.1f} km/h")
        col4.metric("Peak Cornering G", f"{np.max(sim['telemetry']['g_lat']):.2f} g")
        col5.metric("Fuel per Lap", f"{sim['fuel_used_kg']:.2f} kg")

        st.divider()

        # Visualizer: 2D Track Map with Color-coded Velocity
        col_map, col_gg = st.columns([1.5, 1.0])

        with col_map:
            st.subheader("Circuit Trajectory & Velocity Map")
            # Build interactive circuit view
            rl = np.vstack([sim['racing_line'], sim['racing_line'][0]])
            left_bnd = np.vstack([track.get_boundary('left'), track.get_boundary('left')[0]])
            right_bnd = np.vstack([track.get_boundary('right'), track.get_boundary('right')[0]])
            center_bnd = np.vstack([track.centerline, track.centerline[0]])
            speeds_kmh = np.append(sim['speeds'] * 3.6, sim['speeds'][0] * 3.6)

            fig_map = go.Figure()
            fig_map.add_trace(go.Scatter(x=left_bnd[:, 0], y=left_bnd[:, 1], mode='lines', line=dict(color='rgba(255,255,255,0.3)', dash='dash', width=1), name='Track Limits', hoverinfo='skip'))
            fig_map.add_trace(go.Scatter(x=right_bnd[:, 0], y=right_bnd[:, 1], mode='lines', line=dict(color='rgba(255,255,255,0.3)', dash='dash', width=1), showlegend=False, hoverinfo='skip'))
            fig_map.add_trace(go.Scatter(x=center_bnd[:, 0], y=center_bnd[:, 1], mode='lines', line=dict(color='rgba(255,255,255,0.15)', width=0.8), name='Centerline', hoverinfo='skip'))
            
            fig_map.add_trace(go.Scatter(
                x=rl[:, 0], y=rl[:, 1],
                mode='lines+markers',
                marker=dict(size=4, color=speeds_kmh, colorscale='Turbo', colorbar=dict(title="Speed (km/h)"), showscale=True),
                line=dict(color='white', width=2),
                name='Optimal Line',
                hovertemplate='X: %{x:.1f}m<br>Y: %{y:.1f}m<br>Speed: %{marker.color:.1f} km/h<extra></extra>'
            ))
            fig_map.update_layout(
                paper_bgcolor='#111625', plot_bgcolor='#16213e',
                font=dict(color='white'),
                height=520,
                xaxis=dict(scaleanchor="y", scaleratio=1, showgrid=False),
                yaxis=dict(showgrid=False),
                margin=dict(l=20, r=20, t=30, b=20)
            )
            st.plotly_chart(fig_map, use_container_width=True)

        with col_gg:
            st.subheader("Tire Friction G-G Diagram")
            g_lat = sim['telemetry']['g_lat']
            g_lon = sim['telemetry']['g_lon']
            
            fig_gg = go.Figure()
            fig_gg.add_trace(go.Scatter(
                x=g_lat, y=g_lon,
                mode='markers',
                marker=dict(size=6, color=sim['speeds']*3.6, colorscale='Turbo', opacity=0.8),
                name='G-G Data',
                hovertemplate='Lat G: %{x:.2f}g<br>Lon G: %{y:.2f}g<extra></extra>'
            ))
            # Friction limit circle
            max_g = max(np.max(np.abs(g_lat)), np.max(np.abs(g_lon))) * 1.05
            th = np.linspace(0, 2*np.pi, 100)
            fig_gg.add_trace(go.Scatter(
                x=max_g * np.cos(th), y=max_g * np.sin(th),
                mode='lines', line=dict(color='rgba(255,255,255,0.3)', dash='dot'),
                name='Tire Friction Limit', hoverinfo='skip'
            ))
            fig_gg.update_layout(
                paper_bgcolor='#111625', plot_bgcolor='#16213e',
                font=dict(color='white'),
                height=520,
                xaxis=dict(title="Lateral Acceleration (g)", showgrid=True, gridcolor='#2a2a4e', zerolinecolor='#666'),
                yaxis=dict(title="Longitudinal Acceleration (g)", showgrid=True, gridcolor='#2a2a4e', zerolinecolor='#666'),
                margin=dict(l=20, r=20, t=30, b=20)
            )
            st.plotly_chart(fig_gg, use_container_width=True)

        # Distance Telemetry Strip
        st.subheader("Speed & Braking Telemetry Along Lap")
        dist = sim['cumulative_distance']
        fig_tele = go.Figure()
        fig_tele.add_trace(go.Scatter(x=dist, y=sim['speeds'] * 3.6, mode='lines', line=dict(color='#00f0ff', width=2.5), name='Speed (km/h)'))
        fig_tele.add_trace(go.Scatter(x=dist, y=sim['corner_speeds'] * 3.6, mode='lines', line=dict(color='#ff007f', dash='dot', width=1.5), name='Cornering Grip Limit'))

        # Add braking event indicators
        for b in sim['telemetry'].get('braking_events', []):
            fig_tele.add_vrect(x0=b['start_distance'], x1=b['end_distance'], fillcolor="red", opacity=0.15, layer="below", line_width=0)

        fig_tele.update_layout(
            paper_bgcolor='#111625', plot_bgcolor='#16213e',
            font=dict(color='white'),
            height=320,
            xaxis=dict(title="Lap Distance (m)", showgrid=True, gridcolor='#2a2a4e'),
            yaxis=dict(title="Speed (km/h)", showgrid=True, gridcolor='#2a2a4e'),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_tele, use_container_width=True)

    else:
        st.info("👈 Click **'SOLVE OPTIMAL RACING LINE'** in the sidebar to begin optimization!")

# ----------------- TAB 2: MULTI-CAR COMPARISON ARENA -----------------
with tabs[1]:
    st.subheader("🏎️ Head-to-Head Multi-Car Comparison Arena")
    st.caption("Benchmark different vehicle classes on this circuit to analyze where time is gained.")

    compare_selection = st.multiselect(
        "Select Competitors to Race",
        list(VEHICLE_PRESETS.keys()),
        default=['gt3', 'street_car', 'f1']
    )

    if st.button("🏁 RUN HEAD-TO-HEAD COMPARISON", type="secondary"):
        comp_results = []
        comp_names = []
        
        comp_bar = st.progress(0, text="Racing competitors...")
        for i, v_key in enumerate(compare_selection):
            veh_inst = get_vehicle(v_key)
            comp_names.append(veh_inst.name)
            comp_bar.progress((i + 1) / len(compare_selection), text=f"Solving {veh_inst.name}...")
            opt = quick_optimize(track, veh_inst, verbose=False, use_friction_circle=use_fc)
            comp_results.append(opt['result'])
        comp_bar.progress(1.0, text="Comparison completed!")

        # Results Leaderboard
        st.markdown("### 🏆 Circuit Leaderboard")
        leaderboard = []
        for name, res in zip(comp_names, comp_results):
            leaderboard.append({
                "Vehicle": name,
                "Lap Time": f"{res['lap_time']:.2f} s",
                "Top Speed": f"{np.max(res['speeds']) * 3.6:.1f} km/h",
                "Min Corner Speed": f"{np.min(res['speeds']) * 3.6:.1f} km/h",
                "Tire Stress": f"{res['tire_energy']:.0f} J"
            })
        st.dataframe(pd.DataFrame(leaderboard), use_container_width=True)

        # Delta Telemetry Graph (F1 broadcast style dt vs distance)
        st.markdown("### ⏱️ F1 Delta Time ($\Delta t$) Telemetry Trace")
        ref_sim = comp_results[0]
        ref_name = comp_names[0]
        st.caption(f"Reference Benchmark: **{ref_name}** ({ref_sim['lap_time']:.2f}s)")

        fig_delta = go.Figure()
        for idx in range(1, len(comp_results)):
            tgt_sim = comp_results[idx]
            tgt_name = comp_names[idx]
            delta_data = compute_delta_telemetry(ref_sim, tgt_sim)
            fig_delta.add_trace(go.Scatter(
                x=delta_data['distance'],
                y=delta_data['delta_time'],
                mode='lines',
                name=f"Delta: {tgt_name} vs {ref_name}",
                line=dict(width=2.5)
            ))

        fig_delta.add_hline(y=0.0, line=dict(color='white', dash='dash'))
        fig_delta.update_layout(
            paper_bgcolor='#111625', plot_bgcolor='#16213e',
            font=dict(color='white'),
            height=350,
            xaxis=dict(title="Lap Distance (m)", showgrid=True, gridcolor='#2a2a4e'),
            yaxis=dict(title="Time Delta Δt (seconds)", showgrid=True, gridcolor='#2a2a4e'),
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_delta, use_container_width=True)

        # Comparison Map Overlay
        fig_comp = create_interactive_comparison(track, comp_results, comp_names)
        st.plotly_chart(fig_comp, use_container_width=True)

# ----------------- TAB 3: ANIMATED LAP REPLAYER -----------------
with tabs[2]:
    st.subheader("🎥 Real-Time Animated Lap Player & Telemetry Scrubber")
    st.caption("Scrub through the lap timeline with interactive play controls and real-time velocity shifting.")

    if st.session_state.opt_results is not None:
        data = st.session_state.opt_results
        sim = data['res']['result']
        veh_name = data['vehicle'].name
        anim_fig = create_animated_lap_player(track, sim, vehicle_name=veh_name)
        st.plotly_chart(anim_fig, use_container_width=True)
    else:
        st.info("Run an optimization in Tab 1 to generate animated lap playback data!")

# ----------------- TAB 4: STINT STRATEGY & TIRE WEAR -----------------
with tabs[3]:
    st.subheader("📊 Multi-Lap Race Stint Simulation & Degradation Curves")
    st.caption("Analyze tire degradation vs. fuel mass burn-off over a multi-lap stint.")

    stint_laps = st.slider("Race Stint Length (Laps)", 5, 30, 15)

    if st.session_state.opt_results is not None:
        if st.button("📈 SIMULATE RACE STINT DEGRADATION"):
            data = st.session_state.opt_results
            stint_out = simulate_stint(
                track, data['vehicle'],
                data['res']['offsets'],
                num_laps=stint_laps,
                use_friction_circle=use_fc
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Stint Time", f"{stint_out['total_stint_time']:.1f} s", f"{stint_out['total_stint_time']/60:.2f} min")
            c2.metric("Fastest Lap", f"{stint_out['best_lap_time']:.2f} s")
            c3.metric("Final Tire Life", f"{stint_out['final_tire_pct']:.1f} %")
            c4.metric("Total Fuel Burned", f"{stint_out['total_fuel_burned']:.1f} kg")

            laps_axis = np.arange(1, stint_laps + 1)
            
            fig_stint = go.Figure()
            fig_stint.add_trace(go.Scatter(x=laps_axis, y=stint_out['lap_times'], mode='lines+markers', name='Lap Time (s)', line=dict(color='#00f0ff', width=2.5)))
            fig_stint.add_trace(go.Scatter(x=laps_axis, y=stint_out['tire_health'], mode='lines', name='Tire Life (%)', yaxis='y2', line=dict(color='#ff007f', dash='dot')))

            fig_stint.update_layout(
                paper_bgcolor='#111625', plot_bgcolor='#16213e',
                font=dict(color='white'),
                height=420,
                xaxis=dict(title="Lap Number", dtick=1, showgrid=True, gridcolor='#2a2a4e'),
                yaxis=dict(title="Lap Time (s)", showgrid=True, gridcolor='#2a2a4e'),
                yaxis2=dict(title="Tire Life (%)", overlaying='y', side='right', range=[0, 105]),
                margin=dict(l=20, r=20, t=30, b=20)
            )
            st.plotly_chart(fig_stint, use_container_width=True)
    else:
        st.info("Run an optimization in Tab 1 first!")
