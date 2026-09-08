"""
Interactive visualization module using Plotly.
Generates standalone, interactive HTML dashboards with track maps, synchronized telemetry,
and multi-car comparisons.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from racing.track import Track

DARK_LAYOUT = dict(
    paper_bgcolor='#1a1a2e',
    plot_bgcolor='#16213e',
    font=dict(color='#e0e0e0', family='Arial, sans-serif'),
)

def create_interactive_dashboard(
    track: Track,
    sim_result: dict,
    vehicle_name: str = 'Vehicle',
    save_path: str = None
) -> go.Figure:
    """
    Generate an interactive 2-row dashboard:
    Row 1: Track 2D Map with colored racing line and hover telemetry.
    Row 2: Synchronized telemetry plots (Speed, G-Forces, Curvature vs Distance).
    """
    fig = make_subplots(
        rows=2, cols=2,
        column_widths=[0.6, 0.4],
        row_heights=[0.55, 0.45],
        specs=[
            [{"type": "xy"}, {"type": "xy"}],
            [{"colspan": 2, "type": "xy"}, None]
        ],
        subplot_titles=(
            f"Circuit Map & Optimal Racing Line: {track.name}",
            "G-Force Friction Circle (g_lat vs g_lon)",
            "Telemetry Profile: Speed & Driving Phases"
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.08
    )

    # 1. Track Boundaries
    left_bnd = track.get_boundary('left')
    right_bnd = track.get_boundary('right')
    left_closed = np.vstack([left_bnd, left_bnd[0]])
    right_closed = np.vstack([right_bnd, right_bnd[0]])
    center_closed = np.vstack([track.centerline, track.centerline[0]])

    fig.add_trace(
        go.Scatter(
            x=left_closed[:, 0], y=left_closed[:, 1],
            mode='lines',
            line=dict(color='rgba(255,255,255,0.3)', width=1, dash='dash'),
            name='Track Boundary',
            hoverinfo='skip'
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=right_closed[:, 0], y=right_closed[:, 1],
            mode='lines',
            line=dict(color='rgba(255,255,255,0.3)', width=1, dash='dash'),
            showlegend=False,
            hoverinfo='skip'
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=center_closed[:, 0], y=center_closed[:, 1],
            mode='lines',
            line=dict(color='rgba(255,255,255,0.15)', width=0.8),
            name='Centerline',
            hoverinfo='skip'
        ),
        row=1, col=1
    )

    # Racing line with telemetry hover
    rl = sim_result['racing_line']
    rl_closed = np.vstack([rl, rl[0]])
    speeds_kmh = sim_result['speeds'] * 3.6
    speeds_closed = np.append(speeds_kmh, speeds_kmh[0])
    
    phase_names = {0: 'ACCEL', 1: 'BRAKE', 2: 'CORNER'}
    phases = [phase_names.get(p, 'N/A') for p in sim_result['phases']]
    phases.append(phases[0])
    
    g_lat = sim_result['telemetry']['g_lat']
    g_lat_closed = np.append(g_lat, g_lat[0])
    g_lon = sim_result['telemetry']['g_lon']
    g_lon_closed = np.append(g_lon, g_lon[0])

    hover_text = [
        f"Point: {i}<br>Speed: {s:.1f} km/h<br>Phase: {p}<br>Lat G: {gl:.2f}g<br>Lon G: {gn:.2f}g"
        for i, (s, p, gl, gn) in enumerate(zip(speeds_closed, phases, g_lat_closed, g_lon_closed))
    ]

    fig.add_trace(
        go.Scatter(
            x=rl_closed[:, 0], y=rl_closed[:, 1],
            mode='lines+markers',
            marker=dict(
                size=4,
                color=speeds_closed,
                colorscale='Turbo',
                colorbar=dict(title="Speed (km/h)", x=0.55, len=0.45, y=0.75),
                showscale=True
            ),
            line=dict(color='white', width=2),
            text=hover_text,
            hoverinfo='text',
            name='Racing Line'
        ),
        row=1, col=1
    )

    # 2. Friction Circle (g_lat vs g_lon)
    fig.add_trace(
        go.Scatter(
            x=g_lat, y=g_lon,
            mode='markers',
            marker=dict(
                size=5,
                color=speeds_kmh,
                colorscale='Turbo',
                opacity=0.7
            ),
            name='G-G Diagram',
            hovertemplate='Lat: %{x:.2f}g<br>Lon: %{y:.2f}g<extra></extra>'
        ),
        row=1, col=2
    )

    # Reference circle boundary on G-G plot
    theta = np.linspace(0, 2*np.pi, 100)
    max_g = max(np.max(np.abs(g_lat)), np.max(np.abs(g_lon)), 1.5)
    fig.add_trace(
        go.Scatter(
            x=max_g * np.cos(theta), y=max_g * np.sin(theta),
            mode='lines',
            line=dict(color='rgba(255,255,255,0.25)', dash='dot'),
            name='Peak Friction',
            hoverinfo='skip'
        ),
        row=1, col=2
    )

    # 3. Telemetry profile along distance
    dist = sim_result['cumulative_distance']
    fig.add_trace(
        go.Scatter(
            x=dist, y=speeds_kmh,
            mode='lines',
            line=dict(color='#00f0ff', width=2.5),
            name='Speed (km/h)',
            hovertemplate='Distance: %{x:.1f}m<br>Speed: %{y:.1f} km/h<extra></extra>'
        ),
        row=2, col=1
    )

    # Max speed annotation
    max_idx = np.argmax(speeds_kmh)
    fig.add_annotation(
        x=dist[max_idx], y=speeds_kmh[max_idx],
        text=f"Max: {speeds_kmh[max_idx]:.1f} km/h",
        showarrow=True,
        arrowhead=2,
        arrowcolor='#ff007f',
        font=dict(color='#ff007f', size=11),
        row=2, col=1
    )

    # Layout styling
    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(
            text=f"<b>Racing Line Optimizer</b> | {track.name} — {vehicle_name} (Lap: {sim_result['lap_time']:.2f}s)",
            font=dict(size=18, color='#ffffff')
        ),
        height=850,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=40, r=40, t=80, b=40)
    )

    fig.update_xaxes(showgrid=True, gridcolor='#2a2a4e', zerolinecolor='#4a4a6e')
    fig.update_yaxes(showgrid=True, gridcolor='#2a2a4e', zerolinecolor='#4a4a6e')
    fig.update_xaxes(title_text="X Coordinate (m)", row=1, col=1, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(title_text="Y Coordinate (m)", row=1, col=1)
    fig.update_xaxes(title_text="Lateral Acceleration (g)", row=1, col=2)
    fig.update_yaxes(title_text="Longitudinal Acceleration (g)", row=1, col=2)
    fig.update_xaxes(title_text="Lap Distance (meters)", row=2, col=1)
    fig.update_yaxes(title_text="Speed (km/h)", row=2, col=1)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)

    return fig


def create_interactive_comparison(
    track: Track,
    results_list: list,
    vehicle_names: list,
    save_path: str = None
) -> go.Figure:
    """Generate multi-vehicle overlay comparison in Plotly."""
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.55, 0.45],
        subplot_titles=("Racing Line Overlays", "Speed Telemetry Comparison"),
        vertical_spacing=0.1
    )

    # Track outline
    left_bnd = np.vstack([track.get_boundary('left'), track.get_boundary('left')[0]])
    right_bnd = np.vstack([track.get_boundary('right'), track.get_boundary('right')[0]])
    fig.add_trace(
        go.Scatter(x=left_bnd[:, 0], y=left_bnd[:, 1], mode='lines',
                   line=dict(color='rgba(255,255,255,0.25)', dash='dash'), name='Boundaries', hoverinfo='skip'),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=right_bnd[:, 0], y=right_bnd[:, 1], mode='lines',
                   line=dict(color='rgba(255,255,255,0.25)', dash='dash'), showlegend=False, hoverinfo='skip'),
        row=1, col=1
    )

    colors = ['#00f0ff', '#ff007f', '#39ff14', '#ffe600', '#bf00ff', '#ff8000', '#0070ff', '#ffffff']

    for i, (res, name) in enumerate(zip(results_list, vehicle_names)):
        color = colors[i % len(colors)]
        rl = np.vstack([res['racing_line'], res['racing_line'][0]])
        speeds_kmh = res['speeds'] * 3.6
        label = f"{name} ({res['lap_time']:.2f}s)"

        # Track Map Line
        fig.add_trace(
            go.Scatter(
                x=rl[:, 0], y=rl[:, 1],
                mode='lines',
                line=dict(color=color, width=2.2),
                name=label
            ),
            row=1, col=1
        )

        # Speed Comparison
        fig.add_trace(
            go.Scatter(
                x=res['cumulative_distance'], y=speeds_kmh,
                mode='lines',
                line=dict(color=color, width=2),
                name=f"{name} Speed",
                showlegend=False
            ),
            row=2, col=1
        )

    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(text=f"<b>Multi-Vehicle Circuit Comparison:</b> {track.name}", font=dict(size=18, color='white')),
        height=850,
        margin=dict(l=40, r=40, t=80, b=40)
    )
    fig.update_xaxes(title_text="Track X (m)", row=1, col=1, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(title_text="Track Y (m)", row=1, col=1)
    fig.update_xaxes(title_text="Lap Distance (m)", row=2, col=1)
    fig.update_yaxes(title_text="Speed (km/h)", row=2, col=1)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)

    return fig
