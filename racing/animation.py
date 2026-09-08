"""
Animated lap visualizer and ghost car replayer using Plotly frames.
Generates interactive time-scrubbable and playable replays showing multiple
cars on track with real-time gauges.
"""

import numpy as np
import plotly.graph_objects as go
from racing.track import Track

DARK_LAYOUT = dict(
    paper_bgcolor='#111625',
    plot_bgcolor='#16213e',
    font=dict(color='#e0e0e0', family='Arial, sans-serif'),
)

def create_animated_lap_player(
    track: Track,
    sim_result: dict,
    vehicle_name: str = "Vehicle",
    num_animation_frames: int = 70,
    save_path: str = None
) -> go.Figure:
    """
    Generate an animated 2D circuit replayer with a Play/Pause button, scrubber slider,
    and a car icon tracking around the optimal racing line with live telemetry.
    """
    rl = sim_result['racing_line']
    speeds_kmh = sim_result['speeds'] * 3.6
    phases = sim_result['phases']
    g_lat = sim_result['telemetry']['g_lat']
    g_lon = sim_result['telemetry']['g_lon']
    N = len(rl)

    # Subsample indices for smooth browser animation playback
    frame_indices = np.linspace(0, N - 1, num_animation_frames, dtype=int)

    # Base track boundaries
    left_bnd = np.vstack([track.get_boundary('left'), track.get_boundary('left')[0]])
    right_bnd = np.vstack([track.get_boundary('right'), track.get_boundary('right')[0]])
    center_closed = np.vstack([track.centerline, track.centerline[0]])
    rl_closed = np.vstack([rl, rl[0]])

    fig = go.Figure()

    # Track outline traces
    fig.add_trace(go.Scatter(
        x=left_bnd[:, 0], y=left_bnd[:, 1],
        mode='lines', line=dict(color='rgba(255,255,255,0.25)', dash='dash', width=1),
        name='Boundary', hoverinfo='skip'
    ))
    fig.add_trace(go.Scatter(
        x=right_bnd[:, 0], y=right_bnd[:, 1],
        mode='lines', line=dict(color='rgba(255,255,255,0.25)', dash='dash', width=1),
        showlegend=False, hoverinfo='skip'
    ))
    fig.add_trace(go.Scatter(
        x=center_closed[:, 0], y=center_closed[:, 1],
        mode='lines', line=dict(color='rgba(255,255,255,0.1)', width=0.8),
        name='Centerline', hoverinfo='skip'
    ))

    # Racing line path (static backdrop)
    fig.add_trace(go.Scatter(
        x=rl_closed[:, 0], y=rl_closed[:, 1],
        mode='lines',
        line=dict(color='#00f0ff', width=2),
        name='Optimal Line',
        hoverinfo='skip'
    ))

    # Dynamic Car Marker (Starting point)
    init_x = [rl[0, 0]]
    init_y = [rl[0, 1]]
    init_speed = speeds_kmh[0]
    init_lat = g_lat[0]

    fig.add_trace(go.Scatter(
        x=init_x, y=init_y,
        mode='markers',
        marker=dict(size=14, color='#ff007f', symbol='circle', line=dict(color='white', width=2)),
        name=vehicle_name,
        hoverinfo='text',
        hovertext=f"Speed: {init_speed:.1f} km/h | Lat: {init_lat:.2f}g"
    ))

    # Generate animation frames
    frames = []
    slider_steps = []
    phase_names = {0: 'ACCEL', 1: 'BRAKE', 2: 'CORNER'}

    for step, idx in enumerate(frame_indices):
        frame_name = f"frame_{step}"
        x_pt = [rl[idx, 0]]
        y_pt = [rl[idx, 1]]
        spd = speeds_kmh[idx]
        gl = g_lat[idx]
        gn = g_lon[idx]
        ph = phase_names.get(phases[idx], 'CRUISE')

        hover_info = (
            f"<b>{vehicle_name}</b><br>"
            f"Speed: {spd:.1f} km/h<br>"
            f"Phase: {ph}<br>"
            f"Lateral: {gl:.2f}g<br>"
            f"Longitudinal: {gn:.2f}g"
        )

        frames.append(go.Frame(
            data=[
                # Traces 0, 1, 2, 3 remain static; trace 4 is the car marker
                go.Scatter(x=left_bnd[:, 0], y=left_bnd[:, 1]),
                go.Scatter(x=right_bnd[:, 0], y=right_bnd[:, 1]),
                go.Scatter(x=center_closed[:, 0], y=center_closed[:, 1]),
                go.Scatter(x=rl_closed[:, 0], y=rl_closed[:, 1]),
                go.Scatter(
                    x=x_pt, y=y_pt,
                    hovertext=hover_info,
                    marker=dict(
                        size=15,
                        color='#ff007f' if ph == 'BRAKE' else ('#39ff14' if ph == 'ACCEL' else '#ffe600')
                    )
                )
            ],
            name=frame_name
        ))

        slider_steps.append(dict(
            method='animate',
            args=[[frame_name], dict(
                mode='immediate',
                frame=dict(duration=60, redraw=True),
                transition=dict(duration=0)
            )],
            label=f"{spd:.0f} km/h"
        ))

    fig.frames = frames

    # Play/Pause Controls & Timeline Slider
    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(
            text=f"<b>Animated Lap Replay:</b> {vehicle_name} @ {track.name} (Lap: {sim_result['lap_time']:.2f}s)",
            font=dict(size=17, color='white')
        ),
        height=720,
        xaxis=dict(scaleanchor="y", scaleratio=1, showgrid=False, zeroline=False),
        yaxis=dict(showgrid=False, zeroline=False),
        updatemenus=[
            dict(
                type='buttons',
                showactive=False,
                x=0.02, y=1.08,
                xanchor='left', yanchor='top',
                buttons=[
                    dict(
                        label='▶ PLAY',
                        method='animate',
                        args=[None, dict(
                            frame=dict(duration=65, redraw=True),
                            fromcurrent=True,
                            transition=dict(duration=0),
                            mode='immediate'
                        )]
                    ),
                    dict(
                        label='⏸ PAUSE',
                        method='animate',
                        args=[[None], dict(
                            frame=dict(duration=0, redraw=False),
                            mode='immediate',
                            transition=dict(duration=0)
                        )]
                    )
                ],
                bgcolor='#1e2a4a',
                font=dict(color='white')
            )
        ],
        sliders=[dict(
            active=0,
            yanchor='top',
            xanchor='left',
            currentvalue=dict(
                font=dict(size=13, color='#00f0ff'),
                prefix="Speed: ",
                visible=True,
                xanchor='right'
            ),
            transition=dict(duration=0),
            pad=dict(b=10, t=30),
            len=0.9,
            x=0.05, y=0.0,
            steps=slider_steps,
            bgcolor='#1e2a4a',
            font=dict(color='white')
        )],
        margin=dict(l=30, r=30, t=90, b=50)
    )

    if save_path:
        fig.write_html(save_path)

    return fig
