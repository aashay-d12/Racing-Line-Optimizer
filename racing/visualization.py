import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors

# Configure default dark theme settings for module
plt.rcParams.update({
    'figure.facecolor': '#1a1a2e',
    'axes.facecolor': '#16213e',
    'axes.edgecolor': 'white',
    'axes.labelcolor': 'white',
    'text.color': 'white',
    'xtick.color': 'white',
    'ytick.color': 'white',
    'grid.color': '#2a2a4e',
    'grid.alpha': 0.5
})

def plot_track_with_racing_line(track, sim_result, title=None, save_path=None):
    """
    Visualizes the track layout with the optimal racing line colored by speed.
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot track boundaries
    left_boundary = track.get_boundary('left')
    right_boundary = track.get_boundary('right')
    
    # Close the loops for plotting
    left_bnd = np.vstack([left_boundary, left_boundary[0]])
    right_bnd = np.vstack([right_boundary, right_boundary[0]])
    center = np.vstack([track.centerline, track.centerline[0]])
    
    ax.plot(left_bnd[:, 0], left_bnd[:, 1], '--', color='gray', linewidth=1)
    ax.plot(right_bnd[:, 0], right_bnd[:, 1], '--', color='gray', linewidth=1)
    ax.plot(center[:, 0], center[:, 1], color='lightgray', linewidth=0.5, alpha=0.7)
    
    # Prepare racing line segments for coloring by speed
    racing_line = sim_result['racing_line']
    rl_closed = np.vstack([racing_line, racing_line[0]])
    
    points = rl_closed.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    
    speeds = sim_result['speeds'] * 3.6  # convert m/s to km/h
    # Append first speed to end to match closed loop segments
    speeds_closed = np.append(speeds, speeds[0])
    
    norm = plt.Normalize(speeds.min(), speeds.max())
    lc = LineCollection(segments, cmap='RdYlGn_r', norm=norm)
    lc.set_array(speeds_closed)
    lc.set_linewidth(2.5)
    
    line = ax.add_collection(lc)
    cbar = fig.colorbar(line, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Speed (km/h)', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    cbar.outline.set_edgecolor('white')
    
    ax.set_aspect('equal')
    ax.grid(False)
    
    if title is None:
        title = f"{track.name} - Lap Time: {sim_result['lap_time']:.3f}s"
    ax.set_title(title, fontsize=14, pad=15)
    
    if save_path:
        plt.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
    
    return fig, ax

def plot_speed_profile(sim_result, vehicle_name='', save_path=None):
    """
    Plots the speed versus distance profile, coloring the area by driving phase.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    distances = sim_result['cumulative_distance']
    speeds = sim_result['speeds'] * 3.6  # km/h
    phases = sim_result['phases']
    
    # Fill areas based on phases (0=accel, 1=brake, 2=corner)
    ax.fill_between(distances, 0, speeds, where=(phases == 0), facecolor='green', alpha=0.5, label='Acceleration')
    ax.fill_between(distances, 0, speeds, where=(phases == 1), facecolor='#ff4500', alpha=0.5, label='Braking')
    ax.fill_between(distances, 0, speeds, where=(phases == 2), facecolor='royalblue', alpha=0.5, label='Cornering')
    
    ax.plot(distances, speeds, color='white', linewidth=1.5)
    
    # Max speed line and annotations
    max_speed = speeds.max()
    min_speed = speeds.min()
    ax.axhline(max_speed, color='gray', linestyle='--', alpha=0.5)
    
    ax.text(distances[-1]*0.02, max_speed + 2, f"Max: {max_speed:.1f} km/h", color='white')
    ax.text(distances[-1]*0.02, min_speed + 2, f"Min: {min_speed:.1f} km/h", color='white')
    
    ax.set_xlabel('Cumulative Distance (m)')
    ax.set_ylabel('Speed (km/h)')
    
    title_suffix = f" — {vehicle_name}" if vehicle_name else ""
    ax.set_title(f"Speed Profile{title_suffix}", fontsize=14)
    
    ax.set_xlim(0, distances[-1])
    ax.set_ylim(0, max_speed * 1.1)
    
    # Deduplicate legend labels
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), facecolor='#16213e', edgecolor='white', labelcolor='white')
    
    if save_path:
        plt.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
        
    return fig, ax

def plot_curvature_profile(sim_result, save_path=None):
    """
    Plots track curvature over distance.
    """
    fig, ax = plt.subplots(figsize=(14, 4))
    
    distances = sim_result['cumulative_distance']
    curvature = sim_result['curvature']
    
    ax.plot(distances, curvature, color='magenta', linewidth=1.5)
    ax.fill_between(distances, 0, curvature, facecolor='magenta', alpha=0.3)
    
    ax.set_xlabel('Distance (m)')
    ax.set_ylabel('Curvature (1/m)')
    ax.set_title('Track Curvature Profile', fontsize=14)
    ax.set_xlim(0, distances[-1])
    
    if save_path:
        plt.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
        
    return fig, ax

def plot_comparison(track, results_list, vehicle_names, save_path=None):
    """
    Compares racing lines and speed profiles across multiple vehicles/results.
    """
    fig, (ax_track, ax_speed) = plt.subplots(2, 1, figsize=(14, 16))
    
    # Setup track plot
    left_bnd = np.vstack([track.get_boundary('left'), track.get_boundary('left')[0]])
    right_bnd = np.vstack([track.get_boundary('right'), track.get_boundary('right')[0]])
    
    ax_track.plot(left_bnd[:, 0], left_bnd[:, 1], '--', color='gray', linewidth=1)
    ax_track.plot(right_bnd[:, 0], right_bnd[:, 1], '--', color='gray', linewidth=1)
    ax_track.set_aspect('equal')
    ax_track.grid(False)
    ax_track.set_title('Racing Line Comparison', fontsize=14)
    
    ax_speed.set_title('Speed Profile Comparison', fontsize=14)
    ax_speed.set_xlabel('Distance (m)')
    ax_speed.set_ylabel('Speed (km/h)')
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results_list)))
    
    for res, name, color in zip(results_list, vehicle_names, colors):
        label = f"{name} ({res['lap_time']:.2f}s)"
        
        # Plot track line
        rl = res['racing_line']
        rl_closed = np.vstack([rl, rl[0]])
        ax_track.plot(rl_closed[:, 0], rl_closed[:, 1], label=label, color=color, linewidth=1.5)
        
        # Plot speed profile
        distances = res['cumulative_distance']
        speeds = res['speeds'] * 3.6
        ax_speed.plot(distances, speeds, label=label, color=color, linewidth=1.5)
        
    # Formatting
    ax_track.legend(facecolor='#16213e', edgecolor='white', labelcolor='white')
    ax_speed.legend(facecolor='#16213e', edgecolor='white', labelcolor='white')
    ax_speed.set_xlim(0, results_list[0]['cumulative_distance'][-1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
        
    return fig, (ax_track, ax_speed)

def show_all():
    """Shows all active matplotlib figures."""
    plt.show()
