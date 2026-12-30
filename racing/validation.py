"""Compare a simulated lap with a reference on a common progress axis."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def load_fastf1(year, event, session, driver):
    import fastf1

    race = fastf1.get_session(int(year), event, session)
    race.load(weather=False, messages=False)
    laps = race.laps
    if driver.strip():
        laps = laps.pick_drivers(driver.upper().strip())
    lap = laps.pick_fastest()
    if lap is None or pd.isna(lap.LapTime):
        raise ValueError("No timed lap for this selection.")
    data = lap.get_car_data(interpolate_edges=True).add_distance()
    df = data[["Distance", "Speed"]].copy()
    df["Time"] = data.Time.dt.total_seconds()
    df["Brake"] = data.Brake
    df["LapTime"] = lap.LapTime.total_seconds()
    return df, f"{year} {event} {session} · {lap.Driver}"


def seconds(series):
    try:
        return pd.to_numeric(series).to_numpy(float)
    except ValueError:
        return pd.to_timedelta(series).dt.total_seconds().to_numpy()


def compare(sim, frame, shift=0.0, reverse=False):
    if not {"Distance", "Speed"} <= set(frame.columns):
        raise ValueError("The CSV needs Distance (m) and Speed (km/h).")
    x, y = (frame[k].to_numpy(float) for k in ("Distance", "Speed"))
    if (
        len(x) < 10
        or not np.isfinite([x, y]).all()
        or np.any(np.diff(x) < 0)
        or x[-1] <= x[0]
        or np.any(y < 0)
    ):
        raise ValueError(
            "Use a complete lap with finite speeds and increasing distances."
        )
    length = x[-1] - x[0]
    if abs(length / sim["total_distance"] - 1) > 0.1:
        raise ValueError(
            "Lap lengths differ by over 10%. Check circuit, layout and units."
        )
    x = (x - x[0]) / length
    lap = None
    if "LapTime" in frame:
        lap = seconds(frame.LapTime)[0]
    elif "Time" in frame:
        time = seconds(frame.Time)
        lap = time[-1] - time[0]
    if lap is not None and (not np.isfinite(lap) or lap <= 0):
        raise ValueError("Expected a positive lap time in seconds.")
    progress = np.arange(1000) / 1000
    query = ((1 - 2 * int(reverse)) * progress + shift / 100) % 1
    ref = np.interp(query, x, y)
    d = sim["cumulative_distance"] / sim["total_distance"]
    speed = np.interp(progress, d, sim["speeds"] * 3.6, period=1)
    error = speed - ref

    def braking(v):
        # Energy change per metre, with short smoothing to limit sensor noise.
        sm = sum(np.roll(v, k) for k in range(-2, 3)) / 18
        return (np.roll(sm, -1) ** 2 - sm**2) / (2 * length / 1000) < -2

    rb = braking(ref)
    if "Brake" in frame:
        mask = (
            pd.to_numeric(frame.Brake, errors="coerce").fillna(0).gt(0)
            | frame.Brake.astype(str).str.lower().eq("true")
        ).to_numpy()
        rb = np.interp(query, x, mask.astype(float)) > 0.5
    sb = braking(speed)

    def onset(mask, index):
        idx = np.flatnonzero(mask & ~np.roll(mask, 1))
        back = (index - idx) % 1000
        return (
            round(min(back) * length / 1000, 1) if len(idx) and min(back) < 70 else None
        )

    corners = []
    for i in find_peaks(-np.tile(speed, 3), distance=25, prominence=18)[0]:
        if 1000 <= i < 2000:
            i -= 1000
            corners.append(
                [
                    round(i * length / 1000),
                    round(speed[i], 1),
                    round(ref[i], 1),
                    onset(sb, i),
                    onset(rb, i),
                ]
            )
    matched = [
        abs(c[3] - c[4]) for c in corners if c[3] is not None and c[4] is not None
    ]
    return dict(
        matched_brakes=len(matched),
        brake_mae=np.mean(matched) if matched else np.nan,
        corner_mae=np.mean([abs(c[1] - c[2]) for c in corners]) if corners else np.nan,
        r2=1.0 - np.mean(error**2) / np.var(ref) if np.var(ref) > 1e-9 else np.nan,
        mae=np.mean(abs(error)),
        rmse=np.sqrt(np.mean(error**2)),
        lap_error=None if lap is None else sim["lap_time"] - lap,
        trace=pd.DataFrame(
            {"Distance (m)": progress * length, "Simulation": speed, "Reference": ref}
        ),
        corners=pd.DataFrame(
            corners,
            columns=[
                "Apex (m)",
                "Sim km/h",
                "Ref km/h",
                "Sim braking (m before)",
                "Ref braking (m before)",
            ],
        ),
    )


def reference_ghost(sim, frame):
    """Project recorded timing onto simulated path by progress, never by GPS lane."""
    x = frame.Distance.to_numpy(float)
    progress = (x - x[0]) / (x[-1] - x[0])
    target = sim["cumulative_distance"] / sim["total_distance"]
    time = seconds(frame.Time)
    lap = float(frame.LapTime.iloc[0])
    if (
        not np.all(np.isfinite(time))
        or np.any(np.diff(time) <= 0)
        or np.any(np.diff(progress) < 0)
    ):
        raise ValueError("Incomplete lap timestamps")
    speed = np.interp(target, progress, frame.Speed) / 3.6
    elapsed = lap * np.interp(target, progress, (time - time[0]) / (time[-1] - time[0]))
    if np.any(np.diff(np.r_[elapsed, lap]) <= 0):
        raise ValueError("Non-increasing replay times")
    acc = (np.roll(speed, -1) - speed) / np.diff(np.r_[elapsed, lap])
    return dict(
        lap_time=lap,
        racing_line=sim["racing_line"],
        segment_lengths=sim["segment_lengths"],
        cumulative_time=elapsed,
        speeds=speed,
        telemetry=dict(g_lat=np.zeros_like(speed), g_lon=acc / 9.81),
    )
