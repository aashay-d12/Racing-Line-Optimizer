"""Historical qualifying telemetry with a local HTTP response cache."""

from pathlib import Path
import tempfile
import json
import time
import numpy as np
import pandas as pd
import requests

# OpenF1 /sessions?year=...&session_name=Qualifying in 2023, 2024, 2025 order.
SESSIONS = {
    "silverstone": (9122, 9554, 9943),
    "monza": (9153, 9586, 9908),
    "austin": (9207, 9608, 9884),
    "spa": (9135, 9570, 9935),
    "melbourne": (7783, 9484, 9689),
    "suzuka": (9169, 9492, 10002),
    "interlagos": (9304, 9627, 9865),
    "bahrain": (7768, 9468, 10010),
    "monaco": (9090, 9519, 9975),
}


def download(channel, session, driver=None, cache=None):
    params = dict(session_key=int(session))
    if driver is not None:
        params["driver_number"] = int(driver)
    path = Path(cache or Path.home() / ".cache" / "apex-openf1")
    path.mkdir(parents=True, exist_ok=True)
    file = path / (channel + "_" + "&".join(f"{k}={v}" for k, v in params.items()))
    if file.exists():
        return json.loads(file.read_bytes())
    for delay in (0, 4, 20):
        time.sleep(delay)
        response = requests.get(
            "https://api.openf1.org/v1/" + channel, params=params, timeout=60
        )
        if response.status_code != 429:
            break
    response.raise_for_status()
    records = response.json()
    if not records:
        raise ValueError("No historical records available for this selection.")
    with tempfile.NamedTemporaryFile(dir=path, delete=False) as tmp:
        tmp.write(response.content)
    Path(tmp.name).replace(file)
    return records


def load_openf1(circuit, year, driver=None, cache=None, positions=False):
    if year not in (2023, 2024, 2025):
        raise ValueError("Season unavailable")
    key = SESSIONS[circuit][year - 2023]
    laps = download("laps", key, cache=cache)
    valid = [
        l
        for l in laps
        if (l.get("lap_duration") or 0) > 50
        and l["date_start"]
        and not l.get("is_pit_out_lap")
        and (not driver or int(l["driver_number"]) == int(driver))
    ]
    if not valid:
        raise ValueError("No timed lap for this driver")
    lap = min(valid, key=lambda l: l["lap_duration"])
    number = lap["driver_number"]
    start = pd.Timestamp(lap["date_start"])
    duration = lap["lap_duration"]

    def series(channel):
        rows = pd.DataFrame(download(channel, key, number, cache))
        rows["t"] = (
            pd.to_datetime(rows.date, utc=True, format="ISO8601") - start
        ).dt.total_seconds()
        data = (
            rows.loc[rows.t.between(-2, duration + 2)]
            .sort_values("t")
            .drop_duplicates("t")
        )
        if (
            len(data) < 100
            or data.t.iloc[0] > 0.5
            or data.t.iloc[-1] < duration - 0.5
            or data.t.diff().max() > 2
        ):
            raise ValueError(f"Incomplete {channel} coverage for session {key}")
        return data

    car = series("car_data")
    t = np.r_[0, car.t[(car.t > 0) & (car.t < duration)], duration]
    speed = np.interp(t, car.t, car.speed)
    distance = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / 7.2 * np.diff(t))]
    frame = pd.DataFrame(dict(Time=t, Speed=speed, Distance=distance, LapTime=duration))
    nearest = car.set_index("t").reindex(t, method="nearest")
    for name, col in [
        ("Brake", "brake"),
        ("Throttle", "throttle"),
        ("Gear", "n_gear"),
        ("RPM", "rpm"),
        ("DRS", "drs"),
    ]:
        frame[name] = nearest[col].to_numpy()
    if positions:
        loc = series("location")
        for axis in "xyz":
            frame[axis.upper()] = np.interp(t, loc.t, loc[axis]) / 10
    frame["Driver"] = number
    frame["Session"] = key
    frame["Lap"] = lap["lap_number"]
    for i in range(1, 4):
        frame[f"S{i}"] = lap.get(f"duration_sector_{i}")
    return frame
