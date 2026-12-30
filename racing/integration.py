"""Integrate longitudinal velocity on an adaptive mesh with a periodic boundary."""

import numpy as np
from numba import njit


@njit(cache=True)
def integrate(
    caps,
    ds,
    k,
    fc,
    drs,
    mass,
    traction,
    braking,
    lat,
    area,
    drag,
    bonus,
    exponent,
    power,
    step,
):
    # Subdivide more finely near high curvature or large changes in lateral load.
    n = len(k)
    index = np.zeros(n + 1, np.int64)
    for i in range(n):
        j = (i + 1) % n
        critical = max(k[i], k[j]) > 0.003 or abs(k[i] - k[j]) > 0.0003
        index[i + 1] = index[i] + max(
            1, int(np.ceil(ds[i] / (step if critical else 3 * step)))
        )
    count = index[-1]
    if count > 250000:
        raise ValueError("Integration mesh too large. Check track units and step size.")
    dx = np.empty(count)
    bend = np.empty(count)
    speed = np.empty(count)
    aero = 0.6125 * area / (mass * 9.81)
    resist = 0.6125 * drag / mass
    for i in range(n):
        j = (i + 1) % n
        steps = index[i + 1] - index[i]
        for m in range(steps):
            q = index[i] + m
            dx[q] = ds[i] / steps
            bend[q] = k[i] + (k[j] - k[i]) * m / steps
            # Keep true node caps; solve grip inequality at intermediate points.
            speed[q] = caps[i]
            if m:
                lo = min(caps[i], caps[j])
                hi = max(caps[i], caps[j])
                for _ in range(16):
                    mid = (lo + hi) / 2
                    if mid * mid * bend[q] <= lat * (1 + aero * mid * mid) ** exponent:
                        lo = mid
                    else:
                        hi = mid
                speed[q] = lo
    for iteration in range(20):
        change = 0.0
        for forward in (True, False):
            for m in range(count):
                i = m if forward else count - 1 - m
                j = (i + 1) % count if forward else (i - 1) % count
                edge = i if forward else j
                v = speed[i]
                # Evaluate demand at the midpoint of each short interval to
                # release longitudinal grip progressively after a tight apex.
                load = (1 + aero * v * v) ** exponent
                ratio = min(1.0, (bend[i] + bend[j]) * 0.5 * v * v / (lat * load))
                reserve = np.sqrt(max(0.0, 1.0 - ratio * ratio)) if fc else 1.0
                air = resist * v * v
                if forward:
                    if drs and max(bend[i], bend[j]) < 0.001 and v > 45:
                        air *= 1.0 - bonus
                    thrust = min(traction * load**0.65 * reserve, power / (mass * v))
                    acc = thrust - air
                else:
                    # Braking setting is peak grip at 80 m/s. Downforce fades at low speed.
                    acc = (
                        braking
                        * min(1.0, load / (1 + aero * 6400.0) ** exponent)
                        * reserve
                        + air
                    )
                limit = np.sqrt(max(1.0, v * v + 2 * acc * dx[edge]))
                if limit < speed[j]:
                    change = max(change, speed[j] - limit)
                    speed[j] = limit
        if change < 1e-6:
            break
    return speed[index[:-1]]
