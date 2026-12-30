"""Portable offline lap player. Only numerical samples go into the script."""

from pathlib import Path
import json
import html
import numpy as np


def render(track, sim, reference, label="Flying lap", ghost="Centreline"):
    def samples(lap):
        return (
            np.column_stack(
                (
                    lap["racing_line"] * [1, -1],
                    lap["cumulative_time"],
                    lap["speeds"],
                    lap["telemetry"]["g_lat"],
                    lap["telemetry"]["g_lon"],
                    lap["segment_lengths"],
                )
            )
            .round(7)
            .tolist()
        )

    def enclosed(name):
        return any(x in name.lower() for x in ("gt", "street", "ev", "lmp", "hypercar"))

    payload = dict(
        closed=[enclosed(label), enclosed(ghost if ghost != "Centreline" else label)],
        road=np.column_stack((track.centerline * [1, -1], track.widths))
        .round(4)
        .tolist(),
        a=samples(sim),
        b=samples(reference),
        duration=sim["lap_time"],
        other=reference["lap_time"],
    )
    page = Path(__file__).with_name("player.html").read_text()
    return (
        page.replace("__DATA__", json.dumps(payload, allow_nan=False))
        .replace("__TRACK__", html.escape(track.name.replace(" Real", "")))
        .replace("__LABEL__", html.escape(label))
        .replace("__GHOST__", html.escape(ghost))
    )
