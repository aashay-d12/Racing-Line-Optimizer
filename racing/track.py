import numpy as np
from dataclasses import dataclass
from pathlib import Path
from scipy.interpolate import CubicSpline
import csv


def compute_normals(centerline: np.ndarray) -> np.ndarray:
    """
    Compute unit normals at each point of a closed curve, pointing to the left
    of the vehicle's direction of travel.
    """
    tangent = np.roll(centerline, -1, axis=0) - np.roll(centerline, 1, axis=0)
    return np.column_stack((-tangent[:, 1], tangent[:, 0])) / np.maximum(
        np.linalg.norm(tangent, axis=1)[:, None], 1e-12
    )


def get_segment_lengths(points):
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)


def get_cumulative_distance(points: np.ndarray) -> np.ndarray:
    """Compute cumulative distance array along closed-loop points, starting at 0."""
    lengths = get_segment_lengths(points)
    cum_dist = np.zeros(len(points))
    cum_dist[1:] = np.cumsum(lengths)[:-1]
    return cum_dist


@dataclass
class Track:
    name: str
    centerline: np.ndarray  # (N, 2)
    widths: np.ndarray  # (N,) half-width at each point
    normals: np.ndarray  # (N, 2) unit normals pointing left

    def __post_init__(self):
        N = self.centerline.shape[0]
        assert self.centerline.shape == (N, 2), "centerline must be shape (N, 2)"
        assert self.widths.shape == (N,), "widths must be shape (N,)"
        assert self.normals.shape == (N, 2), "normals must be shape (N, 2)"

    def get_boundary(self, side: str) -> np.ndarray:
        """Get the left or right track boundary coordinates."""
        if side == "left":
            return self.centerline + self.widths[:, None] * self.normals
        elif side == "right":
            return self.centerline - self.widths[:, None] * self.normals
        else:
            raise ValueError("side must be 'left' or 'right'")

    def get_racing_line(self, offsets: np.ndarray) -> np.ndarray:
        """
        Map normalized lateral offsets [-1, +1] to Cartesian coordinates.
        offsets = -1 (right boundary), 0 (centerline), +1 (left boundary).
        """
        return self.centerline + offsets[:, None] * self.widths[:, None] * self.normals

    @property
    def total_length(self) -> float:
        return float(np.sum(get_segment_lengths(self.centerline)))

    @staticmethod
    def generate_oval(
        straight_length=200.0, radius=50.0, width=12.0, n_points=200
    ) -> "Track":
        n_straight = n_points // 4
        n_curve = n_points // 4

        # Bottom straight
        x1 = np.linspace(0, straight_length, n_straight, endpoint=False)
        y1 = np.zeros_like(x1)

        # Right semicircle
        theta1 = np.linspace(-np.pi / 2, np.pi / 2, n_curve, endpoint=False)
        x2 = straight_length + radius * np.cos(theta1)
        y2 = radius + radius * np.sin(theta1)

        # Top straight
        x3 = np.linspace(straight_length, 0, n_straight, endpoint=False)
        y3 = np.full_like(x3, 2 * radius)

        # Left semicircle
        theta2 = np.linspace(np.pi / 2, 3 * np.pi / 2, n_curve, endpoint=False)
        x4 = radius * np.cos(theta2)
        y4 = radius + radius * np.sin(theta2)

        x = np.concatenate([x1, x2, x3, x4])
        y = np.concatenate([y1, y2, y3, y4])
        centerline = np.column_stack([x, y])

        widths = np.full(len(centerline), width / 2)
        normals = compute_normals(centerline)

        return Track("Oval", centerline, widths, normals)

    @staticmethod
    def generate_figure_eight(size=150.0, width=10.0, n_points=300) -> "Track":
        t = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        x = size * np.sin(t)
        y = size * np.sin(t) * np.cos(t)
        centerline = np.column_stack([x, y])
        widths = np.full(len(centerline), width / 2)
        normals = compute_normals(centerline)
        return Track("Figure Eight", centerline, widths, normals)

    @staticmethod
    def generate_kart_track(n_points=250) -> "Track":
        """Generates a technical outdoor karting circuit with tight hairpins and chicane."""
        t = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        x = 120 * np.cos(t) + 40 * np.cos(3 * t) - 25 * np.sin(2 * t)
        y = 70 * np.sin(t) + 30 * np.sin(3 * t) + 15 * np.cos(4 * t)
        centerline = np.column_stack([x, y])
        widths = np.full(len(centerline), 4.5)  # 9m wide track
        normals = compute_normals(centerline)
        return Track("Kart Circuit", centerline, widths, normals)

    @staticmethod
    def generate_suzuka_s(n_points=250) -> "Track":
        """Generates a circuit featuring flowing rhythm S-curves."""
        t = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        x = 450 * np.sin(t) + 120 * np.sin(3 * t)
        y = 250 * np.cos(t) + 80 * np.sin(2 * t) + 50 * np.cos(4 * t)
        centerline = np.column_stack([x, y])
        widths = np.full(len(centerline), 6.0)  # 12m wide
        normals = compute_normals(centerline)
        return Track("Suzuka S-Curves", centerline, widths, normals)

    @classmethod
    def from_csv(cls, filepath: str | Path, n_resample: int = 300) -> "Track":
        """
        Load a circuit from CSV. Supports multiple standard schemas:
        - Simple: 'x', 'y', 'width'
        - TUMFTM / Autonomous racing: 'x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'
        - Generalized coordinate / width variants
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Track file '{filepath}' does not exist.")

        raw_rows = []
        with open(filepath, "r", encoding="utf-8-sig") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                # Handle comment header like '# x_m,y_m...'
                if line_str.startswith("#"):
                    line_str = line_str.lstrip("#").strip()
                raw_rows.append(line_str)

        if not raw_rows:
            raise ValueError(f"CSV file '{filepath}' is empty.")

        header = [h.strip() for h in raw_rows[0].split(",")]
        data_rows = [r.split(",") for r in raw_rows[1:] if "," in r]

        col_map = {col.lower(): idx for idx, col in enumerate(header)}

        # Check coordinates column
        x_idx = col_map.get("x_m", col_map.get("x", None))
        y_idx = col_map.get("y_m", col_map.get("y", None))

        if x_idx is None or y_idx is None:
            # Fallback to first two columns
            x_idx, y_idx = 0, 1

        x = []
        y = []
        w_half = []

        # Check width representation
        has_tum_widths = "w_tr_right_m" in col_map or "w_tr_left_m" in col_map
        has_single_width = "width" in col_map or "w" in col_map

        for row in data_rows:
            try:
                xi = float(row[x_idx].strip())
                yi = float(row[y_idx].strip())

                if has_tum_widths:
                    w_r = (
                        float(row[col_map["w_tr_right_m"]])
                        if "w_tr_right_m" in col_map
                        else 6.0
                    )
                    w_l = (
                        float(row[col_map["w_tr_left_m"]])
                        if "w_tr_left_m" in col_map
                        else 6.0
                    )
                    w_half.append(min(w_r, w_l))
                elif has_single_width:
                    w_col = col_map.get("width", col_map.get("w"))
                    w_half.append(float(row[w_col]) / 2.0)
                elif len(row) >= 3:
                    w_half.append(float(row[2]) / 2.0)
                else:
                    w_half.append(6.0)  # Default 12m full width
                x.append(xi)
                y.append(yi)
            except (ValueError, IndexError):
                continue

        x = np.array(x)
        y = np.array(y)
        w_half = np.array(w_half)

        if len(x) < 5:
            raise ValueError(
                f"Track CSV '{filepath}' contains fewer than 5 valid coordinate rows."
            )

        raw = np.column_stack((x, y, w_half))
        if not np.isfinite(raw).all() or min(w_half) <= 0:
            raise ValueError("Non-finite track data or non-positive width")
        raw = raw[
            np.r_[True, np.linalg.norm(np.diff(raw[:, :2], axis=0), axis=1) > 1e-5]
        ]
        if np.linalg.norm(raw[-1, :2] - raw[0, :2]) < 1e-5:
            raw = raw[:-1]
        if len(raw) < 5:
            raise ValueError("Need at least five distinct track points")
        distance = np.r_[0.0, get_segment_lengths(raw[:, :2]).cumsum()]
        closed = np.vstack([raw, raw[0]])
        if n_resample is None:
            n_resample = int(np.clip(np.ceil(distance[-1] / 5.0), 300, 2000))
        stations = np.linspace(0, distance[-1], n_resample, endpoint=False)
        centerline = CubicSpline(distance, closed[:, :2], bc_type="periodic")(stations)
        widths = np.interp(stations, distance, closed[:, 2])
        normals = compute_normals(centerline)

        display_name = filepath.stem.replace("_", " ").title()
        return cls(display_name, centerline, widths, normals)
