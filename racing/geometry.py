"""Find a low-curvature path within the original surveyed cross sections."""

import numpy as np
from scipy import sparse
import osqp
from racing.track import compute_normals, get_segment_lengths


def minimum_bend(track):
    """Sequential quadratic approximation of signed curvature with box constraints.

    Each solve projects the second derivative onto the current path normal.
    A bounded quadratic solver enforces car-centre clearance. Final clipping
    guarantees feasibility at all sampled stations, including the finish seam.
    """
    p = track.centerline
    n = len(p)
    row = np.arange(n)
    delta = sparse.csr_matrix(
        (np.ones(n), (row, (row + 1) % n)), shape=(n, n)
    ) - sparse.eye(n)
    limit = np.maximum(0.0, np.minimum(0.95 * track.widths, track.widths - 1.0))
    shift = np.zeros(n)
    for iteration in range(4):
        line = p + shift[:, None] * track.normals
        normal = compute_normals(line)
        ds = np.maximum(get_segment_lengths(line), 0.1)
        step = (ds + np.roll(ds, 1)) * 0.5
        d2 = -sparse.diags(1 / step) @ delta.T @ sparse.diags(1 / ds) @ delta
        base = ((d2 @ p) * normal).sum(axis=1)
        jac = sum(
            sparse.diags(normal[:, i]) @ d2 @ sparse.diags(track.normals[:, i])
            for i in range(2)
        )
        # Penalize abrupt changes in steering over a short physical distance.
        grad = sparse.diags(1 / ds) @ delta
        curvature = np.abs(((d2 @ line) * normal).sum(axis=1))
        penalty = (
            1 + np.minimum(8, (curvature / 0.007) ** 2) if iteration else np.ones(n)
        )
        weight = sparse.diags(step * penalty) + 12**2 * grad.T @ sparse.diags(ds) @ grad
        h = (jac.T @ weight @ jac + 1e-8 * sparse.diags(step)).tocsc()
        rhs = -jac.T @ (weight @ base)
        problem = osqp.OSQP()
        problem.setup(
            P=sparse.triu(h, format="csc"),
            q=-rhs,
            A=sparse.eye(n, format="csc"),
            l=-limit,
            u=limit,
            verbose=False,
            polishing=True,
            eps_abs=1e-6,
            eps_rel=1e-6,
            max_iter=15000,
        )
        problem.warm_start(x=shift)
        result = problem.solve(raise_error=False)
        if result.info.status_val not in (1, 2):
            break
        shift = np.clip(
            result.x if not iteration else 0.5 * (shift + result.x), -limit, limit
        )
    return shift / track.widths
