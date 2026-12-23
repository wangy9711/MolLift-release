"""Projection-only comparison with fixed scale and no knowledge of target depths."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def fitted_error(xyz, plane, visible):
    """Fit proper rotations from eight low-error starts and the identity."""
    visible = np.asarray(visible, dtype=bool)
    x, y = np.asarray(xyz, dtype=float)[visible], np.asarray(plane, dtype=float)[visible]
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    if len(x) < 3 or np.linalg.matrix_rank(y) < 2:
        raise ValueError("Expected at least three non-collinear image points")
    u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    basis = u @ vt
    base = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    identity = np.eye(3)

    def cost(matrix):
        return np.mean((x @ matrix[:, :2] - y) ** 2)

    def residual(w):
        return (x @ Rotation.from_rotvec(w).as_matrix()[:, :2] - y).ravel()

    def jacobian(w):
        angle = np.linalg.norm(w)
        skew = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        if angle > 1e-5:
            a = (1 - np.cos(angle)) / angle**2
            b = (angle - np.sin(angle)) / angle**3
        else:
            a, b = 0.5 - angle**2 / 24, 1 / 6 - angle**2 / 120
        right = identity - a * skew + b * (skew @ skew)
        rotated = x @ Rotation.from_rotvec(w).as_matrix()
        return np.stack([np.cross(rotated, v)[:, :2].ravel() for v in right.T], axis=1)

    starts = sorted(base @ Rotation.create_group("O").as_matrix(), key=cost)
    best = cost(identity)
    for matrix in [*starts[:8], identity]:
        start = Rotation.from_matrix(matrix).as_rotvec()
        fit = least_squares(residual, start, jac=jacobian, method="lm", max_nfev=160,
                            ftol=1e-11, xtol=1e-11, gtol=1e-11)
        best = min(best, cost(Rotation.from_rotvec(fit.x).as_matrix()))
    return float(np.sqrt(best))


def rank_starts(starts, plane, visible):
    """Return the best finite slot (zero-based) and fitted RMSE per component."""
    ordered = ((fitted_error(x, plane, visible), i) for i, x in enumerate(starts) if np.isfinite(x).all())
    value, index = min(ordered, default=(None, None))
    return index, value
