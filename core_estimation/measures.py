"""Recovery, volume, centroid and Hausdorff measures for sampled cores."""

from dataclasses import dataclass

import highspy
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree

from .lp import load_highs, require_ok


def point_metrics(points, reference):
    """EPR and RDC use the distinct sampled vertices and the true vertex barycenter."""
    if not len(points):
        return {"reference_vertices": len(reference.vertices), "recovered": 0,
                "epr": 0.0, "rdc": None}
    distances, _ = cKDTree(points).query(reference.vertices)
    recovered = int((distances <= 1e-7).sum())
    center = reference.center
    radius = np.linalg.norm(reference.vertices - center, axis=1).max()
    rdc = np.linalg.norm(points.mean(axis=0) - center) / radius if radius else 0.0
    return {"reference_vertices": len(reference.vertices), "recovered": recovered,
            "epr": recovered / len(reference.vertices), "rdc": rdc}


def projected_volume(points, dimension):
    """Compute hull volume after dropping dependent payoff coordinates."""
    if len(points) <= dimension:
        return 0.0
    x = points[:, :dimension]
    if dimension == 1:
        return float(np.ptp(x[:, 0]))
    if np.linalg.matrix_rank(x - x[0]) < dimension:
        return 0.0
    return float(ConvexHull(x).volume)


def direct_volume_ratio(points, reference):
    ratio = projected_volume(points, reference.game.dimension) / reference.volume
    if ratio > 1 + 1e-6:
        raise RuntimeError(f"Sampled volume exceeds reference volume (ratio {ratio:g}).")
    return min(1.0, ratio)


@dataclass(frozen=True)
class PointCloud:
    """An in-memory array or a memory-mapped trace of accepted allocations."""

    points: np.ndarray

    def support_points(self, directions):
        directions = np.atleast_2d(directions)
        best = np.full(len(directions), -np.inf)
        indices = np.zeros(len(directions), dtype=np.int64)
        for i in range(0, len(directions), 64):
            columns = slice(i, i + 64)
            keys = np.arange(len(directions[columns]))
            for start in range(0, len(self.points), 8192):
                block = self.points[start:start + 8192] @ directions[columns].T
                at = block.argmax(axis=0)
                values = block[at, keys]
                improved = values > best[columns]
                best[columns][improved] = values[improved]
                indices[columns][improved] = start + at[improved]
        return self.points[indices], best

    def candidates(self, reference, seed=812):
        if len(self.points) <= 12_000:
            return self.points
        rng = np.random.default_rng(seed)
        n = self.points.shape[1]
        directions = np.vstack((np.eye(n), -np.eye(n), rng.standard_normal((192, n))))
        if len(reference.vertices) <= 1500:
            directions = np.vstack((directions, reference.vertices - reference.center))
        witnesses, _ = self.support_points(directions)
        return np.unique(witnesses, axis=0)


class HullSeparation:
    """Solve bounded separation LPs against a fixed set of candidate allocations."""

    def __init__(self, points):
        d = points.shape[1]
        matrix = np.column_stack((-points, np.ones(len(points))))
        self.solver = load_highs(
            matrix, np.zeros(len(points)), np.full(len(points), highspy.kHighsInf),
            np.r_[np.full(d, -1.0), -highspy.kHighsInf],
            np.r_[np.ones(d), highspy.kHighsInf],
        )
        self.columns = np.arange(d + 1, dtype=np.int32)

    def separate(self, query):
        cost = np.r_[-query, 1.0]
        require_ok(self.solver.changeColsCost(len(cost), self.columns, cost), "set hull query")
        require_ok(self.solver.run(), "solve hull separation")
        if self.solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError("Hull separation did not return an optimum.")
        solution = np.asarray(self.solver.getSolution().col_value)
        return solution[:-1], -solution @ cost


def probe_membership(points, probes, reference, previous_hits=None, *,
                     cloud=None, rounds=8, tolerance=1e-8):
    """Return confirmed-inside and possible-inside masks for the same probes.

    A small candidate hull can certify membership. A separating direction
    checked against the complete trace can certify nonmembership.
    """
    d = reference.game.dimension
    scale = max(reference.diameter, 1e-12)
    offset = reference.center[:d]
    queries = (probes[:, :d] - offset) / scale
    lower = np.zeros(len(probes), dtype=bool) if previous_hits is None else previous_hits.copy()
    upper = np.ones(len(probes), dtype=bool)
    candidates = points
    for _ in range(rounds):
        pending = np.flatnonzero(upper & ~lower)
        if not len(pending):
            break
        reduced = (candidates[:, :d] - offset) / scale
        if cloud is None and (len(reduced) <= d or np.linalg.matrix_rank(reduced - reduced[0]) < d):
            upper[pending] = False
            break
        lp = HullSeparation(reduced)
        normal = []
        undecided = []
        for index in pending:
            direction, gap = lp.separate(queries[index])
            if gap <= tolerance:
                lower[index] = True
            elif cloud is None:
                upper[index] = False
            else:
                normal.append(direction)
                undecided.append(index)
        if not undecided:
            break
        normal = np.asarray(normal)
        direction = np.zeros((len(normal), points.shape[1]))
        direction[:, :d] = normal
        witness, support = cloud.support_points(direction)
        true_gap = (np.einsum("ij,ij->i", normal, probes[undecided, :d]) - support) / scale
        outside = true_gap > tolerance
        upper[np.asarray(undecided)[outside]] = False
        if outside.all():
            break
        candidates = np.unique(np.vstack((candidates, witness[~outside])), axis=0)
    return lower, upper


def _project(points, query, closest, tolerance, support=None):
    """Bound the distance using a convex combination and a separating plane."""
    active = [points[closest]]
    weights = np.ones(1)
    for _ in range(80):
        shifted = np.asarray(active) - query
        vector = weights @ shifted
        upper = float(np.linalg.norm(vector))
        if upper <= tolerance:
            return 0.0, upper
        direction = -vector / upper
        if support is None:
            products = (points - query) @ direction
            index = int(np.argmax(products))
            witness, gap = points[index], -products[index]
        else:
            witness, value = support(direction)
            gap = query @ direction - value
        lower = max(0.0, min(upper, gap))
        if upper - lower <= tolerance or np.any(np.all(np.asarray(active) == witness, axis=1)):
            return lower, upper
        active.append(witness)
        shifted = np.asarray(active) - query
        gram = shifted @ shifted.T
        result = minimize(
            lambda w: (0.5 * (w @ gram @ w), gram @ w),
            np.r_[weights, 0], jac=True, method="SLSQP",
            bounds=[(0.0, 1.0)] * len(active),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                         "jac": lambda w: np.ones_like(w)},
            options={"ftol": 2e-15, "maxiter": 200},
        )
        updated = np.maximum(result.x, 0)
        if not np.isfinite(updated).all() or updated.sum() <= 0:
            return lower, upper
        weights = updated / updated.sum()
    return lower, upper


def hausdorff_bounds(points, reference, *, cloud=None, tolerance=2e-7):
    """Bracket Euclidean Hausdorff distance divided by the true core diameter."""
    if reference.diameter == 0:
        return 0.0, 0.0
    diameter, center = reference.diameter, reference.center
    candidates = (points - center) / diameter
    vertices = (reference.vertices - center) / diameter
    nearest, closest = cKDTree(candidates).query(vertices)
    lower = upper = 0.0

    def support(direction):
        witness, value = cloud.support_points(direction)
        return (witness[0] - center) / diameter, (value[0] - center @ direction) / diameter

    for i in np.argsort(-nearest):
        if nearest[i] <= lower + tolerance:
            return lower, max(upper, nearest[i])
        candidate_lower, candidate_upper = _project(candidates, vertices[i], closest[i], tolerance)
        if cloud is not None and candidate_upper > lower + tolerance:
            candidate_lower, candidate_upper = _project(
                candidates, vertices[i], closest[i], tolerance, support,
            )
        lower = max(lower, candidate_lower if cloud is None or candidate_upper > lower + tolerance else 0)
        upper = max(upper, candidate_upper)
    return lower, upper
