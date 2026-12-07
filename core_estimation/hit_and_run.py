"""Plain hit-and-run sampling on the affine hull of the full core system."""

import highspy
import numpy as np
from scipy.linalg import null_space

from .lp import full_core_lp, load_highs, require_ok
from .sampling import unit_direction


def walk_inequalities(game):
    """Return the full nonempty-proper-coalition core inequalities."""
    system = full_core_lp(game)
    return system.matrix.toarray(), system.rhs.copy()


class HitAndRun:
    """Maintain one random-direction chain, initialized at a Chebyshev center."""

    def __init__(self, game, rng):
        self.game = game
        self.rng = rng
        n = game.n
        system = full_core_lp(game)
        matrix = system.matrix.toarray()
        rhs = system.rhs.copy()

        equality_rows = [np.ones(n)]
        equality_rhs = [game.total]
        equality_indices = np.flatnonzero(np.isfinite(system.row_upper))
        for index in equality_indices:
            equality_rows.append(matrix[index])
            equality_rhs.append(rhs[index])
        equalities = np.asarray(equality_rows)
        equality_values = np.asarray(equality_rhs)

        self.origin = np.linalg.lstsq(equalities, equality_values, rcond=None)[0]
        residual = np.max(np.abs(equalities @ self.origin - equality_values))
        if residual > 1e-9:
            raise ValueError("The full core system has incompatible affine equalities.")
        self.basis = null_space(equalities)
        if self.basis.shape[1] == 0:
            raise ValueError("The hit-and-run affine hull is zero-dimensional.")

        inequality_indices = np.ones(len(matrix), dtype=bool)
        inequality_indices[equality_indices] = False
        matrix = matrix[inequality_indices]
        rhs = rhs[inequality_indices]
        reduced = matrix @ self.basis
        shifted = rhs - matrix @ self.origin
        norm = np.linalg.norm(reduced, axis=1)
        active = norm > 1e-12
        if np.any(shifted[~active] > 1e-9):
            raise ValueError("The chord system is infeasible in the known affine hull.")
        self.rows = reduced[active].copy()
        self.rhs = shifted[active]
        d = self.basis.shape[1]
        solver = load_highs(
            np.column_stack((self.rows, -norm[active])),
            self.rhs, np.full(len(self.rhs), highspy.kHighsInf),
            np.r_[np.full(d, -highspy.kHighsInf), 0.0],
            np.full(d + 1, highspy.kHighsInf),
        )
        require_ok(solver.changeColCost(d, -1.0), "set the Chebyshev objective")
        require_ok(solver.run(), "find the Chebyshev center")
        if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise ValueError("The chord system has no bounded Chebyshev center.")
        center = np.asarray(solver.getSolution().col_value)
        if center[-1] <= 1e-10:
            raise ValueError("Hit-and-run requires a positive radius in the affine hull.")
        self.state = center[:-1]

    def step(self):
        u = unit_direction(self.basis.shape[1], self.rng)
        slope = self.rows @ u
        slack = self.rows @ self.state - self.rhs
        if slack.min() < -1e-8:
            raise RuntimeError("Hit-and-run left the core beyond numerical tolerance.")
        np.maximum(slack, 0, out=slack)
        crossing = np.abs(slope) > 1e-14
        chord = np.divide(-slack, slope, where=crossing, out=np.zeros_like(slack))
        lower = np.max(chord, where=slope > 1e-14, initial=-np.inf)
        upper = np.min(chord, where=slope < -1e-14, initial=np.inf)
        self.state += self.rng.uniform(lower, upper) * u

    def allocation(self):
        return self.origin + self.basis @ self.state
