"""Sparse core LP construction and in-place HiGHS reoptimization."""

from dataclasses import dataclass
from time import perf_counter

import highspy
import numpy as np
from scipy.sparse import csr_matrix


DEFAULT_MAX_COALITIONS = (1 << 20) - 2


@dataclass(frozen=True)
class CoreLP:
    matrix: csr_matrix
    rhs: np.ndarray
    row_upper: np.ndarray
    total: float | None
    lower: np.ndarray
    upper: np.ndarray

    @property
    def players(self):
        return self.matrix.shape[1]

    def is_feasible(self, points, tolerance=1e-8):
        points = np.atleast_2d(points)
        if self.total is None:
            threshold = tolerance
            within_bounds = (points >= self.lower - threshold) & (points <= self.upper + threshold)
            result = within_bounds.all(axis=1)
        else:
            threshold = tolerance * max(1.0, abs(self.total))
            result = np.abs(points.sum(axis=1) - self.total) <= threshold
        # Bound temporary storage for large full systems.
        step = max(1, min(256, 2_000_000 // max(1, len(self.rhs))))
        for start in range(0, len(points), step):
            batch = points[start:start + step]
            activity = self.matrix @ batch.T
            within_rows = (activity >= self.rhs[:, None] - threshold) & (
                activity <= self.row_upper[:, None] + threshold
            )
            result[start:start + len(batch)] &= within_rows.all(axis=0)
        return result


def full_core_lp(game, max_coalitions=DEFAULT_MAX_COALITIONS):
    """Include one row per nonempty proper coalition and a separate efficiency row."""
    count = (1 << game.n) - 2
    if count > max_coalitions or game.n * (1 << (game.n - 1)) >= 2**31:
        raise ValueError(
            f"The full {game.n}-player LP requires {count:,} coalition rows. "
            f"The configured limit is {max_coalitions:,} and HiGHS needs 32-bit indices."
        )
    masks = np.arange(1, count + 1, dtype=np.uint64)
    bits = np.uint64(1) << np.arange(game.n, dtype=np.uint64)
    incidence = (masks[:, None] & bits) != 0
    rhs = np.asarray(game.worths(masks, incidence), dtype=float)
    indices = 1 << np.arange(game.n, dtype=np.int64)
    # Singleton and complement rows imply these bounds. Keep the rows in the LP.
    lower = rhs[indices - 1]
    upper = game.total - rhs[count - indices]
    row_upper = np.full(count, highspy.kHighsInf)
    if game.name == "assignment" and game.n > 2:
        # Matched diagonal pairs sum to v(N), so each of those rows is tight.
        buyer, seller = np.split(indices, 2)
        matched = buyer + seller - 1
        row_upper[matched] = rhs[matched]
    return CoreLP(csr_matrix(incidence, dtype=float), rhs, row_upper, game.total, lower, upper)


def require_ok(status, action):
    if status != highspy.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS could not {action}: {status}")


def load_highs(matrix, row_lower, row_upper, col_lower, col_upper, *,
               presolve=True):
    """Load a row-oriented sparse LP with zero initial costs."""
    matrix = csr_matrix(matrix, dtype=float, copy=True)
    matrix.data[np.abs(matrix.data) <= 1e-12] = 0.0
    matrix.eliminate_zeros()
    rows, cols = matrix.shape
    model = highspy.HighsLp()
    model.num_col_, model.num_row_ = cols, rows
    model.col_cost_ = np.zeros(cols)
    model.col_lower_, model.col_upper_ = col_lower, col_upper
    model.row_lower_, model.row_upper_ = row_lower, row_upper
    model.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    model.a_matrix_.num_col_, model.a_matrix_.num_row_ = cols, rows
    model.a_matrix_.start_ = matrix.indptr
    model.a_matrix_.index_ = matrix.indices
    model.a_matrix_.value_ = matrix.data
    solver = highspy.Highs()
    options = {
        "output_flag": False, "threads": 1, "solver": "simplex",
        "simplex_strategy": 4, "presolve": "on" if presolve else "off",
        "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9,
        "small_matrix_value": 1e-12,
    }
    for key, value in options.items():
        require_ok(solver.setOptionValue(key, value), f"set {key}")
    require_ok(solver.passModel(model), "load the model")
    return solver


class EmptyCoreError(ValueError):
    """The coalitional constraints and efficiency have no common solution."""


class SolveTimeLimit(TimeoutError):
    """HiGHS could not complete the solve within the generation cap."""


class PersistentCoreSolver:
    """Minimize successive objectives with one model and its incumbent basis."""

    def __init__(self, system):
        self.system = system
        n = system.players
        matrix, row_lower, row_upper = system.matrix, system.rhs, system.row_upper
        if system.total is not None:
            from scipy.sparse import vstack

            matrix = vstack([matrix, csr_matrix(np.ones((1, n)))], format="csr")
            row_lower = np.r_[row_lower, system.total]
            row_upper = np.r_[row_upper, system.total]
        self.highs = load_highs(matrix, row_lower, row_upper, system.lower, system.upper)
        require_ok(self.highs.setOptionValue("simplex_iteration_limit", 1500),
                   "set the reoptimization iteration limit")
        self.columns = np.arange(n, dtype=np.int32)

    def _run(self, deadline):
        if deadline is not None:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise SolveTimeLimit("Generation deadline reached before solving the LP.")
            require_ok(self.highs.setOptionValue("time_limit", self.highs.getRunTime() + remaining),
                       "set the generation time limit")
        status = self.highs.run()
        model_status = self.highs.getModelStatus()
        if model_status == highspy.HighsModelStatus.kTimeLimit:
            raise SolveTimeLimit("Generation deadline reached during the LP solve.")
        return status, model_status

    def solve(self, direction, *, deadline=None):
        direction = np.asarray(direction, dtype=float)
        if direction.shape != self.columns.shape or not np.isfinite(direction).all():
            raise ValueError("The objective must contain one finite coefficient per player.")
        require_ok(self.highs.changeColsCost(len(self.columns), self.columns, direction),
                   "change objective costs")
        try:
            status, model_status = self._run(deadline)
            retry_statuses = {highspy.HighsModelStatus.kIterationLimit, highspy.HighsModelStatus.kUnknown,
                              highspy.HighsModelStatus.kSolveError}
            if model_status in retry_statuses:
                status, model_status = self._recover(deadline, retry_statuses)
        finally:
            if deadline is not None:
                require_ok(self.highs.setOptionValue("time_limit", highspy.kHighsInf),
                           "restore the solver time limit")
        if model_status == highspy.HighsModelStatus.kInfeasible:
            raise EmptyCoreError("The game has an empty core.")
        if model_status != highspy.HighsModelStatus.kOptimal or status == highspy.HighsStatus.kError:
            raise RuntimeError(
                f"HiGHS returned {self.highs.modelStatusToString(model_status)} ({status})."
            )
        point = np.asarray(self.highs.getSolution().col_value)
        if status == highspy.HighsStatus.kWarning and not self.system.is_feasible(point)[0]:
            raise RuntimeError("HiGHS reported an infeasible allocation after reoptimization.")
        return point

    def _recover(self, deadline, retry_statuses):
        # The full model stays loaded. Fall back to dual simplex on degeneracy
        # and rebuild the basis with IPM and crossover if that also stalls.
        highs = self.highs
        try:
            require_ok(highs.setOptionValue("simplex_strategy", 1), "select dual simplex")
            require_ok(highs.setOptionValue("simplex_iteration_limit", 3000), "set the dual limit")
            status, model_status = self._run(deadline)
            if model_status in retry_statuses:
                require_ok(highs.setBasis(), "reset the unusable basis")
                require_ok(highs.setOptionValue("solver", "ipm"), "select IPM with crossover")
                status, model_status = self._run(deadline)
            return status, model_status
        finally:
            require_ok(highs.setOptionValue("solver", "simplex"), "restore simplex")
            require_ok(highs.setOptionValue("simplex_strategy", 4), "restore primal simplex")
            require_ok(highs.setOptionValue("simplex_iteration_limit", 1500), "restore the primal limit")
