"""H&R comparison at common generation caps or equal draw counts."""

from dataclasses import dataclass
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .hit_and_run import HitAndRun
from .lp import PersistentCoreSolver, SolveTimeLimit, full_core_lp
from .measures import PointCloud, direct_volume_ratio, hausdorff_bounds, point_metrics, probe_membership
from .sampling import SCHEMES, grid_key, objective


METHODS = (*SCHEMES, "HR")
COMPARISON_SIZES = {"savings": 8, "nonconvex": 11, "museum": 10, "bankruptcy": 10, "assignment": 10}


@dataclass(frozen=True)
class Match:
    budget: float
    draws: int
    retained: int
    seconds: float | None


def _generate(game, method, rng, budgets, budget_type, burn_in, path, timing):
    timed_budget = budget_type == "seconds"
    clock = perf_counter if timing or timed_budget else lambda: 0.0
    start = clock()
    last = start
    draws = 0
    checkpoints = []
    budgets = sorted(set(budgets))
    largest = budgets[-1]
    pending = iter(budgets)
    target = next(pending)
    keys = {}
    walk = None
    if method == "HR":
        walk = HitAndRun(game, rng)
        for _ in range(burn_in):
            if timed_budget and clock() - start >= largest:
                break
            walk.step()
    else:
        solver = PersistentCoreSolver(full_core_lp(game))

    # A long chain is retained in a buffered disk trace. LP methods
    # retain first occurrences in insertion order.
    with path.open("wb", buffering=256 * 1024) as trace:
        for draw in count(1):
            if timed_budget and clock() - start >= largest:
                break
            if walk is not None:
                walk.step()
                point = walk.allocation()
            else:
                deadline = start + largest if timed_budget else None
                try:
                    point = solver.solve(objective(game, method, rng), deadline=deadline)
                except SolveTimeLimit:
                    break
            key = None if walk is not None else grid_key(point, game)
            if timed_budget and clock() - start >= largest:
                break
            before = draws if walk is not None else len(keys)
            if walk is not None:
                trace.write(point.tobytes())
            else:
                keys.setdefault(key, None)
            finished = clock()
            if timed_budget:
                while target is not None and finished - start > target:
                    checkpoints.append(Match(target, draws, before, last - start))
                    target = next(pending, None)
                if target is None:
                    break
            draws = draw
            last = finished
            retained = draws if walk is not None else len(keys)
            if not timed_budget and draws == target:
                checkpoints.append(Match(target, draws, retained, last - start if timing else None))
                target = next(pending, None)
                if target is None:
                    break

    while target is not None:
        retained = draws if walk is not None else len(keys)
        checkpoints.append(Match(target, draws, retained, last - start))
        target = next(pending, None)
    if walk is not None and draws:
        points = np.memmap(path, dtype=float, mode="r", shape=(draws, game.n))
    else:
        points = np.asarray(list(keys), dtype=float).reshape(-1, game.n) / game.grid
    return points, checkpoints


def _measure(points, reference, probes, measure_volume, measure_hausdorff, previous_hits, rounds):
    count_points = len(points)
    vr_lower = vr_upper = hd_lower = hd_upper = epr = None
    if count_points == 0:
        return dict(vr=0.0 if measure_volume != "none" else None,
                    vr_lower=0.0 if measure_volume != "none" else None,
                    vr_upper=0.0 if measure_volume != "none" else None, hausdorff=None,
                    hausdorff_lower=None, hausdorff_upper=None, epr=0.0), previous_hits

    cloud = PointCloud(points)
    candidates = cloud.candidates(reference)
    oracle = cloud if len(candidates) < count_points else None
    metrics = point_metrics(candidates, reference)
    epr = metrics["epr"]
    full = metrics["recovered"] == metrics["reference_vertices"]
    if measure_volume == "direct":
        vr_lower = vr_upper = direct_volume_ratio(points, reference)
    elif measure_volume == "probe":
        previous_hits, possible = probe_membership(
            candidates, probes, reference, previous_hits,
            cloud=oracle, rounds=rounds,
        )
        vr_lower, vr_upper = previous_hits.mean(), possible.mean()
    if measure_hausdorff:
        hd_lower, hd_upper = (0.0, 0.0) if full else hausdorff_bounds(candidates, reference, cloud=oracle)
    return dict(
        vr=None if vr_lower is None else (vr_lower + vr_upper) / 2,
        vr_lower=vr_lower, vr_upper=vr_upper,
        hausdorff=None if hd_lower is None else (hd_lower + hd_upper) / 2,
        hausdorff_lower=hd_lower, hausdorff_upper=hd_upper, epr=epr,
    ), previous_hits


def compare(game, method, budgets, budget_type, rng, reference, probes, *,
            timing=False, burn_in=100, volume="direct", hausdorff=True,
            rounds=8, work_dir=Path("data")):
    """Generate all prefixes before starting any geometry evaluation."""
    if method not in METHODS:
        raise ValueError(f"{method} is unavailable for {game.name}.")
    if budget_type not in {"draws", "seconds"} or not budgets or min(budgets) <= 0:
        raise ValueError("Supply positive draw budgets or positive generation caps.")
    if volume not in {"probe", "direct", "none"}:
        raise ValueError(f"Unknown volume mode: {volume}")
    work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="walk-", dir=work_dir) as scratch:
        path = Path(scratch) / "points.bin"
        cloud, checkpoints = _generate(game, method, rng, budgets, budget_type, burn_in, path, timing)
        try:
            hits = None
            for checkpoint in checkpoints:
                started = perf_counter() if timing else None
                metrics, hits = _measure(
                    cloud[:checkpoint.retained], reference, probes, volume, hausdorff, hits, rounds,
                )
                yield dict(
                    budget_type=budget_type, budget=checkpoint.budget, draws=checkpoint.draws,
                    distinct=checkpoint.retained if method != "HR" else None,
                    burn_in=burn_in if method == "HR" else 0,
                    reference_vertices=len(reference.vertices),
                    volume_method=volume, probe_count=len(probes) if volume == "probe" else None,
                    volume_status=("no points" if not checkpoint.draws else
                                   "not requested" if volume == "none" else "complete"),
                    generation_seconds=checkpoint.seconds if timing else None,
                    evaluation_seconds=perf_counter() - started if timing else None,
                    **metrics,
                )
        finally:
            # Exhaust the mapping before deleting its file on Windows.
            if isinstance(cloud, np.memmap):
                cloud._mmap.close()
