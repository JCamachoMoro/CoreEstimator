"""Cumulative LP experiments with optional phase timings."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .lp import PersistentCoreSolver, SolveTimeLimit, full_core_lp
from .measures import direct_volume_ratio, hausdorff_bounds, point_metrics, probe_membership
from .reference import reference_core, uniform_core_probes
from .sampling import grid_key, objective, unit_direction


# Switch timing here for programmatic runs, or use --timing / --no-timing.
RECORD_TIMES = False

TIME_FIELDS = ("build_seconds", "load_seconds", "step1_seconds", "solve_seconds",
               "step2_seconds", "probe_setup_seconds", "evaluation_seconds", "total_seconds")


@dataclass(frozen=True)
class Checkpoint:
    draws: int
    points: np.ndarray
    timings: dict


def _points(keys, game):
    points = np.asarray(list(keys), dtype=float).reshape(-1, game.n)
    if game.grid != 1:
        points /= game.grid
    return points


def generate_checkpoints(game, scheme, budgets, rng, *, timing=None, seconds=None):
    """Solve one stream per replicate and retain the nested, distinct checkpoints."""
    timing = RECORD_TIMES if timing is None else timing
    clock = perf_counter if timing else lambda: 0.0
    budgets = sorted(set(budgets))
    if not budgets or budgets[0] < 1:
        raise ValueError("At least one positive draw budget is required.")
    start = clock()
    deadline = None if seconds is None else perf_counter() + seconds
    system = full_core_lp(game)
    built = clock()
    solver = PersistentCoreSolver(system)
    loaded = clock()

    keys = {}
    checkpoints = []
    solve_seconds = 0.0
    elapsed = 0.0
    previous = 0
    for budget in budgets:
        phase = clock()
        completed = previous
        for _ in range(previous, budget):
            if deadline is not None and perf_counter() >= deadline:
                break
            cost = objective(game, scheme, rng)
            solve_start = clock()
            try:
                vertex = solver.solve(cost, deadline=deadline)
            except SolveTimeLimit:
                solve_seconds += clock() - solve_start
                break
            solve_seconds += clock() - solve_start
            if deadline is not None and perf_counter() >= deadline:
                break
            keys[grid_key(vertex, game)] = None
            completed += 1
        capped = completed < budget
        if capped or budget == budgets[-1]:
            del solver, system

        points = _points(keys, game)
        elapsed += clock() - phase

        durations = dict(
            build_seconds=built - start,
            load_seconds=loaded - built,
            step1_seconds=elapsed,
            solve_seconds=solve_seconds,
            step2_seconds=0.0
        )

        checkpoints.append(
            Checkpoint(completed, points, durations if timing else {})
        )

        if capped:
            break

        previous = budget

    return checkpoints


def model_volume_policy(game, draws):
    if game.name == "assignment" and game.n == 18 and draws >= 500:
        return "probe", 8192
    if game.name == "bankruptcy" and (game.n >= 12 or (game.n == 10 and draws >= 250)):
        return "probe", 4096
    return "direct", 0


def evaluate_checkpoints(game, checkpoints, probe_rng, *, timing=None,
                         volume="paper", probe_count=None, hausdorff=True, hull_runner=None):
    """Compute geometry after generation, sharing independent probes across prefixes."""
    timing = RECORD_TIMES if timing is None else timing
    clock = perf_counter if timing else lambda: 0.0
    reference = reference_core(game)
    probes, hits, probe_setup = None, None, 0.0
    for checkpoint in checkpoints:
        started = clock()
        points = checkpoint.points
        metrics = point_metrics(points, reference)
        if metrics["recovered"] != len(points):
            raise RuntimeError(f"{game.name}: some sampled vertices do not match the reference.")
        mode, count = model_volume_policy(game, checkpoint.draws)
        if volume != "paper":
            mode = volume
        count = probe_count or count or 8192
        full = metrics["recovered"] == metrics["reference_vertices"]
        vr_lower = vr_upper = None
        status = "not requested"
        geometry_time = 0.0
        if mode == "direct":
            phase = clock()
            if hull_runner is None:
                vr_lower = direct_volume_ratio(points, reference)
                status = "complete"
                geometry_time = clock() - phase
            else:
                status, vr_lower, geometry_time = hull_runner(points, reference)
                if not timing:
                    geometry_time = 0.0
            vr_upper = vr_lower
        elif mode == "probe":
            if probes is None and not full:
                phase = clock()
                probes = uniform_core_probes(reference, count, probe_rng)
                probe_setup = clock() - phase
            if full:
                vr_lower = vr_upper = 1.0
                if probes is not None:
                    hits = np.ones(len(probes), dtype=bool)
            else:
                hits, possible = probe_membership(points, probes, reference, hits)
                vr_lower, vr_upper = hits.mean(), possible.mean()
            status = "complete"
        elif mode != "none":
            raise ValueError(f"Unknown volume mode: {mode}")

        hd_lower = hd_upper = None
        if hausdorff:
            hd_lower, hd_upper = (0.0, 0.0) if full else hausdorff_bounds(points, reference)
        vr = None if vr_lower is None else (vr_lower + vr_upper) / 2
        hd = None if hd_lower is None else (hd_lower + hd_upper) / 2
        times = dict.fromkeys(TIME_FIELDS)
        if timing:
            times.update(checkpoint.timings)
            if status == "complete" and mode == "direct":
                times["step2_seconds"] = (times["step2_seconds"] or 0.0) + geometry_time
                times["total_seconds"] = sum(times[key] for key in (
                    "build_seconds", "load_seconds", "step1_seconds", "step2_seconds",
                ))
            else:
                times["step2_seconds"] = None
            times["probe_setup_seconds"] = probe_setup if mode == "probe" else None
            times["evaluation_seconds"] = clock() - started
        yield dict(draws=checkpoint.draws, distinct=len(points), **metrics,
                   vr=vr, vr_lower=vr_lower, vr_upper=vr_upper,
                   volume_method=mode, volume_status=status, probe_count=count if mode == "probe" else None,
                   hausdorff=hd, hausdorff_lower=hd_lower, hausdorff_upper=hd_upper, **times)


def adaptive_stop(game, scheme, rng, validation_rng, *, epsilon, batch, cap,
                  alpha=0.05, delta=0.05, timing=None):
    """Initial D/R batch, then independent spherical validation batches (Section 3.4).

    The cumulative draw count includes every validation direction, even those
    in the accepting batch. Each validation direction uses two objective LPs.
    """
    from math import ceil, log, log1p

    if not (0 < epsilon < 1 and 0 < alpha < 1 and 0 < delta < 1 and batch > 0 and cap >= 2 * batch):
        raise ValueError("Invalid adaptive tolerance, confidence, or budget.")
    # Section 3.4 uses a budget K_max = r * batch. Round the requested
    # maximum down to a whole number of batches, including initial sampling.
    r = cap // batch
    effective_cap = r * batch
    # Proposition 5 is conditional on this sample-size bound. Do not enlarge
    # the validation batch: that would change the paper's algorithm.
    required_batch = ceil(log(r / delta) / -log1p(-alpha))
    timing = RECORD_TIMES if timing is None else timing
    clock = perf_counter if timing else lambda: 0.0
    start = clock()
    system = full_core_lp(game)
    built = clock()
    solver = PersistentCoreSolver(system)
    loaded = clock()
    keys = {}
    for _ in range(batch):
        keys[grid_key(solver.solve(objective(game, scheme, rng)), game)] = None
    training_draws = batch
    validation_draws = 0
    accepted = False
    # There is no additional D/R training after the initial batch. Evaluate
    # each new batch against the fixed hull before incorporating its extrema.
    for _ in range(r - 1):
        candidate = _points(keys, game)
        additions = {}
        max_gap = 0.0
        for _ in range(batch):
            direction = unit_direction(game.n, validation_rng)
            high = solver.solve(-direction)
            low = solver.solve(direction)
            width = (high - low) @ direction
            gap = (high @ direction - (candidate @ direction).max()) / width if width > 1e-12 else 0
            max_gap = max(max_gap, float(np.clip(gap, 0.0, 1.0)))
            additions[grid_key(high, game)] = None
            additions[grid_key(low, game)] = None
        keys.update(additions)
        validation_draws += batch
        accepted = max_gap <= epsilon
        if accepted:
            break
    draws = training_draws + validation_draws
    elapsed = clock() - start
    durations = {"build_seconds": built - start, "load_seconds": loaded - built,
                 "step1_seconds": elapsed - (loaded - start)}
    checkpoint = Checkpoint(draws, _points(keys, game), durations if timing else {})
    return checkpoint, dict(adaptive_protocol="paper_section_3_4",
                            accepted=accepted, max_gap=max_gap,
                            training_draws=training_draws, validation_draws=validation_draws,
                            validation_per_stage=batch, effective_cap=effective_cap,
                            required_validation_batch=required_batch,
                            confidence_target_met=batch >= required_batch,
                            lp_solves=training_draws + 2 * validation_draws,
                            stopping_seconds=elapsed if timing else None)
