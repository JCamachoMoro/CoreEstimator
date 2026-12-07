"""Run the five model tables with one persistent full LP per replicate."""

import argparse
from functools import partial
from pathlib import Path
from random import Random

from threadpoolctl import threadpool_limits

from core_estimation.games import Game, MODEL_SIZES
from core_estimation.hull_worker import bounded_volume
from core_estimation.sampling import SCHEMES
from core_estimation.simulations import evaluate_checkpoints, generate_checkpoints
from core_estimation.storage import DATA, write_csv

from .common import add_run_options, positive_int, positive_number, rng_for, validate_seed


PAPER_BUDGETS = {
    "savings": {6: (100, 250, 500), 8: (100, 250, 500)},
    "nonconvex": {10: (500, 2500, 10000), 11: (500, 2500), 12: (500, 2500),
                  13: (500, 2500, 25000)},
    "museum": {8: (100, 250, 500), 9: (100, 250, 500), 10: (100, 250, 500),
               11: (100, 250, 500)},
    "bankruptcy": {n: (100, 250, 500) for n in MODEL_SIZES["bankruptcy"]},
    "assignment": {10: (100, 250, 500), 18: (100, 250, 500)},
}


def rows(args, instances):
    """Generate all checkpoints in a shuffled pass, then evaluate their geometry."""
    hull_runner = partial(bounded_volume, seconds=args.hull_seconds) if args.hull_seconds else None
    repeats = args.replicates or 100
    jobs = []
    for game in instances:
        budgets = args.draws or PAPER_BUDGETS[game.name][game.n]
        for scheme in args.schemes:
            for replica in range(args.first_replicate, args.first_replicate + repeats):
                jobs.append((game, scheme, replica, budgets))

    Random(args.seed).shuffle(jobs)
    generated = []
    # Pass 1: only point generation and LP timings, in a reproducible shuffled order.
    for game, scheme, replica, budgets in jobs:
        print(f"Generating {game.name} n={game.n} {scheme} replicate {replica}", flush=True)
        sampler = rng_for(args.seed, game, replica, SCHEMES.index(scheme))
        checkpoints = generate_checkpoints(game, scheme, budgets, sampler, timing=args.timing)
        generated.append((game, scheme, replica, checkpoints))

    # Pass 2: independent reference geometry and accuracy measures.
    for game, scheme, replica, checkpoints in generated:
        print(f"Evaluating {game.name} n={game.n} {scheme} replicate {replica}", flush=True)
        probes = rng_for(args.seed, game, replica, 10)
        for result in evaluate_checkpoints(
            game, checkpoints, probes, timing=args.timing, volume=args.volume,
            probe_count=args.probes, hausdorff=args.hausdorff, hull_runner=hull_runner,
        ):
            yield dict(suite="models", game=game.name, players=game.n, scheme=scheme,
                       replicate=replica, seed=args.seed, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=["all", *MODEL_SIZES], default="all")
    parser.add_argument("--players", type=positive_int)
    parser.add_argument("--schemes", choices=SCHEMES, nargs="+", default=SCHEMES)
    parser.add_argument("--draws", type=positive_int, nargs="+", help="Override the paper's cumulative budgets")
    parser.add_argument("--volume", choices=["paper", "direct", "probe", "none"], default="paper")
    parser.add_argument("--probes", type=positive_int, help="Override the number of independent volume probes")
    parser.add_argument("--hausdorff", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hull-seconds", type=positive_number, default=600,
                        help="Per-call limit for direct hull volume")
    parser.add_argument("--output", type=Path, default=DATA / "model_runs.csv")
    add_run_options(parser, repetitions=100)
    args = parser.parse_args()
    validate_seed(parser, args)
    instances = [Game(name, n) for name, sizes in MODEL_SIZES.items()
                 for n in sizes if args.game in ("all", name) and args.players in (None, n)]
    if not instances:
        parser.error("No paper instance matches the selected game and player count.")
    args.schemes = list(dict.fromkeys(args.schemes))
    with threadpool_limits(limits=1):
        try:
            write_csv(args.output, rows(args, instances))
        except FileExistsError:
            parser.error(f"Choose a new output path. {args.output} already exists.")


if __name__ == "__main__":
    main()
