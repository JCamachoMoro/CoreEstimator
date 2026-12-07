"""Run the paper's adaptive directional validation experiments."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from core_estimation.benchmark_hr import COMPARISON_SIZES
from core_estimation.games import Game
from core_estimation.sampling import SCHEMES
from core_estimation.simulations import adaptive_stop, evaluate_checkpoints
from core_estimation.storage import DATA, write_csv

from .common import add_run_options, positive_int, positive_number, rng_for, validate_seed


def rows(args):
    for name, players in COMPARISON_SIZES.items():
        if args.game not in ("all", name):
            continue
        game = Game(name, players)
        batch = args.batch or players ** 2
        volume = "probe" if name in ("savings", "assignment") else "paper"
        for replica in range(args.first_replicate, args.first_replicate + args.replicates):
            for i, scheme in enumerate(SCHEMES):
                for epsilon in sorted(set(args.epsilon), reverse=True):
                    print(f"{name} n={players} {scheme} epsilon={epsilon:g} replicate {replica}", flush=True)
                    train = rng_for(args.seed, game, replica, 30 + i)
                    validation = rng_for(args.seed, game, replica, 32 + i)
                    probes = rng_for(args.seed, game, replica, 34)
                    checkpoint, stopping = adaptive_stop(
                        game, scheme, train, validation, epsilon=epsilon, batch=batch,
                        cap=args.cap, alpha=args.alpha, delta=args.delta, timing=args.timing,
                    )
                    quality = next(evaluate_checkpoints(
                        game, [checkpoint], probes, timing=args.timing, volume=volume,
                        probe_count=args.probes, hausdorff=False,
                    ))
                    yield dict(suite="adaptive", game=name, players=players, scheme=scheme,
                               replicate=replica, seed=args.seed, epsilon=epsilon, batch=batch,
                               cap=args.cap, alpha=args.alpha, delta=args.delta, **stopping, **quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=["all", *COMPARISON_SIZES], default="all")
    parser.add_argument("--epsilon", nargs="+", type=positive_number, default=(0.1, 0.05, 0.01))
    parser.add_argument("--alpha", type=positive_number, default=0.05,
                        help="Directional violation probability used for the confidence check")
    parser.add_argument("--delta", type=positive_number, default=0.05,
                        help="Failure probability used for the confidence check")
    parser.add_argument("--cap", type=positive_int, default=5000,
                        help="Maximum total directions, including training and validation; rounded down to a full batch")
    parser.add_argument("--batch", type=positive_int,
                        help="Directions per initial and validation batch (default: n squared)")
    parser.add_argument("--probes", type=positive_int)
    parser.add_argument("--output", type=Path, default=DATA / "adaptive_runs.csv")
    add_run_options(parser, repetitions=11)
    args = parser.parse_args()
    validate_seed(parser, args)
    if max(*args.epsilon, args.alpha, args.delta) >= 1:
        parser.error("Tolerances and probabilities must be strictly between zero and one.")
    for name, players in COMPARISON_SIZES.items():
        if args.game in ("all", name) and args.cap < 2 * (args.batch or players ** 2):
            parser.error(f"--cap must allow an initial and a validation batch for {name} ({players} players).")
    with threadpool_limits(limits=1):
        try:
            write_csv(args.output, rows(args))
        except FileExistsError:
            parser.error(f"Choose a new output path. {args.output} already exists.")


if __name__ == "__main__":
    main()
