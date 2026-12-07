"""Benchmark D/R against hit-and-run under point-generation caps."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from core_estimation import simulations
from core_estimation.benchmark_hr import COMPARISON_SIZES, METHODS, compare
from core_estimation.games import Game
from core_estimation.reference import reference_core, uniform_core_probes
from core_estimation.storage import DATA, write_csv

from .common import add_run_options, positive_int, positive_number, rng_for, validate_seed


def rows(args):
    timing = simulations.RECORD_TIMES if args.timing is None else args.timing
    for name, n in COMPARISON_SIZES.items():
        if args.game not in ("all", name):
            continue
        game = Game(name, args.players or n)
        reference = reference_core(game)
        for replica in range(args.first_replicate, args.first_replicate + args.replicates):
            probe_rng = rng_for(args.seed, game, replica, 11)
            probes = uniform_core_probes(reference, args.probes, probe_rng) if args.volume == "probe" else []
            methods = list(dict.fromkeys(args.methods))
            offset = (replica - 1) % len(methods)
            for method in methods[offset:] + methods[:offset]:
                budget_type = "draws" if args.draws else "seconds"
                if args.draws:
                    budgets = args.draws
                elif args.seconds:
                    budgets = args.seconds
                else:
                    budgets = (2, 5, 10)
                print(f"{name} n={game.n} {method} replicate {replica}", flush=True)
                sampler = rng_for(args.seed, game, replica, 20 + METHODS.index(method))
                for result in compare(
                    game, method, budgets, budget_type, sampler, reference, probes,
                    timing=timing, burn_in=args.burn_in, volume=args.volume,
                    hausdorff=args.hausdorff, rounds=args.evaluation_rounds,
                    work_dir=args.output.parent,
                ):
                    yield dict(suite="comparison", game=name, players=game.n,
                               scheme=method, replicate=replica, seed=args.seed, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=["all", *COMPARISON_SIZES], default="all")
    parser.add_argument("--players", type=positive_int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    budgets = parser.add_mutually_exclusive_group()
    budgets.add_argument("--draws", nargs="+", type=positive_int)
    budgets.add_argument("--seconds", nargs="+", type=positive_number)
    parser.add_argument("--burn-in", type=int, default=100)
    parser.add_argument("--probes", type=positive_int, default=1024)
    parser.add_argument("--evaluation-rounds", type=positive_int, default=8)
    parser.add_argument("--volume", choices=["probe", "direct", "none"], default="direct")
    parser.add_argument("--hausdorff", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, default=DATA / "comparison_runs.csv")
    add_run_options(parser, repetitions=100)
    args = parser.parse_args()
    validate_seed(parser, args)
    if args.burn_in < 0:
        parser.error("--burn-in must be nonnegative.")
    if args.game == "all" and args.players is not None:
        parser.error("--players requires one selected game.")
    with threadpool_limits(limits=1):
        try:
            write_csv(args.output, rows(args))
        except FileExistsError:
            parser.error(f"Choose a new output path. {args.output} already exists.")


if __name__ == "__main__":
    main()
