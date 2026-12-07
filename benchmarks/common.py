"""Argument and seed helpers shared by the reproduction commands."""

import argparse
from math import isfinite

import numpy as np

from core_estimation.games import MODEL_SIZES


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def positive_number(text):
    value = float(text)
    if not isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def add_run_options(parser, *, repetitions=None, first_replicate=1):
    parser.add_argument("--replicates", type=positive_int, default=repetitions)
    parser.add_argument("--first-replicate", type=positive_int, default=first_replicate)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--timing", action=argparse.BooleanOptionalAction, default=None)


def rng_for(seed, game, replicate, stream):
    return np.random.default_rng(
        np.random.SeedSequence([seed, list(MODEL_SIZES).index(game.name), game.n, replicate, stream])
    )


def validate_seed(parser, args):
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
