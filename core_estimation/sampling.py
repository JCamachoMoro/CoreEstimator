"""Objective distributions and payoff-grid validation."""

import numpy as np


SCHEMES = ("D", "R")


def objective(game, scheme, rng):
    """Return one perturbed ternary (D) or uniform unit-ball (R) vector."""
    if scheme == "D":
        radius = 1 / (8 * game.grid * game.total)
        return rng.integers(-1, 2, size=game.n) + rng.uniform(-radius, radius, game.n)
    if scheme == "R":
        return unit_direction(game.n, rng) * rng.random() ** (1 / game.n)
    raise ValueError(f"Unknown objective scheme: {scheme}")


def unit_direction(dimension, rng):
    normal = rng.standard_normal(dimension)
    return normal / np.linalg.norm(normal)


def grid_key(point, game):
    """Check proximity to the theoretical grid and return an integer vertex key."""
    scaled = point * game.grid
    rounded = np.rint(scaled)
    if np.max(np.abs(scaled - rounded)) > 2e-6:
        raise RuntimeError(f"HiGHS returned a point outside the {game.name} payoff grid.")
    return tuple(rounded.astype(np.int64))
