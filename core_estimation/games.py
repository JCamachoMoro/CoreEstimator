"""The five cooperative games used in the paper. Players are zero-indexed."""

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np


PROCESSING = (3, 4, 6, 1, 3, 4, 5, 4)
WEIGHTS = (1, 2, 4, 2, 5, 2, 1, 4)
VISITS = ((0, 3, 5, 7, 9), (1, 4, 5, 8), (0, 1, 2, 7, 8, 9),
          (2, 3, 6, 10), (0, 4, 6, 8))
MODEL_SIZES = {
    "savings": (6, 8),
    "nonconvex": (10, 11, 12, 13),
    "museum": (8, 9, 10, 11),
    "bankruptcy": (6, 8, 10, 12),
    "assignment": (10, 18),
}


@dataclass(frozen=True)
class Game:
    name: str
    n: int

    def __post_init__(self):
        if self.name not in MODEL_SIZES or self.n < 2:
            raise ValueError("Choose a supported game family and at least two players.")
        if self.name == "savings" and self.n > len(PROCESSING):
            raise ValueError("The savings model specifies up to eight players.")
        if self.name == "museum" and not 3 <= self.n <= 11:
            raise ValueError("The museum model requires between 3 and 11 players.")
        if self.name == "nonconvex" and self.n < 5:
            raise ValueError("The non-convex model requires at least five players.")
        if self.name == "assignment" and self.n % 2:
            raise ValueError("The assignment model requires two equally sized sides.")

    @cached_property
    def visits(self):
        return tuple(tuple(i for i in visit if i < self.n) for visit in VISITS)

    @cached_property
    def savings_terms(self):
        # Each connected interval contributes the saving of its two endpoints.
        return tuple((((1 << (j - i + 1)) - 1) << i,
                      abs(WEIGHTS[j] * PROCESSING[i] - WEIGHTS[i] * PROCESSING[j]))
                     for i, j in combinations(range(self.n), 2))

    @property
    def claims(self):
        return 2 * np.arange(1, self.n + 1)

    @property
    def estate(self):
        return 2 * (self.n * (self.n + 1) // 4) + 1

    @property
    def grid(self):
        return 2 * self.n * (self.n - 2) if self.name == "nonconvex" else 1

    @property
    def dimension(self):
        return self.n // 2 if self.name == "assignment" else self.n - 1

    @cached_property
    def total(self):
        return float(self.worths(np.array([(1 << self.n) - 1], dtype=np.uint64))[0])

    def worth(self, coalition):
        """Return the worth of an iterable of distinct player indices."""
        mask = 0
        for player in coalition:
            if not 0 <= player < self.n:
                raise ValueError(f"Player index out of range: {player}")
            mask |= 1 << player
        if mask == 0:
            return 0.0
        return float(self.worths(np.array([mask], dtype=np.uint64))[0])

    def worths(self, masks, membership=None):
        """Evaluate coalitions encoded as bit masks, optionally reusing incidence."""
        if self.name == "savings":
            return sum(weight * ((masks & interval) == interval)
                       for interval, weight in self.savings_terms)
        if self.name == "museum":
            visit_masks = [sum(1 << i for i in visit) for visit in self.visits]
            return sum((masks & visit) == visit for visit in visit_masks)
        if membership is None:
            membership = (masks[:, None] & (np.uint64(1) << np.arange(self.n, dtype=np.uint64))) != 0
        if self.name == "bankruptcy":
            return np.maximum(0, self.estate - self.claims.sum() + membership @ self.claims)
        if self.name == "assignment":
            buyers, sellers = np.split(membership, 2, axis=1)
            return np.minimum(buyers.sum(1), sellers.sum(1)) + (buyers & sellers).sum(1)
        size = membership.sum(1)
        return np.where(size == 1, 0, size / self.n *
                        np.where(membership[:, -1] & (size < self.n), 0.75, 1))
