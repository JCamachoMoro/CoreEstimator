"""Independent reference vertices, volumes and uniform volume probes."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist


def nonconvex_vertices(n):
    m = n - 1
    a = 1 / (2 * (m - 1))
    basis = np.eye(m)
    y = np.vstack([np.zeros(m), basis / 2, np.full(m, a), a - 2 * a * basis])
    return np.column_stack([1 + y, 1 - y.sum(axis=1)]) / n


def bankruptcy_vertex_count(game):
    """Count strictly interior residuals on box edges by polynomial division."""
    target = (game.estate - 1) // 2
    full = [1] + [0] * target
    for claim in range(1, game.n + 1):
        for award in range(target, claim - 1, -1):
            full[award] += full[award - claim]
    count = 0
    for claim in range(1, game.n + 1):
        quotient = full.copy()
        for award in range(claim, target + 1):
            quotient[award] -= quotient[award - claim]
        count += sum(quotient[max(0, target - claim + 1):])
    return count


def bankruptcy_vertices(game):
    n = game.n
    claims = game.claims
    points = []
    bits = np.arange(n - 1, dtype=np.int64)
    for start in range(0, 1 << (n - 1), 32768):
        stop = min(1 << (n - 1), start + 32768)
        masks = (np.arange(start, stop)[:, None] >> bits) & 1
        for free in range(n):
            fixed = np.arange(n) != free
            awards = masks * claims[fixed]
            residual = game.estate - awards.sum(axis=1)
            keep = (residual > 0) & (residual < claims[free])
            batch = np.zeros((keep.sum(), n), dtype=float)
            batch[:, fixed] = awards[keep]
            batch[:, free] = residual[keep]
            points.append(batch)
    return np.vstack(points)


def bankruptcy_projected_volume(game):
    # Accumulate the alternating sum in exact integer arithmetic.
    shifts = {0: 1}
    for claim in map(int, game.claims):
        updated = shifts.copy()
        for total, count in shifts.items():
            if total + claim < game.estate:
                updated[total + claim] = updated.get(total + claim, 0) - count
        shifts = updated
    d = game.dimension
    return sum(count * (game.estate - total) ** d
               for total, count in shifts.items()) / factorial(d)


def assignment_vertices(n):
    m = n // 2
    corners = np.array(list(product((0, 1), repeat=m)))
    mixed = corners[1:-1]
    buyers = np.vstack([np.zeros(m), mixed, mixed + 1, np.full(m, 2)])
    return lift_assignment(buyers)


def lift_assignment(buyers):
    return np.column_stack((buyers, 2 - buyers))


def _savings_vertices(game):
    # A unanimity term pays its entire weight to the last player in its interval.
    orders = np.asarray(list(permutations(range(game.n))))
    ranks = np.argsort(orders, axis=1)
    points = np.zeros_like(ranks)
    rows = np.arange(len(orders))
    for mask, weight in game.savings_terms:
        interval = np.flatnonzero(mask & (1 << np.arange(game.n)))
        winners = interval[np.argmax(ranks[:, interval], axis=1)]
        points[rows, winners] += weight
    return np.unique(points, axis=0).astype(float)


def _museum_vertices(game):
    # Each possible last visitor's museum defines precedence edges.
    # A common order exists precisely when their union is acyclic.
    vertices = set()
    for last in product(*game.visits):
        predecessors = np.zeros(game.n, dtype=int)
        for visit, winner in zip(game.visits, last):
            for museum in visit:
                if museum != winner:
                    predecessors[winner] |= 1 << museum
        placed = 0
        for _ in range(game.n):
            for museum, before in enumerate(predecessors):
                if not (placed & (1 << museum)) and not (before & ~placed):
                    placed |= 1 << museum
        if placed.bit_count() == game.n:
            vertices.add(tuple(np.bincount(last, minlength=game.n)))
    return np.asarray(sorted(vertices), dtype=float)


def _museum_volume(game):
    """Mixed volume of the sum of coordinate simplices in projected coordinates."""
    unions = []
    for size in range(1, len(game.visits) + 1):
        for indices in combinations(range(len(game.visits)), size):
            size_union = len(set().union(*(game.visits[i] for i in indices)))
            unions.append((indices, size_union - 1))
    dimension = game.dimension
    limits = [len(visit) for visit in game.visits]
    return sum(1 / prod(map(factorial, counts))
               for counts in product(*(range(limit) for limit in limits))
               if sum(counts) == dimension
               and all(sum(counts[i] for i in indices) <= limit for indices, limit in unions))


@dataclass(frozen=True)
class Reference:
    game: object
    vertices: np.ndarray
    volume: float
    diameter: float

    @property
    def center(self):
        return self.vertices.mean(axis=0)


@lru_cache(maxsize=16)
def reference_core(game):
    """Generate the reference from game parameters, with no external input files."""
    if game.name == "nonconvex":
        vertices = nonconvex_vertices(game.n)
        volume = (2 * game.n) ** (-game.dimension) / factorial(game.dimension)
        volume *= 1 + game.n / (game.n - 2)
    elif game.name == "museum":
        vertices, volume = _museum_vertices(game), _museum_volume(game)
    elif game.name == "bankruptcy":
        if game.n > 20:
            raise ValueError("Use the counting formula for large bankruptcy instances.")
        vertices, volume = bankruptcy_vertices(game), bankruptcy_projected_volume(game)
        assert len(vertices) == bankruptcy_vertex_count(game)
    elif game.name == "assignment":
        vertices, volume = assignment_vertices(game.n), game.dimension + 1
    else:
        vertices = _savings_vertices(game)
        volume = ConvexHull(vertices[:, :game.dimension]).volume
    if game.name == "bankruptcy" and game.n >= 4:
        half_claims = int(game.claims.sum()) // 2
        diameter = np.sqrt(game.claims @ game.claims - (4 if half_claims % 2 else 10))
    else:
        diameter = float(pdist(vertices).max())
    return Reference(game, vertices, float(volume), float(diameter))


def _nonconvex_probes(game, count, rng):
    m = game.n - 1
    vertices = nonconvex_vertices(game.n)
    base = np.arange(1, m + 1)
    pieces = [np.r_[0, base], np.r_[m + 1, base]]
    for i in range(m):
        pieces.append(np.r_[m + 2 + i, base[base != i + 1], 0])
    weights = np.r_[m - 1, np.ones(game.n)]
    selected = rng.choice(len(pieces), size=count, p=weights / weights.sum())
    corners = vertices[np.asarray(pieces)[selected]]
    barycentric = rng.dirichlet(np.ones(game.n), size=count)
    return np.einsum("ij,ijk->ik", barycentric, corners)


def uniform_core_probes(reference, count, rng):
    """Independent uniform allocations for volume estimation."""
    game = reference.game
    if count < 1 or reference.volume <= 0:
        raise ValueError("Probes require a positive count and relative core volume.")
    if game.name == "nonconvex":
        return _nonconvex_probes(game, count, rng)
    if game.name == "assignment":
        m = game.dimension
        # Disjoint unit-volume pieces: a high cube and one region per minimum owner.
        owner = rng.integers(0, m + 1, size=count)
        minimum = rng.random(count)
        buyers = rng.random((count, m)) + np.where(owner < m, minimum, 1)[:, None]
        low = owner < m
        buyers[low, owner[low]] = minimum[low]
        return lift_assignment(buyers)

    from .hit_and_run import walk_inequalities

    matrix, rhs = walk_inequalities(game)
    if game.name == "bankruptcy":
        bottom, top = np.zeros(game.n), game.claims
    else:
        bottom, top = reference.vertices.min(axis=0), reference.vertices.max(axis=0)
    available = game.total - bottom.sum()
    box_volume = np.prod((top - bottom)[:-1])
    simplex_volume = available ** (game.n - 1) / factorial(game.n - 1)
    accepted = []
    remaining = count
    for _ in range(100_000):
        size = max(256, min(8192, remaining * 4))
        if simplex_volume < box_volume:
            allocations = bottom + available * rng.dirichlet(np.ones(game.n), size=size)
        else:
            partial = rng.uniform(bottom[:-1], top[:-1], size=(size, game.n - 1))
            allocations = np.column_stack((partial, game.total - partial.sum(axis=1)))
        valid = (allocations @ matrix.T >= rhs - 1e-12).all(axis=1)
        batch = allocations[valid][:remaining]
        accepted.append(batch)
        remaining -= len(batch)
        if remaining == 0:
            return np.vstack(accepted)
    raise RuntimeError("Reference rejection sampling exhausted its proposal limit.")
