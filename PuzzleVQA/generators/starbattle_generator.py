"""
Star Battle generator (1-star variant).

Rules: place exactly one star in every row, every column, and every region;
no two stars touch, not even diagonally.

Construction order matters. Stars are placed FIRST as a permutation with
|perm[i] - perm[i+1]| >= 2 (which enforces both the one-per-row/column rule
and non-adjacency), then regions are grown outward from each star. Because
each region is seeded by exactly one star, the one-star-per-region rule holds
by construction and never has to be searched for.
"""
from __future__ import annotations
import random
from typing import Dict, List, Optional, Tuple

from generators import reveal

DIFFICULTY = {
    # n=5 is too small to draw 1150 distinct boards from: a 5x5 one-star grid
    # has few enough valid star/region configurations that 1000 train boards
    # collapsed to 983 distinct, 5 of which also turned up in val. n=6 gives
    # 1000/1000 distinct with no cross-split overlap.
    "easy":   {"n": 6, "reveal_frac": 0.5},
    "medium": {"n": 8, "reveal_frac": 0.65},
    "hard":   {"n": 10, "reveal_frac": 0.8},
}


def star_permutation(n: int, rng: random.Random) -> Optional[List[int]]:
    """perm[r] = column of the star in row r, with no diagonal/orthogonal touch."""
    perm: List[int] = []

    def bt() -> bool:
        r = len(perm)
        if r == n:
            return True
        cols = [c for c in range(n) if c not in perm]
        rng.shuffle(cols)
        for c in cols:
            if r > 0 and abs(perm[-1] - c) < 2:
                continue
            perm.append(c)
            if bt():
                return True
            perm.pop()
        return False

    return perm if bt() else None


def grow_regions(n: int, stars: List[Tuple[int, int]], rng: random.Random) -> List[List[int]]:
    regions = [[-1] * n for _ in range(n)]
    frontier: List[List[Tuple[int, int]]] = []
    for i, (r, c) in enumerate(stars):
        regions[r][c] = i
        frontier.append([(r, c)])

    remaining = n * n - len(stars)
    while remaining > 0:
        order = list(range(len(stars)))
        rng.shuffle(order)
        progressed = False
        for i in order:
            if remaining <= 0:
                break
            cand = []
            for (r, c) in frontier[i]:
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n and regions[nr][nc] == -1:
                        cand.append((nr, nc))
            if not cand:
                continue
            nr, nc = rng.choice(cand)
            regions[nr][nc] = i
            frontier[i].append((nr, nc))
            remaining -= 1
            progressed = True
        if not progressed:
            for r in range(n):
                for c in range(n):
                    if regions[r][c] == -1:
                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < n and 0 <= nc < n and regions[nr][nc] != -1:
                                regions[r][c] = regions[nr][nc]
                                remaining -= 1
                                break
            break
    return regions


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update(overrides)
    n = cfg["n"]

    perm = None
    attempt = 0
    while perm is None:
        perm = star_permutation(n, random.Random(seed * 1000 + attempt))
        attempt += 1

    stars = [(r, perm[r]) for r in range(n)]
    regions = grow_regions(n, stars, random.Random(seed))

    # given state: a revealed subset of the true stars
    givens = [{"cell": list(c), "value": 1} for c in
              reveal.reveal_cells(stars, reveal.frac_for(cfg), reveal.rng_for(seed))]

    return {
        "n": n,
        "stars_per_unit": 1,
        "regions": regions,
        "solution_stars": sorted([list(s) for s in stars]),
        "givens": givens,
        "reveal_frac": reveal.frac_for(cfg),
        "difficulty": difficulty,
        "seed": seed,
    }
