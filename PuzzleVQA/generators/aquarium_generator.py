"""
Aquarium generator.

The grid is partitioned into irregular connected regions ("aquariums").
Water obeys gravity WITHIN a region: if any cell of a region at row r holds
water, then every cell of that region in rows >= r holds water too. Row and
column clues give the number of filled cells.
"""
from __future__ import annotations
import random
from typing import Dict, List, Tuple

from generators import reveal

DIFFICULTY = {
    "easy":   {"n": 5,  "n_regions": 5, "reveal_frac": 0.35},
    "medium": {"n": 8,  "n_regions": 8, "reveal_frac": 0.25},
    "hard":   {"n": 10, "n_regions": 10, "reveal_frac": 0.18},
}


def grow_regions(n: int, n_regions: int, rng: random.Random) -> List[List[int]]:
    """Random multi-source BFS growth -> connected regions covering the grid."""
    regions = [[-1] * n for _ in range(n)]
    cells = [(r, c) for r in range(n) for c in range(n)]
    seeds = rng.sample(cells, n_regions)
    frontier: List[List[Tuple[int, int]]] = []
    for i, (r, c) in enumerate(seeds):
        regions[r][c] = i
        frontier.append([(r, c)])

    remaining = n * n - n_regions
    while remaining > 0:
        order = list(range(n_regions))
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
            # any orphans join a neighbouring region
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
    n, n_regions = cfg["n"], cfg["n_regions"]
    rng = random.Random(seed)

    regions = grow_regions(n, n_regions, rng)

    # per region pick a water level: rows >= level are filled
    rows_of: Dict[int, List[int]] = {}
    for r in range(n):
        for c in range(n):
            rows_of.setdefault(regions[r][c], []).append(r)

    water = [[0] * n for _ in range(n)]
    levels: Dict[int, int] = {}
    for rid, rws in rows_of.items():
        lo, hi = min(rws), max(rws)
        lvl = rng.randint(lo, hi + 1)   # hi + 1 == region left empty
        levels[rid] = lvl
        for r in range(n):
            for c in range(n):
                if regions[r][c] == rid and r >= lvl:
                    water[r][c] = 1

    row_counts = [sum(water[r]) for r in range(n)]
    col_counts = [sum(water[r][c] for r in range(n)) for c in range(n)]

    # Given state: water AND dry cells. Water-only reveals cannot make an aquarium
    # unique -- a region's state is the row its water starts at, and a revealed
    # water cell at row r only bounds that level from above (level <= r). Nothing
    # bounds it from below until a dry cell is shown, so a water-only board stayed
    # at 0% unique however much was revealed.
    givens = reveal.reveal_grid(water, reveal.frac_for(cfg), reveal.rng_for(seed))

    return {
        "n": n,
        "regions": regions,
        "solution": water,
        "levels": {str(k): v for k, v in sorted(levels.items())},
        "row_counts": row_counts,
        "col_counts": col_counts,
        "givens": givens,
        "reveal_frac": reveal.frac_for(cfg),
        "difficulty": difficulty,
        "seed": seed,
    }
