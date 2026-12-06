"""
Trees & Tents generator.

Rules: every tree is paired with exactly one tent placed orthogonally
adjacent to it; no two tents touch, not even diagonally; row and column
clues give the number of tents in that line.

Construction runs the rules backwards -- place tents first (respecting
non-adjacency), then attach a tree to each -- which guarantees the instance
is satisfiable by construction.
"""
from __future__ import annotations
import random
from typing import Dict, List, Tuple

from generators import reveal

DIFFICULTY = {
    "easy":   {"n": 6,  "n_tents": 5, "reveal_frac": 0.4},
    "medium": {"n": 8,  "n_tents": 8, "reveal_frac": 0.52},
    "hard":   {"n": 10, "n_tents": 12, "reveal_frac": 0.68},
}

ORTH = ((1, 0), (-1, 0), (0, 1), (0, -1))


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update(overrides)
    n, want = cfg["n"], cfg["n_tents"]
    rng = random.Random(seed)

    occupied: set = set()          # tents + trees
    tents: List[Tuple[int, int]] = []
    trees: List[Tuple[int, int]] = []
    pairs: List[Tuple[List[int], List[int]]] = []

    cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(cells)

    for (r, c) in cells:
        if len(tents) >= want:
            break
        if (r, c) in occupied:
            continue
        # no tent may touch another tent, including diagonally
        if any((r + dr, c + dc) in set(tents)
               for dr in (-1, 0, 1) for dc in (-1, 0, 1)):
            continue
        # needs a free orthogonal neighbour for its tree
        opts = [(r + dr, c + dc) for dr, dc in ORTH
                if 0 <= r + dr < n and 0 <= c + dc < n
                and (r + dr, c + dc) not in occupied]
        if not opts:
            continue
        tree = rng.choice(opts)
        tents.append((r, c))
        trees.append(tree)
        pairs.append(([r, c], list(tree)))
        occupied.add((r, c))
        occupied.add(tree)

    row_counts = [sum(1 for (r, _) in tents if r == i) for i in range(n)]
    col_counts = [sum(1 for (_, c) in tents if c == j) for j in range(n)]

    # given state: a revealed subset of the solution tents (trees are always drawn)
    givens = [{"cell": list(c), "value": 1} for c in
              reveal.reveal_cells(tents, reveal.frac_for(cfg), reveal.rng_for(seed))]

    return {
        "n": n,
        "trees": sorted([list(t) for t in trees]),
        "solution_tents": sorted([list(t) for t in tents]),
        "pairs": pairs,
        "row_counts": row_counts,
        "col_counts": col_counts,
        "givens": givens,
        "reveal_frac": reveal.frac_for(cfg),
        "difficulty": difficulty,
        "seed": seed,
    }
