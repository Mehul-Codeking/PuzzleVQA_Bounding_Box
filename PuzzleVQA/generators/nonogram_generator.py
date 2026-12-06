"""
Nonogram (Picross) generator.

Random binary solution grid -> row/column run-length clues.

UNIQUENESS CAVEAT: clues derived from a random grid do not guarantee a unique
solution. For benchmark use, either add a solution-counting solver here or
accept multi-solution instances and score with a constraint checker rather
than exact grid match. Flagged, not silently ignored.
"""
from __future__ import annotations
import random
from typing import Dict, List

from generators import reveal

DIFFICULTY = {
    "easy":   {"n": 5,  "fill": 0.55, "reveal_frac": 0.3},
    "medium": {"n": 8,  "fill": 0.50, "reveal_frac": 0.38},
    "hard":   {"n": 12, "fill": 0.45, "reveal_frac": 0.5},
}


def runs(line: List[int]) -> List[int]:
    out, k = [], 0
    for v in line:
        if v:
            k += 1
        elif k:
            out.append(k)
            k = 0
    if k:
        out.append(k)
    return out or [0]


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update(overrides)
    n, fill = cfg["n"], cfg["fill"]
    rng = random.Random(seed)

    grid = [[1 if rng.random() < fill else 0 for _ in range(n)] for _ in range(n)]
    # avoid fully empty lines: they make the puzzle degenerate
    for r in range(n):
        if not any(grid[r]):
            grid[r][rng.randrange(n)] = 1
    for c in range(n):
        if not any(grid[r][c] for r in range(n)):
            grid[rng.randrange(n)][c] = 1

    row_clues = [runs(row) for row in grid]
    col_clues = [runs([grid[r][c] for r in range(n)]) for c in range(n)]

    # given state: a revealed subset of the solution, filled AND crossed-out --
    # an unmarked nonogram cell is ambiguous between "known empty" and "unknown"
    givens = reveal.reveal_grid(grid, reveal.frac_for(cfg), reveal.rng_for(seed))

    return {
        "n": n,
        "solution": grid,
        "row_clues": row_clues,
        "col_clues": col_clues,
        "givens": givens,
        "reveal_frac": reveal.frac_for(cfg),
        "difficulty": difficulty,
        "seed": seed,
    }
