"""
Sudoku generator, parametric over box size (2x3 -> 6x6, 3x3 -> 9x9).

UNIQUENESS CAVEAT: cells are removed without verifying the puzzle still has a
unique solution. For benchmark use add a solution-counting solver here, or
score with a constraint checker rather than exact-grid match.
"""
from __future__ import annotations
import random
from typing import Dict, List

DIFFICULTY = {
    "easy":   {"box_rows": 3, "box_cols": 3, "clue_frac": 0.55},
    "medium": {"box_rows": 3, "box_cols": 3, "clue_frac": 0.42},
    "hard":   {"box_rows": 3, "box_cols": 3, "clue_frac": 0.30},
}


def solved_grid(box_rows: int, box_cols: int, rng: random.Random) -> List[List[int]]:
    n = box_rows * box_cols
    g = [[0] * n for _ in range(n)]

    def ok(r, c, v):
        if v in g[r] or any(g[i][c] == v for i in range(n)):
            return False
        br, bc = (r // box_rows) * box_rows, (c // box_cols) * box_cols
        return all(g[i][j] != v for i in range(br, br + box_rows)
                   for j in range(bc, bc + box_cols))

    def fill(p=0):
        if p == n * n:
            return True
        r, c = divmod(p, n)
        vals = list(range(1, n + 1))
        rng.shuffle(vals)
        for v in vals:
            if ok(r, c, v):
                g[r][c] = v
                if fill(p + 1):
                    return True
                g[r][c] = 0
        return False

    fill()
    return g


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update(overrides)
    br, bc, frac = cfg["box_rows"], cfg["box_cols"], cfg["clue_frac"]
    n = br * bc
    rng = random.Random(seed)

    sol = solved_grid(br, bc, rng)
    puzzle = [row[:] for row in sol]
    cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(cells)
    for r, c in cells[: int(n * n * (1 - frac))]:
        puzzle[r][c] = 0

    givens = sorted([[r, c, puzzle[r][c]] for r in range(n) for c in range(n)
                     if puzzle[r][c] != 0])

    return {
        "n": n, "box_rows": br, "box_cols": bc,
        "puzzle": puzzle, "solution": sol, "givens": givens,
        "difficulty": difficulty, "seed": seed,
    }