"""
Skyscraper generator.

A Latin square of building heights 1..n (each height once per row and column).
Edge clues give how many buildings are VISIBLE looking down that row/column:
a building is visible if it is taller than everything before it.
"""
from __future__ import annotations
import random
from typing import Dict, List

from generators import reveal

DIFFICULTY = {
    # n=4 has only 576 Latin squares, so 1000 train boards collapsed to 450
    # distinct and 119 of them also appeared in val -- the exact failure
    # duplicate puzzles leak across splits. n=5 cuts that to 1; n=6 would be clean but is
    # already medium's size.
    "easy":   {"n": 5, "reveal_frac": 0.35},
    "medium": {"n": 6, "reveal_frac": 0.5},
    "hard":   {"n": 8, "reveal_frac": 0.7},
}


def visible(line: List[int]) -> int:
    best, count = 0, 0
    for v in line:
        if v > best:
            best, count = v, count + 1
    return count


def latin_square(n: int, rng: random.Random) -> List[List[int]]:
    grid = [[0] * n for _ in range(n)]

    def ok(r, c, v):
        if v in grid[r]:
            return False
        return all(grid[i][c] != v for i in range(n))

    def fill(pos=0):
        if pos == n * n:
            return True
        r, c = divmod(pos, n)
        vals = list(range(1, n + 1))
        rng.shuffle(vals)
        for v in vals:
            if ok(r, c, v):
                grid[r][c] = v
                if fill(pos + 1):
                    return True
                grid[r][c] = 0
        return False

    fill()
    return grid


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update(overrides)
    n = cfg["n"]
    rng = random.Random(seed)
    grid = latin_square(n, rng)

    top = [visible([grid[r][c] for r in range(n)]) for c in range(n)]
    bottom = [visible([grid[r][c] for r in range(n - 1, -1, -1)]) for c in range(n)]
    left = [visible(grid[r]) for r in range(n)]
    right = [visible(grid[r][::-1]) for r in range(n)]

    # given state: a revealed subset of the solved heights
    givens = reveal.reveal_grid(grid, reveal.frac_for(cfg), reveal.rng_for(seed))

    return {
        "n": n,
        "solution": grid,
        "clues": {"top": top, "bottom": bottom, "left": left, "right": right},
        "givens": givens,
        "reveal_frac": reveal.frac_for(cfg),
        "difficulty": difficulty,
        "seed": seed,
    }
