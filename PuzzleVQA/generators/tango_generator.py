"""
Tango generator (the LinkedIn daily puzzle; the Binairo/Takuzu family).

Rules, all enforced here by construction:
  1. every cell holds a sun or a moon
  2. each row and each column holds exactly n/2 of each
  3. no three identical symbols orthogonally in a row
  4. an "=" sign between two adjacent cells means they match; "x" means they differ

Why this puzzle is in the set. Every other task's annotated objects sit in a cell
or in a region, so their referent is a single location. Tango's "=" and "x" signs
sit on the EDGE BETWEEN two cells, so their referent is a *pair* of cells. That
is a perceptual category nothing else in the dataset has, and it supports
questions no other task can ask ("what do the two cells joined by the x sign
contain?"). It also ships with a given state by design, so unlike nonogram or
star battle it never needed a reveal mechanism bolted on -- though it uses the
same one, for consistency.

Difficulty raises n, and raises reveal_frac with it. That is not a typo: a bigger
board needs proportionally MORE revealed to stay uniquely determined, and an
instance whose visible state does not determine the answer cannot carry a
deduction question at all. At n=8 with the sparse band this task started with,
0% of boards were unique; at 0.75 it is 100%. The edge-sign count stays modest
so the signs remain a perceptual target rather than the whole solution.
"""
from __future__ import annotations
import random
from typing import Dict, List, Optional, Tuple

from generators import reveal

MOON, SUN = 0, 1
SYMBOL = {MOON: "moon", SUN: "sun"}

DIFFICULTY = {
    "easy":   {"n": 4, "n_edges": 4, "reveal_frac": 0.45},
    "medium": {"n": 6, "n_edges": 6, "reveal_frac": 0.6},
    "hard":   {"n": 8, "n_edges": 8, "reveal_frac": 0.75},
}


def _solved_grid(n: int, rng: random.Random) -> Optional[List[List[int]]]:
    """
    A full valid board by randomised row-major backtracking.

    Filling in row-major order means the "no three in a row" rule only ever has
    to look backwards, and the per-line balance only ever has to check it has not
    already overshot n/2 -- both cheap enough that no forward checking is needed
    at these sizes.
    """
    half = n // 2
    grid = [[None] * n for _ in range(n)]
    row_count = [[0, 0] for _ in range(n)]
    col_count = [[0, 0] for _ in range(n)]

    def allowed(r: int, c: int, v: int) -> bool:
        if row_count[r][v] + 1 > half or col_count[c][v] + 1 > half:
            return False
        if c >= 2 and grid[r][c - 1] == v and grid[r][c - 2] == v:
            return False
        if r >= 2 and grid[r - 1][c] == v and grid[r - 2][c] == v:
            return False
        return True

    def place(i: int) -> bool:
        if i == n * n:
            return True
        r, c = divmod(i, n)
        options = [MOON, SUN]
        rng.shuffle(options)
        for v in options:
            if not allowed(r, c, v):
                continue
            grid[r][c] = v
            row_count[r][v] += 1
            col_count[c][v] += 1
            if place(i + 1):
                return True
            grid[r][c] = None
            row_count[r][v] -= 1
            col_count[c][v] -= 1
        return False

    return grid if place(0) else None


def _adjacent_pairs(n: int) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Every orthogonally adjacent cell pair, horizontal first then vertical."""
    pairs = [((r, c), (r, c + 1)) for r in range(n) for c in range(n - 1)]
    pairs += [((r, c), (r + 1, c)) for r in range(n - 1) for c in range(n)]
    return pairs


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    """
    overrides:
        n           : board size, even. Each line then holds n/2 of each symbol.
        n_edges     : how many "=" / "x" signs to place.
        reveal_frac : fraction of cells drawn as given state; 0 for none.
    """
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update({k: v for k, v in overrides.items() if k in cfg})
    n = int(cfg["n"])
    if n % 2:
        raise ValueError(f"tango needs an even board size, got n={n}")
    rng = random.Random(seed)

    grid = _solved_grid(n, rng)
    if grid is None:                      # not reachable at these sizes, but never guess
        raise ValueError(f"no valid tango board for n={n}, seed={seed}")

    # Signs are READ OFF the solution, so they are always consistent with it and
    # the board stays satisfiable no matter how many are placed.
    pairs = _adjacent_pairs(n)
    chosen = rng.sample(pairs, min(int(cfg["n_edges"]), len(pairs)))
    edges = []
    for (r0, c0), (r1, c1) in sorted(chosen):
        same = grid[r0][c0] == grid[r1][c1]
        edges.append({
            "cells": [[r0, c0], [r1, c1]],
            "kind": "eq" if same else "neq",
            "orientation": "h" if r0 == r1 else "v",
        })

    givens = reveal.reveal_grid(grid, reveal.frac_for(cfg), reveal.rng_for(seed))

    return {
        "n": n,
        "solution": grid,
        "edges": edges,
        "givens": givens,
        "reveal_frac": reveal.frac_for(cfg),
        "n_edges": len(edges),
        "difficulty": difficulty,
        "seed": seed,
    }
