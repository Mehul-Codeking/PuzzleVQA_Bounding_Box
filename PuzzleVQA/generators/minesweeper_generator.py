"""
Minesweeper generator -- static board view.

Produces a partially revealed board: mines are never shown, some safe cells
are revealed with their adjacency count, the rest stay hidden. The task is to
identify which hidden cells are mines.
"""
from __future__ import annotations
import random
from typing import Dict, List

DIFFICULTY = {
    "easy":   {"w": 6,  "h": 6,  "mine_frac": 0.12, "reveal_frac": 0.55},
    "medium": {"w": 9,  "h": 9,  "mine_frac": 0.15, "reveal_frac": 0.45},
    "hard":   {"w": 12, "h": 12, "mine_frac": 0.20, "reveal_frac": 0.35},
}

HIDDEN = -1


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update(overrides)
    w, h = cfg["w"], cfg["h"]
    rng = random.Random(seed)

    all_cells = [(r, c) for r in range(h) for c in range(w)]
    n_mines = max(1, int(w * h * cfg["mine_frac"]))
    mines = set(rng.sample(all_cells, n_mines))

    counts = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if (r, c) in mines:
                continue
            counts[r][c] = sum(1 for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                               if (dr, dc) != (0, 0) and (r + dr, c + dc) in mines)

    safe = [c for c in all_cells if c not in mines]
    rng.shuffle(safe)
    revealed = set(safe[: int(len(safe) * cfg["reveal_frac"])])

    visible = [[HIDDEN] * w for _ in range(h)]
    for (r, c) in revealed:
        visible[r][c] = counts[r][c]

    # only revealed cells with a non-zero count draw a glyph
    glyphs = sorted([[r, c, visible[r][c]] for (r, c) in revealed
                     if visible[r][c] > 0])

    return {
        "w": w, "h": h,
        "visible": visible,
        "counts": counts,
        "mines": sorted([list(m) for m in mines]),
        "glyphs": glyphs,
        "difficulty": difficulty, "seed": seed,
    }