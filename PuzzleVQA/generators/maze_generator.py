"""
Maze generator -- pure puzzle logic, zero rendering concerns.

Produces a state dict that fully determines the puzzle:
    {
      "cols", "rows",
      "cell":  [[bitmask, ...], ...]   open sides per cell (N=1,E=2,S=4,W=8)
      "start": [c, r],
      "goal":  [c, r],
      "bombs": [[c, r], ...]           sorted, obstacles to avoid
      "path":  [[c, r], ...]           BFS shortest path avoiding bombs
      "seed"
    }

Bombs are placed one at a time and only kept if a path from start to goal
still exists, so every generated maze is guaranteed solvable.
"""
from __future__ import annotations
import random
from collections import deque
from typing import Dict, List, Optional, Tuple

N, E, S, W = 1, 2, 4, 8
DXY = {N: (0, -1), E: (1, 0), S: (0, 1), W: (-1, 0)}
OPP = {N: S, S: N, E: W, W: E}

DIFFICULTY = {
    "easy":   {"cols": 8,  "rows": 6,  "n_bombs": 3},
    "medium": {"cols": 11, "rows": 8,  "n_bombs": 5},
    "hard":   {"cols": 15, "rows": 11, "n_bombs": 8},
}


def carve(cols: int, rows: int, rng: random.Random) -> List[List[int]]:
    """Recursive backtracker. cell[r][c] is a bitmask of OPEN sides."""
    cell = [[0] * cols for _ in range(rows)]
    seen = [[False] * cols for _ in range(rows)]
    stack = [(0, 0)]
    seen[0][0] = True
    while stack:
        c, r = stack[-1]
        opts = []
        for d, (dx, dy) in DXY.items():
            nc, nr = c + dx, r + dy
            if 0 <= nc < cols and 0 <= nr < rows and not seen[nr][nc]:
                opts.append((d, nc, nr))
        if not opts:
            stack.pop()
            continue
        d, nc, nr = rng.choice(opts)
        cell[r][c] |= d
        cell[nr][nc] |= OPP[d]
        seen[nr][nc] = True
        stack.append((nc, nr))
    return cell


def solve(cell, cols, rows, start, goal, blocked) -> Optional[List[Tuple[int, int]]]:
    """BFS shortest path through open walls, avoiding blocked cells."""
    q = deque([start])
    prev = {start: None}
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        c, r = cur
        for d, (dx, dy) in DXY.items():
            if not (cell[r][c] & d):
                continue
            nxt = (c + dx, r + dy)
            if nxt in blocked or nxt in prev:
                continue
            prev[nxt] = cur
            q.append(nxt)
    if goal not in prev:
        return None
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return path[::-1]


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update(overrides)
    cols, rows, n_bombs = cfg["cols"], cfg["rows"], cfg["n_bombs"]

    rng = random.Random(seed)
    cell = carve(cols, rows, rng)
    start, goal = (0, 0), (cols - 1, rows - 1)

    free = [(c, r) for r in range(rows) for c in range(cols)
            if (c, r) not in (start, goal)]
    rng.shuffle(free)

    bombs: List[Tuple[int, int]] = []
    for cand in free:
        if len(bombs) >= n_bombs:
            break
        if solve(cell, cols, rows, start, goal, set(bombs) | {cand}) is not None:
            bombs.append(cand)

    path = solve(cell, cols, rows, start, goal, set(bombs))
    return {
        "cols": cols,
        "rows": rows,
        "cell": cell,
        "start": list(start),
        "goal": list(goal),
        "bombs": sorted([list(b) for b in bombs]),   # sorted = canonical, needed for round-trip check
        "path": [list(p) for p in path] if path else None,
        "difficulty": difficulty,
        "seed": seed,
    }
