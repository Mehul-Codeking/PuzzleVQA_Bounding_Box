"""
Tango solution counting.

Counts completions consistent with the VISIBLE state: the edge signs plus the
revealed suns and moons. The hidden remainder of the solution is never consulted.
"""
from __future__ import annotations
from typing import Dict, List, Optional

from solvers import Budget

MOON, SUN = 0, 1


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    n = state["n"]
    half = n // 2
    budget = Budget(node_cap)

    grid: List[List[Optional[int]]] = [[None] * n for _ in range(n)]
    for gv in state.get("givens", []):
        r, c = gv["cell"]
        grid[r][c] = int(gv["value"])

    # sign lookup keyed by cell, so a placement can be checked against only the
    # signs that touch it rather than the whole list
    touching = {}
    for e in state["edges"]:
        (r0, c0), (r1, c1) = e["cells"]
        same = e["kind"] == "eq"
        touching.setdefault((r0, c0), []).append(((r1, c1), same))
        touching.setdefault((r1, c1), []).append(((r0, c0), same))

    row_count = [[0, 0] for _ in range(n)]
    col_count = [[0, 0] for _ in range(n)]
    for r in range(n):
        for c in range(n):
            if grid[r][c] is not None:
                row_count[r][grid[r][c]] += 1
                col_count[c][grid[r][c]] += 1
    if any(x > half for rc in row_count + col_count for x in rc):
        return 0

    def allowed(r: int, c: int, v: int) -> bool:
        if row_count[r][v] + 1 > half or col_count[c][v] + 1 > half:
            return False
        if c >= 2 and grid[r][c - 1] == v and grid[r][c - 2] == v:
            return False
        if r >= 2 and grid[r - 1][c] == v and grid[r - 2][c] == v:
            return False
        for (r2, c2), same in touching.get((r, c), ()):
            other = grid[r2][c2]
            if other is not None and ((other == v) != same):
                return False
        return True

    found = 0

    def search(i: int) -> None:
        nonlocal found
        if found >= cap:
            return
        if i == n * n:
            found += 1
            return
        budget.tick()
        r, c = divmod(i, n)
        if grid[r][c] is not None:
            # a given still has to satisfy the rules; if it does not, this branch dies
            v = grid[r][c]
            row_count[r][v] -= 1; col_count[c][v] -= 1
            ok = allowed(r, c, v)
            row_count[r][v] += 1; col_count[c][v] += 1
            if ok:
                search(i + 1)
            return
        for v in (MOON, SUN):
            if not allowed(r, c, v):
                continue
            grid[r][c] = v
            row_count[r][v] += 1; col_count[c][v] += 1
            search(i + 1)
            grid[r][c] = None
            row_count[r][v] -= 1; col_count[c][v] -= 1
            if found >= cap:
                return

    search(0)
    return found
