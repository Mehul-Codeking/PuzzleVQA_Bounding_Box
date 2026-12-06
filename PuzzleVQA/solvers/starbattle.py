"""
Star Battle solution counting (1-star variant).

One star per row, per column and per region; no two stars touch, not even
diagonally. Searching row by row makes the one-per-row rule structural, so only
column, region and adjacency have to be tracked.
"""
from __future__ import annotations
from typing import Dict, List

from solvers import Budget


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    n = state["n"]
    regions = state["regions"]
    budget = Budget(node_cap)

    # visible stars pin their row to one column
    pinned = {}
    for gv in state.get("givens", []):
        r, c = gv["cell"]
        if r in pinned and pinned[r] != c:
            return 0
        pinned[r] = c

    used_col = [False] * n
    used_reg = {}
    placed: List[int] = []
    found = 0

    def search(r: int) -> None:
        nonlocal found
        if found >= cap:
            return
        if r == n:
            found += 1
            return
        budget.tick()
        options = [pinned[r]] if r in pinned else range(n)
        for c in options:
            if used_col[c]:
                continue
            reg = regions[r][c]
            if used_reg.get(reg):
                continue
            if placed and abs(placed[-1] - c) <= 1:   # diagonal/orthogonal touch
                continue
            used_col[c] = True
            used_reg[reg] = True
            placed.append(c)
            search(r + 1)
            placed.pop()
            used_col[c] = False
            used_reg[reg] = False
            if found >= cap:
                return

    search(0)
    return found
