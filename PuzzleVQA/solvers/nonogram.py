"""
Nonogram solution counting.

Rows are enumerated as whole candidate placements rather than cell by cell --
a row's clue constrains it so tightly that generating the handful of legal rows
up front is far cheaper than searching 2^n assignments and rejecting most. The
search then walks row by row, pruning on whether each column's prefix can still
grow into its own clue.
"""
from __future__ import annotations
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from solvers import Budget


@lru_cache(maxsize=None)
def _placements(clue: Tuple[int, ...], n: int) -> Tuple[Tuple[int, ...], ...]:
    """Every 0/1 row of width n whose filled runs are exactly `clue`."""
    if not clue:
        return ((0,) * n,)
    out: List[Tuple[int, ...]] = []

    def place(i: int, start: int, acc: List[int]) -> None:
        if i == len(clue):
            out.append(tuple(acc + [0] * (n - len(acc))))
            return
        run = clue[i]
        last = n - (sum(clue[i:]) + len(clue) - i - 1)
        for s in range(start, last + 1):
            nxt = acc + [0] * (s - len(acc)) + [1] * run
            if i < len(clue) - 1:
                nxt = nxt + [0]
            place(i + 1, len(nxt), nxt)

    place(0, 0, [])
    return tuple(out)


def _col_prefix_ok(prefix: List[int], clue: List[int], remaining: int) -> bool:
    """Can this partial column still finish as `clue`, with `remaining` cells left?"""
    runs, cur = [], 0
    for v in prefix:
        if v:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    open_run = cur
    closed = runs
    if len(closed) > len(clue):
        return False
    if any(a != b for a, b in zip(closed, clue)):
        return False
    idx = len(closed)
    if open_run:
        if idx >= len(clue) or open_run > clue[idx]:
            return False
        need = (clue[idx] - open_run) + sum(clue[idx + 1:]) + max(0, len(clue) - idx - 2 + 1)
    else:
        need = sum(clue[idx:]) + max(0, len(clue) - idx - 1)
    return need <= remaining


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    n = state["n"]
    row_clues = [list(c) for c in state["row_clues"]]
    col_clues = [list(c) for c in state["col_clues"]]
    budget = Budget(node_cap)

    given: dict = {}
    for gv in state.get("givens", []):
        r, c = gv["cell"]
        given[(r, c)] = int(gv["value"])

    rows: List[List[Tuple[int, ...]]] = []
    for r in range(n):
        cand = [p for p in _placements(tuple(row_clues[r]), n)
                if all(p[c] == v for (rr, c), v in given.items() if rr == r)]
        if not cand:
            return 0
        rows.append(cand)

    grid: List[Tuple[int, ...]] = []
    found = 0

    def search(r: int) -> None:
        nonlocal found
        if found >= cap:
            return
        if r == n:
            found += 1
            return
        budget.tick()
        for cand in rows[r]:
            grid.append(cand)
            if all(_col_prefix_ok([grid[i][c] for i in range(r + 1)], col_clues[c], n - r - 1)
                   for c in range(n)):
                search(r + 1)
            grid.pop()
            if found >= cap:
                return

    search(0)
    return found
