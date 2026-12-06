"""
Skyscraper solution counting.

A Latin square of heights 1..n where each edge clue counts how many buildings
are visible looking along that line. Rows are enumerated as whole permutations
filtered by the left/right clues and the givens, then combined.

Two things make n=8 tractable:

  * ROW ORDER. Candidate counts per row are wildly uneven -- a real n=8 board
    gives rows with 1 and with 4872 legal permutations. Searching in index order
    expands the 4872-wide row first and the product of the remaining branches is
    astronomical; searching the most constrained row first lets the Latin-square
    conflict kill whole subtrees immediately.
  * COLUMN UNIQUENESS AS A BITMASK, checked on every placement. This is the
    cheap constraint and it does nearly all the pruning.

The top/bottom clues are a property of a complete column and are verified once
every row is placed. Pruning them incrementally is only valid when rows are
filled top to bottom, which the reordering above gives up -- and it is the wrong
trade, because column uniqueness prunes far harder than visibility does.
"""
from __future__ import annotations
from itertools import permutations
from typing import Dict, List, Optional, Tuple

from solvers import Budget


def _visible(line: Tuple[int, ...]) -> int:
    seen, tallest = 0, 0
    for v in line:
        if v > tallest:
            seen += 1
            tallest = v
    return seen


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    n = state["n"]
    clues = state["clues"]
    top, bottom = list(clues["top"]), list(clues["bottom"])
    left, right = list(clues["left"]), list(clues["right"])
    budget = Budget(node_cap)

    given = {}
    for gv in state.get("givens", []):
        r, c = gv["cell"]
        given[(r, c)] = int(gv["value"])

    rows: List[List[Tuple[int, ...]]] = []
    for r in range(n):
        want = {c: v for (rr, c), v in given.items() if rr == r}
        cand = [p for p in permutations(range(1, n + 1))
                if (not left[r] or _visible(p) == left[r])
                and (not right[r] or _visible(p[::-1]) == right[r])
                and all(p[c] == v for c, v in want.items())]
        if not cand:
            return 0
        rows.append(cand)

    order = sorted(range(n), key=lambda r: len(rows[r]))
    placed: List[Optional[Tuple[int, ...]]] = [None] * n
    col_used = [0] * n
    found = 0

    def search(k: int) -> None:
        nonlocal found
        if found >= cap:
            return
        if k == n:
            for c in range(n):
                col = tuple(placed[i][c] for i in range(n))
                if top[c] and _visible(col) != top[c]:
                    return
                if bottom[c] and _visible(col[::-1]) != bottom[c]:
                    return
            found += 1
            return
        r = order[k]
        for cand in rows[r]:
            budget.tick()
            ok = True
            done = 0
            for c in range(n):
                bit = 1 << cand[c]
                if col_used[c] & bit:
                    ok = False
                    break
                col_used[c] |= bit
                done += 1
            if ok:
                placed[r] = cand
                search(k + 1)
                placed[r] = None
            for c in range(done):
                col_used[c] &= ~(1 << cand[c])
            if found >= cap:
                return

    search(0)
    return found
