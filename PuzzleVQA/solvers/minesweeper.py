"""
Minesweeper solution counting.

Expect this to report almost nothing as unique, and that is the correct answer
rather than a solver defect. The rendered board shows revealed counts and
nothing else -- no total mine count -- so any hidden cell that touches no
revealed cell is entirely unconstrained and doubles the solution space on its
own. Even on the constrained frontier, the classic 50/50 means a board can be
played perfectly and still not be determined.

Counting therefore proceeds in two parts: unconstrained hidden cells are
detected first (if any exist the answer is immediately "at least 2"), then the
frontier is searched cell by cell against the revealed counts.
"""
from __future__ import annotations
from typing import Dict, List, Set, Tuple

from solvers import Budget

HIDDEN = -1
Cell = Tuple[int, int]


def _neighbours(r: int, c: int, h: int, w: int) -> List[Cell]:
    return [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if (dr or dc) and 0 <= r + dr < h and 0 <= c + dc < w]


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    h, w = state["h"], state["w"]
    visible = state["visible"]
    budget = Budget(node_cap)

    hidden = [(r, c) for r in range(h) for c in range(w) if visible[r][c] == HIDDEN]
    revealed = [(r, c) for r in range(h) for c in range(w) if visible[r][c] != HIDDEN]

    # a revealed cell is known safe; its count constrains its hidden neighbours
    constraints = []
    frontier: Set[Cell] = set()
    for (r, c) in revealed:
        nb = [p for p in _neighbours(r, c, h, w) if visible[p[0]][p[1]] == HIDDEN]
        constraints.append((nb, visible[r][c]))
        frontier.update(nb)

    # any hidden cell touching no clue is free: mine or not, both complete
    if any(cell not in frontier for cell in hidden):
        return min(cap, 2)

    order = sorted(frontier)
    index = {cell: i for i, cell in enumerate(order)}
    assign: List[int] = [-1] * len(order)

    # constraints that become decidable once a given cell is assigned
    by_last = {i: [] for i in range(len(order))}
    for nb, total in constraints:
        if not nb:
            if total != 0:
                return 0
            continue
        by_last[max(index[p] for p in nb)].append((nb, total))

    found = 0

    def search(i: int) -> None:
        nonlocal found
        if found >= cap:
            return
        if i == len(order):
            found += 1
            return
        budget.tick()
        for v in (0, 1):
            assign[i] = v
            ok = True
            for nb, total in by_last[i]:
                if sum(assign[index[p]] for p in nb) != total:
                    ok = False
                    break
            if ok:
                search(i + 1)
            assign[i] = -1
            if found >= cap:
                return

    search(0)
    return found
