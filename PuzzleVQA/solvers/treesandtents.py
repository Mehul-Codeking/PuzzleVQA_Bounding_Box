"""
Trees & Tents solution counting.

Each tree takes exactly one tent on an orthogonally adjacent cell, no two tents
touch (diagonals included), and the row/column clues count tents per line. The
search assigns trees in order -- at most four choices each -- so the branching is
bounded by the tree count rather than the grid area.
"""
from __future__ import annotations
from typing import Dict, List, Set, Tuple

from solvers import Budget

Cell = Tuple[int, int]


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    n = state["n"]
    trees: List[Cell] = [tuple(t) for t in state["trees"]]
    row_counts = list(state["row_counts"])
    col_counts = list(state["col_counts"])
    budget = Budget(node_cap)

    tree_set = set(trees)
    forced: Set[Cell] = {tuple(gv["cell"]) for gv in state.get("givens", [])}

    def neighbours(r: int, c: int) -> List[Cell]:
        return [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < n and 0 <= c + dc < n and (r + dr, c + dc) not in tree_set]

    # trees with the fewest options first: prunes the widest branches earliest
    options = {t: neighbours(*t) for t in trees}
    order = sorted(trees, key=lambda t: len(options[t]))

    tents: Set[Cell] = set()
    row_now = [0] * n
    col_now = [0] * n
    found = 0

    def compatible(cell: Cell) -> bool:
        r, c = cell
        if row_now[r] + 1 > row_counts[r] or col_now[c] + 1 > col_counts[c]:
            return False
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr or dc) and (r + dr, c + dc) in tents:
                    return False
        return True

    def search(i: int) -> None:
        nonlocal found
        if found >= cap:
            return
        if i == len(order):
            if (row_now == row_counts and col_now == col_counts
                    and forced <= tents):
                found += 1
            return
        budget.tick()
        for cell in options[order[i]]:
            if cell in tents or not compatible(cell):
                continue
            tents.add(cell)
            row_now[cell[0]] += 1
            col_now[cell[1]] += 1
            search(i + 1)
            tents.discard(cell)
            row_now[cell[0]] -= 1
            col_now[cell[1]] -= 1
            if found >= cap:
                return

    search(0)
    return found
