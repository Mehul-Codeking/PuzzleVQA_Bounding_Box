"""
Aquarium solution counting.

Water obeys gravity within a region, so a region's state is one number: the
topmost row it holds water in (or "dry"). That collapses the search from 2^(n*n)
cell assignments to one choice per region, which is what makes counting feasible
at all here. The search assigns regions in order, maintaining running row and
column totals and abandoning a branch as soon as either overshoots its clue.
"""
from __future__ import annotations
from typing import Dict, List

from solvers import Budget


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    n = state["n"]
    regions = state["regions"]
    row_counts = list(state["row_counts"])
    col_counts = list(state["col_counts"])
    budget = Budget(node_cap)

    rids = sorted({regions[r][c] for r in range(n) for c in range(n)})
    cells_of = {rid: [(r, c) for r in range(n) for c in range(n) if regions[r][c] == rid]
                for rid in rids}

    # Only levels at a region's OWN row boundaries produce distinct boards. A
    # region occupying rows 0-1 is equally dry at level 2, 3, 4 or 5, so ranging
    # L over 0..n counts one grid four times and nothing is ever unique. The
    # canonical choices are each row the region actually occupies, plus "dry".
    canon = {rid: sorted({r for r, _ in cells_of[rid]}) + [n] for rid in rids}

    # A region's whole state is the row its water starts at, so the two kinds of
    # reveal bracket that level from opposite sides:
    #   water at row r  ->  level <= r   (the water must already have begun)
    #   dry   at row r  ->  level >  r   (it must not have begun yet)
    # Water alone can only ever push the upper bound down, which is why a
    # water-only aquarium was never unique no matter how much was revealed.
    hi_level = {rid: n for rid in rids}      # level must be <= this
    lo_level = {rid: 0 for rid in rids}      # level must be >= this
    for gv in state.get("givens", []):
        r, c = gv["cell"]
        rid = regions[r][c]
        if int(gv["value"]) == 1:
            hi_level[rid] = min(hi_level[rid], r)
        else:
            lo_level[rid] = max(lo_level[rid], r + 1)
    if any(lo_level[rid] > hi_level[rid] for rid in rids):
        return 0

    row_now = [0] * n
    col_now = [0] * n
    found = 0

    def search(i: int) -> None:
        nonlocal found
        if i == len(rids):
            if row_now == row_counts and col_now == col_counts:
                found += 1
            return
        if found >= cap:
            return
        budget.tick()
        rid = rids[i]
        # level L: every cell of this region in rows >= L holds water. L == n is dry.
        for L in canon[rid]:
            if not (lo_level[rid] <= L <= hi_level[rid]):
                continue
            wet = [(r, c) for (r, c) in cells_of[rid] if r >= L]
            ok = True
            for (r, c) in wet:
                row_now[r] += 1
                col_now[c] += 1
                if row_now[r] > row_counts[r] or col_now[c] > col_counts[c]:
                    ok = False
            if ok:
                search(i + 1)
            for (r, c) in wet:
                row_now[r] -= 1
                col_now[c] -= 1
            if found >= cap:
                return

    search(0)
    return found
