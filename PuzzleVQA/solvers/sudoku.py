"""Sudoku solution counting: the gap the generator's own docstring flags."""
from __future__ import annotations
from typing import Dict, List

from solvers import Budget


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    n, br, bc = state["n"], state["box_rows"], state["box_cols"]
    grid: List[List[int]] = [row[:] for row in state["puzzle"]]
    budget = Budget(node_cap)

    full = (1 << n) - 1
    rows = [0] * n
    cols = [0] * n
    boxes = [0] * n

    def box_of(r, c):
        return (r // br) * (n // bc) + (c // bc)

    for r in range(n):
        for c in range(n):
            v = grid[r][c]
            if v:
                bit = 1 << (v - 1)
                # a contradictory given means no completion exists at all
                if rows[r] & bit or cols[c] & bit or boxes[box_of(r, c)] & bit:
                    return 0
                rows[r] |= bit
                cols[c] |= bit
                boxes[box_of(r, c)] |= bit

    blanks = [(r, c) for r in range(n) for c in range(n) if not grid[r][c]]
    found = 0

    def search() -> None:
        nonlocal found
        if found >= cap:
            return
        budget.tick()
        # most-constrained cell first: the single biggest win for counting, since
        # it prunes whole subtrees before they are entered
        best, best_mask, best_n = None, 0, n + 1
        for (r, c) in blanks:
            if grid[r][c]:
                continue
            mask = full & ~(rows[r] | cols[c] | boxes[box_of(r, c)])
            k = bin(mask).count("1")
            if k == 0:
                return
            if k < best_n:
                best, best_mask, best_n = (r, c), mask, k
                if k == 1:
                    break
        if best is None:
            found += 1
            return
        r, c = best
        b = box_of(r, c)
        m = best_mask
        while m:
            bit = m & -m
            m ^= bit
            v = bit.bit_length()
            grid[r][c] = v
            rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit
            search()
            grid[r][c] = 0
            rows[r] ^= bit; cols[c] ^= bit; boxes[b] ^= bit
            if found >= cap:
                return

    search()
    return found
