"""
Solution counting, so a deduction-tier question is only ever asked of an
instance whose visible state actually determines the answer.

Every generator builds its puzzle backwards from a solution it already has, so
each instance is *satisfiable* by construction. None of them checks that the
solution is *unique* -- the sudoku and nonogram generators say so outright in
their own docstrings. Uniqueness is a different and stronger property, and it is
the one a deduction question needs: "what value must this cell take?" has no
well-defined answer if two completions are consistent with what the image shows.

    count_solutions(task, state, cap=2) -> int

Counting stops at `cap`, because the only thing anyone needs is unique-or-not;
the true count of a loose nonogram is large and worthless. A return of `cap`
means "at least cap".

Every solver counts completions consistent with what is VISIBLE -- the clue
layer plus state["givens"] -- never with the hidden remainder. Solving against
the full solution would make everything trivially unique and the whole exercise
circular.

Hard instances can exceed the search budget. Solvers raise `SearchExhausted`
rather than return a number they cannot stand behind; audit.py records those as
"unknown" and they are excluded from the deduction tier, exactly like a
non-unique instance.
"""
from __future__ import annotations
import importlib
from typing import Dict

TASKS = ["sudoku", "nonogram", "skyscraper", "aquarium", "starbattle",
         "treesandtents", "tango", "minesweeper", "nlnavigation"]

# chess and maze are absent on purpose: their generators already guarantee a
# unique answer (chess asserts the line ends in checkmate, maze BFS-verifies the
# path), so there is nothing for a counter to establish.
ALREADY_UNIQUE = ["chess", "maze"]


class SearchExhausted(Exception):
    """Budget ran out before the count was settled. Never guess instead."""


def count_solutions(task: str, state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    if task in ALREADY_UNIQUE:
        return 1
    if task not in TASKS:
        raise ValueError(f"no solver for {task!r}; known: {sorted(TASKS + ALREADY_UNIQUE)}")
    mod = importlib.import_module(f"solvers.{task}")
    return mod.count_solutions(state, cap=cap, node_cap=node_cap)


def is_unique(task: str, state: Dict, node_cap: int = 2_000_000):
    """True / False / None, where None means the search budget ran out."""
    try:
        return count_solutions(task, state, cap=2, node_cap=node_cap) == 1
    except SearchExhausted:
        return None


class Budget:
    """Shared node counter. Solvers call tick() in their inner loop."""

    __slots__ = ("left",)

    def __init__(self, node_cap: int):
        self.left = node_cap

    def tick(self):
        self.left -= 1
        if self.left <= 0:
            raise SearchExhausted()
