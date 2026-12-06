"""
Puzzle id naming: one name per puzzle, shared by every rendering of it.

    <task>_<nnnnn>          chess_00001, maze_00500

Numbering starts at 1. The name says WHICH puzzle, never how it was drawn:
a perturbed copy of chess_00001 is still chess_00001, and the annotation's
"perturbation" field ("clean", "blur/motion", "hand_drawn/L2_average", ...)
says which rendering it is. So the same name in two output roots is the same
underlying puzzle, which is what clean-vs-perturbed comparisons pair on.
"""
from __future__ import annotations
import re

ID_RE = re.compile(r"^(?P<task>[a-z]+)_(?P<idx>\d{5})$")


def puzzle_id(task: str, idx: int) -> str:
    """idx counts from 1."""
    return f"{task}_{idx:05d}"


def parse(pid: str) -> dict:
    """'chess_00001' -> {'task': 'chess', 'idx': 1}. Raises ValueError otherwise."""
    m = ID_RE.match(pid)
    if not m:
        raise ValueError(f"not a puzzle id: {pid!r}")
    return {"task": m.group("task"), "idx": int(m.group("idx"))}


def instance_of(pid: str) -> str:
    """Pairing key. With this scheme the id itself is the key."""
    parse(pid)
    return pid
