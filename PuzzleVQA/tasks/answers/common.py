"""
Generic answer rules, shared by every puzzle.

A puzzle module (tasks/answers/<puzzle>.py) turns a question's slot values into
lists of annotation objects (Obj); the rules here turn those lists into an
Answer. A rule returns None when the question has no single correct answer on
this image -- the record is then skipped, never guessed:

    exist_one   2+ matches ("Is there a white rook?" with two white rooks)
    relation    either object missing or not unique, or both on the same row/column
    adjacent    either object missing or not unique
    location    object missing (for "Where is ..." questions) or not unique

"leftmost / topmost X" picks the X with the smallest column / row; if several X
share that column / row the phrase is ambiguous and the question is skipped.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from tasks.core.boxes import xyxy_to_xywh, fmt_box


# ------------------------------------------------------------------ objects
@dataclass
class Obj:
    cls: str
    attrs: Dict
    box: List[int]                       # x, y, w, h
    row: Optional[int] = None            # 0-based grid cell, when the puzzle has one
    col: Optional[int] = None

    @property
    def cx(self) -> float:
        return self.box[0] + self.box[2] / 2

    @property
    def cy(self) -> float:
        return self.box[1] + self.box[3] / 2


def objects(ann: Dict, col_first: bool = False) -> List[Obj]:
    """Visible thing-objects of an annotation. col_first: attrs['cell'] is [col, row] (maze)."""
    out = []
    for o in ann["objects"]:
        if o.get("instance_id") is None:
            continue
        r = c = None
        cell = o["attrs"].get("cell")
        if cell is not None:
            r, c = (cell[1], cell[0]) if col_first else (cell[0], cell[1])
        out.append(Obj(o["class_name"], o["attrs"], xyxy_to_xywh(o["bbox"]), r, c))
    return out


def of(objs: List[Obj], cls: str, **attrs) -> List[Obj]:
    return [o for o in objs if o.cls == cls and all(o.attrs.get(k) == v for k, v in attrs.items())]


def in_line(objs: List[Obj], line: str, index: int) -> List[Obj]:
    """line = 'row' / 'column', index counted from 1."""
    key = "row" if line == "row" else "col"
    return [o for o in objs if getattr(o, key) == index - 1]


def extreme(objs: List[Obj], which: str) -> List[Obj]:
    """leftmost / rightmost / topmost / bottommost. Several objects come back on a tie,
    which every rule needing one object treats as ambiguous (skip)."""
    if not objs:
        return []
    key, best = {"leftmost": ("col", min), "rightmost": ("col", max),
                 "topmost": ("row", min), "bottommost": ("row", max)}[which]
    v = best(getattr(o, key) for o in objs)
    hit = [o for o in objs if getattr(o, key) == v]
    return hit


def sort_reading(objs: List[Obj]) -> List[Obj]:
    return sorted(objs, key=lambda o: (o.box[1], o.box[0]))


# ------------------------------------------------------------------ answer
@dataclass
class Answer:
    answer: str
    option: str
    boxes: Dict[str, List[List[int]]] = field(default_factory=dict)


def boxes_text(objs: List[Obj]) -> str:
    return ", ".join(fmt_box(o.box) for o in sort_reading(objs))


def boxes_of(**named: List[Obj]) -> Dict[str, List[List[int]]]:
    return {k.replace("_", " "): [o.box for o in sort_reading(v)] for k, v in named.items() if v}


# ------------------------------------------------------------------ rules
def exist_one(name: str, hits: List[Obj]) -> Optional[Answer]:
    """0 -> No;  1 -> Yes + box;  2+ -> skip (not one object)."""
    if not hits:
        return Answer("No", "No")
    if len(hits) > 1:
        return None
    return Answer(f"Yes, {fmt_box(hits[0].box)}", "Yes", {name: [hits[0].box]})


def exist_all(name: str, hits: List[Obj]) -> Answer:
    """0 -> No;  else Yes + every box, top-to-bottom then left-to-right."""
    if not hits:
        return Answer("No", "No")
    return Answer(f"Yes, {boxes_text(hits)}", "Yes", {name: [o.box for o in sort_reading(hits)]})


def exist_pair(name1: str, hits1: List[Obj], name2: str, hits2: List[Obj]) -> Answer:
    """Four cases; every box of each object is listed."""
    b = {}
    if hits1:
        b[name1] = [o.box for o in sort_reading(hits1)]
    if hits2:
        b[name2] = [o.box for o in sort_reading(hits2)]
    if hits1 and hits2:
        return Answer(f"Yes, {name1}: {boxes_text(hits1)}. {name2}: {boxes_text(hits2)}.", "both", b)
    if hits1:
        return Answer(f"No, only the {name1} is present: {boxes_text(hits1)}.", "only first", b)
    if hits2:
        return Answer(f"No, only the {name2} is present: {boxes_text(hits2)}.", "only second", b)
    return Answer("No.", "neither")


def relation(name1: str, hits1: List[Obj], name2: str, hits2: List[Obj],
             axis: str = "y", words=("Above", "Below"), grid: bool = True) -> Optional[Answer]:
    """
    Where is object 1 relative to object 2, read off the IMAGE (box centres), so
    the answer stays right on a flipped or rotated copy.
    axis 'y': words[0] if 1 is higher;  axis 'x': words[0] if 1 is further RIGHT.
    Both objects must be present exactly once and not on the same row (y) / column (x).
    """
    if len(hits1) != 1 or len(hits2) != 1:
        return None
    a, b = hits1[0], hits2[0]
    if grid and a.row is not None and b.row is not None:
        same = (a.row == b.row) if axis == "y" else (a.col == b.col)
        if same:
            return None
    d = (a.cy - b.cy) if axis == "y" else (b.cx - a.cx)
    if abs(d) < 0.25 * (a.box[3] if axis == "y" else a.box[2]):
        return None                              # visually level: no clear answer
    w = words[0] if d < 0 else words[1]
    return Answer(w, w, {name1: [a.box], name2: [b.box]})


def adjacent(name1: str, hits1: List[Obj], name2: str, hits2: List[Obj],
             touching: Callable[[Obj, Obj], bool]) -> Optional[Answer]:
    """Yes/No + both boxes. Both objects must be present exactly once."""
    if len(hits1) != 1 or len(hits2) != 1:
        return None
    a, b = hits1[0], hits2[0]
    yes = touching(a, b)
    word = "Yes" if yes else "No"
    return Answer(f"{word}, {fmt_box(a.box)} {fmt_box(b.box)}", word, {name1: [a.box], name2: [b.box]})


def side_by_side(a: Obj, b: Obj) -> bool:
    """Grid cells that share an edge."""
    return abs(a.row - b.row) + abs(a.col - b.col) == 1


def where(name: str, hits: List[Obj]) -> Optional[Answer]:
    """'Where is the X? Give its row and column number.' -- X must exist exactly once."""
    if len(hits) != 1:
        return None
    o = hits[0]
    r, c = o.row + 1, o.col + 1
    return Answer(f"Row {r}, column {c}. {fmt_box(o.box)}", f"{r}, {c}", {name: [o.box]})


def is_there_where(name: str, hits: List[Obj], notation: Callable[[Obj], str]) -> Optional[Answer]:
    """'Is there an X? Give its location in <notation>.'  0 -> No;  1 -> Yes, <loc>. box;  2+ -> skip."""
    if not hits:
        return Answer("No", "No")
    if len(hits) > 1:
        return None
    o = hits[0]
    loc = notation(o)
    return Answer(f"Yes, {loc}. {fmt_box(o.box)}", loc, {name: [o.box]})


def row_col(o: Obj) -> str:
    return f"row {o.row + 1}, column {o.col + 1}"


def pick(phrase: str, base: Callable[[str], List[Obj]]) -> List[Obj]:
    """'leftmost water cell' -> extreme(base('water cell'), 'leftmost'); plain phrase -> base(phrase)."""
    first, _, rest = phrase.partition(" ")
    if first in ("leftmost", "rightmost", "topmost", "bottommost"):
        return extreme(base(rest), first)
    return base(phrase)
