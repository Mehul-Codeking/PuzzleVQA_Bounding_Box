"""nonogram: filled cells (filled_cell) and crossed-out cells (marked_cell) drawn as givens."""
from tasks.answers.common import objects, of, in_line, extreme, exist_all, exist_pair, relation, adjacent, side_by_side, where

CLS = {"filled cell": "filled_cell", "crossed-out cell": "marked_cell"}


def _cells(ann, kind, line, index):
    return in_line(of(objects(ann), CLS[kind]), line, index)


def q1(s, ann):
    return exist_all("filled cell", _cells(ann, "filled cell", s["line"], s["index"]))


def q2(s, ann):
    return exist_pair("filled cell", _cells(ann, "filled cell", s["line"], s["index"]),
                      "crossed-out cell", _cells(ann, "crossed-out cell", s["line"], s["index"]))


def q3(s, ann):
    return relation("topmost filled cell", extreme(_cells(ann, "filled cell", "column", s["col"]), "topmost"),
                    "topmost crossed-out cell", extreme(_cells(ann, "crossed-out cell", "column", s["col"]), "topmost"))


def q4(s, ann):
    return adjacent("leftmost filled cell", extreme(_cells(ann, "filled cell", "row", s["row"]), "leftmost"),
                    "leftmost crossed-out cell", extreme(_cells(ann, "crossed-out cell", "row", s["row"]), "leftmost"),
                    side_by_side)


def q5(s, ann):
    return where("topmost filled cell", extreme(_cells(ann, "filled cell", "column", s["col"]), "topmost"))


ANSWERS = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
