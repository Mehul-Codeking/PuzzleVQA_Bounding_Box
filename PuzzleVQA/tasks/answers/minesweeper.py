"""minesweeper: revealed number glyphs (class number_glyph, attrs value)."""
from tasks.answers.common import objects, of, extreme, exist_all, exist_pair, relation, adjacent, side_by_side, where


def _num(ann, n):
    return of(objects(ann), "number_glyph", value=n)


def q1(s, ann):
    return exist_all(str(s["number"]), _num(ann, s["number"]))


def q2(s, ann):
    return exist_pair(str(s["number1"]), _num(ann, s["number1"]), str(s["number2"]), _num(ann, s["number2"]))


def _left(ann, n):
    return extreme(_num(ann, n), "leftmost")


def q3(s, ann):
    return relation(f"leftmost {s['number1']}", _left(ann, s["number1"]),
                    f"leftmost {s['number2']}", _left(ann, s["number2"]))


def q4(s, ann):
    return adjacent(f"leftmost {s['number1']}", _left(ann, s["number1"]),
                    f"leftmost {s['number2']}", _left(ann, s["number2"]), side_by_side)


def q5(s, ann):
    name = f"{s['extreme']} {s['number']}"
    return where(name, extreme(_num(ann, s["number"]), s["extreme"]))


ANSWERS = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
