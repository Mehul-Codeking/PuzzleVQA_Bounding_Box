"""starbattle: stars drawn as givens (class star)."""
from tasks.answers.common import Answer, objects, of, in_line, exist_all, exist_pair, relation, is_there_where, row_col


def _stars(ann):
    return of(objects(ann), "star")


def q1(s, ann):
    return exist_all("star", in_line(_stars(ann), s["line"], s["index"]))


def q2(s, ann):
    st = _stars(ann)
    return exist_pair(f"star in row {s['row1']}", in_line(st, "row", s["row1"]),
                      f"star in row {s['row2']}", in_line(st, "row", s["row2"]))


def q3(s, ann):
    st = _stars(ann)
    return relation(f"star in column {s['col1']}", in_line(st, "column", s["col1"]),
                    f"star in column {s['col2']}", in_line(st, "column", s["col2"]))


def q4(s, ann):
    """Could a star go at (row, col) without touching (incl. diagonally) an existing star?"""
    r, c = s["row"] - 1, s["col"] - 1
    st = _stars(ann)
    if any(o.row == r and o.col == c for o in st):
        return None                                  # a star is already there
    touch = [o for o in st if max(abs(o.row - r), abs(o.col - c)) == 1]
    if touch:
        return Answer("No", "No", {"touching star": [o.box for o in touch]})
    return Answer("Yes", "Yes")


def q5(s, ann):
    return is_there_where("star", in_line(_stars(ann), "column", s["col"]), row_col)


ANSWERS = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
