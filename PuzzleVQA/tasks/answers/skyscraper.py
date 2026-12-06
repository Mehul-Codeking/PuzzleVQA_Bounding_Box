"""skyscraper: placed buildings (height_digit, attrs value) inside the grid."""
from tasks.answers.common import (objects, of, in_line, exist_one, exist_pair, relation, adjacent,
                                  side_by_side, is_there_where, row_col)


def _h(ann, h, line, index):
    return in_line(of(objects(ann), "height_digit", value=h), line, index)


def q1(s, ann):
    return exist_one(f"height-{s['height']} building", _h(ann, s["height"], "row", s["row"]))


def q2(s, ann):
    return exist_pair(f"height-{s['height1']} building", _h(ann, s["height1"], "row", s["row"]),
                      f"height-{s['height2']} building", _h(ann, s["height2"], "row", s["row"]))


def q3(s, ann):
    return relation(f"height-{s['height1']} building", _h(ann, s["height1"], "column", s["col"]),
                    f"height-{s['height2']} building", _h(ann, s["height2"], "column", s["col"]))


def q4(s, ann):
    return adjacent(f"height-{s['height1']} building", _h(ann, s["height1"], "row", s["row"]),
                    f"height-{s['height2']} building", _h(ann, s["height2"], "row", s["row"]), side_by_side)


def q5(s, ann):
    return is_there_where(f"height-{s['height']} building", _h(ann, s["height"], "column", s["col"]), row_col)


ANSWERS = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
