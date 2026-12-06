"""maze: start, goal, bombs. attrs['cell'] is [col, row] here (every other puzzle: [row, col])."""
from tasks.answers.common import (objects, of, in_line, pick, exist_all, exist_pair, relation,
                                  adjacent, side_by_side, where)


def _objs(ann):
    return objects(ann, col_first=True)


def _base(objs):
    return lambda name: of(objs, name)              # "start" / "goal" / "bomb"


def q1(s, ann):
    return exist_all("bomb", in_line(of(_objs(ann), "bomb"), s["line"], s["index"]))


def q2(s, ann):
    o = _objs(ann)
    return exist_pair(s["object1"], in_line(of(o, s["object1"]), "row", s["row"]),
                      s["object2"], in_line(of(o, s["object2"]), "row", s["row"]))


def q3(s, ann):
    o = _objs(ann)
    return relation(s["object1"], pick(s["object1"], _base(o)), s["object2"], pick(s["object2"], _base(o)))


def q4(s, ann):
    o = _objs(ann)
    return adjacent(s["object1"], pick(s["object1"], _base(o)),
                    s["object2"], pick(s["object2"], _base(o)), side_by_side)


def q5(s, ann):
    o = _objs(ann)
    return where(s["object"], pick(s["object"], _base(o)))


ANSWERS = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
