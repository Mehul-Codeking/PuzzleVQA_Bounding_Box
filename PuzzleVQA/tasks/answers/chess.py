"""chess: objects are pieces (class white_queen ...); squares from attrs file/rank."""
from tasks.answers.common import objects, of, exist_one, exist_pair, relation, adjacent, is_there_where


def _objs(ann):
    objs = objects(ann)
    for o in objs:                                   # board drawn with white at the bottom
        o.row, o.col = 7 - o.attrs["rank"], o.attrs["file"]
    return objs


def _p(objs, name):                                  # "white queen" -> white_queen pieces
    return of(objs, name.replace(" ", "_"))


def king_move(a, b):                                 # adjacent squares, diagonals included
    return max(abs(a.row - b.row), abs(a.col - b.col)) == 1


def q1(s, ann):
    name = f"{s['color']} {s['piece']}"
    return exist_one(name, _p(_objs(ann), name))


def q2(s, ann):
    o = _objs(ann)
    return exist_pair(s["piece1"], _p(o, s["piece1"]), s["piece2"], _p(o, s["piece2"]))


def q3(s, ann):
    o = _objs(ann)
    return relation(s["piece1"], _p(o, s["piece1"]), s["piece2"], _p(o, s["piece2"]))


def q4(s, ann):
    o = _objs(ann)
    return adjacent(s["piece1"], _p(o, s["piece1"]), s["piece2"], _p(o, s["piece2"]), king_move)


def q5(s, ann):
    name = f"{s['color']} {s['piece']}"
    return is_there_where(name, _p(_objs(ann), name), lambda p: p.attrs["square"])


ANSWERS = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
