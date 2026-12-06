"""nlnavigation: landmark nodes (attrs landmark, grid [x, y], y grows southwards); roads in state['edges']."""
from tasks.answers.common import objects, exist_one, exist_pair, relation, adjacent


def _objs(ann):
    objs = objects(ann)
    for o in objs:
        if "grid" in o.attrs:
            o.col, o.row = o.attrs["grid"]
    return objs


def _lm(objs, name):
    return [o for o in objs if o.attrs.get("landmark") == name]


def q1(s, ann):
    return exist_one(s["landmark"], _lm(_objs(ann), s["landmark"]))


def q2(s, ann):
    o = _objs(ann)
    return exist_pair(s["landmark1"], _lm(o, s["landmark1"]), s["landmark2"], _lm(o, s["landmark2"]))


def q3(s, ann):
    o = _objs(ann)
    return relation(s["landmark1"], _lm(o, s["landmark1"]), s["landmark2"], _lm(o, s["landmark2"]),
                    axis="y", words=("North", "South"))


def q4(s, ann):
    o = _objs(ann)
    return relation(s["landmark1"], _lm(o, s["landmark1"]), s["landmark2"], _lm(o, s["landmark2"]),
                    axis="x", words=("East", "West"))


def q5(s, ann):
    o = _objs(ann)
    roads = {frozenset(e[:2]) for e in ann["state"]["edges"]}
    return adjacent(s["landmark1"], _lm(o, s["landmark1"]), s["landmark2"], _lm(o, s["landmark2"]),
                    lambda a, b: frozenset((a.attrs["landmark"], b.attrs["landmark"])) in roads)


ANSWERS = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
