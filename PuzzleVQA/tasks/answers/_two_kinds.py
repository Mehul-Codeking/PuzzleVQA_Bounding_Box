"""
Shared shape for grid puzzles with two kinds of marked cell (aquarium water/dry,
tango sun/moon, trees and tents tree/tent):

  q1 Is there a <A> in <line> <i>?                       exist_all
  q2 Is there a <A> and a <B> in <line> <i>?             exist_pair
  q3 Is the <extreme A/B> above or below the <...>?      relation
  q4 Are the <extreme A/B> and the <...> in adjacent cells?  adjacent (shared edge)
  q5 Where is the <extreme> <A/B>?                       where
"""
from tasks.answers.common import (objects, of, in_line, pick, exist_all, exist_pair, relation,
                                  adjacent, side_by_side, where)


def make(classes, first, second, q5_noun=""):
    """classes: phrase -> class_name, e.g. {"water cell": "water_cell", "dry cell": "dry_cell"}."""

    def base(ann):
        objs = objects(ann)
        return lambda phrase: of(objs, classes[phrase])

    def q1(s, ann):
        return exist_all(first, in_line(base(ann)(first), s["line"], s["index"]))

    def q2(s, ann):
        b = base(ann)
        return exist_pair(first, in_line(b(first), s["line"], s["index"]),
                          second, in_line(b(second), s["line"], s["index"]))

    def q3(s, ann):
        b = base(ann)
        return relation(s["object1"], pick(s["object1"], b), s["object2"], pick(s["object2"], b))

    def q4(s, ann):
        b = base(ann)
        return adjacent(s["object1"], pick(s["object1"], b),
                        s["object2"], pick(s["object2"], b), side_by_side)

    def q5(s, ann):
        kind = [v for k, v in s.items() if k != "extreme"][0] + q5_noun   # "water" + " cell"
        phrase = f"{s['extreme']} {kind}"
        return where(phrase, pick(phrase, base(ann)))

    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
