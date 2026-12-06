"""sudoku: given digits (class given_digit, attrs value); 3x3 boxes named top-left ... bottom-right."""
from tasks.answers.common import objects, of, exist_one, exist_pair, relation, adjacent, side_by_side, is_there_where

BOX = {"top-left": (0, 0), "top-middle": (0, 1), "top-right": (0, 2),
       "middle-left": (1, 0), "centre": (1, 1), "middle-right": (1, 2),
       "bottom-left": (2, 0), "bottom-middle": (2, 1), "bottom-right": (2, 2)}


def _digit(ann, d, box):
    br, bc = BOX[box]
    return [o for o in of(objects(ann), "given_digit", value=d) if o.row // 3 == br and o.col // 3 == bc]


def q1(s, ann):
    return exist_one(str(s["digit"]), _digit(ann, s["digit"], s["box"]))


def q2(s, ann):
    return exist_pair(str(s["digit1"]), _digit(ann, s["digit1"], s["box"]),
                      str(s["digit2"]), _digit(ann, s["digit2"], s["box"]))


def q3(s, ann):
    return relation(str(s["digit1"]), _digit(ann, s["digit1"], s["box"]),
                    str(s["digit2"]), _digit(ann, s["digit2"], s["box"]))


def q4(s, ann):
    return adjacent(str(s["digit1"]), _digit(ann, s["digit1"], s["box"]),
                    str(s["digit2"]), _digit(ann, s["digit2"], s["box"]), side_by_side)


def q5(s, ann):
    return is_there_where(str(s["digit"]), _digit(ann, s["digit"], s["box"]),
                          lambda o: f"r{o.row + 1}c{o.col + 1}")


ANSWERS = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
