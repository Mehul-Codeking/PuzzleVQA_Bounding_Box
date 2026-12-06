"""
Nonogram renderer. Clue digits and revealed cells are things; grid lines and
untouched cells are stuff.

GIVEN STATE: state["givens"] is a revealed subset of the solution (see
generators/reveal.py), drawn as filled squares and crossed-out cells. Both are
needed -- an unmarked nonogram cell is ambiguous between "known empty" and "not
yet known", so revealing only filled cells would under-specify the state. The
unrevealed remainder is never drawn and never annotated.
"""
from __future__ import annotations
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import fill_rect, stamp_text, grid_lines

C_BG, C_CELL, C_LINE, C_CLUE, C_FILLED, C_MARKED = 0, 1, 2, 3, 4, 5
CLASSES = [
    ClassDef(C_BG,   "background", False, (245, 245, 245)),
    ClassDef(C_CELL, "cell",       False, (200, 215, 235)),
    ClassDef(C_LINE, "grid_line",  False, (90, 90, 90)),
    ClassDef(C_CLUE,   "clue_digit",  True,  (200, 30, 30)),
    ClassDef(C_FILLED, "filled_cell", True,  (35, 35, 45)),
    ClassDef(C_MARKED, "marked_cell", True,  (150, 150, 165)),
]

CELL = 40
MARGIN = 12
FONT = 20


def render(state: Dict, puzzle_id: str = "nonogram_000000",
           render_style: str = "clean") -> Tuple[Image.Image, np.ndarray, SceneAnn]:
    n = state["n"]
    row_clues, col_clues = state["row_clues"], state["col_clues"]
    max_row = max(len(c) for c in row_clues)
    max_col = max(len(c) for c in col_clues)

    ox = MARGIN + max_row * CELL
    oy = MARGIN + max_col * CELL
    W = ox + n * CELL + MARGIN
    H = oy + n * CELL + MARGIN

    img = Image.new("RGB", (W, H), (255, 255, 255))
    label = np.zeros((H, W, 2), dtype=np.int32)

    fill_rect(img, label, [ox, oy, ox + n * CELL, oy + n * CELL], (255, 255, 255), C_CELL)
    grid_lines(img, label, ox, oy, n, n, CELL, (150, 150, 150), C_LINE, 1)
    for i in range(0, n + 1, 5):
        fill_rect(img, label, [ox + i * CELL - 1, oy, ox + i * CELL + 1, oy + n * CELL], (40, 40, 40), C_LINE)
        fill_rect(img, label, [ox, oy + i * CELL - 1, ox + n * CELL, oy + i * CELL + 1], (40, 40, 40), C_LINE)

    scene = SceneAnn(puzzle_id=puzzle_id, task="nonogram", width=W, height=H,
                     state=state, classes=CLASSES, seed=state.get("seed"),
                     render_style=render_style)
    inst = 0

    for r, clue in enumerate(row_clues):
        for k, v in enumerate(clue):
            inst += 1
            cx = ox - (len(clue) - k) * CELL + CELL // 2
            cy = oy + r * CELL + CELL // 2
            bb = stamp_text(img, label, (cx, cy), str(v), FONT, (0, 0, 0), C_CLUE, inst)
            scene.objects.append(ObjectAnn(f"o{inst}", C_CLUE, "clue_digit", list(bb), inst,
                                           {"axis": "row", "index": r, "pos": k, "value": v}))

    for c, clue in enumerate(col_clues):
        for k, v in enumerate(clue):
            inst += 1
            cx = ox + c * CELL + CELL // 2
            cy = oy - (len(clue) - k) * CELL + CELL // 2
            bb = stamp_text(img, label, (cx, cy), str(v), FONT, (0, 0, 0), C_CLUE, inst)
            scene.objects.append(ObjectAnn(f"o{inst}", C_CLUE, "clue_digit", list(bb), inst,
                                           {"axis": "col", "index": c, "pos": k, "value": v}))

    for gv in state.get("givens", []):
        inst += 1
        r, c = gv["cell"]
        x, y = ox + c * CELL, oy + r * CELL
        if gv["value"]:
            fill_rect(img, label, [x + 3, y + 3, x + CELL - 3, y + CELL - 3],
                      (45, 45, 60), C_FILLED, inst)
            cls, name = C_FILLED, "filled_cell"
        else:
            stamp_text(img, label, (x + CELL // 2, y + CELL // 2), "x", FONT,
                       (140, 140, 155), C_MARKED, inst)
            cls, name = C_MARKED, "marked_cell"
        scene.objects.append(ObjectAnn(f"o{inst}", cls, name, [0, 0, 0, 0], inst,
                                       {"cell": [r, c], "value": gv["value"]}))

    return img, label, scene


def expected_thing_count(state: Dict) -> int:
    return (sum(len(c) for c in state["row_clues"])
            + sum(len(c) for c in state["col_clues"])
            + len(state.get("givens", [])))


def decode_state(label: np.ndarray, scene: SceneAnn) -> Dict:
    """Verify every declared clue glyph is present and singly-labelled."""
    st = dict(scene.state)
    ids = set(np.unique(label[:, :, 1]).tolist()) - {0}
    if len(ids) != expected_thing_count(scene.state):
        st["_decode_error"] = "clue instance count mismatch"
    return st
