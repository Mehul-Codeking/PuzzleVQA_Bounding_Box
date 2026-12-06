"""
Sudoku renderer. clean: printed digits. sketch_L0..L3: ink grid with thicker box
lines and handwritten digits. No stray scribbles in digit puzzles: a stray mark
in an empty cell could be read as a digit, changing the puzzle itself.
"""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
from PIL import Image
from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import fill_rect, stamp_text, grid_lines
from renderers.sketch_style import SKILLS, SketchPainter, is_sketch_style, skill_rng, jitter_centre, sketch_grid, PAPER, INK

SUPPORTS_SKETCH = True
C_BG, C_CELL, C_LINE, C_GIVEN = 0, 1, 2, 3
CLASSES = [ClassDef(C_BG, "background", False, (245, 245, 245)), ClassDef(C_CELL, "cell", False, (250, 250, 250)),
           ClassDef(C_LINE, "grid_line", False, (60, 60, 60)), ClassDef(C_GIVEN, "given_digit", True, (30, 90, 200))]
CELL, MARGIN, FONT = 52, 16, 28


def render(state: Dict, puzzle_id="sudoku_000000", render_style="clean"):
    if is_sketch_style(render_style):
        return _render_sketch(state, puzzle_id, render_style)
    n, br, bc = state["n"], state["box_rows"], state["box_cols"]
    side = n * CELL + 2 * MARGIN
    img = Image.new("RGB", (side, side), (255, 255, 255)); label = np.zeros((side, side, 2), np.int32)
    fill_rect(img, label, [MARGIN, MARGIN, MARGIN + n * CELL, MARGIN + n * CELL], (252, 252, 252), C_CELL)
    grid_lines(img, label, MARGIN, MARGIN, n, n, CELL, (170, 170, 170), C_LINE, 1)
    for i in range(0, n + 1, br):
        y = MARGIN + i * CELL; fill_rect(img, label, [MARGIN, y - 2, MARGIN + n * CELL, y + 2], (30, 30, 30), C_LINE)
    for i in range(0, n + 1, bc):
        x = MARGIN + i * CELL; fill_rect(img, label, [x - 2, MARGIN, x + 2, MARGIN + n * CELL], (30, 30, 30), C_LINE)
    scene = SceneAnn(puzzle_id, "sudoku", side, side, state, classes=CLASSES, seed=state.get("seed"))
    for inst, (r, c, v) in enumerate(state["givens"], start=1):
        stamp_text(img, label, (MARGIN + c * CELL + CELL // 2, MARGIN + r * CELL + CELL // 2), str(v), FONT, (10, 10, 10), C_GIVEN, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_GIVEN, "given_digit", [0, 0, 0, 0], inst, {"cell": [r, c], "value": v}))
    return img, label, scene


def _render_sketch(state, puzzle_id, render_style):
    n, br, bc = state["n"], state["box_rows"], state["box_cols"]
    skill, rng = SKILLS[render_style], skill_rng(state, render_style)
    side = n * CELL + 2 * MARGIN
    img = Image.new("RGB", (side, side), PAPER); label = np.zeros((side, side, 2), np.int32)
    label[MARGIN:MARGIN + n * CELL, MARGIN:MARGIN + n * CELL, 0] = C_CELL
    scene = SceneAnn(puzzle_id, "sudoku", side, side, state, classes=CLASSES, seed=state.get("seed"), render_style=render_style)
    p = SketchPainter(img, label, skill, rng)
    sketch_grid(p, MARGIN, MARGIN, n, n, CELL, 1.6, INK, C_LINE,
                thick_rows=range(0, n + 1, br), thick_cols=range(0, n + 1, bc), thick_pen=3.8)
    for inst, (r, c, v) in enumerate(state["givens"], start=1):
        cx, cy = MARGIN + (c + 0.5) * CELL, MARGIN + (r + 0.5) * CELL
        cx, cy = jitter_centre(cx, cy, CELL, CELL * 0.33, skill, rng)
        p.digit(v, cx, cy, CELL * 0.66, INK, C_GIVEN, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_GIVEN, "given_digit", [0, 0, 0, 0], inst, {"cell": [r, c], "value": v}))
    p.finish()
    return img, label, scene


def expected_thing_count(state): return len(state["givens"])


def decode_state(label, scene):
    st = dict(scene.state); inst, cls = label[:, :, 1], label[:, :, 0]; cells = []
    for iid in np.unique(inst):
        if iid == 0: continue
        m = inst == iid
        if int(np.unique(cls[m])[0]) != C_GIVEN: continue
        ys, xs = np.nonzero(m); cells.append([int((ys.mean() - MARGIN) // CELL), int((xs.mean() - MARGIN) // CELL)])
    st["givens"] = sorted([[r, c, scene.state["puzzle"][r][c]] for r, c in cells])
    return st
