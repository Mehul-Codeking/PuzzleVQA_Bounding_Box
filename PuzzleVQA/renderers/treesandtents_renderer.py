"""
Trees & Tents renderer. Trees and row/column count digits are things; tents are
the answer and are not drawn. sketch_L0..L3: ink grid, hand-drawn tree glyphs,
handwritten count digits.
"""
from __future__ import annotations
from typing import Dict
import numpy as np
from PIL import Image
from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import fill_rect, stamp_text, stamp_polygon, grid_lines
from renderers.sketch_style import SKILLS, SketchPainter, is_sketch_style, skill_rng, jitter_centre, sketch_grid, TREE, PAPER, INK

SUPPORTS_SKETCH = True
C_BG, C_CELL, C_LINE, C_TREE, C_CLUE, C_TENT = 0, 1, 2, 3, 4, 5
CLASSES = [ClassDef(C_BG, "background", False, (245, 245, 245)), ClassDef(C_CELL, "cell", False, (236, 246, 233)),
           ClassDef(C_LINE, "grid_line", False, (150, 165, 145)), ClassDef(C_TREE, "tree", True, (25, 120, 45)),
           ClassDef(C_CLUE, "clue_digit", True, (190, 60, 20)),
           ClassDef(C_TENT, "tent", True, (235, 130, 40))]
CELL, FONT = 54, 24
TREE_INK = (30, 110, 45)
TENT_INK = (190, 95, 25)

# Tent glyph: canvas triangle plus a centre pole. Deliberately unlike TREE,
# which carries a trunk BELOW its triangle, so the two never read as one class.
TENT = {"strokes": [[(0.50, 0.16), (0.16, 0.84), (0.84, 0.84), (0.50, 0.16)],
                    [(0.50, 0.16), (0.50, 0.84)]]}


def render(state: Dict, puzzle_id="treesandtents_000000", render_style="clean"):
    if is_sketch_style(render_style):
        return _render_sketch(state, puzzle_id, render_style)
    n = state["n"]; ox = oy = CELL; W = H = CELL * (n + 2)
    img = Image.new("RGB", (W, H), (255, 255, 255)); label = np.zeros((H, W, 2), np.int32)
    fill_rect(img, label, [ox, oy, ox + n * CELL, oy + n * CELL], (241, 249, 238), C_CELL)
    grid_lines(img, label, ox, oy, n, n, CELL, (155, 175, 150), C_LINE, 1)
    for i in (0, n):
        fill_rect(img, label, [ox + i * CELL - 2, oy, ox + i * CELL + 2, oy + n * CELL], (60, 80, 55), C_LINE)
        fill_rect(img, label, [ox, oy + i * CELL - 2, ox + n * CELL, oy + i * CELL + 2], (60, 80, 55), C_LINE)
    scene = SceneAnn(puzzle_id, "treesandtents", W, H, state, classes=CLASSES, seed=state.get("seed"))
    inst = 0
    for r, c in state["trees"]:
        inst += 1; cx, cy = ox + c * CELL + CELL // 2, oy + r * CELL + CELL // 2
        stamp_polygon(img, label, [(cx, cy - 18), (cx - 16, cy + 8), (cx + 16, cy + 8)], (25, 120, 45), C_TREE, inst)
        fill_rect(img, label, [cx - 4, cy + 8, cx + 4, cy + 18], (95, 65, 30), C_TREE, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_TREE, "tree", [0, 0, 0, 0], inst, {"cell": [r, c]}))
    for axis, vals, pos in (("row", state["row_counts"], lambda i: (ox - CELL // 2, oy + i * CELL + CELL // 2)),
                            ("col", state["col_counts"], lambda i: (ox + i * CELL + CELL // 2, oy - CELL // 2))):
        for i, v in enumerate(vals):
            inst += 1; stamp_text(img, label, pos(i), str(v), FONT, (0, 0, 0), C_CLUE, inst)
            scene.objects.append(ObjectAnn(f"o{inst}", C_CLUE, "clue_digit", [0, 0, 0, 0], inst, {"axis": axis, "index": i, "value": v}))
    for gv in state.get("givens", []):
        inst += 1; r, c = gv["cell"]
        cx, cy = ox + c * CELL + CELL // 2, oy + r * CELL + CELL // 2
        stamp_polygon(img, label, [(cx, cy - 16), (cx - 18, cy + 16), (cx + 18, cy + 16)],
                      (235, 130, 40), C_TENT, inst)
        fill_rect(img, label, [cx - 2, cy - 6, cx + 2, cy + 16], (120, 60, 15), C_TENT, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_TENT, "tent", [0, 0, 0, 0], inst, {"cell": [r, c]}))
    return img, label, scene


def _render_sketch(state, puzzle_id, render_style):
    n = state["n"]; ox = oy = CELL; W = H = CELL * (n + 2)
    skill, rng = SKILLS[render_style], skill_rng(state, render_style)
    img = Image.new("RGB", (W, H), PAPER); label = np.zeros((H, W, 2), np.int32)
    label[oy:oy + n * CELL, ox:ox + n * CELL, 0] = C_CELL
    scene = SceneAnn(puzzle_id, "treesandtents", W, H, state, classes=CLASSES, seed=state.get("seed"), render_style=render_style)
    p = SketchPainter(img, label, skill, rng)
    sketch_grid(p, ox, oy, n, n, CELL, 1.8, INK, C_LINE, thick_pen=3.6)
    inst = 0
    for r, c in state["trees"]:
        inst += 1
        cx, cy = jitter_centre(ox + (c + 0.5) * CELL, oy + (r + 0.5) * CELL, CELL, CELL * 0.34, skill, rng)
        p.glyph(TREE, cx, cy, CELL * 0.82, TREE_INK, C_TREE, inst, solid=True)
        scene.objects.append(ObjectAnn(f"o{inst}", C_TREE, "tree", [0, 0, 0, 0], inst, {"cell": [r, c]}))
    for axis, vals, pos in (("row", state["row_counts"], lambda i: (ox - CELL / 2, oy + (i + 0.5) * CELL)),
                            ("col", state["col_counts"], lambda i: (ox + (i + 0.5) * CELL, oy - CELL / 2))):
        for i, v in enumerate(vals):
            inst += 1
            cx, cy = jitter_centre(*pos(i), CELL, CELL * 0.30, skill, rng)
            p.digit(v, cx, cy, CELL * 0.56, INK, C_CLUE, inst)
            scene.objects.append(ObjectAnn(f"o{inst}", C_CLUE, "clue_digit", [0, 0, 0, 0], inst, {"axis": axis, "index": i, "value": v}))
    for gv in state.get("givens", []):
        inst += 1; r, c = gv["cell"]
        cx, cy = jitter_centre(ox + (c + 0.5) * CELL, oy + (r + 0.5) * CELL,
                               CELL, CELL * 0.34, skill, rng)
        p.glyph(TENT, cx, cy, CELL * 0.78, TENT_INK, C_TENT, inst, solid=True)
        scene.objects.append(ObjectAnn(f"o{inst}", C_TENT, "tent", [0, 0, 0, 0], inst, {"cell": [r, c]}))
    p.finish()
    return img, label, scene


def expected_thing_count(state):
    return len(state["trees"]) + 2 * state["n"] + len(state.get("givens", []))


def decode_state(label, scene):
    st = dict(scene.state); inst, cls = label[:, :, 1], label[:, :, 0]; found = []
    for iid in np.unique(inst):
        if iid == 0: continue
        m = inst == iid
        if int(np.unique(cls[m])[0]) != C_TREE: continue
        ys, xs = np.nonzero(m); found.append([int((ys.mean() - CELL) // CELL), int((xs.mean() - CELL) // CELL)])
    st["trees"] = sorted(found)
    return st
