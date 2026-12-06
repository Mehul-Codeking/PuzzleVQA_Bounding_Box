"""
Minesweeper renderer. clean: grey hidden cells, coloured numbers. sketch_L0..L3:
ink grid, pencil-hatched hidden cells, handwritten numbers in one ink (the
colour in the clean style is redundant with the digit shape). No stray
scribbles: a stray mark in a revealed cell could read as a number.
"""
from __future__ import annotations
from typing import Dict
import numpy as np
from PIL import Image
from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import fill_rect, stamp_text
from renderers.sketch_style import SKILLS, SketchPainter, is_sketch_style, skill_rng, jitter_centre, sketch_grid, PAPER, INK, PENCIL

SUPPORTS_SKETCH = True
C_BG, C_HIDDEN, C_REVEALED, C_LINE, C_NUM = 0, 1, 2, 3, 4
CLASSES = [ClassDef(C_BG, "background", False, (245, 245, 245)), ClassDef(C_HIDDEN, "hidden_cell", False, (150, 150, 150)),
           ClassDef(C_REVEALED, "revealed_cell", False, (225, 225, 225)), ClassDef(C_LINE, "grid_line", False, (120, 120, 120)),
           ClassDef(C_NUM, "number_glyph", True, (200, 30, 30))]
NUM_COLORS = {1: (0, 0, 220), 2: (0, 130, 0), 3: (220, 0, 0), 4: (0, 0, 130), 5: (130, 0, 0), 6: (0, 130, 130), 7: (0, 0, 0), 8: (120, 120, 120)}
CELL, MARGIN, FONT = 44, 10, 24


def render(state: Dict, puzzle_id="minesweeper_000000", render_style="clean"):
    if is_sketch_style(render_style):
        return _render_sketch(state, puzzle_id, render_style)
    w, h = state["w"], state["h"]; W, H = w * CELL + 2 * MARGIN, h * CELL + 2 * MARGIN
    img = Image.new("RGB", (W, H), (245, 245, 245)); label = np.zeros((H, W, 2), np.int32)
    for r in range(h):
        for c in range(w):
            x, y = MARGIN + c * CELL, MARGIN + r * CELL; hid = state["visible"][r][c] == -1
            fill_rect(img, label, [x, y, x + CELL, y + CELL], (192, 192, 192) if hid else (232, 232, 232), C_HIDDEN if hid else C_REVEALED)
            fill_rect(img, label, [x, y, x + CELL, y + 1], (140, 140, 140), C_LINE); fill_rect(img, label, [x, y, x + 1, y + CELL], (140, 140, 140), C_LINE)
    scene = SceneAnn(puzzle_id, "minesweeper", W, H, state, classes=CLASSES, seed=state.get("seed"))
    for inst, (r, c, v) in enumerate(state["glyphs"], start=1):
        stamp_text(img, label, (MARGIN + c * CELL + CELL // 2, MARGIN + r * CELL + CELL // 2), str(v), FONT, NUM_COLORS.get(v, (0, 0, 0)), C_NUM, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_NUM, "number_glyph", [0, 0, 0, 0], inst, {"cell": [r, c], "value": v}))
    return img, label, scene


def _render_sketch(state, puzzle_id, render_style):
    w, h = state["w"], state["h"]; W, H = w * CELL + 2 * MARGIN, h * CELL + 2 * MARGIN
    skill, rng = SKILLS[render_style], skill_rng(state, render_style)
    img = Image.new("RGB", (W, H), PAPER); label = np.zeros((H, W, 2), np.int32)
    scene = SceneAnn(puzzle_id, "minesweeper", W, H, state, classes=CLASSES, seed=state.get("seed"), render_style=render_style)
    p = SketchPainter(img, label, skill, rng)
    for r in range(h):
        for c in range(w):
            x, y = MARGIN + c * CELL, MARGIN + r * CELL; hid = state["visible"][r][c] == -1
            label[y:y + CELL, x:x + CELL, 0] = C_HIDDEN if hid else C_REVEALED
            if hid:
                p.hatch_rect(x + 3, y + 3, x + CELL - 3, y + CELL - 3, 6, PENCIL)
    sketch_grid(p, MARGIN, MARGIN, w, h, CELL, 1.8, INK, C_LINE, thick_pen=3.2)
    for inst, (r, c, v) in enumerate(state["glyphs"], start=1):
        cx, cy = jitter_centre(MARGIN + (c + 0.5) * CELL, MARGIN + (r + 0.5) * CELL, CELL, CELL * 0.33, skill, rng)
        p.digit(v, cx, cy, CELL * 0.66, INK, C_NUM, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_NUM, "number_glyph", [0, 0, 0, 0], inst, {"cell": [r, c], "value": v}))
    p.finish()
    return img, label, scene


def expected_thing_count(state): return len(state["glyphs"])


def decode_state(label, scene):
    st = dict(scene.state); inst, cls = label[:, :, 1], label[:, :, 0]; out = []
    for iid in np.unique(inst):
        if iid == 0: continue
        m = inst == iid
        if int(np.unique(cls[m])[0]) != C_NUM: continue
        ys, xs = np.nonzero(m); r, c = int((ys.mean() - MARGIN) // CELL), int((xs.mean() - MARGIN) // CELL)
        out.append([r, c, scene.state["visible"][r][c]])
    st["glyphs"] = sorted(out)
    return st
