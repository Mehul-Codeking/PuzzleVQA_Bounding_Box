"""
Skyscraper renderer. Edge clue digits and revealed height digits are things.
sketch_L0..L3: ink grid, handwritten clues.

GIVEN STATE: state["givens"] is a revealed subset of the solved heights (see
generators/reveal.py). Those cells are drawn inside the grid and annotated as
`height_digit`; the unrevealed remainder is never drawn and never annotated, so
box geometry cannot leak the answer.
"""
from __future__ import annotations
from typing import Dict
import numpy as np
from PIL import Image
from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import fill_rect, stamp_text, grid_lines
from renderers.sketch_style import SKILLS, SketchPainter, is_sketch_style, skill_rng, jitter_centre, sketch_grid, PAPER, INK

SUPPORTS_SKETCH = True
C_BG, C_CELL, C_LINE, C_CLUE, C_HEIGHT = 0, 1, 2, 3, 4
CLASSES = [ClassDef(C_BG, "background", False, (245, 245, 245)), ClassDef(C_CELL, "cell", False, (215, 230, 245)),
           ClassDef(C_LINE, "grid_line", False, (60, 60, 60)), ClassDef(C_CLUE, "clue_digit", True, (200, 40, 40)),
           ClassDef(C_HEIGHT, "height_digit", True, (30, 90, 200))]
CELL, FONT = 54, 26


def _clue_positions(n, ox, oy):
    for c in range(n):
        yield "top", c, (ox + (c + 0.5) * CELL, oy - CELL / 2)
        yield "bottom", c, (ox + (c + 0.5) * CELL, oy + n * CELL + CELL / 2)
    for r in range(n):
        yield "left", r, (ox - CELL / 2, oy + (r + 0.5) * CELL)
        yield "right", r, (ox + n * CELL + CELL / 2, oy + (r + 0.5) * CELL)


def render(state: Dict, puzzle_id="skyscraper_000000", render_style="clean"):
    n, clues = state["n"], state["clues"]; ox = oy = CELL; W = H = CELL * (n + 2)
    sketch = is_sketch_style(render_style)
    img = Image.new("RGB", (W, H), PAPER if sketch else (255, 255, 255)); label = np.zeros((H, W, 2), np.int32)
    scene = SceneAnn(puzzle_id, "skyscraper", W, H, state, classes=CLASSES, seed=state.get("seed"), render_style=render_style)
    if sketch:
        skill, rng = SKILLS[render_style], skill_rng(state, render_style)
        label[oy:oy + n * CELL, ox:ox + n * CELL, 0] = C_CELL
        p = SketchPainter(img, label, skill, rng)
        sketch_grid(p, ox, oy, n, n, CELL, 1.8, INK, C_LINE, thick_pen=3.8)
    else:
        fill_rect(img, label, [ox, oy, ox + n * CELL, oy + n * CELL], (238, 245, 252), C_CELL)
        grid_lines(img, label, ox, oy, n, n, CELL, (120, 120, 120), C_LINE, 1)
        for i in (0, n):
            fill_rect(img, label, [ox + i * CELL - 2, oy, ox + i * CELL + 2, oy + n * CELL], (40, 40, 40), C_LINE)
            fill_rect(img, label, [ox, oy + i * CELL - 2, ox + n * CELL, oy + i * CELL + 2], (40, 40, 40), C_LINE)
    for inst, (side, i, (cx, cy)) in enumerate(_clue_positions(n, ox, oy), start=1):
        v = clues[side][i]
        if sketch:
            cx, cy = jitter_centre(cx, cy, CELL, CELL * 0.30, skill, rng)
            p.digit(v, cx, cy, CELL * 0.6, INK, C_CLUE, inst)
        else:
            stamp_text(img, label, (int(cx), int(cy)), str(v), FONT, (0, 0, 0), C_CLUE, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_CLUE, "clue_digit", [0, 0, 0, 0], inst, {"side": side, "index": i, "value": v}))
    for j, gv in enumerate(state.get("givens", []), start=1):
        inst = 4 * n + j
        r, c = gv["cell"]; v = gv["value"]
        cx, cy = ox + (c + 0.5) * CELL, oy + (r + 0.5) * CELL
        if sketch:
            cx, cy = jitter_centre(cx, cy, CELL, CELL * 0.30, skill, rng)
            p.digit(v, cx, cy, CELL * 0.6, INK, C_HEIGHT, inst)
        else:
            stamp_text(img, label, (int(cx), int(cy)), str(v), FONT, (20, 60, 150), C_HEIGHT, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_HEIGHT, "height_digit", [0, 0, 0, 0], inst,
                                       {"cell": [r, c], "value": v}))
    if sketch:
        p.finish()
    return img, label, scene


def expected_thing_count(state): return 4 * state["n"] + len(state.get("givens", []))


def decode_state(label, scene):
    """Each clue must sit on its own side of the grid, in its own row/column slot."""
    st = dict(scene.state); n = scene.state["n"]; inst = label[:, :, 1]; ox = oy = CELL
    for o in scene.things():
        ys, xs = np.nonzero(inst == o.instance_id)
        if xs.size == 0:
            st["_decode_error"] = f"{o.id} missing"; continue
        c, r = int((xs.mean() - ox) // CELL), int((ys.mean() - oy) // CELL)
        if o.class_id == C_HEIGHT:
            if [r, c] != list(o.attrs["cell"]):
                st["_decode_error"] = f"{o.id} (height {o.attrs['value']}) decoded at cell ({r},{c})"
            continue
        side, i = o.attrs["side"], o.attrs["index"]
        ok = {"top": r == -1 and c == i, "bottom": r == n and c == i,
              "left": c == -1 and r == i, "right": c == n and r == i}[side]
        if not ok:
            st["_decode_error"] = f"{o.id} ({side} {i}) decoded at cell ({r},{c})"
    return st
