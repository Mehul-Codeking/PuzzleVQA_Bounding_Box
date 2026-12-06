"""
Aquarium renderer. Regions are things (one instance each, labelled by their cell
area); row/column count digits are things. sketch_L0..L3: thin ink grid, thick
hand-drawn region borders (each maximal straight run drawn as one stroke),
handwritten counts. Regions are separated by borders only, not tint.
"""
from __future__ import annotations
from typing import Dict
import numpy as np
from PIL import Image
from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import fill_rect, stamp_text, grid_lines, region_borders, region_edges
from renderers.sketch_style import (SKILLS, SketchPainter, is_sketch_style, skill_rng, jitter_centre,
                                    sketch_grid, merge_unit_segments, PAPER, INK, PENCIL)

SUPPORTS_SKETCH = True
C_BG, C_CELL, C_LINE, C_BORDER, C_CLUE, C_REGION, C_WATER, C_DRY = 0, 1, 2, 3, 4, 5, 6, 7
CLASSES = [ClassDef(C_BG, "background", False, (245, 245, 245)), ClassDef(C_CELL, "cell", False, (225, 240, 250)),
           ClassDef(C_LINE, "grid_line", False, (170, 190, 205)), ClassDef(C_BORDER, "region_border", False, (20, 40, 70)),
           ClassDef(C_CLUE, "clue_digit", True, (200, 40, 40)), ClassDef(C_REGION, "region", True, (60, 150, 220)),
           ClassDef(C_WATER, "water_cell", True, (20, 110, 200)),
           ClassDef(C_DRY, "dry_cell", True, (140, 140, 150))]
CELL, FONT = 50, 24
TINTS = [(232, 244, 252), (220, 236, 248), (240, 248, 254), (226, 240, 250)]


def render(state: Dict, puzzle_id="aquarium_000000", render_style="clean"):
    n, regions = state["n"], state["regions"]; ox = oy = CELL; W = H = CELL * (n + 2)
    sketch = is_sketch_style(render_style)
    img = Image.new("RGB", (W, H), PAPER if sketch else (255, 255, 255)); label = np.zeros((H, W, 2), np.int32)
    scene = SceneAnn(puzzle_id, "aquarium", W, H, state, classes=CLASSES, seed=state.get("seed"), render_style=render_style)
    rids = sorted({regions[r][c] for r in range(n) for c in range(n)})
    rinst = {rid: k + 1 for k, rid in enumerate(rids)}
    for rid in rids:                      # region interiors -> instances
        for r in range(n):
            for c in range(n):
                if regions[r][c] == rid:
                    x, y = ox + c * CELL, oy + r * CELL
                    if sketch:
                        label[y:y + CELL + 1, x:x + CELL + 1, 0] = C_REGION
                        label[y:y + CELL + 1, x:x + CELL + 1, 1] = rinst[rid]
                    else:
                        fill_rect(img, label, [x, y, x + CELL, y + CELL], TINTS[(rinst[rid] - 1) % 4], C_REGION, rinst[rid])
    if sketch:
        skill, rng = SKILLS[render_style], skill_rng(state, render_style)
        p = SketchPainter(img, label, skill, rng)
        sketch_grid(p, ox, oy, n, n, CELL, 1.2, PENCIL, C_LINE, side_frac=0.08)
        for (c0, r0), (c1, r1) in merge_unit_segments(region_edges(regions)):
            p.line((ox + c0 * CELL, oy + r0 * CELL), (ox + c1 * CELL, oy + r1 * CELL), 4.5, INK, C_BORDER, 0,
                   overshoot_cap=CELL * 0.18, max_side=CELL * 0.12)
    else:
        grid_lines(img, label, ox, oy, n, n, CELL, (175, 195, 210), C_LINE, 1)
        region_borders(img, label, ox, oy, regions, CELL, (20, 40, 70), C_BORDER, 5)
    for rid in rids:
        scene.objects.append(ObjectAnn(f"o{rinst[rid]}", C_REGION, "region", [0, 0, 0, 0], rinst[rid],
                                       {"region_id": int(rid), "n_cells": sum(row.count(rid) for row in regions)}))
    inst = len(rids)
    for axis, vals, pos in (("row", state["row_counts"], lambda i: (ox - CELL / 2, oy + (i + 0.5) * CELL)),
                            ("col", state["col_counts"], lambda i: (ox + (i + 0.5) * CELL, oy - CELL / 2))):
        for i, v in enumerate(vals):
            inst += 1; cx, cy = pos(i)
            if sketch:
                cx, cy = jitter_centre(cx, cy, CELL, CELL * 0.30, skill, rng)
                p.digit(v, cx, cy, CELL * 0.58, INK, C_CLUE, inst)
            else:
                stamp_text(img, label, (int(cx), int(cy)), str(v), FONT, (0, 0, 0), C_CLUE, inst)
            scene.objects.append(ObjectAnn(f"o{inst}", C_CLUE, "clue_digit", [0, 0, 0, 0], inst, {"axis": axis, "index": i, "value": v}))
    if sketch:
        p.finish()
    for gv in state.get("givens", []):
        inst += 1
        r, c = gv["cell"]
        x, y = ox + c * CELL, oy + r * CELL
        if gv["value"]:
            fill_rect(img, label, [x + 4, y + 4, x + CELL - 4, y + CELL - 4],
                      (40, 125, 210), C_WATER, inst)
            cls, name = C_WATER, "water_cell"
        else:
            # a dash, not a fill: dry has to read as "known empty" rather than
            # as a second kind of water
            cx, cy = x + CELL // 2, y + CELL // 2
            fill_rect(img, label, [cx - 9, cy - 2, cx + 9, cy + 2],
                      (150, 150, 160), C_DRY, inst)
            cls, name = C_DRY, "dry_cell"
        scene.objects.append(ObjectAnn(f"o{inst}", cls, name, [0, 0, 0, 0], inst,
                                       {"cell": [r, c], "value": gv["value"],
                                        "region_id": int(state["regions"][r][c])}))

    return img, label, scene


def expected_thing_count(state):
    n = state["n"]
    return (len({state["regions"][r][c] for r in range(n) for c in range(n)})
            + 2 * n + len(state.get("givens", [])))


def decode_state(label, scene):
    """Rebuild the region partition from each cell centre's instance id (up to relabelling)."""
    st = dict(scene.state); n = scene.state["n"]; ox = oy = CELL

    def canon(g):
        m, out = {}, []
        for row in g:
            out.append([m.setdefault(v, len(m)) for v in row])
        return out
    def region_at(r, c):
        """Modal region instance in a cell, ignoring whatever is drawn on top.
        Sampling the centre pixel alone would decode a water-covered cell as water."""
        y0, x0 = oy + r * CELL, ox + c * CELL
        sub = label[y0:y0 + CELL, x0:x0 + CELL]
        vals = sub[:, :, 1][sub[:, :, 0] == C_REGION]
        return int(np.bincount(vals.ravel()).argmax()) if vals.size else -1

    g = [[region_at(r, c) for c in range(n)] for r in range(n)]
    if canon(g) != canon(scene.state["regions"]):
        st["_decode_error"] = "region map decoded from mask != generator regions"
    return st


def check_legibility(label: np.ndarray, state: Dict):
    """
    Region-partition gate for hand-drawn samples. For every pair of adjacent
    cells, the segment between their centres must cross region-border ink iff
    the two cells belong to different regions. A mismatch means the drawing
    merged or split regions -- the image would no longer show this puzzle.
    """
    n, reg = state["n"], state["regions"]; ox = oy = CELL
    border = label[:, :, 0] == C_BORDER
    errs = []

    def crosses(r0, c0, r1, c1):
        x0, y0 = ox + (c0 + 0.5) * CELL, oy + (r0 + 0.5) * CELL
        x1, y1 = ox + (c1 + 0.5) * CELL, oy + (r1 + 0.5) * CELL
        for t in np.linspace(0, 1, 2 * CELL):
            if border[int(round(y0 + t * (y1 - y0))), int(round(x0 + t * (x1 - x0)))]:
                return True
        return False
    for r in range(n):
        for c in range(n):
            for r1, c1 in ((r, c + 1), (r + 1, c)):
                if r1 < n and c1 < n:
                    differ = reg[r][c] != reg[r1][c1]
                    if crosses(r, c, r1, c1) != differ:
                        errs.append(f"cells ({r},{c})-({r1},{c1}) {'merged' if differ else 'split'} by drawing")
    return errs
