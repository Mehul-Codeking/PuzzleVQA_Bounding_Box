"""
Star Battle renderer. Regions and revealed stars are things.

GIVEN STATE: state["givens"] is a revealed subset of the true stars (see
generators/reveal.py). Those stars are drawn and annotated; the remaining stars
are the answer and are never drawn or annotated, so box geometry cannot leak
them. reveal_frac=0 reproduces the original constraints-only view.
"""
from __future__ import annotations
import math
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import fill_rect, grid_lines, region_borders, stamp_polygon

C_BG, C_LINE, C_BORDER, C_REGION, C_STAR = 0, 1, 2, 3, 4
CLASSES = [
    ClassDef(C_BG,     "background",    False, (245, 245, 245)),
    ClassDef(C_LINE,   "grid_line",     False, (180, 180, 180)),
    ClassDef(C_BORDER, "region_border", False, (25, 25, 35)),
    ClassDef(C_REGION, "region",        True,  (120, 90, 200)),
    ClassDef(C_STAR,   "star",          True,  (250, 190, 20)),
]

CELL = 54


def _star_points(cx, cy, r_out, k=5):
    """Vertices of a k-pointed star, first point straight up."""
    r_in = r_out * 0.42
    return [(cx + (r_out if i % 2 == 0 else r_in) * math.cos(-math.pi / 2 + i * math.pi / k),
             cy + (r_out if i % 2 == 0 else r_in) * math.sin(-math.pi / 2 + i * math.pi / k))
            for i in range(2 * k)]
TINTS = [
    (255, 236, 236), (236, 246, 255), (240, 255, 238), (255, 250, 230),
    (245, 238, 255), (232, 252, 250), (255, 240, 250), (243, 243, 243),
    (250, 244, 232), (238, 240, 255),
]


def render(state: Dict, puzzle_id: str = "starbattle_000000",
           render_style: str = "clean") -> Tuple[Image.Image, np.ndarray, SceneAnn]:
    n = state["n"]
    regions = state["regions"]
    ox = oy = CELL // 2
    W = H = n * CELL + CELL

    img = Image.new("RGB", (W, H), (255, 255, 255))
    label = np.zeros((H, W, 2), dtype=np.int32)

    scene = SceneAnn(puzzle_id=puzzle_id, task="starbattle", width=W, height=H,
                     state=state, classes=CLASSES, seed=state.get("seed"),
                     render_style=render_style)

    rids = sorted({regions[r][c] for r in range(n) for c in range(n)})
    inst = 0
    region_inst = {}
    for k, rid in enumerate(rids):
        inst += 1
        region_inst[rid] = inst
        tint = TINTS[k % len(TINTS)]
        for r in range(n):
            for c in range(n):
                if regions[r][c] != rid:
                    continue
                x, y = ox + c * CELL, oy + r * CELL
                fill_rect(img, label, [x, y, x + CELL, y + CELL], tint, C_REGION, inst)

    grid_lines(img, label, ox, oy, n, n, CELL, (185, 185, 185), C_LINE, 1)
    region_borders(img, label, ox, oy, regions, CELL, (25, 25, 35), C_BORDER, 5)

    for rid in rids:
        m = label[:, :, 1] == region_inst[rid]
        yy, xx = np.nonzero(m)
        bb = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1] if xx.size else [0, 0, 0, 0]
        n_cells = sum(1 for r in range(n) for c in range(n) if regions[r][c] == rid)
        scene.objects.append(ObjectAnn(f"o{region_inst[rid]}", C_REGION, "region", bb,
                                       region_inst[rid],
                                       {"region_id": int(rid), "n_cells": n_cells}))

    for j, gv in enumerate(state.get("givens", []), start=1):
        sinst = len(rids) + j
        r, c = gv["cell"]
        cx, cy = ox + c * CELL + CELL / 2, oy + r * CELL + CELL / 2
        stamp_polygon(img, label, _star_points(cx, cy, CELL * 0.34), (250, 190, 20), C_STAR, sinst)
        scene.objects.append(ObjectAnn(f"o{sinst}", C_STAR, "star", [0, 0, 0, 0], sinst,
                                       {"cell": [r, c], "region_id": int(regions[r][c])}))

    return img, label, scene


def expected_thing_count(state: Dict) -> int:
    n = state["n"]
    return (len({state["regions"][r][c] for r in range(n) for c in range(n)})
            + len(state.get("givens", [])))


def decode_state(label: np.ndarray, scene: SceneAnn) -> Dict:
    """Rebuild the region partition from the mask, compared up to relabelling."""
    st = dict(scene.state)
    n = scene.state["n"]
    inst_plane, cls_plane = label[:, :, 1], label[:, :, 0]
    ox = oy = CELL // 2

    def canonical(grid):
        remap, nxt = {}, 0
        out = [[-1] * n for _ in range(n)]
        for r in range(n):
            for c in range(n):
                v = grid[r][c]
                if v not in remap:
                    remap[v] = nxt
                    nxt += 1
                out[r][c] = remap[v]
        return out

    grid = [[-1] * n for _ in range(n)]
    for r in range(n):
        for c in range(n):
            y0, x0 = oy + r * CELL, ox + c * CELL
            sub_c = cls_plane[y0:y0 + CELL, x0:x0 + CELL]
            sub_i = inst_plane[y0:y0 + CELL, x0:x0 + CELL]
            vals = sub_i[sub_c == C_REGION]
            if vals.size:
                grid[r][c] = int(np.bincount(vals.ravel()).argmax())

    if canonical(grid) != canonical(scene.state["regions"]):
        st["_decode_error"] = "region map decoded from mask != generator regions"
    return st
