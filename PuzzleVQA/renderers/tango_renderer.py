"""
Tango renderer. Revealed suns/moons and the "=" / "x" edge signs are things;
grid lines and empty cells are stuff.

EDGE SIGNS ARE THE POINT. Every other renderer in this package annotates objects
that live in one cell or one region, so an object's referent is a single
location. A Tango sign straddles the boundary between two cells, and its `attrs`
carry BOTH of them. That makes it the only object in the dataset whose referent
is a pair, which is what lets a question ask about a relation the image states
directly rather than one the asker has to construct.

Signs are drawn on a small pad punched out of the grid line, so the sign stays
legible and the line underneath does not fragment the glyph's mask.

No hand-drawn style yet (SUPPORTS_SKETCH is unset), so build.py will refuse a
sketch_* render style for this task rather than silently produce a clean image.
"""
from __future__ import annotations
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import fill_rect, stamp_text, grid_lines

C_BG, C_CELL, C_LINE, C_SUN, C_MOON, C_EQ, C_NEQ = 0, 1, 2, 3, 4, 5, 6
CLASSES = [
    ClassDef(C_BG,   "background", False, (245, 245, 245)),
    ClassDef(C_CELL, "cell",       False, (252, 248, 238)),
    ClassDef(C_LINE, "grid_line",  False, (120, 110, 95)),
    ClassDef(C_SUN,  "sun",        True,  (240, 170, 20)),
    ClassDef(C_MOON, "moon",       True,  (70, 90, 170)),
    ClassDef(C_EQ,   "eq_sign",    True,  (40, 140, 90)),
    ClassDef(C_NEQ,  "neq_sign",   True,  (190, 50, 60)),
]

CELL, FONT = 54, 26
SUN_RGB, MOON_RGB = (240, 170, 20), (70, 90, 170)
CELL_RGB = (252, 248, 238)


def _stamp_sun(img, label, cx, cy, r, inst):
    """Disc plus eight rays, as one exact mask so the instance has no holes."""
    W, H = img.size
    yy, xx = np.ogrid[:H, :W]
    dx, dy = xx - cx, yy - cy
    rad = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    m = (rad <= 0.60 * r) | ((rad >= 0.72 * r) & (rad <= r) & (np.cos(8 * ang) > 0.45))
    a = np.array(img); a[m] = SUN_RGB; img.paste(Image.fromarray(a))
    label[m, 0] = C_SUN
    label[m, 1] = inst


def _stamp_moon(img, label, cx, cy, r, inst):
    """Crescent: a disc with an offset disc removed. Masked, not over-painted,
    so no pixel is ever left classed as background while still carrying the
    moon's instance id."""
    W, H = img.size
    yy, xx = np.ogrid[:H, :W]
    big = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    cut = (xx - (cx + 0.40 * r)) ** 2 + (yy - (cy - 0.12 * r)) ** 2 <= (0.84 * r) ** 2
    m = big & ~cut
    a = np.array(img); a[m] = MOON_RGB; img.paste(Image.fromarray(a))
    label[m, 0] = C_MOON
    label[m, 1] = inst


def _sign_centre(edge, ox, oy):
    """Midpoint of the shared edge: on the grid line between the two cells."""
    (r0, c0), (r1, c1) = edge["cells"]
    if edge["orientation"] == "h":
        return ox + (c0 + 1) * CELL, oy + (r0 + 0.5) * CELL
    return ox + (c0 + 0.5) * CELL, oy + (r0 + 1) * CELL


def render(state: Dict, puzzle_id: str = "tango_000000",
           render_style: str = "clean") -> Tuple[Image.Image, np.ndarray, SceneAnn]:
    n = state["n"]
    ox = oy = CELL
    W = H = CELL * (n + 2)

    img = Image.new("RGB", (W, H), (255, 255, 255))
    label = np.zeros((H, W, 2), np.int32)
    fill_rect(img, label, [ox, oy, ox + n * CELL, oy + n * CELL], CELL_RGB, C_CELL)
    grid_lines(img, label, ox, oy, n, n, CELL, (175, 165, 150), C_LINE, 1)
    for i in (0, n):
        fill_rect(img, label, [ox + i * CELL - 2, oy, ox + i * CELL + 2, oy + n * CELL], (90, 80, 65), C_LINE)
        fill_rect(img, label, [ox, oy + i * CELL - 2, ox + n * CELL, oy + i * CELL + 2], (90, 80, 65), C_LINE)

    scene = SceneAnn(puzzle_id=puzzle_id, task="tango", width=W, height=H,
                     state=state, classes=CLASSES, seed=state.get("seed"),
                     render_style=render_style)
    inst = 0

    # given state: a revealed subset of the solution
    for gv in state.get("givens", []):
        inst += 1
        r, c = gv["cell"]
        cx, cy = ox + (c + 0.5) * CELL, oy + (r + 0.5) * CELL
        if gv["value"]:
            _stamp_sun(img, label, cx, cy, CELL * 0.33, inst)
            cls, name = C_SUN, "sun"
        else:
            _stamp_moon(img, label, cx, cy, CELL * 0.31, inst)
            cls, name = C_MOON, "moon"
        scene.objects.append(ObjectAnn(f"o{inst}", cls, name, [0, 0, 0, 0], inst,
                                       {"cell": [r, c], "symbol": name}))

    # constraint layer: the edge signs, whose referent is a PAIR of cells
    for e in state["edges"]:
        inst += 1
        cx, cy = _sign_centre(e, ox, oy)
        pad = CELL * 0.20
        fill_rect(img, label, [cx - pad, cy - pad, cx + pad, cy + pad], CELL_RGB, C_CELL, 0)
        eq = e["kind"] == "eq"
        cls, name = (C_EQ, "eq_sign") if eq else (C_NEQ, "neq_sign")
        colour = (30, 120, 75) if eq else (175, 40, 50)
        stamp_text(img, label, (int(cx), int(cy)), "=" if eq else "x", FONT, colour, cls, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", cls, name, [0, 0, 0, 0], inst,
                                       {"cells": [list(e["cells"][0]), list(e["cells"][1])],
                                        "orientation": e["orientation"], "kind": e["kind"]}))

    return img, label, scene


def expected_thing_count(state: Dict) -> int:
    return len(state.get("givens", [])) + len(state["edges"])


def decode_state(label: np.ndarray, scene: SceneAnn) -> Dict:
    """
    Round trip: each revealed symbol must decode back to its own cell, and each
    sign must decode to the boundary between exactly the two cells it names.
    """
    st = dict(scene.state)
    ox = oy = CELL
    inst = label[:, :, 1]

    for o in scene.things():
        ys, xs = np.nonzero(inst == o.instance_id)
        if xs.size == 0:
            st["_decode_error"] = f"{o.id} missing from the mask"
            continue
        fx, fy = (xs.mean() - ox) / CELL, (ys.mean() - oy) / CELL

        if o.class_id in (C_SUN, C_MOON):
            r, c = int(fy), int(fx)
            if [r, c] != list(o.attrs["cell"]):
                st["_decode_error"] = f"{o.id} ({o.class_name}) decoded at cell ({r},{c})"
            continue

        # a sign sits on a boundary: one fractional coordinate lands on an integer
        (r0, c0), (r1, c1) = o.attrs["cells"]
        if o.attrs["orientation"] == "h":
            ok = abs(fx - (c0 + 1)) < 0.35 and int(fy) == r0
        else:
            ok = abs(fy - (r0 + 1)) < 0.35 and int(fx) == c0
        if not ok:
            st["_decode_error"] = (f"{o.id} ({o.class_name}) between ({r0},{c0}) and "
                                   f"({r1},{c1}) decoded at ({fy:.2f},{fx:.2f})")
    return st
