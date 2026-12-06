"""
Maze renderer. render(state, puzzle_id, render_style) -> (image, label, scene).

render_style:
    "clean"                  digital style: purple checkered border, navy field,
                             white walls, green start disc, green goal ring, red bombs
    "sketch_L0" .. "sketch_L3"
                             the same maze drawn by hand at four skill levels
                             (see renderers/sketch_style.py). Ink on paper.

Both paths emit identical object inventories -- one instance per maximal
horizontal/vertical wall run, plus start, goal and bombs -- so annotations,
validation and decode_state work unchanged. The hand-drawn path perturbs only
stroke APPEARANCE; every object stays anchored to its ground-truth location.

Note: the sketch path deliberately uses an ink-on-paper palette, the same for
all four skill levels. Comparisons WITHIN hand_drawn/ therefore isolate skill;
comparing hand_drawn/ against clean/ also includes the palette change, so use
L0_professional, not clean/, as the control for the skill axis.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.sketch_style import SKILLS, SketchPainter, is_sketch_style, jitter_centre

SUPPORTS_SKETCH = True

# ---- clean palette -------------------------------------------------------
BORDER_A = (98, 0, 173)
BORDER_B = (140, 40, 210)
FIELD = (26, 6, 61)
WALL = (255, 255, 255)
GREEN = (30, 200, 100)
BOMB = (235, 60, 60)

# ---- hand-drawn palette --------------------------------------------------
PAPER = (248, 245, 236)
INK = (35, 35, 48)
INK_GREEN = (30, 150, 70)
INK_RED = (205, 45, 45)
PENCIL = (120, 120, 130)

# ---- classes -------------------------------------------------------------
C_BG, C_CORRIDOR, C_WALL_H, C_WALL_V, C_START, C_GOAL, C_BOMB, C_STRAY = 0, 1, 2, 3, 4, 5, 6, 7

CLASSES = [
    ClassDef(C_BG,       "border",          False, BORDER_A),
    ClassDef(C_CORRIDOR, "corridor",        False, (60, 40, 120)),
    ClassDef(C_WALL_H,   "wall_horizontal", True,  (255, 210, 60)),
    ClassDef(C_WALL_V,   "wall_vertical",   True,  (60, 200, 255)),
    ClassDef(C_START,    "start",           True,  (0, 255, 120)),
    ClassDef(C_GOAL,     "goal",            True,  (0, 200, 255)),
    ClassDef(C_BOMB,     "bomb",            True,  (255, 70, 70)),
    ClassDef(C_STRAY,    "stray_mark",      False, (200, 200, 200)),   # hand-drawn only
]

CELL = 64
WALLT = 16
BORDER = 18
TILE = 18
SKETCH_PEN = 9          # ink line width for hand-drawn walls

N, E, S, W = 1, 2, 4, 8

R_START, R_GOAL, R_BOMB = 22, 24, 18


def _px(c: int, r: int) -> Tuple[int, int]:
    return BORDER + c * CELL, BORDER + r * CELL


# ---- wall runs (shared by both render paths) -----------------------------
def _h_wall_at(cell, rows, br, c):
    if br == 0 or br == rows:
        return True
    return not (cell[br][c] & N)


def _v_wall_at(cell, cols, bc, r):
    if bc == 0 or bc == cols:
        return True
    return not (cell[r][bc] & W)


def wall_runs(state: Dict):
    cols, rows, cell = state["cols"], state["rows"], state["cell"]
    h_runs = []
    for br in range(rows + 1):
        c = 0
        while c < cols:
            if _h_wall_at(cell, rows, br, c):
                c0 = c
                while c < cols and _h_wall_at(cell, rows, br, c):
                    c += 1
                h_runs.append({"boundary_row": br, "c0": c0, "c1": c - 1, "length_cells": c - c0})
            else:
                c += 1
    v_runs = []
    for bc in range(cols + 1):
        r = 0
        while r < rows:
            if _v_wall_at(cell, cols, bc, r):
                r0 = r
                while r < rows and _v_wall_at(cell, cols, bc, r):
                    r += 1
                v_runs.append({"boundary_col": bc, "r0": r0, "r1": r - 1, "length_cells": r - r0})
            else:
                r += 1
    return h_runs, v_runs


def _h_rect(run, rows, Hpx):
    br = run["boundary_row"]
    x0, x1 = BORDER + run["c0"] * CELL, BORDER + (run["c1"] + 1) * CELL - 1
    if br == 0:
        y0, y1 = BORDER, BORDER + WALLT - 1
    elif br == rows:
        y0, y1 = Hpx - BORDER - WALLT, Hpx - BORDER - 1
    else:
        y = BORDER + br * CELL
        y0, y1 = y - WALLT // 2, y + WALLT // 2 - 1
    return [x0, y0, x1, y1]


def _v_rect(run, cols, Wpx):
    bc = run["boundary_col"]
    y0, y1 = BORDER + run["r0"] * CELL, BORDER + (run["r1"] + 1) * CELL - 1
    if bc == 0:
        x0, x1 = BORDER, BORDER + WALLT - 1
    elif bc == cols:
        x0, x1 = Wpx - BORDER - WALLT, Wpx - BORDER - 1
    else:
        x = BORDER + bc * CELL
        x0, x1 = x - WALLT // 2, x + WALLT // 2 - 1
    return [x0, y0, x1, y1]


def _h_run_attrs(run):
    return {"boundary_row": run["boundary_row"], "col_start": run["c0"],
            "col_end": run["c1"], "length_cells": run["length_cells"]}


def _v_run_attrs(run):
    return {"boundary_col": run["boundary_col"], "row_start": run["r0"],
            "row_end": run["r1"], "length_cells": run["length_cells"]}


# ---- entry point ---------------------------------------------------------
def render(state: Dict, puzzle_id: str = "maze_000000",
           render_style: str = "clean") -> Tuple[Image.Image, np.ndarray, SceneAnn]:
    if is_sketch_style(render_style):
        return _render_sketch(state, puzzle_id, render_style)
    return _render_clean(state, puzzle_id)


# ---- clean path (unchanged behaviour) ------------------------------------
def _render_clean(state, puzzle_id):
    cols, rows = state["cols"], state["rows"]
    Wpx, Hpx = cols * CELL + 2 * BORDER, rows * CELL + 2 * BORDER
    img = Image.new("RGB", (Wpx, Hpx), BORDER_A)
    d = ImageDraw.Draw(img)
    label = np.zeros((Hpx, Wpx, 2), dtype=np.int32)

    for y in range(0, Hpx, TILE):
        for x in range(0, Wpx, TILE):
            if ((x // TILE) + (y // TILE)) % 2 == 0:
                d.rectangle([x, y, x + TILE - 1, y + TILE - 1], fill=BORDER_B)
    d.rectangle([BORDER, BORDER, Wpx - BORDER - 1, Hpx - BORDER - 1], fill=FIELD)
    label[BORDER:Hpx - BORDER, BORDER:Wpx - BORDER, 0] = C_CORRIDOR

    scene = SceneAnn(puzzle_id=puzzle_id, task="maze", width=Wpx, height=Hpx, state=state,
                     classes=CLASSES, seed=state.get("seed"), render_style="clean")
    inst = 0

    def wall_rect(box, cid, iid):
        d.rectangle(box, fill=WALL)
        x0, y0, x1, y1 = box
        label[y0:y1 + 1, x0:x1 + 1, 0] = cid
        label[y0:y1 + 1, x0:x1 + 1, 1] = iid

    h_runs, v_runs = wall_runs(state)
    for run in h_runs:
        inst += 1
        box = _h_rect(run, rows, Hpx)
        wall_rect(box, C_WALL_H, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_WALL_H, "wall_horizontal", list(box), inst, _h_run_attrs(run)))
    for run in v_runs:
        inst += 1
        box = _v_rect(run, cols, Wpx)
        wall_rect(box, C_WALL_V, inst)
        scene.objects.append(ObjectAnn(f"o{inst}", C_WALL_V, "wall_vertical", list(box), inst, _v_run_attrs(run)))

    def stamp(cx, cy, rad, kind):
        nonlocal inst
        inst += 1
        yy, xx = np.ogrid[:Hpx, :Wpx]
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        if kind == "goal":
            m = (dist2 <= rad ** 2) & (dist2 >= (rad - 7) ** 2); col, cid = GREEN, C_GOAL
        elif kind == "start":
            m = dist2 <= rad ** 2; col, cid = GREEN, C_START
        else:
            m = dist2 <= rad ** 2; col, cid = BOMB, C_BOMB
        a = np.array(img); a[m] = col; img.paste(Image.fromarray(a))
        label[m, 0] = cid; label[m, 1] = inst
        return inst

    _place_markers(state, scene, stamp)
    return img, label, scene


def _place_markers(state, scene, stamp):
    sc, sr = state["start"]; x, y = _px(sc, sr)
    i = stamp(x + CELL // 2, y + CELL // 2, R_START, "start")
    scene.objects.append(ObjectAnn(f"o{i}", C_START, "start", [0, 0, 0, 0], i, {"cell": [sc, sr]}))
    gc, gr = state["goal"]; x, y = _px(gc, gr)
    i = stamp(x + CELL // 2, y + CELL // 2, R_GOAL, "goal")
    scene.objects.append(ObjectAnn(f"o{i}", C_GOAL, "goal", [0, 0, 0, 0], i, {"cell": [gc, gr]}))
    for bc, br in state["bombs"]:
        x, y = _px(bc, br)
        i = stamp(x + CELL // 2, y + CELL // 2, R_BOMB, "bomb")
        scene.objects.append(ObjectAnn(f"o{i}", C_BOMB, "bomb", [0, 0, 0, 0], i, {"cell": [bc, br]}))


# ---- hand-drawn path -----------------------------------------------------
def _render_sketch(state, puzzle_id, render_style):
    skill = SKILLS[render_style]
    rng = np.random.default_rng(int(state.get("seed", 0)) * 7919 + list(SKILLS).index(render_style))

    cols, rows = state["cols"], state["rows"]
    Wpx, Hpx = cols * CELL + 2 * BORDER, rows * CELL + 2 * BORDER
    img = Image.new("RGB", (Wpx, Hpx), PAPER)
    label = np.zeros((Hpx, Wpx, 2), dtype=np.int32)
    label[BORDER:Hpx - BORDER, BORDER:Wpx - BORDER, 0] = C_CORRIDOR

    scene = SceneAnn(puzzle_id=puzzle_id, task="maze", width=Wpx, height=Hpx, state=state,
                     classes=CLASSES, seed=state.get("seed"), render_style=render_style)
    painter = SketchPainter(img, label, skill, rng)

    # overshoot may never reach half a corridor: it must not seal a passage
    overshoot_cap = (CELL - SKETCH_PEN) / 2 - 4
    # sideways wobble/bow capped well inside half a corridor for the same reason
    max_side = (CELL - SKETCH_PEN) / 2 * 0.45
    inst = 0

    # Markers are drawn BEFORE walls so wall ink is never painted over: the
    # walls define the puzzle and must stay fully visible. A marker partly
    # overlapped by a wall line remains recoverable (centroid stays in-cell).
    def stamp(cx, cy, rad, kind):
        nonlocal inst
        inst += 1
        cx, cy = jitter_centre(cx, cy, CELL, rad, skill, rng)
        if kind == "goal":
            painter.ring(cx, cy, rad - 3, 6, INK_GREEN, C_GOAL, inst, allow_gap=True)
        elif kind == "start":
            painter.blob(cx, cy, rad, INK_GREEN, C_START, inst)
        else:
            painter.blob(cx, cy, rad, INK_RED, C_BOMB, inst, outline=INK, outline_w=3)
        return inst

    _place_markers(state, scene, stamp)

    h_runs, v_runs = wall_runs(state)
    # Frame walls sit ON the field boundary, like interior walls sit on cell
    # boundaries, so every wall has the same clearance (half a cell) from the
    # nearest cell centre. Insetting them would let their wobble reach into
    # the first row/column.
    x_left, x_right = BORDER, Wpx - BORDER
    y_top, y_bot = BORDER, Hpx - BORDER

    for run in h_runs:
        inst += 1
        br = run["boundary_row"]
        y = y_top if br == 0 else (y_bot if br == rows else BORDER + br * CELL)
        x0 = BORDER + run["c0"] * CELL
        x1 = BORDER + (run["c1"] + 1) * CELL
        x0 = max(x0, x_left) if run["c0"] == 0 else x0
        x1 = min(x1, x_right) if run["c1"] == cols - 1 else x1
        painter.line((x0, y), (x1, y), SKETCH_PEN, INK, C_WALL_H, inst, overshoot_cap, max_side)
        scene.objects.append(ObjectAnn(f"o{inst}", C_WALL_H, "wall_horizontal", [0, 0, 0, 0], inst, _h_run_attrs(run)))

    for run in v_runs:
        inst += 1
        bc = run["boundary_col"]
        x = x_left if bc == 0 else (x_right if bc == cols else BORDER + bc * CELL)
        y0 = BORDER + run["r0"] * CELL
        y1 = BORDER + (run["r1"] + 1) * CELL
        y0 = max(y0, y_top) if run["r0"] == 0 else y0
        y1 = min(y1, y_bot) if run["r1"] == rows - 1 else y1
        painter.line((x, y0), (x, y1), SKETCH_PEN, INK, C_WALL_V, inst, overshoot_cap, max_side)
        scene.objects.append(ObjectAnn(f"o{inst}", C_WALL_V, "wall_vertical", [0, 0, 0, 0], inst, _v_run_attrs(run)))

    # stray marks: thin, empty corridor cells only, STUFF class
    occupied = {tuple(state["start"]), tuple(state["goal"])} | {tuple(b) for b in state["bombs"]}
    free_cells = [(c, r) for r in range(rows) for c in range(cols) if (c, r) not in occupied]
    for _ in range(min(skill.scribbles, len(free_cells))):
        c, r = free_cells[int(rng.integers(len(free_cells)))]
        x, y = _px(c, r)
        painter.scribble(x + CELL / 2, y + CELL / 2, 6, PENCIL, C_STRAY)

    painter.finish()
    return img, label, scene


# ---- round trip & counts -------------------------------------------------
def decode_state(label: np.ndarray, scene: SceneAnn) -> Dict:
    """Reads start / goal / bomb cells back out of the mask (walls ignored here)."""
    st = dict(scene.state)
    inst, cls = label[:, :, 1], label[:, :, 0]
    found = {C_START: [], C_GOAL: [], C_BOMB: []}
    for iid in np.unique(inst):
        if iid == 0:
            continue
        m = inst == iid
        cid = int(np.unique(cls[m])[0])
        if cid not in found:
            continue
        ys, xs = np.nonzero(m)
        found[cid].append([int((xs.mean() - BORDER) // CELL), int((ys.mean() - BORDER) // CELL)])
    st["start"] = found[C_START][0] if found[C_START] else None
    st["goal"] = found[C_GOAL][0] if found[C_GOAL] else None
    st["bombs"] = sorted(found[C_BOMB])
    return st


def expected_thing_count(state: Dict) -> int:
    h, v = wall_runs(state)
    return len(h) + len(v) + 2 + len(state["bombs"])


# ---- legibility gate -----------------------------------------------------
def check_topology(label: np.ndarray, state: Dict) -> List[str]:
    """
    Content-preservation check for hand-drawn mazes.

    For every pair of adjacent cells, sample the segment between their
    centres. It must cross wall ink if and only if the ground truth says the
    passage between them is closed. A mismatch means the drawing changed the
    maze itself -- a wall bowed or overshot and sealed a corridor, or a wall
    failed to reach across a passage -- so the image no longer shows the
    puzzle its annotation describes. Such samples must be dropped, not kept.
    """
    cols, rows, cell = state["cols"], state["rows"], state["cell"]
    cls = label[:, :, 0]
    wall = (cls == C_WALL_H) | (cls == C_WALL_V)
    H, Wd = wall.shape
    errs = []

    def crosses(c0, r0, c1, r1):
        x0, y0 = BORDER + c0 * CELL + CELL / 2, BORDER + r0 * CELL + CELL / 2
        x1, y1 = BORDER + c1 * CELL + CELL / 2, BORDER + r1 * CELL + CELL / 2
        for t in np.linspace(0, 1, 2 * CELL):
            x, y = int(round(x0 + t * (x1 - x0))), int(round(y0 + t * (y1 - y0)))
            if 0 <= y < H and 0 <= x < Wd and wall[y, x]:
                return True
        return False

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                closed = not (cell[r][c] & E)
                if crosses(c, r, c + 1, r) != closed:
                    errs.append(f"passage ({c},{r})-({c+1},{r}) {'sealed' if not closed else 'opened'} by drawing")
            if r + 1 < rows:
                closed = not (cell[r][c] & S)
                if crosses(c, r, c, r + 1) != closed:
                    errs.append(f"passage ({c},{r})-({c},{r+1}) {'sealed' if not closed else 'opened'} by drawing")
    return errs


# common name used by scripts/build.py
check_legibility = check_topology
