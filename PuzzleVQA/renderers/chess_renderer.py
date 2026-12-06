"""
Chess renderer. render(state, puzzle_id, render_style) -> (image, label, scene).

clean              python-chess SVG board; piece masks from the with/without-pieces
                   pixel difference (the one heuristic in the pipeline)
sketch_L0..L3      an artist sketching THIS board: python-chess's square colours in
                   coloured pencil, every piece traced from python-chess's own
                   outlines. Masks come from the strokes actually drawn -- no heuristic.

Class table and geometry (512 px, 64 px squares, a1 bottom-left) are identical
in both paths, so annotations and decode_state are shared.
"""
from __future__ import annotations
from io import BytesIO
from typing import Dict, Tuple

import numpy as np
import chess
import chess.svg
import cairosvg
from PIL import Image

from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.sketch_style import (SKILLS, SketchPainter, is_sketch_style, skill_rng, jitter_centre,
                                    sketch_grid, jitter_path, pencil_fill, PAPER, INK, PENCIL)
from renderers.svg_trace import piece_elements, symbol_for, VIEWBOX

SUPPORTS_SKETCH = True

C_BG, C_LIGHT, C_DARK = 0, 1, 2
PIECE_CLASS_BASE = 3
PIECE_TYPES = ["pawn", "knight", "bishop", "rook", "queen", "king"]
CLASSES = [ClassDef(C_BG, "background", False, (245, 245, 245)),
           ClassDef(C_LIGHT, "light_square", False, (240, 217, 181)),
           ClassDef(C_DARK, "dark_square", False, (181, 136, 99))]
for i, col in enumerate(["white", "black"]):
    for j, pt in enumerate(PIECE_TYPES):
        CLASSES.append(ClassDef(PIECE_CLASS_BASE + i * 6 + j, f"{col}_{pt}", True,
                                (30, 140, 220) if col == "white" else (220, 60, 60)))

SIZE = 512
CELL = SIZE / 8.0


def _class_for(type_name: str) -> int:
    col, pt = type_name.split("_", 1)
    return PIECE_CLASS_BASE + (0 if col == "white" else 1) * 6 + PIECE_TYPES.index(pt)


def _square_labels(label):
    for r in range(8):
        for c in range(8):
            y0, y1, x0, x1 = int(r * CELL), int((r + 1) * CELL), int(c * CELL), int((c + 1) * CELL)
            label[y0:y1, x0:x1, 0] = C_LIGHT if (r + c) % 2 == 0 else C_DARK


def render(state: Dict, puzzle_id: str = "chess_000000",
           render_style: str = "clean") -> Tuple[Image.Image, np.ndarray, SceneAnn]:
    if is_sketch_style(render_style):
        return _render_sketch(state, puzzle_id, render_style)
    return _render_clean(state, puzzle_id)


# ---------------------------------------------------------------- clean
def _png(board):
    svg = chess.svg.board(board, size=SIZE, coordinates=False)
    return Image.open(BytesIO(cairosvg.svg2png(bytestring=svg.encode("utf-8"),
                                               output_width=SIZE, output_height=SIZE))).convert("RGB")


def _render_clean(state, puzzle_id):
    img, empty = _png(chess.Board(state["fen"])), _png(chess.Board.empty())
    label = np.zeros((SIZE, SIZE, 2), dtype=np.int32)
    _square_labels(label)
    diff = np.abs(np.array(img).astype(np.int16) - np.array(empty).astype(np.int16)).sum(axis=2) > 24
    scene = SceneAnn(puzzle_id=puzzle_id, task="chess", width=SIZE, height=SIZE, state=state,
                     classes=CLASSES, seed=state.get("seed"), render_style="clean")
    for i, p in enumerate(state["pieces"], start=1):
        f, rk = p["file"], p["rank"]
        sq = np.zeros((SIZE, SIZE), dtype=bool)
        sq[int((7 - rk) * CELL):int((8 - rk) * CELL), int(f * CELL):int((f + 1) * CELL)] = True
        m = sq & diff
        if not m.any():
            continue
        cid = _class_for(p["type"])
        label[m, 0], label[m, 1] = cid, i
        scene.objects.append(ObjectAnn(f"o{i}", cid, p["type"], [0, 0, 0, 0], i,
                                       {"square": p["square"], "file": f, "rank": rk}))
    return img, label, scene


# ---------------------------------------------------------------- hand-drawn
# An artist SKETCHING THE BOARD WE RENDER: the square colours are python-chess's
# own, laid down in coloured pencil, and every piece is TRACED from the exact
# outlines python-chess draws (renderers/svg_trace.py) -- same silhouette,
# fills, detail lines and painting order. Skill changes only the hand.
LIGHT_SQ = (0xFF, 0xCE, 0x9E)          # chess.svg "square light"
DARK_SQ = (0xD1, 0x8B, 0x47)           # chess.svg "square dark"

# coloured-pencil technique per level: L0 .. L3
_SPACING = [2.6, 3.2, 4.2, 5.4]        # stroke spacing (px): denser = more careful
_ALPHA = [0.85, 0.78, 0.70, 0.62]      # pencil pressure
_BLEED = [0.0, 2.0, 4.5, 8.0]          # px of colouring outside the square
_COVER = [1.00, 0.97, 0.90, 0.80]      # fraction of strokes actually laid down
_ANGLE_JIT = [2, 6, 12, 22]            # per-square change of stroke direction (deg)


def _piece_warp(rng, cx, cy, size, amp):
    """
    ONE smooth random deformation shared by every stroke of a piece: a few
    low-frequency sinusoids over the piece's box. The shape goes crooked the
    way a clumsy hand makes it crooked, but the crown stays on the body --
    parts cannot drift apart, because they all move with the same field.
    """
    comps = []
    for _ in range(3):
        k = rng.uniform(0.6, 1.6) * 2 * np.pi / size          # about one wave across the piece
        th = rng.uniform(0, 2 * np.pi)
        comps.append((k * np.cos(th), k * np.sin(th), rng.uniform(0, 2 * np.pi), rng.normal(0, 1, 2)))

    def w(P):
        X, Y = P[:, 0] - cx, P[:, 1] - cy
        D = np.zeros_like(P)
        for kx, ky, ph, v in comps:
            D += np.sin(kx * X + ky * Y + ph)[:, None] * v
        return P + amp * D / np.sqrt(len(comps))
    return w


def _trace_piece(p, symbol, cx, cy, size, class_id, instance_id):
    """Trace one python-chess piece at (cx, cy) in a square of side `size`."""
    f = p._glyph_xform(cx, cy, size)                 # skill-dependent slant/rotation/scale
    unit = size / 64.0
    warp = _piece_warp(p.rng, cx, cy, size, amp=p.skill.low_freq * 0.55 * unit)
    fine = p.skill.glyph_amp * 0.35 * unit           # small per-stroke tremor on top
    for el in piece_elements(symbol):                # SVG painting order preserved
        for pts, closed in el["subpaths"]:
            P = warp(f(pts / VIEWBOX))
            ext = float(np.ptp(P, axis=0).max()) if len(P) > 1 else 0.0
            # tiny details (the knight's eye) get proportionally less tremor
            J = jitter_path(P, p.skill, p.rng, amp=min(fine, 0.08 * ext)) if ext > 0.5 else P
            if el["fill"] is not None and len(J) > 2:
                m, x0, y0 = p._raster_poly(J)
                if m is not None:
                    p._apply(m, x0, y0, el["fill"], class_id, instance_id)
            if el["stroke"] is not None:
                w = p._width(el["width"] * size / VIEWBOX)
                m, x0, y0 = p._raster_lines([J], [w])
                if m is not None:
                    p._apply(m, x0, y0, el["stroke"], class_id, instance_id)


def _render_sketch(state, puzzle_id, render_style):
    skill = SKILLS[render_style]
    lvl = list(SKILLS).index(render_style)
    rng = skill_rng(state, render_style)
    img = Image.new("RGB", (SIZE, SIZE), PAPER)
    label = np.zeros((SIZE, SIZE, 2), dtype=np.int32)
    _square_labels(label)
    scene = SceneAnn(puzzle_id=puzzle_id, task="chess", width=SIZE, height=SIZE, state=state,
                     classes=CLASSES, seed=state.get("seed"), render_style=render_style)
    p = SketchPainter(img, label, skill, rng)

    # Drawn board inset 3 px so the frame stays on the canvas; labels keep the
    # 64 px grid (at most 3 px away -- far inside any square).
    m = 3
    dc = (SIZE - 2 * m) / 8
    base_angle = rng.uniform(30, 60)                 # one artist, one habitual direction
    for r in range(8):
        for c in range(8):
            dark = (r + c) % 2 == 1
            pencil_fill(p, m + c * dc, m + r * dc, m + (c + 1) * dc, m + (r + 1) * dc,
                        DARK_SQ if dark else LIGHT_SQ,
                        spacing=_SPACING[lvl] * (1.0 if dark else 1.35),
                        angle=base_angle + rng.uniform(-1, 1) * _ANGLE_JIT[lvl],
                        bleed=_BLEED[lvl], width=2, alpha=_ALPHA[lvl], coverage=_COVER[lvl])
    # ruled grid in graphite, frame in ink -- image only; label keeps square classes
    sketch_grid(p, m, m, 8, 8, dc, 1.3, PENCIL, None, thick_pen=1.3)
    sketch_grid(p, m, m, 1, 1, 8 * dc, 3.2, INK, None, thick_pen=3.2)

    for i, pc in enumerate(state["pieces"], start=1):
        f, rk = pc["file"], pc["rank"]
        cx, cy = jitter_centre(m + (f + 0.5) * dc, m + (7 - rk + 0.5) * dc, dc, dc * 0.40, skill, rng)
        cid = _class_for(pc["type"])
        _trace_piece(p, symbol_for(pc["type"]), cx, cy, dc, cid, i)
        scene.objects.append(ObjectAnn(f"o{i}", cid, pc["type"], [0, 0, 0, 0], i,
                                       {"square": pc["square"], "file": f, "rank": rk}))
    p.finish()
    return img, label, scene


# ---------------------------------------------------------------- shared
def expected_thing_count(state: Dict) -> int:
    return len(state["pieces"])


def decode_state(label: np.ndarray, scene: SceneAnn) -> Dict:
    """Rebuild piece placement (type + square) from the mask alone."""
    st = dict(scene.state)
    inst, cls = label[:, :, 1], label[:, :, 0]
    by_id = {c.class_id: c.name for c in scene.classes}
    pieces = []
    for iid in np.unique(inst):
        if iid == 0:
            continue
        mm = inst == iid
        cid = int(np.unique(cls[mm])[0])
        ys, xs = np.nonzero(mm)
        f, rk = int(xs.mean() // CELL), 7 - int(ys.mean() // CELL)
        pieces.append({"square": chess.square_name(chess.square(f, rk)), "type": by_id[cid], "file": f, "rank": rk})
    st["pieces"] = sorted(pieces, key=lambda q: (q["rank"], q["file"]))
    return st
