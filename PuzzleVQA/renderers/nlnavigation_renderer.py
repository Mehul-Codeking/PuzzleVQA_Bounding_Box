"""
NL Navigation renderer: node-link diagram. Landmark nodes are things; edges are
stuff. Node positions follow the puzzle's cardinal-direction constraints.

sketch_L0..L3: hand-drawn edges and node circles. Node centres drift within
their own grid slot and edges are drawn to the DRIFTED centres, so every edge
still connects the right two nodes.

Known limitation: landmark NAMES stay printed text in the hand-drawn style.
The glyph library has digits, not a handwritten alphabet; handwritten words
need a real stroke source (option B, or an online-handwriting dataset).
"""
from __future__ import annotations
from typing import Dict
import numpy as np
from PIL import Image, ImageDraw
from segmentation.spec import SceneAnn, ObjectAnn, ClassDef
from renderers.grid_base import stamp_disc, font
from renderers.sketch_style import SKILLS, SketchPainter, is_sketch_style, skill_rng, jitter_centre, PAPER, INK

SUPPORTS_SKETCH = True
C_BG, C_EDGE, C_NODE, C_START, C_TARGET, C_TEXT = 0, 1, 2, 3, 4, 5
CLASSES = [ClassDef(C_BG, "background", False, (250, 250, 250)), ClassDef(C_EDGE, "edge", False, (160, 160, 160)),
           ClassDef(C_NODE, "node", True, (120, 130, 200)), ClassDef(C_START, "start_node", True, (30, 190, 100)),
           ClassDef(C_TARGET, "target_node", True, (230, 60, 60)), ClassDef(C_TEXT, "label_text", False, (40, 40, 40))]
STEP, MARGIN, RADIUS = 120, 70, 30
NODE_NAME = {C_NODE: "node", C_START: "start_node", C_TARGET: "target_node"}


def _geometry(state):
    pos = {k: tuple(v) for k, v in state["positions"].items()}
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    minx, miny = min(xs), min(ys)
    W, H = (max(xs) - minx) * STEP + 2 * MARGIN, (max(ys) - miny) * STEP + 2 * MARGIN
    px = {k: (MARGIN + (x - minx) * STEP, MARGIN + (y - miny) * STEP) for k, (x, y) in pos.items()}
    return pos, px, W, H


def _kind(name, state):
    if name == state["start"]:
        return C_START, (30, 190, 100)
    if name == state["target"]:
        return C_TARGET, (230, 60, 60)
    return C_NODE, (220, 222, 235)


def render(state: Dict, puzzle_id="nlnavigation_000000", render_style="clean"):
    pos, px, W, H = _geometry(state)
    sketch = is_sketch_style(render_style)
    img = Image.new("RGB", (W, H), PAPER if sketch else (255, 255, 255)); label = np.zeros((H, W, 2), np.int32)
    scene = SceneAnn(puzzle_id, "nlnavigation", W, H, state, classes=CLASSES, seed=state.get("seed"), render_style=render_style)
    names = sorted(pos)
    if sketch:
        skill, rng = SKILLS[render_style], skill_rng(state, render_style)
        p = SketchPainter(img, label, skill, rng)
        centre = {nm: jitter_centre(*px[nm], STEP, RADIUS, skill, rng) for nm in names}
        for a, b, _ in state["edges"]:
            p.path([centre[a], centre[b]], 4, INK, C_EDGE, 0, amp=1.0, max_side=STEP * 0.10)
        for i, nm in enumerate(names, start=1):
            cid, col = _kind(nm, state)
            p.blob(*centre[nm], RADIUS, col if cid != C_NODE else PAPER, cid, i, outline=INK, outline_w=3)
            scene.objects.append(ObjectAnn(f"o{i}", cid, NODE_NAME[cid], [0, 0, 0, 0], i, {"landmark": nm, "grid": list(pos[nm])}))
        p.finish()
        d = ImageDraw.Draw(img)
        for nm in names:
            cx, cy = centre[nm]; d.text((cx, cy - RADIUS - 14), nm, fill=INK, font=font(15), anchor="mm")
        return img, label, scene
    d = ImageDraw.Draw(img)
    for a, b, _ in state["edges"]:
        d.line([px[a], px[b]], fill=(170, 170, 170), width=5)
        layer = Image.new("L", (W, H), 0); ImageDraw.Draw(layer).line([px[a], px[b]], fill=255, width=5)
        label[np.array(layer) > 128, 0] = C_EDGE
    for i, nm in enumerate(names, start=1):
        cid, col = _kind(nm, state); cx, cy = px[nm]
        stamp_disc(img, label, (cx, cy), RADIUS, col, cid, i)
        d.ellipse([cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS], outline=(40, 40, 40), width=2)
        scene.objects.append(ObjectAnn(f"o{i}", cid, NODE_NAME[cid], [0, 0, 0, 0], i, {"landmark": nm, "grid": list(pos[nm])}))
        d.text((cx, cy - RADIUS - 14), nm, fill=(20, 20, 20), font=font(15), anchor="mm")
    return img, label, scene


def expected_thing_count(state): return len(state["positions"])


def decode_state(label, scene):
    """Every node must sit in its own grid slot, with exactly one start and one target."""
    st = dict(scene.state); inst, cls = label[:, :, 1], label[:, :, 0]
    pos, px, _, _ = _geometry(scene.state); kinds = {C_NODE: 0, C_START: 0, C_TARGET: 0}
    for o in scene.things():
        m = inst == o.instance_id
        if not m.any():
            st["_decode_error"] = f"{o.id} missing"; continue
        kinds[int(np.unique(cls[m])[0])] += 1
        ys, xs = np.nonzero(m); gx, gy = px[o.attrs["landmark"]]
        if abs(xs.mean() - gx) > STEP / 2 or abs(ys.mean() - gy) > STEP / 2:
            st["_decode_error"] = f"{o.attrs['landmark']} drawn outside its grid slot"
    if kinds[C_START] != 1 or kinds[C_TARGET] != 1:
        st["_decode_error"] = "expected exactly one start and one target"
    return st
