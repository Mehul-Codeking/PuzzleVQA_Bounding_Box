"""
Renders the NL Navigation landmark graph as a node-link diagram, using the
grid positions implied by the cardinal-direction edges (north/south/east/west)
that the text prompt describes. This is the "genuine diagram of the problem
structure" option discussed earlier for tasks with no natural photographic
form (same category as Crypto/Knights&Knaves) — not a fake visualization,
since the positions come directly from the puzzle's own directional
constraints, not an arbitrary layout.

IMPORTANT DESIGN CHOICE: whether to show this to the model as a *replacement*
for the text, or an *accompaniment* to it, changes what's being tested:
  - image + text prompt together -> tests whether a VLM can use the diagram
    as a shortcut/verification aid alongside the sentences (closer to how a
    human would use a mental map).
  - image ONLY (no text sentences) -> a genuinely different task: pure
    graph/shortest-path visual reasoning, with no NL parsing step at all.
Recommend keeping BOTH the text prompt and this image in the VQA row
(store the text in `question`, per the schema), so the task stays anchored
to the original NL Navigation skill (graph-construction-from-language) while
adding the image as a visual aid, not a silent task substitution.
"""
from __future__ import annotations
from typing import Dict, List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
from renderers.grid_base import FONT_PATH, FONT_PATH_REGULAR

CELL_PX = 90
NODE_R = 28
MARGIN = 60


def render(
        positions: Dict[str, Tuple[int, int]],
        edges: List[Tuple[str, str, str]],
        start: str,
        target: str,
        path: Optional[List[str]],
        highlight_path: bool = True, 
) -> Image.Image:
    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    def to_px(name: str) -> tuple[int, int]:
        gx, gy = positions[name]
        px = MARGIN + (gx - min_x) * CELL_PX
        py = MARGIN + (gy - min_y) * CELL_PX
        return px, py

    canvas_w = MARGIN * 2 + (max_x - min_x) * CELL_PX
    canvas_h = MARGIN * 2 + (max_y - min_y) * CELL_PX
    img = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(FONT_PATH_REGULAR, 15)
        font_bold = ImageFont.truetype(FONT_PATH, 15)
    except Exception:
        font = font_bold = ImageFont.load_default()

    path_edges = set()
    if path and highlight_path:
        for a, b in zip(path, path[1:]):
            path_edges.add(frozenset((a, b)))

    # edges first (so nodes draw on top)
    for a, b, direction in edges:
        ax, ay = to_px(a)
        bx, by = to_px(b)
        is_on_path = frozenset((a, b)) in path_edges
        color = "#0074D9" if is_on_path else "#AAAAAA"
        width = 4 if is_on_path else 2 
        draw.line([(ax, ay), (bx, by)], fill=color, width=width)

    # nodes
    for name in positions:
        px, py = to_px(name)
        if name == start:
            fill = "#2ECC40"
        elif name == target:
            fill = "#FF4136"
        else:
            fill = "#DDDDDD"
        draw.ellipse([px - NODE_R, py - NODE_R, px + NODE_R, py + NODE_R], fill=fill, outline="black", width=2)
        draw.text((px, py - NODE_R - 12), name, fill="black", font=font_bold, anchor="mm")

    return img