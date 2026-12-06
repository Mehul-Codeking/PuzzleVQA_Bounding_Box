from __future__ import annotations
import os
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Bundled with the repo (renderers/fonts/, DejaVu licence in LICENSE_DEJAVU) so every
# machine renders the same glyphs. Without it, macOS / Windows fell back to Pillow's
# 5x8 px bitmap font and digits came out unreadably small.
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
FONT_PATH = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
FONT_PATH_REGULAR = os.path.join(FONT_DIR, "DejaVuSans.ttf")
_F: Dict[int, ImageFont.FreeTypeFont] = {}

def font(size):
    if size not in _F:
        _F[size] = ImageFont.truetype(FONT_PATH, size)      # fail loudly, never fall back
    return _F[size]

def fill_rect(img, label, box, color, class_id, instance_id=0):
    ImageDraw.Draw(img).rectangle(box, fill=color)
    x0, y0, x1, y1 = [int(v) for v in box]
    label[y0:y1 + 1, x0:x1 + 1, 0] = class_id
    label[y0:y1 + 1, x0:x1 + 1, 1] = instance_id

def stamp_text(img, label, center, text, size, color, class_id, instance_id=0):
    W, H = img.size
    layer = Image.new("L", (W, H), 0)
    ImageDraw.Draw(layer).text(center, text, fill=255, font=font(size), anchor="mm")
    m = np.array(layer) > 96
    if not m.any(): return (0, 0, 0, 0)
    a = np.array(img); a[m] = color; img.paste(Image.fromarray(a))
    label[m, 0] = class_id
    if instance_id: label[m, 1] = instance_id
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

def stamp_disc(img, label, center, radius, color, class_id, instance_id=0):
    W, H = img.size; cx, cy = center
    yy, xx = np.ogrid[:H, :W]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    a = np.array(img); a[m] = color; img.paste(Image.fromarray(a))
    label[m, 0] = class_id
    if instance_id: label[m, 1] = instance_id

def stamp_polygon(img, label, points, color, class_id, instance_id=0):
    W, H = img.size
    layer = Image.new("L", (W, H), 0); ImageDraw.Draw(layer).polygon(list(points), fill=255)
    m = np.array(layer) > 128
    a = np.array(img); a[m] = color; img.paste(Image.fromarray(a))
    label[m, 0] = class_id
    if instance_id: label[m, 1] = instance_id

def grid_lines(img, label, ox, oy, cols, rows, cell, color, class_id, width=1):
    d = ImageDraw.Draw(img)
    for c in range(cols + 1):
        x = ox + c * cell
        d.rectangle([x - width // 2, oy, x + width // 2, oy + rows * cell], fill=color)
        sl = (slice(oy, oy + rows * cell + 1), slice(max(0, x - width // 2), x + width // 2 + 1))
        label[sl[0], sl[1], 0] = class_id; label[sl[0], sl[1], 1] = 0
    for r in range(rows + 1):
        y = oy + r * cell
        d.rectangle([ox, y - width // 2, ox + cols * cell, y + width // 2], fill=color)
        sl = (slice(max(0, y - width // 2), y + width // 2 + 1), slice(ox, ox + cols * cell + 1))
        label[sl[0], sl[1], 0] = class_id; label[sl[0], sl[1], 1] = 0

def region_borders(img, label, ox, oy, regions, cell, color, class_id, width=5):
    rows, cols = len(regions), len(regions[0]); d = ImageDraw.Draw(img); h = width // 2
    def band(box):
        d.rectangle(box, fill=color); x0, y0, x1, y1 = [int(v) for v in box]
        label[y0:y1 + 1, x0:x1 + 1, 0] = class_id; label[y0:y1 + 1, x0:x1 + 1, 1] = 0
    for r in range(rows):
        for c in range(cols):
            x, y = ox + c * cell, oy + r * cell
            if r == 0 or regions[r - 1][c] != regions[r][c]: band([x - h, y - h, x + cell + h, y + h])
            if r == rows - 1: band([x - h, y + cell - h, x + cell + h, y + cell + h])
            if c == 0 or regions[r][c - 1] != regions[r][c]: band([x - h, y - h, x + h, y + cell + h])
            if c == cols - 1: band([x + cell - h, y - h, x + cell + h, y + cell + h])

def region_edges(regions):
    """Unit-grid segments where adjacent cells differ in region (incl. outer frame).
    Returns list of ((c0,r0),(c1,r1)) grid-corner coordinates."""
    rows, cols = len(regions), len(regions[0]); segs = []
    for r in range(rows + 1):
        for c in range(cols):
            if r == 0 or r == rows or regions[r - 1][c] != regions[r][c]:
                segs.append(((c, r), (c + 1, r)))
    for c in range(cols + 1):
        for r in range(rows):
            if c == 0 or c == cols or regions[r][c - 1] != regions[r][c]:
                segs.append(((c, r), (c, r + 1)))
    return segs
