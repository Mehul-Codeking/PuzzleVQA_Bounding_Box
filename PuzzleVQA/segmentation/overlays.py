"""
Human-readable overlays for spot-checking. Three styles, matching the
reference figures:

  "bbox"    axis-aligned rectangles per thing
  "outline" thin class-coloured contour hugging each object silhouette
  "filled"  translucent class-coloured fill over every region (panoptic look)

These are QA artefacts, not dataset content -- the dataset ships the raw image
plus the mask PNGs.
"""
from __future__ import annotations
from typing import Literal
import numpy as np
from PIL import Image, ImageDraw

from .spec import SceneAnn

Style = Literal["bbox", "outline", "filled"]


def _contour(mask: np.ndarray) -> np.ndarray:
    """1px boundary of a boolean mask, via 4-neighbour erosion difference."""
    m = mask
    e = np.ones_like(m)
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return m & ~e


def overlay(
    img: Image.Image,
    scene: SceneAnn,
    label: np.ndarray,
    style: Style = "bbox",
    thickness: int = 3,
    alpha: float = 0.45,
) -> Image.Image:
    out = img.convert("RGB").copy()
    arr = np.array(out).astype(np.float32)
    inst_plane = label[:, :, 1]
    cls_plane = label[:, :, 0]

    if style == "filled":
        for c in scene.classes:
            m = cls_plane == c.class_id
            if not m.any():
                continue
            col = np.array(c.color, dtype=np.float32)
            arr[m] = arr[m] * (1 - alpha) + col * alpha
        return Image.fromarray(arr.astype(np.uint8))

    if style == "outline":
        for o in scene.things():
            c = scene.class_by_id(o.class_id)
            if c is None:
                continue
            m = inst_plane == o.instance_id
            if not m.any():
                continue
            band = _contour(m)
            for _ in range(max(0, thickness - 1)):
                grown = band.copy()
                grown[1:, :] |= band[:-1, :]
                grown[:-1, :] |= band[1:, :]
                grown[:, 1:] |= band[:, :-1]
                grown[:, :-1] |= band[:, 1:]
                band = grown & m
            arr[band] = np.array(c.color, dtype=np.float32)
        return Image.fromarray(arr.astype(np.uint8))

    # bbox
    out = Image.fromarray(arr.astype(np.uint8))
    d = ImageDraw.Draw(out)
    for o in scene.things():
        c = scene.class_by_id(o.class_id)
        col = tuple(c.color) if c else (255, 0, 0)
        x0, y0, x1, y1 = o.bbox
        d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=col, width=thickness)
    return out


def contact_sheet(images, cols: int = 4, pad: int = 8, bg=(255, 255, 255)) -> Image.Image:
    """Grid of thumbnails so a whole batch can be scanned in one look."""
    if not images:
        raise ValueError("no images")
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + pad * (cols + 1), rows * h + pad * (rows + 1)), bg)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        sheet.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    return sheet
