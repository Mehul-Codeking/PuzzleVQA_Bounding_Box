"""
Bbox derivation from the in-memory label array.

Renderers produce ONE label array of shape (H, W, 2):
    [:, :, 0] = class_id
    [:, :, 1] = instance_id   (0 for stuff / background)

Bounding boxes and pixel areas are derived here from that array. The array is
kept in memory only (validation, perturbation warping, bbox recomputation);
mask PNGs are no longer written to disk.
"""
from __future__ import annotations
from typing import List
import numpy as np

from .spec import SceneAnn


def bbox_from_mask(mask: np.ndarray) -> List[int]:
    """Tight [x0, y0, x1, y1] (x1/y1 exclusive) of a boolean mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def fill_boxes_and_areas(scene: SceneAnn, label: np.ndarray) -> SceneAnn:
    """
    Recompute every thing-object's bbox and area from the actual rendered
    pixels. This is what makes the boxes *tight* around the drawn shape rather
    than the whole grid cell -- and it is the step that catches a renderer that
    drew an object in the wrong place.
    """
    inst_plane = label[:, :, 1]
    for obj in scene.objects:
        if obj.instance_id is None:
            continue
        m = inst_plane == obj.instance_id
        obj.bbox = bbox_from_mask(m)
        obj.area_px = int(m.sum())
    return scene

