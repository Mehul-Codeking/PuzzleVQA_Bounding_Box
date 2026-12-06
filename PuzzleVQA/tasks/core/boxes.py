"""
Box format helpers. ONE place decides the answer-box convention.

Annotations store [x0, y0, x1, y1] with x1/y1 EXCLUSIVE (segmentation/spec.py).
The PI's answer format is  <box> x, y, w, h </box>  with (x, y) = top-left.

    w = x1 - x0,  h = y1 - y0

Pixels are the ground truth in answers.jsonl; if a model needs normalised
coordinates (e.g. 0..1000), convert at prompt/eval time, never in the dataset.
"""
from __future__ import annotations
import re
from typing import List, Sequence

BOX_RE = re.compile(r"<box>\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*</box>")


def xyxy_to_xywh(b: Sequence[int]) -> List[int]:
    """[x0, y0, x1, y1] -> [x0, y0, x1 - x0, y1 - y0]"""
    x0, y0, x1, y1 = (int(v) for v in b)
    return [x0, y0, x1 - x0, y1 - y0]


def fmt_box(xywh: Sequence[int]) -> str:
    """[12, 30, 40, 41] -> "<box> 12, 30, 40, 41 </box>" """
    return "<box> {}, {}, {}, {} </box>".format(*xywh)


def parse_boxes(text: str) -> List[List[int]]:
    """Every <box> x, y, w, h </box> in a model's output, in order (for eval)."""
    return [[int(v) for v in m] for m in BOX_RE.findall(text)]


def iou_xywh(a: Sequence[int], b: Sequence[int]) -> float:
    """Intersection-over-union of two x, y, w, h boxes (for eval)."""
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0
