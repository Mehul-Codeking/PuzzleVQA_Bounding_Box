"""
Shared rendering primitives. Every task-specific renderer (grid, chess, hanoi,
graph, sequence) implements the `PuzzleRenderer` interface so build_dataset.py
can treat all 36 Enigmata tasks uniformly.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
from io import BytesIO
from PIL import Image


@dataclass
class RenderSpec:
    """
    Structured, serializable description of what to draw. Kept separate from
    the raster image so:
        1. it can be JSON-dumped verbatim into the `render_spec` column
        2. segmentation masks can be derived from it later without re-parsing pixels
    """
    kind : str                      # "grid" | "chess" | "hanoi" | "graph" | "sequence"
    payload: Dict[str, Any] = field(default_factory=dict)
    canvas_size: Tuple[int, int] = (512, 512)

    def to_json(self) -> str:
        import json
        return json.dumps({
            "kind": self.kind,
            "payload": self.payload,
            "canvas_size": self.canvas_size,
        })

class PuzzleRenderer:
    """Interface every task renderer must implement."""

    def to_render_spec(self, instance: dict) -> RenderSpec:
        raise NotImplementedError

    def render(self, spec: RenderSpec) -> Image.Image:
        raise NotImplementedError

    def reder_segmentation(
            self, spec: RenderSpec
    ) -> Tuple[Optional[Image.Image], Optional[Dict[str, str]]]:
        """
        Default: no segmentation. Override in renderers where regions are
        well-defined (grid cells, board squares, pegs/disks).
        """
        return None, None


def image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


ARC_PALETTE = {
    0: "#000000", # black
    1: "#0074D9", # blue
    2: "#FF4136", # red 
    3: "#2ECC40",  # green
    4: "#FFDC00",  # yellow
    5: "#AAAAAA",  # grey
    6: "#F012BE",  # magenta
    7: "#FF851B",  # orange
    8: "#7FDBFF",  # cyan
    9: "#870C25",  # maroon
}