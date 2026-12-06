"""
Core annotation spec shared by every puzzle.

Design rule: annotations are DERIVED FROM RENDER GEOMETRY, never predicted.
The renderer knows where it drew each object, so masks and boxes are exact by
construction. No segmentation model is involved in dataset creation.

Two kinds of region, following the panoptic convention:
  - "thing"  : countable object, gets its own instance id (chess piece, bomb,
               start marker, a given digit)
  - "stuff"  : amorphous region, class only, no instances (wall, corridor,
               board background)

The per-pixel label array (H, W, 2) = (class_id, instance_id) is kept in
memory only; mask PNGs are not written.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import json


@dataclass
class ClassDef:
    class_id: int
    name: str
    is_thing: bool
    color: Tuple[int, int, int]   # for human-readable overlays only


@dataclass
class ObjectAnn:
    """One annotated object. bbox is [x0, y0, x1, y1] in pixels, x1/y1 exclusive."""
    id: str
    class_id: int
    class_name: str
    bbox: List[int]
    instance_id: Optional[int] = None      # None for stuff regions
    attrs: Dict = field(default_factory=dict)   # square="a1", cell=[r,c], value=7 ...
    area_px: Optional[int] = None          # filled in by the mask builder


@dataclass
class SceneAnn:
    """Everything we know about one rendered puzzle image."""
    puzzle_id: str
    task: str
    width: int
    height: int
    state: Dict                             # the generator's ground-truth state
    objects: List[ObjectAnn] = field(default_factory=list)
    classes: List[ClassDef] = field(default_factory=list)
    seed: Optional[int] = None
    render_style: str = "clean"

    def to_json(self, indent: int = 2) -> str:
        d = asdict(self)
        return json.dumps(d, indent=indent)

    def things(self) -> List[ObjectAnn]:
        return [o for o in self.objects if o.instance_id is not None]

    def class_by_id(self, cid: int) -> Optional[ClassDef]:
        for c in self.classes:
            if c.class_id == cid:
                return c
        return None
