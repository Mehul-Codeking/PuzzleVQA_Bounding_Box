"""
Automated annotation validation.

Manual eyeballing does not scale to 20k images and it misses systematic
off-by-one errors. These checks are cheap, run on every sample at build time,
and fail loudly.

The strongest one is CHECK 6, the round-trip: decode the puzzle state back out
of the mask alone and assert it equals what the generator produced. If that
passes, the annotation is provably consistent with the puzzle -- no human
inspection needed. Visual QA then only has to spot-check style, not correctness.
"""
from __future__ import annotations
from typing import Callable, Dict, List, Optional
import numpy as np

from .spec import SceneAnn


class ValidationError(Exception):
    pass


def validate(
    scene: SceneAnn,
    label: np.ndarray,
    expected_thing_count: Optional[int] = None,
    state_decoder: Optional[Callable[[np.ndarray, SceneAnn], Dict]] = None,
    min_area_px: int = 4,
) -> List[str]:
    """
    Returns a list of failure strings. Empty list == sample is good.
    Callers should treat a non-empty list as a hard build failure.
    """
    errs: List[str] = []
    H, W = label.shape[:2]
    cls_plane = label[:, :, 0]
    inst_plane = label[:, :, 1]
    things = scene.things()

    # 1. dimensions agree
    if (W, H) != (scene.width, scene.height):
        errs.append(f"size mismatch: label {(W, H)} vs scene {(scene.width, scene.height)}")

    # 2. expected object count
    if expected_thing_count is not None and len(things) != expected_thing_count:
        errs.append(f"thing count {len(things)} != expected {expected_thing_count}")

    # 3. every declared instance actually has pixels, and enough of them
    present = set(np.unique(inst_plane).tolist()) - {0}
    for o in things:
        if o.instance_id not in present:
            errs.append(f"{o.id} ({o.class_name}) has zero pixels in the mask")
        elif (o.area_px or 0) < min_area_px:
            errs.append(f"{o.id} area {o.area_px}px below minimum {min_area_px}")

    # 4. no orphan instance ids in the mask that nothing declares
    declared = {o.instance_id for o in things}
    for iid in present:
        if iid not in declared:
            errs.append(f"mask contains undeclared instance_id {iid}")

    # 5. instance pixels must be contained in the declared bbox, and each
    #    instance must carry exactly one class
    for o in things:
        m = inst_plane == o.instance_id
        if not m.any():
            continue
        x0, y0, x1, y1 = o.bbox
        outside = m.copy()
        outside[y0:y1, x0:x1] = False
        if outside.any():
            errs.append(f"{o.id} has {int(outside.sum())}px outside its bbox")
        classes_here = set(np.unique(cls_plane[m]).tolist())
        if len(classes_here) != 1:
            errs.append(f"{o.id} spans multiple class ids {sorted(classes_here)}")
        elif classes_here.pop() != o.class_id:
            errs.append(f"{o.id} class_id disagrees with mask")

    # 6. round-trip: reconstruct puzzle state from the mask and compare
    if state_decoder is not None:
        try:
            decoded = state_decoder(label, scene)
            if decoded != scene.state:
                errs.append("round-trip failed: state decoded from mask != generator state")
        except Exception as e:  # noqa: BLE001
            errs.append(f"round-trip decoder raised: {e!r}")

    # 7. every class id used in the mask is declared in the class table
    declared_cids = {c.class_id for c in scene.classes}
    for cid in np.unique(cls_plane).tolist():
        if cid not in declared_cids:
            errs.append(f"mask uses undeclared class_id {cid}")

    return errs


def summarise(results: Dict[str, List[str]]) -> str:
    bad = {k: v for k, v in results.items() if v}
    lines = [f"{len(results) - len(bad)}/{len(results)} samples passed"]
    for k, v in list(bad.items())[:10]:
        lines.append(f"  FAIL {k}: {v[0]}")
    if len(bad) > 10:
        lines.append(f"  ... and {len(bad) - 10} more")
    return "\n".join(lines)
