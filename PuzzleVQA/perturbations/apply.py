"""
Test-set perturbations: registry, folder paths, severities, and safety rules.

apply_perturbation(img, label, scene, name, severity, rng) -> (img, label, scene)

Folder tree (test split):
    clean/
    noise/     gaussian shot impulse speckle
    blur/      gaussian motion defocus
    digital/   pixelate jpeg elastic posterize
    geometric/ rot180 tilt flip_v perspective
    tone/      grayscale low_contrast vignette
    hand_drawn/ L0_professional .. L3_bad     (render-time, not here)

Orientation safety. Some puzzles' ANSWERS depend on orientation:
  aquarium      water settles DOWNWARD      -> no rotation or vertical flip
  nlnavigation  answers use north/south/east/west -> no rotation or flip at all
For those, an unsafe request is substituted with the nearest safe transform,
and the substitution is recorded in the annotation. It is never silent.
"""
from __future__ import annotations
from typing import Dict, Optional
import numpy as np

from segmentation.masks import fill_boxes_and_areas
from perturbations import transforms as T

# name -> (function, test-tree path)
REGISTRY = {
    "gaussian_noise": (T.gaussian_noise, "noise/gaussian"),
    "shot_noise":     (T.shot_noise,     "noise/shot"),
    "impulse_noise":  (T.impulse_noise,  "noise/impulse"),
    "speckle_noise":  (T.speckle_noise,  "noise/speckle"),
    "gaussian_blur":  (T.gaussian_blur,  "blur/gaussian"),
    "motion_blur":    (T.motion_blur,    "blur/motion"),
    "defocus_blur":   (T.defocus_blur,   "blur/defocus"),
    "pixelate":       (T.pixelate,       "digital/pixelate"),
    "jpeg":           (T.jpeg,           "digital/jpeg"),
    "elastic":        (T.elastic,        "digital/elastic"),
    "posterize":      (T.posterize,      "digital/posterize"),
    "rot180":         (T.rot180,         "geometric/rot180"),
    "tilt":           (T.tilt,           "geometric/tilt"),
    "flip_v":         (T.flip_v,         "geometric/flip_v"),
    "perspective":    (T.perspective,    "geometric/perspective"),
    "grayscale":      (T.grayscale,      "tone/grayscale"),
    "low_contrast":   (T.low_contrast,   "tone/low_contrast"),
    "vignette":       (T.vignette,       "tone/vignette"),
    # available, not in the default tree
    "flip_h":         (T.flip_h,         "geometric/flip_h"),
    "lowres":         (T.lowres,         "digital/lowres"),
}
DEFAULT_TEST_SET = [k for k in REGISTRY if k not in ("flip_h", "lowres")]   # the 18 leaves

# old single-name flags keep working
ALIASES = {"noise": "gaussian_noise", "blur": "gaussian_blur"}

SEVERITY = {  # name: (param, mild, moderate, severe)
    "gaussian_noise": ("sigma",    8,    18,   32),
    "shot_noise":     ("photons",  60,   25,   10),
    "impulse_noise":  ("amount",   0.01, 0.03, 0.07),
    "speckle_noise":  ("sigma",    0.08, 0.18, 0.32),
    "gaussian_blur":  ("radius",   1.0,  2.5,  4.5),
    "motion_blur":    ("length",   5,    11,   19),
    "defocus_blur":   ("radius",   1.5,  3.0,  5.0),
    "pixelate":       ("factor",   0.5,  0.3,  0.18),
    "jpeg":           ("quality",  40,   15,   6),
    "elastic":        ("alpha",    4,    8,    14),
    "posterize":      ("bits",     4,    3,    2),
    "tilt":           ("degrees",  8,    15,   25),
    "perspective":    ("strength", 0.06, 0.12, 0.20),
    "low_contrast":   ("factor",   0.7,  0.45, 0.25),
    "vignette":       ("strength", 0.35, 0.55, 0.75),
    "lowres":         ("factor",   0.6,  0.4,  0.25),
}
LEVEL = {"mild": 1, "moderate": 2, "severe": 3}

SUBSTITUTE = {
    "aquarium":     {"rot180": "flip_h", "flip_v": "flip_h", "tilt": "perspective"},
    "nlnavigation": {"rot180": "perspective", "flip_v": "perspective", "tilt": "perspective",
                     "flip_h": "perspective"},
}

MIN_AREA_PX = 4


def resolve(name: str) -> str:
    name = ALIASES.get(name, name)
    if name not in REGISTRY:
        raise ValueError(f"unknown perturbation '{name}'. Known: {sorted(REGISTRY)}")
    return name


def test_subdir(name: str) -> str:
    """Folder under <task>/test/ for a REQUESTED perturbation (not the substitute)."""
    return REGISTRY[resolve(name)][1]


def apply_perturbation(img, label, scene, name: str, severity: str = "moderate",
                       rng: Optional[np.random.Generator] = None):
    requested = resolve(name)
    applied = SUBSTITUTE.get(scene.task, {}).get(requested, requested)
    fn = REGISTRY[applied][0]
    params: Dict = {}
    if applied in SEVERITY:
        key, *vals = SEVERITY[applied]
        params[key] = vals[LEVEL[severity] - 1]
    img, label = fn(img, label, rng=rng, **params)

    # canvas may change size (tilt expands); re-derive every box from pixels
    scene.width, scene.height = img.size
    scene = fill_boxes_and_areas(scene, label)

    # objects that vanished or shrank below MIN_AREA_PX are removed from the
    # annotation AND the label, so the two never disagree
    dropped = []
    for o in list(scene.things()):
        if (o.area_px or 0) < MIN_AREA_PX:
            m = label[:, :, 1] == o.instance_id
            label[m, 0], label[m, 1] = 0, 0
            scene.objects.remove(o)
            dropped.append(o.id)

    scene.state = dict(scene.state)          # never mutate the generator's dict
    scene.state["perturbation"] = {
        "requested": requested, "applied": applied, "substituted": applied != requested,
        "family": REGISTRY[requested][1].split("/")[0], "leaf": REGISTRY[requested][1],
        "severity": severity, "params": params, "dropped_objects": dropped,
    }
    scene.render_style = f"{scene.render_style}+{applied}"
    return img, label, scene
