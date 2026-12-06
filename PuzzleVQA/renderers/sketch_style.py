"""
Hand-drawn stroke engine, shared by every puzzle renderer (option A).

ONE engine, many renderers. This module owns HOW a stroke looks at each skill
level; each renderer owns WHAT the puzzle contains and WHERE. There is no
per-puzzle sketch file: that would duplicate the skill table and let levels
drift apart between puzzles.

Principles:
  * Location from ground truth, appearance perturbed        -- VQ-SGen's decoupling
  * Points sampled along the intended path, then a cubic Bezier fitted by
    least squares, splitting where error is large           -- SketchAgent, Eq. 2
  * Every ink pixel is stamped into the label array with its object's class
    and instance, so boxes/masks stay exact.
  * Content must stay recoverable: perturbations that would change a puzzle's
    MEANING are capped or disabled by the caller (side/overshoot caps,
    placement clamped inside the cell, no gaps in structural lines).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

Point = Tuple[float, float]

PAPER = (248, 245, 236)
INK = (35, 35, 48)
PENCIL = (125, 125, 135)


# ============================================================ skill levels
@dataclass(frozen=True)
class Skill:
    name: str              # folder name under test/hand_drawn/
    low_freq: float        # px, slow wobble along a long stroke
    high_freq: float       # px, fine jitter before fitting
    bow: float             # fraction of length, sideways bow of a straight line
    overshoot: float       # px, extension past a stroke's end points
    close_gap: float       # fraction of a closed shape left open (where allowed)
    width_jitter: float    # fractional pen-width variation per stroke
    redraw_prob: float     # chance a stroke is traced twice
    scribbles: int         # stray marks per image (empty space only, STUFF)
    placement: float       # fraction of cell an object's centre may drift
    blob_irregular: float  # radial irregularity of filled shapes
    glyph_shear: float     # max horizontal shear of a glyph (slant)
    glyph_rot: float       # max glyph rotation, degrees
    glyph_scale: float     # max fractional glyph size change
    glyph_amp: float       # stroke-jitter multiplier inside glyphs


# Levels are named for the QUALITY OF THE DRAWING, not for who drew it. The
# earlier persona names (amateur / teenager / toddler) described an author;
# when hand-drawn entries are collected from a competition the author is
# unknown and irrelevant, and what has to be comparable is how good the
# drawing is. L0..L3 order is unchanged, so existing level indices still mean
# the same thing.
SKILLS: Dict[str, Skill] = {
    "sketch_L0": Skill("L0_professional", 0.8, 0.5, 0.004, 0.0, 0.00, 0.05, 0.00, 0, 0.00, 0.03, 0.02,  1, 0.02, 0.25),
    "sketch_L1": Skill("L1_good",       2.0, 0.9, 0.012, 3.0, 0.02, 0.12, 0.10, 0, 0.04, 0.07, 0.10,  4, 0.06, 0.45),
    "sketch_L2": Skill("L2_average",    3.5, 1.4, 0.025, 6.0, 0.05, 0.22, 0.30, 1, 0.08, 0.12, 0.18,  8, 0.10, 0.65),
    "sketch_L3": Skill("L3_bad",        6.0, 2.2, 0.050, 9.0, 0.09, 0.35, 0.45, 3, 0.14, 0.20, 0.22, 10, 0.16, 0.80),
}
SKILL_FOLDER = {k: v.name for k, v in SKILLS.items()}


def is_sketch_style(render_style: str) -> bool:
    return render_style in SKILLS


def skill_rng(state: Dict, render_style: str) -> np.random.Generator:
    """Deterministic per (puzzle seed, level): same puzzle + level -> same drawing."""
    return np.random.default_rng(int(state.get("seed", 0)) * 7919 + list(SKILLS).index(render_style))


# ============================================================ Bezier fitting (SketchAgent Eq. 2)
def _basis(t: np.ndarray) -> np.ndarray:
    u = 1.0 - t
    return np.stack([u ** 3, 3 * u ** 2 * t, 3 * u * t ** 2, t ** 3], axis=1)


def _chord_t(pts: np.ndarray) -> np.ndarray:
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def fit_bezier(pts: np.ndarray, tol: float = 1.5, depth: int = 0) -> List[np.ndarray]:
    """P = argmin_P ||A P - B||; recursive split where max error > tol."""
    if len(pts) < 4:
        a, b = pts[0], pts[-1]
        return [np.array([a, a + (b - a) / 3, a + 2 * (b - a) / 3, b])]
    A = _basis(_chord_t(pts))
    P, *_ = np.linalg.lstsq(A, pts, rcond=None)
    if np.linalg.norm(A @ P - pts, axis=1).max() > tol and len(pts) >= 8 and depth < 7:
        m = len(pts) // 2
        return fit_bezier(pts[: m + 1], tol, depth + 1) + fit_bezier(pts[m:], tol, depth + 1)
    return [P]


def sample_beziers(ctrls: List[np.ndarray], per_seg: int = 20) -> np.ndarray:
    B = _basis(np.linspace(0, 1, per_seg))
    return np.vstack([B @ P for P in ctrls])


# ============================================================ noise model
def _smooth_noise(n: int, knots: int, amp: float, rng: np.random.Generator) -> np.ndarray:
    if amp <= 0 or n == 0:
        return np.zeros(n)
    k = max(2, knots)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), rng.uniform(-amp, amp, k))


def _resample(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    L = seg.sum()
    if L < 1e-6:
        return np.vstack([pts[:1], pts[:1]])
    d = np.r_[0.0, np.cumsum(seg)]
    s = np.linspace(0, L, max(6, int(L / step) + 1))
    return np.stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])], axis=1)


def jitter_path(pts: Sequence[Point], skill: Skill, rng: np.random.Generator,
                amp: float = 1.0, max_side: Optional[float] = None) -> np.ndarray:
    """
    Generic hand-drawn path: resample along the intended polyline, push each
    sample sideways by slow wobble + fine jitter (scaled by `amp`), cap the
    displacement, then Bezier-fit. Used for glyph strokes and graph edges.
    """
    P = _resample(np.asarray(pts, float), 3.0)
    tang = np.gradient(P, axis=0)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    side = (_smooth_noise(len(P), int(L / 40) + 2, skill.low_freq * amp, rng)
            + rng.normal(0, skill.high_freq * amp, len(P)))
    if max_side is not None:
        side = np.clip(side, -max_side, max_side)
    return sample_beziers(fit_bezier(P + nrm * side[:, None], tol=max(0.8, 2.5 * skill.high_freq * amp)))


def jitter_open_stroke(p0: Point, p1: Point, skill: Skill, rng: np.random.Generator,
                       overshoot_cap: Optional[float] = None,
                       max_side: Optional[float] = None) -> np.ndarray:
    """Straight structural line (wall, grid line) with bow, wobble and overshoot."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return np.array([p0, p1])
    u = v / L
    nrm = np.array([-u[1], u[0]])
    os_max = skill.overshoot if overshoot_cap is None else min(skill.overshoot, overshoot_cap)
    a = -rng.uniform(0, os_max) if os_max > 0 else 0.0
    b = L + (rng.uniform(0, os_max) if os_max > 0 else 0.0)
    n = max(8, int(L / 6))
    s = np.linspace(a, b, n)
    frac = np.clip((s - a) / (b - a), 0, 1)
    side = (_smooth_noise(n, int(L / 60) + 2, skill.low_freq, rng)
            + rng.normal(0, skill.high_freq, n)
            + rng.uniform(-1, 1) * skill.bow * L * np.sin(np.pi * frac))
    if max_side is not None:
        # a long line must not bow into a neighbouring cell -- that would
        # change the puzzle (seal a corridor, merge cells), not just its look
        side = np.clip(side, -max_side, max_side)
    pts = p0 + np.outer(s, u) + np.outer(side, nrm)
    return sample_beziers(fit_bezier(pts, tol=max(1.5, 2.5 * skill.high_freq)))


def jitter_closed_stroke(cx, cy, r, skill, rng, allow_gap=True) -> np.ndarray:
    gap = skill.close_gap if allow_gap else 0.0
    n = 48
    th = rng.uniform(0, 2 * np.pi) + np.linspace(0, 2 * np.pi * (1 - gap), n)
    rad = r * (1 + _smooth_noise(n, 5, skill.blob_irregular, rng)) + rng.normal(0, skill.high_freq, n)
    pts = np.stack([cx + rad * np.cos(th), cy + rad * np.sin(th)], axis=1)
    return sample_beziers(fit_bezier(pts, tol=max(1.2, 2.0 * skill.high_freq)))


def blob_polygon(cx, cy, r, skill, rng) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rad = r * (1 + _smooth_noise(40, 5, skill.blob_irregular, rng))
    return np.stack([cx + rad * np.cos(th), cy + rad * np.sin(th)], axis=1)


def jitter_centre(cx, cy, cell, r, skill, rng) -> Tuple[float, float]:
    """Drift an object's centre, clamped so it stays inside its own cell."""
    max_d = max(0.0, min(skill.placement * cell, cell / 2 - r - 2))
    if max_d <= 0:
        return cx, cy
    return cx + rng.uniform(-max_d, max_d), cy + rng.uniform(-max_d, max_d)


# ============================================================ glyph library
def _arc(cx, cy, rx, ry, a0, a1, n=24):
    t = np.linspace(np.radians(a0), np.radians(a1), n)
    return [(cx + rx * np.cos(a), cy + ry * np.sin(a)) for a in t]


# Glyphs live in a unit box (x right, y down). "strokes" are pen paths;
# "fills" are closed silhouettes, used for solid (black) pieces and to label
# the enclosed interior as part of the object.
DIGITS: Dict[int, Dict] = {
    0: {"strokes": [_arc(0.5, 0.5, 0.26, 0.40, -90, 270, 30)]},
    # "1" keeps a SHORT, steep flag: a long flag rotates/shears into a 7's bar
    1: {"strokes": [[(0.44, 0.21), (0.55, 0.09), (0.55, 0.91)]]},
    2: {"strokes": [[(0.26, 0.30), (0.34, 0.14), (0.55, 0.09), (0.72, 0.20), (0.71, 0.40),
                     (0.26, 0.90), (0.78, 0.90)]]},
    3: {"strokes": [[(0.25, 0.18), (0.50, 0.09), (0.72, 0.22), (0.66, 0.42), (0.46, 0.50),
                     (0.70, 0.58), (0.75, 0.78), (0.50, 0.92), (0.25, 0.82)]]},
    4: {"strokes": [[(0.63, 0.91), (0.63, 0.09), (0.20, 0.64), (0.80, 0.64)]]},
    5: {"strokes": [[(0.72, 0.10), (0.31, 0.10), (0.28, 0.46), (0.55, 0.42), (0.73, 0.58),
                     (0.70, 0.82), (0.45, 0.92), (0.25, 0.82)]]},
    6: {"strokes": [[(0.68, 0.12), (0.42, 0.20), (0.28, 0.50), (0.30, 0.78), (0.50, 0.92),
                     (0.70, 0.78), (0.68, 0.58), (0.50, 0.50), (0.30, 0.60)]]},
    # crossed 7: the standard handwriting convention that keeps 7 distinct from 1
    7: {"strokes": [[(0.22, 0.10), (0.78, 0.10), (0.42, 0.91)], [(0.40, 0.50), (0.70, 0.50)]]},
    8: {"strokes": [[(0.50, 0.50), (0.30, 0.35), (0.32, 0.15), (0.50, 0.08), (0.68, 0.15),
                     (0.70, 0.35), (0.50, 0.50), (0.28, 0.68), (0.32, 0.88), (0.50, 0.93),
                     (0.70, 0.88), (0.72, 0.68), (0.50, 0.50)]]},
    9: {"strokes": [[(0.70, 0.40), (0.50, 0.50), (0.30, 0.40), (0.32, 0.18), (0.50, 0.08),
                     (0.70, 0.18), (0.70, 0.40), (0.62, 0.92)]]},
}

_PAWN = [(0.36, 0.82), (0.42, 0.60), (0.45, 0.46), (0.55, 0.46), (0.58, 0.60), (0.64, 0.82)]
_ROOK = [(0.30, 0.84), (0.70, 0.84), (0.66, 0.78), (0.63, 0.40), (0.70, 0.36), (0.70, 0.18),
         (0.61, 0.18), (0.61, 0.26), (0.55, 0.26), (0.55, 0.18), (0.45, 0.18), (0.45, 0.26),
         (0.39, 0.26), (0.39, 0.18), (0.30, 0.18), (0.30, 0.36), (0.37, 0.40), (0.34, 0.78), (0.30, 0.84)]
_KNIGHT = [(0.30, 0.84), (0.72, 0.84), (0.68, 0.62), (0.70, 0.38), (0.60, 0.18), (0.45, 0.14),
           (0.40, 0.22), (0.26, 0.40), (0.30, 0.50), (0.44, 0.44), (0.36, 0.66), (0.30, 0.84)]
_BISHOP = [(0.32, 0.84), (0.68, 0.84), (0.60, 0.74), (0.62, 0.50), (0.50, 0.22), (0.38, 0.50),
           (0.40, 0.74), (0.32, 0.84)]
_QUEEN = [(0.30, 0.84), (0.70, 0.84), (0.65, 0.70), (0.74, 0.28), (0.60, 0.50), (0.50, 0.22),
          (0.40, 0.50), (0.26, 0.28), (0.35, 0.70), (0.30, 0.84)]
_KING = [(0.30, 0.84), (0.70, 0.84), (0.65, 0.70), (0.68, 0.42), (0.32, 0.42), (0.35, 0.70), (0.30, 0.84)]

CHESS: Dict[str, Dict] = {
    "pawn":   {"strokes": [_PAWN + [(0.36, 0.82)], [(0.26, 0.85), (0.74, 0.85)],
                           _arc(0.5, 0.31, 0.12, 0.12, 0, 360, 20)],
               "fills": [_PAWN, _arc(0.5, 0.31, 0.12, 0.12, 0, 360, 20)]},
    "rook":   {"strokes": [_ROOK], "fills": [_ROOK]},
    "knight": {"strokes": [_KNIGHT, [(0.47, 0.27), (0.51, 0.28)]], "fills": [_KNIGHT]},
    "bishop": {"strokes": [_BISHOP, _arc(0.5, 0.16, 0.05, 0.05, 0, 360, 14),
                           [(0.46, 0.43), (0.56, 0.33)]],
               "fills": [_BISHOP, _arc(0.5, 0.16, 0.05, 0.05, 0, 360, 14)]},
    "queen":  {"strokes": [_QUEEN] + [_arc(x, y, 0.04, 0.04, 0, 360, 10)
                                      for x, y in ((0.26, 0.25), (0.5, 0.18), (0.74, 0.25))],
               "fills": [_QUEEN]},
    "king":   {"strokes": [_KING, [(0.40, 0.42), (0.50, 0.30), (0.60, 0.42)],
                           [(0.50, 0.08), (0.50, 0.32)], [(0.41, 0.18), (0.59, 0.18)]],
               "fills": [_KING, [(0.40, 0.42), (0.50, 0.30), (0.60, 0.42)]]},
}

TREE = {"strokes": [[(0.50, 0.10), (0.20, 0.62), (0.80, 0.62), (0.50, 0.10)],
                    [(0.46, 0.62), (0.46, 0.88)], [(0.54, 0.62), (0.54, 0.88)]],
        "fills": [[(0.50, 0.10), (0.20, 0.62), (0.80, 0.62)]]}


# ============================================================ painter
class SketchPainter:
    """
    Draws into BOTH the image and the (H, W, 2) label array. Each stroke is
    rasterised on a layer covering only its own bounding box and stamped into
    that sub-region, so drawing cost scales with stroke size, not image size.
    Call finish() once at the end to flush the working canvas into the image.
    """

    def __init__(self, img: Image.Image, label: np.ndarray, skill: Skill, rng: np.random.Generator):
        self.img, self.label, self.skill, self.rng = img, label, skill, rng
        self.W, self.H = img.size
        self.canvas = np.array(img)

    # -- plumbing -------------------------------------------------------
    def _region(self, pts: np.ndarray, pad: float):
        x0 = max(0, int(np.floor(pts[:, 0].min() - pad)))
        y0 = max(0, int(np.floor(pts[:, 1].min() - pad)))
        x1 = min(self.W, int(np.ceil(pts[:, 0].max() + pad)) + 1)
        y1 = min(self.H, int(np.ceil(pts[:, 1].max() + pad)) + 1)
        return x0, y0, x1, y1

    def _apply(self, m, x0, y0, color, class_id=None, instance_id=0, only_empty=False):
        """class_id=None -> ink only, label untouched (texture such as hatching)."""
        if not m.any():
            return
        ys, xs = slice(y0, y0 + m.shape[0]), slice(x0, x0 + m.shape[1])
        if only_empty:
            m = m & (self.label[ys, xs, 1] == 0)
        if color is not None:
            self.canvas[ys, xs][m] = color
        if class_id is not None:
            self.label[ys, xs, 0][m] = class_id
            self.label[ys, xs, 1][m] = instance_id

    def _raster_lines(self, paths: List[np.ndarray], widths: List[int]):
        allp = np.vstack(paths)
        x0, y0, x1, y1 = self._region(allp, max(widths) + 2)
        if x1 <= x0 or y1 <= y0:
            return None, 0, 0
        layer = Image.new("L", (x1 - x0, y1 - y0), 0)
        d = ImageDraw.Draw(layer)
        for p, w in zip(paths, widths):
            q = p - (x0, y0)
            d.line([tuple(v) for v in q], fill=255, width=w, joint="curve")
            r = w / 2
            for e in (q[0], q[-1]):
                d.ellipse([e[0] - r, e[1] - r, e[0] + r, e[1] + r], fill=255)
        return np.array(layer) > 127, x0, y0

    def _raster_poly(self, poly: np.ndarray):
        x0, y0, x1, y1 = self._region(poly, 2)
        if x1 <= x0 or y1 <= y0:
            return None, 0, 0
        layer = Image.new("L", (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(layer).polygon([tuple(q) for q in poly - (x0, y0)], fill=255)
        return np.array(layer) > 127, x0, y0

    def finish(self) -> Image.Image:
        self.img.paste(Image.fromarray(self.canvas))
        return self.img

    def _width(self, base: float) -> int:
        return max(1, int(round(base * (1 + self.rng.uniform(-1, 1) * self.skill.width_jitter))))

    # -- structural strokes ---------------------------------------------
    def polyline(self, pts, width, color, class_id, instance_id, redraw=True):
        passes = [pts]
        if redraw and self.rng.random() < self.skill.redraw_prob:
            passes.append(pts + self.rng.normal(0, self.skill.high_freq + 0.8, 2))
        m, x0, y0 = self._raster_lines(passes, [self._width(width) for _ in passes])
        if m is not None:
            self._apply(m, x0, y0, color, class_id, instance_id)

    def line(self, p0, p1, width, color, class_id, instance_id, overshoot_cap=None, max_side=None):
        self.polyline(jitter_open_stroke(p0, p1, self.skill, self.rng, overshoot_cap, max_side),
                      width, color, class_id, instance_id)

    def path(self, pts, width, color, class_id, instance_id, amp=1.0, max_side=None):
        """Any polyline (e.g. a graph edge), hand-drawn."""
        self.polyline(jitter_path(pts, self.skill, self.rng, amp, max_side),
                      width, color, class_id, instance_id)

    def ring(self, cx, cy, r, width, color, class_id, instance_id, allow_gap=True):
        self.polyline(jitter_closed_stroke(cx, cy, r, self.skill, self.rng, allow_gap),
                      width, color, class_id, instance_id, redraw=False)

    def blob(self, cx, cy, r, color, class_id, instance_id, outline=None, outline_w=3):
        m, x0, y0 = self._raster_poly(blob_polygon(cx, cy, r, self.skill, self.rng))
        if m is not None:
            self._apply(m, x0, y0, color, class_id, instance_id)
        if outline is not None:
            self.ring(cx, cy, r, outline_w, outline, class_id, instance_id, allow_gap=False)

    def hatch_rect(self, x0, y0, x1, y1, spacing, color, width=1):
        """Diagonal pencil shading inside a rectangle; image only, label untouched."""
        for k in np.arange(-(y1 - y0) + spacing / 2, (x1 - x0), spacing):
            a = (x0 + max(k, 0), y0 + max(-k, 0))
            L = min((x1 - x0) - max(k, 0), (y1 - y0) - max(-k, 0))
            if L < 3:
                continue
            pts = jitter_open_stroke(a, (a[0] + L, a[1] + L), self.skill, self.rng, 0.0, max_side=1.5)
            pts[:, 0] = np.clip(pts[:, 0], x0, x1)
            pts[:, 1] = np.clip(pts[:, 1], y0, y1)
            m, rx, ry = self._raster_lines([pts], [width])
            if m is not None:
                self._apply(m, rx, ry, color, None)

    def scribble(self, cx, cy, size, color, class_id):
        """Thin stray mark; STUFF class, instance 0 -- never an object, never over one."""
        pts = np.stack([cx + self.rng.uniform(-size, size, 6), cy + self.rng.uniform(-size, size, 6)], axis=1)
        pts = sample_beziers(fit_bezier(pts, tol=0.8))
        m, x0, y0 = self._raster_lines([pts], [2])
        if m is not None:
            self._apply(m, x0, y0, color, class_id, 0, only_empty=True)

    # -- glyphs ---------------------------------------------------------
    def _glyph_xform(self, cx: float, cy: float, size: float):
        s = self.skill
        sc = size * (1 + self.rng.uniform(-s.glyph_scale, s.glyph_scale))
        sh = self.rng.uniform(-s.glyph_shear, s.glyph_shear)
        th = np.radians(self.rng.uniform(-s.glyph_rot, s.glyph_rot))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        M = R @ np.array([[1.0, sh], [0.0, 1.0]]) * sc

        def f(unit_pts):
            return (np.asarray(unit_pts, float) - 0.5) @ M.T + (cx, cy)
        return f

    def glyph(self, template: Dict, cx: float, cy: float, size: float, color, class_id: int,
              instance_id: int, pen: Optional[float] = None, solid=False, interior=None):
        """
        Draw a glyph template centred at (cx, cy) in a box of side `size`.
          solid=True     fill the silhouette with `color`   (black chess piece)
          interior=RGB   fill the silhouette with this colour (white piece: paper,
                         hiding board hatching underneath)
        Filled silhouettes are labelled as part of the object, so its mask is
        the whole piece, not only its outline.
        """
        f = self._glyph_xform(cx, cy, size)
        pen = pen or max(2.0, size * 0.075)
        amp = self.skill.glyph_amp * size / 64.0
        for poly in template.get("fills", []):
            if solid or interior is not None:
                m, x0, y0 = self._raster_poly(f(poly))
                if m is not None:
                    self._apply(m, x0, y0, color if solid else interior, class_id, instance_id)
        paths = [jitter_path(f(st), self.skill, self.rng, amp=amp) for st in template["strokes"]]
        if self.rng.random() < self.skill.redraw_prob * 0.5:
            paths.append(paths[0] + self.rng.normal(0, self.skill.high_freq * amp + 0.5, 2))
        m, x0, y0 = self._raster_lines(paths, [self._width(pen) for _ in paths])
        if m is not None:
            self._apply(m, x0, y0, color, class_id, instance_id)

    def digit(self, d: int, cx, cy, size, color, class_id, instance_id, pen=None):
        """Any non-negative integer. Multi-digit numbers (e.g. an aquarium count
        of 10) are drawn digit by digit under ONE instance id, so the number
        stays one object in the annotation."""
        chars = str(int(d))
        if len(chars) == 1:
            self.glyph(DIGITS[int(chars)], cx, cy, size, color, class_id, instance_id, pen=pen)
            return
        step = size * 0.58
        x0 = cx - step * (len(chars) - 1) / 2
        for k, ch in enumerate(chars):
            self.glyph(DIGITS[int(ch)], x0 + k * step, cy, size * 0.9, color, class_id, instance_id,
                       pen=pen or max(2.0, size * 0.075))


# ============================================================ grid helpers (shared)
def sketch_grid(painter: SketchPainter, ox, oy, cols, rows, cell, pen, color, class_id=None,
                thick_rows=(), thick_cols=(), thick_pen=None, side_frac=0.12):
    """
    Hand-drawn grid. Each full row/column line is ONE stroke (a person rules a
    whole line at once), capped so it cannot wander into a neighbouring cell.
    class_id=None draws ink only and leaves the label array untouched.
    """
    thick_pen = thick_pen or pen * 2.2
    cap = cell * side_frac
    for c in range(cols + 1):
        w = thick_pen if (c in (0, cols) or c in thick_cols) else pen
        painter.line((ox + c * cell, oy), (ox + c * cell, oy + rows * cell), w, color,
                     class_id, 0, overshoot_cap=4.0, max_side=cap)
    for r in range(rows + 1):
        w = thick_pen if (r in (0, rows) or r in thick_rows) else pen
        painter.line((ox, oy + r * cell), (ox + cols * cell, oy + r * cell), w, color,
                     class_id, 0, overshoot_cap=4.0, max_side=cap)


def merge_unit_segments(segs):
    """Merge unit grid segments ((c0,r0),(c1,r1)) into maximal straight runs."""
    horiz, vert = {}, {}
    for (a, b) in segs:
        (c0, r0), (c1, r1) = sorted([a, b])
        if r0 == r1:
            horiz.setdefault(r0, []).append(c0)
        else:
            vert.setdefault(c0, []).append(r0)
    runs = []
    for r, cs in horiz.items():
        cs = sorted(cs); s = p = cs[0]
        for c in cs[1:] + [None]:
            if c is not None and c == p + 1:
                p = c; continue
            runs.append(((s, r), (p + 1, r)))
            if c is not None: s = p = c
    for c, rs in vert.items():
        rs = sorted(rs); s = p = rs[0]
        for r in rs[1:] + [None]:
            if r is not None and r == p + 1:
                p = r; continue
            runs.append(((c, s), (c, p + 1)))
            if r is not None: s = p = r
    return runs


# ============================================================ coloured pencil (image only)
def _clip_segment(p, q, x0, y0, x1, y1):
    """Liang-Barsky: clip segment p->q to a rectangle; None if outside."""
    d = q - p; t0, t1 = 0.0, 1.0
    for pk, qk in ((-d[0], p[0] - x0), (d[0], x1 - p[0]), (-d[1], p[1] - y0), (d[1], y1 - p[1])):
        if pk == 0:
            if qk < 0: return None
            continue
        t = qk / pk
        if pk < 0: t0 = max(t0, t)
        else: t1 = min(t1, t)
        if t0 > t1: return None
    return p + t0 * d, p + t1 * d


def pencil_fill(painter: SketchPainter, x0, y0, x1, y1, color, spacing=4.0, angle=45.0,
                bleed=0.0, width=2, alpha=0.75, coverage=1.0):
    """
    Coloured-pencil shading of a rectangle: parallel strokes at `angle`, each
    clipped to the rectangle then extended past its edge by up to `bleed` px
    (colouring outside the lines), endpoints jittered, blended at `alpha` so
    overlapping strokes darken like real pencil. IMAGE ONLY -- the label is
    untouched, because shading is the square's appearance, not an object.
    """
    rng = painter.rng
    a = np.radians(angle + rng.normal(0, 2.0))
    d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); R = np.hypot(x1 - x0, y1 - y0) / 2 + 2
    pad = int(np.ceil(bleed + width + 2))
    lx0, ly0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
    lx1, ly1 = min(painter.W, int(np.ceil(x1)) + pad), min(painter.H, int(np.ceil(y1)) + pad)
    if lx1 <= lx0 or ly1 <= ly0:
        return
    layer = Image.new("L", (lx1 - lx0, ly1 - ly0), 0); dr = ImageDraw.Draw(layer)
    for s in np.arange(-R, R, spacing):
        if rng.random() > coverage:
            continue
        o = c + n * (s + rng.normal(0, spacing * 0.15))
        seg = _clip_segment(o - d * R, o + d * R, x0, y0, x1, y1)
        if seg is None:
            continue
        p, q = seg
        p = p - d * rng.uniform(-1.0, bleed) + rng.normal(0, 0.5, 2)
        q = q + d * rng.uniform(-1.0, bleed) + rng.normal(0, 0.5, 2)
        dr.line([tuple(p - (lx0, ly0)), tuple(q - (lx0, ly0))], fill=255, width=width)
    m = np.array(layer) > 127
    if m.any():
        sub = painter.canvas[ly0:ly1, lx0:lx1].astype(np.float32)
        sub[m] = sub[m] * (1 - alpha) + np.array(color, np.float32) * alpha
        painter.canvas[ly0:ly1, lx0:lx1] = sub.astype(np.uint8)
