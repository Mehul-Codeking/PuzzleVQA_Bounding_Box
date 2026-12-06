"""
Trace source for hand-drawn chess: the EXACT piece outlines python-chess
renders (chess.svg.PIECES, 45x45 viewBox), parsed into point sequences.

The hand-drawn renderer feeds these through the same jitter + Bezier-fit
engine as every other stroke, so the drawing is an artist TRACING the board
we render: same silhouettes, same fills, same detail lines, same drawing
order -- only the hand is imperfect.

No external SVG library: supports what these pieces use -- M L H V C S A Z
(absolute and relative), <circle>, fill/stroke/stroke-width given either as
attributes or inside style="", inherited from the <g>, and matrix(...) transforms.
"""
from __future__ import annotations
import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import chess.svg

VIEWBOX = 45.0
_NUM = re.compile(r"[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _color(v: Optional[str]):
    if v is None or v == "none":
        return None
    v = v.strip().lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))


def _attrs(tag: str) -> Dict[str, str]:
    a = dict(re.findall(r'([\w-]+)="([^"]*)"', tag))
    for k, v in re.findall(r"([\w-]+)\s*:\s*([^;]+)", a.get("style", "")):
        a[k] = v.strip()
    return a


def _cubic(p0, p1, p2, p3, n=12):
    t = np.linspace(0, 1, n)[1:, None]
    u = 1 - t
    return u ** 3 * p0 + 3 * u ** 2 * t * p1 + 3 * u * t ** 2 * p2 + t ** 3 * p3


def _arc(p0, rx, ry, phi, large, sweep, p1, n=16):
    """SVG endpoint arc -> points (W3C SVG implementation notes, F.6.5)."""
    if rx == 0 or ry == 0:
        return np.array([p1])
    rx, ry = abs(rx), abs(ry)
    c, s = np.cos(np.radians(phi)), np.sin(np.radians(phi))
    dx, dy = (p0 - p1) / 2
    x1, y1 = c * dx + s * dy, -s * dx + c * dy
    lam = x1 ** 2 / rx ** 2 + y1 ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * np.sqrt(lam), ry * np.sqrt(lam)
    num = rx ** 2 * ry ** 2 - rx ** 2 * y1 ** 2 - ry ** 2 * x1 ** 2
    coef = np.sqrt(max(0.0, num / (rx ** 2 * y1 ** 2 + ry ** 2 * x1 ** 2)))
    if large == sweep:
        coef = -coef
    cx1, cy1 = coef * rx * y1 / ry, -coef * ry * x1 / rx
    cx = c * cx1 - s * cy1 + (p0[0] + p1[0]) / 2
    cy = s * cx1 + c * cy1 + (p0[1] + p1[1]) / 2

    def ang(ux, uy, vx, vy):
        a = np.arctan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a
    th1 = ang(1, 0, (x1 - cx1) / rx, (y1 - cy1) / ry)
    dth = ang((x1 - cx1) / rx, (y1 - cy1) / ry, (-x1 - cx1) / rx, (-y1 - cy1) / ry)
    if not sweep and dth > 0:
        dth -= 2 * np.pi
    elif sweep and dth < 0:
        dth += 2 * np.pi
    t = th1 + np.linspace(0, dth, n)[1:]
    xs, ys = rx * np.cos(t), ry * np.sin(t)
    return np.stack([c * xs - s * ys + cx, s * xs + c * ys + cy], axis=1)


def parse_path(d: str) -> List[Tuple[np.ndarray, bool]]:
    """Path data -> list of (points (N,2), closed) subpaths."""
    toks = _NUM.findall(d.replace(",", " "))
    subs, cur, pts = [], np.zeros(2), []
    start, last_ctrl, cmd, i = np.zeros(2), None, None, 0

    def num():
        nonlocal i
        v = float(toks[i]); i += 1
        return v

    def flush(closed=False):
        nonlocal pts
        if len(pts) >= 2:
            subs.append((np.array(pts), closed))
        pts = []

    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]; i += 1
            if cmd in "Zz":
                if pts:
                    pts.append(start.copy())
                flush(True); cur = start.copy(); last_ctrl = None
                continue
        rel = cmd.islower(); C = cmd.upper(); base = cur if rel else np.zeros(2)
        if C == "M":
            flush(); cur = base + [num(), num()]; start = cur.copy(); pts = [cur.copy()]
            cmd = "l" if rel else "L"; last_ctrl = None
        elif C == "L":
            cur = base + [num(), num()]; pts.append(cur.copy()); last_ctrl = None
        elif C == "H":
            cur = np.array([(cur[0] if rel else 0) + num(), cur[1]]); pts.append(cur.copy()); last_ctrl = None
        elif C == "V":
            cur = np.array([cur[0], (cur[1] if rel else 0) + num()]); pts.append(cur.copy()); last_ctrl = None
        elif C == "C":
            p1, p2, p3 = base + [num(), num()], base + [num(), num()], base + [num(), num()]
            pts.extend(_cubic(cur, p1, p2, p3)); cur, last_ctrl = p3, p2
        elif C == "S":
            p1 = 2 * cur - last_ctrl if last_ctrl is not None else cur.copy()
            p2, p3 = base + [num(), num()], base + [num(), num()]
            pts.extend(_cubic(cur, p1, p2, p3)); cur, last_ctrl = p3, p2
        elif C == "A":
            rx, ry, phi, large, sweep = num(), num(), num(), int(num()), int(num())
            p = base + [num(), num()]
            pts.extend(_arc(cur, rx, ry, phi, large, sweep, p)); cur, last_ctrl = p, None
        else:
            raise ValueError(f"unsupported path command {cmd}")
    flush()
    return subs


def _matrix(a: Dict[str, str]):
    m = re.search(r"matrix\(([^)]+)\)", a.get("transform", ""))
    if not m:
        return None
    a_, b, c, d, e, f = [float(x) for x in re.split(r"[ ,]+", m.group(1).strip())]
    return np.array([[a_, c, e], [b, d, f]])


@lru_cache(maxsize=None)
def piece_elements(symbol: str):
    """
    'K','q',... -> tuple of elements in SVG painting order. Each element:
      {"subpaths": [(points in 0..45 coords, closed)], "fill": rgb|None,
       "stroke": rgb|None, "width": stroke width in viewBox units}
    """
    svg = chess.svg.PIECES[symbol]
    out, stack = [], [{}]
    # walk tags in order with an attribute stack: groups can be NESTED
    # (the white bishop keeps its white fill on an inner <g fill="#fff">)
    for m in re.finditer(r"<(/?)(g|path|circle)\b([^>]*?)(/?)>", svg):
        closing, name, body, selfclose = m.groups()
        if name == "g":
            if closing:
                stack.pop()
            else:
                inh = {k: v for k, v in stack[-1].items()}
                inh.update({k: v for k, v in _attrs(m.group(0)).items()
                            if k in ("fill", "stroke", "stroke-width")})
                stack.append(inh)
            continue
        a = {**stack[-1], **_attrs(m.group(0))}
        if name == "circle":
            cx, cy, r = float(a["cx"]), float(a["cy"]), float(a["r"])
            t = np.linspace(0, 2 * np.pi, 24)
            subs = [(np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1), True)]
        else:
            subs = parse_path(a["d"])
        M = _matrix(a)
        if M is not None:
            subs = [(p @ M[:, :2].T + M[:, 2], cl) for p, cl in subs]
        out.append({"subpaths": subs, "fill": _color(a.get("fill")), "stroke": _color(a.get("stroke")),
                    "width": float(a.get("stroke-width", 1.5))})
    return tuple(out)


SYMBOL = {"pawn": "p", "knight": "n", "bishop": "b", "rook": "r", "queen": "q", "king": "k"}


def symbol_for(type_name: str) -> str:
    colour, kind = type_name.split("_", 1)
    s = SYMBOL[kind]
    return s.upper() if colour == "white" else s
