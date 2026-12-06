"""
Pixel transforms for the test-set perturbation families.

Every function: (image, label, **params) -> (image, label).
  * Photometric / noise / blur: image only; objects do not move, label unchanged.
  * Geometric (rotation, flip, perspective, elastic) and resolution changes
    warp the LABEL with NEAREST sampling alongside the image, so class and
    instance ids stay discrete. Boxes are re-derived from the warped label.

Only numpy + Pillow are used, so this runs anywhere the renderers run.
"""
from __future__ import annotations
from io import BytesIO
from typing import Optional, Tuple
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

Pair = Tuple[Image.Image, np.ndarray]


def _rng(rng): return rng if rng is not None else np.random.default_rng()
def _clip(a): return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
def _planes(label): return [Image.fromarray(label[:, :, k].astype(np.int32), mode="I") for k in (0, 1)]
def _stack(planes): return np.stack([np.array(p) for p in planes], axis=-1).astype(np.int32)


# ------------------------------------------------------------------ noise
def gaussian_noise(image, label, sigma=18, rng=None) -> Pair:
    a = np.array(image).astype(np.float32)
    return _clip(a + _rng(rng).normal(0, sigma, a.shape)), label


def shot_noise(image, label, photons=25, rng=None) -> Pair:
    """Poisson (photon-count) noise: fewer photons -> noisier."""
    a = np.array(image).astype(np.float32) / 255.0
    return _clip(_rng(rng).poisson(a * photons) / photons * 255.0), label


def impulse_noise(image, label, amount=0.03, rng=None) -> Pair:
    """Salt-and-pepper: a fraction of pixels forced to black or white."""
    a = np.array(image).copy(); r = _rng(rng)
    m = r.random(a.shape[:2]) < amount
    a[m] = np.where(r.random((int(m.sum()), 1)) < 0.5, 0, 255)
    return Image.fromarray(a), label


def speckle_noise(image, label, sigma=0.18, rng=None) -> Pair:
    """Multiplicative noise: x + x * N(0, sigma)."""
    a = np.array(image).astype(np.float32)
    return _clip(a + a * _rng(rng).normal(0, sigma, a.shape)), label


# ------------------------------------------------------------------ blur
def gaussian_blur(image, label, radius=2.5, rng=None) -> Pair:
    return image.filter(ImageFilter.GaussianBlur(radius)), label


def _average_shifts(a, offsets):
    H, W = a.shape[:2]; pad = max(max(abs(dx), abs(dy)) for dx, dy in offsets)
    P = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="edge"); acc = np.zeros_like(a, dtype=np.float32)
    for dx, dy in offsets:
        acc += P[pad + dy: pad + dy + H, pad + dx: pad + dx + W]
    return acc / len(offsets)


def motion_blur(image, label, length=11, angle=None, rng=None) -> Pair:
    """Straight-line camera shake: average along a direction."""
    ang = np.radians(_rng(rng).uniform(0, 180) if angle is None else angle)
    ts = np.linspace(-(length - 1) / 2, (length - 1) / 2, int(length))
    offs = sorted({(int(round(t * np.cos(ang))), int(round(t * np.sin(ang)))) for t in ts})
    return _clip(_average_shifts(np.array(image).astype(np.float32), offs)), label


def defocus_blur(image, label, radius=3, rng=None) -> Pair:
    """Out-of-focus lens: uniform disk kernel (differs from Gaussian blur)."""
    r = int(np.ceil(radius))
    offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= radius * radius]
    return _clip(_average_shifts(np.array(image).astype(np.float32), offs)), label


# ------------------------------------------------------------------ digital
def pixelate(image, label, factor=0.3, rng=None) -> Pair:
    w, h = image.size
    small = image.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.NEAREST)
    return small.resize((w, h), Image.NEAREST), label


def jpeg(image, label, quality=15, rng=None) -> Pair:
    buf = BytesIO(); image.save(buf, format="JPEG", quality=int(quality)); buf.seek(0)
    return Image.open(buf).convert("RGB"), label


def posterize(image, label, bits=3, rng=None) -> Pair:
    return ImageOps.posterize(image.convert("RGB"), int(bits)), label


def elastic(image, label, alpha=8.0, grid=80, rng=None) -> Pair:
    """
    Smooth random displacement field (alpha px) sampled every `grid` px and
    upsampled. Image resampled bilinearly, label with nearest neighbour.
    Stresses straight-line/grid reading specifically.
    """
    r = _rng(rng); W, H = image.size
    gx, gy = max(2, W // grid), max(2, H // grid)
    def field():
        f = Image.fromarray(r.uniform(-1, 1, (gy, gx)).astype(np.float32), mode="F")
        return np.array(f.resize((W, H), Image.BICUBIC)) * alpha
    dx, dy = field(), field()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sx, sy = np.clip(xx + dx, 0, W - 1), np.clip(yy + dy, 0, H - 1)
    a = np.array(image).astype(np.float32)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    wx, wy = (sx - x0)[..., None], (sy - y0)[..., None]
    out = (a[y0, x0] * (1 - wx) * (1 - wy) + a[y0, x1] * wx * (1 - wy)
           + a[y1, x0] * (1 - wx) * wy + a[y1, x1] * wx * wy)
    lab = label[np.rint(sy).astype(int), np.rint(sx).astype(int)]
    return _clip(out), lab


# ------------------------------------------------------------------ geometric
def rot180(image, label, rng=None) -> Pair:
    """Exact half turn, lossless."""
    return image.rotate(180), np.rot90(label, 2, axes=(0, 1)).copy()


def tilt(image, label, degrees=15, rng=None) -> Pair:
    """Small arbitrary rotation, canvas expanded; corners filled black / background."""
    d = float(degrees) * (1 if _rng(rng).random() < 0.5 else -1)
    img = image.rotate(-d, resample=Image.BICUBIC, expand=True, fillcolor=(0, 0, 0))
    planes = [p.rotate(-d, resample=Image.NEAREST, expand=True, fillcolor=0) for p in _planes(label)]
    return img, _stack(planes)


def flip_h(image, label, rng=None) -> Pair:
    return image.transpose(Image.FLIP_LEFT_RIGHT), label[:, ::-1].copy()


def flip_v(image, label, rng=None) -> Pair:
    return image.transpose(Image.FLIP_TOP_BOTTOM), label[::-1].copy()


def _perspective_coeffs(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def perspective(image, label, strength=0.12, rng=None) -> Pair:
    """Keystone warp, as if photographed at an angle. Orientation is preserved."""
    r = _rng(rng); W, H = image.size; s = strength
    src = [(0, 0), (W, 0), (W, H), (0, H)]
    dst = [(r.uniform(0, s) * W, r.uniform(0, s) * H), (W - r.uniform(0, s) * W, r.uniform(0, s) * H),
           (W - r.uniform(0, s) * W, H - r.uniform(0, s) * H), (r.uniform(0, s) * W, H - r.uniform(0, s) * H)]
    c = _perspective_coeffs(src, dst)
    img = image.transform((W, H), Image.PERSPECTIVE, c, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
    planes = [p.transform((W, H), Image.PERSPECTIVE, c, resample=Image.NEAREST, fillcolor=0) for p in _planes(label)]
    return img, _stack(planes)


# ------------------------------------------------------------------ tone
def grayscale(image, label, rng=None) -> Pair:
    return image.convert("L").convert("RGB"), label


def low_contrast(image, label, factor=0.45, rng=None) -> Pair:
    return ImageEnhance.Contrast(image).enhance(factor), label


def vignette(image, label, strength=0.55, rng=None) -> Pair:
    """
    Uneven lighting of a photographed printout: radial falloff plus a linear
    exposure gradient in a random direction. Our stand-in for ImageNet-C's
    weather corruptions, which assume outdoor physics that a rendered grid lacks.
    """
    r = _rng(rng); W, H = image.size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rad = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / np.sqrt(2)
    ang = r.uniform(0, 2 * np.pi)
    grad = ((xx / W - 0.5) * np.cos(ang) + (yy / H - 0.5) * np.sin(ang))
    gain = (1 - strength * rad ** 2) * (1 + 0.5 * strength * grad)
    return _clip(np.array(image).astype(np.float32) * gain[..., None]), label


# ------------------------------------------------------------------ resolution (kept, not in the default tree)
def lowres(image, label, factor=0.4, rng=None) -> Pair:
    w, h = image.size; nw, nh = max(1, int(w * factor)), max(1, int(h * factor))
    return image.resize((nw, nh), Image.BILINEAR), _stack([p.resize((nw, nh), Image.NEAREST) for p in _planes(label)])
