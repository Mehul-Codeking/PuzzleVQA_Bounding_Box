"""
Render the localization pipeline diagram to PNG.

The LaTeX source carries a TikZ version of the same diagram, which is what the
document actually includes -- it is vector, themeable and editable in Overleaf
without round-tripping through this script. This PNG exists for slides, READMEs
and anywhere a raster is simply easier.

    python docs/make_architecture.py
"""
from __future__ import annotations
import os

from PIL import Image, ImageDraw, ImageFont

W, H, S = 1680, 1020, 2          # S = supersample factor, downscaled at the end
BG = (255, 255, 255)
INK = (28, 30, 38)
MUTED = (112, 118, 132)
BOX = (247, 248, 251)
EDGE = (186, 192, 204)
ACCENT = (36, 98, 180)
GREEN = (28, 126, 92)
RED = (184, 58, 52)


def font(size, bold=False):
    for name in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
                 ("arialbd.ttf" if bold else "arial.ttf")):
        for root in ("C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/", ""):
            try:
                return ImageFont.truetype(root + name, size * S)
            except OSError:
                continue
    return ImageFont.load_default()


def box(d, xy, title, lines, accent=EDGE, fill=BOX, title_col=INK):
    x0, y0, x1, y1 = [v * S for v in xy]
    d.rounded_rectangle([x0, y0, x1, y1], radius=9 * S, fill=fill, outline=accent, width=2 * S)
    d.rectangle([x0, y0, x0 + 5 * S, y1], fill=accent)
    d.text((x0 + 18 * S, y0 + 11 * S), title, font=font(15, True), fill=title_col)
    for i, ln in enumerate(lines):
        d.text((x0 + 18 * S, y0 + 34 * S + i * 19 * S), ln, font=font(12), fill=MUTED)


def arrow(d, p0, p1, col=INK, label=None, dashed=False):
    x0, y0 = [v * S for v in p0]
    x1, y1 = [v * S for v in p1]
    if dashed:
        n = 22
        for i in range(n):
            if i % 2:
                continue
            a = i / n, (i + 1) / n
            d.line([x0 + (x1 - x0) * a[0], y0 + (y1 - y0) * a[0],
                    x0 + (x1 - x0) * a[1], y0 + (y1 - y0) * a[1]], fill=col, width=2 * S)
    else:
        d.line([x0, y0, x1, y1], fill=col, width=2 * S)
    import math
    ang = math.atan2(y1 - y0, x1 - x0)
    h = 9 * S
    d.polygon([(x1, y1),
               (x1 - h * math.cos(ang - 0.42), y1 - h * math.sin(ang - 0.42)),
               (x1 - h * math.cos(ang + 0.42), y1 - h * math.sin(ang + 0.42))], fill=col)
    if label:
        d.text(((x0 + x1) / 2 + 9 * S, (y0 + y1) / 2 - 17 * S), label, font=font(11), fill=col)


def main():
    img = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(img)

    d.text((60 * S, 34 * S), "PuzzleVQA - localization build pipeline",
           font=font(23, True), fill=INK)
    d.text((60 * S, 68 * S),
           "One path per sample. scripts/build.py is the only component that writes to disk.",
           font=font(13), fill=MUTED)

    # --- sources
    box(d, (60, 118, 380, 212), "common/sources/*.csv",
        ["Lichess puzzle database", "mate_in_1 .. mate_in_5", "CHESS ONLY"], ACCENT)
    box(d, (60, 238, 380, 332), "seeded RNG",
        ["random.Random(seed)", "seed = SPLIT_SEED_BASE[split] + index",
         "the other ten puzzles"], ACCENT)

    # --- generator
    box(d, (470, 160, 820, 290), "generators/<task>_generator.py",
        ["generate(difficulty, seed, split)", "-> state: dict",
         "  rules, solution, clues,", "  givens (revealed subset)"], GREEN)

    # --- renderer
    box(d, (910, 160, 1270, 290), "renderers/<task>_renderer.py",
        ["render(state, puzzle_id, style)", "-> image, label, scene",
         "style = clean | sketch_L0..L3", "draws constraints + given state"], GREEN)

    # --- segmentation
    box(d, (910, 330, 1270, 440), "segmentation/masks.py",
        ["fill_boxes_and_areas(scene, label)", "bbox + area_px from PIXELS,",
         "never estimated"], ACCENT)

    # --- perturbation
    box(d, (470, 330, 820, 440), "perturbations/apply.py",
        ["optional, one of 18 leaves", "geometric warps re-derive boxes",
         "unsafe transforms substituted"], ACCENT)

    # --- validation
    box(d, (470, 490, 1090, 600), "segmentation/validate.py + renderer.decode_state",
        ["thing count == expected     every instance present in the mask",
         "state decoded back from the mask == the generator's state",
         "a sample failing any check is REJECTED, never written"], RED)

    # --- writer
    box(d, (470, 650, 1270, 745), "scripts/build.py   (the only disk writer)",
        ["resolves the leaf folder, assigns <task>_<split>_<variant>_<index>,",
         "checks pool capacity before building so puzzles are never silently repeated"], GREEN)

    # --- outputs
    box(d, (470, 800, 760, 880), "images/", ["<id>.png", "the rendered puzzle"], MUTED)
    box(d, (790, 800, 1080, 880), "annotations/", ["<id>.json", "state + objects + bboxes"], MUTED)
    box(d, (1110, 800, 1270, 880), "overlays/", ["<id>.png", "boxes drawn"], MUTED)

    arrow(d, (380, 165), (470, 200))
    arrow(d, (380, 285), (470, 245))
    arrow(d, (820, 225), (910, 225), label="state")
    arrow(d, (1090, 290), (1090, 330), label="label array")
    arrow(d, (910, 420), (820, 420))
    d.text((836 * S, 428 * S), "image + label", font=font(11), fill=INK)
    arrow(d, (645, 440), (645, 490))
    arrow(d, (1020, 440), (1020, 490))
    arrow(d, (780, 600), (780, 650))
    arrow(d, (610, 745), (610, 800))
    arrow(d, (870, 745), (870, 800))
    arrow(d, (1190, 745), (1190, 800))

    d.text((60 * S, 500 * S), "REJECT", font=font(13, True), fill=RED)
    d.text((60 * S, 522 * S), "on any", font=font(12), fill=MUTED)
    d.text((60 * S, 540 * S), "mismatch", font=font(12), fill=MUTED)
    arrow(d, (175, 520), (470, 520), col=RED, dashed=True)

    d.text((60 * S, 820 * S), "three files", font=font(13, True), fill=INK)
    d.text((60 * S, 842 * S), "per sample", font=font(12), fill=MUTED)
    d.text((60 * S, 866 * S), "(masks removed)", font=font(11), fill=MUTED)

    foot = ("Seed bases are authoritative per split (train 1,000,000 / val 2,000,000 / "
            "test 3,000,000) and are not overridable per leaf,")
    d.text((60 * S, 920 * S), foot, font=font(12), fill=MUTED)
    d.text((60 * S, 942 * S),
           "so every leaf of a split draws the same puzzle at the same index. That is the "
           "pairing invariant the robustness comparison depends on.", font=font(12), fill=MUTED)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out_dir, exist_ok=True)
    img = img.resize((W, H), Image.LANCZOS)
    png = os.path.join(out_dir, "architecture.png")
    img.save(png, dpi=(300, 300))
    img.save(os.path.join(out_dir, "architecture.pdf"), "PDF", resolution=300)
    print("wrote", png)
    print("wrote", png.replace(".png", ".pdf"))


if __name__ == "__main__":
    main()
