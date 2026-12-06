"""
Generic builder for every puzzle: generator -> renderer -> (perturbation) ->
validation -> legibility gate -> disk. The ONLY disk writer.

    python scripts/build.py --task chess                      # 500 clean puzzles
    python scripts/build.py --task chess --n 30               # quick test
    python scripts/build.py --task all                        # every puzzle
    python scripts/build.py --task sudoku --perturb motion_blur --out dataset_perturbed

OUTPUT (no train/val/test split; split later by image):
    <out>/<task>/annotations/<task>_00001.json
    <out>/<task>/images/<task>_00001.png

NAMING: <task>_<nnnnn>, from 00001 (schemas/ids.py). The name is the puzzle, not
the rendering: the annotation's "perturbation" field says how it was drawn
("clean", "blur/motion", "hand_drawn/L2_average"). A perturbed build into another
--out root reuses the same names and seeds, so <out_a>/chess/images/chess_00007.png
and <out_b>/chess/images/chess_00007.png show the same puzzle.

DIFFICULTY: n is split evenly over easy / medium / hard (500 -> 167 / 167 / 166),
numbered in that order, and recorded in each annotation.

SEEDS: puzzle k of difficulty d is generated from SEED_BASE + d * DIFF_BLOCK + k.
A sample that fails validation is skipped and the next seed is tried, so the
numbering stays gap-free; the seed actually used is stored in the annotation.

CHESS draws from the Lichess mate-in-N files. Mate-in-1 has only 13 puzzles rated
2000+, so each difficulty uses its own mate length (CHESS_MATE_LEN); the rating
band still sets the difficulty.
"""
from __future__ import annotations
import argparse
import importlib
import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from segmentation.masks import fill_boxes_and_areas
from segmentation.validate import validate, summarise
from renderers.sketch_style import SKILLS, SKILL_FOLDER, is_sketch_style
from perturbations.apply import apply_perturbation, DEFAULT_TEST_SET, ALIASES, test_subdir
from schemas.ids import puzzle_id

TASKS = ["chess", "maze", "sudoku", "minesweeper", "nlnavigation",
         "nonogram", "skyscraper", "aquarium", "treesandtents", "starbattle",
         "tango"]
DIFFICULTIES = ["easy", "medium", "hard"]

SEED_BASE = 1_000_000
DIFF_BLOCK = 100_000            # seeds per difficulty; retries stay inside the block
MAX_TRIES = 5                   # attempts allowed per wanted sample before giving up
CHESS_MATE_LEN = {"easy": 1, "medium": 2, "hard": 3}


def per_difficulty(n):
    """500 -> {'easy': 167, 'medium': 167, 'hard': 166}"""
    q, r = divmod(n, len(DIFFICULTIES))
    return {d: q + (1 if i < r else 0) for i, d in enumerate(DIFFICULTIES)}


def perturbation_name(perturb, render_style):
    if is_sketch_style(render_style):
        return f"hand_drawn/{SKILL_FOLDER[render_style]}"
    if perturb and perturb != "none":
        return test_subdir(perturb)
    return "clean"


def make_sample(gen, ren, task, pid, difficulty, seed, perturb=None, severity="moderate",
                render_style="clean", gen_kwargs=None):
    """One puzzle -> (img, scene, errors). Nothing is written here."""
    kw = dict(gen_kwargs or {})
    if task == "chess":
        kw.setdefault("mate_len", CHESS_MATE_LEN[difficulty])
        kw["split"] = "all"
    state = gen.generate(difficulty=difficulty, seed=seed, **kw)

    img, label, scene = ren.render(state, pid, render_style)
    scene = fill_boxes_and_areas(scene, label)
    perturbed = bool(perturb and perturb != "none")
    if perturbed:
        img, label, scene = apply_perturbation(img, label, scene, perturb, severity,
                                               np.random.default_rng(seed))

    n_expected = len(scene.things()) if perturbed else ren.expected_thing_count(state)
    errs = validate(scene, label, expected_thing_count=n_expected,
                    state_decoder=None if perturbed else ren.decode_state)
    if not errs and not perturbed:
        dec = ren.decode_state(label, scene) or {}
        if "_decode_error" in dec:
            errs = [dec["_decode_error"]]
    legibility = getattr(ren, "check_legibility", None)
    if not errs and is_sketch_style(render_style) and legibility is not None:
        errs = legibility(label, state)              # drawing must not change the puzzle
    scene.seed = seed
    return img, scene, errs


def build(task, n=500, out_root="dataset", perturb=None, severity="moderate",
          render_style="clean", gen_kwargs=None):
    gen = importlib.import_module(f"generators.{task}_generator")
    ren = importlib.import_module(f"renderers.{task}_renderer")
    if is_sketch_style(render_style) and not getattr(ren, "SUPPORTS_SKETCH", False):
        raise SystemExit(f"{task} has no hand-drawn renderer (SUPPORTS_SKETCH is not set).")
    if is_sketch_style(render_style) and perturb and perturb != "none":
        raise SystemExit("--perturb and a sketch --render-style are separate families; use one.")

    if task == "chess":                              # finite pool: check before building
        cap = getattr(gen, "pool_capacity")
        for d, k in per_difficulty(n).items():
            have = cap(d, "all", mate_len=CHESS_MATE_LEN[d])
            if have < k:
                raise SystemExit(f"chess {d}: pool holds {have} puzzles, {k} requested")

    img_dir = os.path.join(out_root, task, "images")
    ann_dir = os.path.join(out_root, task, "annotations")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)
    pert = perturbation_name(perturb, render_style)

    results, idx = {}, 1
    for d_i, difficulty in enumerate(DIFFICULTIES):
        want = per_difficulty(n)[difficulty]
        seed = SEED_BASE + d_i * DIFF_BLOCK
        made = tries = 0
        while made < want:
            if tries >= want * MAX_TRIES:
                raise SystemExit(f"{task} {difficulty}: only {made}/{want} valid after {tries} tries")
            pid = puzzle_id(task, idx)
            tries += 1
            try:
                img, scene, errs = make_sample(gen, ren, task, pid, difficulty, seed,
                                               perturb, severity, render_style, gen_kwargs)
            except ValueError as e:
                errs = [f"generator: {e}"]
            seed += 1
            if errs:
                results[f"{pid}@seed{seed - 1}"] = errs
                continue
            results[pid] = []
            ann = asdict(scene)
            ann.update(difficulty=difficulty, perturbation=pert)
            img.save(os.path.join(img_dir, f"{pid}.png"))
            with open(os.path.join(ann_dir, f"{pid}.json"), "w", encoding="utf-8") as f:
                json.dump(ann, f, indent=2)
            made += 1
            idx += 1

    print(f"[{task} {pert}] {idx - 1} written | " + summarise(results))
    return results


def main(task=None):
    p = argparse.ArgumentParser()
    if task is None:
        p.add_argument("--task", required=True, choices=TASKS + ["all"])
    p.add_argument("--n", type=int, default=500, help="puzzles per task (split evenly over difficulties)")
    p.add_argument("--out", default="dataset")
    p.add_argument("--perturb", default=None,
                   choices=["none"] + DEFAULT_TEST_SET + list(ALIASES) + ["flip_h", "lowres"])
    p.add_argument("--severity", default="moderate", choices=["mild", "moderate", "severe"])
    p.add_argument("--render-style", default="clean", choices=["clean"] + list(SKILLS))
    p.add_argument("--reveal-frac", type=float, default=None,
                   help="override how much of the solution is drawn as given state "
                        "(nonogram, skyscraper, starbattle, aquarium, treesandtents)")
    a = p.parse_args()
    kw = {"reveal_frac": a.reveal_frac} if a.reveal_frac is not None else {}
    tasks = TASKS if (task or a.task) == "all" else [task or a.task]
    for t in tasks:
        build(t, a.n, a.out, a.perturb, a.severity, a.render_style, kw)


if __name__ == "__main__":
    main()
