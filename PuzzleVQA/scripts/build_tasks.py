"""
Build dataset/<puzzle>/answers.jsonl: question/answer records over the built images.

    python scripts/build_tasks.py                         # every puzzle
    python scripts/build_tasks.py --puzzles chess sudoku
    python scripts/build_tasks.py --per-template 100 --seed 0   # older mode: 100 balanced images per template

For each puzzle:
  1. copy tasks/templates/<puzzle>.yaml to dataset/<puzzle>/questions.yaml
  2. load every annotation in dataset/<puzzle>/annotations/
  3. for each template (q1..q5):
       - answer EVERY question of the template on EVERY image
         (tasks/answers/<puzzle>.py; None = no single correct answer -> skipped)
       - default: keep every image, so each image is asked every question of every
         template. With --per-template N, keep only N images per template, picked
         greedily so the answers come out as balanced as the images allow
       - write one record per (image, answerable question)
  4. print per-template counts and the answer spread

One record:
  {"image": "chess/images/chess_00001.png", "puzzle_id": "chess_00001", "puzzle": "chess",
   "difficulty": "easy", "perturbation": "clean", "template": "q1", "category": "existence",
   "question": "...", "answer": "Yes, <box> 395, 455, 50, 51 </box>", "options": ["Yes", "No"],
   "answer_option": "Yes", "boxes": {"white queen": [[395, 455, 50, 51]]}}
"""
from __future__ import annotations
import argparse
import collections
import glob
import itertools
import json
import os
import random
import re
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import yaml
from tasks.answers import answers_for

PUZZLES = ["chess", "maze", "sudoku", "minesweeper", "nlnavigation", "nonogram",
           "skyscraper", "aquarium", "treesandtents", "starbattle", "tango"]


def expand(t):
    """Template -> [(question text, slots dict)], same order as its `questions` list."""
    names = list(dict.fromkeys(re.findall(r"{(\w+)}", t["question"])))
    rows = t["combos"] if "combos" in t else itertools.product(*[t[n] for n in names])
    out = []
    for r in rows:
        slots = dict(zip(names, r))
        q = t["question"]
        for n, v in slots.items():
            q = q.replace("{%s}" % n, str(v), 1)
        q = re.sub(r"\ba ([aeiou8])", r"an \1", q)
        out.append((q, slots))
    assert [q for q, _ in out] == t["questions"], f"expansion differs from the written questions: {t['question']}"
    return out


def choose_images(table, n, rng):
    """
    table: image_id -> [(question, answer_option), ...] for that image's answerable questions.
    Greedy: each step takes the image whose answers are rarest so far (sum of 1 / (1 + count)).
    """
    counts = collections.Counter()
    left = list(table)
    rng.shuffle(left)                                # random tie-break
    chosen = []
    while left and len(chosen) < n:
        best = max(left, key=lambda i: sum(1 / (1 + counts[qa]) for qa in table[i]))
        if not table[best]:
            break                                    # nothing answerable remains
        chosen.append(best)
        left.remove(best)
        counts.update(table[best])
    return chosen


def build(puzzle, data_root, per_template, seed):
    src = os.path.join(ROOT, "tasks", "templates", f"{puzzle}.yaml")
    out_dir = os.path.join(data_root, puzzle)
    shutil.copyfile(src, os.path.join(out_dir, "questions.yaml"))
    templates = yaml.safe_load(open(src))
    rules = answers_for(puzzle)

    anns = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "annotations", "*.json"))):
        a = json.load(open(f))
        anns[a["puzzle_id"]] = a
    if not anns:
        raise SystemExit(f"{puzzle}: no annotations in {out_dir}/annotations -- run scripts/build.py first")

    records, report = [], []
    for qid, t in templates.items():
        qs = expand(t)
        answers = {}                                 # (image, question) -> Answer
        table = {}
        for pid, a in anns.items():
            table[pid] = []
            for q, slots in qs:
                ans = rules[qid](slots, a)
                if ans is not None:
                    answers[(pid, q)] = ans
                    table[pid].append((q, ans.option))
        if per_template:
            chosen = choose_images(table, per_template, random.Random(f"{seed}:{puzzle}:{qid}"))
        else:
            chosen = list(anns)                      # every image, every question

        spread = collections.Counter()
        for pid in sorted(chosen):
            a = anns[pid]
            for q, _ in qs:
                ans = answers.get((pid, q))
                if ans is None:
                    continue
                spread[ans.option if t["category"] != "notation" or ans.option in ("Yes", "No")
                       else ("located" if ans.option != "No" else "No")] += 1
                records.append({
                    "image": f"{puzzle}/images/{pid}.png", "puzzle_id": pid, "puzzle": puzzle,
                    "difficulty": a.get("difficulty"), "perturbation": a.get("perturbation", "clean"),
                    "template": qid, "category": t["category"], "question": q,
                    "answer": ans.answer, "options": t["options"], "answer_option": ans.option,
                    "boxes": ans.boxes,
                })
        n_rec = sum(spread.values())
        report.append(f"  {qid} {t['category']:<10} {len(chosen):3d} images  {n_rec:5d} records "
                      f"(of {len(chosen) * len(qs)})  " + ", ".join(f"{k} {v}" for k, v in spread.most_common()))

    with open(os.path.join(out_dir, "answers.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"[{puzzle}] {len(records)} records -> {out_dir}/answers.jsonl")
    print("\n".join(report))
    return len(records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--puzzles", nargs="+", default=PUZZLES, choices=PUZZLES)
    p.add_argument("--root", default=os.path.join(ROOT, "dataset"))
    p.add_argument("--per-template", type=int, default=0,
                   help="0 (default) = every image answers every question; N = keep N balanced images per template")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    total = sum(build(z, a.root, a.per_template, a.seed) for z in a.puzzles)
    print(f"TOTAL {total} records")


if __name__ == "__main__":
    main()
