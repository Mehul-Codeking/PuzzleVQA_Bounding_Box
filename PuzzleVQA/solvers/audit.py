"""
Uniqueness audit: how often does the VISIBLE state determine the answer?

    python solvers/audit.py                       # sample from the generators
    python solvers/audit.py --root dataset       # audit what is on disk
    python solvers/audit.py --n 50 --reveal-frac 0.5

Prints a unique-rate per task and difficulty. Only instances reported `unique`
can carry a deduction-tier question; `multi` and `budget` instances are still
perfectly good for the perception and constraint-grounding tiers, where the
answer is read off the image rather than derived.

A `solver-bug` column that is anything but zero means a solver failed to find
the generator's own solution, which is a defect in the solver, never in the
puzzle -- every generator builds backwards from a real solution.
"""
from __future__ import annotations
import argparse
import collections
import glob
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import solvers

DIFFICULTIES = ["easy", "medium", "hard"]


def audit_generated(tasks, n, node_cap, reveal_frac):
    rows = []
    for task in tasks:
        gen = importlib.import_module(f"generators.{task}_generator")
        for d in DIFFICULTIES:
            c = collections.Counter()
            for seed in range(n):
                kw = {"reveal_frac": reveal_frac} if reveal_frac is not None else {}
                try:
                    st = gen.generate(difficulty=d, seed=seed, **kw)
                except ValueError:
                    c["gen-skip"] += 1
                    continue
                try:
                    k = solvers.count_solutions(task, st, cap=2, node_cap=node_cap)
                except solvers.SearchExhausted:
                    c["budget"] += 1
                    continue
                c["solver-bug" if k == 0 else ("unique" if k == 1 else "multi")] += 1
            rows.append((task, d, c))
    return rows


def audit_disk(root, tasks, node_cap):
    rows = []
    for task in tasks:
        per = collections.defaultdict(collections.Counter)
        pat = os.path.join(root, task, "*", "clean", "annotations", "*.json")
        for path in sorted(glob.glob(pat)):
            with open(path, encoding="utf-8") as f:
                st = json.load(f)["state"]
            d = st.get("difficulty", "?")
            try:
                k = solvers.count_solutions(task, st, cap=2, node_cap=node_cap)
            except solvers.SearchExhausted:
                per[d]["budget"] += 1
                continue
            per[d]["solver-bug" if k == 0 else ("unique" if k == 1 else "multi")] += 1
        for d in DIFFICULTIES:
            if per[d]:
                rows.append((task, d, per[d]))
    return rows


def report(rows):
    print(f"{'task':15s} {'diff':7s} {'unique':>7s} {'multi':>7s} {'budget':>7s} "
          f"{'bug':>5s} {'unique %':>9s}")
    for task, d, c in rows:
        tot = c["unique"] + c["multi"] + c["budget"]
        pct = 100.0 * c["unique"] / tot if tot else float("nan")
        print(f"{task:15s} {d:7s} {c['unique']:>7d} {c['multi']:>7d} {c['budget']:>7d} "
              f"{c['solver-bug']:>5d} {pct:>8.1f}%")
    bugs = sum(c["solver-bug"] for _, _, c in rows)
    if bugs:
        print(f"\n!! {bugs} instance(s) where the solver could not find the generator's own "
              f"solution -- that is a solver bug, fix before trusting any of this")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="audit built data instead of fresh samples")
    ap.add_argument("--tasks", nargs="*", default=solvers.TASKS)
    ap.add_argument("--n", type=int, default=30, help="samples per difficulty when generating")
    ap.add_argument("--node-cap", type=int, default=400_000)
    ap.add_argument("--reveal-frac", type=float, default=None)
    a = ap.parse_args()
    rows = (audit_disk(a.root, a.tasks, a.node_cap) if a.root
            else audit_generated(a.tasks, a.n, a.node_cap, a.reveal_frac))
    report(rows)


if __name__ == "__main__":
    main()
