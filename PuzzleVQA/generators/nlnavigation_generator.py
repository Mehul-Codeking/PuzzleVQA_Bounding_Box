"""
NL Navigation generator.

A synthetic landmark graph described in natural language via cardinal
directions. Positions come from the direction constraints themselves, so the
node-link rendering is a faithful diagram of the puzzle rather than an
arbitrary layout.
"""
from __future__ import annotations
import random
from collections import deque
from typing import Dict, List, Optional, Tuple

LANDMARKS = ["Library", "Museum", "Cafe", "Hospital", "Park", "School",
             "Bakery", "Bank", "Church", "Market", "Station", "Garden",
             "Tower", "Bridge", "Theatre", "Stadium"]

DIRS = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}

DIFFICULTY = {"easy": {"n": 5}, "medium": {"n": 8}, "hard": {"n": 11}}


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    cfg = dict(DIFFICULTY[difficulty])
    cfg.update(overrides)
    n = cfg["n"]
    rng = random.Random(seed)

    names = rng.sample(LANDMARKS, n)
    pos: Dict[str, Tuple[int, int]] = {names[0]: (0, 0)}
    edges: List[Tuple[str, str, str]] = []
    placed = [names[0]]

    for name in names[1:]:
        for _ in range(60):
            anchor = rng.choice(placed)
            ax, ay = pos[anchor]
            d = rng.choice(list(DIRS))
            dx, dy = DIRS[d]
            cand = (ax + dx, ay + dy)
            if cand in pos.values():
                continue
            pos[name] = cand
            edges.append((anchor, name, d))
            placed.append(name)
            break
        else:
            continue

    names = [nm for nm in names if nm in pos]
    start = names[0]
    target = rng.choice([nm for nm in names if nm != start])

    adj: Dict[str, List[str]] = {nm: [] for nm in names}
    for a, b, _ in edges:
        adj[a].append(b)
        adj[b].append(a)

    q = deque([start])
    prev: Dict[str, Optional[str]] = {start: None}
    while q:
        cur = q.popleft()
        if cur == target:
            break
        for nxt in adj[cur]:
            if nxt not in prev:
                prev[nxt] = cur
                q.append(nxt)

    path = None
    if target in prev:
        path, cur = [], target
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path = path[::-1]

    sentences = [f"{b} is {d} of {a}." for (a, b, d) in edges]

    return {
        "landmarks": sorted(names),
        "edges": [list(e) for e in edges],
        "positions": {k: list(v) for k, v in sorted(pos.items())},
        "start": start,
        "target": target,
        "path": path,
        "text": "\n".join(sentences) + f"\n\nStart: {start}\nFind the nearest {target}.",
        "difficulty": difficulty,
        "seed": seed,
    }
