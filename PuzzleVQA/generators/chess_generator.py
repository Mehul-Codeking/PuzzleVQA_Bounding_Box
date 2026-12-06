"""
Chess generator backed by the Lichess puzzle database.

CSV LAYOUT CHANGED: fetch_lichess_puzzles.py now writes one file per mate
length -- mate_in_1.csv, mate_in_2.csv, ..., mate_in_5.csv -- rather than a
single mate_in_1.csv pre-filtered to mateIn1 only. This generator's default
path follows that convention: mate_len=N reads mate_in_N.csv from the same
common/sources/ directory, unless csv_path is passed explicitly to override.

Each CSV still carries a mixed Themes column (a mateIn2 puzzle may also be
tagged "middlegame", "fork", etc.), so filtering by theme string on load is
still necessary -- it is not redundant with the per-length file split, it is
a second, independent check that both must agree for a row to be used.

MULTI-MOVE SOLUTIONS: for a mateIn-N puzzle, Moves after the setup move
alternates [solver_move, opponent_reply, solver_move, ...], ending in mate.
The full sequence is walked and every ply's SAN/UCI and resulting FEN is
recorded, not just the final mate -- see full_solution below.

SPLIT DISJOINTNESS: each rating band is permuted with a fixed seed and then cut
into disjoint train/val/test shares (SPLIT_SHARE), so a puzzle drawn for one split
can never appear in another. pool_capacity() reports how many distinct puzzles a
(difficulty, split) can supply; ask for more and puzzles repeat, which is why
scripts/build.py checks it up front rather than discovering it later.

CONTAMINATION NOTE: the Lichess DB is public and almost certainly inside the
training corpus of current frontier models -- what is memorised is the
FEN -> solution mapping. That is irrelevant for perception/segmentation work,
which is what this state currently feeds. It becomes a problem only if the
solution is used to score reasoning, since a model could answer from recall
rather than from the board.
"""
from __future__ import annotations
import csv
import os
import random
from functools import lru_cache
from typing import Dict, List

import chess

SOURCES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "common", "sources")

DIFFICULTY_BANDS = {
    "easy":   (0, 1200),
    "medium": (1200, 2000),
    "hard":   (2000, 10000),
}

MATE_THEME = {1: "mateIn1", 2: "mateIn2", 3: "mateIn3", 4: "mateIn4", 5: "mateIn5"}

# Disjoint per-split shares of each rating bucket. A puzzle reserved for one split
# can never be drawn for another, so cross-split leakage is impossible by
# construction. The previous `pool[seed % len(pool)]` had no such guarantee: with
# only 13 mateIn1 puzzles rated 2000+, the entire "hard" band appeared in train,
# val AND test at once.
SPLIT_SHARE = {"train": (0.0, 0.8), "val": (0.8, 0.9), "test": (0.9, 1.0),
               "all": (0.0, 1.0)}          # whole pool: no split yet (scripts/build.py)

# Fixed so the slices are stable across runs and across mate lengths. Changing it
# reshuffles which puzzle belongs to which split and invalidates any built data.
POOL_SHUFFLE_SEED = 20251009


def _default_csv_path(mate_len: int) -> str:
    return os.path.join(SOURCES_DIR, f"mate_in_{mate_len}.csv")


@lru_cache(maxsize=None)
def _load(csv_path: str, mate_len: int) -> Dict[str, List[dict]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"{csv_path} not found. Run common/sources/fetch_lichess_puzzles.py "
            f"first -- pass --mate-lens {mate_len} to fetch this specific file, "
            f"or omit --mate-lens to fetch all of 1-5."
        )

    theme = MATE_THEME[mate_len]
    expected_moves = 1 + (2 * mate_len - 1)
    buckets: Dict[str, List[dict]] = {k: [] for k in DIFFICULTY_BANDS}

    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            themes = row.get("Themes", "")
            if theme not in themes.split():
                continue
            moves = row.get("Moves", "").split()
            if len(moves) != expected_moves:
                continue
            try:
                rating = int(row["Rating"])
            except (KeyError, ValueError):
                continue
            for name, (lo, hi) in DIFFICULTY_BANDS.items():
                if lo <= rating < hi:
                    buckets[name].append({
                        "puzzle_id": row.get("PuzzleId", ""),
                        "fen": row["FEN"],
                        "moves": moves,
                        "rating": rating,
                    })
                    break
    return buckets


@lru_cache(maxsize=None)
def _split_slice(csv_path: str, mate_len: int, difficulty: str, split: str) -> tuple:
    """
    Pool indices reserved for `split`, as a tuple so it can be cached.

    The pool is permuted with a fixed seed before slicing, which de-correlates the
    split assignment from the CSV's rating order -- a contiguous unshuffled slice
    would hand each split a different slice of the rating distribution.
    """
    pool = _load(csv_path, mate_len).get(difficulty, [])
    order = list(range(len(pool)))
    random.Random(POOL_SHUFFLE_SEED).shuffle(order)
    lo, hi = SPLIT_SHARE[split]
    return tuple(order[int(lo * len(order)):int(hi * len(order))])


def pool_capacity(difficulty: str, split: str = "train", mate_len: int = 1,
                  csv_path: str = None) -> int:
    """
    How many DISTINCT puzzles this (difficulty, split) can supply.

    Callers that know how many samples they want should check this first --
    requesting more than the capacity silently repeats puzzles. scripts/build.py
    does exactly that check. Kept separate from generate() because the generator
    only ever sees one seed and cannot know the requested count.
    """
    csv_path = os.path.abspath(csv_path or _default_csv_path(mate_len))
    return len(_split_slice(csv_path, mate_len, difficulty, split))


def generate(difficulty: str = "medium", seed: int = 0, **overrides) -> Dict:
    """
    overrides:
        mate_len : int, 1-5, default 1.
        split    : "train" | "val" | "test", default "train". Selects which
                   disjoint share of the rating band to draw from, so the same
                   puzzle is never handed to two different splits.
        csv_path : str, override the default per-mate-length CSV location.
    """
    mate_len = int(overrides.get("mate_len", 1))
    if mate_len not in MATE_THEME:
        raise ValueError(f"mate_len must be 1-5, got {mate_len}")

    split = overrides.get("split", "train")
    if split not in SPLIT_SHARE:
        raise ValueError(f"split must be one of {sorted(SPLIT_SHARE)}, got {split!r}")

    csv_path = overrides.get("csv_path", _default_csv_path(mate_len))
    buckets = _load(os.path.abspath(csv_path), mate_len)
    pool = buckets.get(difficulty, [])
    if not pool:
        raise ValueError(
            f"no mateIn{mate_len} puzzles in difficulty bucket '{difficulty}' "
            f"for {csv_path} -- this rating band may genuinely be thin or "
            f"empty in the Lichess DB for this mate length (check with "
            f"fetch_lichess_puzzles.py's printed rating-band summary); fetch "
            f"more rows with a larger --n if the file exists but is short"
        )
    ids = _split_slice(os.path.abspath(csv_path), mate_len, difficulty, split)
    if not ids:
        raise ValueError(
            f"the '{difficulty}' mateIn{mate_len} band holds {len(pool)} puzzle(s), too few "
            f"to give split '{split}' a share of {SPLIT_SHARE[split]} -- fetch more rows with "
            f"fetch_lichess_puzzles.py --n, or drop this difficulty for this mate length"
        )
    pool_index = ids[seed % len(ids)]
    row = pool[pool_index]

    board = chess.Board(row["fen"])
    board.push(chess.Move.from_uci(row["moves"][0]))

    solution_moves = row["moves"][1:]
    steps = []
    b = board.copy()
    for i, uci in enumerate(solution_moves):
        mv = chess.Move.from_uci(uci)
        san = b.san(mv)
        b.push(mv)
        steps.append({
            "ply": i, "uci": uci, "san": san,
            "by": "solver" if i % 2 == 0 else "opponent",
            "fen_after": b.fen(), "is_mate": b.is_checkmate(),
        })
    assert steps[-1]["is_mate"], (
        f"puzzle {row['puzzle_id']} solution does not end in checkmate -- "
        f"data or parsing problem, not a generator bug to silently swallow"
    )

    pieces = []
    for sq, piece in sorted(board.piece_map().items()):
        pieces.append({
            "square": chess.square_name(sq),
            "type": ("white_" if piece.color else "black_") + chess.piece_name(piece.piece_type),
            "file": chess.square_file(sq),
            "rank": chess.square_rank(sq),
        })

    return {
        "fen": board.fen(),
        "mate_len": mate_len,
        "solver_moves": [s["uci"] for s in steps if s["by"] == "solver"],
        "full_solution": steps,
        "pieces": pieces,
        "n_pieces": len(pieces),
        "lichess_id": row["puzzle_id"],
        "rating": row["rating"],
        "difficulty": difficulty,
        "seed": seed,
        "split": split,
        "pool_index": pool_index,
        "pool_capacity": len(ids),
        "source": "lichess",
        "mate_move": steps[0]["uci"] if mate_len == 1 else None,
    }