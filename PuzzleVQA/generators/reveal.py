"""
Seeded partial reveal: turn a full solution into a visible *given state*.

Four puzzles used to render as constraints over an empty grid -- nonogram,
skyscraper, star battle and aquarium -- so their images carried no puzzle state
for a question to be about. Chess works as a VQA task precisely because the FEN
puts a mid-solve position in the image; this module is the equivalent for the
grid puzzles.

Every instance now has three layers:

    1. constraints    row/column clues, edge clues, region borders. Immutable.
    2. given state    a revealed subset of a REAL solution, drawn in the grid
                      and annotated. This is the FEN analogue.
    3. the gap        the unrevealed remainder. Never drawn, never annotated.

Revealing a subset of true solution cells can only add constraints, so the board
stays completable (it can never be made contradictory). It may make the
completion unique where it was not -- that is what the solvers/ audit measures,
and it is why a deduction-tier question is only emitted for instances the audit
marks unique.

`reveal_frac` lives in each generator's DIFFICULTY dict and falls as the grid
grows, so a harder instance is both bigger and more sparsely revealed. Pass
``reveal_frac=0`` to build the constraints-only variant, which stays valid.

The implementation mirrors generators/minesweeper_generator.py, which has always
done exactly this with its ``reveal_frac`` -- the other puzzles are catching up.
"""
from __future__ import annotations
import random
from typing import Dict, Iterable, List, Sequence, Tuple

Cell = Tuple[int, int]


def reveal_cells(cells: Iterable[Cell], frac: float, rng: random.Random) -> List[Cell]:
    """
    A seed-deterministic subset of `cells`, about `frac` of them.

    Sorted on the way in and on the way out, so the result depends only on the
    *set* of cells and the rng state -- never on the caller's iteration order.
    Rounds to nearest, except that a non-zero frac over a non-empty input always
    reveals at least one cell (otherwise small grids would silently come back
    empty and look like a reveal_frac=0 build).
    """
    pool = sorted(set(cells))
    if not pool or frac <= 0:
        return []
    if frac >= 1:
        return pool
    k = max(1, int(round(len(pool) * frac)))
    return [pool[i] for i in sorted(rng.sample(range(len(pool)), min(k, len(pool))))]


def reveal_grid(grid: Sequence[Sequence[int]], frac: float, rng: random.Random,
                only_values: Sequence[int] | None = None) -> List[Dict]:
    """
    Reveal cells of a 2-D solution grid.

    Returns ``[{"cell": [r, c], "value": v}, ...]`` sorted by cell, ready to go
    straight into `state["givens"]` and then into the renderer.

    `only_values` restricts which solution values are eligible -- aquarium and
    trees & tents reveal only their positive content (water, tents), while
    nonogram reveals both filled and crossed-out cells because an unmarked cell
    there is genuinely ambiguous between "known empty" and "not yet known".
    """
    cand = [(r, c) for r, row in enumerate(grid) for c, v in enumerate(row)
            if only_values is None or v in only_values]
    chosen = reveal_cells(cand, frac, rng)
    return [{"cell": [r, c], "value": grid[r][c]} for r, c in chosen]


def frac_for(cfg: Dict, default: float = 0.0) -> float:
    """Read reveal_frac out of a difficulty config, tolerating its absence."""
    return float(cfg.get("reveal_frac", default))


# Offset so the reveal draws from its own stream. Generators must NOT take reveal
# samples from their main rng: that would shift every subsequent draw and change
# the puzzles themselves, so adding a given state would silently replace the
# whole corpus instead of just drawing more on it.
REVEAL_SEED_OFFSET = 0x5EED


def rng_for(seed: int) -> random.Random:
    """The reveal rng for an instance seed, independent of the generator's own."""
    return random.Random(int(seed) + REVEAL_SEED_OFFSET)
