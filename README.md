# Puzzle Perception Dataset

Procedurally generated visual puzzles with **bounding-box annotations** and the
underlying **puzzle state**, for ten puzzle types.

Every annotation is derived from render geometry — the renderer records where it
drew each object at draw time. Nothing is detected, predicted, or hand-labelled,
so the boxes are exact rather than approximate.

---

## Where to look first

| What | Path |
|---|---|
| Rendered puzzle images | `PuzzleVQA/dataset/<puzzle>/images/<puzzle>_00001.png` |
| Annotations: state + objects with bbox | `PuzzleVQA/dataset/<puzzle>/annotations/<puzzle>_00001.json` |
| Question templates | `PuzzleVQA/dataset/<puzzle>/questions.yaml` (copy of `PuzzleVQA/tasks/templates/`) |
| Question / answer records | `PuzzleVQA/dataset/<puzzle>/answers.jsonl` (from `scripts/build_tasks.py`) |

500 puzzles per type, no train/val/test split yet (split later by image, so every
question about one image stays in the same split).

### File naming

```
<puzzle>_<nnnnn>        chess_00001 ... chess_00500
```

The name is the puzzle, not the rendering. Each annotation records
`"difficulty"` (easy / medium / hard: 167 / 167 / 166, numbered in that order),
`"perturbation"` (`"clean"` for now; later e.g. `"blur/motion"`) and the `"seed"`
used. A perturbed build written to another output root reuses the same names,
so the same name is the same underlying puzzle. See `PuzzleVQA/schemas/ids.py`.

---

## Puzzle types and what is annotated

| Puzzle | Objects with bounding boxes | Objects / sample |
|---|---|---|
| chess | every piece on the board | 5–32 |
| maze | start, goal, each bomb obstacle | ~7 |
| sudoku | every given digit | ~34 |
| minesweeper | every revealed number glyph | ~25 |
| nonogram | every row and column clue digit | ~37 |
| skyscraper | the 4n edge clue digits | 24 |
| treesandtents | every tree, plus row/column count digits | 24 |
| aquarium | every region, plus row/column count digits | ~24 |
| starbattle | every region | 8 |
| nlnavigation | every landmark node | 8 |

Only what is **visible in the image** is annotated. Solutions stay in the state
and are never boxed — minesweeper boxes the clue numbers, not the mines;
trees & tents boxes trees, not tents; star battle boxes regions, not stars.
Otherwise the box coordinates would leak the answer.

---

## Annotation format

```json
{
  "puzzle_id": "chess_00001",
  "task": "chess",
  "width": 512,
  "height": 512,
  "state": { "fen": "...", "mate_move": "a1a8", "pieces": [ ... ] },
  "objects": [
    {
      "id": "o1",
      "class_id": 8,
      "class_name": "white_king",
      "bbox": [135, 455, 185, 506],
      "instance_id": 1,
      "attrs": { "square": "c1", "file": 2, "rank": 0 },
      "area_px": 1518
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `state` | full puzzle state from the generator (FEN, grid, region map, …) |
| `id` | unique identifier within this image |
| `class_id` | integer class label |
| `class_name` | human-readable class |
| `bbox` | `[x0, y0, x1, y1]` in pixels, origin top-left, `x1`/`y1` exclusive |
| `instance_id` | distinguishes two objects of the same class |
| `attrs` | puzzle-specific position, e.g. chess `square`/`file`/`rank`, grid `cell` |
| `area_px` | pixels covered by the object silhouette (less than the box area) |

For chess, `file` is the column 0–7 (a–h) and `rank` the row 0–7 (1–8), counted
**bottom to top**. Image rows count top to bottom, so rank 0 is drawn at the
largest y — hence the `(7 - rank)` term in the box arithmetic.

---

## Architecture

```
Generator  ->  Renderer (fused with annotation)  ->  Validate  ->  Builder
```

- **`generators/`** — puzzle logic only, no pixels. `generate(difficulty, seed) -> state dict`.
- **`renderers/`** — `render(state, puzzle_id) -> (image, label_array, scene)`.
  Draws the puzzle and records what it drew in the same pass.
- **`segmentation/`** — shared, puzzle-agnostic: annotation structures, box
  computation, validation, overlay rendering.
- **`scripts/build_*.py`** — the only stage that writes to disk.

Annotation is fused into rendering rather than being a later stage because
geometry only exists at draw time. Once only a PNG remains, object locations
would have to be inferred from pixels, which is exactly the learned-detector
approach this dataset avoids.

---

## Reproducing the dataset

```bash
python3 -m venv .venv && .venv/bin/pip install pillow numpy chess cairosvg pyyaml
cd PuzzleVQA
../.venv/bin/python scripts/build.py --task all            # 500 per puzzle -> dataset/
../.venv/bin/python scripts/build.py --task chess --n 30   # quick test of one puzzle
```

`--n` is split evenly over easy / medium / hard. Chess draws its boards from the
Lichess files in `common/sources/` (easy = mate-in-1, medium = mate-in-2, hard =
mate-in-3, because mate-in-1 has only 13 puzzles rated 2000+).

Output is deterministic: the same `--n` reproduces byte-identical samples.

---

## Validation

Every sample is checked before it is written; failures are reported and skipped,
so a broken renderer cannot silently enter the dataset. Checks cover object
counts, pixel coverage, box containment, class consistency, and — for most
puzzles — a round trip that reconstructs the puzzle state from the annotation
and compares it against the generator.

That round-trip check has caught two real bugs during development: a canonical
ordering mismatch in maze, and grid lines leaving stale instance ids beneath
region interiors in aquarium and star battle. Both would otherwise have shipped
unnoticed.

---

## Notes and known limitations

**Masks are not written to disk.** The per-pixel label array (class id +
instance id) exists only in memory during the build, where boxes, validation
and the round trip are derived from it. Only images, annotations and overlays
are saved.

**Chess masks use a rendering heuristic.** Nine puzzles are drawn shape by shape,
so their pixel labels are exact. Chess is rendered by an SVG library as a whole
board, so piece pixels are recovered by rendering the position twice — once with
pieces, once empty — and thresholding the difference. This is deterministic and
involves no learned model, but it is not pure geometry. Boxes can instead be
computed directly as `file × 64, (7 − rank) × 64` if exact square-aligned boxes
are preferred over silhouette-tight ones.

**Region boxes overlap.** Aquarium and star battle regions are irregular, so a
region's bounding rectangle covers cells belonging to other regions. The box is
geometrically correct but weakly informative for these two puzzles.

**Solution uniqueness is not enforced** for sudoku, nonogram or skyscraper. Clues
derived from a random grid may admit more than one solution. This does not affect
perception or localisation work, but matters if answers are scored by exact match.

**Chess positions come from the Lichess puzzle database**, which is public and
likely present in the training data of current models. Irrelevant for perception
work; it would need replacing with procedural generation before the mate move is
used to score reasoning.

**Round-trip strength varies.** Maze, chess, sudoku, minesweeper, aquarium,
star battle and trees & tents reconstruct full state. Nonogram, skyscraper and
nlnavigation currently verify object counts only.

---

## Repository layout

```
common/                 Lichess mate-in-N puzzle fetch + CSVs (chess source)
PuzzleVQA/
  generators/           puzzle logic, one module per puzzle
  renderers/            drawing + annotation, one module per puzzle
  segmentation/         shared annotation, validation and overlay code
  perturbations/        test-time corruptions (noise, blur, digital, geometric, tone)
  schemas/              record schema and the puzzle-id naming scheme
  scripts/              build.py (+ one wrapper per puzzle), build_tasks.py
  dataset/              generated output, <puzzle>/{annotations,images}/ + questions.yaml
PuzzleLLM/              text-only variant (early stage)
```
