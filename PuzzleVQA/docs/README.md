# Dataset documentation — Part I: Localization

LaTeX source for the localization half of PuzzleVQA, written for Overleaf.

## Compiling

Upload the whole `docs/` folder to Overleaf and compile `main.tex` with
**pdfLaTeX**. Every package used is in the standard Overleaf distribution —
nothing needs installing.

```
docs/
├── main.tex                 the document; \input's each section
├── sections/
│   ├── 01_pipeline.tex      build flow, stage by stage
│   ├── 02_puzzles.tex       the 11 puzzles, difficulty table, class table
│   ├── 03_structure.tex     folder layout, naming, pairing, annotation format
│   ├── 04_splits.tex        train/val/test counts and how they are populated
│   ├── 05_perturbations.tex 18 transforms: maths + code for each
│   ├── 06_handdrawn.tex     Bezier fitting, noise model, skill table, gate
│   └── 07_guarantees.tex    verification, uniqueness audit, limitations
├── figures/
│   ├── architecture.png     pipeline diagram (included by main.tex)
│   ├── architecture.pdf     same, vector
│   └── puzzles/             <- PUT PUZZLE SCREENSHOTS HERE
└── make_architecture.py     regenerates the diagram
```

## Adding the puzzle images

Section 2 ends with a gallery expecting one image per puzzle in
`figures/puzzles/`, named after the task:

```
chess.png        sudoku.png       minesweeper.png
maze.png         nlnavigation.png nonogram.png
skyscraper.png   aquarium.png     starbattle.png
treesandtents.png  tango.png
```

Any that are missing render as a labelled placeholder box rather than breaking
the build, so you can compile before supplying them all.

Good sources are the `clean` leaves, e.g.
`dataset/localization/chess/test/clean/images/chess_test_clean_000000.png`, or
the matching file under `overlays/` if you want the boxes visible.

## Regenerating the diagram

```
python docs/make_architecture.py
```

Writes both `figures/architecture.png` and `.pdf`. Only Pillow and NumPy are
needed.

## A note on the two references

`06_handdrawn.tex` cites **VQ-SGen** (for the decoupling of location from
appearance) and **SketchAgent, Eq. 2** (for the least-squares Bézier fit).
Both attributions come from the docstring of `renderers/sketch_style.py` —
they are reproduced, not independently verified. Check them against the papers
before publication, particularly the equation number.
