# tasks/ — questions and answers

```
templates/<puzzle>.yaml     5 question templates per puzzle (copied to dataset/<puzzle>/questions.yaml)
answers/common.py           the shared answer rules
answers/<puzzle>.py         ANSWERS = {"q1": rule, ..., "q5": rule}: slot phrases -> annotation objects
core/boxes.py               box format: <box> x, y, w, h </box>, parse + IoU for evaluation
scripts/build_tasks.py      writes dataset/<puzzle>/answers.jsonl
```

## How an answer is made

Every answer is computed from the image's own annotation
(`dataset/<puzzle>/annotations/<id>.json`), never typed by hand.

1. **Expand** each template into (question, slot values): independent slot lists
   give every combination, `combos` rows fill the slots together.
2. **Resolve** the slot phrases to objects in the annotation
   (`"white queen"` -> pieces of class `white_queen`, `"leftmost 5"` -> the 5 in the
   smallest column, `"water cell in row 3"` -> water cells with row index 2).
3. **Apply the rule** for the template's question type. A rule returns *skip* when
   the question has no single correct answer on that image.
4. **Choose 100 images per template** out of the 500, greedily preferring images
   whose answers are still rare for that question, and ask **every** question of
   the template on each chosen image.

## The five question types

| Template | Rule | Answer | Skipped when |
|---|---|---|---|
| q1 existence (one object) | `exist_one` / `exist_all` | `Yes, <box>…</box>` (every match for row/column questions) / `No` | single-object question and 2+ matches |
| q2 existence (two objects) | `exist_pair` | `Yes, A: <box>…</box>. B: <box>…</box>.` / `No, only the A is present: <box>…</box>.` / `No, only the B is present: …` / `No.` | never |
| q3 above / below | `relation` | `Above` / `Below` (nlnavigation: `North`/`South`, `East`/`West`) | either object missing or not unique; same row; a "leftmost X" tie |
| q4 adjacent | `adjacent` | `Yes, <box> <box>` / `No, <box> <box>` | either object missing or not unique |
| q5 location | `where` / `is_there_where` | `Row r, column c. <box>`; chess `Yes, g1. <box>`; sudoku `Yes, r4c6. <box>`; or `No` | object missing ("Where is…"), or not unique |

- **Above / below is read from the image** (box centres), so it stays right on a
  flipped or rotated copy.
- **Adjacent** means sharing an edge in grid puzzles, a king's move in chess
  (diagonals count), a direct road in nlnavigation. Star battle q4 asks whether a
  star could be placed without touching (incl. diagonally) an existing star.
- **Boxes** are pixels, (x, y) = top-left, from the renderer's exact geometry.

## One record (dataset/<puzzle>/answers.jsonl)

```json
{"image": "chess/images/chess_00142.png", "puzzle_id": "chess_00142", "puzzle": "chess",
 "difficulty": "medium", "perturbation": "clean", "template": "q2", "category": "existence",
 "question": "Is there a white bishop and a black knight on the board?",
 "answer": "Yes, white bishop: <box> 135, 390, 50, 51 </box>, <box> 455, 390, 50, 51 </box>. black knight: <box> 263, 73, 49, 48 </box>.",
 "options": ["both", "only first", "only second", "neither"], "answer_option": "both",
 "boxes": {"white bishop": [[135, 390, 50, 51], [455, 390, 50, 51]], "black knight": [[263, 73, 49, 48]]}}
```

`answer` is the full target text; `answer_option` is the short label for scoring
and balance checks; `boxes` holds every box named in the answer.

## Splitting later

Split by **image** (`puzzle_id`), never by record, so all questions about one
board stay in the same split.

Multi-image (BLINK-style) tasks are deferred.
