"""
PuzzleVQA question tasks.

  templates/  <puzzle>.yaml: 5 question templates per puzzle and the questions formed from them
  answers/    common.py = shared answer rules; <puzzle>.py = ANSWERS {"q1": rule, ...}
  core/       boxes.py: <box> x, y, w, h </box> formatting, parsing and IoU

Driver: scripts/build_tasks.py  ->  dataset/<puzzle>/answers.jsonl
"""
