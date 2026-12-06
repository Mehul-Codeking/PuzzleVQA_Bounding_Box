"""
Answer rules per puzzle. tasks/answers/<puzzle>.py exposes

    ANSWERS = {"q1": fn, ..., "q5": fn}       # template id in questions.yaml -> rule
    fn(slots: dict, ann: dict) -> common.Answer | None   (None = skip this question here)

`slots` holds the template's slot values for one question, e.g.
{"color": "white", "piece": "queen"}; `ann` is the image's annotation JSON.
"""
import importlib


def answers_for(puzzle: str):
    return importlib.import_module(f"tasks.answers.{puzzle}").ANSWERS
