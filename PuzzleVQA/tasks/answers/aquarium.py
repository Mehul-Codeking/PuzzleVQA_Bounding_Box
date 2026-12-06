"""aquarium: cells drawn as water (water_cell) or dry (dry_cell) givens."""
from tasks.answers._two_kinds import make

ANSWERS = make({"water cell": "water_cell", "dry cell": "dry_cell"}, "water cell", "dry cell", q5_noun=" cell")
