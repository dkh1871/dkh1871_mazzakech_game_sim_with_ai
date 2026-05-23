"""
Action types for the Marrakech game.

A player turn has TWO decision points separated by a random die roll:

  Phase 1 – ROTATION:  Player chooses how to orient Assam (before die roll).
  [Engine rolls die and moves Assam]
  Phase 2 – PLACEMENT: Player chooses where to place their 2×1 rug
                        (after seeing where Assam actually landed).

Both decisions are modelled as separate action types so that the RL agent
sees the full post-roll board state when picking a placement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RotationChoice = Literal["left", "straight", "right"]
Orientation = Literal["H", "V"]

ROTATION_CHOICES: list[RotationChoice] = ["left", "straight", "right"]
ORIENTATIONS: list[Orientation] = ["H", "V"]


@dataclass(frozen=True)
class PlacementAction:
    """Where and how to place a 2×1 rug on the board."""
    rug_row: int
    rug_col: int
    rug_orientation: Orientation  # "H" = horizontal, "V" = vertical

    def to_dict(self) -> dict:
        return {
            "rug_row": self.rug_row,
            "rug_col": self.rug_col,
            "rug_orientation": self.rug_orientation,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PlacementAction":
        return cls(
            rug_row=d["rug_row"],
            rug_col=d["rug_col"],
            rug_orientation=d["rug_orientation"],
        )

    def __repr__(self) -> str:
        orient = "→" if self.rug_orientation == "H" else "↓"
        return f"PlacementAction({orient}@({self.rug_row},{self.rug_col}))"
