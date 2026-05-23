"""Assam pawn: position, facing direction, rotation and movement."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

BOARD_SIZE = 7

RotationChoice = Literal["left", "straight", "right"]


class Direction(IntEnum):
    """Compass directions; values chosen so that (value + 1) % 4 = clockwise turn."""
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3

    # Row/col deltas for each direction
    @property
    def delta(self) -> tuple[int, int]:
        return {
            Direction.NORTH: (-1, 0),
            Direction.EAST:  (0,  1),
            Direction.SOUTH: (1,  0),
            Direction.WEST:  (0, -1),
        }[self]

    def turn(self, choice: RotationChoice) -> "Direction":
        """Return the new direction after the player's rotation choice."""
        offset = {"left": -1, "straight": 0, "right": 1}[choice]
        return Direction((self.value + offset) % 4)

    def symbol(self) -> str:
        return {Direction.NORTH: "^", Direction.EAST: ">",
                Direction.SOUTH: "v", Direction.WEST: "<"}[self]


@dataclass
class Assam:
    row: int = 3       # Start in the centre of the 7x7 board
    col: int = 3
    direction: Direction = Direction.SOUTH

    def rotate(self, choice: RotationChoice) -> None:
        """Rotate Assam in place."""
        self.direction = self.direction.turn(choice)

    def move(self, steps: int) -> None:
        """
        Move Assam *steps* squares in his current direction.
        When he hits a wall he bounces: reverses direction and continues moving.
        The bounce rule: he turns 180° and continues from the edge square he
        would have left from. (Matches the official Marrakech rule.)
        """
        for _ in range(steps):
            dr, dc = self.direction.delta
            nr, nc = self.row + dr, self.col + dc

            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                self.row, self.col = nr, nc
            else:
                # Bounce: reverse direction, stay on current square this step
                self.direction = Direction((self.direction.value + 2) % 4)
                dr, dc = self.direction.delta
                self.row += dr
                self.col += dc

    def copy(self) -> "Assam":
        return Assam(self.row, self.col, self.direction)
