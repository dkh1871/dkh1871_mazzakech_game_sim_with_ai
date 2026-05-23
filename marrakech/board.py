"""
7x7 board: tracks which rug (color + rug_id) covers each cell.
Provides rug placement validation and connected-region calculation (BFS).
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Optional

from marrakech.assam import BOARD_SIZE
from marrakech.player import PlayerColor

Orientation = str  # "H" (horizontal) or "V" (vertical)


@dataclass(frozen=True)
class RugId:
    """Unique identifier for a single rug piece."""
    color: PlayerColor
    seq: int  # sequential number assigned at placement


@dataclass
class Cell:
    """What's on a single board square."""
    rug: Optional[RugId] = None  # None = bare board

    def is_empty(self) -> bool:
        return self.rug is None


class Board:
    """
    The 7x7 grid.  Each cell records which rug (if any) is on top.
    Rugs are 2×1; placement records both cells with the same RugId so we
    can detect full coverage later.
    """

    def __init__(self) -> None:
        self._grid: list[list[Cell]] = [
            [Cell() for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)
        ]
        self._rug_cells: dict[RugId, list[tuple[int, int]]] = {}
        self._seq: int = 0  # global rug counter

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def cell(self, row: int, col: int) -> Cell:
        return self._grid[row][col]

    def color_at(self, row: int, col: int) -> Optional[PlayerColor]:
        c = self._grid[row][col]
        return c.rug.color if c.rug else None

    def is_on_board(self, row: int, col: int) -> bool:
        return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

    # ------------------------------------------------------------------
    # Rug placement
    # ------------------------------------------------------------------

    def rug_cells(self, row: int, col: int, orientation: Orientation) -> list[tuple[int, int]]:
        """Return the two (row, col) positions occupied by a rug."""
        if orientation == "H":
            return [(row, col), (row, col + 1)]
        else:  # "V"
            return [(row, col), (row + 1, col)]

    def is_valid_placement(
        self,
        row: int,
        col: int,
        orientation: Orientation,
        assam_row: int,
        assam_col: int,
    ) -> bool:
        """
        A rug placement is legal if:
        1. Both cells are on the board.
        2. At least one cell is orthogonally adjacent to (or on) Assam's square.
        3. The placement does not completely cover any single existing rug
           (it's fine to cover one cell of a rug, but not both).
        """
        cells = self.rug_cells(row, col, orientation)

        # Rule 1: on board
        for r, c in cells:
            if not self.is_on_board(r, c):
                return False

        # Rule 2: adjacent to Assam (orthogonally, distance-1 or on-square)
        def adjacent(r: int, c: int) -> bool:
            return (r == assam_row and c == assam_col) or (
                abs(r - assam_row) + abs(c - assam_col) == 1
            )

        if not any(adjacent(r, c) for r, c in cells):
            return False

        # Rule 3: must not completely cover an existing rug
        # Collect all rug IDs that would be covered
        covered_rug_ids: dict[RugId, int] = {}
        for r, c in cells:
            existing = self._grid[r][c].rug
            if existing is not None:
                covered_rug_ids[existing] = covered_rug_ids.get(existing, 0) + 1

        # A rug is fully covered if both of its cells are in our placement
        for rug_id, hit_count in covered_rug_ids.items():
            rug_size = len(self._rug_cells.get(rug_id, []))
            if hit_count >= rug_size:
                return False

        return True

    def place_rug(
        self,
        color: PlayerColor,
        row: int,
        col: int,
        orientation: Orientation,
    ) -> RugId:
        """Place a rug and return its RugId. Caller must validate first."""
        self._seq += 1
        rug_id = RugId(color=color, seq=self._seq)
        cells = self.rug_cells(row, col, orientation)
        for r, c in cells:
            self._grid[r][c].rug = rug_id
        self._rug_cells[rug_id] = cells
        return rug_id

    # ------------------------------------------------------------------
    # Connected-region calculation (for payment)
    # ------------------------------------------------------------------

    def connected_region_size(self, row: int, col: int) -> int:
        """
        BFS from (row, col).  Count all orthogonally-connected squares that
        share the same rug color as (row, col).  Returns 0 if the cell is empty.
        """
        target_color = self.color_at(row, col)
        if target_color is None:
            return 0

        visited: set[tuple[int, int]] = set()
        queue: deque[tuple[int, int]] = deque([(row, col)])
        visited.add((row, col))

        while queue:
            r, c = queue.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (
                    self.is_on_board(nr, nc)
                    and (nr, nc) not in visited
                    and self.color_at(nr, nc) == target_color
                ):
                    visited.add((nr, nc))
                    queue.append((nr, nc))

        return len(visited)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def visible_rug_counts(self) -> dict[PlayerColor, int]:
        """
        Count visible (top-layer) rug squares per color.
        Used at end-of-game to add rug-square bonuses to coin totals.
        """
        counts: dict[PlayerColor, int] = {}
        for row in self._grid:
            for cell in row:
                if cell.rug is not None:
                    color = cell.rug.color
                    counts[color] = counts.get(color, 0) + 1
        return counts

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def grid_snapshot(self) -> list[list[Optional[int]]]:
        """Return a 7x7 list of rug color indices (None = empty) for serialisation."""
        return [
            [self.color_at(r, c) for c in range(BOARD_SIZE)]
            for r in range(BOARD_SIZE)
        ]

    def copy(self) -> "Board":
        return deepcopy(self)
