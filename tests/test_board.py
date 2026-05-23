"""Tests for Board: placement validation and connected-region BFS."""
import pytest
from marrakech.board import Board
from marrakech.player import PlayerColor


def make_board_with_rug(color, row, col, orientation):
    board = Board()
    board.place_rug(color, row, col, orientation)
    return board


# ── Placement validation ──────────────────────────────────────────────


def test_valid_horizontal_adjacent():
    board = Board()
    # Assam at (3,3); place H rug at (3,3) — overlaps Assam square (allowed)
    assert board.is_valid_placement(3, 3, "H", 3, 3)


def test_valid_vertical_adjacent():
    board = Board()
    # Assam at (3,3); rug V at (2,3) — cell (3,3) is adjacent
    assert board.is_valid_placement(2, 3, "V", 3, 3)


def test_invalid_not_adjacent():
    board = Board()
    # Rug far from Assam
    assert not board.is_valid_placement(0, 0, "H", 3, 3)


def test_invalid_off_board_horizontal():
    board = Board()
    # H rug at col 6 would put second cell at col 7 — off board
    assert not board.is_valid_placement(3, 6, "H", 3, 6)


def test_invalid_off_board_vertical():
    board = Board()
    # V rug at row 6 would put second cell at row 7 — off board
    assert not board.is_valid_placement(6, 3, "V", 6, 3)


def test_cannot_fully_cover_existing_rug():
    """Placing a rug exactly on top of an existing 2-cell rug is illegal."""
    board = Board()
    board.place_rug(PlayerColor.RED, 3, 3, "H")  # covers (3,3) and (3,4)
    # Trying to place another H rug at same position should fail
    assert not board.is_valid_placement(3, 3, "H", 3, 3)


def test_can_partially_cover_existing_rug():
    """Covering only one cell of an existing rug is legal."""
    board = Board()
    board.place_rug(PlayerColor.RED, 3, 3, "H")  # covers (3,3) and (3,4)
    # Place V rug at (3,4) — covers (3,4) and (4,4); only partially covers RED rug
    assert board.is_valid_placement(3, 4, "V", 3, 3)


# ── Connected region ──────────────────────────────────────────────────


def test_connected_region_single():
    board = Board()
    board.place_rug(PlayerColor.RED, 3, 3, "H")  # (3,3) and (3,4)
    assert board.connected_region_size(3, 3) == 2
    assert board.connected_region_size(3, 4) == 2


def test_connected_region_extended():
    board = Board()
    board.place_rug(PlayerColor.RED, 3, 3, "H")   # (3,3), (3,4)
    board.place_rug(PlayerColor.RED, 3, 4, "V")   # (3,4), (4,4)
    # All three visible RED cells are connected
    assert board.connected_region_size(3, 3) == 3


def test_connected_region_empty():
    board = Board()
    assert board.connected_region_size(3, 3) == 0


def test_connected_region_does_not_cross_colors():
    board = Board()
    board.place_rug(PlayerColor.RED,  3, 3, "H")   # (3,3), (3,4)
    board.place_rug(PlayerColor.BLUE, 3, 5, "H")   # (3,5), (3,6)
    # RED and BLUE are not connected
    assert board.connected_region_size(3, 3) == 2
    assert board.connected_region_size(3, 5) == 2


# ── Visible rug counts ────────────────────────────────────────────────


def test_visible_rug_counts():
    board = Board()
    board.place_rug(PlayerColor.RED,  3, 3, "H")   # 2 cells
    board.place_rug(PlayerColor.BLUE, 3, 3, "V")   # covers (3,3); (4,3) new
    counts = board.visible_rug_counts()
    # RED still has (3,4); BLUE has (3,3) and (4,3)
    assert counts[PlayerColor.RED]  == 1
    assert counts[PlayerColor.BLUE] == 2
