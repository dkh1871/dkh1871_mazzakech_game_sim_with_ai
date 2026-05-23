"""Tests for Assam movement and rotation."""
import pytest
from marrakech.assam import Assam, Direction, BOARD_SIZE


def test_rotate_left():
    a = Assam(direction=Direction.NORTH)
    a.rotate("left")
    assert a.direction == Direction.WEST


def test_rotate_right():
    a = Assam(direction=Direction.NORTH)
    a.rotate("right")
    assert a.direction == Direction.EAST


def test_rotate_straight():
    a = Assam(direction=Direction.EAST)
    a.rotate("straight")
    assert a.direction == Direction.EAST


def test_move_basic():
    a = Assam(row=3, col=3, direction=Direction.NORTH)
    a.move(2)
    assert a.row == 1
    assert a.col == 3


def test_move_bounce_north():
    """Assam at row 0 facing north should bounce south."""
    a = Assam(row=0, col=3, direction=Direction.NORTH)
    a.move(1)
    # Should bounce: reverse to SOUTH and move one step south
    assert a.row == 1
    assert a.direction == Direction.SOUTH


def test_move_bounce_east():
    """Assam at col 6 facing east should bounce west."""
    a = Assam(row=3, col=6, direction=Direction.EAST)
    a.move(1)
    assert a.col == 5
    assert a.direction == Direction.WEST


def test_move_stays_on_board():
    """After any movement from any position, Assam stays on the board."""
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            for direction in Direction:
                for steps in range(1, 5):
                    a = Assam(row=row, col=col, direction=direction)
                    a.move(steps)
                    assert 0 <= a.row < BOARD_SIZE
                    assert 0 <= a.col < BOARD_SIZE
