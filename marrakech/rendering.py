"""
CLI text rendering of the board and game state.
Used by both the replay viewer and the env's render() method.
"""
from __future__ import annotations

from marrakech.assam import BOARD_SIZE, Assam
from marrakech.board import Board
from marrakech.player import Player, PlayerColor

# ANSI colour codes for terminals that support it
_ANSI: dict[PlayerColor, str] = {
    PlayerColor.RED:    "\033[91m",
    PlayerColor.BLUE:   "\033[94m",
    PlayerColor.YELLOW: "\033[93m",
    PlayerColor.PURPLE: "\033[95m",
}
_RESET = "\033[0m"


def _color_sym(color: PlayerColor, sym: str, use_ansi: bool) -> str:
    if use_ansi:
        return f"{_ANSI[color]}{sym}{_RESET}"
    return sym


def render_board(
    board: Board,
    assam: Assam,
    players: list[Player],
    use_ansi: bool = True,
) -> str:
    """
    Return a multi-line string showing the current board.

    Example (2-player, ANSI disabled):
        Col: 0 1 2 3 4 5 6
        0:   . . . . . . .
        1:   . R R . . . .
        2:   . . B B . . .
        3:   . . . ^ . . .   (^ = Assam facing North)
        ...
        Coins  : RED=28  BLUE=25
        Rugs   : RED=14  BLUE=15
    """
    lines: list[str] = []

    # Header row
    lines.append("     " + "  ".join(str(c) for c in range(BOARD_SIZE)))

    for r in range(BOARD_SIZE):
        row_cells: list[str] = []
        for c in range(BOARD_SIZE):
            if r == assam.row and c == assam.col:
                # Show Assam's facing direction
                cell_sym = assam.direction.symbol()
                # If there's a rug under Assam, tint the assam symbol
                color = board.color_at(r, c)
                if use_ansi and color is not None:
                    cell_sym = f"{_ANSI[color]}{cell_sym}{_RESET}"
            else:
                color = board.color_at(r, c)
                if color is None:
                    cell_sym = "."
                else:
                    sym = color.symbol()
                    cell_sym = _color_sym(color, sym, use_ansi)
            row_cells.append(f"{cell_sym} ")
        lines.append(f"  {r}:  {''.join(row_cells)}")

    # Player stats
    lines.append("")
    coin_str = "  ".join(
        _color_sym(p.color, f"{p.color.name}={p.coins}", use_ansi)
        for p in players
    )
    rug_str = "  ".join(
        _color_sym(p.color, f"{p.color.name}={p.rugs_remaining}", use_ansi)
        for p in players
    )
    lines.append(f"  Coins : {coin_str}")
    lines.append(f"  Rugs  : {rug_str}")

    return "\n".join(lines)
