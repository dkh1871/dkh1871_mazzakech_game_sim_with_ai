"""
CLI replay viewer.

Usage:
    python -m marrakech.replay recordings/game_000.json
    python -m marrakech.replay recordings/game_000.json --no-color
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from marrakech.assam import Assam, Direction
from marrakech.board import Board
from marrakech.player import Player, PlayerColor, STARTING_COINS, STARTING_RUGS
from marrakech.rendering import render_board


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _board_from_snapshot(snapshot: list[list]) -> Board:
    """Reconstruct a Board purely for display (no rug-ID tracking needed)."""
    board = Board()
    seq = 0
    # We rebuild by placing dummy rugs cell-by-cell.
    # Since rendering only needs color_at(), we write directly to _grid.
    from marrakech.board import Cell, RugId
    for r, row in enumerate(snapshot):
        for c, color_idx in enumerate(row):
            if color_idx is not None:
                seq += 1
                board._grid[r][c].rug = RugId(color=PlayerColor(color_idx), seq=seq)
    return board


def _players_from_record(turn: dict, num_players: int, player_names: list[str]) -> list[Player]:
    players = []
    for i in range(num_players):
        color = PlayerColor(i)
        p = Player(color=color, coins=turn["coins_after"][i],
                   rugs_remaining=turn["rugs_remaining_after"][i])
        players.append(p)
    return players


def replay(path: str, use_ansi: bool = True) -> None:
    data = _load(path)
    num_players = data["num_players"]
    player_names = data["player_names"]
    turns = data["turns"]
    winner = data.get("winner")
    final_coins = data.get("final_coins", [])

    os.system("cls" if os.name == "nt" else "clear")
    print(f"  == Marrakech Replay: {os.path.basename(path)} ==")
    print(f"  Players: {', '.join(player_names)}")
    print(f"  Total turns: {len(turns)}")
    print()

    for i, turn in enumerate(turns):
        pidx = turn["player_index"]
        pname = turn["player_name"]
        rotation = turn["rotation"]
        placement = turn["placement"]
        die = turn["die_roll"]
        paid = turn["coins_paid"]
        recip = turn["recipient_index"]

        board = _board_from_snapshot(turn["board_after"])
        a_data = turn["assam_after"]
        assam = Assam(row=a_data["row"], col=a_data["col"],
                      direction=Direction(a_data["direction"]))
        players = _players_from_record(turn, num_players, player_names)

        # Header
        print(f"  -- Turn {turn['turn_number']} | {pname} | "
              f"Rotate: {rotation}  Die: {die}  "
              f"Rug: {placement['rug_orientation']}@({placement['rug_row']},{placement['rug_col']})", end="")
        if paid > 0:
            rname = player_names[recip] if recip >= 0 else "?"
            print(f"  | Paid {paid} -> {rname}", end="")
        print()

        print(render_board(board, assam, players, use_ansi=use_ansi))
        print()

        # Navigation prompt
        if i < len(turns) - 1:
            try:
                key = input("  [Enter] next   [q] quit  > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                key = "q"
            if key == "q":
                print("\n  Replay stopped.")
                return
            os.system("cls" if os.name == "nt" else "clear")

    # Final summary
    print("  == Game Over ==")
    if winner is not None:
        print(f"  Winner: {player_names[winner]}")
    print("  Final scores:")
    for i, (name, coins) in enumerate(zip(player_names, final_coins)):
        marker = " <- winner" if i == winner else ""
        print(f"    {name}: {coins} coins{marker}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Marrakech game replay viewer")
    parser.add_argument("recording", help="Path to a JSON recording file")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colour")
    args = parser.parse_args()

    if not os.path.exists(args.recording):
        print(f"Error: file not found: {args.recording}", file=sys.stderr)
        sys.exit(1)

    replay(args.recording, use_ansi=not args.no_color)


if __name__ == "__main__":
    main()
