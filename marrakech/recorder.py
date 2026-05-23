"""
Game recorder: captures every completed turn (rotation + placement) as a JSON log.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from marrakech.assam import Assam
from marrakech.board import Board
from marrakech.game import PlacementResult
from marrakech.player import Player


@dataclass
class TurnRecord:
    turn_number: int
    player_index: int
    player_name: str
    rotation: str
    die_roll: int
    coins_paid: int
    recipient_index: int
    placement: dict            # PlacementAction.to_dict()
    board_after: list          # 7x7 snapshot
    assam_after: dict          # {row, col, direction}
    coins_after: list[int]
    rugs_remaining_after: list[int]

    def to_dict(self) -> dict:
        return {
            "turn_number": self.turn_number,
            "player_index": self.player_index,
            "player_name": self.player_name,
            "rotation": self.rotation,
            "die_roll": self.die_roll,
            "coins_paid": self.coins_paid,
            "recipient_index": self.recipient_index,
            "placement": self.placement,
            "board_after": self.board_after,
            "assam_after": self.assam_after,
            "coins_after": self.coins_after,
            "rugs_remaining_after": self.rugs_remaining_after,
        }


class GameRecorder:
    """
    Call record_turn() after each PlacementResult (end of a full player turn).
    """

    def __init__(self, num_players: int, player_names: list[str]) -> None:
        self.num_players = num_players
        self.player_names = player_names
        self._turns: list[TurnRecord] = []
        self._turn_counter = 0

    def record_turn(
        self,
        result: PlacementResult,
        board: Board,
        assam: Assam,
        players: list[Player],
    ) -> None:
        self._turn_counter += 1
        rec = TurnRecord(
            turn_number=self._turn_counter,
            player_index=result.player_index,
            player_name=self.player_names[result.player_index],
            rotation=result.rotation,
            die_roll=result.die_roll,
            coins_paid=result.coins_paid,
            recipient_index=result.recipient_index,
            placement=result.placement.to_dict(),
            board_after=board.grid_snapshot(),
            assam_after={
                "row": assam.row,
                "col": assam.col,
                "direction": assam.direction.value,
            },
            coins_after=[p.coins for p in players],
            rugs_remaining_after=[p.rugs_remaining for p in players],
        )
        self._turns.append(rec)

    def to_dict(self, winner: Optional[int], final_coins: list[int]) -> dict:
        return {
            "num_players": self.num_players,
            "player_names": self.player_names,
            "turns": [t.to_dict() for t in self._turns],
            "winner": winner,
            "final_coins": final_coins,
        }

    def save(self, path: str, winner: Optional[int], final_coins: list[int]) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(winner, final_coins), f, indent=2)
