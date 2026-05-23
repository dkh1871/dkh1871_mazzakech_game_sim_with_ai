"""
Game orchestration: two-phase turn flow, legal-action generation, win condition.

A player turn proceeds as TWO steps:
  1. step(rotation_choice)  → engine rotates Assam, rolls die, moves, processes payment
                               Returns RotationResult; game is now in PLACEMENT phase.
  2. step(placement_action) → engine places rug, advances to next player
                               Returns PlacementResult; game is now in ROTATION phase.

Usage:
    game = Game(num_players=2)
    game.reset()
    while not game.is_terminal():
        legal = game.legal_actions()          # rotation choices or placement actions
        action = agent.act(game, legal)       # agent picks one
        result = game.step(action)            # engine applies it
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union

from marrakech.actions import (
    ORIENTATIONS,
    ROTATION_CHOICES,
    PlacementAction,
    RotationChoice,
)
from marrakech.assam import Assam
from marrakech.board import Board
from marrakech.player import STARTING_COINS, STARTING_RUGS, Player, PlayerColor

DIE_FACES = [1, 2, 3, 4]


class Phase(Enum):
    ROTATION = 0   # Waiting for the current player's rotation choice
    PLACEMENT = 1  # Die has been rolled; waiting for rug placement


# ── Result types ─────────────────────────────────────────────────────────────

@dataclass
class RotationResult:
    """Returned after a rotation step (between the two player decisions)."""
    player_index: int
    rotation: RotationChoice
    die_roll: int
    coins_paid: int        # 0 if Assam landed on empty / own rug
    recipient_index: int   # -1 if no payment

    def to_dict(self) -> dict:
        return {
            "player": self.player_index,
            "rotation": self.rotation,
            "die_roll": self.die_roll,
            "coins_paid": self.coins_paid,
            "recipient": self.recipient_index,
        }


@dataclass
class PlacementResult:
    """Returned after a placement step (end of a full player turn)."""
    player_index: int
    rotation: RotationChoice
    die_roll: int
    placement: PlacementAction
    coins_paid: int
    recipient_index: int
    is_terminal: bool
    winner: Optional[int]

    def to_dict(self) -> dict:
        return {
            "player": self.player_index,
            "rotation": self.rotation,
            "die_roll": self.die_roll,
            "placement": self.placement.to_dict(),
            "coins_paid": self.coins_paid,
            "recipient": self.recipient_index,
            "is_terminal": self.is_terminal,
            "winner": self.winner,
        }


# ── Game state snapshot ───────────────────────────────────────────────────────

@dataclass
class GameState:
    board_snapshot: list[list[Optional[int]]]  # 7x7, color index or None
    assam_row: int
    assam_col: int
    assam_direction: int                        # Direction enum value
    coins: list[int]
    rugs_remaining: list[int]
    current_player: int
    num_players: int
    phase: int                                  # Phase enum value (0 or 1)
    is_terminal: bool
    winner: Optional[int]


# ── Game class ────────────────────────────────────────────────────────────────

class Game:
    """
    Core Marrakech game engine.

    Agents interact via:
        legal = game.legal_actions()   # list[str] in ROTATION phase,
                                       # list[PlacementAction] in PLACEMENT phase
        result = game.step(action)     # RotationResult or PlacementResult
    """

    def __init__(self, num_players: int = 2, seed: Optional[int] = None) -> None:
        if num_players not in (2, 3, 4):
            raise ValueError("num_players must be 2, 3, or 4")
        self.num_players = num_players
        self._rng = random.Random(seed)
        self._players: list[Player] = []
        self._board: Board = Board()
        self._assam: Assam = Assam()
        self._current_player_idx: int = 0
        self._phase: Phase = Phase.ROTATION
        self._terminal: bool = False
        self._winner: Optional[int] = None
        # State persisted between rotation and placement steps:
        self._pending_rotation: Optional[RotationChoice] = None
        self._pending_die_roll: Optional[int] = None
        self._pending_coins_paid: int = 0
        self._pending_recipient: int = -1

    # ── Setup ──────────────────────────────────────────────────────────────

    def reset(self) -> "Game":
        colors = list(PlayerColor)[: self.num_players]
        rugs = STARTING_RUGS[self.num_players]
        self._players = [
            Player(color=c, coins=STARTING_COINS, rugs_remaining=rugs)
            for c in colors
        ]
        self._board = Board()
        self._assam = Assam()
        self._current_player_idx = 0
        self._phase = Phase.ROTATION
        self._terminal = False
        self._winner = None
        self._pending_rotation = None
        self._pending_die_roll = None
        self._pending_coins_paid = 0
        self._pending_recipient = -1
        return self

    # ── Queries ────────────────────────────────────────────────────────────

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def current_player(self) -> Player:
        return self._players[self._current_player_idx]

    def is_terminal(self) -> bool:
        return self._terminal

    @property
    def winner(self) -> Optional[int]:
        return self._winner

    def players(self) -> list[Player]:
        return list(self._players)

    def board(self) -> Board:
        return self._board

    def assam(self) -> Assam:
        return self._assam

    def state(self) -> GameState:
        return GameState(
            board_snapshot=self._board.grid_snapshot(),
            assam_row=self._assam.row,
            assam_col=self._assam.col,
            assam_direction=self._assam.direction.value,
            coins=[p.coins for p in self._players],
            rugs_remaining=[p.rugs_remaining for p in self._players],
            current_player=self._current_player_idx,
            num_players=self.num_players,
            phase=self._phase.value,
            is_terminal=self._terminal,
            winner=self._winner,
        )

    def scores(self) -> dict[str, int]:
        return {p.color.name: p.coins for p in self._players}

    # ── Legal actions ──────────────────────────────────────────────────────

    def legal_actions(self) -> list:
        """
        ROTATION phase → list of RotationChoice strings: ["left","straight","right"]
        PLACEMENT phase → list of PlacementAction objects valid for Assam's current position
        """
        if self._phase == Phase.ROTATION:
            return list(ROTATION_CHOICES)
        else:
            return self._legal_placements(self._assam.row, self._assam.col)

    def _legal_placements(self, assam_row: int, assam_col: int) -> list[PlacementAction]:
        actions: list[PlacementAction] = []
        for row in range(7):
            for col in range(7):
                for orientation in ORIENTATIONS:
                    if self._board.is_valid_placement(row, col, orientation, assam_row, assam_col):
                        actions.append(PlacementAction(row, col, orientation))
        return actions

    # ── Step ──────────────────────────────────────────────────────────────

    def step(self, action) -> Union[RotationResult, PlacementResult]:
        """
        Apply the agent's action for the current phase.
        ROTATION phase: action must be a RotationChoice string.
        PLACEMENT phase: action must be a PlacementAction.
        """
        if self._terminal:
            raise RuntimeError("Game is already over.")
        if self._phase == Phase.ROTATION:
            return self._do_rotation(action)
        else:
            return self._do_placement(action)

    def _do_rotation(self, rotation: RotationChoice) -> RotationResult:
        if rotation not in ROTATION_CHOICES:
            raise ValueError(f"Invalid rotation: {rotation!r}")

        player = self._players[self._current_player_idx]

        # 1. Rotate Assam
        self._assam.rotate(rotation)

        # 2. Roll die
        die_roll = self._rng.choice(DIE_FACES)

        # 3. Move Assam
        self._assam.move(die_roll)

        # 4. Payment
        landed_color = self._board.color_at(self._assam.row, self._assam.col)
        coins_paid = 0
        recipient_idx = -1

        if landed_color is not None and landed_color != player.color:
            region_size = self._board.connected_region_size(self._assam.row, self._assam.col)
            coins_paid = player.pay(region_size)
            recipient_idx = landed_color.value
            self._players[recipient_idx].receive(coins_paid)

        # Persist for the placement step
        self._pending_rotation = rotation
        self._pending_die_roll = die_roll
        self._pending_coins_paid = coins_paid
        self._pending_recipient = recipient_idx

        # Advance phase
        self._phase = Phase.PLACEMENT

        return RotationResult(
            player_index=self._current_player_idx,
            rotation=rotation,
            die_roll=die_roll,
            coins_paid=coins_paid,
            recipient_index=recipient_idx,
        )

    def _do_placement(self, placement: PlacementAction) -> PlacementResult:
        if not isinstance(placement, PlacementAction):
            raise TypeError(f"Expected PlacementAction, got {type(placement)}")

        player = self._players[self._current_player_idx]

        if player.rugs_remaining == 0:
            raise RuntimeError("Current player has no rugs left.")

        # 5. Validate placement against actual Assam position
        if not self._board.is_valid_placement(
            placement.rug_row, placement.rug_col, placement.rug_orientation,
            self._assam.row, self._assam.col,
        ):
            raise ValueError(
                f"Placement {placement} is not adjacent to Assam "
                f"at ({self._assam.row},{self._assam.col})."
            )

        # 6. Place rug
        self._board.place_rug(
            player.color,
            placement.rug_row,
            placement.rug_col,
            placement.rug_orientation,
        )
        player.rugs_remaining -= 1

        player_idx = self._current_player_idx
        rotation = self._pending_rotation
        die_roll = self._pending_die_roll
        coins_paid = self._pending_coins_paid
        recipient_idx = self._pending_recipient

        # 7. Advance to next player
        self._current_player_idx = (self._current_player_idx + 1) % self.num_players
        self._phase = Phase.ROTATION
        self._pending_rotation = None
        self._pending_die_roll = None
        self._pending_coins_paid = 0
        self._pending_recipient = -1

        # 8. Terminal check: all rugs placed
        if all(p.rugs_remaining == 0 for p in self._players):
            self._terminal = True
            self._resolve_winner()

        return PlacementResult(
            player_index=player_idx,
            rotation=rotation,
            die_roll=die_roll,
            placement=placement,
            coins_paid=coins_paid,
            recipient_index=recipient_idx,
            is_terminal=self._terminal,
            winner=self._winner,
        )

    # ── End-of-game scoring ────────────────────────────────────────────────

    def _resolve_winner(self) -> None:
        rug_counts = self._board.visible_rug_counts()
        for player in self._players:
            player.coins += rug_counts.get(player.color, 0)
        max_coins = max(p.coins for p in self._players)
        winners = [i for i, p in enumerate(self._players) if p.coins == max_coins]
        self._winner = winners[0]
