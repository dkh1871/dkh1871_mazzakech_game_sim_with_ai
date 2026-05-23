"""Player state: color enum and per-player data."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class PlayerColor(IntEnum):
    RED = 0
    BLUE = 1
    YELLOW = 2
    PURPLE = 3

    def symbol(self) -> str:
        return self.name[0]  # R, B, Y, P


# Rugs each player starts with, keyed by player count
STARTING_RUGS: dict[int, int] = {2: 15, 3: 12, 4: 9}
STARTING_COINS: int = 30


@dataclass
class Player:
    color: PlayerColor
    coins: int = STARTING_COINS
    rugs_remaining: int = 0  # set during Game.reset() based on player count

    @property
    def is_bankrupt(self) -> bool:
        """A player with 0 coins and 0 rugs is out (coins can't go negative)."""
        return self.coins == 0 and self.rugs_remaining == 0

    def pay(self, amount: int) -> int:
        """Deduct coins, floored at 0. Returns actual amount paid."""
        actual = min(self.coins, amount)
        self.coins -= actual
        return actual

    def receive(self, amount: int) -> None:
        self.coins += amount
