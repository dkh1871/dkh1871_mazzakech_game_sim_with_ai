"""Random agent: selects a legal action uniformly at random."""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Optional

from marrakech.agents.base import Action, BaseAgent

if TYPE_CHECKING:
    from marrakech.game import Game


class RandomAgent(BaseAgent):
    """Baseline agent — picks any legal action with equal probability."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def act(self, game: "Game", legal_actions: list) -> Action:
        return self._rng.choice(legal_actions)
