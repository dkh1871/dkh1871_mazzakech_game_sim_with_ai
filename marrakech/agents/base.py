"""Abstract base class for all Marrakech agents."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Union

from marrakech.actions import PlacementAction, RotationChoice

if TYPE_CHECKING:
    from marrakech.game import Game

# An action is either a rotation string or a placement
Action = Union[RotationChoice, PlacementAction]


class BaseAgent(ABC):
    """
    Interface every agent must implement.

    act() is called once per game phase:
      - ROTATION phase: legal_actions is a list of strings ("left","straight","right")
        → agent must return one of those strings
      - PLACEMENT phase: legal_actions is a list of PlacementAction objects
        → agent must return one PlacementAction

    The game.phase property tells you which phase is active if needed.
    """

    @abstractmethod
    def act(self, game: "Game", legal_actions: list) -> Action:
        """Choose and return one action from legal_actions."""
        ...

    def __repr__(self) -> str:
        return self.__class__.__name__
