"""
Gymnasium-compatible environment wrapping the Marrakech Game engine.

Because a Marrakech turn has two player decisions (rotation then placement),
the environment exposes ONE gymnasium step per game decision point.
The agent interacts twice per their turn:

  Step 1 (ROTATION phase):
    action ∈ {0, 1, 2}  →  left / straight / right
    reward = 0 (coins are settled, but we defer reward to placement step)

  Step 2 (PLACEMENT phase):
    action ∈ {0 … N_placements-1}  →  index into env.current_legal_placements
    reward = (coins_received - coins_paid) / MAX_COINS   (step reward)
    If terminal: +1/−1/0 (win/loss/draw) also added

The observation vector is the same shape throughout; a phase flag is included
so the agent knows which type of action to emit.

── Observation layout ──────────────────────────────────────────────────────
  board_flat      : 7×7×(P+1)  one-hot  (P = num_players, last channel = empty)
  assam_pos       : 2           normalised (row/6, col/6)
  assam_dir       : 4           one-hot
  player_stats    : 2×P         [coins/MAX_COINS, rugs/max_rugs] per player
  current_player  : P           one-hot
  phase           : 1           0.0 = ROTATION, 1.0 = PLACEMENT

── Action space ────────────────────────────────────────────────────────────
  Discrete(MAX_PLACEMENT_ACTIONS + 3)

  Indices 0-2        → rotation choices  (valid in ROTATION phase only)
  Indices 3 to 3+N-1 → placements        (valid in PLACEMENT phase only)
    N = 7×7×2 = 98  (all board positions × orientations; most are masked)

Use env.get_legal_action_mask() to get a boolean mask before sampling.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from marrakech.actions import ORIENTATIONS, ROTATION_CHOICES, PlacementAction
from marrakech.assam import BOARD_SIZE
from marrakech.game import Game, Phase
from marrakech.player import STARTING_RUGS, PlayerColor

_MAX_COINS = 200    # generous upper bound for normalisation
_MAX_RUGS = max(STARTING_RUGS.values())

# Placement index helpers  (offset by 3 to leave room for rotations 0-2)
_ROTATION_OFFSET = 3
_PLACEMENT_SPACE = BOARD_SIZE * BOARD_SIZE * 2  # 98


def _placement_to_idx(p: PlacementAction) -> int:
    orient_bit = 0 if p.rug_orientation == "H" else 1
    return _ROTATION_OFFSET + p.rug_row * BOARD_SIZE * 2 + p.rug_col * 2 + orient_bit


def _idx_to_placement(idx: int) -> PlacementAction:
    idx -= _ROTATION_OFFSET
    orient_bit = idx % 2
    idx //= 2
    col = idx % BOARD_SIZE
    row = idx // BOARD_SIZE
    return PlacementAction(row, col, "H" if orient_bit == 0 else "V")


_TOTAL_ACTIONS = _ROTATION_OFFSET + _PLACEMENT_SPACE  # 101


class MarrakechEnv(gym.Env):
    """
    Gymnasium environment for the Marrakech board game.

    Parameters
    ----------
    num_players : int
        2-4 players. The RL agent always controls player index 0.
    opponent_agents : list[BaseAgent] or None
        One per opponent (len = num_players - 1).
        Defaults to RandomAgent for each opponent.
    seed : int or None
        RNG seed passed to the game engine.
    step_reward_scale : float
        Scales the per-step coin-delta reward (default 1.0).
    terminal_reward : float
        Win/loss terminal reward magnitude (default 1.0).
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        num_players: int = 2,
        opponent_agents: Optional[list] = None,
        seed: Optional[int] = None,
        step_reward_scale: float = 1.0,
        terminal_reward: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_players = num_players
        self.step_reward_scale = step_reward_scale
        self.terminal_reward = terminal_reward
        self._seed = seed

        from marrakech.agents.random_agent import RandomAgent
        if opponent_agents is None:
            opponent_agents = [RandomAgent() for _ in range(num_players - 1)]
        self._opponents = opponent_agents

        self._game = Game(num_players=num_players, seed=seed)
        self._game.reset()

        # Cached legal placements for the PLACEMENT phase
        self._current_legal_placements: list[PlacementAction] = []

        # ── Spaces ────────────────────────────────────────────────────────
        P = num_players
        board_dim = BOARD_SIZE * BOARD_SIZE * (P + 1)
        assam_dim = 2 + 4
        player_dim = 2 * P
        phase_dim = 1
        obs_dim = board_dim + assam_dim + player_dim + P + phase_dim

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(_TOTAL_ACTIONS)

    # ── Gymnasium API ──────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        use_seed = seed if seed is not None else self._seed
        self._game = Game(self.num_players, seed=use_seed)
        self._game.reset()
        self._current_legal_placements = []
        # Auto-play opponents until it's the agent's turn
        self._auto_play_opponents_full_turns()
        obs = self._observation()
        return obs, {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Submit the agent's action for the current phase.

        ROTATION phase : action ∈ {0, 1, 2}
        PLACEMENT phase: action ∈ {3 … 100}  (only legal indices are valid)
        """
        reward = 0.0

        if self._game.phase == Phase.ROTATION:
            if action not in (0, 1, 2):
                # Invalid — return current state with a penalty
                return self._observation(), -1.0, False, False, {"error": "invalid rotation action"}
            rotation = ROTATION_CHOICES[action]
            rot_result = self._game.step(rotation)
            # Rotation step: no placement reward yet; collect legal placements
            self._current_legal_placements = self._game.legal_actions()
            obs = self._observation()
            return obs, 0.0, False, False, {"rotation_result": rot_result.to_dict()}

        else:  # PLACEMENT phase
            # Decode action index to a PlacementAction
            try:
                placement = _idx_to_placement(action)
            except Exception:
                return self._observation(), -1.0, False, False, {"error": "invalid placement index"}

            # Validate legality
            if placement not in self._current_legal_placements:
                return self._observation(), -1.0, False, False, {"error": "illegal placement"}

            try:
                place_result = self._game.step(placement)
            except ValueError as e:
                return self._observation(), -1.0, False, False, {"error": str(e)}

            # Step reward: coin delta for the agent (player 0)
            if place_result.player_index == 0:
                coins_received = (
                    place_result.coins_paid
                    if place_result.recipient_index == 0
                    else 0
                )
                coins_paid = place_result.coins_paid if place_result.player_index == 0 else 0
                delta = coins_received - place_result.coins_paid
                reward = float(delta) / _MAX_COINS * self.step_reward_scale

            terminated = place_result.is_terminal
            if terminated:
                winner = self._game.winner
                if winner == 0:
                    reward += self.terminal_reward
                elif winner is not None:
                    reward -= self.terminal_reward
            else:
                # Auto-play all opponents' full turns (both phases)
                self._auto_play_opponents_full_turns()
                # Game may have ended during an opponent's turn
                if self._game.is_terminal():
                    terminated = True
                    winner = self._game.winner
                    if winner == 0:
                        reward += self.terminal_reward
                    elif winner is not None:
                        reward -= self.terminal_reward

            self._current_legal_placements = []
            obs = self._observation()
            return obs, reward, terminated, False, self._info()

    def render(self) -> str:
        from marrakech.rendering import render_board
        g = self._game
        return render_board(g.board(), g.assam(), g.players(), use_ansi=True)

    # ── Action helpers ─────────────────────────────────────────────────────

    @property
    def current_legal_placements(self) -> list[PlacementAction]:
        """Available placement actions in PLACEMENT phase."""
        return list(self._current_legal_placements)

    def get_legal_action_mask(self) -> np.ndarray:
        """
        Boolean mask over the action space.  mask[i]=True means action i is
        valid this step.  Use this for masked softmax / action sampling.
        """
        mask = np.zeros(_TOTAL_ACTIONS, dtype=bool)
        if self._game.phase == Phase.ROTATION:
            mask[0:3] = True
        else:
            for p in self._current_legal_placements:
                mask[_placement_to_idx(p)] = True
        return mask

    def placement_action_to_index(self, p: PlacementAction) -> int:
        return _placement_to_idx(p)

    def index_to_placement_action(self, idx: int) -> PlacementAction:
        return _idx_to_placement(idx)

    # ── Internals ──────────────────────────────────────────────────────────

    def _auto_play_opponents_full_turns(self) -> None:
        """
        Play opponent agents until it's player-0's turn (in ROTATION phase).
        Each opponent plays both rotation and placement phases.
        """
        while (
            not self._game.is_terminal()
            and self._game._current_player_idx != 0
        ):
            opp_idx = self._game._current_player_idx - 1
            opp = self._opponents[opp_idx]
            # Rotation phase
            legal = self._game.legal_actions()
            action = opp.act(self._game, legal)
            self._game.step(action)
            if self._game.is_terminal():
                break
            # Placement phase
            legal = self._game.legal_actions()
            action = opp.act(self._game, legal)
            self._game.step(action)

    def _observation(self) -> np.ndarray:
        state = self._game.state()
        P = self.num_players

        # Board one-hot
        board_arr = np.zeros((BOARD_SIZE, BOARD_SIZE, P + 1), dtype=np.float32)
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                color_idx = state.board_snapshot[r][c]
                ch = color_idx if color_idx is not None else P
                board_arr[r, c, ch] = 1.0

        # Assam
        assam_pos = np.array(
            [state.assam_row / (BOARD_SIZE - 1), state.assam_col / (BOARD_SIZE - 1)],
            dtype=np.float32,
        )
        assam_dir = np.zeros(4, dtype=np.float32)
        assam_dir[state.assam_direction] = 1.0

        # Player stats
        player_stats = np.zeros(2 * P, dtype=np.float32)
        for i in range(P):
            player_stats[2 * i]     = state.coins[i] / _MAX_COINS
            player_stats[2 * i + 1] = state.rugs_remaining[i] / _MAX_RUGS

        # Current player one-hot
        current = np.zeros(P, dtype=np.float32)
        current[state.current_player] = 1.0

        # Phase flag
        phase_flag = np.array([float(state.phase)], dtype=np.float32)

        return np.concatenate([
            board_arr.flatten(),
            assam_pos,
            assam_dir,
            player_stats,
            current,
            phase_flag,
        ])

    def _info(self) -> dict[str, Any]:
        return {
            "scores": self._game.scores(),
            "is_terminal": self._game.is_terminal(),
            "winner": self._game.winner,
            "phase": self._game.phase.name,
        }
