"""Tests for the Gymnasium environment contract."""
import numpy as np
import pytest
from marrakech.env import MarrakechEnv
from marrakech.game import Phase


def test_reset_returns_obs_and_info():
    env = MarrakechEnv(num_players=2, seed=0)
    obs, info = env.reset()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32


def test_observation_in_range():
    env = MarrakechEnv(num_players=2, seed=0)
    obs, _ = env.reset()
    assert obs.min() >= 0.0
    assert obs.max() <= 1.0


def test_rotation_step_returns_zero_reward():
    """A rotation step should return 0 reward (reward deferred to placement)."""
    env = MarrakechEnv(num_players=2, seed=1)
    env.reset()
    # We should be in ROTATION phase after reset
    assert env._game.phase == Phase.ROTATION
    obs, reward, terminated, truncated, info = env.step(1)  # "straight"
    assert reward == 0.0
    assert not terminated


def test_placement_step_returns_types():
    env = MarrakechEnv(num_players=2, seed=1)
    env.reset()
    # Rotation step first
    env.step(1)  # straight
    # Now in PLACEMENT phase
    mask = env.get_legal_action_mask()
    legal_indices = np.where(mask)[0]
    assert len(legal_indices) > 0
    action = int(legal_indices[0])
    obs, reward, terminated, truncated, info = env.step(action)
    assert isinstance(obs, np.ndarray)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_legal_action_mask_rotation_phase():
    env = MarrakechEnv(num_players=2, seed=0)
    env.reset()
    assert env._game.phase == Phase.ROTATION
    mask = env.get_legal_action_mask()
    assert mask.shape == (env.action_space.n,)
    assert mask[:3].all()          # All 3 rotations valid
    assert not mask[3:].any()     # No placements valid yet


def test_legal_action_mask_placement_phase():
    env = MarrakechEnv(num_players=2, seed=0)
    env.reset()
    env.step(1)  # Rotation step → now in PLACEMENT phase
    mask = env.get_legal_action_mask()
    assert not mask[:3].any()     # No rotations valid
    assert mask[3:].sum() > 0    # Some placements valid


def test_game_completes():
    """Run a full game via the env using legal random actions."""
    env = MarrakechEnv(num_players=2, seed=42)
    obs, _ = env.reset()
    terminated = False
    steps = 0
    max_steps = 1000
    while not terminated and steps < max_steps:
        mask = env.get_legal_action_mask()
        legal = np.where(mask)[0]
        action = int(np.random.choice(legal))
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
    assert terminated, "Environment did not reach terminal state"


def test_three_player_env():
    env = MarrakechEnv(num_players=3, seed=5)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape


def test_placement_encode_decode_roundtrip():
    from marrakech.actions import PlacementAction
    env = MarrakechEnv(num_players=2, seed=0)
    env.reset()
    env.step(0)  # rotation step → PLACEMENT phase
    for p in env.current_legal_placements[:5]:
        idx = env.placement_action_to_index(p)
        decoded = env.index_to_placement_action(idx)
        assert decoded == p


def test_phase_flag_in_observation():
    """Observation should include a phase flag (last element)."""
    env = MarrakechEnv(num_players=2, seed=0)
    obs, _ = env.reset()
    # In ROTATION phase after reset, phase flag should be 0.0
    assert obs[-1] == pytest.approx(0.0)
    env.step(1)  # rotation
    obs2 = env._observation()
    # In PLACEMENT phase, phase flag should be 1.0
    assert obs2[-1] == pytest.approx(1.0)
