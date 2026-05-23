"""Tests for Game two-phase turn flow, payment, and terminal condition."""
import pytest
from unittest.mock import patch

from marrakech.game import Game, Phase, RotationResult, PlacementResult
from marrakech.actions import PlacementAction
from marrakech.player import PlayerColor, STARTING_COINS, STARTING_RUGS


def _do_full_turn(game, rotation="straight"):
    """Execute a complete turn (rotation + placement) using first legal actions."""
    # Phase 1: rotation
    assert game.phase == Phase.ROTATION
    game.step(rotation)
    # Phase 2: placement
    assert game.phase == Phase.PLACEMENT
    placements = game.legal_actions()
    assert len(placements) > 0
    result = game.step(placements[0])
    return result


class TestGameSetup:
    def test_reset_two_players(self):
        game = Game(num_players=2)
        game.reset()
        assert len(game.players()) == 2
        for p in game.players():
            assert p.coins == STARTING_COINS
            assert p.rugs_remaining == STARTING_RUGS[2]

    def test_initial_phase_is_rotation(self):
        game = Game(num_players=2)
        game.reset()
        assert game.phase == Phase.ROTATION

    def test_reset_four_players(self):
        game = Game(num_players=4)
        game.reset()
        for p in game.players():
            assert p.rugs_remaining == STARTING_RUGS[4]

    def test_invalid_player_count(self):
        with pytest.raises(ValueError):
            Game(num_players=5)


class TestPhaseTransitions:
    def test_rotation_step_switches_to_placement(self):
        game = Game(num_players=2, seed=0)
        game.reset()
        result = game.step("straight")
        assert isinstance(result, RotationResult)
        assert game.phase == Phase.PLACEMENT

    def test_placement_step_switches_to_rotation(self):
        game = Game(num_players=2, seed=0)
        game.reset()
        game.step("straight")
        placements = game.legal_actions()
        result = game.step(placements[0])
        assert isinstance(result, PlacementResult)
        assert game.phase == Phase.ROTATION

    def test_legal_actions_rotation_phase(self):
        game = Game(num_players=2, seed=0)
        game.reset()
        legal = game.legal_actions()
        assert set(legal) == {"left", "straight", "right"}

    def test_legal_actions_placement_phase(self):
        game = Game(num_players=2, seed=0)
        game.reset()
        game.step("straight")
        legal = game.legal_actions()
        assert len(legal) > 0
        assert all(isinstance(a, PlacementAction) for a in legal)


class TestTurnMechanics:
    def test_step_decrements_rugs(self):
        game = Game(num_players=2, seed=0)
        game.reset()
        _do_full_turn(game)
        # Player 0 used one rug
        assert game.players()[0].rugs_remaining == STARTING_RUGS[2] - 1

    def test_step_advances_player(self):
        game = Game(num_players=2, seed=0)
        game.reset()
        _do_full_turn(game)
        assert game._current_player_idx == 1

    def test_step_wraps_player_index(self):
        game = Game(num_players=2, seed=0)
        game.reset()
        _do_full_turn(game)
        _do_full_turn(game)
        assert game._current_player_idx == 0

    def test_rotation_result_has_die_roll(self):
        game = Game(num_players=2, seed=0)
        game.reset()
        result = game.step("left")
        assert result.die_roll in [1, 2, 3, 4]


class TestPayment:
    def test_payment_on_opponent_rug(self):
        from marrakech.assam import Direction
        game = Game(num_players=2, seed=42)
        game.reset()

        # Place BLUE rug at (3,5)-(3,6) manually
        game._board.place_rug(PlayerColor.BLUE, 3, 5, "H")
        game._players[1].rugs_remaining -= 1

        # Set Assam to face East from (3,4)
        game._assam.row = 3
        game._assam.col = 4
        game._assam.direction = Direction.EAST

        red_coins_before = game._players[0].coins
        blue_coins_before = game._players[1].coins

        # Force die = 1: Assam moves to (3,5) = BLUE rug
        with patch.object(game._rng, "choice", return_value=1):
            rot_result = game.step("straight")

        assert rot_result.coins_paid > 0
        assert game._players[0].coins < red_coins_before
        assert game._players[1].coins > blue_coins_before

    def test_no_payment_own_rug(self):
        from marrakech.assam import Direction
        game = Game(num_players=2, seed=42)
        game.reset()

        game._board.place_rug(PlayerColor.RED, 2, 3, "H")
        game._players[0].rugs_remaining -= 1

        game._assam.row = 2
        game._assam.col = 2
        game._assam.direction = Direction.EAST

        red_coins_before = game._players[0].coins
        with patch.object(game._rng, "choice", return_value=1):
            rot_result = game.step("straight")

        assert rot_result.coins_paid == 0
        assert game._players[0].coins == red_coins_before


class TestTerminal:
    def test_game_ends_when_rugs_exhausted(self):
        from marrakech.agents.random_agent import RandomAgent
        game = Game(num_players=2, seed=7)
        game.reset()
        agent = RandomAgent(seed=7)

        turns = 0
        max_turns = 1000
        while not game.is_terminal() and turns < max_turns:
            legal = game.legal_actions()
            action = agent.act(game, legal)
            game.step(action)
            turns += 1

        assert game.is_terminal(), "Game did not terminate within expected turns"
        assert game.winner is not None
        assert all(p.rugs_remaining == 0 for p in game.players())
