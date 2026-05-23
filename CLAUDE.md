# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Python simulation of **Marrakech** (a.k.a. Mazzakech), a tile-laying board game, with a
Gymnasium-compatible RL environment. The game engine is complete; the user will write their
own reinforcement learning agents on top of it. Official rules: `rules/Marrakech_English_Instructions.pdf`.

## Commands

```bash
# Run tests
python -m pytest

# Run a single test file
python -m pytest tests/test_board.py

# Simulate N games (random agents vs each other)
python main.py --games 100 --seed 42

# Save recordings and replay one
python main.py --games 5 --save-first
python -m marrakech.replay recordings/game_0000.json
python -m marrakech.replay recordings/game_0000.json --no-color
```

## Package Structure

```
marrakech/
    player.py       # PlayerColor enum, Player dataclass (coins, rugs_remaining)
    assam.py        # Direction enum, Assam dataclass, bounce-movement logic
    board.py        # Board: 7x7 grid, rug placement validation, BFS connected-region
    actions.py      # PlacementAction dataclass; ROTATION_CHOICES list
    game.py         # Game: two-phase step(), legal_actions(), Phase enum
    env.py          # MarrakechEnv: Gymnasium wrapper (101-action Discrete space)
    rendering.py    # render_board() → multi-line string for CLI display
    recorder.py     # GameRecorder: serialise completed turns to JSON
    replay.py       # CLI replay viewer (__main__ entry point)
    agents/
        base.py         # BaseAgent ABC: act(game, legal_actions) -> action
        random_agent.py # RandomAgent: uniform-random baseline
tests/
    test_assam.py   test_board.py   test_game.py   test_env.py
main.py             # CLI runner: N games, win stats, optional recordings
recordings/         # JSON game logs (git-ignored)
```

## Architecture: Two-Phase Turn

A Marrakech turn has **two decision points** separated by a random die roll.
The `Game` class models this explicitly with `Phase.ROTATION` and `Phase.PLACEMENT`:

```
game.phase == ROTATION   → game.legal_actions() returns ["left","straight","right"]
game.step("straight")    → rotates Assam, rolls die, moves, processes payment
                           returns RotationResult; phase switches to PLACEMENT

game.phase == PLACEMENT  → game.legal_actions() returns list[PlacementAction]
game.step(placement)     → places rug, advances player; returns PlacementResult
                           phase switches back to ROTATION for the next player
```

This gives the RL agent full information (board state after Assam's actual landing
position) before choosing rug placement — critical for learning.

## Gymnasium Environment

`MarrakechEnv` wraps `Game` and auto-plays opponent turns between the agent's steps.

**Action space**: `Discrete(101)`
- Indices 0–2 → rotation (left / straight / right) — valid in `ROTATION` phase only
- Indices 3–100 → placements (7×7×2 board positions×orientations) — valid in `PLACEMENT` phase

**Key methods**:
```python
env.get_legal_action_mask()          # np.ndarray[bool, 101] — use this for action masking
env.current_legal_placements         # list[PlacementAction] in PLACEMENT phase
env.placement_action_to_index(p)     # PlacementAction → int
env.index_to_placement_action(idx)   # int → PlacementAction
```

**Observation** (160-dim float32 vector for 2 players):
- `7×7×(P+1)` one-hot board channels (P = num_players, last = empty)
- Assam position (normalised) + direction (4-dim one-hot)
- Per-player: [coins/200, rugs/15]
- Current-player one-hot
- Phase flag (0.0 = ROTATION, 1.0 = PLACEMENT)

**Reward**: coin delta / 200 per placement step; ±`terminal_reward` on game end.

## Marrakech Rules Reference

- **Board**: 7×7 grid. Assam pawn starts at centre facing South.
- **Turn**: rotate Assam (left/straight/right) → roll d4 (1–4) → move → pay if on opponent's rug → place 2×1 rug adjacent to Assam.
- **Payment**: size of the connected region of same-colour rugs containing Assam's square.
- **Rug placement rules**: both cells on-board; at least one cell orthogonally adjacent to (or on) Assam; placement must not completely cover any single existing rug.
- **Win**: after all rugs placed, add visible rug-square count to coins; highest total wins.
- **Player counts / starting rugs**: 2p→15 rugs, 3p→12, 4p→9. All start with 30 coins.

## Writing a Custom Agent

```python
from marrakech.agents.base import BaseAgent

class MyAgent(BaseAgent):
    def act(self, game, legal_actions):
        # game.phase tells you which type of action is expected
        # legal_actions is list[str] (rotation) or list[PlacementAction] (placement)
        return legal_actions[0]  # replace with your logic
```

Pass it to `MarrakechEnv` as `opponent_agents=[MyAgent()]` or use it directly with `Game`.
