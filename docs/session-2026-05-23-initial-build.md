# Session Notes — Initial Build
**Date:** 2026-05-23  
**Topic:** Designing and building the Marrakech game simulation from scratch

---

## Goals Established

- Build a **headless** Marrakech board game simulation (no GUI needed)
- Add a **CLI replay viewer** to step through saved games
- Expose the game as a **Gymnasium-compatible RL environment**
- The user will write their own RL/neural network agents — the codebase only provides the environment interface
- Long-term goal: experiment with **reinforcement learning** (e.g. PPO, self-play)

---

## Key Design Decisions

### 1. Two-Phase Turn (most important)

The first implementation attempt used a single `TurnAction(rotation, placement)` submitted before the die roll. This caused a `ValueError` at runtime because `legal_actions()` returned placements valid for *any* die outcome, but `step()` validated against the *actual* die roll — a mismatch whenever the die landed differently than assumed.

**Fix:** Split each player turn into two separate `game.step()` calls:

| Phase | Agent submits | Engine does |
|-------|--------------|-------------|
| `ROTATION` | `"left"` / `"straight"` / `"right"` | Rotates Assam, rolls die, moves, processes payment |
| `PLACEMENT` | `PlacementAction(row, col, orientation)` | Places rug, advances to next player |

**Why this matters for RL:** The agent sees the board state *after* Assam has actually moved before committing to a rug placement. This gives the model full information and a clean learning signal.

### 2. Gymnasium Action Space Design

Action space is `Discrete(101)`:
- Indices `0–2`: rotation choices (only unmasked in ROTATION phase)
- Indices `3–100`: rug placements encoded as `row × 7 × 2 + col × 2 + orient_bit` (only unmasked in PLACEMENT phase)

`env.get_legal_action_mask()` returns a `bool[101]` array — the agent should always sample from unmasked indices only. This is the standard pattern for masked action RL (PPO with action masking, etc.).

### 3. Observation Vector Layout (160-dim for 2 players)

```
[  board 7×7×3 one-hot  |  assam pos+dir  |  player stats×2  |  current player  |  phase flag  ]
     147 dims                 6 dims            4 dims              2 dims           1 dim
```

The **phase flag** (last element, 0.0 or 1.0) tells the model which type of action to output, allowing a single network to handle both phases if desired.

### 4. Opponent Auto-Play in Env

After the agent's placement step, `MarrakechEnv` automatically plays all opponents' full turns (both rotation + placement phases) before returning control. The agent only ever interacts in their own ROTATION and PLACEMENT phases.

**Bug fixed during build:** If an opponent places the *last* rug of the game during auto-play, the game terminates during `_auto_play_opponents_full_turns()`. The initial code read `terminated` from the agent's `PlacementResult` only, missing this case. Fixed by checking `self._game.is_terminal()` again after auto-play.

### 5. Board Rule: Rug Coverage

A new rug may partially cover an existing rug (covering 1 of its 2 cells is fine), but may NOT completely cover a rug (covering both cells). Implemented in `Board.is_valid_placement()` by tracking `rug_id → [cells]` and checking if all of a rug's cells are in the new placement's footprint.

### 6. Assam Wall Bounce

When Assam steps off the edge of the board he **reverses direction** and continues moving from the edge square. Implemented step-by-step in `Assam.move()` — each step checks if the next cell is on the board; if not, reverse direction and step from current position.

---

## Files Created

```
marrakech/__init__.py
marrakech/player.py       PlayerColor enum, Player dataclass
marrakech/assam.py        Direction enum, Assam + bounce movement
marrakech/board.py        7x7 grid, BFS connected-region, placement validation
marrakech/actions.py      PlacementAction dataclass, ROTATION_CHOICES
marrakech/game.py         Game engine: Phase enum, step(), legal_actions()
marrakech/env.py          Gymnasium environment, action masking
marrakech/rendering.py    Text board renderer
marrakech/recorder.py     JSON game log serialiser
marrakech/replay.py       CLI replay viewer
marrakech/agents/
    base.py               BaseAgent ABC
    random_agent.py       Uniform-random baseline
tests/
    test_assam.py         7 tests
    test_board.py         12 tests
    test_game.py          14 tests
    test_env.py           11 tests
main.py                   CLI simulation runner
CLAUDE.md                 Codebase guide for Claude Code
README.md                 User-facing documentation
.gitignore
docs/                     (this folder)
```

---

## Test Results

**44 / 44 tests passing** in ~0.39s.

Simulation benchmark: **100 games in 0.34s** (~3.4ms/game, 2-player random vs random).

---

## Decisions Left to the User

- **Reward shaping** — default is coin delta per step ± terminal bonus; `step_reward_scale` and `terminal_reward` are constructor kwargs
- **Network architecture** — single policy for both phases (use phase flag) or separate rotation/placement heads
- **Training algorithm** — PPO with action masking is a natural fit; Stable-Baselines3's `MaskablePPO` works directly with `get_legal_action_mask()`
- **Self-play** — use `opponent_agents=[MyAgent()]` in `MarrakechEnv` to train against a copy of your model

---

## Useful Commands Reference

```bash
# Tests
python -m pytest
python -m pytest tests/test_board.py -v

# Simulation
python main.py --games 100 --seed 42
python main.py --games 5 --save-first --players 3

# Replay
python -m marrakech.replay recordings/game_0000.json
python -m marrakech.replay recordings/game_0000.json --no-color

# Quick env sanity check
python -c "
from marrakech.env import MarrakechEnv
env = MarrakechEnv(num_players=2)
obs, _ = env.reset()
print('obs shape:', obs.shape)          # (160,)
print('action space:', env.action_space) # Discrete(101)
mask = env.get_legal_action_mask()
print('rotation mask:', mask[:3])        # [True True True]
"
```
