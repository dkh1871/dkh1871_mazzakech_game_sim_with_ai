# Marrakech Game Simulation

A headless Python simulation of the board game **Marrakech** with a [Gymnasium](https://gymnasium.farama.org/)-compatible environment for training reinforcement learning agents. The game engine handles all rules; you plug in your own RL model.

---

## The Game

Marrakech is a 2–4 player tile-laying game played on a 7×7 grid.

**Each turn:**
1. **Rotate** Assam (the pawn) — left, straight, or right
2. **Roll** a d4 (1–4) — engine handles this automatically
3. **Pay** coins if Assam lands on an opponent's rug — size of their connected region
4. **Place** a 2×1 rug adjacent to Assam's final position

**Win condition:** after all rugs are placed, add each player's visible rug squares to their coin total — highest wins.

| Players | Starting rugs | Starting coins |
|---------|--------------|----------------|
| 2       | 15           | 30             |
| 3       | 12           | 30             |
| 4       | 9            | 30             |

---

## Installation

```bash
pip install gymnasium numpy pytest
```

No other dependencies. ML libraries (PyTorch, TensorFlow, etc.) are not required — those belong in your agent code.

---

## Quick Start

### Run a simulation

```bash
# 1 game (default), 2 random agents
python main.py

# 100 games, reproducible seed
python main.py --games 100 --seed 42

# 3-player game, save all recordings
python main.py --games 10 --players 3 --save-all

# Save just the first game's recording
python main.py --games 5 --save-first --output-dir my_recordings
```

### Replay a saved game

```bash
python -m marrakech.replay recordings/game_0000.json

# Disable ANSI colour (plain terminal)
python -m marrakech.replay recordings/game_0000.json --no-color
```

The replay viewer steps through each turn, showing the board state, Assam's position, coin totals, and what each player did. Press **Enter** to advance, **q** to quit.

### Run tests

```bash
python -m pytest
python -m pytest tests/test_board.py   # single file
python -m pytest -v                    # verbose
```

---

## Using the RL Environment

The environment follows the [Gymnasium](https://gymnasium.farama.org/) API. The RL agent always controls **player 0**; opponents default to `RandomAgent`.

```python
from marrakech.env import MarrakechEnv

env = MarrakechEnv(num_players=2, seed=42)
obs, info = env.reset()

terminated = False
while not terminated:
    # Always sample from legal actions using the mask
    mask = env.get_legal_action_mask()          # shape (101,), dtype bool
    legal_indices = mask.nonzero()[0]
    action = legal_indices[0]                   # replace with your model's choice

    obs, reward, terminated, truncated, info = env.step(action)
```

### Action Space — `Discrete(101)`

Because the die roll separates two player decisions, the environment alternates between two phases per turn. The mask handles this automatically.

| Index | Meaning | Valid in phase |
|-------|---------|----------------|
| 0     | Rotate left | ROTATION |
| 1     | Rotate straight | ROTATION |
| 2     | Rotate right | ROTATION |
| 3–100 | Rug placements (7×7×2 board positions × orientations) | PLACEMENT |

```python
mask = env.get_legal_action_mask()
# In ROTATION phase:  mask[0:3] = True,  mask[3:] = False
# In PLACEMENT phase: mask[0:3] = False, mask[3:] has True entries for valid placements
```

Helper methods:

```python
env.placement_action_to_index(placement_action)  # PlacementAction -> int
env.index_to_placement_action(idx)               # int -> PlacementAction
env.current_legal_placements                     # list[PlacementAction] in PLACEMENT phase
```

### Observation Space — `Box(0, 1, shape=(160,), dtype=float32)` (2-player)

| Segment | Size | Description |
|---------|------|-------------|
| Board | 7×7×(P+1) | One-hot per cell: one channel per player + one for empty |
| Assam position | 2 | Row and col normalised to [0, 1] |
| Assam direction | 4 | One-hot (N/E/S/W) |
| Player stats | 2×P | [coins/200, rugs_remaining/15] per player |
| Current player | P | One-hot |
| Phase flag | 1 | 0.0 = ROTATION, 1.0 = PLACEMENT |

*Total: 147 (3-player) or 160 (2-player). Size scales with P.*

### Reward

- **Per placement step:** `(coins_received - coins_paid) / 200 × step_reward_scale`
- **Terminal:** `+terminal_reward` (win) / `-terminal_reward` (loss) / `0` (draw)
- Rotation steps always return reward `0.0`

Configure at construction:

```python
env = MarrakechEnv(
    num_players=2,
    step_reward_scale=1.0,   # scale coin-delta reward
    terminal_reward=1.0,     # win/loss bonus magnitude
)
```

### Custom Opponents

```python
from marrakech.agents.base import BaseAgent

class MyOpponent(BaseAgent):
    def act(self, game, legal_actions):
        # legal_actions is list[str] in ROTATION phase
        # legal_actions is list[PlacementAction] in PLACEMENT phase
        return legal_actions[0]

env = MarrakechEnv(num_players=2, opponent_agents=[MyOpponent()])
```

---

## Using the Game Engine Directly

For lower-level control (e.g. MCTS rollouts, self-play without the Gymnasium wrapper):

```python
from marrakech.game import Game, Phase
from marrakech.agents.random_agent import RandomAgent

game = Game(num_players=2, seed=0)
game.reset()

while not game.is_terminal():
    legal = game.legal_actions()
    # legal is list[str] or list[PlacementAction] depending on game.phase
    action = legal[0]   # replace with your logic
    result = game.step(action)

print(game.scores())   # {"RED": 42, "BLUE": 35}
print(game.winner)     # 0
```

### Turn Results

```python
# After a rotation step:
result  # RotationResult
result.die_roll          # int 1-4
result.coins_paid        # int
result.recipient_index   # int (-1 if no payment)

# After a placement step:
result  # PlacementResult
result.player_index      # int
result.rotation          # "left" / "straight" / "right"
result.die_roll          # int
result.placement         # PlacementAction
result.coins_paid        # int
result.is_terminal       # bool
result.winner            # int or None
```

### Recording Games

```python
from marrakech.recorder import GameRecorder
from marrakech.game import PlacementResult

recorder = GameRecorder(num_players=2, player_names=["MyAgent", "Random"])

while not game.is_terminal():
    legal = game.legal_actions()
    action = agent.act(game, legal)
    result = game.step(action)

    if isinstance(result, PlacementResult):          # end of a full turn
        recorder.record_turn(result, game.board(), game.assam(), game.players())

recorder.save(
    "recordings/game_000.json",
    winner=game.winner,
    final_coins=[p.coins for p in game.players()],
)
```

---

## Writing Your Own Agent

Subclass `BaseAgent` and implement `act()`. The same method is called in both phases — use `game.phase` to distinguish:

```python
from marrakech.agents.base import BaseAgent
from marrakech.game import Phase

class MyRLAgent(BaseAgent):
    def __init__(self, model):
        self.model = model

    def act(self, game, legal_actions):
        if game.phase == Phase.ROTATION:
            # legal_actions = ["left", "straight", "right"]
            return self.model.choose_rotation(game.state(), legal_actions)
        else:
            # legal_actions = list[PlacementAction]
            return self.model.choose_placement(game.state(), legal_actions)
```

The `game.state()` method returns a `GameState` dataclass with full board/player/Assam info.

---

## Project Layout

```
marrakech/
    player.py       PlayerColor enum, Player dataclass
    assam.py        Direction enum, Assam movement (with wall bounce)
    board.py        7x7 grid, rug placement validation, BFS payment calculation
    actions.py      PlacementAction dataclass
    game.py         Game engine: two-phase step(), legal_actions(), Phase enum
    env.py          Gymnasium environment
    rendering.py    Text board renderer (shared by replay and env.render())
    recorder.py     JSON game log serialisation
    replay.py       CLI replay viewer (python -m marrakech.replay <file>)
    agents/
        base.py         BaseAgent ABC
        random_agent.py Uniform-random baseline agent
tests/              pytest suite (44 tests)
main.py             CLI simulation runner
recordings/         Saved JSON game logs
rules/              Official rulebook PDF
```
