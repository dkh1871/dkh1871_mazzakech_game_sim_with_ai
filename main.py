"""
CLI entry point: run N games between agents and print statistics.

Examples:
    python main.py                            # 1 game, 2 random agents
    python main.py --games 100               # 100 games, no recordings saved
    python main.py --games 10 --save-all     # save all 10 recordings
    python main.py --games 1 --save-all --players 3
    python main.py --games 1 --save-all --output-dir my_recordings
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter

from marrakech.agents.random_agent import RandomAgent
from marrakech.game import Game, Phase
from marrakech.recorder import GameRecorder


def run_game(
    game: Game,
    agents: list,
    recorder: GameRecorder | None,
) -> int | None:
    """Run a single game to completion. Returns winner index."""
    game.reset()

    while not game.is_terminal():
        legal = game.legal_actions()
        agent = agents[game._current_player_idx]
        action = agent.act(game, legal)
        result = game.step(action)

        # Record only at end of full turns (after placement)
        if recorder is not None and game.phase == Phase.ROTATION:
            from marrakech.game import PlacementResult
            if isinstance(result, PlacementResult):
                recorder.record_turn(result, game.board(), game.assam(), game.players())

    return game.winner


def main() -> None:
    parser = argparse.ArgumentParser(description="Marrakech game simulator")
    parser.add_argument("--games",      type=int,  default=1,        help="Number of games to run")
    parser.add_argument("--players",    type=int,  default=2,        help="Number of players (2-4)")
    parser.add_argument("--seed",       type=int,  default=None,     help="RNG seed")
    parser.add_argument("--save-all",   action="store_true",         help="Save recording for every game")
    parser.add_argument("--save-first", action="store_true",         help="Save recording for the first game only")
    parser.add_argument("--output-dir", default="recordings",        help="Directory for saved recordings")
    args = parser.parse_args()

    if args.players not in (2, 3, 4):
        print("--players must be 2, 3, or 4", file=sys.stderr)
        sys.exit(1)

    agents = [RandomAgent(seed=args.seed) for _ in range(args.players)]
    agent_names = [f"RandomAgent-{i}" for i in range(args.players)]

    win_counts: Counter = Counter()
    total_turns = 0
    start = time.time()

    for game_idx in range(args.games):
        seed = (args.seed + game_idx) if args.seed is not None else None
        game = Game(num_players=args.players, seed=seed)

        save_this = args.save_all or (args.save_first and game_idx == 0)
        recorder = GameRecorder(args.players, agent_names) if save_this else None

        winner = run_game(game, agents, recorder)
        # Count full turns: sum of rugs placed across all players
        total_turns += sum(
            __import__("marrakech.player", fromlist=["STARTING_RUGS"]).STARTING_RUGS[args.players]
            - p.rugs_remaining
            for p in game.players()
        ) // args.players

        if winner is not None:
            win_counts[winner] += 1
        else:
            win_counts["draw"] += 1

        if recorder is not None:
            fname = os.path.join(args.output_dir, f"game_{game_idx:04d}.json")
            recorder.save(
                fname,
                winner=winner,
                final_coins=[p.coins for p in game.players()],
            )
            print(f"  Saved: {fname}")

        if args.games <= 20 or (game_idx + 1) % max(1, args.games // 10) == 0:
            pct = (game_idx + 1) / args.games * 100
            winner_str = agent_names[winner] if winner is not None else "draw"
            print(f"  [{pct:5.1f}%] Game {game_idx + 1}/{args.games} | Winner: {winner_str}")

    elapsed = time.time() - start

    print()
    print("=" * 34)
    print(f"  Results  ({args.games} games, {args.players} players)")
    print("=" * 34)
    for i, name in enumerate(agent_names):
        wins = win_counts.get(i, 0)
        pct = wins / args.games * 100
        print(f"  {name}: {wins} wins ({pct:.1f}%)")
    draws = win_counts.get("draw", 0)
    if draws:
        print(f"  Draws: {draws}")
    avg = f"{total_turns / args.games:.1f}" if total_turns else "?"
    print(f"  Avg turns/game : {avg}")
    print(f"  Time elapsed   : {elapsed:.2f}s  ({elapsed/args.games*1000:.1f}ms/game)")
    print()


if __name__ == "__main__":
    main()
