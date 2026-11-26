"""Interactive CLI to play Hive against MCTSAgent in the terminal."""

from __future__ import annotations

import argparse

from alphahive.core.render import render_state
from alphahive.core.state import GameState
from alphahive.core.types import Color
from alphahive.mcts.search import MCTSAgent, MCTSConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Hive against AlphaHive MCTS")
    parser.add_argument("--sims", type=int, default=100, help="MCTS simulations per move")
    parser.add_argument(
        "--human-color",
        choices=("white", "black"),
        default="white",
        help="Color played by the human",
    )
    args = parser.parse_args()

    human_color = Color.WHITE if args.human_color == "white" else Color.BLACK
    ai = MCTSAgent(config=MCTSConfig(num_simulations=args.sims))
    state = GameState()

    while not state.is_terminal:
        print("\n" + render_state(state))
        actions = state.legal_actions()
        if state.current_player is human_color:
            for idx, act in enumerate(actions):
                print(f"  [{idx:2d}] {act}")
            while True:
                raw = input("Select move index (or 'q' to quit): ").strip()
                if raw.lower() == "q":
                    return
                if raw.isdigit() and 0 <= int(raw) < len(actions):
                    chosen = actions[int(raw)]
                    break
                print("Invalid selection.")
        else:
            print(f"AI ({state.current_player.name}) thinking ({args.sims} sims)...")
            chosen = ai.select_action(state)
            print(f"AI played: {chosen}")

        state.apply_action(chosen, validate=True)

    print("\n" + render_state(state, show_legal_placements=False))
    print(f"Game Over! Result: {state.result().value}")


if __name__ == "__main__":
    main()
