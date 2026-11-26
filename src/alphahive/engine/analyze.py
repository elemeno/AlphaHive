"""Opening theory & strategic interrogation tool for trained AlphaHive checkpoints."""

from __future__ import annotations

import argparse
from collections import Counter

from alphahive.core.render import render_graph
from alphahive.core.state import GameState
from alphahive.core.types import Action, ActionType, Color, GameConfig, GameResult, PieceType
from alphahive.mcts.search import MCTS, MCTSConfig, MCTSNode
from alphahive.nn.evaluator import NeuralEvaluator
from alphahive.nn.model import HiveGNN
from alphahive.training.trainer import load_checkpoint


def _search_position(
    evaluator: NeuralEvaluator,
    state: GameState,
    *,
    sims: int = 300,
    root: MCTSNode | None = None,
    seed: int = 42,
) -> tuple[Action, dict[Action, float], MCTSNode, dict[Action, float], float]:
    """Run deterministic deep MCTS and also return raw GNN priors and root value."""
    legal = state.legal_actions()
    raw_priors, raw_val = evaluator.evaluate(state, legal)

    mcts = MCTS(
        evaluator=evaluator,
        config=MCTSConfig(
            num_simulations=sims,
            c_puct=1.5,
            fpu_reduction=0.1,
            dirichlet_epsilon=0.0,
            temperature=0.0,
        ),
        seed=seed,
    )
    best_action, pi, searched_root = mcts.search(
        state,
        root=root,
        num_simulations=sims,
        temperature=0.0,
        add_dirichlet_noise=False,
    )
    return best_action, pi, searched_root, raw_priors, raw_val


def analyze_opening_theory(
    model: HiveGNN,
    *,
    sims: int = 300,
    pv_plies: int = 8,
    sample_games: int = 20,
    sample_sims: int = 40,
    expansions: str = "",
) -> None:
    evaluator = NeuralEvaluator(model, device="cpu")
    game_cfg = GameConfig.from_expansions(expansions)

    # =========================================================================
    # 1. Best First Move (Ply 0)
    # =========================================================================
    print("=" * 72)
    print(f"1. BEST FIRST MOVE (Ply 0, White to move | {sims} MCTS sims | mode={game_cfg.expansion_code.upper()})")
    print("=" * 72)
    s0 = GameState(game_cfg)
    best_a0, pi0, root0, raw_p0, raw_v0 = _search_position(evaluator, s0, sims=sims, seed=1)
    print(f"Raw GNN root value (White perspective): {raw_v0:+.4f}\n")
    print(f"{'Piece':<14} {'Raw Prior':>10} {'MCTS Visits':>12} {'MCTS %':>9} {'MCTS Q':>9}")
    print("-" * 58)
    ranked0 = sorted(
        root0.children.items(),
        key=lambda kv: (kv[1].visit_count, kv[1].q_value),
        reverse=True,
    )
    for act, node in ranked0:
        assert act.piece_type is not None
        print(
            f"{act.piece_type.name:<14} "
            f"{raw_p0[act] * 100:9.2f}% "
            f"{node.visit_count:12d} "
            f"{pi0[act] * 100:8.1f}% "
            f"{node.q_value:+9.4f}"
        )
    print(f"\n>>> Model's Best First Move: {best_a0}\n")

    # =========================================================================
    # 2. Best First 4 Full Moves (Principal Variation: 8 plies)
    # =========================================================================
    print("=" * 72)
    print(f"2. BEST FIRST {pv_plies // 2} FULL MOVES (Principal Variation, {pv_plies} plies | {sims} sims/ply)")
    print("=" * 72)
    state = GameState(game_cfg)
    curr_root: MCTSNode | None = root0
    queen_turn_pv: dict[Color, int | None] = {Color.WHITE: None, Color.BLACK: None}
    queen_eval_by_turn: list[tuple[int, str, float, float | None, float, float]] = []

    for ply in range(pv_plies):
        player = state.current_player
        turn_num = (ply // 2) + 1  # 1-indexed turn for this player

        if ply == 0:
            best_act, pi, searched_root, raw_p, raw_v = best_a0, pi0, root0, raw_p0, raw_v0
        else:
            best_act, pi, searched_root, raw_p, raw_v = _search_position(
                evaluator, state, sims=sims, root=curr_root, seed=100 + ply
            )

        ranked = sorted(
            searched_root.children.items(),
            key=lambda kv: (kv[1].visit_count, kv[1].q_value),
            reverse=True,
        )

        # Record Queen placement stats if this player hasn't placed Queen yet
        if not state.queens_placed[player]:
            q_children = [
                (a, n)
                for a, n in searched_root.children.items()
                if a.action_type is ActionType.PLACE and a.piece_type is PieceType.QUEEN
            ]
            q_prior_sum = sum(raw_p[a] for a, _ in q_children)
            q_visit_sum = sum(pi[a] for a, _ in q_children)
            best_q_node = max((n for _, n in q_children), key=lambda n: (n.visit_count, n.q_value), default=None)
            best_q_val = best_q_node.q_value if (best_q_node and best_q_node.visit_count > 0) else None
            queen_eval_by_turn.append(
                (turn_num, player.name, q_prior_sum, best_q_val, q_visit_sum, searched_root.children[best_act].q_value)
            )

        if best_act.action_type is ActionType.PLACE and best_act.piece_type is PieceType.QUEEN:
            queen_turn_pv[player] = turn_num

        top3_str = ", ".join(
            f"{a} ({pi[a] * 100:.0f}%, Q={n.q_value:+.2f})" for a, n in ranked[:3]
        )
        print(
            f"Ply {ply + 1:2d} (Move {turn_num} {player.name:<5}): {str(best_act):<26} "
            f"| Q={searched_root.children[best_act].q_value:+.3f} | Top 3: {top3_str}"
        )

        if best_act in searched_root.children:
            curr_root = searched_root.children[best_act]
            curr_root.parent = None
            curr_root.action = None
        else:
            curr_root = None

        state.apply_action(best_act, validate=True)

    print("\nBoard after Principal Variation (first 4 full moves):")
    print(render_graph(state.graph, show_boundary=False))
    print()

    # =========================================================================
    # 3. Best Move to Place Queen On (PV Analysis + Sampled Opening Games)
    # =========================================================================
    print("=" * 72)
    print("3. BEST TURN TO PLACE QUEEN ON")
    print("=" * 72)
    print(
        f"In the Principal Variation: White places Queen on Turn {queen_turn_pv[Color.WHITE]}, "
        f"Black places Queen on Turn {queen_turn_pv[Color.BLACK]}.\n"
    )
    print("Queen placement probability & Q-value along the PV (while Queen still in hand):")
    print(f"{'Turn':<6} {'Player':<7} {'Raw Q Prior':>12} {'MCTS Q Prob':>12} {'Best Q-Move Q':>14} {'Best Overall Q':>15}")
    print("-" * 70)
    for t_num, p_name, q_p, q_v, q_mcts_p, best_v in queen_eval_by_turn:
        qv_str = f"{q_v:+.4f}" if q_v is not None else "   (unvisited)"
        print(f"T{t_num:<5} {p_name:<7} {q_p * 100:11.1f}% {q_mcts_p * 100:11.1f}% {qv_str:>14} {best_v:+15.4f}")

    # Also sample N diverse opening games (temp=0.5 for first 8 plies) to see Queen timing distribution
    if sample_games > 0:
        print(f"\nSampling {sample_games} diverse opening lines ({sample_sims} sims/ply, temp=0.5)...")
        w_q_turns: Counter[int] = Counter()
        b_q_turns: Counter[int] = Counter()
        w_first_moves: Counter[str] = Counter()

        for g in range(sample_games):
            st = GameState(game_cfg)
            mcts = MCTS(
                evaluator=evaluator,
                config=MCTSConfig(
                    num_simulations=sample_sims,
                    c_puct=1.5,
                    dirichlet_epsilon=0.0,
                    temperature=0.5,
                ),
                seed=5000 + g,
            )
            r_node: MCTSNode | None = None
            for p in range(8):
                act, _, s_root = mcts.search(st, root=r_node, num_simulations=sample_sims, temperature=0.5, add_dirichlet_noise=False)
                if p == 0 and act.piece_type is not None:
                    w_first_moves[act.piece_type.name] += 1
                if act.action_type is ActionType.PLACE and act.piece_type is PieceType.QUEEN:
                    turn_i = (p // 2) + 1
                    if st.current_player is Color.WHITE:
                        w_q_turns[turn_i] += 1
                    else:
                        b_q_turns[turn_i] += 1
                r_node = s_root.children.get(act)
                if r_node is not None:
                    r_node.parent = None
                    r_node.action = None
                st.apply_action(act, validate=False)

        print("Sampled White 1st-move distribution:", dict(w_first_moves.most_common()))
        print("Sampled White Queen-placement turn: ", {f"Turn {k}": v for k, v in sorted(w_q_turns.items())})
        print("Sampled Black Queen-placement turn: ", {f"Turn {k}": v for k, v in sorted(b_q_turns.items())})


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze opening theory of a trained AlphaHive checkpoint")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--sims", type=int, default=300, help="MCTS sims per ply for PV analysis")
    parser.add_argument("--pv-plies", type=int, default=8, help="Number of plies for Principal Variation")
    parser.add_argument("--sample-games", type=int, default=20, help="Stochastic opening games to sample")
    parser.add_argument("--sample-sims", type=int, default=40, help="Sims per ply for sampled opening games")
    parser.add_argument("--expansions", type=str, default="", help="Expansions shorthand: '', 'm', 'ml', 'mlp'")
    args = parser.parse_args()

    model, payload = load_checkpoint(args.checkpoint, device="cpu")
    print(
        f"Loaded {args.checkpoint} | iteration={payload.get('iteration', '?')} | "
        f"metadata={payload.get('metadata', {})}\n"
    )
    analyze_opening_theory(
        model,
        sims=args.sims,
        pv_plies=args.pv_plies,
        sample_games=args.sample_games,
        sample_sims=args.sample_sims,
        expansions=args.expansions,
    )


if __name__ == "__main__":
    main()
