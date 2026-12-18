"""AlphaZero-style PUCT Monte Carlo Tree Search engine."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color
from alphahive.mcts.evaluator import Evaluator, HeuristicEvaluator, terminal_value


@dataclass(frozen=True, slots=True)
class MCTSConfig:
    """Hyperparameters for PUCT MCTS."""

    num_simulations: int = 100
    c_puct: float = 1.5
    fpu_reduction: float = 0.1
    dirichlet_alpha: float = 0.3
    dirichlet_alpha_scale: float | None = None  # Opt-in: if > 0, use clamp(scale / num_legal, 0.03, 1.0)
    dirichlet_epsilon: float = 0.0
    temperature: float = 0.0
    eval_batch_size: int = 1
    virtual_loss: float = 1.0


class MCTSNode:
    """A node in the MCTS search tree.

    Sign convention:
    ``value_sum`` and ``q_value`` store the expected outcome from the perspective of
    ``parent.player`` (the player who selected ``self.action`` to reach this node).
    """

    __slots__ = (
        "parent",
        "action",
        "prior",
        "raw_prior",
        "player",
        "visit_count",
        "value_sum",
        "children",
        "is_expanded",
        "proven_value",
    )

    def __init__(
        self,
        *,
        player: Color,
        parent: MCTSNode | None = None,
        action: Action | None = None,
        prior: float = 1.0,
    ) -> None:
        self.parent: MCTSNode | None = parent
        self.action: Action | None = action
        self.prior: float = prior
        self.raw_prior: float = prior
        self.player: Color = player
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.children: dict[Action, MCTSNode] = {}
        self.is_expanded: bool = False
        # MCTS-Solver exact bound from parent.player's perspective (+1 win, -1 loss, None unproven)
        self.proven_value: int | None = None

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def select_child(self, c_puct: float, fpu_reduction: float = 0.1) -> MCTSNode:
        """Select child maximizing PUCT score with First Play Urgency (FPU).

        Unvisited children use ``parent_perspective_q - fpu_reduction`` instead of 0.0
        so exploration does not stall in winning positions with many legal moves.
        """
        sqrt_parent = math.sqrt(max(1, self.visit_count))
        # self.q_value is from self.parent.player's perspective; negate for self.player's view.
        if self.visit_count > 0:
            parent_view_q = -self.q_value if self.parent is not None else -self.q_value
            fpu_value = parent_view_q - fpu_reduction
        else:
            fpu_value = 0.0

        best_score = -math.inf
        best_child: MCTSNode | None = None

        for child in self.children.values():
            if child.proven_value == 1:
                return child
            if child.proven_value == -1:
                score = -1e9 + child.q_value
            else:
                q = child.q_value if child.visit_count > 0 else fpu_value
                u = c_puct * child.prior * sqrt_parent / (1 + child.visit_count)
                score = q + u
            if score > best_score:
                best_score = score
                best_child = child

        assert best_child is not None, "select_child called on node with no children"
        return best_child

    def expand(self, priors: dict[Action, float]) -> None:
        """Populate child nodes with prior probabilities."""
        next_player = self.player.opponent
        for action, p in priors.items():
            self.children[action] = MCTSNode(
                player=next_player,
                parent=self,
                action=action,
                prior=p,
            )
        self.is_expanded = True


class MCTS:
    """PUCT Monte Carlo Tree Search."""

    def __init__(
        self,
        evaluator: Evaluator | None = None,
        config: MCTSConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.evaluator: Evaluator = evaluator or HeuristicEvaluator()
        self.config: MCTSConfig = config or MCTSConfig()
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _propagate_proven(node: MCTSNode) -> None:
        """Propagate exact MCTS-Solver proven win (+1) / loss (-1) bounds up the tree."""
        curr = node
        while curr.parent is not None and curr.proven_value is not None:
            parent = curr.parent
            if parent.proven_value is not None:
                break
            if curr.proven_value == 1:
                # parent.player has a proven winning move -> parent is a proven loss for parent.parent.player
                parent.proven_value = -1
                curr = parent
            elif curr.proven_value == -1:
                # If ALL moves for parent.player are proven losses, parent is a proven win for parent.parent.player
                if parent.is_expanded and parent.children and all(
                    c.proven_value == -1 for c in parent.children.values()
                ):
                    parent.proven_value = 1
                    curr = parent
                else:
                    break
            else:
                break

    @staticmethod
    def _backpropagate(node: MCTSNode, value_for_parent: float) -> None:
        curr: MCTSNode | None = node
        val = value_for_parent
        while curr is not None:
            curr.visit_count += 1
            curr.value_sum += val
            val = -val
            curr = curr.parent

    @staticmethod
    def _apply_virtual_loss(node: MCTSNode, vloss: float) -> None:
        curr: MCTSNode | None = node
        while curr is not None:
            curr.visit_count += 1
            curr.value_sum -= vloss
            curr = curr.parent

    @staticmethod
    def _revert_virtual_loss_and_backprop(
        node: MCTSNode, vloss: float, value_for_parent: float
    ) -> None:
        curr: MCTSNode | None = node
        val = value_for_parent
        while curr is not None:
            curr.value_sum += vloss + val
            val = -val
            curr = curr.parent

    def _add_dirichlet_noise(self, root: MCTSNode) -> None:
        eps = self.config.dirichlet_epsilon
        if eps <= 0.0 or not root.children:
            return
        actions = list(root.children.keys())
        scale = self.config.dirichlet_alpha_scale
        if scale is not None and scale > 0.0:
            alpha = min(1.0, max(0.03, float(scale) / len(actions)))
        else:
            alpha = self.config.dirichlet_alpha
        noise = self._rng.dirichlet([alpha] * len(actions))
        for action, eta in zip(actions, noise):
            child = root.children[action]
            child.prior = (1.0 - eps) * child.raw_prior + eps * float(eta)

    def _restore_raw_priors(self, root: MCTSNode) -> None:
        for child in root.children.values():
            child.prior = child.raw_prior

    def search(
        self,
        state: GameState,
        *,
        root: MCTSNode | None = None,
        num_simulations: int | None = None,
        temperature: float | None = None,
        add_dirichlet_noise: bool = True,
    ) -> tuple[Action, dict[Action, float], MCTSNode]:
        """Run PUCT simulations from ``state`` (optionally reusing an existing ``root`` subtree).

        Returns ``(selected_action, policy_pi, root_node)``.
        """
        if state.is_terminal:
            raise ValueError("Cannot run MCTS on a terminal GameState")

        legal_actions = state.legal_actions()
        sims_target = self.config.num_simulations if num_simulations is None else num_simulations
        temp = self.config.temperature if temperature is None else temperature

        # Short-circuit if only 1 legal action (e.g., ply 0 forced origin or forced PASS)
        if len(legal_actions) == 1:
            only_action = legal_actions[0]
            single_root = MCTSNode(player=state.current_player)
            single_root.expand({only_action: 1.0})
            single_root.children[only_action].visit_count = 1
            single_root.visit_count = 1
            return only_action, {only_action: 1.0}, single_root

        # Reuse subtree if provided and consistent with legal actions
        if root is not None and root.player is state.current_player:
            root.parent = None
            root.action = None
            if not root.is_expanded or set(root.children.keys()) != set(legal_actions):
                root = MCTSNode(player=state.current_player)
                priors, _ = self.evaluator.evaluate(state, legal_actions)
                root.expand(priors)
        else:
            root = MCTSNode(player=state.current_player)
            priors, _ = self.evaluator.evaluate(state, legal_actions)
            root.expand(priors)

        if add_dirichlet_noise:
            self._add_dirichlet_noise(root)
        else:
            self._restore_raw_priors(root)

        # Run additional simulations up to sims_target (always at least 1 if root has 0 visits)
        remaining_sims = max(1 if root.visit_count == 0 else 0, sims_target - root.visit_count)
        batch_sz = max(1, self.config.eval_batch_size)
        has_batch_eval = hasattr(self.evaluator, "evaluate_batch")

        if batch_sz == 1 or not has_batch_eval:
            for _ in range(remaining_sims):
                node = root
                sim_state = state.clone()

                # 1. Selection
                while node.is_expanded and node.children:
                    node = node.select_child(self.config.c_puct, self.config.fpu_reduction)
                    assert node.action is not None
                    sim_state.apply_action(node.action, validate=False)

                # 2. Expansion & Evaluation
                if sim_state.is_terminal:
                    leaf_value = terminal_value(sim_state)
                    if leaf_value != 0.0 and node.proven_value is None:
                        node.proven_value = 1 if (-leaf_value) > 0.0 else -1
                        self._propagate_proven(node)
                else:
                    child_actions = sim_state.legal_actions()
                    child_priors, leaf_value = self.evaluator.evaluate(sim_state, child_actions)
                    node.expand(child_priors)

                # 3. Backpropagation
                self._backpropagate(node, -leaf_value)
                if temp <= 1e-6 and root.proven_value is not None:
                    break
        else:
            vloss = self.config.virtual_loss
            sims_done = 0
            while sims_done < remaining_sims:
                k = min(batch_sz, remaining_sims - sims_done)
                pending_nodes: list[MCTSNode] = []
                pending_states: list[GameState] = []
                pending_actions: list[list[Action]] = []
                # Track duplicate hits to the exact same unexpanded leaf within one micro-batch
                seen_leaf_idx: dict[int, int] = {}
                dup_nodes: list[tuple[MCTSNode, int]] = []

                for _ in range(k):
                    node = root
                    sim_state = state.clone()

                    while node.is_expanded and node.children:
                        node = node.select_child(self.config.c_puct, self.config.fpu_reduction)
                        assert node.action is not None
                        sim_state.apply_action(node.action, validate=False)

                    if sim_state.is_terminal:
                        tv = terminal_value(sim_state)
                        if tv != 0.0 and node.proven_value is None:
                            node.proven_value = 1 if (-tv) > 0.0 else -1
                            self._propagate_proven(node)
                        self._backpropagate(node, -tv)
                        continue

                    # Apply virtual loss along path to encourage diversity within this batch
                    self._apply_virtual_loss(node, vloss)
                    nid = id(node)
                    if nid in seen_leaf_idx:
                        dup_nodes.append((node, seen_leaf_idx[nid]))
                    else:
                        seen_leaf_idx[nid] = len(pending_nodes)
                        pending_nodes.append(node)
                        pending_states.append(sim_state)
                        pending_actions.append(sim_state.legal_actions())

                if pending_nodes:
                    eval_results = self.evaluator.evaluate_batch(pending_states, pending_actions)  # type: ignore[attr-defined]
                    for node, (child_priors, leaf_value) in zip(pending_nodes, eval_results):
                        if not node.is_expanded:
                            node.expand(child_priors)
                        self._revert_virtual_loss_and_backprop(node, vloss, -leaf_value)

                    for dup_node, result_idx in dup_nodes:
                        _, leaf_value = eval_results[result_idx]
                        self._revert_virtual_loss_and_backprop(dup_node, vloss, -leaf_value)

                sims_done += k

        # Build solver-aware visit-count policy distribution pi
        actions = list(root.children.keys())
        visits = np.array([root.children[a].visit_count for a in actions], dtype=np.float64)

        proven_wins = [i for i, a in enumerate(actions) if root.children[a].proven_value == 1]
        if proven_wins:
            eligible = proven_wins
        else:
            non_losing = [i for i, a in enumerate(actions) if root.children[a].proven_value != -1]
            eligible = non_losing if non_losing else list(range(len(actions)))

        masked_visits = np.zeros(len(actions), dtype=np.float64)
        masked_visits[eligible] = visits[eligible]
        eligible_visit_sum = float(masked_visits.sum())
        if eligible_visit_sum > 0.0:
            probs = masked_visits / eligible_visit_sum
        else:
            probs = np.zeros(len(actions), dtype=np.float64)
            probs[eligible] = 1.0 / len(eligible)

        policy_pi = {a: float(p) for a, p in zip(actions, probs)}

        # Select action according to temperature over the same solver-eligible set
        if temp <= 1e-6:
            if proven_wins:
                chosen_idx = int(self._rng.choice(proven_wins))
            else:
                max_v = max(visits[i] for i in eligible)
                best_indices = [i for i in eligible if visits[i] == max_v]
                chosen_idx = int(self._rng.choice(best_indices))
        else:
            scaled = np.zeros(len(actions), dtype=np.float64)
            scaled[eligible] = np.power(visits[eligible], 1.0 / temp)
            scaled_sum = float(scaled.sum())
            if scaled_sum > 0.0:
                sample_probs = scaled / scaled_sum
            else:
                sample_probs = probs
            chosen_idx = int(self._rng.choice(len(actions), p=sample_probs))

        return actions[chosen_idx], policy_pi, root


class MCTSAgent:
    """Agent wrapper around ``MCTS`` implementing the ``Agent`` protocol."""

    def __init__(
        self,
        evaluator: Evaluator | None = None,
        config: MCTSConfig | None = None,
        seed: int | None = None,
        *,
        opening_temperature: float = 0.0,
        opening_temp_plies: int = 0,
    ) -> None:
        self.mcts = MCTS(evaluator=evaluator, config=config, seed=seed)
        self.opening_temperature = max(0.0, float(opening_temperature))
        self.opening_temp_plies = max(0, int(opening_temp_plies))

    def reseed(self, seed: int) -> None:
        self.mcts.reseed(seed)

    def select_action(self, state: GameState) -> Action:
        temp = (
            self.opening_temperature
            if self.opening_temperature > 0.0 and state.ply < self.opening_temp_plies
            else None
        )
        action, _, _ = self.mcts.search(state, temperature=temp)
        return action
