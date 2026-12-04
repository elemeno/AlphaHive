# Monte Carlo Tree Search (`alphahive.mcts`)

AlphaHive uses an AlphaZero-style **PUCT (Predictor + Upper Confidence Bound applied to Trees)** search engine in `src/alphahive/mcts/search.py` paired with pluggable leaf evaluators in `src/alphahive/mcts/evaluator.py`.

---

## 1. Pluggable Evaluators (`mcts/evaluator.py`)

Any leaf evaluator implements the `Evaluator` protocol:

```python
class Evaluator(Protocol):
    def evaluate(
        self, state: GameState, legal_actions: list[Action]
    ) -> tuple[dict[Action, float], float]: ...
```

It returns:
- `priors`: probability distribution over `legal_actions` summing to `1.0`.
- `value`: scalar evaluation in `[-1.0, 1.0]` from `state.current_player`'s perspective.

Three concrete evaluators are provided:

| Evaluator | Location | Priors | Leaf Value | Typical Use |
| :--- | :--- | :--- | :--- | :--- |
| `NeuralEvaluator` | `alphahive.nn.evaluator` | `softmax(HiveGNN.policy_logits)` | `HiveGNN.value` in `[-1, 1]` | Self-play, Arena, AlphaZero play |
| `HeuristicEvaluator` | `alphahive.mcts.evaluator` | 1-ply softmax over `evaluate_heuristic` (`T=0.25`) or uniform | `evaluate_heuristic(state, current_player)` | Fast non-neural MCTS play in CLI/Web UI |
| `UniformRolloutEvaluator` | `alphahive.mcts.evaluator` | Uniform (`1 / N`) | Random rollout up to `max_rollout_plies` (default 30), then `evaluate_heuristic` | Pure-MCTS baseline |

Terminal states bypass the evaluator and use `terminal_value(state)`, returning exact outcomes in `{-1.0, 0.0, +1.0}` from `state.current_player`'s perspective.

---

## 2. Tree Structure & Sign Convention (`mcts/search.py`)

Each `MCTSNode` uses `__slots__` and stores:
- `parent: MCTSNode | None` and `action: Action | None` (the action that led from `parent` to `self`).
- `player: Color` — the player **to move** at this node.
- `prior: float` — active prior probability $P(s, a)$ (may include root Dirichlet noise).
- `raw_prior: float` — original unperturbed prior from the evaluator, preserved so noise can be cleanly removed or re-applied on subtree reuse.
- `visit_count: int` ($N$) and `value_sum: float` ($W$).
- `children: dict[Action, MCTSNode]` and `is_expanded: bool`.
- `proven_value: int | None` — **MCTS-Solver** exact minimax bound from `parent.player`'s perspective (`+1` = proven win, `-1` = proven loss, `None` = unproven).

### Sign Convention
`value_sum` and `q_value = value_sum / visit_count` always store the expected outcome from **`parent.player`'s perspective** (the player who chose `self.action` to reach `self`). That way, when `parent` selects among its children, higher `child.q_value` is always better for `parent.player`.

---

## 3. Search Algorithm

Each call to `MCTS.search(state, root=..., num_simulations=..., temperature=..., add_dirichlet_noise=...)` executes the following stages:

```mermaid
flowchart LR
    R[Root Setup &<br/>Optional Subtree Reuse] --> N[Dirichlet Noise<br/>or Raw Prior Restore]
    N --> S[1. Selection<br/>PUCT + FPU]
    S --> E[2. Expansion &<br/>Leaf Evaluation]
    E --> B[3. Backpropagation<br/>Sign-Flipped Values]
    B -->|Remaining sims > 0| S
    B -->|Done| P[Visit-Count Policy π<br/>& Temp Sampling]
```

### Short-Circuit for Forced Moves
If `len(legal_actions) == 1` (e.g., ply 0 forced origin placement or a forced `PASS`), `search()` skips simulation and immediately returns `(only_action, {only_action: 1.0}, single_root)`.

### Subtree Reuse
When `root` is passed from the previous ply's chosen child:
- `root.parent` and `root.action` are detached (`None`).
- If `root.player == state.current_player`, `root.is_expanded`, and its children match `set(legal_actions)`, the existing visit counts and value sums are retained.
- The search only runs `remaining_sims = max(1 if root.visit_count == 0 else 0, sims_target - root.visit_count)` additional simulations to reach `sims_target`.

### Root Dirichlet Exploration Noise
When `add_dirichlet_noise=True` and `dirichlet_epsilon > 0`:
$$P(s_{\text{root}}, a) = (1 - \varepsilon) \cdot P_{\text{raw}}(s_{\text{root}}, a) + \varepsilon \cdot \eta_a, \quad \eta \sim \text{Dir}(\alpha)$$
Defaults in self-play: $\alpha = 0.3$, $\varepsilon = 0.25$. When `add_dirichlet_noise=False` (e.g., fast playouts, arena, or evaluation), `_restore_raw_priors(root)` resets `child.prior = child.raw_prior`.

### 1. Selection (PUCT + First Play Urgency)
Starting at `root`, the search descends by picking the child maximizing:

$$\text{PUCT}(s, a) = Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{\max(1, N(s))}}{1 + N(s, a)}$$

For **unvisited children** ($N(s, a) = 0$), instead of defaulting $Q = 0.0$ (which can cause excessive exploration in winning positions with high branching factor), AlphaHive uses **First Play Urgency (FPU)**:

$$Q_{\text{unvisited}} = -Q_{\text{parent}} - \text{fpu\_reduction}$$

where `-self.q_value` converts the parent's stored Q-value into `self.player`'s perspective (default `fpu_reduction = 0.1`, `c_puct = 1.5`).

### 2. Expansion & Evaluation
At a leaf node:
- If `sim_state.is_terminal`, `leaf_value = terminal_value(sim_state)`.
- Otherwise, `child_priors, leaf_value = evaluator.evaluate(sim_state, legal_actions)` and `node.expand(child_priors)`.

### 3. Backpropagation & MCTS-Solver
Because `leaf_value` is from `node.player`'s perspective while `node.value_sum` is stored from `node.parent.player`'s perspective, backpropagation initializes `value_for_parent = -leaf_value` and walks up to the root, incrementing `visit_count += 1`, adding `value_for_parent` to `value_sum`, and negating `value_for_parent` at each ply.

When a terminal win or loss is reached (`leaf_value == ±1.0`), **MCTS-Solver** (`_propagate_proven`) also propagates exact minimax bounds up the tree:
- If any child of `parent` has `proven_value == +1`, then `parent` is a proven loss for its own parent (`parent.proven_value = -1`).
- If **all** children of an expanded `parent` have `proven_value == -1`, then `parent` is a proven win for its own parent (`parent.proven_value = +1`).
- During selection (`select_child`), a child with `proven_value == +1` is chosen immediately, while children with `proven_value == -1` are penalized (`-1e9 + q_value`) so search avoids proven-losing lines.
- On greedy searches (`temperature <= 1e-6`), search stops early as soon as a root child is proven winning (`proven_value == +1`) or all root children are proven losing.

### Batched Virtual-Loss Evaluation
When `eval_batch_size > 1` (e.g., paired with the centralized MPS GPU inference server during training), `MCTS.search()` collects up to `eval_batch_size` leaves per pass, temporarily applying `virtual_loss` along each in-flight path to encourage diverse leaf selection, evaluates the batch in one `evaluate_batch()` call, and removes the virtual loss during backpropagation.

### Policy Target $\pi$, Action Selection & Opening Temperature
After simulations finish:
- The policy target $\pi(a) = N(s_{\text{root}}, a) / \sum_b N(s_{\text{root}}, b)$ is computed from raw visit counts.
- Action selection uses `temperature` ($T$):
  - If any root child has `proven_value == +1`, greedy selection picks a proven winning move directly; otherwise, proven-losing children (`proven_value == -1`) are excluded when any non-losing alternative exists.
  - If $T \le 10^{-6}$ (greedy): uniformly breaks ties among actions with the maximum visit count.
  - Otherwise: samples proportionally to $N(s_{\text{root}}, a)^{1/T}$.
- **`MCTSAgent`** also supports optional Q-guarded opening variety (`opening_temperature`, `opening_temp_plies`), which samples among high-visit, high-Q root moves (`visit_count >= 15%` of max visits and `q_value >= best_q - 0.10`) on the first `opening_temp_plies` plies before switching to greedy selection.

---

## 4. Configuration (`MCTSConfig`)

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `num_simulations` | `100` | Target root visit count per search |
| `c_puct` | `1.5` | Exploration constant in PUCT |
| `fpu_reduction` | `0.1` | Penalty subtracted from parent Q for unvisited children |
| `dirichlet_alpha` | `0.3` | Dirichlet concentration parameter at root |
| `dirichlet_epsilon` | `0.0` | Mixing weight for root noise (`0.25` in self-play) |
| `temperature` | `0.0` | Sampling temperature (`0.0` = greedy argmax) |
| `eval_batch_size` | `1` | Virtual-loss leaf batch size per neural inference call |
| `virtual_loss` | `1.0` | Temporary penalty applied to in-flight nodes during batched search |
