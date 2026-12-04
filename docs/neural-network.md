# Neural Network & Graph Features (`alphahive.nn`)

Because a Hive board grows and shifts arbitrarily across an unbounded hex plane, AlphaHive represents each game state as a **directional graph** and evaluates it with **`HiveGNN`**, a pure-PyTorch Directional Message-Passing Graph Neural Network (MPNN) with optional **Hex Graph Transformer** multi-head self-attention.

---

## 1. Graph Feature Encoding (`nn/features.py`)

`encode_state(state)` converts a `GameState` into an `EncodedGraph` strictly from **`state.current_player`'s perspective** ("me" vs. "opp"). First, `compute_articulation_points(state.graph)` is run to populate pinning flags. Nodes are ordered by `sorted(graph.nodes.keys())`, and every directed edge `(src, dst, edge_dir)` between adjacent instantiated nodes is recorded (`edge_dir` in `0..5`).

### Node Features (`NODE_FEAT_DIM = 22`)
Each `HexNode` (both occupied hexes and empty 1-ring boundary hexes) gets a 22-dimensional `float32` vector:

| Index | Feature | Encoding / Normalization |
| :---: | :--- | :--- |
| `0` | `is_occupied` | `1.0` if stack is non-empty, else `0.0` |
| `1` | `is_empty_boundary` | `1.0` if empty 1-ring boundary node, else `0.0` |
| `2` | `is_pinned` | `1.0` if `height == 1 and node.is_pinned` (One Hive cut-vertex), else `0.0` |
| `3` | `stack_height` | `min(height, 5) / 5.0` |
| `4` | `top_is_me` | `1.0` if top piece belongs to `current_player` |
| `5` | `top_is_opp` | `1.0` if top piece belongs to opponent |
| `6..13` | `top_piece_type` | One-hot over `PieceType (0..7)` (5 base + Mosquito, Ladybug, Pillbug) |
| `14` | `contains_my_queen` | `1.0` if `current_player`'s Queen is anywhere in the stack (even buried) |
| `15` | `contains_opp_queen` | `1.0` if opponent's Queen is anywhere in the stack |
| `16` | `my_buried_count` | `min(count, 4) / 4.0` (own pieces strictly beneath the top piece) |
| `17` | `opp_buried_count` | `min(count, 4) / 4.0` (opponent pieces strictly beneath the top piece) |
| `18` | `occupied_neighbors` | `(number of occupied neighbors) / 6.0` |
| `19` | `adj_to_my_queen` | `1.0` if this hex is adjacent to `current_player`'s Queen |
| `20` | `adj_to_opp_queen` | `1.0` if this hex is adjacent to opponent's Queen |
| `21` | `is_stunned` | `1.0` if this hex holds the piece moved/warped on the previous ply (Pillbug stun rule), else `0.0` |

### Global Features (`GLOBAL_FEAT_DIM = 22`)
Each graph also carries a 22-dimensional global state vector:

| Index | Feature | Encoding / Normalization |
| :---: | :--- | :--- |
| `0..7` | `my_hand_counts` | Remaining count in `current_player`'s hand per `PieceType (0..7)`, divided by `3.0` |
| `8..15` | `opp_hand_counts` | Remaining count in opponent's hand per `PieceType (0..7)`, divided by `3.0` |
| `16` | `my_queen_placed` | `1.0` if `current_player`'s Queen is on the board |
| `17` | `opp_queen_placed` | `1.0` if opponent's Queen is on the board |
| `18` | `must_place_queen` | `1.0` if Turn-4 forced-Queen rule is active for `current_player` |
| `19` | `ply_progress` | `min(state.ply, 100) / 100.0` |
| `20` | `my_queen_surrounded` | `(occupied neighbors of my Queen) / 6.0` (or `0.0` if not placed) |
| `21` | `opp_queen_surrounded` | `(occupied neighbors of opponent's Queen) / 6.0` (or `0.0` if not placed) |

### Action Encoding & Disjoint-Union Batching
- `encode_actions(encoded_graph, actions)` maps each legal action into parallel `int64` arrays:
  - `action_kind`: `0 = PLACE`, `1 = MOVE`, `2 = PASS`
  - `piece_type`: `0..7` for `PLACE`, `0` otherwise
  - `src_node`: node index for `MOVE`, `0` otherwise
  - `dst_node`: target node index for `PLACE` / `MOVE`, `0` otherwise
- `collate_graph_batch(graphs, actions_list)` packs $B$ variable-size graphs into a single **`GraphBatch`** by concatenating node/edge/action tensors, offsetting `edge_src`, `edge_dst`, `action_src_node`, and `action_dst_node` by cumulative node counts, and tracking graph membership via `node_batch` and `action_batch`.

---

## 2. `HiveGNN` / Hex Graph Transformer Architecture (`nn/model.py`)

Default hyperparameters (`GNNConfig`):
- `hidden_dim: int = 96`
- `num_layers: int = 4`
- `dropout: float = 0.0`
- `use_global_attention: bool = False` — enables full-board `PerGraphMultiHeadAttention` in every layer (turning `HiveGNN` into a **Hex Graph Transformer**).
- `num_heads: int = 4` — number of attention heads when `use_global_attention=True` (`hidden_dim` must be divisible by `num_heads`).

```mermaid
flowchart TD
    NF["Node Features (N, 22)"] --> NE["node_encoder<br/>Linear → LayerNorm → SiLU"]
    GF["Global Features (B, 22)"] --> GE["global_encoder<br/>Linear → LayerNorm → SiLU"]
    NE --> L["num_layers × DirectionalMPNNLayer<br/>Gated directional edges +<br/>Residual node update +<br/>Optional PerGraphMultiHeadAttention +<br/>Residual global update"]
    GE --> L
    L --> H["Final Node Embeddings h (N, d)"]
    L --> G["Final Global Embedding g (B, d)"]
    H --> POOL["Per-Graph Mean Pool g_pool (B, d)"]
    G --> VH["value_head: [g, g_pool] → tanh → [-1, 1]"]
    POOL --> VH
    H --> PH["place_head: [h_dst, g] → 8 logits (gather piece_type)"]
    G --> PH
    H --> MH["move_head: [h_src, h_dst, h_dst - h_src, g] → 1 logit"]
    G --> MH
    G --> PASS["pass_head: [g] → 1 logit"]
```

### Input Encoders
- `node_encoder`: `Linear(22, d) -> LayerNorm(d) -> SiLU()`
- `global_encoder`: `Linear(22, d) -> LayerNorm(d) -> SiLU()`

### `DirectionalMPNNLayer`
Each of the `num_layers` blocks updates both node embeddings $h$ and global embeddings $g$:

1. **Directional Gated Messages**:
   - Direction embedding: $e_d = \text{Embedding}(6, d)(\text{edge\_dir})$.
   - Edge input: $c_{u \to v} = [h_u \,\|\, h_v \,\|\, e_d] \in \mathbb{R}^{3d}$.
   - Gated message: $m_{u \to v} = \text{msg\_net}(c_{u \to v}) \odot \sigma(\text{gate\_net}(c_{u \to v}))$.
   - Degree-normalized scatter aggregation onto destination nodes using pure-PyTorch `Tensor.index_add_` (fully compatible with Apple Silicon MPS).
2. **Residual Node Update** (conditioned on global context $g_{\text{batch}(v)}$):
   $$h^{(1)}_v = \text{LayerNorm}\!\left(h_v + \text{node\_update}([h_v \,\|\, \text{agg}_v \,\|\, g_{\text{batch}(v)}])\right)$$
3. **Optional Full-Board Self-Attention (`PerGraphMultiHeadAttention`)**:
   When `use_global_attention=True`, every hex tile attends directly to all other tiles within its own graph via fused `F.scaled_dot_product_attention`, giving instant full-board visibility across the hive (critical for Soldier Ant pins, long Grasshopper rays, and Queen surround races):
   $$h'_v = \text{LayerNorm}\!\left(h^{(1)}_v + \text{PerGraphMHA}(h^{(1)}, \text{node\_batch}, B)_v\right)$$
   - **Single-graph fast path (`batch_size == 1`)**: used on the MCTS inference hot path with zero padding overhead.
   - **Batched path (`batch_size > 1`)**: packs each graph into a `(B, max_n, d)` padded tensor in $O(\text{total\_N})$ using `torch.bincount` and `torch.cumsum` offsets, applies a broadcastable boolean key-padding mask `(B, 1, 1, max_n)` so graphs never attend across batch boundaries, and unpacks back to flat node order.
4. **Residual Global Update**:
   - Mean-pool $h'$ per graph via `index_add_` into $g_{\text{pool}}$.
   $$g' = \text{LayerNorm}\!\left(g + \text{global\_update}([g \,\|\, g_{\text{pool}}])\right)$$

### Value Head & Graph-Native Policy Heads
- **Value Head**: `tanh(Linear(2d -> d -> 1)([g, g_pool]))`, outputting a scalar in `[-1.0, 1.0]`.
- **Place Head**: `Linear(2d -> d -> 8)([h[dst], g])`, gathering the logit at `piece_type`.
- **Move Head**: `Linear(4d -> d -> 1)([h[src], h[dst], h[dst] - h[src], g])`, capturing both source/destination context and their embedding difference.
- **Pass Head**: `Linear(d -> d//2 -> 1)(g)`.
- All legal action logits across the batch are placed into `flat_logits` and split by `batch.action_counts` into `list[torch.Tensor]`, one variable-length logit vector per graph.

---

## 3. 12-Fold Dihedral ($D_6$) Symmetry Augmentation (`nn/symmetry.py`)

A hexagonal board has 12 isometric symmetries: **6 rotations** ($0^\circ, 60^\circ, \dots, 300^\circ$) $\times$ **2 reflections**.

Because all 22 node features, all 22 global features, and all graph-indexed action tuples `(src_node, dst_node, piece_type)` are completely invariant under rotation and reflection, applying any symmetry $s \in \{0, \dots, 11\}$ to an `EncodedGraph` reduces to a single **$O(E)$ lookup-table permutation of `edge_dir`**:
- **Rotations** ($k \in 0..5$): $d \mapsto (d + k) \bmod 6$
- **Reflections** ($k \in 0..5$): $d \mapsto (k - d) \bmod 6$

`apply_symmetry_to_graph(graph, sym_id)` creates a lightweight view sharing `node_features`, `edge_src`, `edge_dst`, and `global_features` with zero memory copy on those arrays. During training, each sampled `TrainingSample` is augmented on-the-fly with `random_symmetry_id()`, giving a 12× effective data multiplier at virtually zero compute cost.

---

## 4. Inference & Device Selection (`nn/evaluator.py`)

- `get_best_device(prefer_mps=True)` selects `torch.device("mps")` on Apple Silicon when available, falling back to `torch.device("cpu")`.
- `NeuralEvaluator` wraps a `HiveGNN` in `eval()` mode under `@torch.inference_mode()`. For a single MCTS leaf, it encodes the state and legal actions, collates a batch of size 1, runs `model(batch)`, applies `softmax` to the policy logits, and returns `(priors, value)`.
