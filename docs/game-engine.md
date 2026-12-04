# Game Engine & Rules (`alphahive.core` & `alphahive.engine`)

The core engine implements the complete rules of **Hive** — both Base and the **MLP** expansions (**Mosquito**, **Ladybug**, and **Pillbug**, including Pillbug special warp and stun rules) — on top of a sparse, coordinate-backed directional hex graph.

---

## 1. Coordinates, Directions, and Types (`core/types.py`)

### Axial Hex Coordinates
Board positions use pointy-top axial coordinates `Coord = tuple[int, int]` representing `(q, r)`, with `ORIGIN = (0, 0)`.

Six directions are defined in `Direction(IntEnum)` ordered **counter-clockwise**:

| Enum | Value | Delta `(dq, dr)` | Opposite `(d + 3) % 6` | Right Gate `(d - 1) % 6` | Left Gate `(d + 1) % 6` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `E` | `0` | `(1, 0)` | `W` (`3`) | `SE` (`5`) | `NE` (`1`) |
| `NE` | `1` | `(1, -1)` | `SW` (`4`) | `E` (`0`) | `NW` (`2`) |
| `NW` | `2` | `(0, -1)` | `SE` (`5`) | `NE` (`1`) | `W` (`3`) |
| `W` | `3` | `(-1, 0)` | `E` (`0`) | `NW` (`2`) | `SW` (`4`) |
| `SW` | `4` | `(-1, 1)` | `NE` (`1`) | `W` (`3`) | `SE` (`5`) |
| `SE` | `5` | `(0, 1)` | `NW` (`2`) | `SW` (`4`) | `E` (`0`) |

Counter-clockwise ordering guarantees that for any move from hex $u$ in direction $d$:
- `d.opposite` is `(d + 3) % 6`.
- The two flanking hexes forming the sliding gate are `d.right_gate` (`(d - 1) % 6`) and `d.left_gate` (`(d + 1) % 6`).

### Pieces and Hands
Each player starts with 11 base tiles (`BASE_HAND_COUNTS`):
- **Queen Bee (`Q`, 0)**: 1
- **Spider (`S`, 1)**: 2
- **Beetle (`B`, 2)**: 2
- **Grasshopper (`G`, 3)**: 3
- **Soldier Ant (`A`, 4)**: 3

Optional expansion tiles (1 each per player when enabled via `GameConfig` / `--expansions m|ml|mlp`):
- **Mosquito (`M`, 5)**: 1
- **Ladybug (`L`, 6)**: 1
- **Pillbug (`P`, 7)**: 1

Each placed tile is represented by an immutable `Piece(color, piece_type, piece_number)` with a UHP-style label (e.g., `wQ`, `bA1`, `wB2`, `wM`, `bL`, `wP`).

### Actions and Configuration
- `Action` represents one of three `ActionType`s: `PLACE(piece_type, target)`, `MOVE(source, target)`, or `PASS`.
- `GameConfig` configures rule variants:
  - `tournament_rule_no_first_turn_queen`: if `True`, neither player may place their Queen on their first turn (`ply < 2`).
  - `max_plies`: optional turn limit after which the game ends in a `DRAW`.

---

## 2. Hybrid Directional Hex Graph (`core/graph.py`)

`HiveGraph` combines a coordinate hash map (`nodes: dict[Coord, HexNode]`) with direct 6-way neighbor pointers on each `HexNode`.

### `HexNode`
Each node uses `__slots__` for low memory overhead and stores:
- `coord: Coord` — canonical `(q, r)` position.
- `stack: list[Piece]` — vertical stack of tiles ordered bottom-to-top (height > 1 occurs when Beetles climb onto other tiles).
- `neighbors: list[HexNode | None]` — fixed 6-element list indexed by `Direction`.
- `is_pinned: bool` — cached articulation-point flag updated by Tarjan's algorithm.

### The 1-Ring Boundary Invariant
`HiveGraph` strictly maintains two invariants on every `push_piece` and `pop_piece` call:
1. **Occupied completeness**: Every occupied `HexNode` has all 6 of its adjacent hexes instantiated in `nodes` and bi-directionally linked.
2. **Minimal boundary**: Every empty `HexNode` in `nodes` is adjacent to at least one occupied node — except on an empty board, where only `ORIGIN = (0, 0)` exists in `boundary_coords`.

```mermaid
graph LR
    O1["Occupied (0,0)<br/>[wQ]"] --- O2["Occupied (1,0)<br/>[bA1]"]
    O1 --- B1["Boundary (0,-1)<br/>empty"]
    O1 --- B2["Boundary (-1,0)<br/>empty"]
    O2 --- B3["Boundary (2,0)<br/>empty"]
    O2 --- B4["Boundary (1,-1)<br/>empty"]
```

When a piece is popped and its node becomes empty, `pop_piece` checks the vacated node and its 6 neighbors, pruning and unlinking any empty node that no longer has an occupied neighbor. `verify_invariants()` can be called during testing to assert complete structural integrity.

---

## 3. Topological Analysis (`core/topology.py`)

### One Hive Rule (Tarjan's Algorithm)
A single-height tile cannot move if lifting it would split the hive into two disconnected components. `compute_articulation_points(graph)` finds all cut-vertices of the occupied subgraph in $O(V + E)$ time using an **iterative** Tarjan DFS (avoiding Python recursion limits on long chains):
- If `len(graph.occupied_coords) <= 2`, no hex is pinned.
- Otherwise, `disc[u]`, `low[u]`, and `parent[u]` are tracked iteratively; a non-root node $p$ is a cut-vertex if any DFS child $u$ has `low[u] >= disc[p]`, and the root is a cut-vertex if it has more than one DFS child.
- Results are written directly to `node.is_pinned` and returned as a `set[Coord]`.
- **Stacked tiles (`node.height >= 2`)**: A Beetle on top of a stack is never pinned by the One Hive Rule because lifting it leaves the tile(s) beneath intact.

### 2D Ground Slide & Freedom to Move (`can_ground_slide`)
A ground-level piece sliding 1 step from `src` in `direction` (with `ignored_coord` set to the moving piece's origin hex, conceptually lifted off the board) is legal if and only if:
1. The destination node `dst` exists and is empty (excluding `ignored_coord`).
2. **XOR Gate Condition**: Exactly one of the two flanking gate hexes (`right_gate`, `left_gate`) is occupied:
   - **Both occupied** $\rightarrow$ physically blocked by a gate (*Freedom to Move* rule).
   - **Neither occupied** $\rightarrow$ loses physical contact with the hive mid-slide (*Constant Contact* rule).

### 3D Beetle Step (`can_beetle_step`)
Implements the official 3D Hive gate rule for Beetles climbing up, across, or down stacks:
- Let $h_{\text{src}} = \text{src.height} - 1$ (height remaining under the Beetle after lifting it).
- Let $h_{\text{dst}} = \text{dst.height}$ (height at destination before landing).
- Let $h_{\text{right}}, h_{\text{left}}$ be the heights of the two flanking gate hexes.
- **Loses contact on ground**: Illegal if $h_{\text{src}} = h_{\text{dst}} = h_{\text{right}} = h_{\text{left}} = 0$.
- **Blocked by 3D gate**: Illegal if $\min(h_{\text{right}}, h_{\text{left}}) > \max(h_{\text{src}}, h_{\text{dst}})$.

---

## 4. Piece Movement Generation (`core/moves.py`)

`generate_movement_actions(graph, player)` first runs `compute_articulation_points(graph)`, then inspects every occupied hex whose `top_color` belongs to `player`. If `node.height == 1 and node.is_pinned`, the piece has no legal moves. Otherwise, targets are generated by piece type:

| Piece | Movement Algorithm |
| :--- | :--- |
| **Queen Bee** | Checks `can_ground_slide` in all 6 directions (1 step). |
| **Beetle** | Checks `can_beetle_step` in all 6 directions (1 step on ground or onto/across/off stacks). |
| **Grasshopper** | For each of the 6 directions, requires an occupied immediate neighbor, then steps straight until reaching the first empty boundary hex. |
| **Spider** | Depth-3 search using `can_ground_slide` without revisiting `origin`, `n1`, or `n2`; returns deduplicated sorted targets. |
| **Soldier Ant** | Breadth-First Search (BFS) over `can_ground_slide` around the hive perimeter (ignoring `origin`); returns all reachable empty hexes. |
| **Mosquito** | When stacked (`height >= 2`), moves as a Beetle; on ground, copies the union of movement capabilities of all adjacent top pieces (including Pillbug special warp when adjacent to an un-stunned Pillbug, but cannot copy another Mosquito). |
| **Ladybug** | Exactly 3 steps: 2 steps moving on top of occupied hexes (`can_beetle_step` onto occupied) followed by 1 step climbing down onto an empty boundary hex (`can_beetle_step` onto empty). |
| **Pillbug** | Moves 1 step via `can_ground_slide` AND can use its special ability (when un-stunned on ground) to lift an adjacent unstacked, unpinned, un-stunned piece (friendly or opponent) over itself and drop it onto an adjacent empty hex (subject to 3D gate checks). Any piece moved or warped by a Pillbug is **stunned** for the immediately following ply (cannot move or use a special ability on the next turn). |

---

## 5. Game State & Rules (`core/state.py`)

`GameState` manages turns, hands, Queen tracking, repetition detection, and move legality:

- **Turn order**: White moves on even plies (`ply % 2 == 0`), Black on odd plies.
- **Placement legality (`legal_placement_coords`)**:
  - `ply == 0`: Only `ORIGIN = (0, 0)`.
  - `ply == 1`: Any of the 6 boundary hexes adjacent to White's first tile.
  - `ply >= 2`: Any boundary hex touching at least one friendly top-piece and **zero** opponent top-pieces (a Beetle covering an opponent's piece makes that hex friendly for placement).
- **Turn-4 Queen Rule (`must_place_queen`)**: On a player's 4th turn (`ply == 6` for White, `ply == 7` for Black), if their Queen has not yet been placed, they **must** place the Queen. No piece may move until that player's Queen is on the board.
- **Forced Pass**: If a non-terminal state has neither legal placements nor legal movements, `legal_actions()` returns `[Action.pass_turn()]`.
- **Terminal Conditions (`result()`)**:
  1. Both Queens surrounded on all 6 sides $\rightarrow$ `DRAW`.
  2. Black Queen surrounded $\rightarrow$ `WHITE_WINS`; White Queen surrounded $\rightarrow$ `BLACK_WINS`.
  3. `consecutive_passes >= 2` $\rightarrow$ `DRAW`.
  4. **3-fold repetition**: `position_counts[zobrist_hash] >= 3` $\rightarrow$ `DRAW`.
  5. `max_plies` reached (if configured) $\rightarrow$ `DRAW`.

---

## 6. Translation-Invariant Zobrist Hashing (`core/zobrist.py`)

Because Hive has no fixed board edges, shifting the entire hive by `(dq, dr)` yields an identical game state. `compute_zobrist_hash(state)` produces a deterministic 64-bit hash that is **invariant to board translation** and **indifferent to piece numbering** (e.g., `wA1` vs. `wA2`):

1. Anchor all occupied coordinates relative to `(min_q, min_r) = min(graph.occupied_coords)`.
2. For each tile at relative `(dq, dr)` and stack `level`, pack `(dq + 256, dr + 256, level, color, piece_type)` into a bitfield and mix it with `SplitMix64` (cached via `@lru_cache(maxsize=65536)`).
3. XOR all tile keys together.
4. XOR `_SIDE_TO_MOVE_BLACK_KEY` if Black is to move, and XOR a Turn-4 forced-Queen key if `must_place_queen(current_player)` is `True`.

---

## 7. Baseline Agents, Playouts & ASCII Renderer

- **`engine/agents.py`**:
  - `Agent` protocol: `select_action(state: GameState) -> Action`.
  - `evaluate_heuristic(state, perspective) -> float` in `[-1, 1]`: combines quadratic Queen surround pressure `(opp_q_surr^2 - my_q_surr^2) * 0.12`, a `±0.35` bonus for a Beetle on top of the opponent's Queen, and `(my_free - opp_free) * 0.05` for unpinned piece mobility, squashed through `math.tanh`.
  - `RandomAgent`: uniform random legal action selector.
  - `HeuristicAgent`: 1-ply greedy lookahead maximizing `evaluate_heuristic` with optional `epsilon` exploration.
- **`engine/playout.py`**: `play_game()` and `run_match()` (with automatic color swapping) return `GameRecord` and `MatchStats` (win/loss/draw counts, average plies, games/s, plies/s).
- **`core/render.py`**: `render_graph()` and `render_state()` print a staggered pointy-top ASCII hex board (`x = 2*q + r`) showing stacks (`bB1^2`), highlighted legal placements (`*`), and boundary nodes (`.`).
