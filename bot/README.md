# AlphaHive Bot for hivegame.com

Standalone WebSocket bot that plays games on [hivegame.com](https://hivegame.com) using a trained AlphaHive `.pt` model checkpoint.

It lives in `bot/` and stays isolated from `alphahive.training`, `alphahive.engine`, and `alphahive.web`, using only `alphahive.core`, `alphahive.mcts`, `alphahive.nn`, `torch`, and `websockets`.

## Setup

### 1. Create `.env` with your bot account credentials

Your hivegame.com account must be flagged as a bot account. Copy `bot/.env.example` to `bot/.env` (or `.env` in the repository root):

```bash
cp bot/.env.example bot/.env
```

Edit `bot/.env`:

```dotenv
HIVEGAME_EMAIL=bot@example.com
HIVEGAME_PASSWORD=your-password-here
# Optional:
# HIVEGAME_HOST=hivegame.com
```

### 2. Install dependencies

From the repository root (assuming `uv` is installed):

```bash
uv sync
```

## Running the Bot

Run via `uv run` with `--model` pointing to your `.pt` checkpoint:

```bash
PYTHONPATH=bot/src:src uv run python -m alphahive_bot --model path/to/checkpoint.pt
```

Or if `alphahive-bot` is installed in the environment:

```bash
alphahive-bot --model path/to/checkpoint.pt
```

### Example Commands

#### Direct challenges only (default)
Accepts direct challenges from anyone (Base or MLP, rated or unrated), up to 2 concurrent games:

```bash
PYTHONPATH=bot/src:src uv run python -m alphahive_bot \
  --model checkpoints/best.pt \
  --sims 150 \
  --device auto
```

Restrict direct challenges to specific usernames:

```bash
PYTHONPATH=bot/src:src uv run python -m alphahive_bot \
  --model checkpoints/best.pt \
  --allow-users alice,bob
```

#### Public lobby + auto-posted open challenge
Accept public challenges and automatically post a 5+3 open challenge when idle (and delete it cleanly on `Ctrl-C` / `SIGTERM`):

```bash
PYTHONPATH=bot/src:src uv run python -m alphahive_bot \
  --model checkpoints/best.pt \
  --accept-public \
  --post-challenge \
  --challenge-game-type MLP \
  --challenge-rated \
  --challenge-time-mode RealTime \
  --challenge-time-base 300 \
  --challenge-time-increment 3 \
  --max-concurrent-games 2
```

#### Base-only vs MLP-only
hivegame.com requires rated games to be `MLP` (and not `Untimed`). For a Base-trained checkpoint, restrict to `Base` and unrated games:

```bash
PYTHONPATH=bot/src:src uv run python -m alphahive_bot \
  --model checkpoints/base_model.pt \
  --game-types Base \
  --unrated-only \
  --post-challenge \
  --challenge-game-type Base \
  --challenge-time-base 300 \
  --challenge-time-increment 5
```

For an MLP-trained checkpoint playing rated MLP games only:

```bash
PYTHONPATH=bot/src:src uv run python -m alphahive_bot \
  --model checkpoints/mlp_model.pt \
  --game-types MLP \
  --rated-only \
  --sims 200 \
  --min-sims 40 \
  --max-sims 400
```

## Search & Engine Features

- **Hybrid MCTS-Solver + Selective Top-K Alpha-Beta Verification** (enabled by default; pass `--no-ab-verify` to disable):
  - **MCTS-Solver**: Exact terminal wins/losses are backpropagated through the MCTS tree (`proven_value ∈ {+1, -1}`), allowing immediate selection of forced mates, avoidance of forced losses, and early stopping once the root is proven.
  - **2-Ply Refutation Veto**: On non-opening turns (`ply >= 4`), a time-capped selective 2-ply Alpha-Beta check verifies the top 5 MCTS candidates against critical opponent replies (including Queen climbs, Pillbug warps, and top policy moves). It acts as a strict refutation veto — only overriding MCTS's top choice when the 2-ply minimax drops sharply (`>= 0.25`) below MCTS's own Q-value and a safer alternative avoids the refutation without sacrificing deep MCTS evaluation.
- **Q-Guarded Opening Variety**: On the first `--opening-temp-plies` plies (default `4`), the bot samples moves with temperature `--opening-temp` (default `0.45`; set `0.0` for deterministic argmax) restricted to high-visit, high-Q candidates (`visit_count >= 15%` of max visits and `q_value >= best_q - 0.10`), avoiding repeated deterministic lines without blundering openings.
- **Dynamic Clock Management**: Scales simulation budgets between `--min-sims` (default `25`) and `--max-sims` (default `4000`) within `--max-move-time` (default `20.0s`) for RealTime games. Pass `--no-clock-management` to always run fixed `--sims`.
- **Game Logging**: Finished games and per-turn MCTS evaluations are appended to `--game-log` (default `online_games.jsonl`), which can also be fed back into training via `--seed-from-games`.

## Running Tests

From the repository root:

```bash
uv run pytest bot/tests/
```
