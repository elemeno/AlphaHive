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

## Running Tests

From the repository root:

```bash
uv run pytest bot/tests/
```
