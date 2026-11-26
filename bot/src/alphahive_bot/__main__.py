"""Allow running the bot via `python -m alphahive_bot`."""

from __future__ import annotations

from alphahive_bot.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
