from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path | None = None) -> Path:
    """Load project .env values without overriding variables already in the process."""
    env_path = path or (PROJECT_ROOT / ".env")
    load_dotenv(env_path, override=False)
    return env_path
