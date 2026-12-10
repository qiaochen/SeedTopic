"""Load local .env (gitignored) and resolve SeedTopic paths without hardcoding HPC directories."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_local_env(env_path: Path | None = None) -> None:
    """Populate os.environ from repo-root .env if present (never overrides existing env vars)."""
    p = env_path or (REPO_ROOT / ".env")
    if not p.is_file():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


load_local_env()


def get_path(var_name: str, default: str | Path = "") -> str:
    """Return environment-configured path (loaded from .env if present) or fallback default."""
    load_local_env()
    return os.environ.get(var_name, str(default))
