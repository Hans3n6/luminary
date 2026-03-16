"""Configuration loading for Luminary.

Loads settings from config/default.yaml, validates with Pydantic,
and resolves environment variables via python-dotenv.
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_project_root() -> Path:
    """Walk up from this file until we find the directory containing pyproject.toml."""
    current = Path(__file__).resolve().parent
    while current != current.parent:
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    raise FileNotFoundError(
        "Could not locate project root (no pyproject.toml found in parent directories)"
    )


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ProjectConfig(BaseModel):
    name: str
    category: str = ""


class BrandConfig(BaseModel):
    name: str
    domain: str = ""


class EngineConfig(BaseModel):
    enabled: bool = True
    model: str
    api_key_env: str

    def resolve_api_key(self) -> str | None:
        """Return the actual API key from the environment, or None if unset."""
        return os.environ.get(self.api_key_env)


class EnginesConfig(BaseModel):
    chatgpt: EngineConfig
    perplexity: EngineConfig
    claude: EngineConfig


class SamplingConfig(BaseModel):
    samples_per_query: int = 3
    spread_across_hours: int = 24


class AnalysisConfig(BaseModel):
    model: str = "claude-haiku-4-5"
    api_key_env: str = "ANTHROPIC_API_KEY"

    def resolve_api_key(self) -> str | None:
        """Return the actual API key from the environment, or None if unset."""
        return os.environ.get(self.api_key_env)


class StorageConfig(BaseModel):
    database_url_env: str = "DATABASE_URL"
    object_store: Literal["local", "s3"] = "local"
    local_path: str = "./data/responses"

    def resolve_database_url(self) -> str | None:
        """Return the actual database URL from the environment, or None if unset."""
        return os.environ.get(self.database_url_env)


class BudgetConfig(BaseModel):
    monthly_cap_usd: float = 20.0
    warn_at_percent: int = 80


class LuminaryConfig(BaseModel):
    """Top-level validated configuration for Luminary."""

    project: ProjectConfig
    brand: BrandConfig
    engines: EnginesConfig
    sampling: SamplingConfig = SamplingConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    storage: StorageConfig = StorageConfig()
    budget: BudgetConfig = BudgetConfig()


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_config(
    config_path: Path | str | None = None,
    *,
    dotenv_path: Path | str | None = None,
) -> LuminaryConfig:
    """Load and validate the Luminary configuration.

    1. Loads environment variables from a .env file (project root by default).
    2. Reads the YAML config file (config/default.yaml by default).
    3. Validates everything through Pydantic and returns a LuminaryConfig.

    Parameters
    ----------
    config_path:
        Explicit path to a YAML config file.  Defaults to
        ``<project_root>/config/default.yaml``.
    dotenv_path:
        Explicit path to a ``.env`` file.  Defaults to
        ``<project_root>/.env`` (silently ignored if missing).
    """
    root = get_project_root()

    # --- env vars --------------------------------------------------------
    env_file = Path(dotenv_path) if dotenv_path else root / ".env"
    load_dotenv(env_file, override=True)

    # --- YAML ------------------------------------------------------------
    yaml_file = Path(config_path) if config_path else root / "config" / "default.yaml"
    if not yaml_file.exists():
        raise FileNotFoundError(f"Config file not found: {yaml_file}")

    with open(yaml_file, "r") as fh:
        raw: dict = yaml.safe_load(fh)

    return LuminaryConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_config() -> LuminaryConfig:
    """Return a cached, validated config (convenience singleton)."""
    return load_config()
