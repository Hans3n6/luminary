"""Abstract engine interface and shared response model for Luminary."""

from __future__ import annotations

import os
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared response model
# ---------------------------------------------------------------------------

class EngineResponse(BaseModel):
    """Standardised wrapper around a single AI-engine response."""

    engine: str
    model_version: str
    raw_response: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    query_id: str
    sample_number: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_api_key(env_var: str) -> str:
    """Return the value of *env_var* or raise if it is not set.

    Ensures .env is loaded (with override) before reading.

    Parameters
    ----------
    env_var:
        Name of the environment variable that holds the API key.

    Raises
    ------
    ValueError
        If the environment variable is empty or missing.
    """
    # Trigger dotenv loading so .env values take precedence
    from luminary.config import load_config
    load_config()

    key = os.environ.get(env_var)
    if not key:
        raise ValueError(
            f"API key not found: environment variable '{env_var}' is not set. "
            "Check your .env file or shell environment."
        )
    return key


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class BaseEngine(ABC):
    """Contract that every Luminary engine adapter must fulfil."""

    def __init__(self, config: dict) -> None:
        """Initialise the engine with its section of the Luminary config.

        Parameters
        ----------
        config:
            A dict with at least ``api_key_env`` (str) and ``model`` (str).
        """
        self.config = config
        self.api_key: str = resolve_api_key(config["api_key_env"])
        self.model: str = config.get("model", self._default_model())

    # -- abstract members ---------------------------------------------------

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Human-readable identifier for this engine (e.g. ``'chatgpt'``)."""

    @abstractmethod
    async def query(
        self,
        prompt: str,
        query_id: str,
        sample_number: int,
    ) -> EngineResponse:
        """Send *prompt* to the engine and return a standardised response."""

    # -- optional override --------------------------------------------------

    @classmethod
    def _default_model(cls) -> str:  # noqa: D401
        """Fallback model name when config omits one.  Override per subclass."""
        raise NotImplementedError("Subclass must set a default model")
