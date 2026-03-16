"""Perplexity AI engine adapter for Luminary.

Perplexity exposes an OpenAI-compatible chat completions endpoint, so we use
``httpx.AsyncClient`` directly rather than pulling in the ``openai`` SDK a
second time.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from luminary.engines.base import BaseEngine, EngineResponse

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "sonar"
_API_URL = "https://api.perplexity.ai/chat/completions"
_TIMEOUT_SECONDS = 60


class PerplexityEngine(BaseEngine):
    """Queries the Perplexity AI API (OpenAI-compatible endpoint)."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(_TIMEOUT_SECONDS),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

    # -- BaseEngine interface -----------------------------------------------

    @property
    def engine_name(self) -> str:
        return "perplexity"

    @classmethod
    def _default_model(cls) -> str:
        return _DEFAULT_MODEL

    async def query(
        self,
        prompt: str,
        query_id: str,
        sample_number: int,
    ) -> EngineResponse:
        """Send *prompt* to Perplexity and return an :class:`EngineResponse`."""
        logger.debug(
            "Perplexity query  query_id=%s  sample=%d  model=%s",
            query_id,
            sample_number,
            self.model,
        )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }

        try:
            http_response = await self._client.post(_API_URL, json=payload)
            http_response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 429:
                logger.warning("Perplexity rate-limited: %s", exc)
            else:
                logger.error("Perplexity HTTP %d: %s", status, exc)
            raise
        except httpx.TimeoutException as exc:
            logger.warning("Perplexity request timed out: %s", exc)
            raise
        except httpx.HTTPError as exc:
            logger.error("Perplexity HTTP error: %s", exc)
            raise

        data: dict[str, Any] = http_response.json()

        raw_text = data["choices"][0]["message"]["content"] or ""
        model_version = data.get("model", self.model)

        # Perplexity may return citations alongside the answer.
        citations: list[str] = _extract_citations(data)
        if citations:
            logger.debug(
                "Perplexity returned %d citation(s) for query_id=%s",
                len(citations),
                query_id,
            )
            # Append citations to the raw response so downstream analysis can
            # use them without needing a separate field.
            citation_block = "\n\n---\nCitations:\n" + "\n".join(
                f"  [{i + 1}] {url}" for i, url in enumerate(citations)
            )
            raw_text += citation_block

        logger.debug(
            "Perplexity response received  model_version=%s  chars=%d",
            model_version,
            len(raw_text),
        )

        return EngineResponse(
            engine=self.engine_name,
            model_version=model_version,
            raw_response=raw_text,
            query_id=query_id,
            sample_number=sample_number,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_citations(data: dict[str, Any]) -> list[str]:
    """Pull citation URLs from the Perplexity response payload.

    Perplexity embeds citations in a top-level ``citations`` key (a list of
    URL strings).  The exact schema may evolve, so this helper is lenient.
    """
    raw = data.get("citations")
    if isinstance(raw, list):
        return [str(c) for c in raw if c]
    return []
