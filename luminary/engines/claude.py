"""Anthropic / Claude engine adapter for Luminary."""

from __future__ import annotations

import logging

import anthropic

from luminary.engines.base import BaseEngine, EngineResponse

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "claude-haiku-4-5"
_MAX_TOKENS = 4096


class ClaudeEngine(BaseEngine):
    """Queries the Anthropic Messages API."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self._client = anthropic.AsyncAnthropic(api_key=self.api_key)

    # -- BaseEngine interface -----------------------------------------------

    @property
    def engine_name(self) -> str:
        return "claude"

    @classmethod
    def _default_model(cls) -> str:
        return _DEFAULT_MODEL

    async def query(
        self,
        prompt: str,
        query_id: str,
        sample_number: int,
    ) -> EngineResponse:
        """Send *prompt* to Anthropic and return an :class:`EngineResponse`."""
        logger.debug(
            "Claude query  query_id=%s  sample=%d  model=%s",
            query_id,
            sample_number,
            self.model,
        )

        try:
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=_MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.RateLimitError as exc:
            logger.warning("Claude rate-limited: %s", exc)
            raise
        except anthropic.APITimeoutError as exc:
            logger.warning("Claude request timed out: %s", exc)
            raise
        except anthropic.APIError as exc:
            logger.error("Claude API error: %s", exc)
            raise

        # Concatenate all text blocks in the response.
        raw_text = "".join(
            block.text for block in response.content if block.type == "text"
        )
        model_version = response.model  # actual model string from the API

        logger.debug(
            "Claude response received  model_version=%s  chars=%d",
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
