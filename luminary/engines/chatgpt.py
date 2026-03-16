"""OpenAI / ChatGPT engine adapter for Luminary."""

from __future__ import annotations

import logging

import openai

from luminary.engines.base import BaseEngine, EngineResponse

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gpt-4o-mini"


class ChatGPTEngine(BaseEngine):
    """Queries the OpenAI Chat Completions API."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self._client = openai.AsyncOpenAI(api_key=self.api_key)

    # -- BaseEngine interface -----------------------------------------------

    @property
    def engine_name(self) -> str:
        return "chatgpt"

    @classmethod
    def _default_model(cls) -> str:
        return _DEFAULT_MODEL

    async def query(
        self,
        prompt: str,
        query_id: str,
        sample_number: int,
    ) -> EngineResponse:
        """Send *prompt* to OpenAI and return an :class:`EngineResponse`."""
        logger.debug(
            "ChatGPT query  query_id=%s  sample=%d  model=%s",
            query_id,
            sample_number,
            self.model,
        )

        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
        except openai.RateLimitError as exc:
            logger.warning("ChatGPT rate-limited: %s", exc)
            raise
        except openai.APITimeoutError as exc:
            logger.warning("ChatGPT request timed out: %s", exc)
            raise
        except openai.APIError as exc:
            logger.error("ChatGPT API error: %s", exc)
            raise

        choice = response.choices[0]
        raw_text = choice.message.content or ""
        model_version = response.model  # actual model string from the API

        logger.debug(
            "ChatGPT response received  model_version=%s  chars=%d",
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
