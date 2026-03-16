"""LLM-based structured extraction of brand mentions, sentiment, and citations.

Uses Anthropic's Claude (claude-haiku-4-5) with tool_use to produce a
validated ``AnalysisResult`` from a raw AI engine response.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

import anthropic

from luminary.analysis.schemas import AnalysisResult, BrandMention, Citation


# ---------------------------------------------------------------------------
# Tool schema sent to the model
# ---------------------------------------------------------------------------

_BRAND_MENTION_SCHEMA: dict = {
    "type": "object",
    "required": [
        "brand_name", "mentioned", "position", "sentiment",
        "recommendation_strength", "recommended", "use_case_fit",
        "caveats", "comparative_framing", "features_mentioned",
        "pricing_mentioned", "pricing_sentiment", "pros", "cons",
        "target_audience", "alternatives_suggested", "exact_quotes",
        "context_window",
    ],
    "properties": {
        "brand_name": {"type": "string"},
        "mentioned": {"type": "boolean"},
        "position": {"type": ["integer", "null"]},
        "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "recommendation_strength": {"type": "integer", "minimum": 1, "maximum": 5},
        "recommended": {"type": "boolean"},
        "use_case_fit": {"type": "array", "items": {"type": "string"}},
        "caveats": {"type": "array", "items": {"type": "string"}},
        "comparative_framing": {"type": "array", "items": {"type": "string"}},
        "features_mentioned": {"type": "array", "items": {"type": "string"}},
        "pricing_mentioned": {"type": "boolean"},
        "pricing_sentiment": {"type": ["string", "null"]},
        "pros": {"type": "array", "items": {"type": "string"}},
        "cons": {"type": "array", "items": {"type": "string"}},
        "target_audience": {"type": ["string", "null"]},
        "alternatives_suggested": {"type": "array", "items": {"type": "string"}},
        "exact_quotes": {"type": "array", "items": {"type": "string"}},
        "context_window": {"type": "string"},
    },
}

_CITATION_SCHEMA: dict = {
    "type": "object",
    "required": ["url", "domain", "anchor_context"],
    "properties": {
        "url": {"type": "string"},
        "domain": {"type": "string"},
        "anchor_context": {"type": "string"},
    },
}

_ANALYSIS_TOOL: dict = {
    "name": "submit_analysis",
    "description": (
        "Submit the structured analysis of an AI engine response. "
        "Extract every brand mention, its sentiment and recommendation "
        "strength, cited URLs, and classify the overall response type."
    ),
    "input_schema": {
        "type": "object",
        "required": ["brands_mentioned", "citations", "response_type"],
        "properties": {
            "brands_mentioned": {
                "type": "array",
                "items": _BRAND_MENTION_SCHEMA,
            },
            "citations": {
                "type": "array",
                "items": _CITATION_SCHEMA,
            },
            "response_type": {
                "type": "string",
                "enum": ["comparison", "recommendation", "informational"],
            },
        },
    },
}


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert analyst evaluating AI-engine responses for brand visibility.

Given an AI response and a user query, use the `submit_analysis` tool to return
structured data about every brand mentioned.

Guidelines:
- Identify ALL brands/products/services mentioned, not just the known list.
- For each brand, assess sentiment (positive/neutral/negative) and recommendation
  strength (1=barely mentioned, 5=enthusiastically recommended).
- Extract exact verbatim quotes that reference each brand.
- Disambiguate brand names by context (e.g., "Apple" in a tech context means
  Apple Inc., not the fruit).  Only flag as "mentioned" when the brand is
  discussed in a way relevant to the query domain.
- Collect every URL/citation present in the response.
- Classify the overall response_type:
    - "comparison" — response compares multiple options
    - "recommendation" — response recommends specific solutions
    - "informational" — response provides general information
"""


# ---------------------------------------------------------------------------
# LLMParser
# ---------------------------------------------------------------------------

class LLMParser:
    """Calls Claude claude-haiku-4-5 to produce a structured ``AnalysisResult``."""

    def __init__(self, api_key: str | None = None, model: str = "claude-haiku-4-5") -> None:
        from luminary.config import load_config
        config = load_config()
        self._api_key = api_key or config.analysis.resolve_api_key() or ""
        self._model = model
        self._client = anthropic.AsyncAnthropic(api_key=self._api_key)

    # --------------------------------------------------------------------- #

    async def parse(
        self,
        raw_response: str,
        query_text: str,
        known_brands: list[str],
        *,
        engine: str = "unknown",
        model_version: str = "unknown",
        query_id: str | None = None,
        raw_response_ref: str = "",
    ) -> AnalysisResult:
        """Extract structured brand analysis from *raw_response*.

        Parameters
        ----------
        raw_response:
            The verbatim text returned by the AI engine.
        query_text:
            The original user query that produced the response.
        known_brands:
            Brands the caller is specifically tracking; the LLM should
            still extract *any* brand it finds.
        engine / model_version / query_id / raw_response_ref:
            Metadata fields passed through to the ``AnalysisResult``.
        """
        user_message = (
            f"## User query\n{query_text}\n\n"
            f"## Known brands to watch for\n{', '.join(known_brands)}\n\n"
            f"## AI engine response\n{raw_response}"
        )

        api_response = await self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            system=_SYSTEM_PROMPT,
            tools=[_ANALYSIS_TOOL],
            tool_choice={"type": "tool", "name": "submit_analysis"},
            messages=[{"role": "user", "content": user_message}],
        )

        # Extract the tool-use block from the response.
        tool_input = self._extract_tool_input(api_response)

        # Build validated Pydantic objects.
        brands = [BrandMention(**b) for b in tool_input.get("brands_mentioned", [])]
        citations = [
            Citation(**c, is_owned=False) for c in tool_input.get("citations", [])
        ]
        response_type = tool_input.get("response_type", "informational")

        return AnalysisResult(
            query_id=query_id or str(uuid.uuid4()),
            engine=engine,
            model_version=model_version,
            timestamp=datetime.now(timezone.utc),
            raw_response_ref=raw_response_ref,
            brands_mentioned=brands,
            citations=citations,
            response_type=response_type,
        )

    # --------------------------------------------------------------------- #

    @staticmethod
    def _extract_tool_input(response: anthropic.types.Message) -> dict:
        """Pull the JSON payload from the first tool_use content block."""
        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_analysis":
                return block.input  # type: ignore[return-value]
        raise ValueError(
            "LLM response did not contain a 'submit_analysis' tool_use block"
        )
