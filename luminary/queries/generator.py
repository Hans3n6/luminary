"""LLM-based query generation for Luminary.

Uses Anthropic's Claude API to generate diverse search queries based on
crawled product information. The queries cover multiple funnel stages and
query types to comprehensively measure brand share of voice.
"""

from __future__ import annotations

import json
import os
from enum import Enum

import anthropic
from pydantic import BaseModel, Field

from luminary.crawler.extractor import ProductInfo


# ---------------------------------------------------------------------------
# Enums & models
# ---------------------------------------------------------------------------


class QueryType(str, Enum):
    DIRECT = "direct"
    CATEGORY = "category"
    COMPARATIVE = "comparative"
    USE_CASE = "use_case"
    PROBLEM_SOLVING = "problem_solving"


class FunnelStage(str, Enum):
    AWARENESS = "awareness"
    CONSIDERATION = "consideration"
    DECISION = "decision"


class GeneratedQuery(BaseModel):
    """A single query produced by the generator."""

    prompt_text: str = Field(..., description="The full prompt to send to an AI engine.")
    query_type: QueryType = Field(..., description="Category of query.")
    funnel_stage: FunnelStage = Field(..., description="Marketing funnel stage this query targets.")
    tags: list[str] = Field(default_factory=list, description="Free-form tags for filtering.")


class _GeneratedQueryList(BaseModel):
    """Wrapper used for structured output extraction."""

    queries: list[GeneratedQuery]


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a query generation assistant for an AI Share-of-Voice tracking tool.
Your job is to produce realistic search queries that a potential customer might
type into an AI assistant (ChatGPT, Perplexity, Claude, etc.).

Each query must include:
- prompt_text: the exact text a user would type
- query_type: one of direct, category, comparative, use_case, problem_solving
- funnel_stage: one of awareness, consideration, decision
- tags: a short list of relevant keyword tags

Query type definitions:
- direct: asks about a specific brand (e.g. "What is [brand]?", "Tell me about [brand]")
- category: asks about the best tools in a category (e.g. "What's the best [category] tool?", "Top [category] tools in 2026")
- comparative: compares two or more brands (e.g. "[Brand A] vs [Brand B]")
- use_case: asks about tools for a specific use case (e.g. "Best tool for [specific use case]")
- problem_solving: asks how to accomplish a task the product solves (e.g. "How do I [task]?")

Funnel stage guidelines:
- awareness: broad, exploratory queries from someone just learning about the space
- consideration: queries comparing options or evaluating features
- decision: queries from someone close to purchasing or choosing a specific tool

Generate diverse, realistic queries. Vary phrasing, specificity, and
perspective. Include queries where the brand might NOT be mentioned so we can
measure organic share of voice.

Return ONLY valid JSON matching the provided schema.
"""


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class QueryGenerator:
    """Generates search queries for share-of-voice tracking via the Anthropic API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "claude-haiku-4-5",
    ) -> None:
        from luminary.config import load_config
        config = load_config()
        resolved_key = api_key or config.analysis.resolve_api_key()
        if not resolved_key:
            raise ValueError(
                "Anthropic API key is required. Set ANTHROPIC_API_KEY or pass api_key."
            )
        self._client = anthropic.Anthropic(api_key=resolved_key)
        self._model = model

    # -- public API ---------------------------------------------------------

    def generate(
        self,
        product_info: ProductInfo,
        count: int = 20,
    ) -> list[GeneratedQuery]:
        """Generate *count* queries based on crawled product information.

        Parameters
        ----------
        product_info:
            Structured product data extracted by the crawler.
        count:
            Target number of queries to produce.

        Returns
        -------
        list[GeneratedQuery]
            Validated query objects ready for storage or execution.
        """
        user_message = self._build_user_prompt(product_info, count)

        response = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
            tools=[
                {
                    "name": "save_queries",
                    "description": "Save generated queries in structured format.",
                    "input_schema": _GeneratedQueryList.model_json_schema(),
                }
            ],
            tool_choice={"type": "tool", "name": "save_queries"},
        )

        return self._parse_response(response)

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _build_user_prompt(product_info: ProductInfo, count: int) -> str:
        """Build the user-facing prompt from product information."""
        info_dict = product_info.model_dump(mode="json")
        info_json = json.dumps(info_dict, indent=2)

        return (
            f"Based on the following product information, generate exactly "
            f"{count} search queries that potential customers might ask AI "
            f"assistants.\n\n"
            f"Ensure a good mix of query types:\n"
            f"- ~3 direct queries\n"
            f"- ~5 category queries\n"
            f"- ~4 comparative queries\n"
            f"- ~4 use-case queries\n"
            f"- ~4 problem-solving queries\n\n"
            f"Adjust proportions if count differs from 20.\n\n"
            f"Product information:\n```json\n{info_json}\n```"
        )

    @staticmethod
    def _parse_response(response: anthropic.types.Message) -> list[GeneratedQuery]:
        """Extract structured queries from the API tool-use response."""
        for block in response.content:
            if block.type == "tool_use" and block.name == "save_queries":
                parsed = _GeneratedQueryList.model_validate(block.input)
                return parsed.queries

        raise RuntimeError(
            "Anthropic response did not contain expected tool_use block. "
            f"Stop reason: {response.stop_reason}"
        )
