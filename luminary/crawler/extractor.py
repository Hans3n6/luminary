"""LLM-based product information extractor.

Takes crawled website content and uses Claude to extract structured
product/brand information for competitive analysis.
"""

from __future__ import annotations

import json
import logging

import anthropic
from pydantic import BaseModel, Field

from luminary.config import load_config
from luminary.crawler.scraper import CrawlResult

logger = logging.getLogger(__name__)

EXTRACTION_MODEL = "claude-haiku-4-5"
MAX_CONTENT_CHARS = 40_000


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ProductInfo(BaseModel):
    """Structured product/brand information extracted by the LLM."""

    brand_name: str = ""
    product_name: str = ""
    category: str = ""
    features: list[str] = Field(default_factory=list)
    target_audience: str = ""
    pricing_tiers: list[str] = Field(default_factory=list)
    competitors_mentioned: list[str] = Field(default_factory=list)
    key_use_cases: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Tool definition for structured output
# ---------------------------------------------------------------------------

_EXTRACT_TOOL = {
    "name": "save_product_info",
    "description": (
        "Save the extracted product information from the website content. "
        "Call this tool exactly once with all the fields populated."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "brand_name": {
                "type": "string",
                "description": "The brand or company name.",
            },
            "product_name": {
                "type": "string",
                "description": "The primary product or service name.",
            },
            "category": {
                "type": "string",
                "description": "The product/market category (e.g. 'project management', 'CRM').",
            },
            "features": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Key product features and capabilities.",
            },
            "target_audience": {
                "type": "string",
                "description": "Who the product is built for (e.g. 'SMB marketing teams').",
            },
            "pricing_tiers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Pricing plans or tiers mentioned (e.g. 'Free', 'Pro $29/mo').",
            },
            "competitors_mentioned": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Competitor brands or products referenced on the site.",
            },
            "key_use_cases": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Primary use cases or problems the product solves.",
            },
        },
        "required": [
            "brand_name",
            "product_name",
            "category",
            "features",
            "target_audience",
            "pricing_tiers",
            "competitors_mentioned",
            "key_use_cases",
        ],
    },
}


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class ProductExtractor:
    """Uses Claude to extract structured product info from crawled content."""

    def __init__(self) -> None:
        config = load_config()
        api_key = config.analysis.resolve_api_key()
        if not api_key:
            raise RuntimeError(
                f"Anthropic API key not found. Set the {config.analysis.api_key_env} "
                "environment variable."
            )
        self._client = anthropic.Anthropic(api_key=api_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, crawl_result: CrawlResult) -> ProductInfo:
        """Analyse crawled content and return structured product information.

        Sends a condensed version of the crawl data to Claude with a tool-use
        call so the response is guaranteed to be valid, structured JSON.
        """
        prompt = self._build_prompt(crawl_result)

        response = self._client.messages.create(
            model=EXTRACTION_MODEL,
            max_tokens=2048,
            tools=[_EXTRACT_TOOL],
            tool_choice={"type": "tool", "name": "save_product_info"},
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            system=(
                "You are an expert product analyst. Given website content, "
                "extract detailed, accurate product and brand information. "
                "Be specific — prefer concrete details over vague summaries."
            ),
        )

        return self._parse_response(response, crawl_result)

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(crawl_result: CrawlResult) -> str:
        """Condense crawled pages into a single analysis prompt."""
        sections: list[str] = []
        sections.append(f"Website: {crawl_result.url}")
        sections.append(f"Pages crawled: {len(crawl_result.pages)}")

        if crawl_result.discovered_competitors:
            sections.append(
                "Potential competitors found on site: "
                + ", ".join(crawl_result.discovered_competitors)
            )

        sections.append("\n--- PAGE CONTENT ---\n")

        total_chars = 0
        for page in crawl_result.pages:
            if total_chars >= MAX_CONTENT_CHARS:
                sections.append("[remaining pages truncated for length]")
                break

            page_text = []
            page_text.append(f"## {page.title or page.url}")
            if page.meta_description:
                page_text.append(f"Meta: {page.meta_description}")
            if page.headings:
                page_text.append("Headings: " + " | ".join(page.headings[:20]))
            if page.content:
                remaining = MAX_CONTENT_CHARS - total_chars
                page_text.append(page.content[:remaining])

            block = "\n".join(page_text)
            total_chars += len(block)
            sections.append(block)
            sections.append("")  # blank line between pages

        return "\n".join(sections)

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_response(
        response: anthropic.types.Message, crawl_result: CrawlResult
    ) -> ProductInfo:
        """Extract the tool-use result from Claude's response."""
        for block in response.content:
            if block.type == "tool_use" and block.name == "save_product_info":
                info = ProductInfo.model_validate(block.input)

                # Merge crawler-discovered competitors that the LLM may have missed
                existing = {c.lower() for c in info.competitors_mentioned}
                for comp in crawl_result.discovered_competitors:
                    if comp.lower() not in existing:
                        info.competitors_mentioned.append(comp)

                return info

        logger.error("Claude did not return a tool_use block; returning empty ProductInfo")
        return ProductInfo()
