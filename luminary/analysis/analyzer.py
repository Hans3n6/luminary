"""Orchestrates the full analysis pipeline for AI engine responses.

Flow:
1. NLP pre-processing — fast, deterministic URL and brand extraction.
2. LLM parsing — Claude claude-haiku-4-5 extracts structured brand mentions,
   sentiment, recommendations, and citations.
3. Merge — NLP-detected URLs are folded into the LLM's citation list
   and the ``is_owned`` flag is resolved against the user's domain.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from luminary.analysis.llm_parser import LLMParser
from luminary.analysis.nlp import detect_brand_names, extract_domain, extract_urls
from luminary.analysis.schemas import AnalysisResult, Citation


# ---------------------------------------------------------------------------
# Lightweight typed wrapper for engine response input
# ---------------------------------------------------------------------------

@dataclass
class EngineResponse:
    """Minimal container for the data ``Analyzer`` needs from an engine call.

    Callers may pass plain dicts instead — ``Analyzer`` will coerce them.
    """

    raw_text: str
    engine: str = "unknown"
    model_version: str = "unknown"
    query_id: str = ""
    raw_response_ref: str = ""


def _coerce_engine_response(obj: Any) -> EngineResponse:
    """Accept an ``EngineResponse`` or a dict with the same keys."""
    if isinstance(obj, EngineResponse):
        return obj
    if isinstance(obj, dict):
        return EngineResponse(
            raw_text=obj["raw_text"],
            engine=obj.get("engine", "unknown"),
            model_version=obj.get("model_version", "unknown"),
            query_id=obj.get("query_id", ""),
            raw_response_ref=obj.get("raw_response_ref", ""),
        )
    raise TypeError(f"Expected EngineResponse or dict, got {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class Analyzer:
    """Coordinates NLP helpers and the LLM parser into one call."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-haiku-4-5",
    ) -> None:
        self._parser = LLMParser(api_key=api_key, model=model)

    # ------------------------------------------------------------------ #
    # Single-response analysis
    # ------------------------------------------------------------------ #

    async def analyze_response(
        self,
        engine_response: EngineResponse | dict,
        query_text: str,
        known_brands: list[str],
        user_domain: str,
    ) -> AnalysisResult:
        """Run the full analysis pipeline on a single engine response.

        Parameters
        ----------
        engine_response:
            Raw response payload (``EngineResponse`` or dict).
        query_text:
            The query that was sent to the engine.
        known_brands:
            Brands the user is explicitly tracking.
        user_domain:
            The tracked brand's own domain (e.g. ``"example.com"``).
            Used to set ``Citation.is_owned``.
        """
        resp = _coerce_engine_response(engine_response)

        # --- Step 1: deterministic NLP pre-pass -------------------------
        nlp_urls = extract_urls(resp.raw_text)
        nlp_brands = detect_brand_names(resp.raw_text, known_brands)

        # --- Step 2: LLM structured extraction --------------------------
        result = await self._parser.parse(
            raw_response=resp.raw_text,
            query_text=query_text,
            known_brands=known_brands,
            engine=resp.engine,
            model_version=resp.model_version,
            query_id=resp.query_id,
            raw_response_ref=resp.raw_response_ref,
        )

        # --- Step 3: merge NLP citations into LLM citations -------------
        result = self._merge_citations(result, nlp_urls, user_domain)

        return result

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    async def analyze_batch(
        self,
        responses: list[EngineResponse | dict],
        query_text: str,
        known_brands: list[str],
        user_domain: str,
    ) -> list[AnalysisResult]:
        """Analyse multiple engine responses concurrently.

        All responses are processed in parallel via ``asyncio.gather``.
        """
        tasks = [
            self.analyze_response(resp, query_text, known_brands, user_domain)
            for resp in responses
        ]
        return list(await asyncio.gather(*tasks))

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _merge_citations(
        result: AnalysisResult,
        nlp_urls: list[str],
        user_domain: str,
    ) -> AnalysisResult:
        """Fold NLP-extracted URLs into the citation list and resolve ``is_owned``.

        * URLs already present (by exact match) are not duplicated.
        * ``is_owned`` is set to ``True`` when the citation's domain matches
          *user_domain* (or is a subdomain of it).
        """
        existing_urls = {c.url for c in result.citations}

        merged_citations: list[Citation] = []

        # Process existing LLM citations — update is_owned.
        for citation in result.citations:
            merged_citations.append(
                citation.model_copy(
                    update={"is_owned": _domain_matches(citation.domain, user_domain)},
                )
            )

        # Add NLP-only URLs that the LLM missed.
        for url in nlp_urls:
            if url in existing_urls:
                continue
            domain = extract_domain(url)
            merged_citations.append(
                Citation(
                    url=url,
                    domain=domain,
                    is_owned=_domain_matches(domain, user_domain),
                    anchor_context="",
                )
            )

        return result.model_copy(update={"citations": merged_citations})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _domain_matches(domain: str, user_domain: str) -> bool:
    """Return True if *domain* is or is a subdomain of *user_domain*.

    >>> _domain_matches("docs.example.com", "example.com")
    True
    >>> _domain_matches("example.com", "example.com")
    True
    >>> _domain_matches("notexample.com", "example.com")
    False
    """
    if not domain or not user_domain:
        return False
    domain = domain.lower().rstrip(".")
    user_domain = user_domain.lower().rstrip(".")
    return domain == user_domain or domain.endswith("." + user_domain)
