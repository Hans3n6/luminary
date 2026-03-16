"""Pydantic models for Luminary analysis output."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class BrandMention(BaseModel):
    """Structured representation of how a single brand appeared in an AI response."""

    brand_name: str
    mentioned: bool
    position: int | None = Field(
        default=None,
        description="1-based ordinal position in which the brand first appears",
    )
    sentiment: Literal["positive", "neutral", "negative"]
    recommendation_strength: int = Field(
        ...,
        ge=1,
        le=5,
        description="How strongly the response recommends this brand (1=weak, 5=strong)",
    )
    recommended: bool
    use_case_fit: list[str] = Field(
        default_factory=list,
        description="Use-case scenarios the response associates with this brand",
    )
    caveats: list[str] = Field(
        default_factory=list,
        description="Caveats or warnings the response attaches to the brand",
    )
    comparative_framing: list[str] = Field(
        default_factory=list,
        description="Phrases that compare this brand to others (e.g. 'faster than X')",
    )
    features_mentioned: list[str] = Field(
        default_factory=list,
        description="Specific product features the response calls out",
    )
    pricing_mentioned: bool = False
    pricing_sentiment: str | None = Field(
        default=None,
        description="Free-text sentiment about pricing, if mentioned",
    )
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    target_audience: str | None = Field(
        default=None,
        description="Who the response says this brand is best for",
    )
    alternatives_suggested: list[str] = Field(
        default_factory=list,
        description="Other brands the response suggests as alternatives",
    )
    exact_quotes: list[str] = Field(
        default_factory=list,
        description="Verbatim quotes from the response that reference this brand",
    )
    context_window: str = Field(
        default="",
        description="The surrounding paragraph/section that contains the brand mention",
    )


class Citation(BaseModel):
    """A URL reference found in the AI response."""

    url: str
    domain: str
    is_owned: bool = Field(
        default=False,
        description="True when the citation domain matches the tracked brand's domain",
    )
    anchor_context: str = Field(
        default="",
        description="Text immediately surrounding the URL in the response",
    )


class AnalysisResult(BaseModel):
    """Full analysis output for a single engine response to a single query."""

    query_id: str
    engine: str
    model_version: str
    timestamp: datetime
    raw_response_ref: str = Field(
        ...,
        description="Storage reference (path or key) to the original raw response",
    )
    brands_mentioned: list[BrandMention] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    response_type: str = Field(
        default="informational",
        description="Classification of the response: 'comparison', 'recommendation', or 'informational'",
    )
