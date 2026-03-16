"""SQLAlchemy ORM models for Luminary storage.

Uses SQLAlchemy 2.0 declarative style with Mapped/mapped_column.
Backend: aiosqlite (SQLite) for MVP.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)


class Base(DeclarativeBase):
    """Shared declarative base for all Luminary models."""

    type_annotation_map = {
        dict[str, Any]: JSON,
        list[Any]: JSON,
    }


# ---------------------------------------------------------------------------
# Brand
# ---------------------------------------------------------------------------


class Brand(Base):
    __tablename__ = "brands"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(256), unique=True, nullable=False)
    aliases: Mapped[Optional[list[Any]]] = mapped_column(JSON, default=list)
    domain: Mapped[Optional[str]] = mapped_column(String(512))
    is_tracked: Mapped[bool] = mapped_column(Boolean, default=True)
    first_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    category: Mapped[Optional[str]] = mapped_column(String(256))

    # relationships
    mentions: Mapped[list[BrandMentionRow]] = relationship(
        back_populates="brand", cascade="all, delete-orphan"
    )
    daily_sov_entries: Mapped[list[DailyShareOfVoice]] = relationship(
        back_populates="brand", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Brand id={self.id} name={self.name!r}>"


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


class Query(Base):
    __tablename__ = "queries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[Optional[str]] = mapped_column(String(256))
    funnel_stage: Mapped[Optional[str]] = mapped_column(String(128))
    topic_cluster: Mapped[Optional[str]] = mapped_column(String(256))
    product_line: Mapped[Optional[str]] = mapped_column(String(256))
    query_type: Mapped[Optional[str]] = mapped_column(String(128))
    source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="manual"
    )  # "generated" | "manual"
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    # relationships
    analysis_results: Mapped[list[AnalysisResultRow]] = relationship(
        back_populates="query", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Query id={self.id} prompt_text={self.prompt_text[:40]!r}>"


# ---------------------------------------------------------------------------
# AnalysisResultRow
# ---------------------------------------------------------------------------


class AnalysisResultRow(Base):
    __tablename__ = "analysis_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("queries.id"), nullable=False
    )
    engine: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[Optional[str]] = mapped_column(String(128))
    sample_number: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_response_ref: Mapped[Optional[str]] = mapped_column(String(512))
    response_type: Mapped[Optional[str]] = mapped_column(String(64))
    timestamp: Mapped[Optional[datetime]] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    # relationships
    query: Mapped[Query] = relationship(back_populates="analysis_results")
    brand_mentions: Mapped[list[BrandMentionRow]] = relationship(
        back_populates="analysis_result", cascade="all, delete-orphan"
    )
    citations: Mapped[list[CitationRow]] = relationship(
        back_populates="analysis_result", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return (
            f"<AnalysisResultRow id={self.id} engine={self.engine!r} "
            f"sample={self.sample_number}>"
        )


# ---------------------------------------------------------------------------
# BrandMentionRow
# ---------------------------------------------------------------------------


class BrandMentionRow(Base):
    __tablename__ = "brand_mentions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_result_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("analysis_results.id"), nullable=False
    )
    brand_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("brands.id"), nullable=False
    )
    position: Mapped[Optional[int]] = mapped_column(Integer)
    sentiment: Mapped[Optional[str]] = mapped_column(String(64))
    recommendation_strength: Mapped[Optional[float]] = mapped_column(Float)
    recommended: Mapped[Optional[bool]] = mapped_column(Boolean)
    use_case_fit: Mapped[Optional[list[Any]]] = mapped_column(JSON)
    caveats: Mapped[Optional[list[Any]]] = mapped_column(JSON)
    comparative_framing: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON)
    features_mentioned: Mapped[Optional[list[Any]]] = mapped_column(JSON)
    pricing_mentioned: Mapped[Optional[bool]] = mapped_column(Boolean, default=False)
    pricing_sentiment: Mapped[Optional[str]] = mapped_column(String(64))
    pros: Mapped[Optional[list[Any]]] = mapped_column(JSON)
    cons: Mapped[Optional[list[Any]]] = mapped_column(JSON)
    target_audience: Mapped[Optional[str]] = mapped_column(String(256))
    alternatives_suggested: Mapped[Optional[list[Any]]] = mapped_column(JSON)
    exact_quotes: Mapped[Optional[list[Any]]] = mapped_column(JSON)
    context_window: Mapped[Optional[str]] = mapped_column(Text)

    # relationships
    analysis_result: Mapped[AnalysisResultRow] = relationship(
        back_populates="brand_mentions"
    )
    brand: Mapped[Brand] = relationship(back_populates="mentions")

    def __repr__(self) -> str:
        return (
            f"<BrandMentionRow id={self.id} brand_id={self.brand_id} "
            f"position={self.position}>"
        )


# ---------------------------------------------------------------------------
# CitationRow
# ---------------------------------------------------------------------------


class CitationRow(Base):
    __tablename__ = "citations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_result_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("analysis_results.id"), nullable=False
    )
    url: Mapped[Optional[str]] = mapped_column(String(2048))
    domain: Mapped[Optional[str]] = mapped_column(String(512))
    is_owned: Mapped[Optional[bool]] = mapped_column(Boolean, default=False)
    anchor_context: Mapped[Optional[str]] = mapped_column(Text)

    # relationships
    analysis_result: Mapped[AnalysisResultRow] = relationship(
        back_populates="citations"
    )

    def __repr__(self) -> str:
        return f"<CitationRow id={self.id} url={self.url!r}>"


# ---------------------------------------------------------------------------
# DailyShareOfVoice
# ---------------------------------------------------------------------------


class DailyShareOfVoice(Base):
    __tablename__ = "daily_share_of_voice"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[date] = mapped_column(Date, nullable=False)
    brand_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("brands.id"), nullable=False
    )
    engine: Mapped[str] = mapped_column(String(64), nullable=False)
    query_group: Mapped[Optional[str]] = mapped_column(String(256))
    mention_count: Mapped[int] = mapped_column(Integer, default=0)
    total_samples: Mapped[int] = mapped_column(Integer, default=0)
    appearance_rate: Mapped[Optional[float]] = mapped_column(Float)
    avg_position: Mapped[Optional[float]] = mapped_column(Float)
    avg_sentiment_score: Mapped[Optional[float]] = mapped_column(Float)
    avg_recommendation_strength: Mapped[Optional[float]] = mapped_column(Float)
    citation_rate: Mapped[Optional[float]] = mapped_column(Float)
    share_of_voice: Mapped[Optional[float]] = mapped_column(Float)

    # relationships
    brand: Mapped[Brand] = relationship(back_populates="daily_sov_entries")

    __table_args__ = (
        UniqueConstraint(
            "date", "brand_id", "engine", "query_group",
            name="uq_daily_sov_brand_engine_group",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<DailyShareOfVoice id={self.id} date={self.date} "
            f"brand_id={self.brand_id} engine={self.engine!r}>"
        )


# ---------------------------------------------------------------------------
# ModelChange
# ---------------------------------------------------------------------------


class ModelChange(Base):
    __tablename__ = "model_changes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    engine: Mapped[str] = mapped_column(String(64), nullable=False)
    old_version: Mapped[Optional[str]] = mapped_column(String(128))
    new_version: Mapped[str] = mapped_column(String(128), nullable=False)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
    notes: Mapped[Optional[str]] = mapped_column(Text)

    def __repr__(self) -> str:
        return (
            f"<ModelChange id={self.id} engine={self.engine!r} "
            f"{self.old_version} -> {self.new_version}>"
        )
