"""Async database operations for Luminary.

Provides engine/session factories and CRUD helpers.
Backend: aiosqlite (SQLite) for MVP.
"""

from __future__ import annotations

import os
from datetime import date, datetime
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from luminary.storage.models import (
    AnalysisResultRow,
    Base,
    Brand,
    DailyShareOfVoice,
    ModelChange,
    Query,
)

# ---------------------------------------------------------------------------
# Engine & session
# ---------------------------------------------------------------------------

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None

DEFAULT_DATABASE_URL = "sqlite+aiosqlite:///./data/luminary.db"


async def get_engine() -> AsyncEngine:
    """Return (and cache) the async SQLAlchemy engine.

    Reads ``DATABASE_URL`` from the environment; falls back to a local
    SQLite file at ``./data/luminary.db``.
    """
    global _engine
    if _engine is None:
        url = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
        _engine = create_async_engine(url, echo=False)
    return _engine


async def get_session() -> AsyncSession:
    """Create and return a new async session."""
    global _session_factory
    if _session_factory is None:
        engine = await get_engine()
        _session_factory = async_sessionmaker(engine, expire_on_commit=False)
    return _session_factory()


async def init_db() -> None:
    """Create all tables defined by the ORM models."""
    engine = await get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


# ---------------------------------------------------------------------------
# Brand helpers
# ---------------------------------------------------------------------------


async def save_brand(
    name: str,
    *,
    aliases: list[str] | None = None,
    domain: str | None = None,
    is_tracked: bool = True,
    category: str | None = None,
) -> Brand:
    """Insert or update a brand by name. Returns the persisted Brand."""
    async with await get_session() as session:
        async with session.begin():
            result = await session.execute(
                select(Brand).where(Brand.name == name)
            )
            brand = result.scalar_one_or_none()
            if brand is None:
                brand = Brand(
                    name=name,
                    aliases=aliases or [],
                    domain=domain,
                    is_tracked=is_tracked,
                    first_seen_at=datetime.utcnow(),
                    category=category,
                )
                session.add(brand)
            else:
                if aliases is not None:
                    brand.aliases = aliases
                if domain is not None:
                    brand.domain = domain
                brand.is_tracked = is_tracked
                if category is not None:
                    brand.category = category
    return brand


async def get_brands(*, tracked_only: bool = False) -> Sequence[Brand]:
    """Return all brands, optionally filtering to tracked-only."""
    async with await get_session() as session:
        stmt = select(Brand)
        if tracked_only:
            stmt = stmt.where(Brand.is_tracked.is_(True))
        result = await session.execute(stmt)
        return result.scalars().all()


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------


async def save_query(
    prompt_text: str,
    *,
    category: str | None = None,
    funnel_stage: str | None = None,
    topic_cluster: str | None = None,
    product_line: str | None = None,
    query_type: str | None = None,
    source: str = "manual",
    active: bool = True,
) -> Query:
    """Create a new query row."""
    async with await get_session() as session:
        async with session.begin():
            query = Query(
                prompt_text=prompt_text,
                category=category,
                funnel_stage=funnel_stage,
                topic_cluster=topic_cluster,
                product_line=product_line,
                query_type=query_type,
                source=source,
                active=active,
            )
            session.add(query)
    return query


async def get_queries(*, active_only: bool = True) -> Sequence[Query]:
    """Return queries, optionally filtering to active-only."""
    async with await get_session() as session:
        stmt = select(Query)
        if active_only:
            stmt = stmt.where(Query.active.is_(True))
        result = await session.execute(stmt)
        return result.scalars().all()


# ---------------------------------------------------------------------------
# AnalysisResult helpers
# ---------------------------------------------------------------------------


async def save_analysis_result(
    query_id: int,
    engine: str,
    sample_number: int,
    *,
    model_version: str | None = None,
    raw_response_ref: str | None = None,
    response_type: str | None = None,
    timestamp: datetime | None = None,
) -> AnalysisResultRow:
    """Persist a single analysis result row."""
    async with await get_session() as session:
        async with session.begin():
            row = AnalysisResultRow(
                query_id=query_id,
                engine=engine,
                sample_number=sample_number,
                model_version=model_version,
                raw_response_ref=raw_response_ref,
                response_type=response_type,
                timestamp=timestamp or datetime.utcnow(),
            )
            session.add(row)
    return row


async def get_unanalyzed_responses() -> Sequence[AnalysisResultRow]:
    """Return analysis result rows that have no brand mentions yet.

    These are rows that have been collected from engines but not yet
    processed by the analysis pipeline.
    """
    async with await get_session() as session:
        stmt = (
            select(AnalysisResultRow)
            .where(~AnalysisResultRow.brand_mentions.any())
        )
        result = await session.execute(stmt)
        return result.scalars().all()


# ---------------------------------------------------------------------------
# DailyShareOfVoice helpers
# ---------------------------------------------------------------------------


async def save_daily_sov(
    *,
    date_val: date,
    brand_id: int,
    engine: str,
    query_group: str | None = None,
    mention_count: int = 0,
    total_samples: int = 0,
    appearance_rate: float | None = None,
    avg_position: float | None = None,
    avg_sentiment_score: float | None = None,
    avg_recommendation_strength: float | None = None,
    citation_rate: float | None = None,
    share_of_voice: float | None = None,
) -> DailyShareOfVoice:
    """Insert or update a daily share-of-voice row (upsert by unique constraint)."""
    async with await get_session() as session:
        async with session.begin():
            stmt = select(DailyShareOfVoice).where(
                DailyShareOfVoice.date == date_val,
                DailyShareOfVoice.brand_id == brand_id,
                DailyShareOfVoice.engine == engine,
                DailyShareOfVoice.query_group == query_group,
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            if row is None:
                row = DailyShareOfVoice(
                    date=date_val,
                    brand_id=brand_id,
                    engine=engine,
                    query_group=query_group,
                )
                session.add(row)
            row.mention_count = mention_count
            row.total_samples = total_samples
            row.appearance_rate = appearance_rate
            row.avg_position = avg_position
            row.avg_sentiment_score = avg_sentiment_score
            row.avg_recommendation_strength = avg_recommendation_strength
            row.citation_rate = citation_rate
            row.share_of_voice = share_of_voice
    return row


async def get_daily_sov(
    *,
    brand_id: int | None = None,
    engine: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> Sequence[DailyShareOfVoice]:
    """Query daily share-of-voice rows with optional filters."""
    async with await get_session() as session:
        stmt = select(DailyShareOfVoice)
        if brand_id is not None:
            stmt = stmt.where(DailyShareOfVoice.brand_id == brand_id)
        if engine is not None:
            stmt = stmt.where(DailyShareOfVoice.engine == engine)
        if start_date is not None:
            stmt = stmt.where(DailyShareOfVoice.date >= start_date)
        if end_date is not None:
            stmt = stmt.where(DailyShareOfVoice.date <= end_date)
        stmt = stmt.order_by(DailyShareOfVoice.date)
        result = await session.execute(stmt)
        return result.scalars().all()


# ---------------------------------------------------------------------------
# ModelChange helper
# ---------------------------------------------------------------------------


async def detect_model_change(
    engine: str,
    new_version: str,
    *,
    notes: str | None = None,
) -> ModelChange | None:
    """Record a model version change if the version has actually changed.

    Returns the new ModelChange row if a change was detected, or None if the
    version is unchanged.
    """
    async with await get_session() as session:
        async with session.begin():
            # Find the most recent known version for this engine
            stmt = (
                select(ModelChange)
                .where(ModelChange.engine == engine)
                .order_by(ModelChange.detected_at.desc())
                .limit(1)
            )
            result = await session.execute(stmt)
            latest = result.scalar_one_or_none()

            old_version = latest.new_version if latest else None

            if old_version == new_version:
                return None

            change = ModelChange(
                engine=engine,
                old_version=old_version,
                new_version=new_version,
                notes=notes,
            )
            session.add(change)
    return change
