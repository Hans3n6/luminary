"""Share-of-voice calculation logic for Luminary.

Computes how much of the AI-engine conversation each brand owns,
broken down by engine, query group, and date.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from luminary.storage.models import (
    AnalysisResult,
    BrandMentionRow,
    DailyShareOfVoice,
    Query,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure calculations
# ---------------------------------------------------------------------------

def calculate_sov(
    mentions: list[BrandMentionRow],
    total_samples: int,
) -> dict[str, float]:
    """Return brand_name -> share-of-voice percentage.

    SOV for a brand = (that brand's mentions) / (all brand mentions) * 100.
    *total_samples* is accepted for context but the denominator is the sum
    of all mentions so that SOV across brands sums to 100 %.

    Parameters
    ----------
    mentions:
        Flat list of mention rows, each carrying at least a ``brand_name``.
    total_samples:
        Total number of response samples collected (informational).

    Returns
    -------
    dict mapping brand name to its SOV as a float percentage (0-100).
    """
    if not mentions:
        return {}

    counts: dict[str, int] = defaultdict(int)
    for m in mentions:
        counts[m.brand_name] += 1

    total_mentions = sum(counts.values())
    if total_mentions == 0:
        return {}

    return {
        brand: round((count / total_mentions) * 100, 2)
        for brand, count in counts.items()
    }


# ---------------------------------------------------------------------------
# Daily aggregation
# ---------------------------------------------------------------------------

async def calculate_daily_sov(
    target_date: date,
    session: AsyncSession,
) -> list[DailyShareOfVoice]:
    """Aggregate all analysis results for *target_date* into daily SOV rows.

    Groups results by (brand, engine, query_group) and computes:
    - mention_count
    - appearance_rate
    - avg_position
    - avg_sentiment_score
    - avg_recommendation_strength
    - citation_rate
    - share_of_voice

    Returns a list of unsaved :class:`DailyShareOfVoice` instances ready to
    be added to the session.
    """
    start_dt = datetime.combine(target_date, datetime.min.time(), tzinfo=timezone.utc)
    end_dt = datetime.combine(target_date, datetime.max.time(), tzinfo=timezone.utc)

    # Fetch all analysis results for the target date, joined with query info.
    stmt = (
        select(AnalysisResult, Query)
        .join(Query, AnalysisResult.query_id == Query.id)
        .where(
            and_(
                AnalysisResult.analyzed_at >= start_dt,
                AnalysisResult.analyzed_at <= end_dt,
            )
        )
    )
    result = await session.execute(stmt)
    rows = result.all()

    if not rows:
        logger.info("No analysis results found for %s", target_date)
        return []

    # ---- Group by (brand, engine, query_group) ----------------------------
    GroupKey = tuple  # (brand_name, engine, query_group)
    groups: dict[GroupKey, list[AnalysisResult]] = defaultdict(list)
    sample_counts: dict[GroupKey, int] = defaultdict(int)

    for analysis, query in rows:
        key: GroupKey = (analysis.brand_name, analysis.engine, query.query_group)
        groups[key].append(analysis)
        sample_counts[key] += 1

    # ---- Total mentions across all groups (for SOV denominator) -----------
    total_mentions = sum(
        sum(1 for a in group if a.mentioned)
        for group in groups.values()
    )

    # ---- Build DailyShareOfVoice records ----------------------------------
    records: list[DailyShareOfVoice] = []

    for (brand, engine, query_group), analyses in groups.items():
        mentioned = [a for a in analyses if a.mentioned]
        mention_count = len(mentioned)
        total_for_group = len(analyses)

        appearance_rate = (
            round((mention_count / total_for_group) * 100, 2)
            if total_for_group > 0
            else 0.0
        )

        avg_position = (
            round(sum(a.position for a in mentioned) / mention_count, 2)
            if mention_count > 0
            else None
        )

        avg_sentiment = (
            round(
                sum(a.sentiment_score for a in mentioned if a.sentiment_score is not None)
                / sum(1 for a in mentioned if a.sentiment_score is not None),
                2,
            )
            if any(a.sentiment_score is not None for a in mentioned)
            else None
        )

        avg_rec_strength = (
            round(
                sum(a.recommendation_strength for a in mentioned if a.recommendation_strength is not None)
                / sum(1 for a in mentioned if a.recommendation_strength is not None),
                2,
            )
            if any(a.recommendation_strength is not None for a in mentioned)
            else None
        )

        citations_present = [a for a in mentioned if a.citation_count is not None]
        citation_rate = (
            round(
                sum(1 for a in citations_present if a.citation_count > 0)
                / len(citations_present)
                * 100,
                2,
            )
            if citations_present
            else 0.0
        )

        sov = (
            round((mention_count / total_mentions) * 100, 2)
            if total_mentions > 0
            else 0.0
        )

        records.append(
            DailyShareOfVoice(
                date=target_date,
                brand_name=brand,
                engine=engine,
                query_group=query_group,
                mention_count=mention_count,
                appearance_rate=appearance_rate,
                avg_position=avg_position,
                avg_sentiment_score=avg_sentiment,
                avg_recommendation_strength=avg_rec_strength,
                citation_rate=citation_rate,
                share_of_voice=sov,
            )
        )

    logger.info(
        "Computed %d daily SOV records for %s (total mentions: %d)",
        len(records),
        target_date,
        total_mentions,
    )
    return records


# ---------------------------------------------------------------------------
# Query / reporting helper
# ---------------------------------------------------------------------------

async def get_sov_summary(
    session: AsyncSession,
    *,
    date: date | None = None,
    engine: str | None = None,
    brand: str | None = None,
    funnel: str | None = None,
) -> list[dict[str, Any]]:
    """Query the DailyShareOfVoice table with optional filters.

    Parameters
    ----------
    session:
        An async SQLAlchemy session.
    date:
        Restrict to a single date.
    engine:
        Filter by AI engine name (e.g. ``"chatgpt"``).
    brand:
        Filter by brand name.
    funnel:
        Filter by query_group (maps to funnel stage).

    Returns
    -------
    List of dicts sorted by ``share_of_voice`` descending.
    """
    stmt = select(DailyShareOfVoice)

    conditions = []
    if date is not None:
        conditions.append(DailyShareOfVoice.date == date)
    if engine is not None:
        conditions.append(DailyShareOfVoice.engine == engine)
    if brand is not None:
        conditions.append(DailyShareOfVoice.brand_name == brand)
    if funnel is not None:
        conditions.append(DailyShareOfVoice.query_group == funnel)

    if conditions:
        stmt = stmt.where(and_(*conditions))

    stmt = stmt.order_by(DailyShareOfVoice.share_of_voice.desc())

    result = await session.execute(stmt)
    rows = result.scalars().all()

    return [
        {
            "date": str(row.date),
            "brand_name": row.brand_name,
            "engine": row.engine,
            "query_group": row.query_group,
            "mention_count": row.mention_count,
            "appearance_rate": row.appearance_rate,
            "avg_position": row.avg_position,
            "avg_sentiment_score": row.avg_sentiment_score,
            "avg_recommendation_strength": row.avg_recommendation_strength,
            "citation_rate": row.citation_rate,
            "share_of_voice": row.share_of_voice,
        }
        for row in rows
    ]
