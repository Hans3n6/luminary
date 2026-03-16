"""Appearance-rate and variance calculations for Luminary.

Provides tools to measure how stable a brand's visibility is across
samples, queries, and days.
"""

from __future__ import annotations

import logging
import statistics
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from luminary.storage.models import AnalysisResult, DailyShareOfVoice

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure calculations
# ---------------------------------------------------------------------------

def calculate_appearance_rate(
    brand: str,
    query_id: str,
    engine: str,
    mentions: list[Any],
) -> float:
    """Return what percentage of samples the brand appeared in.

    Parameters
    ----------
    brand:
        Brand name to check for.
    query_id:
        Identifier of the query being evaluated.
    engine:
        AI engine name (``"chatgpt"``, ``"perplexity"``, ``"claude"``).
    mentions:
        List of analysis-result-like objects.  Each must have ``brand_name``,
        ``query_id``, ``engine``, and ``mentioned`` attributes.

    Returns
    -------
    Appearance rate as a float percentage (0-100).
    """
    relevant = [
        m
        for m in mentions
        if m.brand_name == brand and m.query_id == query_id and m.engine == engine
    ]
    if not relevant:
        return 0.0

    appeared = sum(1 for m in relevant if m.mentioned)
    return round((appeared / len(relevant)) * 100, 2)


def calculate_variance_stats(brand: str, rates: list[float]) -> dict[str, float]:
    """Compute descriptive statistics over a list of appearance rates.

    Parameters
    ----------
    brand:
        Brand name (included in the result for convenience).
    rates:
        A sequence of numeric rate values (e.g. daily appearance percentages).

    Returns
    -------
    Dict with keys: ``brand``, ``mean``, ``std_dev``, ``min``, ``max``,
    ``coefficient_of_variation``.
    """
    if not rates:
        return {
            "brand": brand,
            "mean": 0.0,
            "std_dev": 0.0,
            "min": 0.0,
            "max": 0.0,
            "coefficient_of_variation": 0.0,
        }

    mean = statistics.mean(rates)
    std_dev = statistics.pstdev(rates)  # population std-dev (we have all data points)
    rate_min = min(rates)
    rate_max = max(rates)
    cv = round(std_dev / mean, 4) if mean != 0 else 0.0

    return {
        "brand": brand,
        "mean": round(mean, 2),
        "std_dev": round(std_dev, 2),
        "min": round(rate_min, 2),
        "max": round(rate_max, 2),
        "coefficient_of_variation": cv,
    }


# ---------------------------------------------------------------------------
# Multi-day stability analysis
# ---------------------------------------------------------------------------

async def get_brand_stability(
    session: AsyncSession,
    brand_id: int,
    days: int = 7,
) -> dict[str, Any]:
    """Assess how stable a brand's SOV has been over the past *days* days.

    Queries the :class:`DailyShareOfVoice` table for the given brand and
    returns trend direction and volatility metrics.

    Parameters
    ----------
    session:
        An async SQLAlchemy session.
    brand_id:
        The numeric ID of the brand to analyse.  Used to look up the brand
        name from the first matching DailyShareOfVoice row.
    days:
        Number of trailing days to consider (default 7).

    Returns
    -------
    Dict with keys:
    - ``brand_id``
    - ``brand_name``
    - ``days_analyzed``
    - ``data_points`` -- number of daily SOV rows found
    - ``mean_sov``
    - ``std_dev``
    - ``min_sov``
    - ``max_sov``
    - ``coefficient_of_variation``
    - ``trend_direction`` -- ``"up"``, ``"down"``, or ``"stable"``
    - ``volatility_score`` -- 0 (rock-steady) to 100 (wildly unstable)
    """
    cutoff = date.today() - timedelta(days=days)

    stmt = (
        select(DailyShareOfVoice)
        .where(
            and_(
                DailyShareOfVoice.brand_id == brand_id,
                DailyShareOfVoice.date >= cutoff,
            )
        )
        .order_by(DailyShareOfVoice.date.asc())
    )

    result = await session.execute(stmt)
    rows = result.scalars().all()

    if not rows:
        return {
            "brand_id": brand_id,
            "brand_name": None,
            "days_analyzed": days,
            "data_points": 0,
            "mean_sov": 0.0,
            "std_dev": 0.0,
            "min_sov": 0.0,
            "max_sov": 0.0,
            "coefficient_of_variation": 0.0,
            "trend_direction": "stable",
            "volatility_score": 0.0,
        }

    brand_name = rows[0].brand_name

    # Aggregate SOV per date (sum across engines / query groups).
    daily_sovs: dict[date, float] = {}
    for row in rows:
        daily_sovs.setdefault(row.date, 0.0)
        daily_sovs[row.date] += row.share_of_voice

    sov_values = list(daily_sovs.values())
    var_stats = calculate_variance_stats(brand_name, sov_values)

    # ---- Trend direction --------------------------------------------------
    trend = _compute_trend(sov_values)

    # ---- Volatility score (0-100) -----------------------------------------
    # CV of 0 -> 0, CV of 1+ -> 100 (capped).
    cv = var_stats["coefficient_of_variation"]
    volatility = min(round(cv * 100, 1), 100.0)

    return {
        "brand_id": brand_id,
        "brand_name": brand_name,
        "days_analyzed": days,
        "data_points": len(sov_values),
        "mean_sov": var_stats["mean"],
        "std_dev": var_stats["std_dev"],
        "min_sov": var_stats["min"],
        "max_sov": var_stats["max"],
        "coefficient_of_variation": cv,
        "trend_direction": trend,
        "volatility_score": volatility,
    }


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _compute_trend(values: list[float]) -> str:
    """Return ``"up"``, ``"down"``, or ``"stable"`` based on a simple
    first-half vs second-half comparison.

    With fewer than 2 data points we always return ``"stable"``.
    """
    if len(values) < 2:
        return "stable"

    mid = len(values) // 2
    first_half_mean = statistics.mean(values[:mid]) if mid > 0 else 0.0
    second_half_mean = statistics.mean(values[mid:])

    # Require at least a 5 % relative shift to call a direction.
    if first_half_mean == 0:
        return "up" if second_half_mean > 0 else "stable"

    change_pct = (second_half_mean - first_half_mean) / first_half_mean
    if change_pct > 0.05:
        return "up"
    elif change_pct < -0.05:
        return "down"
    return "stable"
