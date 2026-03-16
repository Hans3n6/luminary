"""Citation-rate calculations for Luminary.

Tracks how often AI engines cite the user's own domain versus third-party
sources, with normalized scoring that accounts for engines that do not
support citations (e.g. Claude).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from luminary.storage.models import AnalysisResult, CitationRow

logger = logging.getLogger(__name__)

# Engines known to NOT include citations in their responses.
# These are excluded from the aggregate citation score but reported separately.
ENGINES_WITHOUT_CITATIONS: frozenset[str] = frozenset({"claude"})


# ---------------------------------------------------------------------------
# Pure calculations
# ---------------------------------------------------------------------------

def calculate_citation_rate(
    citations: list[CitationRow],
    user_domain: str,
) -> dict[str, Any]:
    """Compute citation-rate metrics from a list of citation rows.

    Parameters
    ----------
    citations:
        List of citation-row-like objects.  Each must have ``url`` and
        ``engine`` attributes.
    user_domain:
        The user's own domain (e.g. ``"example.com"``).  A citation is
        considered "owned" when its URL contains this domain.

    Returns
    -------
    Dict with:
    - ``total_citations``   -- int
    - ``owned_citations``   -- int
    - ``citation_rate``     -- float percentage (owned / total * 100)
    - ``by_engine``         -- dict[engine, {total, owned, rate}]
    """
    if not citations:
        return {
            "total_citations": 0,
            "owned_citations": 0,
            "citation_rate": 0.0,
            "by_engine": {},
        }

    domain_lower = user_domain.lower()

    engine_totals: dict[str, int] = defaultdict(int)
    engine_owned: dict[str, int] = defaultdict(int)

    for c in citations:
        engine_totals[c.engine] += 1
        if domain_lower in (c.url or "").lower():
            engine_owned[c.engine] += 1

    total = sum(engine_totals.values())
    owned = sum(engine_owned.values())
    rate = round((owned / total) * 100, 2) if total > 0 else 0.0

    by_engine: dict[str, dict[str, Any]] = {}
    for eng in sorted(engine_totals):
        eng_total = engine_totals[eng]
        eng_owned = engine_owned.get(eng, 0)
        by_engine[eng] = {
            "total": eng_total,
            "owned": eng_owned,
            "rate": round((eng_owned / eng_total) * 100, 2) if eng_total > 0 else 0.0,
        }

    return {
        "total_citations": total,
        "owned_citations": owned,
        "citation_rate": rate,
        "by_engine": by_engine,
    }


# ---------------------------------------------------------------------------
# Aggregated report
# ---------------------------------------------------------------------------

async def get_citation_report(
    session: AsyncSession,
    user_domain: str,
    *,
    date: date | None = None,
) -> dict[str, Any]:
    """Build a citation report with optional date filtering.

    Engines that do not support citations (e.g. Claude) are **excluded**
    from the aggregate score but included under a separate
    ``engines_without_citations`` key for transparency.

    Normalized scoring
    ------------------
    Each citation-supporting engine contributes equally to the aggregate
    score regardless of how many total citations it produces:

        aggregate = mean(per-engine citation rates)

    This prevents a high-volume engine from dominating the aggregate.

    Parameters
    ----------
    session:
        An async SQLAlchemy session.
    user_domain:
        Domain to match owned citations against.
    date:
        Optional date to restrict the report to.

    Returns
    -------
    Dict with:
    - ``user_domain``
    - ``date`` (str or ``"all"``)
    - ``aggregate_citation_rate`` -- normalized float (0-100)
    - ``per_engine`` -- dict of engine -> {total, owned, rate}
    - ``engines_without_citations`` -- dict of engine -> info note
    """
    stmt = select(CitationRow)

    if date is not None:
        start_dt = datetime.combine(date, datetime.min.time(), tzinfo=timezone.utc)
        end_dt = datetime.combine(date, datetime.max.time(), tzinfo=timezone.utc)
        stmt = stmt.where(
            and_(
                CitationRow.created_at >= start_dt,
                CitationRow.created_at <= end_dt,
            )
        )

    result = await session.execute(stmt)
    citations: list[CitationRow] = list(result.scalars().all())

    # Split into citation-supporting and non-supporting engines.
    supporting = [c for c in citations if c.engine not in ENGINES_WITHOUT_CITATIONS]
    non_supporting_engines: set[str] = set()
    for c in citations:
        if c.engine in ENGINES_WITHOUT_CITATIONS:
            non_supporting_engines.add(c.engine)

    raw = calculate_citation_rate(supporting, user_domain)

    # ---- Normalized aggregate ---------------------------------------------
    per_engine = raw["by_engine"]
    if per_engine:
        engine_rates = [info["rate"] for info in per_engine.values()]
        aggregate = round(sum(engine_rates) / len(engine_rates), 2)
    else:
        aggregate = 0.0

    # ---- Engines without citation support ---------------------------------
    excluded_info: dict[str, str] = {
        eng: "Engine does not support citations; excluded from aggregate."
        for eng in sorted(non_supporting_engines)
    }

    return {
        "user_domain": user_domain,
        "date": str(date) if date else "all",
        "aggregate_citation_rate": aggregate,
        "per_engine": per_engine,
        "engines_without_citations": excluded_info,
    }
