"""Query CRUD, tagging, and organization for Luminary.

Provides a ``QueryManager`` that persists queries through SQLAlchemy (async)
and supports YAML import/export for the config/queries.yaml file.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import yaml
from pydantic import BaseModel, Field
from sqlalchemy import Boolean, Column, DateTime, String, Text, select, update, delete
from sqlalchemy.ext.asyncio import AsyncSession

from luminary.queries.generator import FunnelStage, QueryType
from luminary.storage.database import Base, get_async_session


# ---------------------------------------------------------------------------
# SQLAlchemy ORM model
# ---------------------------------------------------------------------------


class QueryRow(Base):
    """Persistent representation of a query in the database."""

    __tablename__ = "queries"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    prompt_text = Column(Text, nullable=False)
    query_type = Column(String(20), nullable=False)
    funnel_stage = Column(String(20), nullable=False)
    tags = Column(Text, nullable=False, default="")  # comma-separated
    active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Pydantic transfer objects
# ---------------------------------------------------------------------------


class QueryRecord(BaseModel):
    """Read-friendly representation of a stored query."""

    id: str
    prompt_text: str
    query_type: QueryType
    funnel_stage: FunnelStage
    tags: list[str] = Field(default_factory=list)
    active: bool = True
    created_at: datetime | None = None
    updated_at: datetime | None = None

    model_config = {"from_attributes": True}


class QueryFilter(BaseModel):
    """Filter criteria for listing queries."""

    query_type: QueryType | None = None
    funnel_stage: FunnelStage | None = None
    tags: list[str] | None = None
    active: bool | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tags_to_str(tags: list[str]) -> str:
    return ",".join(t.strip() for t in tags if t.strip())


def _str_to_tags(raw: str) -> list[str]:
    if not raw:
        return []
    return [t.strip() for t in raw.split(",") if t.strip()]


def _row_to_record(row: QueryRow) -> QueryRecord:
    return QueryRecord(
        id=row.id,
        prompt_text=row.prompt_text,
        query_type=QueryType(row.query_type),
        funnel_stage=FunnelStage(row.funnel_stage),
        tags=_str_to_tags(row.tags),
        active=row.active,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class QueryManager:
    """CRUD manager for queries, backed by an async SQLAlchemy session.

    Usage::

        async with get_async_session() as session:
            mgr = QueryManager(session)
            await mgr.add(query_record)
            all_queries = await mgr.list_all()
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    # -- Create -------------------------------------------------------------

    async def add(self, query: QueryRecord) -> QueryRecord:
        """Insert a new query into the database.

        If ``query.id`` is empty a UUID will be generated automatically.

        Returns the persisted ``QueryRecord`` (with generated id/timestamps).
        """
        row = QueryRow(
            id=query.id or str(uuid.uuid4()),
            prompt_text=query.prompt_text,
            query_type=query.query_type.value,
            funnel_stage=query.funnel_stage.value,
            tags=_tags_to_str(query.tags),
            active=query.active,
        )
        self._session.add(row)
        await self._session.flush()
        await self._session.refresh(row)
        return _row_to_record(row)

    # -- Read ---------------------------------------------------------------

    async def list_all(
        self,
        filters: QueryFilter | None = None,
    ) -> list[QueryRecord]:
        """Return queries matching the optional *filters*.

        When *filters* is ``None`` every query is returned.
        """
        stmt = select(QueryRow)

        if filters is not None:
            if filters.query_type is not None:
                stmt = stmt.where(QueryRow.query_type == filters.query_type.value)
            if filters.funnel_stage is not None:
                stmt = stmt.where(QueryRow.funnel_stage == filters.funnel_stage.value)
            if filters.active is not None:
                stmt = stmt.where(QueryRow.active == filters.active)
            if filters.tags:
                # Match rows containing ALL requested tags.
                for tag in filters.tags:
                    stmt = stmt.where(QueryRow.tags.contains(tag))

        stmt = stmt.order_by(QueryRow.created_at)
        result = await self._session.execute(stmt)
        rows: Sequence[QueryRow] = result.scalars().all()
        return [_row_to_record(r) for r in rows]

    # -- Update -------------------------------------------------------------

    async def update_tags(self, query_id: str, tags: list[str]) -> QueryRecord | None:
        """Replace the tag list for a query. Returns ``None`` if not found."""
        now = datetime.now(timezone.utc)
        stmt = (
            update(QueryRow)
            .where(QueryRow.id == query_id)
            .values(tags=_tags_to_str(tags), updated_at=now)
        )
        result = await self._session.execute(stmt)
        if result.rowcount == 0:
            return None

        await self._session.flush()
        row = await self._session.get(QueryRow, query_id)
        return _row_to_record(row) if row else None

    # -- Delete -------------------------------------------------------------

    async def remove(self, query_id: str) -> bool:
        """Delete a query by id. Returns ``True`` if a row was removed."""
        stmt = delete(QueryRow).where(QueryRow.id == query_id)
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount > 0

    # -- YAML I/O -----------------------------------------------------------

    async def save_to_yaml(self, path: str | Path) -> int:
        """Export all active queries to a YAML file.

        Parameters
        ----------
        path:
            Destination file (typically ``config/queries.yaml``).

        Returns
        -------
        int
            Number of queries written.
        """
        records = await self.list_all(QueryFilter(active=True))
        payload = {
            "queries": [
                {
                    "id": r.id,
                    "prompt_text": r.prompt_text,
                    "query_type": r.query_type.value,
                    "funnel_stage": r.funnel_stage.value,
                    "tags": r.tags,
                }
                for r in records
            ]
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            yaml.dump(payload, fh, default_flow_style=False, sort_keys=False)
        return len(records)

    async def load_from_yaml(self, path: str | Path) -> list[QueryRecord]:
        """Import queries from a YAML file, upserting into the database.

        Existing queries (matched by id) are skipped; new ones are inserted.

        Parameters
        ----------
        path:
            Source file (typically ``config/queries.yaml``).

        Returns
        -------
        list[QueryRecord]
            The records that were newly inserted.
        """
        path = Path(path)
        if not path.exists():
            return []

        with open(path, "r") as fh:
            raw = yaml.safe_load(fh) or {}

        entries: list[dict] = raw.get("queries", [])
        inserted: list[QueryRecord] = []

        for entry in entries:
            qid = entry.get("id", str(uuid.uuid4()))
            existing = await self._session.get(QueryRow, qid)
            if existing is not None:
                continue

            record = QueryRecord(
                id=qid,
                prompt_text=entry["prompt_text"],
                query_type=QueryType(entry["query_type"]),
                funnel_stage=FunnelStage(entry["funnel_stage"]),
                tags=entry.get("tags", []),
            )
            saved = await self.add(record)
            inserted.append(saved)

        return inserted
