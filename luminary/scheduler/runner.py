"""Job scheduling for Luminary query execution.

Spreads queries evenly across a configurable time window to avoid
rate limits and stay within budget.  Each job sends a single query to
a single engine for one sample, saves the raw response, and records
metadata in the database.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence

from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from luminary.analysis.analyzer import Analyzer
from luminary.config import LuminaryConfig
from luminary.engines.base import BaseEngine, EngineResponse
from luminary.engines.chatgpt import ChatGPTEngine
from luminary.engines.claude import ClaudeEngine
from luminary.engines.perplexity import PerplexityEngine
from luminary.storage.database import (
    detect_model_change,
    get_session,
    save_analysis_result,
)
from luminary.storage.object_store import ObjectStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Approximate per-call cost table (USD) — used for budget warnings only.
# Real billing is handled by the providers; these are conservative estimates
# so we can surface a heads-up before the cap is exceeded.
# ---------------------------------------------------------------------------

_ESTIMATED_COST_PER_CALL: dict[str, float] = {
    "chatgpt": 0.006,
    "perplexity": 0.005,
    "claude": 0.004,
}


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

@dataclass
class Job:
    """Represents a single query * engine * sample unit of work."""

    engine: BaseEngine
    query: object  # database Query row
    sample_number: int
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


# ---------------------------------------------------------------------------
# QueryRunner
# ---------------------------------------------------------------------------


class QueryRunner:
    """Orchestrates sending queries to AI engines on a spread schedule."""

    def __init__(self, config: LuminaryConfig) -> None:
        self.config = config
        self._engines: dict[str, BaseEngine] = {}
        self._object_store = ObjectStore(config.storage)
        self._total_estimated_cost: float = 0.0

    # -- engine helpers -----------------------------------------------------

    def _init_engines(self, engine_filter: str | None = None) -> None:
        """Lazily build engine instances based on config & optional filter."""
        engine_map: dict[str, tuple[type[BaseEngine], object]] = {
            "chatgpt": (ChatGPTEngine, self.config.engines.chatgpt),
            "perplexity": (PerplexityEngine, self.config.engines.perplexity),
            "claude": (ClaudeEngine, self.config.engines.claude),
        }

        self._engines.clear()
        for name, (cls, engine_cfg) in engine_map.items():
            if engine_filter and name != engine_filter:
                continue
            if not engine_cfg.enabled:
                logger.info("Engine %s is disabled — skipping.", name)
                continue
            try:
                self._engines[name] = cls(engine_cfg.model_dump())
            except ValueError as exc:
                logger.warning("Could not initialise engine %s: %s", name, exc)

        if not self._engines:
            logger.error(
                "No engines available%s.",
                f" (filter={engine_filter!r})" if engine_filter else "",
            )

    # -- budget helpers -----------------------------------------------------

    def _estimate_run_cost(self, job_count: int) -> float:
        """Return a rough total-cost estimate for *job_count* jobs."""
        avg = sum(_ESTIMATED_COST_PER_CALL.values()) / max(
            len(_ESTIMATED_COST_PER_CALL), 1
        )
        return job_count * avg

    def _check_budget(self, job_count: int) -> None:
        """Log a warning if the estimated spend approaches the monthly cap."""
        estimated = self._estimate_run_cost(job_count)
        cap = self.config.budget.monthly_cap_usd
        warn_threshold = cap * (self.config.budget.warn_at_percent / 100)

        # Accumulate across multiple run_all calls in the same process.
        projected = self._total_estimated_cost + estimated

        if projected >= cap:
            logger.warning(
                "Budget EXCEEDED: estimated spend $%.2f >= monthly cap $%.2f. "
                "Jobs will still run — set a hard limit upstream if needed.",
                projected,
                cap,
            )
        elif projected >= warn_threshold:
            logger.warning(
                "Budget warning: estimated spend $%.2f is %.0f%% of monthly cap $%.2f.",
                projected,
                (projected / cap) * 100,
                cap,
            )
        else:
            logger.info(
                "Estimated spend for this run: $%.2f (cap: $%.2f).",
                estimated,
                cap,
            )

    # -- scheduling ---------------------------------------------------------

    @staticmethod
    def _calculate_schedule(
        jobs: list[Job],
        spread_hours: int,
    ) -> list[tuple[float, Job]]:
        """Distribute *jobs* evenly across *spread_hours*.

        Returns a list of ``(delay_seconds, job)`` tuples where the first
        job has delay 0 and subsequent jobs are spaced evenly.
        """
        if not jobs:
            return []

        total_seconds = spread_hours * 3600
        count = len(jobs)

        if count == 1:
            return [(0.0, jobs[0])]

        interval = total_seconds / count
        return [(i * interval, job) for i, job in enumerate(jobs)]

    # -- core execution -----------------------------------------------------

    async def run_all(
        self,
        engine_filter: str | None = None,
        query_id: str | None = None,
    ) -> None:
        """Load queries, build a job list, schedule, and execute.

        Parameters
        ----------
        engine_filter:
            If set, restrict execution to this single engine name
            (e.g. ``"chatgpt"``).
        query_id:
            If set, only execute the query with this ID.  The run will
            be treated as *immediate* (no spread delay).
        """
        self._init_engines(engine_filter)
        if not self._engines:
            return

        # ---- load queries from the database --------------------------------
        async with get_session() as session:
            if query_id:
                queries = await session.get_active_queries(query_id=query_id)
            else:
                queries = await session.get_active_queries()

        if not queries:
            logger.warning("No active queries found%s.", f" for id={query_id}" if query_id else "")
            return

        # ---- build job list ------------------------------------------------
        samples = self.config.sampling.samples_per_query
        jobs: list[Job] = []
        for query in queries:
            for engine in self._engines.values():
                for sample_num in range(1, samples + 1):
                    jobs.append(Job(engine=engine, query=query, sample_number=sample_num))

        logger.info(
            "Prepared %d jobs (%d queries x %d engines x %d samples).",
            len(jobs),
            len(queries),
            len(self._engines),
            samples,
        )

        # ---- budget check --------------------------------------------------
        self._check_budget(len(jobs))

        # ---- schedule ------------------------------------------------------
        is_immediate = query_id is not None
        if is_immediate:
            schedule = [(0.0, job) for job in jobs]
        else:
            schedule = self._calculate_schedule(
                jobs, self.config.sampling.spread_across_hours
            )

        # ---- execute with progress bar -------------------------------------
        completed = 0
        errors = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        ) as progress:
            task_id: TaskID = progress.add_task("Running queries", total=len(schedule))

            start_time = time.monotonic()

            for delay, job in schedule:
                # Sleep until the scheduled moment (relative to start).
                elapsed = time.monotonic() - start_time
                wait = delay - elapsed
                if wait > 0:
                    await asyncio.sleep(wait)

                try:
                    await self._execute_job(job.engine, job.query, job.sample_number)
                    completed += 1
                except Exception:
                    errors += 1
                    logger.exception(
                        "Job %s failed (engine=%s, query=%s, sample=%d).",
                        job.job_id,
                        job.engine.engine_name,
                        getattr(job.query, "id", "?"),
                        job.sample_number,
                    )

                progress.advance(task_id)
                progress.update(
                    task_id,
                    description=(
                        f"Running queries  [green]{completed} ok[/green]"
                        f"  [red]{errors} err[/red]"
                    ),
                )

        self._total_estimated_cost += self._estimate_run_cost(len(jobs))
        logger.info("Run complete: %d succeeded, %d failed.", completed, errors)

    async def _execute_job(
        self,
        engine: BaseEngine,
        query: object,
        sample_number: int,
    ) -> None:
        """Send a single query to an engine, persist response and metadata.

        Parameters
        ----------
        engine:
            The engine adapter to call.
        query:
            A database row with at least ``.id`` and ``.prompt_text``.
        sample_number:
            Which sample iteration this is (1-based).
        """
        query_id: str = getattr(query, "id", str(query))
        prompt_text: str = getattr(query, "prompt_text", str(query))

        logger.debug(
            "Executing: engine=%s  query=%s  sample=%d",
            engine.engine_name,
            query_id,
            sample_number,
        )

        response: EngineResponse = await engine.query(
            prompt=prompt_text,
            query_id=query_id,
            sample_number=sample_number,
        )

        # ---- persist raw response to object store --------------------------
        storage_key = (
            f"{response.engine}/{query_id}/"
            f"sample_{sample_number}_{response.timestamp.strftime('%Y%m%dT%H%M%S')}.json"
        )
        await self._object_store.put(storage_key, response.model_dump_json())

        # ---- persist metadata to database ----------------------------------
        async with get_session() as session:
            await session.save_response(
                query_id=query_id,
                engine=response.engine,
                model_version=response.model_version,
                sample_number=sample_number,
                storage_ref=storage_key,
                timestamp=response.timestamp,
            )

            # ---- detect model version drift --------------------------------
            changed = await detect_model_change(
                session,
                engine_name=response.engine,
                reported_version=response.model_version,
            )
            if changed:
                logger.warning(
                    "Model version change detected for %s: now %s",
                    response.engine,
                    response.model_version,
                )

    # -- analysis -----------------------------------------------------------

    async def run_analysis(self) -> None:
        """Fetch unanalyzed responses and run the analysis pipeline."""
        analyzer = Analyzer(self.config.analysis)

        async with get_session() as session:
            unanalyzed = await session.get_unanalyzed_responses()

        if not unanalyzed:
            logger.info("No unanalyzed responses to process.")
            return

        logger.info("Analyzing %d responses.", len(unanalyzed))
        completed = 0
        errors = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        ) as progress:
            task_id: TaskID = progress.add_task("Analyzing", total=len(unanalyzed))

            for resp in unanalyzed:
                try:
                    # Retrieve raw text from object store.
                    raw_json = await self._object_store.get(resp.storage_ref)
                    engine_resp = EngineResponse.model_validate_json(raw_json)

                    result = await analyzer.analyze(engine_resp)

                    async with get_session() as session:
                        await save_analysis_result(session, result)

                    completed += 1
                except Exception:
                    errors += 1
                    logger.exception(
                        "Analysis failed for response %s.",
                        getattr(resp, "id", "?"),
                    )

                progress.advance(task_id)
                progress.update(
                    task_id,
                    description=(
                        f"Analyzing  [green]{completed} ok[/green]"
                        f"  [red]{errors} err[/red]"
                    ),
                )

        logger.info("Analysis complete: %d succeeded, %d failed.", completed, errors)
