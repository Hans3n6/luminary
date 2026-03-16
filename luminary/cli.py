"""Luminary CLI – track brand share of voice across AI engines."""

from __future__ import annotations

import asyncio
from typing import Optional

import click
import typer
from rich.console import Console

app = typer.Typer(
    name="luminary",
    help="Track brand share of voice across AI engines.",
    no_args_is_help=True,
)

queries_app = typer.Typer(help="Manage queries.")
app.add_typer(queries_app, name="queries")

config_app = typer.Typer(help="View and update configuration.", invoke_without_command=True)
app.add_typer(config_app, name="config")

console = Console()


# ---------------------------------------------------------------------------
# Onboarding
# ---------------------------------------------------------------------------


@app.command()
def crawl(
    url: str = typer.Argument(..., help="Website URL to crawl and extract product info from."),
) -> None:
    """Crawl a website and extract product information."""
    try:
        from luminary.crawler.scraper import WebScraper
        from luminary.crawler.extractor import ProductExtractor

        console.print(f"[bold]Crawling[/bold] {url} ...")
        scraper = WebScraper()
        crawl_result = asyncio.run(scraper.crawl(url))
        console.print(f"  Scraped [green]{len(crawl_result.pages)}[/green] pages")
        if crawl_result.discovered_competitors:
            console.print(f"  Discovered competitors: {', '.join(crawl_result.discovered_competitors)}")

        console.print("[bold]Extracting[/bold] product info ...")
        extractor = ProductExtractor()
        product_info = extractor.extract(crawl_result)
        console.print(f"  Brand: [cyan]{product_info.brand_name}[/cyan]")
        console.print(f"  Product: [cyan]{product_info.product_name}[/cyan]")
        console.print(f"  Category: {product_info.category}")
        console.print(f"  Features: {', '.join(product_info.features[:5])}")
        console.print(f"  Target audience: {product_info.target_audience}")
        if product_info.competitors_mentioned:
            console.print(f"  Competitors: {', '.join(product_info.competitors_mentioned)}")

        # Save product info for query generation
        import json
        from pathlib import Path
        out = Path("data/product_info.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(product_info.model_dump(), indent=2))
        console.print(f"[green]Saved product info to {out}[/green]")
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command(name="generate-queries")
def generate_queries() -> None:
    """Generate queries from previously crawled data."""
    try:
        import json
        from pathlib import Path
        from luminary.crawler.extractor import ProductInfo
        from luminary.queries.generator import QueryGenerator

        product_file = Path("data/product_info.json")
        if not product_file.exists():
            console.print("[bold red]No product info found.[/bold red] Run `luminary crawl <url>` first.")
            raise typer.Exit(code=1)

        product_info = ProductInfo(**json.loads(product_file.read_text()))
        console.print(f"[bold]Generating queries[/bold] for {product_info.brand_name} ...")

        generator = QueryGenerator()
        queries = generator.generate(product_info)
        console.print(f"  Generated [green]{len(queries)}[/green] queries")
        for q in queries:
            console.print(f"  [{q.funnel_stage}] ({q.query_type}) {q.prompt_text}")

        # Save to queries.yaml (use mode="python" to serialize enums as plain strings)
        import yaml
        out = Path("config/queries.yaml")
        raw = [q.model_dump(mode="json") for q in queries]
        out.write_text(yaml.dump({"queries": raw}, default_flow_style=False))
        console.print(f"[green]Saved {len(queries)} queries to {out}[/green]")
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@queries_app.command(name="list")
def queries_list() -> None:
    """Show all queries with their tags."""
    try:
        from luminary.queries import list_queries

        list_queries()
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@queries_app.command(name="add")
def queries_add(
    prompt: str = typer.Argument(..., help="The query prompt text to add."),
) -> None:
    """Manually add a query."""
    try:
        from luminary.queries import add_query

        add_query(prompt)
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


@app.command()
def run(
    engine: Optional[str] = typer.Option(None, "--engine", "-e", help="Run for a specific engine only."),
    query_id: Optional[str] = typer.Option(None, "--query-id", "-q", help="Run a specific query by ID."),
) -> None:
    """Run queries across AI engines."""
    try:
        import json
        import yaml
        from datetime import date, datetime, timezone
        from pathlib import Path
        from luminary.config import load_config
        from luminary.engines.chatgpt import ChatGPTEngine
        from luminary.engines.perplexity import PerplexityEngine
        from luminary.engines.claude import ClaudeEngine
        from luminary.storage.object_store import ObjectStore
        from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

        config = load_config()
        queries_file = Path("config/queries.yaml")
        if not queries_file.exists():
            console.print("[bold red]No queries found.[/bold red] Run `luminary generate-queries` first.")
            raise typer.Exit(code=1)

        queries_data = yaml.safe_load(queries_file.read_text())["queries"]
        if query_id is not None:
            queries_data = [q for i, q in enumerate(queries_data) if str(i) == query_id]

        # Build engines
        engine_map = {
            "chatgpt": (ChatGPTEngine, config.engines.chatgpt),
            "perplexity": (PerplexityEngine, config.engines.perplexity),
            "claude": (ClaudeEngine, config.engines.claude),
        }
        engines = {}
        for name, (cls, eng_cfg) in engine_map.items():
            if engine and name != engine:
                continue
            if not eng_cfg.enabled:
                continue
            try:
                engines[name] = cls(eng_cfg.model_dump())
            except Exception as exc:
                console.print(f"  [yellow]Skipping {name}:[/yellow] {exc}")

        if not engines:
            console.print("[bold red]No engines available.[/bold red]")
            raise typer.Exit(code=1)

        samples = config.sampling.samples_per_query
        total_jobs = len(queries_data) * len(engines) * samples
        console.print(f"[bold]Running {total_jobs} jobs[/bold] ({len(queries_data)} queries x {len(engines)} engines x {samples} samples)")

        obj_store = ObjectStore(config.storage.local_path)
        completed = 0
        errors = 0
        today = date.today()

        async def _run_job(sem, eng_name, eng_instance, qi, prompt, sample_num, progress, task):
            nonlocal completed, errors
            async with sem:
                try:
                    resp = await eng_instance.query(
                        prompt=prompt,
                        query_id=str(qi),
                        sample_number=sample_num,
                    )
                    record = {
                        "query_id": str(qi),
                        "query_text": prompt,
                        "sample_number": sample_num,
                        "timestamp": resp.timestamp.isoformat(),
                        "model_version": resp.model_version,
                        "raw_response": resp.raw_response,
                        "prompt_sent": prompt,
                    }
                    obj_store.save_response(eng_name, record, today)
                    completed += 1
                except Exception as e:
                    errors += 1
                    console.print(f"  [red]Error[/red] {eng_name} q{qi} s{sample_num}: {e}")
                progress.advance(task)
                progress.update(task, description=f"Running  [green]{completed} ok[/green]  [red]{errors} err[/red]")

        async def _run_all() -> None:
            sem = asyncio.Semaphore(10)  # max 10 concurrent API calls
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
            ) as progress:
                task = progress.add_task("Running queries", total=total_jobs)
                tasks = []
                for qi, q in enumerate(queries_data):
                    prompt = q["prompt_text"]
                    for eng_name, eng_instance in engines.items():
                        for sample_num in range(1, samples + 1):
                            tasks.append(_run_job(sem, eng_name, eng_instance, qi, prompt, sample_num, progress, task))
                await asyncio.gather(*tasks)

        asyncio.run(_run_all())
        console.print(f"\n[bold green]Done![/bold green] {completed} succeeded, {errors} failed.")
        console.print(f"Raw responses saved to [cyan]data/responses/{today}/[/cyan]")
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command()
def analyze() -> None:
    """Run LLM analysis on unprocessed responses."""
    try:
        import json
        from datetime import date
        from pathlib import Path
        from luminary.config import load_config
        from luminary.analysis.analyzer import Analyzer, EngineResponse
        from luminary.storage.object_store import ObjectStore
        from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

        config = load_config()
        obj_store = ObjectStore(config.storage.local_path)
        user_domain = config.brand.domain

        # Load all responses from all dates
        dates = obj_store.list_dates()
        if not dates:
            console.print("[bold red]No responses found.[/bold red] Run `luminary run` first.")
            raise typer.Exit(code=1)

        # Collect all responses
        all_responses = []
        for d in dates:
            for engine_name in ["claude", "perplexity", "chatgpt"]:
                for record in obj_store.load_responses(engine_name, d):
                    all_responses.append((engine_name, record))

        console.print(f"[bold]Analyzing {len(all_responses)} responses[/bold] across {len(dates)} date(s)")

        # Get known brands from product info
        product_file = Path("data/product_info.json")
        known_brands = []
        if product_file.exists():
            pinfo = json.loads(product_file.read_text())
            known_brands = [pinfo.get("brand_name", "")] + pinfo.get("competitors_mentioned", [])
            known_brands = [b for b in known_brands if b]

        analyzer = Analyzer()
        results = []
        completed = 0
        errors = 0

        async def _analyze_all():
            nonlocal completed, errors

            sem = asyncio.Semaphore(15)  # concurrent LLM calls

            async def _analyze_one(eng_name, record, progress, task):
                nonlocal completed, errors
                async with sem:
                    try:
                        resp = EngineResponse(
                            raw_text=record["raw_response"],
                            engine=eng_name,
                            model_version=record.get("model_version", "unknown"),
                            query_id=record.get("query_id", ""),
                            raw_response_ref="",
                        )
                        result = await analyzer.analyze_response(
                            engine_response=resp,
                            query_text=record.get("query_text", record.get("prompt_sent", "")),
                            known_brands=known_brands,
                            user_domain=user_domain,
                        )
                        results.append(result)
                        completed += 1
                    except Exception as e:
                        errors += 1
                        console.print(f"  [red]Error[/red] {eng_name} q{record.get('query_id', '?')}: {e}")
                    progress.advance(task)
                    progress.update(task, description=f"Analyzing  [green]{completed} ok[/green]  [red]{errors} err[/red]")

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
            ) as progress:
                task = progress.add_task("Analyzing", total=len(all_responses))
                tasks = [_analyze_one(eng, rec, progress, task) for eng, rec in all_responses]
                await asyncio.gather(*tasks)

        asyncio.run(_analyze_all())

        # Save analysis results
        out = Path("data/analysis_results.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([r.model_dump(mode="json") for r in results], indent=2, default=str))

        console.print(f"\n[bold green]Done![/bold green] {completed} analyzed, {errors} failed.")
        console.print(f"Results saved to [cyan]{out}[/cyan]")

        # Quick summary
        all_brands: dict[str, int] = {}
        for r in results:
            for bm in r.brands_mentioned:
                if bm.mentioned:
                    all_brands[bm.brand_name] = all_brands.get(bm.brand_name, 0) + 1
        if all_brands:
            console.print("\n[bold]Top brands mentioned:[/bold]")
            for brand, count in sorted(all_brands.items(), key=lambda x: -x[1])[:15]:
                console.print(f"  {brand}: {count} mentions")
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


@app.command()
def report(
    engine: Optional[str] = typer.Option(None, "--engine", "-e", help="Filter by engine."),
    brand: Optional[str] = typer.Option(None, "--brand", "-b", help="Filter by brand."),
    funnel: Optional[str] = typer.Option(None, "--funnel", "-f", help="Filter by funnel stage."),
    date: Optional[str] = typer.Option(None, "--date", "-d", help="Filter by specific date (YYYY-MM-DD)."),
) -> None:
    """Show share of voice summary table."""
    try:
        import json
        from pathlib import Path
        from collections import defaultdict
        from luminary.reporting.tables import render_sov_report, render_engine_breakdown

        results_file = Path("data/analysis_results.json")
        if not results_file.exists():
            console.print("[bold red]No analysis results found.[/bold red] Run `luminary analyze` first.")
            raise typer.Exit(code=1)

        results = json.loads(results_file.read_text())

        # Optional filters
        if engine:
            results = [r for r in results if r.get("engine") == engine]
        if date:
            results = [r for r in results if r.get("timestamp", "").startswith(date)]

        # Aggregate brand metrics
        brand_stats: dict[str, dict] = defaultdict(lambda: {
            "mentions": 0, "total_samples": 0, "sentiments": [],
            "rec_strengths": [], "positions": [], "citations_owned": 0,
            "citations_total": 0, "by_engine": defaultdict(int),
            "engine_totals": defaultdict(int),
        })

        total_mentions = 0
        for r in results:
            eng = r.get("engine", "unknown")
            for bm in r.get("brands_mentioned", []):
                if not bm.get("mentioned", False):
                    continue
                if brand and brand.lower() not in bm.get("brand_name", "").lower():
                    continue
                bname = bm["brand_name"]
                stats = brand_stats[bname]
                stats["mentions"] += 1
                total_mentions += 1
                stats["by_engine"][eng] += 1

                sent_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
                stats["sentiments"].append(sent_map.get(bm.get("sentiment", "neutral"), 0.0))
                stats["rec_strengths"].append(bm.get("recommendation_strength", 3))
                if bm.get("position") is not None:
                    stats["positions"].append(bm["position"])

            for cit in r.get("citations", []):
                for bname in brand_stats:
                    brand_stats[bname]["citations_total"] += 1
                    if cit.get("is_owned"):
                        brand_stats[bname]["citations_owned"] += 1

        # Count total samples per engine for engine totals
        engine_sample_counts: dict[str, int] = defaultdict(int)
        for r in results:
            engine_sample_counts[r.get("engine", "unknown")] += 1

        # Build SOV table data
        sov_data = []
        for bname, stats in brand_stats.items():
            n = stats["mentions"]
            sov_data.append({
                "brand": bname,
                "share_pct": (n / total_mentions * 100) if total_mentions else 0,
                "appear_pct": (n / len(results) * 100) if results else 0,
                "avg_sentiment": sum(stats["sentiments"]) / len(stats["sentiments"]) if stats["sentiments"] else 0,
                "rec_strength": sum(stats["rec_strengths"]) / len(stats["rec_strengths"]) if stats["rec_strengths"] else 0,
                "citation_rate": 0.0,  # per-brand citation not tracked this way
                "_by_engine": stats["by_engine"],
            })

        sov_data.sort(key=lambda x: x["share_pct"], reverse=True)

        # Render main table
        from luminary.config import load_config
        config = load_config()
        title_parts = [config.project.category or "Share of Voice Report"]
        if engine:
            title_parts.append(f"Engine: {engine}")
        if date:
            title_parts.append(date)
        render_sov_report(sov_data[:20], " · ".join(title_parts), console=console)

        # Engine breakdown
        engine_data = []
        for row in sov_data[:10]:
            by_eng = row["_by_engine"]
            total_by_eng = {}
            for ename in ["chatgpt", "perplexity", "claude"]:
                eng_mentions = by_eng.get(ename, 0)
                eng_total = engine_sample_counts.get(ename, 1)
                total_by_eng[f"{ename}_pct"] = (eng_mentions / eng_total * 100) if eng_total else 0
            engine_data.append({"brand": row["brand"], **total_by_eng})

        if engine_data:
            console.print()
            render_engine_breakdown(engine_data, console=console)

    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command()
def compare(
    brand1: str = typer.Argument(..., help="First brand for comparison."),
    brand2: str = typer.Argument(..., help="Second brand for comparison."),
) -> None:
    """Head-to-head brand comparison."""
    try:
        import json
        from pathlib import Path
        from collections import defaultdict
        from luminary.reporting.tables import render_comparison

        results_file = Path("data/analysis_results.json")
        if not results_file.exists():
            console.print("[bold red]No analysis results found.[/bold red] Run `luminary analyze` first.")
            raise typer.Exit(code=1)

        results = json.loads(results_file.read_text())

        def _aggregate(search_term: str) -> dict:
            mentions = 0
            sentiments: list[float] = []
            rec_strengths: list[float] = []
            matched_name = search_term
            sent_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}

            for r in results:
                for bm in r.get("brands_mentioned", []):
                    if not bm.get("mentioned", False):
                        continue
                    if search_term.lower() not in bm.get("brand_name", "").lower():
                        continue
                    matched_name = bm["brand_name"]
                    mentions += 1
                    sentiments.append(sent_map.get(bm.get("sentiment", "neutral"), 0.0))
                    rec_strengths.append(bm.get("recommendation_strength", 3))

            total_mentions = 0
            for r in results:
                for bm in r.get("brands_mentioned", []):
                    if bm.get("mentioned", False):
                        total_mentions += 1

            return {
                "brand": matched_name,
                "share_pct": (mentions / total_mentions * 100) if total_mentions else 0,
                "appear_pct": (mentions / len(results) * 100) if results else 0,
                "avg_sentiment": sum(sentiments) / len(sentiments) if sentiments else 0,
                "rec_strength": sum(rec_strengths) / len(rec_strengths) if rec_strengths else 0,
                "citation_rate": 0.0,
            }

        brand1_data = _aggregate(brand1)
        brand2_data = _aggregate(brand2)

        render_comparison(brand1_data, brand2_data, console=console)

    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command()
def competitors() -> None:
    """Show auto-discovered competitors."""
    try:
        import json
        from pathlib import Path
        from luminary.reporting.tables import render_competitors

        results_file = Path("data/analysis_results.json")
        if not results_file.exists():
            console.print("[bold red]No analysis results found.[/bold red] Run `luminary analyze` first.")
            raise typer.Exit(code=1)

        product_file = Path("data/product_info.json")
        if not product_file.exists():
            console.print("[bold red]No product info found.[/bold red] Run `luminary crawl <url>` first.")
            raise typer.Exit(code=1)

        results = json.loads(results_file.read_text())
        product_info = json.loads(product_file.read_text())
        tracked_brand = product_info.get("brand_name", "")

        # Collect competitor brands: count mentions and find first seen timestamp
        brand_mentions: dict[str, int] = {}
        brand_first_seen: dict[str, str] = {}

        for r in results:
            timestamp = r.get("timestamp", "")
            for bm in r.get("brands_mentioned", []):
                if not bm.get("mentioned", False):
                    continue
                bname = bm.get("brand_name", "")
                if not bname or bname.lower() == tracked_brand.lower():
                    continue
                brand_mentions[bname] = brand_mentions.get(bname, 0) + 1
                if bname not in brand_first_seen or timestamp < brand_first_seen[bname]:
                    brand_first_seen[bname] = timestamp

        # Build competitors data sorted by mention_count descending
        competitors_data = sorted(
            [
                {
                    "brand": bname,
                    "first_seen": brand_first_seen[bname][:10] if brand_first_seen.get(bname) else "",
                    "mention_count": count,
                }
                for bname, count in brand_mentions.items()
            ],
            key=lambda x: x["mention_count"],
            reverse=True,
        )

        render_competitors(competitors_data, console=console)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command()
def citations() -> None:
    """Show citation tracking report."""
    try:
        import json
        from pathlib import Path
        from collections import defaultdict
        from luminary.config import load_config
        from luminary.reporting.tables import render_citations

        results_file = Path("data/analysis_results.json")
        if not results_file.exists():
            console.print("[bold red]No analysis results found.[/bold red] Run `luminary analyze` first.")
            raise typer.Exit(code=1)

        results = json.loads(results_file.read_text())

        # Determine the user's domain
        product_file = Path("data/product_info.json")
        if product_file.exists():
            product_info = json.loads(product_file.read_text())
            user_domain = product_info.get("domain", "")
        else:
            user_domain = ""
        if not user_domain:
            user_domain = load_config().brand.domain

        # Collect citation counts per engine
        engine_totals: dict[str, int] = defaultdict(int)
        engine_owned: dict[str, int] = defaultdict(int)

        for r in results:
            eng = r.get("engine", "unknown")
            for cit in r.get("citations", []):
                engine_totals[eng] += 1
                if cit.get("is_owned", False):
                    engine_owned[eng] += 1

        # Overall summary
        total_citations = sum(engine_totals.values())
        owned_citations = sum(engine_owned.values())
        owned_rate_pct = (owned_citations / total_citations * 100) if total_citations else 0.0

        # Build per-engine breakdown
        by_engine = []
        for eng in sorted(engine_totals.keys()):
            total = engine_totals[eng]
            owned = engine_owned[eng]
            rate = (owned / total * 100) if total else 0.0
            by_engine.append({
                "engine": eng,
                "total": total,
                "owned": owned,
                "rate_pct": rate,
            })

        citation_data = {
            "summary": {
                "total_citations": total_citations,
                "owned_citations": owned_citations,
                "owned_rate_pct": owned_rate_pct,
            },
            "by_engine": by_engine,
        }

        render_citations(citation_data, console=console)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command()
def trends() -> None:
    """Show daily trend data."""
    try:
        from luminary.reporting import show_trends

        show_trends()
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command()
def export(
    format: str = typer.Option(
        "csv",
        "--format",
        "-f",
        help="Export format.",
        click_type=click.Choice(["csv", "json"]),
    ),
) -> None:
    """Export data to CSV or JSON."""
    try:
        from luminary.reporting import export_data

        export_data(format=format)
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@config_app.callback(invoke_without_command=True)
def config_show(ctx: typer.Context) -> None:
    """Show current configuration."""
    if ctx.invoked_subcommand is not None:
        return
    try:
        from luminary.config import load_config

        cfg = load_config()
        console.print(cfg)
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@config_app.command(name="set")
def config_set(
    key: str = typer.Argument(..., help="Configuration key to set."),
    value: str = typer.Argument(..., help="Value to assign to the key."),
) -> None:
    """Set a configuration value."""
    try:
        from luminary.config import save_config_value

        save_config_value(key, value)
        console.print(f"[green]Set[/green] {key} = {value}")
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command(name="full-report")
def full_report() -> None:
    """Generate a comprehensive share-of-voice report with all insights."""
    try:
        import json
        from datetime import datetime
        from pathlib import Path
        from collections import defaultdict
        from luminary.config import load_config
        from luminary.reporting.tables import (
            render_sov_report,
            render_engine_breakdown,
            render_comparison,
            render_competitors,
            render_citations,
        )

        config = load_config()
        results_file = Path("data/analysis_results.json")
        product_file = Path("data/product_info.json")

        if not results_file.exists():
            console.print("[bold red]No analysis results found.[/bold red] Run `luminary analyze` first.")
            raise typer.Exit(code=1)

        results = json.loads(results_file.read_text())
        tracked_brand = ""
        user_domain = config.brand.domain
        if product_file.exists():
            pinfo = json.loads(product_file.read_text())
            tracked_brand = pinfo.get("brand_name", "")

        # ── Aggregate all brand metrics ──────────────────────────────────
        sent_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        brand_stats: dict[str, dict] = defaultdict(lambda: {
            "mentions": 0, "sentiments": [], "rec_strengths": [],
            "positions": [], "by_engine": defaultdict(int),
        })
        total_mentions = 0
        engine_sample_counts: dict[str, int] = defaultdict(int)

        for r in results:
            eng = r.get("engine", "unknown")
            engine_sample_counts[eng] += 1
            for bm in r.get("brands_mentioned", []):
                if not bm.get("mentioned", False):
                    continue
                bname = bm["brand_name"]
                stats = brand_stats[bname]
                stats["mentions"] += 1
                total_mentions += 1
                stats["by_engine"][eng] += 1
                stats["sentiments"].append(sent_map.get(bm.get("sentiment", "neutral"), 0.0))
                stats["rec_strengths"].append(bm.get("recommendation_strength", 3))
                if bm.get("position") is not None:
                    stats["positions"].append(bm["position"])

        # Build sorted SOV rows
        sov_data = []
        for bname, stats in brand_stats.items():
            n = stats["mentions"]
            sov_data.append({
                "brand": bname,
                "share_pct": (n / total_mentions * 100) if total_mentions else 0,
                "appear_pct": (n / len(results) * 100) if results else 0,
                "avg_sentiment": sum(stats["sentiments"]) / len(stats["sentiments"]) if stats["sentiments"] else 0,
                "rec_strength": sum(stats["rec_strengths"]) / len(stats["rec_strengths"]) if stats["rec_strengths"] else 0,
                "citation_rate": 0.0,
                "_by_engine": stats["by_engine"],
                "_mentions": n,
            })
        sov_data.sort(key=lambda x: x["share_pct"], reverse=True)

        # ════════════════════════════════════════════════════════════════
        # HEADER
        # ════════════════════════════════════════════════════════════════
        from rich.panel import Panel
        from rich.text import Text
        from rich.columns import Columns
        from rich.rule import Rule
        from datetime import date

        console.print()
        header_text = Text.assemble(
            ("LUMINARY", "bold cyan"),
            (" — Full GEO Share of Voice Report\n", "bold white"),
            (f"{config.project.category} · {date.today().isoformat()}", "dim"),
            ("\n"),
            (f"Tracked brand: {tracked_brand}", "bold green"),
            (f"  |  Engines: {', '.join(engine_sample_counts.keys())}", "dim"),
            (f"  |  Responses analyzed: {len(results)}", "dim"),
        )
        console.print(Panel(header_text, border_style="cyan", padding=(1, 2)))

        # ════════════════════════════════════════════════════════════════
        # 1. SHARE OF VOICE TABLE
        # ════════════════════════════════════════════════════════════════
        console.print(Rule("[bold]1. Share of Voice Rankings[/bold]", style="cyan"))
        console.print()
        render_sov_report(sov_data[:15], f"{config.project.category} · {date.today()}", console=console)

        # ════════════════════════════════════════════════════════════════
        # 2. ENGINE BREAKDOWN
        # ════════════════════════════════════════════════════════════════
        console.print()
        console.print(Rule("[bold]2. Engine Breakdown[/bold]", style="cyan"))
        console.print()
        engine_data = []
        for row in sov_data[:10]:
            by_eng = row["_by_engine"]
            eng_pcts = {}
            for ename in ["chatgpt", "perplexity", "claude"]:
                eng_mentions = by_eng.get(ename, 0)
                eng_total = engine_sample_counts.get(ename, 1)
                eng_pcts[f"{ename}_pct"] = (eng_mentions / eng_total * 100) if eng_total else 0
            engine_data.append({"brand": row["brand"], **eng_pcts})
        render_engine_breakdown(engine_data, console=console)

        # ════════════════════════════════════════════════════════════════
        # 3. HEAD-TO-HEAD: Tracked brand vs #1 competitor
        # ════════════════════════════════════════════════════════════════
        console.print()
        console.print(Rule("[bold]3. Head-to-Head Comparison[/bold]", style="cyan"))
        console.print()

        tracked_row = next((r for r in sov_data if tracked_brand.lower() in r["brand"].lower()), None)
        top_competitor = next((r for r in sov_data if tracked_brand.lower() not in r["brand"].lower()), None)

        if tracked_row and top_competitor:
            render_comparison(tracked_row, top_competitor, console=console)
        else:
            console.print("  [dim]Not enough data for comparison.[/dim]")

        # ════════════════════════════════════════════════════════════════
        # 4. AUTO-DISCOVERED COMPETITORS
        # ════════════════════════════════════════════════════════════════
        console.print()
        console.print(Rule("[bold]4. Auto-Discovered Competitors[/bold]", style="cyan"))
        console.print()

        competitors_data = []
        for row in sov_data:
            if tracked_brand.lower() in row["brand"].lower():
                continue
            # Find first seen timestamp
            first_seen = "unknown"
            for r in results:
                for bm in r.get("brands_mentioned", []):
                    if bm.get("brand_name") == row["brand"] and bm.get("mentioned"):
                        ts = r.get("timestamp", "")
                        if ts:
                            first_seen = ts[:10]
                            break
                if first_seen != "unknown":
                    break
            competitors_data.append({
                "brand": row["brand"],
                "first_seen": first_seen,
                "mention_count": row["_mentions"],
            })

        render_competitors(competitors_data[:20], console=console)

        # ════════════════════════════════════════════════════════════════
        # 5. CITATION TRACKING
        # ════════════════════════════════════════════════════════════════
        console.print()
        console.print(Rule("[bold]5. Citation Tracking[/bold]", style="cyan"))
        console.print()

        engine_citations: dict[str, dict] = defaultdict(lambda: {"total": 0, "owned": 0})
        for r in results:
            eng = r.get("engine", "unknown")
            for cit in r.get("citations", []):
                engine_citations[eng]["total"] += 1
                if cit.get("is_owned"):
                    engine_citations[eng]["owned"] += 1

        total_cit = sum(v["total"] for v in engine_citations.values())
        owned_cit = sum(v["owned"] for v in engine_citations.values())

        citation_data = {
            "summary": {
                "total_citations": total_cit,
                "owned_citations": owned_cit,
                "owned_rate_pct": (owned_cit / total_cit * 100) if total_cit else 0,
            },
            "by_engine": sorted([
                {
                    "engine": eng,
                    "total": v["total"],
                    "owned": v["owned"],
                    "rate_pct": (v["owned"] / v["total"] * 100) if v["total"] else 0,
                }
                for eng, v in engine_citations.items()
            ], key=lambda x: x["engine"]),
        }
        render_citations(citation_data, console=console)

        # ════════════════════════════════════════════════════════════════
        # 6. KEY INSIGHTS
        # ════════════════════════════════════════════════════════════════
        console.print()
        console.print(Rule("[bold]6. Key Insights[/bold]", style="cyan"))
        console.print()

        # Find tracked brand stats
        if tracked_row:
            rank = sov_data.index(tracked_row) + 1
            console.print(f"  [bold cyan]{tracked_brand}[/bold cyan] ranks [bold]#{rank}[/bold] out of {len(sov_data)} brands mentioned by AI engines.\n")

            # Sentiment comparison
            avg_competitor_sentiment = sum(
                r["avg_sentiment"] for r in sov_data if tracked_brand.lower() not in r["brand"].lower()
            ) / max(len(sov_data) - 1, 1)
            sent_diff = tracked_row["avg_sentiment"] - avg_competitor_sentiment
            if sent_diff < -0.2:
                console.print(f"  [yellow]Sentiment gap:[/yellow] {tracked_brand} ({tracked_row['avg_sentiment']:+.2f}) trails the competitor average ({avg_competitor_sentiment:+.2f}) by {abs(sent_diff):.2f} points.")
                console.print(f"  [dim]  AI engines mention the brand but don't describe it as favorably as competitors.[/dim]")
            elif sent_diff > 0.2:
                console.print(f"  [green]Sentiment lead:[/green] {tracked_brand} ({tracked_row['avg_sentiment']:+.2f}) outperforms the competitor average ({avg_competitor_sentiment:+.2f}).")
            else:
                console.print(f"  [dim]Sentiment is in line with competitor average ({avg_competitor_sentiment:+.2f}).[/dim]")

            # Recommendation strength
            avg_competitor_rec = sum(
                r["rec_strength"] for r in sov_data if tracked_brand.lower() not in r["brand"].lower()
            ) / max(len(sov_data) - 1, 1)
            rec_diff = tracked_row["rec_strength"] - avg_competitor_rec
            if rec_diff < -0.3:
                console.print(f"  [yellow]Recommendation gap:[/yellow] {tracked_brand} ({tracked_row['rec_strength']:.1f}/5) is recommended less strongly than competitors ({avg_competitor_rec:.1f}/5).")
            console.print()

            # Citation insight
            if owned_cit == 0 and total_cit > 0:
                console.print(f"  [yellow]Citation gap:[/yellow] {total_cit} total citations found but none point to {user_domain or tracked_brand}.")
                console.print(f"  [dim]  The brand's content is not being used as a source by AI engines. Improving content authority and SEO could help.[/dim]")
            console.print()

            # Top threats
            if top_competitor:
                console.print(f"  [bold]Top competitor:[/bold] {top_competitor['brand']} ({top_competitor['share_pct']:.1f}% SOV, {top_competitor['avg_sentiment']:+.2f} sentiment, {top_competitor['rec_strength']:.1f}/5 rec)")
            console.print()

        console.print(Rule(style="cyan"))
        console.print(f"[dim]Report generated by Luminary v0.1.0 · {datetime.now().strftime('%Y-%m-%d %H:%M')}[/dim]\n")

    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point."""
    app()


if __name__ == "__main__":
    main()
