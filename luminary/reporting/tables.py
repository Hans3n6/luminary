"""Rich terminal table rendering for Luminary reports.

Provides colorful, formatted tables for share-of-voice data,
engine breakdowns, brand comparisons, competitor discovery,
citation tracking, and daily trend lines.
"""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _sov_color(value: float) -> str:
    """Return a Rich colour name based on share-of-voice percentage."""
    if value >= 25.0:
        return "green"
    if value >= 10.0:
        return "yellow"
    return "red"


def _sentiment_color(value: float) -> str:
    """Colour for average sentiment score (-1 to +1 range)."""
    if value >= 0.3:
        return "green"
    if value >= -0.1:
        return "yellow"
    return "red"


def _pct(value: float | int | None, decimals: int = 1) -> str:
    """Format a numeric value as a percentage string."""
    if value is None:
        return "—"
    return f"{value:.{decimals}f}%"


def _signed(value: float | None) -> str:
    """Format a float with explicit +/- sign."""
    if value is None:
        return "—"
    return f"{value:+.2f}"


# ---------------------------------------------------------------------------
# Sparkline / ASCII chart helper
# ---------------------------------------------------------------------------

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def _sparkline(values: list[float]) -> str:
    """Render a list of floats as a Unicode sparkline string."""
    if not values:
        return ""
    lo = min(values)
    hi = max(values)
    span = hi - lo if hi != lo else 1.0
    return "".join(
        _SPARK_CHARS[min(int((v - lo) / span * (len(_SPARK_CHARS) - 1)), len(_SPARK_CHARS) - 1)]
        for v in values
    )


# ---------------------------------------------------------------------------
# Public rendering functions
# ---------------------------------------------------------------------------


def render_sov_report(
    data: list[dict],
    title: str = "Share of Voice Report",
    *,
    console: Console | None = None,
) -> None:
    """Render the main share-of-voice summary table.

    Each dict in *data* should contain at least::

        {
            "brand": str,
            "share_pct": float,       # Share (%)
            "appear_pct": float,      # Appearance %
            "avg_sentiment": float,   # Avg Sentiment score
            "rec_strength": float,    # Recommendation Strength (/5)
            "citation_rate": float,   # Citation Rate (%)
        }
    """
    console = console or Console()

    # Header panel
    header = Text(f"LUMINARY — {title}", style="bold cyan", justify="center")
    console.print(Panel(header, expand=True, border_style="cyan"))

    table = Table(
        show_header=True,
        header_style="bold white",
        border_style="bright_black",
        title_justify="left",
        pad_edge=True,
    )

    table.add_column("Brand", style="bold", min_width=14)
    table.add_column("Share (%)", justify="center", min_width=9)
    table.add_column("Appear %", justify="center", min_width=8)
    table.add_column("Avg Sent.", justify="center", min_width=9)
    table.add_column("Rec Str", justify="center", min_width=7)
    table.add_column("Cit Rate", justify="center", min_width=9)

    for row in data:
        share = row.get("share_pct", 0.0)
        color = _sov_color(share)

        table.add_row(
            row.get("brand", "—"),
            Text(_pct(share), style=color),
            _pct(row.get("appear_pct")),
            Text(_signed(row.get("avg_sentiment")), style=_sentiment_color(row.get("avg_sentiment", 0.0))),
            f"{row.get('rec_strength', 0):.1f}/5",
            _pct(row.get("citation_rate")),
        )

    console.print(table)


def render_engine_breakdown(
    data: list[dict],
    *,
    console: Console | None = None,
) -> None:
    """Render per-engine SOV breakdown.

    Each dict in *data* should contain::

        {
            "brand": str,
            "chatgpt_pct": float,
            "perplexity_pct": float,
            "claude_pct": float,
        }
    """
    console = console or Console()

    header = Text("Engine Breakdown — SOV by AI Engine", style="bold cyan", justify="center")
    console.print(Panel(header, expand=True, border_style="cyan"))

    table = Table(
        show_header=True,
        header_style="bold white",
        border_style="bright_black",
    )

    table.add_column("Brand", style="bold", min_width=14)
    table.add_column("ChatGPT", justify="center", min_width=9)
    table.add_column("Perplexity", justify="center", min_width=11)
    table.add_column("Claude", justify="center", min_width=9)

    for row in data:
        table.add_row(
            row.get("brand", "—"),
            Text(_pct(row.get("chatgpt_pct")), style=_sov_color(row.get("chatgpt_pct", 0))),
            Text(_pct(row.get("perplexity_pct")), style=_sov_color(row.get("perplexity_pct", 0))),
            Text(_pct(row.get("claude_pct")), style=_sov_color(row.get("claude_pct", 0))),
        )

    console.print(table)


def render_comparison(
    brand1_data: dict,
    brand2_data: dict,
    *,
    console: Console | None = None,
) -> None:
    """Side-by-side comparison of two brands across all metrics.

    Each brand dict should follow the same schema as a single row in
    :func:`render_sov_report`.
    """
    console = console or Console()

    b1 = brand1_data.get("brand", "Brand 1")
    b2 = brand2_data.get("brand", "Brand 2")

    header = Text(f"Head-to-Head: {b1} vs {b2}", style="bold cyan", justify="center")
    console.print(Panel(header, expand=True, border_style="cyan"))

    table = Table(
        show_header=True,
        header_style="bold white",
        border_style="bright_black",
    )

    table.add_column("Metric", style="bold", min_width=18)
    table.add_column(b1, justify="center", min_width=14)
    table.add_column(b2, justify="center", min_width=14)
    table.add_column("Delta", justify="center", min_width=10)

    metrics = [
        ("Share (%)", "share_pct", _pct),
        ("Appear %", "appear_pct", _pct),
        ("Avg Sent.", "avg_sentiment", _signed),
        ("Rec Str", "rec_strength", lambda v: f"{v:.1f}/5" if v is not None else "—"),
        ("Cit Rate", "citation_rate", _pct),
    ]

    for label, key, fmt in metrics:
        v1 = brand1_data.get(key)
        v2 = brand2_data.get(key)

        if v1 is not None and v2 is not None:
            delta = v1 - v2
            delta_str = _signed(delta)
            if delta > 0:
                delta_style = "green"
            elif delta < 0:
                delta_style = "red"
            else:
                delta_style = "white"
        else:
            delta_str = "—"
            delta_style = "white"

        table.add_row(
            label,
            fmt(v1) if v1 is not None else "—",
            fmt(v2) if v2 is not None else "—",
            Text(delta_str, style=delta_style),
        )

    console.print(table)


def render_competitors(
    competitors: list[dict],
    *,
    console: Console | None = None,
) -> None:
    """Render auto-discovered competitors.

    Each dict should contain::

        {
            "brand": str,
            "first_seen": str,       # ISO date string
            "mention_count": int,
        }
    """
    console = console or Console()

    header = Text("Auto-Discovered Competitors", style="bold cyan", justify="center")
    console.print(Panel(header, expand=True, border_style="cyan"))

    table = Table(
        show_header=True,
        header_style="bold white",
        border_style="bright_black",
    )

    table.add_column("Brand", style="bold", min_width=16)
    table.add_column("First Seen", justify="center", min_width=12)
    table.add_column("Mentions", justify="center", min_width=9)

    # Sort by mention count descending for readability
    sorted_comps = sorted(competitors, key=lambda c: c.get("mention_count", 0), reverse=True)

    for comp in sorted_comps:
        table.add_row(
            comp.get("brand", "—"),
            comp.get("first_seen", "—"),
            str(comp.get("mention_count", 0)),
        )

    console.print(table)


def render_citations(
    citation_data: dict,
    *,
    console: Console | None = None,
) -> None:
    """Render citation tracking report.

    *citation_data* should have the shape::

        {
            "summary": {
                "total_citations": int,
                "owned_citations": int,
                "owned_rate_pct": float,
            },
            "by_engine": [
                {
                    "engine": str,
                    "total": int,
                    "owned": int,
                    "rate_pct": float,
                },
                ...
            ],
        }
    """
    console = console or Console()

    header = Text("Citation Tracking Report", style="bold cyan", justify="center")
    console.print(Panel(header, expand=True, border_style="cyan"))

    # Summary line
    summary = citation_data.get("summary", {})
    total = summary.get("total_citations", 0)
    owned = summary.get("owned_citations", 0)
    owned_rate = summary.get("owned_rate_pct", 0.0)

    console.print(
        f"  Total citations: [bold]{total}[/bold]  |  "
        f"Owned: [bold green]{owned}[/bold green]  |  "
        f"Owned rate: [bold]{_pct(owned_rate)}[/bold]\n"
    )

    # Per-engine table
    table = Table(
        show_header=True,
        header_style="bold white",
        border_style="bright_black",
    )

    table.add_column("Engine", style="bold", min_width=14)
    table.add_column("Total Cit.", justify="center", min_width=10)
    table.add_column("Owned", justify="center", min_width=7)
    table.add_column("Owned Rate", justify="center", min_width=10)

    for eng in citation_data.get("by_engine", []):
        rate = eng.get("rate_pct", 0.0)
        rate_color = "green" if rate >= 30 else ("yellow" if rate >= 15 else "red")

        table.add_row(
            eng.get("engine", "—"),
            str(eng.get("total", 0)),
            str(eng.get("owned", 0)),
            Text(_pct(rate), style=rate_color),
        )

    console.print(table)


def render_trends(
    trend_data: list[dict],
    *,
    console: Console | None = None,
) -> None:
    """Render daily SOV trends using Unicode sparklines.

    Each dict in *trend_data* should contain::

        {
            "brand": str,
            "dates": list[str],          # ISO date strings
            "values": list[float],       # SOV % per date
        }
    """
    console = console or Console()

    header = Text("Daily SOV Trends", style="bold cyan", justify="center")
    console.print(Panel(header, expand=True, border_style="cyan"))

    table = Table(
        show_header=True,
        header_style="bold white",
        border_style="bright_black",
    )

    table.add_column("Brand", style="bold", min_width=14)
    table.add_column("Trend", min_width=20)
    table.add_column("Latest", justify="center", min_width=9)
    table.add_column("Change", justify="center", min_width=9)

    for row in trend_data:
        values = row.get("values", [])
        spark = _sparkline(values)
        latest = values[-1] if values else None

        if len(values) >= 2:
            change = values[-1] - values[0]
            change_str = _signed(change)
            change_style = "green" if change > 0 else ("red" if change < 0 else "white")
        else:
            change_str = "—"
            change_style = "white"

        table.add_row(
            row.get("brand", "—"),
            spark,
            _pct(latest),
            Text(change_str, style=change_style),
        )

    console.print(table)
