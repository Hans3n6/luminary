# Luminary — GEO Share of Voice Tracker

## Product Specification

---

## 1. Overview

**Luminary** is a Python CLI tool that tracks how brands are mentioned, recommended, and cited across generative AI engines (ChatGPT, Perplexity, Claude). It provides a "share of voice" metric for the emerging GEO (Generative Engine Optimization) space — showing which brands win visibility when users ask AI for recommendations.

**Project type:** Passion project / portfolio piece for LinkedIn
**Timeline:** Weekend MVP
**Budget:** < $20/month in API costs
**Output:** Rich terminal tables via CLI, JSON/CSV exports

---

## 2. Core Concept

When someone asks ChatGPT "What's the best SEO tool?", the AI response implicitly ranks and recommends brands. Luminary systematically tracks these responses across multiple AI engines, analyzes them with LLM-powered extraction, and surfaces:

- Which brands get mentioned most often
- How they're described (sentiment, recommendation strength)
- Whether the user's content is cited as a source
- How stable/volatile these mentions are across repeated queries
- Competitors the user didn't know existed in their space

---

## 3. Architecture

### 3.1 High-Level Pipeline

```
Website Crawl → Query Generation → Multi-Engine Sampling → LLM Analysis → Structured Storage → Rich CLI Output
```

### 3.2 Tech Stack

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Language | Python 3.11+ | Best ecosystem for LLM APIs, scraping, data processing |
| Framework | Minimal scripts + CLI | Weekend timeline; no framework overhead. Add FastAPI later if needed |
| Database | PostgreSQL | Structured data: queries, analysis results, metrics |
| Object Store | S3-compatible (or local filesystem for MVP) | Raw AI responses stored as daily JSONL batches |
| Task Queue | Simple scheduler spreading jobs across the day | No need for Celery/Redis for MVP; Python `schedule` or cron |
| CLI Output | `rich` library | Colorful terminal tables, progress bars, sparklines |
| Web Scraper | `requests` + `BeautifulSoup` / `Playwright` | Real scraper for website crawl onboarding |

### 3.3 API Access Strategy

| Engine | Access Method | Cost |
|--------|--------------|------|
| Perplexity | Perplexity API (free tier available) | Free |
| ChatGPT | OpenAI API (gpt-4o-mini for queries) | ~$0.15/1M input tokens |
| Claude | Anthropic API (claude-3-haiku for queries) | ~$0.25/1M input tokens |
| Analysis LLM | Claude Haiku (claude-haiku-4-5) | ~$0.80/1M input tokens |

**Cost optimization:** Use the cheapest viable model per engine for query execution. Reserve Haiku for the analysis/extraction layer. Perplexity's free tier handles one engine at zero cost.

---

## 4. Features

### 4.1 Website Crawler (Onboarding)

**Purpose:** Automatically extract product information from a brand's website to generate relevant tracking queries.

**Behavior:**
- Accepts a URL (brand's website)
- Performs a real scrape using `requests`/`BeautifulSoup` (with `Playwright` fallback for JS-heavy sites)
- Extracts: product name, features, pricing tiers, target audience, key pages
- Also crawls discovered competitor websites for comparative context
- Feeds extracted data to the query generation step

**Crawl scope:**
- Follows sitemap.xml if available
- Crawls key pages: homepage, product pages, pricing, features, about
- Does NOT deep-crawl entire sites — targets high-value pages only
- Competitor sites discovered via the brand's own content (e.g., comparison pages, "alternatives to" pages)

**MVP simplification:** Start with homepage + sitemap top-level pages. Skip Playwright; use `requests` only. Competitor crawling can be limited to 2-3 discovered competitors.

### 4.2 Hybrid Query Generation

**Purpose:** Generate the prompts that will be sent to AI engines.

**Behavior:**
- System generates queries based on crawled website data + product category
- User can edit, add, remove, and organize queries via a YAML/JSON config file
- Query types to generate:
  - **Direct:** "What is [brand]?" / "Tell me about [brand]"
  - **Category:** "What's the best [category] tool?" / "Top [category] tools in 2026"
  - **Comparative:** "[Brand A] vs [Brand B]"
  - **Use-case:** "Best tool for [specific use case extracted from website]"
  - **Problem-solving:** "How do I [task that the product solves]?"

**Query organization (multi-dimensional):**
- Queries can be tagged across multiple overlapping dimensions:
  - **Funnel stage:** Awareness, Consideration, Decision
  - **Topic cluster:** auto-grouped by semantic similarity
  - **Product line:** if the brand has multiple products
- Cross-filtering supported in output/reporting

### 4.3 Multi-Engine Sampling

**Purpose:** Send each query to multiple AI engines and collect raw responses.

**Behavior:**
- Sends each query to: ChatGPT, Perplexity, Claude
- Runs **3 samples per query per engine** (configurable) to track variance
- Spreads queries across the day to avoid rate limits and stay within budget
- Stores raw responses in object store as daily JSONL batches partitioned by date

**Variance tracking:**
- Primary metric: **appearance rate** — "Brand X appeared in 7/10 samples" (percentage)
- Reported per brand, per query, per engine

**Scheduling:**
- Jobs distributed evenly across a 24-hour window
- Simple Python scheduler (no Celery needed for MVP)
- Graceful handling if an API is temporarily unavailable (skip, log, retry next cycle)

### 4.4 LLM Analysis (Full Context Parse)

**Purpose:** Extract structured brand mention data from each raw AI response.

**Analysis approach (hybrid):**
- **Lightweight NLP** for simple extraction: regex/string matching for brand name detection, URL extraction for citations
- **LLM (Claude Haiku)** for nuanced analysis: sentiment, recommendation strength, comparative framing, caveats

**Structured output strategy:**
- Use structured outputs / tool-use API where available to guarantee valid JSON
- Fall back to Instructor-style Pydantic extraction with validation + retry for engines that don't support structured outputs

**Output schema per brand mention (Pydantic model):**

```python
class BrandMention(BaseModel):
    brand_name: str                          # Normalized brand name
    mentioned: bool                          # Whether the brand appeared
    position: int | None                     # Ordinal position (1st mentioned, 2nd, etc.)
    sentiment: Literal["positive", "neutral", "negative"]
    recommendation_strength: int             # 1-5 scale
    recommended: bool                        # Explicitly recommended?
    use_case_fit: list[str]                  # What use cases it's recommended for
    caveats: list[str]                       # Any drawbacks/limitations mentioned
    comparative_framing: list[str]           # Compared against which other brands
    features_mentioned: list[str]            # Specific features called out
    pricing_mentioned: bool                  # Was pricing discussed?
    pricing_sentiment: str | None            # "affordable", "expensive", "competitive", etc.
    pros: list[str]                          # Explicit pros listed
    cons: list[str]                          # Explicit cons listed
    target_audience: str | None              # Who it's recommended for
    alternatives_suggested: list[str]        # Other brands suggested as alternatives
    exact_quotes: list[str]                  # Verbatim excerpts mentioning this brand
    context_window: str                      # Surrounding paragraph for context

class Citation(BaseModel):
    url: str                                 # Source URL cited
    domain: str                              # Extracted domain
    is_owned: bool                           # Whether this URL belongs to the tracked brand
    anchor_context: str                      # What the citation was used to support

class AnalysisResult(BaseModel):
    query_id: str
    engine: str                              # "chatgpt" | "perplexity" | "claude"
    model_version: str                       # Detected model version from API response
    timestamp: datetime
    raw_response_ref: str                    # Pointer to object store
    brands_mentioned: list[BrandMention]
    citations: list[Citation]
    response_type: str                       # "comparison", "recommendation", "informational", etc.
```

### 4.5 Auto-Discovery of Competitors

**Purpose:** Automatically identify and track ALL brands mentioned across queries, not just a pre-defined list.

**Behavior:**
- Every AI response is scanned for brand entities
- New brands are automatically added to the tracking set
- **LLM disambiguation** handles ambiguous mentions (e.g., "Apple" in a software context = Apple Inc., not the fruit)
- Disambiguation is context-aware: uses the query category and surrounding text to resolve ambiguity
- No user-in-the-loop needed — the LLM handles it in the analysis prompt

**Output:** A dynamically growing competitive landscape that surfaces brands the user never knew were competitors.

### 4.6 Citation Tracking

**Purpose:** Track whether the user's own content is being cited as a source by AI engines.

**Behavior:**
- Extract all source URLs from AI responses (inline citations, footnotes, reference lists)
- Match against user's domain(s) to determine "owned" citations
- Track citation rate: % of responses that cite user's content

**Engine-specific handling:**
- **Perplexity:** Rich inline citations — full extraction
- **ChatGPT:** Citations only when browsing mode is active — extract when available
- **Claude:** No source citations — excluded from citation metrics

**Normalized scoring:** Citation metrics are weighted so engines without citation support don't drag down the aggregate score. Per-engine citation rates are reported separately alongside the normalized aggregate.

### 4.7 Model Change Detection

**Purpose:** Auto-detect when an AI engine updates its underlying model, which can cause sudden shifts in share of voice.

**Behavior:**
- Extract model version from API response headers/metadata (e.g., `model: gpt-4o-2024-08-06`)
- When a version change is detected, annotate the timeline
- Allows users to contextualize sudden metric shifts ("share of voice dropped because GPT updated, not because of market changes")

---

## 5. Data Architecture

### 5.1 PostgreSQL Schema (Core Tables)

```
brands
├── id (PK)
├── name (normalized)
├── aliases (JSONB)          -- ["Ahrefs", "ahrefs.com"]
├── domain
├── is_tracked (bool)        -- user's brand vs discovered competitor
├── first_seen_at
└── category

queries
├── id (PK)
├── prompt_text
├── category                 -- product category
├── funnel_stage             -- awareness/consideration/decision
├── topic_cluster
├── product_line
├── source                   -- "generated" | "manual"
├── active (bool)
└── created_at

analysis_results
├── id (PK)
├── query_id (FK)
├── engine                   -- chatgpt/perplexity/claude
├── model_version
├── sample_number (int)
├── raw_response_ref         -- S3/local path to raw response
├── response_type
├── timestamp
└── created_at

brand_mentions
├── id (PK)
├── analysis_result_id (FK)
├── brand_id (FK)
├── position (int)
├── sentiment
├── recommendation_strength (int)
├── recommended (bool)
├── use_case_fit (JSONB)
├── caveats (JSONB)
├── comparative_framing (JSONB)
├── features_mentioned (JSONB)
├── pricing_mentioned (bool)
├── pricing_sentiment
├── pros (JSONB)
├── cons (JSONB)
├── target_audience
├── alternatives_suggested (JSONB)
├── exact_quotes (JSONB)
└── context_window (TEXT)

citations
├── id (PK)
├── analysis_result_id (FK)
├── url
├── domain
├── is_owned (bool)
└── anchor_context

daily_share_of_voice
├── id (PK)
├── date
├── brand_id (FK)
├── engine
├── query_group              -- dimension filter used
├── mention_count (int)
├── total_samples (int)
├── appearance_rate (float)  -- mention_count / total_samples
├── avg_position (float)
├── avg_sentiment_score (float)
├── avg_recommendation_strength (float)
├── citation_rate (float)
└── share_of_voice (float)   -- this brand's mentions / all brand mentions

model_changes
├── id (PK)
├── engine
├── old_version
├── new_version
├── detected_at
└── notes
```

### 5.2 Object Store Layout

```
responses/
└── YYYY-MM-DD/
    ├── chatgpt.jsonl      -- all ChatGPT responses for the day
    ├── perplexity.jsonl   -- all Perplexity responses for the day
    └── claude.jsonl       -- all Claude responses for the day
```

Each JSONL line contains:
```json
{
  "query_id": "...",
  "sample_number": 1,
  "timestamp": "2026-03-16T14:30:00Z",
  "model_version": "gpt-4o-2024-08-06",
  "raw_response": "...",
  "prompt_sent": "..."
}
```

**MVP simplification:** Use local filesystem (`./data/responses/`) instead of S3. Migration path to S3 is trivial.

---

## 6. CLI Interface

### 6.1 Commands

```bash
# Onboarding
luminary crawl <url>                    # Crawl a website, extract product info
luminary generate-queries               # Generate queries from crawled data
luminary queries list                   # Show all queries with tags
luminary queries add "prompt text"      # Manually add a query

# Execution
luminary run                            # Run all queries across all engines (spread across day)
luminary run --engine chatgpt           # Run for a specific engine only
luminary run --query-id <id>            # Run a specific query on-demand
luminary analyze                        # Run LLM analysis on unprocessed responses

# Reporting
luminary report                         # Show share of voice summary table
luminary report --engine perplexity     # Filter by engine
luminary report --brand "Ahrefs"        # Filter by brand
luminary report --funnel consideration  # Filter by funnel stage
luminary report --date 2026-03-15       # Specific date
luminary compare <brand1> <brand2>      # Head-to-head comparison table
luminary competitors                    # Show auto-discovered competitors
luminary citations                      # Show citation tracking report
luminary trends                         # Show daily trend data
luminary export --format csv            # Export to CSV
luminary export --format json           # Export to JSON

# Configuration
luminary config                         # Show current configuration
luminary config set budget 20           # Set monthly budget cap
```

### 6.2 Rich Terminal Output Example

```
╭─────────────────────────────────────────────────────────────────╮
│                  LUMINARY — Share of Voice Report               │
│                    Marketing/SEO Tools · 2026-03-16             │
╰─────────────────────────────────────────────────────────────────╯

┌──────────────┬───────────┬──────────┬───────────┬─────────┬───────────┐
│ Brand        │ Share (%) │ Appear % │ Avg Sent. │ Rec Str │ Cit Rate  │
├──────────────┼───────────┼──────────┼───────────┼─────────┼───────────┤
│ Ahrefs       │   28.4%   │   87%    │  +0.82    │  4.2/5  │   34%     │
│ SEMrush      │   24.1%   │   91%    │  +0.71    │  3.8/5  │   28%     │
│ Moz          │   15.3%   │   62%    │  +0.45    │  3.1/5  │   12%     │
│ Surfer SEO   │   12.7%   │   54%    │  +0.68    │  3.5/5  │    8%     │
│ SE Ranking   │    8.2%   │   41%    │  +0.52    │  3.0/5  │    3%     │
│ Mangools     │    6.1%   │   33%    │  +0.61    │  3.3/5  │    2%     │
│ Ubersuggest  │    5.2%   │   28%    │  +0.38    │  2.8/5  │    1%     │
└──────────────┴───────────┴──────────┴───────────┴─────────┴───────────┘

Engine Breakdown:
┌──────────────┬───────────┬───────────┬───────────┐
│ Brand        │  ChatGPT  │ Perplexity│   Claude  │
├──────────────┼───────────┼───────────┼───────────┤
│ Ahrefs       │   31.2%   │   26.8%   │   27.1%   │
│ SEMrush      │   22.5%   │   27.3%   │   22.4%   │
│ Moz          │   18.1%   │   11.2%   │   16.5%   │
└──────────────┴───────────┴───────────┴───────────┘

🔍 New competitor discovered: Mangools (first seen 2026-03-14)
⚠️  Model change detected: ChatGPT gpt-4o-2024-08-06 → gpt-4o-2025-03-01
```

---

## 7. Demo Plan (Marketing/SEO Tools)

**Category:** SEO / Marketing Tools
**Rationale:** Well-known brands, frequently compared by AI engines, directly relevant to the GEO concept itself (meta appeal).

**Seed brands:**
- Ahrefs, SEMrush, Moz, Surfer SEO, SE Ranking

**Auto-discovery** will likely surface: Mangools, Ubersuggest, Screaming Frog, Majestic, SpyFu, BrightEdge, Conductor, etc.

**Demo queries (examples):**
- "What's the best SEO tool in 2026?"
- "Ahrefs vs SEMrush — which should I choose?"
- "Best keyword research tool for small businesses"
- "How do I track my search rankings?"
- "What tools do professional SEOs use?"
- "Best backlink analysis tool"
- "Affordable SEO tools for startups"

---

## 8. Project Structure

```
luminary/
├── luminary/
│   ├── __init__.py
│   ├── cli.py                  # Click/Typer CLI entry point
│   ├── config.py               # Configuration management
│   ├── crawler/
│   │   ├── __init__.py
│   │   ├── scraper.py          # Website scraper (requests + BS4)
│   │   └── extractor.py        # LLM-based product info extraction
│   ├── queries/
│   │   ├── __init__.py
│   │   ├── generator.py        # LLM-based query generation
│   │   └── manager.py          # Query CRUD, tagging, organization
│   ├── engines/
│   │   ├── __init__.py
│   │   ├── base.py             # Abstract engine interface
│   │   ├── chatgpt.py          # OpenAI API client
│   │   ├── perplexity.py       # Perplexity API client
│   │   └── claude.py           # Anthropic API client
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── analyzer.py         # Orchestrates analysis pipeline
│   │   ├── nlp.py              # Lightweight NLP (brand detection, URL extraction)
│   │   ├── llm_parser.py       # LLM-based structured extraction
│   │   └── schemas.py          # Pydantic models for analysis output
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── database.py         # PostgreSQL operations (SQLAlchemy)
│   │   ├── object_store.py     # Local filesystem / S3 for raw responses
│   │   └── models.py           # SQLAlchemy ORM models
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── share_of_voice.py   # SOV calculation logic
│   │   ├── variance.py         # Appearance rate & variance calculations
│   │   └── citations.py        # Citation rate calculations
│   ├── reporting/
│   │   ├── __init__.py
│   │   ├── tables.py           # Rich terminal table rendering
│   │   └── export.py           # CSV/JSON export
│   └── scheduler/
│       ├── __init__.py
│       └── runner.py           # Job scheduling, spreading queries across day
├── config/
│   ├── default.yaml            # Default configuration
│   └── queries.yaml            # User's query set
├── data/
│   └── responses/              # Local object store (daily JSONL batches)
├── pyproject.toml
├── README.md
└── .env                        # API keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.)
```

---

## 9. Configuration

```yaml
# config/default.yaml
project:
  name: "luminary-seo-demo"
  category: "SEO Tools"

brand:
  name: "My Brand"
  domain: "mybrand.com"

engines:
  chatgpt:
    enabled: true
    model: "gpt-4o-mini"
    api_key_env: "OPENAI_API_KEY"
  perplexity:
    enabled: true
    model: "sonar"
    api_key_env: "PERPLEXITY_API_KEY"
  claude:
    enabled: true
    model: "claude-haiku-4-5"
    api_key_env: "ANTHROPIC_API_KEY"

sampling:
  samples_per_query: 3
  spread_across_hours: 24       # Distribute queries evenly across this window

analysis:
  model: "claude-haiku-4-5"
  api_key_env: "ANTHROPIC_API_KEY"

storage:
  database_url_env: "DATABASE_URL"
  object_store: "local"         # "local" or "s3"
  local_path: "./data/responses"

budget:
  monthly_cap_usd: 20.0
  warn_at_percent: 80
```

---

## 10. MVP Weekend Scope

Everything is included but simplified:

| Feature | Full Vision | Weekend MVP |
|---------|------------|-------------|
| Website crawler | Deep crawl + competitor sites | Homepage + 1-2 top pages, requests only |
| Query generation | LLM-generated from crawl data | Generate 15-20 seed queries from brand/category |
| Multi-engine sampling | 3 engines, 3 samples each | All 3 engines, 3 samples (spread over ~1hr for demo) |
| LLM analysis | Hybrid NLP + LLM | LLM-only (Claude Haiku), skip NLP shortcuts |
| Auto-discovery | Full entity disambiguation | Extract all brand names via LLM, basic dedup |
| Citation tracking | Normalized scoring across engines | Track where available, report per-engine |
| Model change detection | Auto-annotate timelines | Log model version, flag if changed |
| Variance tracking | Statistical appearance rates | Simple count: appeared in X/3 samples |
| Query organization | Multi-dimensional tagging | Tags in YAML config, filter in CLI |
| Storage | Postgres + S3 | SQLite + local filesystem |
| Output | Rich tables + export | Rich tables, CSV export |

---

## 11. Future Enhancements (Post-MVP)

- **Streamlit dashboard** for interactive exploration and LinkedIn-ready screenshots
- **Scheduled daily runs** via cron with email/Slack digest
- **Trend charts** (matplotlib/plotly) auto-generated as PNGs
- **Google AI Overviews** as a 4th engine (SERP scraping)
- **Gemini** as a 5th engine
- **Historical comparison** ("your SOV this week vs last week")
- **Alert system** (Slack/email when SOV drops below threshold)
- **Content recommendations** ("publish content about X to improve SOV for query Y")
- **Periodic re-crawl** of brand + competitor websites to suggest new queries
- **Multi-tenant SaaS** if there's demand

---

## 12. Key Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| API cost overrun | Budget cap in config, track spend per API call, warn at 80% |
| Rate limiting | Spread queries across 24hrs, per-engine backoff |
| Non-deterministic AI outputs | 3 samples + appearance rate metric acknowledges variance |
| Brand disambiguation errors | LLM handles in-context; category scoping reduces ambiguity |
| Engine API changes | Abstract engine interface; each engine is a pluggable module |
| Perplexity free tier limits | Monitor usage, fall back to fewer samples if needed |
