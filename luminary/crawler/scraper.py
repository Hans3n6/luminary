"""Website scraper for brand onboarding.

Crawls a brand's website to collect page content, metadata, and structure
that will be fed into the LLM-based product extractor.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Self
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

USER_AGENT = "Luminary-Crawler/0.1 (+https://github.com/luminary-geo)"
REQUEST_TIMEOUT = 15.0
MAX_PAGES = 10


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class PageData(BaseModel):
    """Structured data extracted from a single crawled page."""

    url: str
    title: str = ""
    meta_description: str = ""
    headings: list[str] = Field(default_factory=list)
    content: str = ""
    links: list[str] = Field(default_factory=list)


class CrawlResult(BaseModel):
    """Aggregate result of crawling an entire site."""

    url: str
    pages: list[PageData] = Field(default_factory=list)
    discovered_competitors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Scraper
# ---------------------------------------------------------------------------

class WebScraper:
    """Async website scraper that respects robots.txt and rate limits."""

    def __init__(self) -> None:
        self._disallowed_paths: list[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def crawl(self, url: str) -> CrawlResult:
        """Crawl *url* (up to MAX_PAGES pages) and return structured data.

        Steps:
        1. Normalise the URL and create an async HTTP client.
        2. Fetch and parse robots.txt.
        3. Check for a sitemap.xml to discover pages.
        4. Crawl the homepage + discovered pages (capped at MAX_PAGES).
        5. Return a CrawlResult with all extracted data.
        """
        base_url = self._normalise_url(url)
        parsed = urlparse(base_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"

        result = CrawlResult(url=base_url)

        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
            follow_redirects=True,
        ) as client:
            # Respect robots.txt
            await self._load_robots(client, origin)

            # Discover pages via sitemap
            sitemap_urls = await self._fetch_sitemap(client, origin)

            # Build the crawl queue: homepage first, then sitemap pages
            queue = self._build_queue(base_url, sitemap_urls, origin)

            # Crawl pages concurrently (bounded)
            pages = await self._crawl_pages(client, queue)
            result.pages = pages

            # Heuristic: pull competitor mentions from page content
            result.discovered_competitors = self._find_competitors(pages)

        return result

    # ------------------------------------------------------------------
    # Robots.txt
    # ------------------------------------------------------------------

    async def _load_robots(self, client: httpx.AsyncClient, origin: str) -> None:
        """Parse robots.txt and store Disallow paths for our user-agent."""
        robots_url = f"{origin}/robots.txt"
        try:
            resp = await client.get(robots_url)
            if resp.status_code != 200:
                return
            self._parse_robots(resp.text)
        except httpx.HTTPError:
            logger.debug("Could not fetch robots.txt at %s", robots_url)

    def _parse_robots(self, text: str) -> None:
        """Minimal robots.txt parser — only reads Disallow lines for * / our UA."""
        applies = False
        disallowed: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if line.lower().startswith("user-agent:"):
                agent = line.split(":", 1)[1].strip().lower()
                applies = agent == "*" or "luminary" in agent
            elif applies and line.lower().startswith("disallow:"):
                path = line.split(":", 1)[1].strip()
                if path:
                    disallowed.append(path)
        self._disallowed_paths = disallowed

    def _is_allowed(self, url: str) -> bool:
        """Return True if *url* is not blocked by robots.txt rules."""
        path = urlparse(url).path
        return not any(path.startswith(d) for d in self._disallowed_paths)

    # ------------------------------------------------------------------
    # Sitemap
    # ------------------------------------------------------------------

    async def _fetch_sitemap(
        self, client: httpx.AsyncClient, origin: str
    ) -> list[str]:
        """Try to fetch and parse sitemap.xml, returning discovered URLs."""
        sitemap_url = f"{origin}/sitemap.xml"
        try:
            resp = await client.get(sitemap_url)
            if resp.status_code != 200:
                return []
            return self._parse_sitemap(resp.text)
        except httpx.HTTPError:
            logger.debug("No sitemap found at %s", sitemap_url)
            return []

    @staticmethod
    def _parse_sitemap(xml_text: str) -> list[str]:
        """Extract <loc> URLs from a sitemap XML document."""
        urls: list[str] = []
        try:
            root = ElementTree.fromstring(xml_text)
            # Handle namespaced and non-namespaced sitemaps
            for elem in root.iter():
                if elem.tag.endswith("}loc") or elem.tag == "loc":
                    if elem.text:
                        urls.append(elem.text.strip())
        except ElementTree.ParseError:
            logger.warning("Failed to parse sitemap XML")
        return urls

    # ------------------------------------------------------------------
    # Queue building
    # ------------------------------------------------------------------

    def _build_queue(
        self, base_url: str, sitemap_urls: list[str], origin: str
    ) -> list[str]:
        """Return a deduplicated, robots-respecting list of URLs to crawl."""
        seen: set[str] = set()
        queue: list[str] = []

        def add(u: str) -> None:
            normalised = self._normalise_url(u)
            if normalised not in seen and self._is_allowed(normalised):
                # Only crawl pages on the same origin
                if urlparse(normalised).netloc == urlparse(origin).netloc:
                    seen.add(normalised)
                    queue.append(normalised)

        # Homepage always first
        add(base_url)

        # Sitemap pages
        for u in sitemap_urls:
            if len(queue) >= MAX_PAGES:
                break
            add(u)

        return queue[:MAX_PAGES]

    # ------------------------------------------------------------------
    # Page crawling
    # ------------------------------------------------------------------

    async def _crawl_pages(
        self, client: httpx.AsyncClient, urls: list[str]
    ) -> list[PageData]:
        """Crawl a list of URLs concurrently with a semaphore."""
        sem = asyncio.Semaphore(5)

        async def _fetch(url: str) -> PageData | None:
            async with sem:
                return await self._fetch_page(client, url)

        tasks = [_fetch(url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        pages: list[PageData] = []
        for r in results:
            if isinstance(r, PageData):
                pages.append(r)
            elif isinstance(r, Exception):
                logger.warning("Error crawling page: %s", r)
        return pages

    async def _fetch_page(
        self, client: httpx.AsyncClient, url: str
    ) -> PageData | None:
        """Fetch a single page and extract structured content."""
        try:
            resp = await client.get(url)
            resp.raise_for_status()
        except httpx.TimeoutException:
            logger.warning("Timeout fetching %s", url)
            return None
        except httpx.HTTPStatusError as exc:
            logger.warning("HTTP %d for %s", exc.response.status_code, url)
            return None
        except httpx.HTTPError as exc:
            logger.warning("HTTP error fetching %s: %s", url, exc)
            return None

        content_type = resp.headers.get("content-type", "")
        if "text/html" not in content_type:
            logger.debug("Skipping non-HTML page: %s", url)
            return None

        return self._parse_html(url, resp.text)

    # ------------------------------------------------------------------
    # HTML parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_html(url: str, html: str) -> PageData:
        """Extract structured data from raw HTML."""
        soup = BeautifulSoup(html, "html.parser")

        # Title
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        # Meta description
        meta_description = ""
        meta_tag = soup.find("meta", attrs={"name": "description"})
        if meta_tag and meta_tag.get("content"):
            meta_description = meta_tag["content"].strip()

        # Headings (h1-h3)
        headings: list[str] = []
        for tag in soup.find_all(["h1", "h2", "h3"]):
            text = tag.get_text(strip=True)
            if text:
                headings.append(text)

        # Main text content — prefer <main> or <article>, fall back to <body>
        content_root = soup.find("main") or soup.find("article") or soup.body
        content = ""
        if content_root:
            # Strip navigation, footer, script, style elements
            for unwanted in content_root.find_all(
                ["nav", "footer", "script", "style", "noscript", "header"]
            ):
                unwanted.decompose()
            content = content_root.get_text(separator="\n", strip=True)
            # Collapse excessive whitespace
            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            content = "\n".join(lines)
            # Cap at ~20k chars to keep LLM context manageable
            content = content[:20_000]

        # Links (same-origin only, for potential further crawling)
        links: list[str] = []
        parsed_origin = urlparse(url)
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"]
            absolute = urljoin(url, href)
            if urlparse(absolute).netloc == parsed_origin.netloc:
                links.append(absolute)

        return PageData(
            url=url,
            title=title,
            meta_description=meta_description,
            headings=headings,
            content=content,
            links=links,
        )

    # ------------------------------------------------------------------
    # Competitor discovery (heuristic)
    # ------------------------------------------------------------------

    @staticmethod
    def _find_competitors(pages: list[PageData]) -> list[str]:
        """Heuristic: look for 'competitor', 'alternative', 'vs' patterns."""
        competitor_signals = ["vs ", "versus ", "compared to ", "alternative to "]
        competitors: set[str] = set()

        for page in pages:
            lower_content = page.content.lower()
            for signal in competitor_signals:
                idx = lower_content.find(signal)
                while idx != -1:
                    # Grab the next few words after the signal
                    after = page.content[idx + len(signal) : idx + len(signal) + 60]
                    candidate = after.split("\n")[0].split(".")[0].split(",")[0].strip()
                    if candidate and len(candidate) < 50:
                        competitors.add(candidate)
                    idx = lower_content.find(signal, idx + 1)

        return sorted(competitors)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_url(url: str) -> str:
        """Ensure the URL has a scheme and strip trailing slashes."""
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            url = f"https://{url}"
        return url.rstrip("/")
