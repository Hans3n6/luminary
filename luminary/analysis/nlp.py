"""Lightweight NLP utilities for pre-processing AI engine responses.

These fast, deterministic helpers run *before* the LLM parser so
that the heavier model call receives pre-extracted hints.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# URL extraction
# ---------------------------------------------------------------------------

# Generous pattern: captures http(s) URLs including paths/query/fragments.
_URL_RE = re.compile(
    r"https?://"                  # scheme
    r"[^\s<>\"\'\)\]]*"           # everything until whitespace or closing delimiters
)


def extract_urls(text: str) -> list[str]:
    """Return all HTTP(S) URLs found in *text*, in order of appearance.

    Trailing punctuation (`.,;:!?)`) that is unlikely to be part of the URL
    is stripped automatically.
    """
    urls: list[str] = []
    for match in _URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;:!?)")
        if url not in urls:
            urls.append(url)
    return urls


# ---------------------------------------------------------------------------
# Brand detection
# ---------------------------------------------------------------------------

def detect_brand_names(text: str, known_brands: list[str]) -> list[str]:
    """Return the subset of *known_brands* that appear in *text*.

    Matching is case-insensitive and respects word boundaries so that
    e.g. "app" does not falsely match inside "application".  Results
    are returned in the order the brands first appear in the text.
    """
    text_lower = text.lower()
    found: list[str] = []
    for brand in known_brands:
        # Build a pattern with word boundaries.
        pattern = re.compile(r"\b" + re.escape(brand) + r"\b", re.IGNORECASE)
        match = pattern.search(text)
        if match and brand not in found:
            found.append(brand)
    return found


# ---------------------------------------------------------------------------
# Domain extraction
# ---------------------------------------------------------------------------

def extract_domain(url: str) -> str:
    """Return the bare domain (host) from a URL string.

    >>> extract_domain("https://docs.example.com/guide?page=1")
    'docs.example.com'
    """
    parsed = urlparse(url)
    return parsed.hostname or ""
