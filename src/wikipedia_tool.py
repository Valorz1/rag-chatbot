"""Thin wrapper around the Wikipedia API used as a fallback when the local index can't answer."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
import wikipediaapi

from src import config

log = logging.getLogger(__name__)


@dataclass
class WikiResult:
    found: bool
    title: str = ""
    summary: str = ""
    url: str = ""
    error: str = ""


class WikipediaTool:
    def __init__(self) -> None:
        self._wiki = wikipediaapi.Wikipedia(
            user_agent=config.WIKI_USER_AGENT,
            language="en",
        )

    def search(self, query: str) -> WikiResult:
        query = (query or "").strip()
        if not query:
            return WikiResult(found=False, error="empty query")

        try:
            page = self._wiki.page(query)
            if not page.exists():
                # The extracted topic is often close but not the exact canonical
                # title (e.g. "Merovingian King Clovis I" vs. "Clovis I") — page()
                # only does exact lookups, so fall back to Wikipedia's own search.
                resolved = self._resolve_title(query)
                if resolved and resolved != query:
                    page = self._wiki.page(resolved)

            if not page.exists():
                log.info("Wikipedia: no page for %r", query)
                return WikiResult(found=False)

            summary = (page.summary or "")[: config.WIKI_SUMMARY_CHARS]
            return WikiResult(
                found=True,
                title=page.title,
                summary=summary,
                url=page.fullurl,
            )
        except Exception as e:  # network errors, etc.
            log.warning("Wikipedia lookup failed for %r: %s", query, e)
            return WikiResult(found=False, error=str(e))

    def _resolve_title(self, query: str) -> str:
        """Resolve a fuzzy topic into the nearest real article title via Wikipedia's
        full-text search (relevance-ranked, unlike opensearch's prefix-only match —
        needed since extracted topics like "Merovingian King Clovis I" don't prefix-
        match anything). Returns '' on no match or any network failure."""
        try:
            resp = httpx.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 1,
                    "format": "json",
                },
                headers={"User-Agent": config.WIKI_USER_AGENT},
                timeout=10.0,
            )
            resp.raise_for_status()
            hits = resp.json().get("query", {}).get("search", [])
            return hits[0]["title"] if hits else ""
        except Exception as e:
            log.warning("Wikipedia search failed for %r: %s", query, e)
            return ""
