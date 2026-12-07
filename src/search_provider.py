"""Bounded DuckDuckGo HTML search used by Deep Thinking."""

import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass
from html.parser import HTMLParser
from threading import Lock
from typing import Protocol


SEARCH_URL = "https://html.duckduckgo.com/html/"
SEARCH_TIMEOUT_SECONDS = 10
MAX_SEARCH_RESULTS = 5
CACHE_TTL_SECONDS = 300
MAX_CACHE_ENTRIES = 128
MAX_SOURCE_URL_LENGTH = 256
_VOID_ELEMENTS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True)
class SearchOutcome:
    status: str
    results: tuple[SearchResult, ...] = ()
    elapsed_ms: int = 0


class SearchProvider(Protocol):
    def search(self, query: str) -> SearchOutcome:
        ...


class _DuckDuckGoHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self.explicit_no_results = False
        self._result: dict[str, str] | None = None
        self._container_tag: str | None = None
        self._container_depth = 0
        self._field: str | None = None
        self._field_depth = 0
        self._field_parts: list[str] = []

    def handle_starttag(self, tag: str, attributes: list[tuple[str, str | None]]) -> None:
        attrs = dict(attributes)
        classes = set((attrs.get("class") or "").split())
        if self._result is None and classes.intersection(
            {"no-results", "no-results__message"}
        ):
            self.explicit_no_results = True
        if self._result is None and tag in {"div", "article"} and "result" in classes:
            self._result = {"title": "", "url": "", "snippet": ""}
            self._container_tag = tag
            self._container_depth = 1
            return
        if self._result is None:
            return
        if self._field is not None:
            if tag not in _VOID_ELEMENTS:
                self._field_depth += 1
            return
        if tag == "a" and "result__a" in classes:
            self._field = "title"
            self._field_depth = 1
            self._field_parts = []
            self._result["url"] = attrs.get("href") or ""
        elif "result__snippet" in classes:
            self._field = "snippet"
            self._field_depth = 1
            self._field_parts = []

        if tag == self._container_tag and self._field is None:
            self._container_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._field is not None:
            self._field_depth -= 1
            if self._field_depth <= 0:
                value = " ".join("".join(self._field_parts).split())
                if self._result is not None:
                    self._result[self._field] = value
                self._field = None
                self._field_depth = 0
                self._field_parts = []
            return
        if self._result is None or tag != self._container_tag:
            return
        self._container_depth -= 1
        if self._container_depth <= 0:
            self.results.append(self._result)
            self._result = None
            self._container_tag = None
            self._container_depth = 0

    def handle_data(self, data: str) -> None:
        if self._field is not None:
            self._field_parts.append(data)


class DuckDuckGoSearchProvider:
    def __init__(self, ttl_seconds: float = CACHE_TTL_SECONDS):
        if ttl_seconds < 0:
            raise ValueError("Search cache TTL must not be negative")
        self.ttl_seconds = ttl_seconds
        self._cache: OrderedDict[str, tuple[float, SearchOutcome]] = OrderedDict()
        self._cache_lock = Lock()

    def search(self, query: str) -> SearchOutcome:
        normalized_query = " ".join(query.split())
        if not normalized_query:
            return SearchOutcome("unavailable")

        cached = self._get_cached(normalized_query)
        if cached is not None:
            return SearchOutcome(cached.status, cached.results, 0)

        started = time.monotonic()
        outcome = self._search_uncached(normalized_query)
        elapsed_ms = max(0, round((time.monotonic() - started) * 1000))
        outcome = SearchOutcome(outcome.status, outcome.results, elapsed_ms)
        if outcome.status in {"found", "not_found"} and self.ttl_seconds:
            self._store_cached(normalized_query, outcome)
        return outcome

    def _search_uncached(self, query: str) -> SearchOutcome:
        body = urllib.parse.urlencode({"q": query}).encode("utf-8")
        request = urllib.request.Request(
            SEARCH_URL,
            data=body,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "Toto2/1.0 (local conversation experiment)",
                "Accept": "text/html",
            },
            method="POST",
        )
        response_body = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=SEARCH_TIMEOUT_SECONDS,
                ) as response:
                    status_code = response.getcode()
                    if status_code in {202, 403, 429} or status_code != 200:
                        return SearchOutcome("unavailable")
                    charset = response.headers.get_content_charset() or "utf-8"
                    response_body = response.read().decode(charset)
                break
            except urllib.error.HTTPError as exc:
                exc.close()
                return SearchOutcome("unavailable")
            except (urllib.error.URLError, TimeoutError, socket.timeout):
                if attempt == 1:
                    return SearchOutcome("unavailable")
            except (LookupError, UnicodeError, OSError):
                return SearchOutcome("unavailable")
        if response_body is None:
            return SearchOutcome("unavailable")

        lowered = response_body.casefold()
        if any(
            marker in lowered
            for marker in (
                "anomaly-modal",
                "challenge-form",
                "captcha",
                "unusual traffic",
                "automated queries",
                "bots use duckduckgo",
                "access denied",
            )
        ):
            return SearchOutcome("unavailable")

        parser = _DuckDuckGoHTMLParser()
        try:
            parser.feed(response_body)
            parser.close()
        except (AssertionError, ValueError):
            return SearchOutcome("unavailable")

        results = []
        seen_urls = set()
        for item in parser.results:
            title = item["title"].strip()
            source_url = self._unwrap_result_url(item["url"])
            snippet = item["snippet"].strip()
            if (
                not title
                or not source_url
                or len(source_url) > MAX_SOURCE_URL_LENGTH
                or source_url in seen_urls
            ):
                continue
            seen_urls.add(source_url)
            results.append(SearchResult(title, source_url, snippet))
            if len(results) >= MAX_SEARCH_RESULTS:
                break

        if results:
            return SearchOutcome("found", tuple(results))
        if parser.explicit_no_results or "no results found for" in lowered:
            return SearchOutcome("not_found")
        return SearchOutcome("unavailable")

    @staticmethod
    def _unwrap_result_url(href: str) -> str | None:
        if not href:
            return None
        absolute_url = urllib.parse.urljoin(SEARCH_URL, href.strip())
        parsed = urllib.parse.urlsplit(absolute_url)
        hostname = (parsed.hostname or "").casefold()
        if (
            hostname == "duckduckgo.com" or hostname.endswith(".duckduckgo.com")
        ) and parsed.path == "/l/":
            wrapped_url = urllib.parse.parse_qs(parsed.query).get("uddg", [None])[0]
            if wrapped_url is None:
                return None
            absolute_url = wrapped_url
            parsed = urllib.parse.urlsplit(absolute_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return None
        return absolute_url

    def _get_cached(self, query: str) -> SearchOutcome | None:
        now = time.monotonic()
        with self._cache_lock:
            expired = [
                key for key, (expires_at, _) in self._cache.items() if expires_at <= now
            ]
            for key in expired:
                del self._cache[key]
            entry = self._cache.get(query)
            if entry is None:
                return None
            self._cache.move_to_end(query)
            return entry[1]

    def _store_cached(self, query: str, outcome: SearchOutcome) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._cache_lock:
            self._cache[query] = (expires_at, outcome)
            self._cache.move_to_end(query)
            while len(self._cache) > MAX_CACHE_ENTRIES:
                self._cache.popitem(last=False)
