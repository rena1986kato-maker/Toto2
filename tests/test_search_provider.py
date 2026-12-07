"""Network-isolated tests for the DuckDuckGo HTML search adapter."""

import sys
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from search_provider import DuckDuckGoSearchProvider


class _FakeResponse:
    def __init__(self, body: str, status: int = 200):
        self._body = body.encode("utf-8")
        self._status = status
        self.headers = Message()
        self.headers["Content-Type"] = "text/html; charset=utf-8"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def getcode(self):
        return self._status

    def read(self):
        return self._body


class SearchProviderTests(unittest.TestCase):
    FIXTURE = """
    <html><body>
      <div class="result results_links results_links_deep web-result">
        <h2 class="result__title">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fguide">
            Example <b>Guide</b>
          </a>
        </h2>
        <a class="result__snippet">A short <b>description</b>.</a>
      </div>
    </body></html>
    """

    def test_parses_result_fields_and_unwraps_redirect_url(self):
        provider = DuckDuckGoSearchProvider(ttl_seconds=0)
        with patch(
            "search_provider.urllib.request.urlopen",
            return_value=_FakeResponse(self.FIXTURE),
        ) as urlopen:
            result = provider.search("example guide")

        self.assertEqual(result.status, "found")
        self.assertEqual(len(result.results), 1)
        self.assertEqual(result.results[0].title, "Example Guide")
        self.assertEqual(result.results[0].url, "https://example.com/guide")
        self.assertEqual(result.results[0].snippet, "A short description.")
        request = urlopen.call_args.args[0]
        timeout = urlopen.call_args.kwargs["timeout"]
        self.assertEqual(request.method, "POST")
        self.assertEqual(timeout, 10)
        self.assertEqual(request.get_header("Content-type"), "application/x-www-form-urlencoded")

    def test_limits_results_and_uses_short_process_local_cache(self):
        results_html = "".join(
            f"""
            <div class="result results_links">
              <a class="result__a" href="https://example.com/{number}">Title {number}</a>
              <a class="result__snippet">Snippet {number}</a>
            </div>
            """
            for number in range(7)
        )
        provider = DuckDuckGoSearchProvider(ttl_seconds=60)
        with patch(
            "search_provider.urllib.request.urlopen",
            return_value=_FakeResponse(results_html),
        ) as urlopen:
            first = provider.search("bounded results")
            cached = provider.search("bounded results")

        self.assertEqual(first.status, "found")
        self.assertEqual(len(first.results), 5)
        self.assertEqual(cached.results, first.results)
        self.assertEqual(cached.elapsed_ms, 0)
        urlopen.assert_called_once()

    def test_http_access_limits_and_challenge_pages_are_unavailable_without_retry(self):
        provider = DuckDuckGoSearchProvider(ttl_seconds=0)
        for status in (202, 403, 429):
            with self.subTest(status=status):
                error = HTTPError(
                    "https://html.duckduckgo.com/html/",
                    status,
                    "blocked",
                    Message(),
                    None,
                )
                with patch(
                    "search_provider.urllib.request.urlopen",
                    side_effect=error,
                ) as urlopen:
                    result = provider.search(f"limited {status}")
                self.assertEqual(result.status, "unavailable")
                urlopen.assert_called_once()

        with patch(
            "search_provider.urllib.request.urlopen",
            return_value=_FakeResponse("<html><body>Accepted challenge</body></html>", 202),
        ) as urlopen:
            self.assertEqual(provider.search("normal accepted status").status, "unavailable")
        urlopen.assert_called_once()

        with patch(
            "search_provider.urllib.request.urlopen",
            return_value=_FakeResponse("<html><div class='anomaly-modal'>Challenge</div></html>"),
        ) as urlopen:
            self.assertEqual(provider.search("challenge").status, "unavailable")
        urlopen.assert_called_once()

    def test_retries_network_timeout_once_but_not_http_errors(self):
        provider = DuckDuckGoSearchProvider(ttl_seconds=0)
        with patch(
            "search_provider.urllib.request.urlopen",
            side_effect=[URLError("temporary"), TimeoutError("timed out")],
        ) as urlopen:
            result = provider.search("transient failure")
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(urlopen.call_count, 2)

    def test_explicit_empty_results_are_not_found_and_unknown_html_is_unavailable(self):
        provider = DuckDuckGoSearchProvider(ttl_seconds=0)
        with patch(
            "search_provider.urllib.request.urlopen",
            return_value=_FakeResponse(
                "<html><div class='no-results__message'>No results found</div></html>"
            ),
        ):
            self.assertEqual(provider.search("nothing found").status, "not_found")
        with patch(
            "search_provider.urllib.request.urlopen",
            return_value=_FakeResponse("<html><body>Changed provider markup</body></html>"),
        ):
            self.assertEqual(provider.search("unknown markup").status, "unavailable")


if __name__ == "__main__":
    unittest.main()
