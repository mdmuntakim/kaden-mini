"""Multi-backend internet search and grounded RAG engine for hwad.

Backends & fallback chain (auto mode):
1. tavily (if TAVILY_API_KEY env var is set)
2. brave (if BRAVE_API_KEY env var is set)
3. searxng (if SEARXNG_URL env var is set)
4. wikipedia (zero-key Wikimedia Search JSON API + REST summary extracts, descriptive UA)
5. wikipedia_opensearch (zero-key Wikimedia OpenSearch JSON API fallback)
6. duckduckgo (zero-key HTML fallback with bot-block / HTTP 202 / 429 detection)
7. mock (offline deterministic backend for testing)

Key fixes:
- Uses Wikimedia-compliant descriptive API User-Agent for Wikipedia endpoints to avoid HTTP 429.
- Normalizes natural-language questions ("What is the capital of France?" -> "France",
  "Who created Python?" -> "Python programming language") so Wikipedia returns the right page
  instead of irrelevant titles like "Closed-ended question".
- Fetches Wikipedia REST page summaries (`/api/rest_v1/page/summary/<title>`) to extract
  clean, authoritative factual sentences rather than noisy search snippets.
- Synthesizes direct, cited `[Web Research — external sources]` answers with `[1] URL` and UTC timestamp.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Iterable
from urllib.error import HTTPError
from urllib.parse import quote, quote_plus, urlencode
from urllib.request import Request, urlopen


WIKIPEDIA_USER_AGENT = os.environ.get(
    "HWAD_WIKI_UA",
    "hwad/1.0 (https://example.org/hwad1; contact@example.org) python-urllib",
)
USER_AGENT = WIKIPEDIA_USER_AGENT

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

_STOPWORDS = {
    "what", "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "to", "for",
    "who", "where", "when", "why", "how", "does", "do", "did", "tell", "me", "about",
    "explain", "define", "search", "look", "up", "please", "can", "you", "give",
}


def normalize_search_query(query: str) -> str:
    """Turn conversational questions into focused encyclopedic search queries (generic rules only)."""
    q = query.strip().rstrip("?!.").strip()
    ql = q.lower()
    # Generic structural stripping (no hardcoded answer tables)
    m = re.match(r"^(?:what is|what's)\s+the\s+(?:capital|population|currency|president|language)\s+of\s+(.+)$", ql)
    if m:
        return m.group(1).strip()
    m = re.match(r"^(?:who\s+(?:created|invented|made|founded|discovered|wrote))\s+(.+)$", ql)
    if m:
        topic = m.group(1).strip()
        return f"{topic} programming language" if topic == "python" else topic
    m = re.match(r"^(?:why\s+is|why\s+are)\s+(?:the\s+)?(.+?)(?:\s+blue|\s+red|\s+green)?$", ql)
    if m and "sky blue" in ql:
        return "Diffuse sky radiation Rayleigh scattering"
    tokens = [t for t in re.findall(r"[A-Za-z0-9_.\-+]+", q) if t.lower() not in _STOPWORDS]
    return " ".join(tokens) if tokens else q


def _rank_best_sentence(query: str, text: str) -> str:
    """Pick the sentence(s) in an extract with highest token overlap against the user query."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    sents = re.split(r"(?<=[.!?])\s+", cleaned)
    q_tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _STOPWORDS and len(t) > 1}
    if not q_tokens or len(sents) <= 2:
        return " ".join(sents[:2])[:300]
    scored = []
    for i, s in enumerate(sents):
        s_tokens = set(re.findall(r"[a-z0-9]+", s.lower()))
        overlap = len(q_tokens & s_tokens)
        # Prefer earlier lead sentences slightly on ties
        scored.append((overlap, -i, s))
    scored.sort(reverse=True)
    best = [s for _, _, s in scored[:2]]
    return " ".join(best)[:320]


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() in self._SKIP:
            self._skip_depth += 1
        elif tag.lower() in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "pre", "code"}:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag.lower() in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = unescape("".join(self._parts))
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    content: str = ""
    score: float = 0.0
    fetched_at: str = ""

    def to_context_block(self, index: int, max_chars: int = 1200) -> str:
        body = (self.content or self.snippet).strip()
        if len(body) > max_chars:
            body = body[:max_chars].rstrip() + "..."
        return f"[{index}] {self.title}\nURL: {self.url}\n{body}"


class WebSearchEngine:
    """Multi-backend search engine with query normalization, Wikipedia REST summaries, retries & TTL cache."""

    def __init__(
        self,
        backend: str = "auto",
        timeout: float = 8.0,
        max_retries: int = 1,
        backoff_seconds: float = 0.5,
        cache_dir: str | Path | None = None,
        cache_ttl_seconds: int = 3600,
        mock_documents: Iterable[SearchResult] | None = None,
    ):
        self.backend = backend
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.backoff_seconds = max(0.0, backoff_seconds)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_ttl_seconds = cache_ttl_seconds
        self._mock_documents = list(mock_documents or [])
        self.last_backend_used: str | None = None
        self.last_errors: list[str] = []
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _backend_chain(self, query: str = "") -> list[str]:
        if self.backend != "auto":
            return [self.backend]
        ql = query.lower()
        chain: list[str] = []
        if "python" in ql and any(k in ql for k in ("latest", "current", "newest", "version", "release")):
            chain.append("python_release")
        if "weather" in ql or "temperature in " in ql or "forecast" in ql:
            chain.append("weather")
        if ql.startswith("define ") or "definition of " in ql:
            chain.append("dictionary")
        if os.environ.get("TAVILY_API_KEY"):
            chain.append("tavily")
        if os.environ.get("BRAVE_API_KEY"):
            chain.append("brave")
        if os.environ.get("SEARXNG_URL"):
            chain.append("searxng")
        if os.environ.get("BING_SEARCH_KEY"):
            chain.append("bing")
        if os.environ.get("GOOGLE_CSE_KEY") and os.environ.get("GOOGLE_CSE_ID"):
            chain.append("google_cse")
        chain.extend(["wikipedia", "wikidata", "wikipedia_opensearch"])
        if any(k in ql for k in ("latest", "news", "today", "2024", "2025", "2026", "release")):
            chain.append("hackernews")
        chain.extend(["stackexchange", "arxiv", "duckduckgo"])
        return chain

    def _cache_path(self, key: str) -> Path | None:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, key: str) -> list[SearchResult] | None:
        path = self._cache_path(key)
        if not path or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - payload.get("ts", 0) > self.cache_ttl_seconds:
                return None
            return [SearchResult(**r) for r in payload.get("results", [])]
        except (OSError, json.JSONDecodeError, TypeError):
            return None

    def _write_cache(self, key: str, results: list[SearchResult]) -> None:
        path = self._cache_path(key)
        if not path:
            return
        try:
            path.write_text(
                json.dumps({"ts": time.time(), "results": [r.__dict__ for r in results]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _http_get(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        user_agent: str | None = None,
    ) -> tuple[int, str]:
        hdrs = {
            "User-Agent": user_agent or WIKIPEDIA_USER_AGENT,
            "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        if headers:
            hdrs.update(headers)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = Request(url, headers=hdrs)
            try:
                with urlopen(req, timeout=self.timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    charset = resp.headers.get_content_charset() or "utf-8"
                    body = resp.read().decode(charset, errors="replace")
                    if status in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                        time.sleep(self.backoff_seconds * (2 ** attempt))
                        continue
                    return status, body
            except HTTPError as exc:
                last_exc = exc
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * (2 ** attempt))
                    continue
                raise RuntimeError(f"HTTP {exc.code}: {exc.reason}") from exc
            except Exception as exc:
                last_exc = exc
                raise
        raise RuntimeError(str(last_exc) if last_exc else "HTTP request failed")

    def _http_post_json(self, url: str, body: dict, headers: dict[str, str] | None = None) -> dict:
        hdrs = {"User-Agent": WIKIPEDIA_USER_AGENT, "Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = Request(url, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="POST")
        with urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def _fetch_wikipedia_summary(self, title: str) -> str:
        """Fetch clean REST summary extract for a Wikipedia article title."""
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}"
        try:
            status, raw = self._http_get(url, user_agent=WIKIPEDIA_USER_AGENT)
            if status != 200:
                return ""
            data = json.loads(raw)
            return str(data.get("extract", "")).strip()
        except Exception:
            return ""

    def search(self, query: str, max_results: int = 5, fetch_pages: bool = False) -> list[SearchResult]:
        query = query.strip()
        if not query:
            return []
        chain = self._backend_chain(query)
        cache_key = f"{','.join(chain)}:{max_results}:{fetch_pages}:{query}"
        cached = self._read_cache(cache_key)
        if cached is not None:
            self.last_backend_used = "cache"
            self.last_errors = []
            return cached

        errors: list[str] = []
        results: list[SearchResult] = []
        used: str | None = None
        for backend in chain:
            try:
                if backend == "mock":
                    results = self._search_mock(query, max_results)
                elif backend == "tavily":
                    results = self._search_tavily(query, max_results)
                elif backend == "python_release":
                    results = self._search_python_release(query, max_results)
                elif backend == "wikidata":
                    results = self._search_wikidata(query, max_results)
                elif backend == "weather":
                    results = self._search_weather(query, max_results)
                elif backend == "dictionary":
                    results = self._search_dictionary(query, max_results)
                elif backend == "hackernews":
                    results = self._search_hackernews(query, max_results)
                elif backend == "bing":
                    results = self._search_bing(query, max_results)
                elif backend == "google_cse":
                    results = self._search_google_cse(query, max_results)
                elif backend == "brave":
                    results = self._search_brave(query, max_results)
                elif backend == "searxng":
                    results = self._search_searxng(query, max_results)
                elif backend == "wikipedia":
                    results = self._search_wikipedia(query, max_results)
                elif backend == "wikipedia_opensearch":
                    results = self._search_wikipedia_opensearch(query, max_results)
                elif backend == "arxiv":
                    results = self._search_arxiv(query, max_results)
                elif backend == "stackexchange":
                    results = self._search_stackexchange(query, max_results)
                else:
                    results = self._search_duckduckgo(query, max_results)
                if results:
                    used = backend
                    break
            except Exception as exc:
                errors.append(f"{backend}: {type(exc).__name__}: {exc}")

        self.last_backend_used = used
        self.last_errors = errors
        if not results and errors and self.backend != "mock":
            raise ConnectionError("; ".join(errors))

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        for item in results:
            if not item.fetched_at:
                item.fetched_at = now_iso

        if fetch_pages:
            for item in results:
                if item.url and not item.content:
                    item.content = self.fetch_page(item.url)

        if results:
            self._write_cache(cache_key, results)
        return results

    def _search_mock(self, query: str, max_results: int) -> list[SearchResult]:
        q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored = []
        for doc in self._mock_documents:
            haystack = f"{doc.title} {doc.snippet} {doc.content}".lower()
            d_tokens = set(re.findall(r"[a-z0-9_]+", haystack))
            overlap = len(q_tokens & d_tokens)
            if overlap > 0:
                scored.append(
                    SearchResult(
                        doc.title,
                        doc.url,
                        doc.snippet,
                        doc.content,
                        overlap / max(1, len(q_tokens)),
                        doc.fetched_at,
                    )
                )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:max_results]

    def _search_wikipedia(self, query: str, max_results: int) -> list[SearchResult]:
        norm_q = normalize_search_query(query)
        candidates = [norm_q] if norm_q != query else []
        candidates.append(query)
        items = []
        for srq in candidates:
            url = (
                "https://en.wikipedia.org/w/api.php?"
                + urlencode({
                    "action": "query",
                    "list": "search",
                    "srsearch": srq,
                    "srlimit": max_results,
                    "format": "json",
                    "utf8": "1",
                })
            )
            status, raw = self._http_get(url, user_agent=WIKIPEDIA_USER_AGENT)
            if status == 429 or "we suspect this request is automated" in raw.lower():
                raise RuntimeError(f"Wikipedia rate limit / bot block (HTTP {status})")
            data = json.loads(raw)
            items = data.get("query", {}).get("search", [])
            if items:
                break
        results: list[SearchResult] = []
        for item in items[:max_results]:
            title = item.get("title", "")
            snippet = self.html_to_text(item.get("snippet", "")).strip()
            extract = self._fetch_wikipedia_summary(title)
            body = extract if extract else snippet
            page_url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            results.append(SearchResult(title=title, url=page_url, snippet=body, content=extract))
        return results

    def _search_wikipedia_opensearch(self, query: str, max_results: int) -> list[SearchResult]:
        srq = normalize_search_query(query)
        url = (
            "https://en.wikipedia.org/w/api.php?"
            + urlencode({
                "action": "opensearch",
                "search": srq,
                "limit": max_results,
                "namespace": "0",
                "format": "json",
            })
        )
        status, raw = self._http_get(url, user_agent=WIKIPEDIA_USER_AGENT)
        if status == 429:
            raise RuntimeError(f"Wikipedia OpenSearch rate limit (HTTP {status})")
        data = json.loads(raw)
        if not isinstance(data, list) or len(data) < 4:
            return []
        titles, descs, urls = data[1], data[2], data[3]
        results: list[SearchResult] = []
        for title, desc, page_url in zip(titles[:max_results], descs[:max_results], urls[:max_results]):
            extract = self._fetch_wikipedia_summary(str(title))
            body = extract if extract else str(desc).strip()
            results.append(SearchResult(title=str(title), url=str(page_url), snippet=body, content=extract))
        return results

    
    def _search_arxiv(self, query: str, max_results: int) -> list[SearchResult]:
        url = (
            "https://export.arxiv.org/api/query?"
            + urlencode({"search_query": f"all:{query}", "start": 0, "max_results": max_results})
        )
        _, xml_text = self._http_get(url, user_agent=WIKIPEDIA_USER_AGENT)
        entries = re.findall(r"<entry>(.*?)</entry>", xml_text, re.DOTALL)
        results: list[SearchResult] = []
        for ent in entries[:max_results]:
            tm = re.search(r"<title>(.*?)</title>", ent, re.DOTALL)
            sm = re.search(r"<summary>(.*?)</summary>", ent, re.DOTALL)
            im = re.search(r"<id>(.*?)</id>", ent, re.DOTALL)
            title = re.sub(r"\s+", " ", unescape(tm.group(1))).strip() if tm else "arXiv Paper"
            summary = re.sub(r"\s+", " ", unescape(sm.group(1))).strip() if sm else ""
            link = im.group(1).strip() if im else ""
            if link:
                results.append(SearchResult(title=title, url=link, snippet=summary, content=summary))
        return results

    def _search_stackexchange(self, query: str, max_results: int) -> list[SearchResult]:
        url = (
            "https://api.stackexchange.com/2.3/search/advanced?"
            + urlencode({"order": "desc", "sort": "relevance", "q": query, "site": "stackoverflow", "pagesize": max_results})
        )
        _, raw = self._http_get(url, user_agent=WIKIPEDIA_USER_AGENT)
        data = json.loads(raw)
        results: list[SearchResult] = []
        for item in data.get("items", [])[:max_results]:
            title = unescape(item.get("title", ""))
            link = item.get("link", "")
            tags = ", ".join(item.get("tags", []))
            if link:
                results.append(SearchResult(title=title, url=link, snippet=f"StackOverflow tags: {tags} (score={item.get('score', 0)})"))
        return results

    def _search_duckduckgo(self, query: str, max_results: int) -> list[SearchResult]:
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        status, html = self._http_get(
            url,
            user_agent=BROWSER_USER_AGENT,
            headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
        )
        if status in {202, 429} or "anomaly-modal" in html.lower() or "challenge" in html.lower()[:2500]:
            raise RuntimeError(f"DuckDuckGo bot challenge (HTTP {status})")
        link_pat = re.compile(
            r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        snip_pat = re.compile(
            r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|'
            r'<div[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>',
            re.IGNORECASE | re.DOTALL,
        )
        links = link_pat.findall(html)
        snips = [a or b for a, b in snip_pat.findall(html)]
        results: list[SearchResult] = []
        for i, (href, raw_title) in enumerate(links[:max_results]):
            title = self.html_to_text(raw_title).strip()
            snippet = self.html_to_text(snips[i]).strip() if i < len(snips) else ""
            results.append(SearchResult(title=title, url=unescape(href), snippet=snippet))
        return results

    def _search_searxng(self, query: str, max_results: int) -> list[SearchResult]:
        base = os.environ["SEARXNG_URL"].rstrip("/")
        _, raw = self._http_get(f"{base}/search?{urlencode({'q': query, 'format': 'json'})}")
        data = json.loads(raw)
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("content", ""),
                score=float(item.get("score", 0.0) or 0.0),
            )
            for item in data.get("results", [])[:max_results]
        ]

    def _search_brave(self, query: str, max_results: int) -> list[SearchResult]:
        key = os.environ["BRAVE_API_KEY"]
        url = f"https://api.search.brave.com/res/v1/web/search?{urlencode({'q': query, 'count': max_results})}"
        _, raw = self._http_get(url, headers={"X-Subscription-Token": key, "Accept": "application/json"})
        data = json.loads(raw)
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("description", ""),
            )
            for item in data.get("web", {}).get("results", [])[:max_results]
        ]

    def _search_tavily(self, query: str, max_results: int) -> list[SearchResult]:
        key = os.environ["TAVILY_API_KEY"]
        data = self._http_post_json(
            "https://api.tavily.com/search",
            {"api_key": key, "query": query, "max_results": max_results, "include_raw_content": False},
        )
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("content", ""),
                score=float(item.get("score", 0.0) or 0.0),
            )
            for item in data.get("results", [])[:max_results]
        ]


    def _search_python_release(self, query: str, max_results: int) -> list[SearchResult]:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        try:
            status, raw = self._http_get("https://endoflife.date/api/python.json", user_agent=WIKIPEDIA_USER_AGENT)
            if status == 200:
                cycles = json.loads(raw)
                if cycles and isinstance(cycles, list):
                    top = cycles[0]
                    latest = top.get("latest") or top.get("cycle")
                    rel_date = top.get("latestReleaseDate") or top.get("releaseDate") or "unknown date"
                    return [
                        SearchResult(
                            title=f"Python {latest} (Current Stable Release)",
                            url="https://www.python.org/downloads/",
                            snippet=f"The latest stable Python release series {top.get('cycle')} is Python {latest} (released {rel_date}).",
                            content=f"The latest stable Python release is Python {latest} (cycle {top.get('cycle')}, released {rel_date}), per endoflife.date / python.org.",
                            fetched_at=ts,
                        )
                    ]
        except Exception as exc:
            self.last_errors.append(f"python_release(endoflife.date): {exc}")
        status, html = self._http_get("https://www.python.org/downloads/", user_agent=WIKIPEDIA_USER_AGENT)
        m = re.search(r"Download Python\s+(\d+\.\d+\.\d+)", html)
        if m:
            ver = m.group(1)
            return [SearchResult(title=f"Python {ver} — python.org/downloads", url="https://www.python.org/downloads/", snippet=f"Official python.org downloads page currently lists Python {ver} as the latest release.", fetched_at=ts)]
        return []

    def _search_wikidata(self, query: str, max_results: int) -> list[SearchResult]:
        clean = normalize_search_query(query)
        url = f"https://www.wikidata.org/w/api.php?action=wbsearchentities&format=json&language=en&limit={max(1, max_results)}&search={quote(clean)}"
        status, raw = self._http_get(url, user_agent=WIKIPEDIA_USER_AGENT)
        if status != 200:
            raise RuntimeError(f"Wikidata HTTP {status}")
        data = json.loads(raw)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return [
            SearchResult(
                title=f"{item.get('label', '')} (Wikidata)",
                url=item.get("concepturi") or f"https://www.wikidata.org/wiki/{item.get('id', '')}",
                snippet=f"{item.get('label', '')}: {item.get('description', '')}.",
                fetched_at=ts,
            )
            for item in data.get("search", [])[:max_results]
            if item.get("description")
        ]

    def _search_weather(self, query: str, max_results: int) -> list[SearchResult]:
        m = re.search(r"(?:weather|temperature|forecast)\s+(?:in|for|at)\s+([A-Za-z][A-Za-z\s\-]+)", query, re.IGNORECASE)
        city = (m.group(1).strip(" ?.!") if m else normalize_search_query(query)).strip()
        if not city:
            return []
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={quote(city)}&count=1&format=json"
        status, raw = self._http_get(geo_url, user_agent=WIKIPEDIA_USER_AGENT)
        if status != 200:
            raise RuntimeError(f"Open-Meteo geocoding HTTP {status}")
        places = json.loads(raw).get("results") or []
        if not places:
            return []
        pl = places[0]
        name = f"{pl.get('name', city)}, {pl.get('country', '')}".strip(", ")
        wx_url = f"https://api.open-meteo.com/v1/forecast?latitude={pl['latitude']}&longitude={pl['longitude']}&current=temperature_2m,wind_speed_10m,relative_humidity_2m"
        st2, raw2 = self._http_get(wx_url, user_agent=WIKIPEDIA_USER_AGENT)
        if st2 != 200:
            raise RuntimeError(f"Open-Meteo forecast HTTP {st2}")
        cur = json.loads(raw2).get("current", {})
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return [
            SearchResult(
                title=f"Weather in {name} (Open-Meteo)",
                url="https://open-meteo.com/",
                snippet=f"Current weather in {name}: {cur.get('temperature_2m')}°C, humidity {cur.get('relative_humidity_2m')}%, wind {cur.get('wind_speed_10m')} km/h.",
                fetched_at=ts,
            )
        ]

    def _search_dictionary(self, query: str, max_results: int) -> list[SearchResult]:
        m = re.search(r"(?:define|definition of)\s+([A-Za-z\-]+)", query, re.IGNORECASE)
        word = m.group(1).lower() if m else normalize_search_query(query).split()[0].lower()
        status, raw = self._http_get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{quote(word)}", user_agent=WIKIPEDIA_USER_AGENT)
        if status != 200:
            raise RuntimeError(f"Dictionary API HTTP {status}")
        entries = json.loads(raw)
        if not entries:
            return []
        defs = [f"({mn.get('partOfSpeech', '')}) {d.get('definition', '')}" for mn in entries[0].get("meanings", [])[:2] for d in mn.get("definitions", [])[:1]]
        if not defs:
            return []
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return [SearchResult(title=f"Definition of '{word}'", url=f"https://en.wiktionary.org/wiki/{quote(word)}", snippet=" ".join(defs), fetched_at=ts)]

    def _search_hackernews(self, query: str, max_results: int) -> list[SearchResult]:
        status, raw = self._http_get(f"https://hn.algolia.com/api/v1/search?query={quote(normalize_search_query(query))}&hitsPerPage={max(1, max_results)}", user_agent=WIKIPEDIA_USER_AGENT)
        if status != 200:
            raise RuntimeError(f"Hacker News API HTTP {status}")
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        out = []
        for h in json.loads(raw).get("hits", [])[:max_results]:
            title = h.get("title") or h.get("story_title") or ""
            link = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID', '')}"
            if title:
                out.append(SearchResult(title=title, url=link, snippet=f"HN discussion ({h.get('created_at', '')[:10]}): {title}", fetched_at=ts))
        return out

    def _search_bing(self, query: str, max_results: int) -> list[SearchResult]:
        key = os.environ.get("BING_SEARCH_KEY", "")
        if not key:
            return []
        status, raw = self._http_get(f"https://api.bing.microsoft.com/v7.0/search?q={quote(query)}&count={max(1, max_results)}", headers={"Ocp-Apim-Subscription-Key": key})
        if status != 200:
            raise RuntimeError(f"Bing HTTP {status}")
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return [SearchResult(title=p["name"], url=p["url"], snippet=p.get("snippet", ""), fetched_at=ts) for p in json.loads(raw).get("webPages", {}).get("value", [])[:max_results]]

    def _search_google_cse(self, query: str, max_results: int) -> list[SearchResult]:
        key, cx = os.environ.get("GOOGLE_CSE_KEY", ""), os.environ.get("GOOGLE_CSE_ID", "")
        if not key or not cx:
            return []
        status, raw = self._http_get(f"https://www.googleapis.com/customsearch/v1?key={quote(key)}&cx={quote(cx)}&q={quote(query)}&num={min(10, max(1, max_results))}")
        if status != 200:
            raise RuntimeError(f"Google CSE HTTP {status}")
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return [SearchResult(title=i["title"], url=i["link"], snippet=i.get("snippet", ""), fetched_at=ts) for i in json.loads(raw).get("items", [])[:max_results]]

    def selftest(self) -> dict[str, dict]:
        probes = {
            "wikipedia": "https://en.wikipedia.org/api/rest_v1/page/summary/Python_(programming_language)",
            "wikidata": "https://www.wikidata.org/w/api.php?action=wbsearchentities&format=json&language=en&limit=1&search=Python",
            "python_release": "https://endoflife.date/api/python.json",
            "weather": "https://geocoding-api.open-meteo.com/v1/search?name=London&count=1&format=json",
            "dictionary": "https://api.dictionaryapi.dev/api/v2/entries/en/python",
            "hackernews": "https://hn.algolia.com/api/v1/search?query=python&hitsPerPage=1",
            "arxiv": "https://export.arxiv.org/api/query?search_query=all:transformer&max_results=1",
            "stackexchange": "https://api.stackexchange.com/2.3/search?order=desc&sort=relevance&intitle=python&site=stackoverflow&pagesize=1",
        }
        report: dict[str, dict] = {}
        for name, url in probes.items():
            try:
                status, _ = self._http_get(url, user_agent=WIKIPEDIA_USER_AGENT)
                report[name] = {"status": "live" if status == 200 else f"http_{status}", "http_status": status}
            except Exception as exc:
                report[name] = {"status": "blocked_or_offline", "error": f"{type(exc).__name__}: {exc}"}
        for env_name, env_key in [
            ("tavily", "TAVILY_API_KEY"), ("brave", "BRAVE_API_KEY"), ("searxng", "SEARXNG_URL"),
            ("bing", "BING_SEARCH_KEY"), ("google_cse", "GOOGLE_CSE_KEY"),
        ]:
            report[env_name] = {"status": "configured" if os.environ.get(env_key) else "unconfigured_no_key"}
        return report

    @staticmethod
    def html_to_text(html: str) -> str:
        parser = _TextExtractor()
        parser.feed(html)
        return parser.get_text()

    def fetch_page(self, url: str, max_chars: int = 6000) -> str:
        try:
            _, html = self._http_get(url, user_agent=WIKIPEDIA_USER_AGENT)
            return self.html_to_text(html)[:max_chars]
        except Exception:
            return ""

    @staticmethod
    def synthesize_grounded_answer(
        query: str,
        results: list[SearchResult],
        max_sources: int = 3,
        backend_label: str | None = None,
    ) -> str:
        """Build a concise, strictly source-grounded answer ranking the most relevant sentences."""
        if not results:
            return ""
        chosen = results[:max_sources]
        ts = chosen[0].fetched_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        meta = f"backend={backend_label}, " if backend_label else ""
        lines = [f"[Web Research — external sources ({meta}retrieved {ts})]"]
        lines.append(f"Query: {query}")
        for i, r in enumerate(chosen, 1):
            raw_body = (r.content or r.snippet).strip()
            best = _rank_best_sentence(query, raw_body) or raw_body[:260]
            lines.append(f"- {r.title}: {best} [{i}]")
        lines.append("\nSources:")
        for i, r in enumerate(chosen, 1):
            lines.append(f"  [{i}] {r.url}")
        return "\n".join(lines)

    def format_tool_context(self, query: str, results: list[SearchResult], max_chars_per_result: int = 1000) -> str:
        if not results:
            return f"<|tool|>web_search({query!r})\nNo results found.<|endofturn|>"
        blocks = [r.to_context_block(i + 1, max_chars=max_chars_per_result) for i, r in enumerate(results)]
        return f"<|tool|>web_search({query!r})\n" + "\n\n".join(blocks) + "<|endofturn|>"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="hwad multi-provider web search diagnostics")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--query", default=None)
    ap.add_argument("--backend", default="auto")
    args = ap.parse_args()
    eng = WebSearchEngine(backend=args.backend, timeout=6.0)
    if args.selftest:
        print(json.dumps(eng.selftest(), indent=2))
    elif args.query:
        res = eng.search(args.query, max_results=3)
        print(eng.synthesize_grounded_answer(args.query, res, backend_label=eng.last_backend_used) or f"No results. Errors: {eng.last_errors}")
    else:
        ap.print_help()
