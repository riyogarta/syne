"""Web search provider registry and drivers (Tavily, Brave, SerpApi, Exa).

Providers are managed by the owner via the Telegram /search command and kept in
config:

  web_search.providers  list of {key, label, driver, credential_key, params}
                        list order = creation order = fallback order
  web_search.active     key of the default provider

Each API key lives in its own ``credential.web_search_<key>`` config row so it
is masked like every other credential.

Installs from before the registry kept one key in ``web_search.api_key`` (+
``web_search.driver``). ``load_providers`` carries that key over once as the
first entry, so an existing install keeps searching without re-creating it.
"""

import asyncio
import contextvars
import html
import logging
import math
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional

import httpx

from ..db.models import get_config, set_config, delete_config

logger = logging.getLogger("syne.tools.web_search_providers")

PROVIDERS_KEY = "web_search.providers"
ACTIVE_KEY = "web_search.active"

DRIVERS = {
    "tavily": "Tavily",
    "brave": "Brave",
    "serpapi": "SerpApi",
    "exa": "Exa AI",
}
EXA_MODES = ("auto", "lite", "deep-lite", "deep")
EXA_DEFAULT_MODE = "auto"

TIMEOUT_S = 30
_MAX_RETRIES = 3
_BASE_DELAY = 2.0     # seconds
_MIN_INTERVAL = 1.1   # seconds between requests (Brave free: 1 req/sec)
_MAX_RETRY_WAIT = 30.0  # 429 asking to wait longer: fall back now + cooldown
_ERR_MAX = 150         # chars of a provider error shown (after sanitizing)
_last_request_time: float = 0.0
# provider key -> time.monotonic() deadline. Process memory only: a restart
# clears it, and a successful search on the provider (incl. /search Test) ends it.
_cooldowns: dict = {}
# Longest cooldown a Retry-After can set (a header of 1e9 or a date in 2099
# used to bench a provider until restart).
_MAX_COOLDOWN = 24 * 3600.0
# Whole run_search, all providers and retries (review v1.23.38-77: 4 providers
# answering 429 + Retry-After 30 held a turn for ~4 min). Past it no more
# waits or providers are tried.
_SEARCH_TOTAL_S = 60.0
_deadline: contextvars.ContextVar = contextvars.ContextVar("web_search_deadline", default=None)


class SearchProviderError(Exception):
    """A provider could not answer. ``code`` is the HTTP status when there is one."""

    def __init__(self, code: Optional[int], text: str, retry_after: Optional[float] = None):
        super().__init__(f"{code} {text}" if code else text)
        self.code = code
        self.text = text
        self.retry_after = retry_after  # set only for a 429 asking > _MAX_RETRY_WAIT

    @property
    def short(self) -> str:
        """'402 credits exhausted' / 'request timed out (30s)'."""
        return f"{self.code} {self.text}" if self.code else self.text

    @property
    def sentence(self) -> str:
        """'returned 402: credits exhausted' / 'failed: request timed out (30s)'."""
        return f"returned {self.code}: {self.text}" if self.code else f"failed: {self.text}"


# ============================================================
# HTTP helpers
# ============================================================

async def _throttle():
    """Ensure a minimum interval between search API requests."""
    global _last_request_time
    now = time.monotonic()
    elapsed = now - _last_request_time
    if elapsed < _MIN_INTERVAL:
        await asyncio.sleep(_MIN_INTERVAL - elapsed)
    _last_request_time = time.monotonic()


def _retry_after_seconds(response) -> Optional[float]:
    """Retry-After in seconds. RFC 9110 allows delta-seconds or an HTTP-date."""
    try:
        raw = (response.headers.get("retry-after") or "").strip()
    except Exception:
        return None
    if not raw:
        return None
    try:
        val = float(raw)
        if not math.isfinite(val):
            return None
        return min(max(0.0, val), _MAX_COOLDOWN)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return min(max(0.0, (when - datetime.now(timezone.utc)).total_seconds()), _MAX_COOLDOWN)


# Words a provider uses to say the quota or credit itself is gone, so waiting
# a few seconds cannot help. 402/432/433 are credit statuses on their own.
_QUOTA_MARKERS = (
    "run out of searches",      # SerpApi 429
    "quota_limited",            # Brave 429
    "credit_exhausted",         # Brave 402
    "usage_limit_exceeded",     # Brave 402
    "no_more_credits",          # Exa 402
    "budget_exceeded",          # Exa 402 (API key / team budget)
    "exceeds your plan",        # Tavily 432
)
_QUOTA_STATUSES = (432, 433)    # Tavily: plan limit / pay-as-you-go limit


def _says_quota(body: str) -> bool:
    low = (body or "").lower()
    return any(m in low for m in _QUOTA_MARKERS)


async def _request(client, method: str, url: str, **kwargs):
    """HTTP request with retry on 429/5xx.

    429: provider says the quota is gone -> return now (fall back);
    Retry-After <= 30s -> wait and retry; Retry-After > 30s -> return now
    (fall back, provider goes on cooldown); no Retry-After -> exponential
    backoff; retries used up -> return (fall back).
    """
    response = None
    for attempt in range(_MAX_RETRIES):
        await _throttle()
        response = await client.request(method, url, **kwargs)
        status = response.status_code
        if status == 429 or status >= 500:
            if status == 429 and _says_quota(getattr(response, "text", "")):
                return response
            if attempt < _MAX_RETRIES - 1:
                wait = _retry_after_seconds(response)
                if status == 429 and wait is not None and wait > _MAX_RETRY_WAIT:
                    return response
                delay = wait if wait is not None else _BASE_DELAY * (2 ** attempt)
                delay = min(delay, _MAX_RETRY_WAIT)
                end = _deadline.get()
                if end is not None and time.monotonic() + delay > end:
                    return response  # no time left to wait: fall back
                logger.warning(
                    f"Web search {status}, retrying in {delay:.1f}s "
                    f"(attempt {attempt + 1}/{_MAX_RETRIES})"
                )
                await asyncio.sleep(delay)
                continue
        return response
    return response


MSG_401 = "invalid or rejected API key"
MSG_403 = "access denied or insufficient permissions"
MSG_402 = "payment required or credits exhausted"
MSG_429 = "rate limit or quota exceeded"
MSG_QUOTA = "quota or credits exhausted"
MSG_5XX = "provider server error"
MSG_TIMEOUT = f"request timed out ({TIMEOUT_S}s)"
MSG_NETWORK = "network or connection error"


def _error_for_status(
    status: int, body: str = "", retry_after: Optional[float] = None,
) -> SearchProviderError:
    """Map a failed response to a message. The body is kept whole here; it is
    sanitized and only then truncated in search_with_entry."""
    if status == 401:
        return SearchProviderError(status, MSG_401)
    if status == 403:
        return SearchProviderError(status, MSG_403)
    if status == 402:
        return SearchProviderError(status, MSG_402)
    if status in _QUOTA_STATUSES:
        return SearchProviderError(status, MSG_QUOTA)
    if status == 429:
        if _says_quota(body):
            return SearchProviderError(status, MSG_QUOTA)
        if retry_after is not None and retry_after > _MAX_RETRY_WAIT:
            return SearchProviderError(
                status,
                f"rate limited (retry after {math.ceil(retry_after)}s, exceeds waiting limit)",
                retry_after=retry_after,
            )
        return SearchProviderError(status, MSG_429)
    if status >= 500:
        return SearchProviderError(status, MSG_5XX)
    body = re.sub(r"\s+", " ", body or "").strip()
    return SearchProviderError(status, body or "request rejected")


SNIPPET_MAX = 300
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_snippet(text: str, limit: int = SNIPPET_MAX) -> str:
    """Plain one-line snippet: no HTML tags/entities, whitespace collapsed, capped.

    Brave wraps matches in <strong> and escapes quotes (&#x27;); Exa can send a
    whole page (one highlight of 6,000+ chars) as a single highlight.
    """
    text = html.unescape(_TAG_RE.sub("", text or ""))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


_MD_LINE_RE = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+|[-*+][ \t]+|>[ \t]?|\d+\.[ \t]+)", re.M)
_MD_RULE_RE = re.compile(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$", re.M)
_MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_EMPH_RE = re.compile(r"(\*\*|__|`)")


def _strip_markdown(text: str) -> str:
    """Drop markdown markup Exa sends in highlights (headings, bullets, rules,
    links, bold, code ticks), keeping the words. Runs before whitespace is
    collapsed, because heading/bullet markers are only matched at line start."""
    text = _MD_RULE_RE.sub("", text or "")
    text = _MD_LINE_RE.sub("", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    return _MD_EMPH_RE.sub("", text)


def _check(response) -> None:
    if response.status_code != 200:
        raise _error_for_status(
            response.status_code, response.text, _retry_after_seconds(response)
        )


# Query-string / header style secrets that a raw provider or httpx message
# may echo back (SerpApi sends the key in the URL).
_SECRET_RE = re.compile(
    r"((?:api[_-]?key|x-api-key|token|authorization|bearer)[\"']?\s*[=:]\s*[\"']?(?:bearer\s+)?)[^\s&\"',;]+",
    re.I,
)


def _redact(text: str, *secrets: str) -> str:
    """Mask API keys in a message before it reaches the user or the log."""
    text = text or ""
    for s in secrets:
        if s and len(s) >= 6:
            text = text.replace(s, "***")
    return _SECRET_RE.sub(r"\1***", text)


def sanitize_error(text: str, *secrets: str, limit: int = _ERR_MAX) -> str:
    """Raw error -> sanitize -> truncate. Redacting before cutting means a key
    split by the limit can never slip past the exact-key and pattern match."""
    clean = re.sub(r"\s+", " ", _redact(str(text or ""), *secrets)).strip()
    if len(clean) > limit:
        clean = clean[: limit - 3].rstrip() + "..."
    return clean


# ============================================================
# Drivers: each returns list[{title, url, snippet}]
# ============================================================

async def _tavily(client, query: str, count: int, api_key: str, params: dict) -> list:
    r = await _request(
        client, "POST", "https://api.tavily.com/search",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        json={"query": query, "max_results": count},
    )
    _check(r)
    return [
        {"title": x.get("title") or "", "url": x.get("url") or "", "snippet": x.get("content") or ""}
        for x in (r.json().get("results") or [])
    ]


async def _brave(client, query: str, count: int, api_key: str, params: dict) -> list:
    r = await _request(
        client, "GET", "https://api.search.brave.com/res/v1/web/search",
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
        params={"q": query, "count": count},
    )
    _check(r)
    return [
        {
            "title": _clean_snippet(x.get("title") or ""),
            "url": x.get("url") or "",
            "snippet": _clean_snippet(x.get("description") or ""),
        }
        for x in ((r.json().get("web") or {}).get("results") or [])
    ]


async def _serpapi(client, query: str, count: int, api_key: str, params: dict) -> list:
    """SerpApi Google Search API (engine=google, no options)."""
    r = await _request(
        client, "GET", "https://serpapi.com/search.json",
        params={"engine": "google", "q": query, "api_key": api_key},
    )
    _check(r)
    data = r.json()
    err = data.get("error")
    if err:
        # An empty Google page comes back as an error string, not as a failure.
        if "returned any results" in err:
            return []
        low = err.lower()
        if "api key" in low:
            raise SearchProviderError(401, MSG_401)
        if "run out of searches" in low or "out of searches" in low:
            raise SearchProviderError(402, MSG_402)
        raise SearchProviderError(None, err)
    return [
        {"title": x.get("title") or "", "url": x.get("link") or "", "snippet": x.get("snippet") or ""}
        for x in (data.get("organic_results") or [])
    ]


async def _exa(client, query: str, count: int, api_key: str, params: dict) -> list:
    mode = (params or {}).get("type") or EXA_DEFAULT_MODE
    r = await _request(
        client, "POST", "https://api.exa.ai/search",
        headers={"Content-Type": "application/json", "x-api-key": api_key},
        json={
            "query": query,
            "type": mode,
            "numResults": count,
            "contents": {"highlights": True},
        },
    )
    _check(r)
    out = []
    for x in (r.json().get("results") or []):
        highlights = [h for h in (x.get("highlights") or []) if h]
        raw = " ... ".join(highlights) if highlights else (x.get("text") or "")
        snippet = _clean_snippet(_strip_markdown(raw))
        out.append({"title": x.get("title") or "", "url": x.get("url") or "", "snippet": snippet})
    return out


_DRIVER_FUNCS = {
    "tavily": _tavily,
    "brave": _brave,
    "serpapi": _serpapi,
    "exa": _exa,
}


# ============================================================
# Registry
# ============================================================

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "provider"


def default_label(driver: str, mode: Optional[str] = None) -> str:
    if driver == "exa":
        return f"Exa {(mode or EXA_DEFAULT_MODE).title()}"
    return DRIVERS.get(driver, driver)


async def _save(providers: list, active: str) -> None:
    await set_config(PROVIDERS_KEY, providers)
    await set_config(ACTIVE_KEY, active)


async def _migrate_legacy() -> tuple[list, str]:
    """Carry a pre-registry key (web_search.api_key) over as the first entry."""
    api_key = await get_config("web_search.api_key", "") or ""
    if not api_key:
        return [], ""
    driver = await get_config("web_search.driver", "") or ""
    if driver not in DRIVERS:
        driver = "tavily" if api_key.startswith("tvly-") else "brave"
    entry = await add_provider(driver, api_key)
    await set_config("web_search.api_key", "")
    logger.info(f"Migrated legacy web_search.api_key to provider '{entry['key']}'")
    return await get_config(PROVIDERS_KEY, []) or [], entry["key"]


async def load_providers() -> tuple[list, str]:
    """Return (providers, active_key). Migrates the legacy single key once."""
    providers = await get_config(PROVIDERS_KEY, []) or []
    active = await get_config(ACTIVE_KEY, "") or ""
    if not providers:
        providers, active = await _migrate_legacy()
    keys = [p.get("key") for p in providers]
    if providers and active not in keys:
        active = keys[0]
        await set_config(ACTIVE_KEY, active)
    return providers, active


def get_entry(providers: list, key: str) -> Optional[dict]:
    return next((p for p in providers if p.get("key") == key), None)


async def add_provider(driver: str, api_key: str, mode: Optional[str] = None,
                       label: Optional[str] = None) -> dict:
    """Append a provider. The first provider ever added becomes the default."""
    if driver not in DRIVERS:
        raise ValueError(f"Unknown web search driver: {driver}")
    providers = await get_config(PROVIDERS_KEY, []) or []
    active = await get_config(ACTIVE_KEY, "") or ""

    params = {}
    base = driver
    if driver == "exa":
        mode = mode if mode in EXA_MODES else EXA_DEFAULT_MODE
        params["type"] = mode
        base = f"exa-{mode}"

    keys = {p.get("key") for p in providers}
    key, n = _slug(base), 2
    while key in keys:
        key, n = f"{_slug(base)}-{n}", n + 1

    labels = {p.get("label") for p in providers}
    base_label = label or default_label(driver, mode)
    new_label, n = base_label, 2
    while new_label in labels:
        new_label, n = f"{base_label} {n}", n + 1

    cred_key = f"credential.web_search_{key.replace('-', '_')}"
    await set_config(cred_key, api_key, f"Web search API key ({new_label})")

    entry = {"key": key, "label": new_label, "driver": driver,
             "credential_key": cred_key, "params": params}
    providers.append(entry)
    if not active or active not in keys:
        active = key
    await _save(providers, active)
    return entry


async def set_active(key: str) -> bool:
    providers = await get_config(PROVIDERS_KEY, []) or []
    if not get_entry(providers, key):
        return False
    await set_config(ACTIVE_KEY, key)
    return True


async def rename_provider(key: str, label: str) -> bool:
    providers = await get_config(PROVIDERS_KEY, []) or []
    entry = get_entry(providers, key)
    if not entry:
        return False
    entry["label"] = label
    await set_config(PROVIDERS_KEY, providers)
    return True


async def delete_provider(key: str) -> bool:
    """Remove a provider and its credential. Caller guards the default one."""
    providers = await get_config(PROVIDERS_KEY, []) or []
    active = await get_config(ACTIVE_KEY, "") or ""
    entry = get_entry(providers, key)
    if not entry:
        return False
    providers = [p for p in providers if p.get("key") != key]
    if entry.get("credential_key"):
        await delete_config(entry["credential_key"])
    if active == key:
        active = providers[0]["key"] if providers else ""
    await _save(providers, active)
    _cooldowns.pop(key, None)  # a new provider may reuse the key
    return True


# ============================================================
# Search
# ============================================================

async def search_with_entry(entry: dict, query: str, count: int) -> list:
    """Run one search on one provider. Raises SearchProviderError."""
    driver = entry.get("driver", "")
    fn = _DRIVER_FUNCS.get(driver)
    if not fn:
        raise SearchProviderError(None, f"unknown driver '{driver}'")
    api_key = await get_config(entry.get("credential_key", ""), "") or ""
    if not api_key:
        raise SearchProviderError(None, "API key missing")
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            results = await fn(client, query, count, api_key, entry.get("params") or {})
    except SearchProviderError as e:
        raise SearchProviderError(
            e.code, sanitize_error(e.text, api_key), retry_after=e.retry_after
        ) from None
    except httpx.TimeoutException:
        raise SearchProviderError(None, MSG_TIMEOUT) from None
    except httpx.HTTPError as e:
        logger.debug(f"web search network error: {sanitize_error(str(e), api_key, limit=500)}")
        raise SearchProviderError(None, MSG_NETWORK) from None
    except Exception as e:  # driver bug: report it, never with the key in it
        msg = sanitize_error(str(e), api_key) or type(e).__name__
        logger.error(f"Web search provider {entry.get('key')} crashed: {msg}")
        raise SearchProviderError(None, msg) from None
    _cooldowns.pop(entry.get("key"), None)  # a success ends any cooldown
    return results


def fallback_order(providers: list, active: str) -> list:
    """Default first, then the rest in list order, wrapping around."""
    keys = [p.get("key") for p in providers]
    start = keys.index(active) if active in keys else 0
    return providers[start:] + providers[:start]


def _name(entry: dict) -> str:
    return f"{entry.get('label', entry.get('key'))} ({entry.get('driver')})"


def format_results(query: str, results: list, count: int) -> str:
    if not results:
        return f"No results found for: {query}"
    lines = []
    for i, r in enumerate(results[:count], 1):
        title = r.get("title") or "No title"
        snippet = r.get("snippet") or "No description"
        lines.append(f"{i}. **{title}**\n   {r.get('url', '')}\n   {snippet}")
    return f"Search results for: {query}\n\n" + "\n\n".join(lines)


NOT_EVIDENCE = (
    "This is a search service failure, not evidence that the information "
    "is unavailable online."
)

NOT_CONFIGURED = (
    "Error: Web search is not configured. No search provider has been added.\n"
    "Ask the owner to add one via /search."
)


def cooldown_left(key: str) -> float:
    """Seconds a provider still sits out after a long Retry-After (0 = usable)."""
    until = _cooldowns.get(key)
    if until is None:
        return 0.0
    left = until - time.monotonic()
    if left <= 0:
        _cooldowns.pop(key, None)
        return 0.0
    return left


async def run_search(query: str, count: int = 5) -> str:
    """Search with the default provider, falling back through the list."""
    providers, active = await load_providers()
    if not providers:
        return NOT_CONFIGURED

    failures: list[tuple[dict, SearchProviderError]] = []
    end = time.monotonic() + _SEARCH_TOTAL_S
    token = _deadline.set(end)
    try:
        return await _run_chain(query, count, providers, active, failures, end)
    finally:
        _deadline.reset(token)


async def _run_chain(query, count, providers, active, failures, end) -> str:
    for entry in fallback_order(providers, active):
        key = entry.get("key")
        if failures and time.monotonic() >= end:
            failures.append((entry, SearchProviderError(
                None, f"not tried (search time limit {int(_SEARCH_TOTAL_S)}s)")))
            continue
        left = cooldown_left(key)
        if left > 0:
            failures.append((entry, SearchProviderError(
                429, f"rate limited (cooling down, {math.ceil(left)}s left)")))
            continue
        try:
            # v1.23.93: the time limit also cuts a request in flight (it
            # only stopped new providers before, worst case ~60-90 s).
            results = await asyncio.wait_for(
                search_with_entry(entry, query, count),
                timeout=max(1.0, end - time.monotonic()))
        except asyncio.TimeoutError:
            logger.warning(f"Web search provider {key} cut at the search time limit")
            failures.append((entry, SearchProviderError(
                None, f"stopped at the search time limit ({int(_SEARCH_TOTAL_S)}s)")))
            continue
        except SearchProviderError as e:
            if e.retry_after:
                _cooldowns[key] = time.monotonic() + e.retry_after
            logger.warning(f"Web search provider {key} failed: {e.short}")
            failures.append((entry, e))
            continue
        except Exception as e:  # never let one provider break the chain
            msg = sanitize_error(str(e)) or type(e).__name__
            logger.error(f"Web search provider {key} crashed: {msg}")
            failures.append((entry, SearchProviderError(None, msg)))
            continue

        body = format_results(query, results, count)
        if failures:
            failed = ", ".join(f"{_name(f)} failed ({err.short})" for f, err in failures)
            body = f"Note: {failed}, results below are from {_name(entry)}.\n\n" + body
        return body

    if len(providers) == 1:
        entry, err = failures[0]
        return (
            f"Error: Web search failed. {_name(entry)} {err.sentence}.\n"
            "No backup provider is configured. Add another provider via /search.\n"
            + NOT_EVIDENCE
        )
    lines = [f"{i}. {_name(f)}: {err.short}" for i, (f, err) in enumerate(failures, 1)]
    return (
        f"Error: Web search failed on all {len(failures)} providers:\n"
        + "\n".join(lines)
        + "\nCheck the providers via /search.\n"
        + NOT_EVIDENCE
    )
