"""v1.23.62: web search provider registry (/search) + fallback."""

import pytest

from syne.tools import web_search_providers as wsp
from syne.tools.web_search import web_search_handler


@pytest.fixture
def store(monkeypatch):
    data = {}

    async def get_config(key, default=None):
        return data.get(key, default)

    async def set_config(key, value, description=None):
        data[key] = value

    async def delete_config(key):
        return data.pop(key, None) is not None

    monkeypatch.setattr(wsp, "get_config", get_config)
    monkeypatch.setattr(wsp, "set_config", set_config)
    monkeypatch.setattr(wsp, "delete_config", delete_config)
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    wsp._cooldowns.clear()
    return data


def _fake_drivers(monkeypatch, outcomes, calls):
    """outcomes: driver -> list of results or SearchProviderError."""
    def make(drv):
        async def fn(client, query, count, api_key, params):
            calls.append(drv)
            out = outcomes[drv]
            if isinstance(out, Exception):
                raise out
            return out
        return fn
    monkeypatch.setattr(wsp, "_DRIVER_FUNCS", {d: make(d) for d in wsp.DRIVERS})


HIT = [{"title": "T", "url": "https://x.test", "snippet": "S"}]


async def test_legacy_key_migrated_once(store):
    store["web_search.api_key"] = "tvly-abcdef123456"
    store["web_search.driver"] = "tavily"
    providers, active = await wsp.load_providers()
    assert len(providers) == 1
    assert providers[0]["driver"] == "tavily" and providers[0]["label"] == "Tavily"
    assert active == providers[0]["key"]
    assert store[providers[0]["credential_key"]] == "tvly-abcdef123456"
    assert store["web_search.api_key"] == ""
    providers2, _ = await wsp.load_providers()
    assert len(providers2) == 1


async def test_add_first_is_default_and_labels(store):
    a = await wsp.add_provider("tavily", "k" * 20)
    b = await wsp.add_provider("exa", "e" * 20)
    c = await wsp.add_provider("exa", "f" * 20, mode="lite")
    d = await wsp.add_provider("tavily", "t" * 20)
    _, active = await wsp.load_providers()
    assert active == a["key"]
    assert b["label"] == "Exa Auto" and b["params"] == {"type": "auto"}
    assert c["label"] == "Exa Lite"
    assert d["label"] == "Tavily 2" and d["key"] != a["key"]
    assert await wsp.set_active(c["key"])
    _, active = await wsp.load_providers()
    assert active == c["key"]


async def test_not_configured(store):
    out = await web_search_handler("q")
    assert out == wsp.NOT_CONFIGURED


async def test_single_provider_failure_message(store, monkeypatch):
    await wsp.add_provider("exa", "e" * 20)
    calls = []
    _fake_drivers(monkeypatch, {"exa": wsp.SearchProviderError(402, "credits exhausted")}, calls)
    out = await web_search_handler("q")
    assert out == (
        "Error: Web search failed. Exa Auto (exa) returned 402: credits exhausted.\n"
        "No backup provider is configured. Add another provider via /search.\n"
        + wsp.NOT_EVIDENCE
    )


async def test_single_provider_timeout_message(store, monkeypatch):
    await wsp.add_provider("tavily", "t" * 20)
    _fake_drivers(monkeypatch, {"tavily": wsp.SearchProviderError(None, "request timed out (30s)")}, [])
    out = await web_search_handler("q")
    assert out.startswith("Error: Web search failed. Tavily (tavily) failed: request timed out (30s).")


async def test_fallback_order_wraps_from_default(store, monkeypatch):
    await wsp.add_provider("tavily", "t" * 20)
    b = await wsp.add_provider("brave", "b" * 20)
    await wsp.add_provider("serpapi", "s" * 20)
    await wsp.set_active(b["key"])
    calls = []
    _fake_drivers(monkeypatch, {
        "brave": wsp.SearchProviderError(429, "rate limited after 3 retries"),
        "serpapi": wsp.SearchProviderError(402, "credits exhausted"),
        "tavily": HIT,
        "exa": HIT,
    }, calls)
    out = await web_search_handler("q")
    assert calls == ["brave", "serpapi", "tavily"]
    assert out.startswith(
        "Note: Brave (brave) failed (429 rate limited after 3 retries), "
        "SerpApi (serpapi) failed (402 credits exhausted), "
        "results below are from Tavily (tavily).\n\n"
    )
    assert "https://x.test" in out


async def test_all_failed_message(store, monkeypatch):
    await wsp.add_provider("exa", "e" * 20)
    await wsp.add_provider("tavily", "t" * 20)
    await wsp.add_provider("serpapi", "s" * 20)
    _fake_drivers(monkeypatch, {
        "exa": wsp.SearchProviderError(402, "credits exhausted"),
        "tavily": wsp.SearchProviderError(429, "rate limited after 3 retries"),
        "serpapi": wsp.SearchProviderError(None, "request timed out (30s)"),
    }, [])
    out = await web_search_handler("q")
    assert out == (
        "Error: Web search failed on all 3 providers:\n"
        "1. Exa Auto (exa): 402 credits exhausted\n"
        "2. Tavily (tavily): 429 rate limited after 3 retries\n"
        "3. SerpApi (serpapi): request timed out (30s)\n"
        "Check the providers via /search.\n"
        + wsp.NOT_EVIDENCE
    )


async def test_empty_results_do_not_fall_back(store, monkeypatch):
    await wsp.add_provider("tavily", "t" * 20)
    await wsp.add_provider("brave", "b" * 20)
    calls = []
    _fake_drivers(monkeypatch, {"tavily": [], "brave": HIT}, calls)
    out = await web_search_handler("q")
    assert calls == ["tavily"]
    assert out == "No results found for: q"


async def test_delete_removes_credential_and_moves_default(store):
    a = await wsp.add_provider("tavily", "t" * 20)
    await wsp.delete_provider(a["key"])
    providers, active = await wsp.load_providers()
    assert providers == [] and active == ""
    assert a["credential_key"] not in store


class _Resp:
    def __init__(self, status, payload, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text
        self.headers = {}

    def json(self):
        return self._payload


class _Client:
    def __init__(self, resp):
        self.resp = resp
        self.calls = []

    async def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        return self.resp


async def test_exa_request_body_and_snippet(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    client = _Client(_Resp(200, {"results": [
        {"title": "A", "url": "https://a", "highlights": ["h1", "h2"]},
        {"title": "B", "url": "https://b", "text": "x" * 500},
    ]}))
    out = await wsp._exa(client, "q", 7, "KEY", {})
    method, url, kw = client.calls[0]
    assert url == "https://api.exa.ai/search"
    assert kw["headers"]["x-api-key"] == "KEY"
    assert kw["json"] == {"query": "q", "type": "auto", "numResults": 7,
                          "contents": {"highlights": True}}
    assert out[0]["snippet"] == "h1 ... h2"
    assert len(out[1]["snippet"]) == 300


async def test_exa_long_highlight_capped(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    page = "# riyogarta/syne\n\n- Stars: 15\n" + "word " * 2000
    client = _Client(_Resp(200, {"results": [
        {"title": "S", "url": "https://s", "highlights": [page]}]}))
    out = await wsp._exa(client, "q", 5, "K", {})
    snip = out[0]["snippet"]
    assert len(snip) <= wsp.SNIPPET_MAX and snip.endswith("...")
    assert "\n" not in snip


async def test_exa_strips_markdown(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    hl = ("# riyogarta\n\n- Login: riyogarta\n- Public repos: 4\n\n---\n\n"
          "## Top Repositories\n\n* **riyogarta/syne** - AI Agent (13 stars)\n"
          "### [Budi Luhur University](https://www.linkedin.com/school/x) `code`")
    client = _Client(_Resp(200, {"results": [
        {"title": "R", "url": "https://r", "highlights": [hl]}]}))
    out = await wsp._exa(client, "q", 5, "K", {})
    assert out[0]["snippet"] == (
        "riyogarta Login: riyogarta Public repos: 4 Top Repositories "
        "riyogarta/syne - AI Agent (13 stars) Budi Luhur University code")


async def test_brave_strips_html(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    client = _Client(_Resp(200, {"web": {"results": [
        {"title": "Riyogarta&#x27;s <b>page</b>", "url": "https://r",
         "description": "<strong>Games Played: 49</strong> &amp; Won: 28"}]}}))
    out = await wsp._brave(client, "q", 5, "K", {})
    assert out == [{"title": "Riyogarta's page", "url": "https://r",
                    "snippet": "Games Played: 49 & Won: 28"}]


async def test_exa_402(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._exa(_Client(_Resp(402, {})), "q", 5, "K", {"type": "lite"})
    assert e.value.short == "402 payment required or credits exhausted"


async def test_serpapi_parsing_and_errors(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    client = _Client(_Resp(200, {"organic_results": [
        {"title": "G", "link": "https://g", "snippet": "s"}]}))
    out = await wsp._serpapi(client, "q", 5, "K", {})
    assert out == [{"title": "G", "url": "https://g", "snippet": "s"}]
    assert client.calls[0][2]["params"]["engine"] == "google"

    out = await wsp._serpapi(_Client(_Resp(200, {
        "error": "Google hasn't returned any results for this query."})), "q", 5, "K", {})
    assert out == []

    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._serpapi(_Client(_Resp(200, {
            "error": "Your account has run out of searches."})), "q", 5, "K", {})
    assert e.value.short == "402 payment required or credits exhausted"

    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._serpapi(_Client(_Resp(401, {}, "Invalid API key")), "q", 5, "K", {})
    assert e.value.short == "401 invalid or rejected API key"


# ---- v1.23.65: status table, retry policy, redaction, failure != absence ----

@pytest.mark.parametrize("status,text", [
    (401, "invalid or rejected API key"),
    (403, "access denied or insufficient permissions"),
    (402, "payment required or credits exhausted"),
    (429, "rate limit or quota exceeded"),
    (500, "provider server error"),
    (503, "provider server error"),
])
def test_status_messages(status, text):
    assert wsp._error_for_status(status).short == f"{status} {text}"


class _SeqClient:
    """Returns the given responses in order (last one repeats)."""
    def __init__(self, resps):
        self.resps = list(resps)
        self.calls = 0

    async def request(self, method, url, **kw):
        self.calls += 1
        return self.resps[min(self.calls, len(self.resps)) - 1]


@pytest.mark.parametrize("status", [401, 402, 403])
async def test_no_retry_on_key_or_credit_errors(monkeypatch, status):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    client = _SeqClient([_Resp(status, {})])
    with pytest.raises(wsp.SearchProviderError):
        await wsp._brave(client, "q", 5, "K", {})
    assert client.calls == 1


async def test_429_long_retry_after_falls_back_not_quota(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    slept = []

    async def fake_sleep(s):
        slept.append(s)
    monkeypatch.setattr(wsp.asyncio, "sleep", fake_sleep)
    r = _Resp(429, {})
    r.headers = {"retry-after": "3600"}
    client = _SeqClient([r])
    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._brave(client, "q", 5, "K", {})
    assert client.calls == 1 and slept == []
    assert e.value.short == "429 rate limited (retry after 3600s, exceeds waiting limit)"
    assert e.value.retry_after == 3600


async def test_429_short_retry_after_is_retried(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)

    async def fake_sleep(s):
        pass
    monkeypatch.setattr(wsp.asyncio, "sleep", fake_sleep)
    r = _Resp(429, {})
    r.headers = {"retry-after": "1"}
    ok = _Resp(200, {"web": {"results": []}})
    client = _SeqClient([r, ok])
    assert await wsp._brave(client, "q", 5, "K", {}) == []
    assert client.calls == 2


def test_redact():
    key = "sk-SECRET-123456"
    msg = f"GET https://serpapi.com/search.json?q=x&api_key={key}&engine=google failed"
    out = wsp._redact(msg, key)
    assert key not in out and "api_key=***" in out
    assert wsp._redact("Authorization: Bearer abcdefghij") == "Authorization: Bearer ***"
    assert wsp._redact('{"x-api-key": "zzzzzzzz"}') == '{"x-api-key": "***"}'


async def test_key_never_leaks_from_any_failure_path(store, monkeypatch):
    import httpx
    key = "serp-LEAKY-KEY-998877"
    await wsp.add_provider("serpapi", key)

    async def boom(client, query, count, api_key, params):
        raise httpx.ConnectError(
            f"connect failed for https://serpapi.com/search.json?api_key={api_key}")
    monkeypatch.setattr(wsp, "_DRIVER_FUNCS", {"serpapi": boom})
    out = await web_search_handler("q")
    assert key not in out
    assert "network or connection error" in out

    async def raw(client, query, count, api_key, params):
        raise wsp.SearchProviderError(400, f"bad request, key {api_key} rejected")
    monkeypatch.setattr(wsp, "_DRIVER_FUNCS", {"serpapi": raw})
    out = await web_search_handler("q")
    assert key not in out and "***" in out

    async def crash(client, query, count, api_key, params):
        raise RuntimeError(f"unexpected api_key={api_key}")
    monkeypatch.setattr(wsp, "_DRIVER_FUNCS", {"serpapi": crash})
    out = await web_search_handler("q")
    assert key not in out


async def test_failure_and_no_results_are_distinct(store, monkeypatch):
    await wsp.add_provider("tavily", "t" * 20)
    _fake_drivers(monkeypatch, {"tavily": []}, [])
    empty = await web_search_handler("q")
    assert empty == "No results found for: q"
    assert wsp.NOT_EVIDENCE not in empty
    _fake_drivers(monkeypatch, {"tavily": wsp.SearchProviderError(500, "provider server error")}, [])
    failed = await web_search_handler("q")
    assert failed.startswith("Error: Web search failed.")
    assert failed.endswith(wsp.NOT_EVIDENCE)


# ---- v1.23.66: 429 diagnosis, RFC 9110 Retry-After, sanitize->truncate, cooldown ----

def _patch_sleep(monkeypatch):
    slept = []

    async def fake_sleep(s):
        slept.append(s)
    monkeypatch.setattr(wsp.asyncio, "sleep", fake_sleep)
    return slept


def _http_date(seconds):
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    return format_datetime(datetime.now(timezone.utc) + timedelta(seconds=seconds), usegmt=True)


async def test_429_retry_after_http_date_long(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    slept = _patch_sleep(monkeypatch)
    r = _Resp(429, {})
    r.headers = {"retry-after": _http_date(125)}
    client = _SeqClient([r])
    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._brave(client, "q", 5, "K", {})
    assert client.calls == 1 and slept == []
    assert 100 < e.value.retry_after <= 125
    assert e.value.short.startswith("429 rate limited (retry after 12")
    assert e.value.short.endswith("s, exceeds waiting limit)")


async def test_429_retry_after_http_date_short_is_waited(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    slept = _patch_sleep(monkeypatch)
    r = _Resp(429, {})
    r.headers = {"retry-after": _http_date(10)}
    client = _SeqClient([r, _Resp(200, {"web": {"results": []}})])
    assert await wsp._brave(client, "q", 5, "K", {}) == []
    assert client.calls == 2 and len(slept) == 1 and 5 < slept[0] <= 10


@pytest.mark.parametrize("body", [
    '{"error": "Your account has run out of searches."}',
    '{"type": "ErrorResponse", "error": {"code": "QUOTA_LIMITED", "status": 429}}',
])
async def test_429_quota_body_no_retry(monkeypatch, body):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    slept = _patch_sleep(monkeypatch)
    client = _SeqClient([_Resp(429, {}, body)])
    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._brave(client, "q", 5, "K", {})
    assert client.calls == 1 and slept == []
    assert e.value.short == "429 quota or credits exhausted"
    assert e.value.retry_after is None


async def test_429_without_retry_after_backs_off_then_falls_back(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    slept = _patch_sleep(monkeypatch)
    client = _SeqClient([_Resp(429, {})])
    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._brave(client, "q", 5, "K", {})
    assert client.calls == 3 and slept == [2.0, 4.0]
    assert e.value.short == "429 rate limit or quota exceeded"


async def test_tavily_432_is_quota(monkeypatch):
    monkeypatch.setattr(wsp, "_MIN_INTERVAL", 0)
    body = '{"detail": {"error": "This request exceeds your plan\'s set usage limit."}}'
    client = _SeqClient([_Resp(432, {}, body)])
    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._tavily(client, "q", 5, "K", {})
    assert client.calls == 1
    assert e.value.short == "432 quota or credits exhausted"


async def test_sanitize_before_truncate(store, monkeypatch):
    key = "tvly-" + "Q" * 40
    await wsp.add_provider("tavily", key)

    async def long_err(client, query, count, api_key, params):
        raise wsp.SearchProviderError(400, "x" * 140 + " " + api_key + " tail")
    monkeypatch.setattr(wsp, "_DRIVER_FUNCS", {"tavily": long_err})
    out = await web_search_handler("q")
    assert "tvly-" not in out and "QQQQ" not in out


async def test_crash_with_bare_key_redacted(store, monkeypatch):
    key = "bare-key-ABCDEFGH12345"
    await wsp.add_provider("brave", key)

    async def crash(client, query, count, api_key, params):
        raise ValueError(f"weird state {api_key}")
    monkeypatch.setattr(wsp, "_DRIVER_FUNCS", {"brave": crash})
    out = await web_search_handler("q")
    assert key not in out and "***" in out


async def test_cooldown_skips_provider_until_expired(store, monkeypatch):
    a = await wsp.add_provider("tavily", "t" * 20)
    await wsp.add_provider("brave", "b" * 20)
    calls = []
    _fake_drivers(monkeypatch, {
        "tavily": wsp.SearchProviderError(
            429, "rate limited (retry after 120s, exceeds waiting limit)", retry_after=120),
        "brave": HIT,
    }, calls)
    out = await web_search_handler("q")
    assert calls == ["tavily", "brave"]
    assert ("Tavily (tavily) failed (429 rate limited (retry after 120s, "
            "exceeds waiting limit))") in out
    assert 0 < wsp.cooldown_left(a["key"]) <= 120

    calls.clear()
    out = await web_search_handler("q")
    assert calls == ["brave"]
    assert "429 rate limited (cooling down, " in out

    wsp._cooldowns[a["key"]] = wsp.time.monotonic() - 1  # expired
    calls.clear()
    await web_search_handler("q")
    assert calls[0] == "tavily"


async def test_success_ends_cooldown(store, monkeypatch):
    a = await wsp.add_provider("tavily", "t" * 20)
    wsp._cooldowns[a["key"]] = wsp.time.monotonic() + 999
    _fake_drivers(monkeypatch, {"tavily": HIT}, [])
    await wsp.search_with_entry(a, "test", 3)  # what /search Test runs
    assert wsp.cooldown_left(a["key"]) == 0
