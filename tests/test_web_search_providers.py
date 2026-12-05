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
        "No backup provider is configured. Add another provider via /search."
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
        "Check the providers via /search."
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
    assert e.value.short == "402 credits exhausted"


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
    assert e.value.short == "402 credits exhausted"

    with pytest.raises(wsp.SearchProviderError) as e:
        await wsp._serpapi(_Client(_Resp(401, {}, "Invalid API key")), "q", 5, "K", {})
    assert e.value.short == "401 invalid or rejected API key"
