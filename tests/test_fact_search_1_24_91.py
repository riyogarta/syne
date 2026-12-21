"""v1.24.91: facts are searched before a rewrite (Riyo 21 Dec 2026)."""

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

import syne.conversation as C
import syne.db.models as DBM
from syne.conversation import Conversation
from syne.llm.provider import ChatMessage, ChatResponse, LLMBadRequestError
from syne.rule_checker import CheckResult, VerdictState

FACT = CheckResult(VerdictState.VIOLATED, ["VERIFY_FACT_BEFORE_WRITE"], "tahun 1998 belum dicek")
CLEAN = CheckResult(VerdictState.CLEAN)
SCHEMAS = [{"type": "function", "function": {"name": "web_search", "parameters": {}}},
           {"type": "function", "function": {"name": "shell", "parameters": {}}}]
SEARCH_CALL = [{"name": "web_search", "args": {"query": "q"}, "id": "c1"}]


def _conv(rc, replies, provider=None):
    calls = []

    async def llm(phase, **kw):
        calls.append(kw)
        r = replies[len(calls) - 1]
        if isinstance(r, Exception):
            raise r
        return r

    fake = SimpleNamespace(
        _pending_consent_hash="", _tool_trace=[], provider=provider,
        _citation_setup=AsyncMock(return_value=None),
        _rule_checker_setup=AsyncMock(return_value={"x": 1}),
        _memory_guard_setup=AsyncMock(return_value=None),
        _rule_check_once=AsyncMock(side_effect=rc),
        _memory_guard_once=AsyncMock(),
        _llm_call=AsyncMock(side_effect=llm),
    )

    async def handle(resp, ctx, access, schemas):
        fake._tool_trace.append({"name": "web_search", "status": "ok"})
        return ChatResponse(content="draf dicek", model="m")

    fake._handle_tool_calls = AsyncMock(side_effect=handle)
    stats = {}
    fake._ts_note_rewrites = lambda st: stats.update(st)
    fake._unchecked_failures = (
        lambda *a, **k: Conversation._unchecked_failures(fake, *a, **k))
    return fake, calls, stats


async def _run(monkeypatch, fake, schemas=SCHEMAS, budget=None):
    async def gc(key, default=None):
        if key == "security.rewrite_budget" and budget is not None:
            return budget
        return default
    monkeypatch.setattr(DBM, "get_config", gc)
    return await Conversation._verify_and_rewrite(
        fake, response=ChatResponse(content="draf 0", model="m"), context=[],
        tool_schemas=schemas, access_level="owner", chat_kwargs={},
        user_message="pesan", tools_ran=False,
    )


def _text(t):
    return ChatResponse(content=t, model="m")


def _tool():
    return ChatResponse(content="", model="m", tool_calls=SEARCH_CALL)


async def test_rewrite_without_search_is_rejected_by_code(monkeypatch):
    fake, calls, st = _conv([FACT, CLEAN], [_text("draf 1"), _tool()])
    out = await _run(monkeypatch, fake)
    assert out.content == "draf dicek"
    assert fake._rule_check_once.await_count == 2
    assert st["triggers"] == ["rule_check", "fact_check"] and st["outcome"] == "clean"
    assert "did not call web_search" in calls[1]["messages"][-1].content


async def test_no_search_tool_offered_layer_off(monkeypatch):
    fake, calls, st = _conv([FACT, CLEAN], [_text("draf 1")])
    await _run(monkeypatch, fake, schemas=[SCHEMAS[1]])
    assert st["triggers"] == ["rule_check"] and st["outcome"] == "clean"


async def test_other_rules_not_enforced(monkeypatch):
    bad = CheckResult(VerdictState.VIOLATED, ["NO_EMDASH"], "em dash")
    fake, calls, st = _conv([bad, CLEAN], [_text("draf 1")])
    await _run(monkeypatch, fake)
    assert st["triggers"] == ["rule_check"]
    assert "force_tool_choice" not in calls[0]


async def test_forced_on_supporting_driver(monkeypatch):
    prov = SimpleNamespace(supports_forced_tool_choice=True, name="openai", chat_model="m")
    fake, calls, st = _conv([FACT, CLEAN], [_tool()], provider=prov)
    out = await _run(monkeypatch, fake)
    assert calls[0]["force_tool_choice"] is True
    assert [s["function"]["name"] for s in calls[0]["tools"]] == ["web_search"]
    assert out.content == "draf dicek" and st["triggers"] == ["rule_check"]


async def test_never_forced_on_driver_without_support(monkeypatch):
    prov = SimpleNamespace(supports_forced_tool_choice=False, name="anthropic", chat_model="m")
    fake, calls, st = _conv([FACT, CLEAN], [_text("draf 1"), _tool()], provider=prov)
    await _run(monkeypatch, fake)
    assert all("force_tool_choice" not in kw for kw in calls)


async def test_forced_400_falls_back_and_is_remembered(monkeypatch):
    prov = SimpleNamespace(supports_forced_tool_choice=True, name="openai", chat_model="m400")
    fake, calls, st = _conv([FACT, CLEAN],
                            [LLMBadRequestError("tool_choice"), _tool()], provider=prov)
    try:
        out = await _run(monkeypatch, fake)
        assert out.content == "draf dicek"
        assert "force_tool_choice" not in calls[1]
        assert "openai|m400" in C._FORCED_TOOL_REJECTED
        assert C._forced_tool_key(prov, {}) is None
    finally:
        C._FORCED_TOOL_REJECTED.discard("openai|m400")


async def test_forced_other_error_falls_back_not_remembered(monkeypatch):
    prov = SimpleNamespace(supports_forced_tool_choice=True, name="openai", chat_model="m5")
    fake, calls, st = _conv([FACT, CLEAN],
                            [RuntimeError("down"), _tool()], provider=prov)
    out = await _run(monkeypatch, fake)
    assert out.content == "draf dicek"
    assert "openai|m5" not in C._FORCED_TOOL_REJECTED


async def test_budget_exhausted_names_fact_rule(monkeypatch):
    fake, calls, st = _conv(lambda *a, **k: FACT, [_text("a"), _text("b")])
    out = await _run(monkeypatch, fake, budget=2)
    assert st["outcome"] == "exhausted"
    assert st["triggers"] == ["rule_check", "fact_check"]
    assert "Rewrite budget exhausted (2)" in out.content
    assert "VERIFY_FACT_BEFORE_WRITE (no search)" in out.content


def test_searched_since_ignores_held_and_old_calls():
    trace = [{"name": "web_search", "status": "ok"}, {"name": "web_search", "status": "held"}]
    names = frozenset({"web_search"})
    assert not C._searched_since(trace, 1, names)
    assert C._searched_since(trace, 0, names)


# ── drivers ─────────────────────────────────────────────────────────────

def test_drivers_without_forcing_never_get_the_keyword():
    from syne.llm.anthropic import AnthropicProvider
    from syne.llm.ollama import OllamaProvider
    from syne.llm.together import TogetherProvider
    from syne.llm.unavailable import UnavailableProvider
    for cls in (AnthropicProvider, OllamaProvider, TogetherProvider, UnavailableProvider):
        assert cls.supports_forced_tool_choice is False
        assert "force_tool_choice" not in inspect.signature(cls.chat).parameters


def test_drivers_with_forcing_accept_the_keyword():
    from syne.llm.codex import CodexProvider
    from syne.llm.openai import OpenAIProvider
    from syne.llm.xai import XaiProvider
    for cls in (CodexProvider, OpenAIProvider, XaiProvider):
        assert cls.supports_forced_tool_choice is True
        assert "force_tool_choice" in inspect.signature(cls.chat).parameters


async def test_hybrid_forwards_only_when_supported():
    from syne.llm.hybrid import HybridProvider
    seen = {}

    class _Chat:
        supports_forced_tool_choice = False

        async def chat(self, *a, **kw):
            seen.update(kw)
            return ChatResponse(content="x", model="m")

    h = HybridProvider(_Chat(), _Chat())
    assert h.supports_forced_tool_choice is False
    await h.chat([ChatMessage(role="user", content="x")])
    assert "force_tool_choice" not in seen
    _Chat.supports_forced_tool_choice = True
    assert h.supports_forced_tool_choice is True
    await h.chat([ChatMessage(role="user", content="x")], force_tool_choice=True)
    assert seen["force_tool_choice"] is True


class _Stop(Exception):
    pass


def _capture(monkeypatch):
    bodies = []

    class _Stream:
        async def __aenter__(self):
            raise _Stop()

        async def __aexit__(self, *a):
            return False

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def stream(self, method, url, json=None, **k):
            bodies.append(json)
            return _Stream()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    return bodies


TOOLS = [{"type": "function", "function": {"name": "web_search", "parameters": {}}}]


@pytest.mark.parametrize("force,expected", [(True, "required"), (False, "auto")])
async def test_codex_tool_choice(monkeypatch, force, expected):
    from syne.llm.codex import CodexProvider
    bodies = _capture(monkeypatch)
    with pytest.raises(_Stop):
        await CodexProvider(access_token="t").chat(
            [ChatMessage(role="user", content="x")], tools=TOOLS, force_tool_choice=force)
    assert bodies[0]["tool_choice"] == expected


@pytest.mark.parametrize("force", [True, False])
async def test_openai_chat_completions_tool_choice(monkeypatch, force):
    from syne.llm.openai import OpenAIProvider
    bodies = _capture(monkeypatch)
    p = OpenAIProvider(api_key="k", chat_model="gpt-4o", base_url="https://api.together.xyz/v1")
    with pytest.raises(_Stop):
        await p.chat([ChatMessage(role="user", content="x")], tools=TOOLS,
                     force_tool_choice=force)
    assert bodies[0].get("tool_choice") == ("required" if force else None)


def test_openai_responses_tool_choice():
    from syne.llm.openai import OpenAIProvider
    p = OpenAIProvider(api_key="k", chat_model="gpt-6-luna")
    msgs = [ChatMessage(role="user", content="x")]
    assert p._build_responses_body(msgs, "gpt-6-luna", None, TOOLS, None)["tool_choice"] == "auto"
    assert p._build_responses_body(msgs, "gpt-6-luna", None, TOOLS, None,
                                   force_tool_choice=True)["tool_choice"] == "required"


def test_checker_prompt_asks_for_the_fact():
    from syne.rule_checker import _build_prompt
    p = _build_prompt("d", "u", [{"code": "A", "name": "n", "description": "d"}])
    assert "name that fact in the reason" in p
