"""1.24.97: checker prompt split into a cacheable system part + per-call part."""
import asyncio
from unittest.mock import AsyncMock

import syne.judge_model as JM
import syne.rule_checker as RC
from syne.llm.codex import CodexProvider
from syne.llm.xai import XaiProvider
from syne.rule_checker import _build_prompt, _build_prompt_parts, check_response

RULES = [{"code": "CAP001", "name": "Verify", "description": "x"}]


def test_system_part_identical_across_calls():
    s1, u1 = _build_prompt_parts("draf satu", "pesan 1", RULES,
                                 time_context="jam 1", available_tools=["b", "a"])
    s2, u2 = _build_prompt_parts("draf dua", "pesan 2", RULES, tools_ran=False,
                                 time_context="jam 2", tool_trace="x ok",
                                 available_tools=["a", "b"])
    assert s1 == s2
    assert "HARD RULES" in s1 and "a, b" in s1
    assert "draf satu" not in s1 and "pesan 1" not in s1 and "jam 1" not in s1
    assert "draf satu" in u1 and "DRAFT RESPONSE" in u1


def test_build_prompt_is_both_parts():
    s, u = _build_prompt_parts("d", "u", RULES)
    assert _build_prompt("d", "u", RULES) == s + "\n\n" + u


def test_system_judge_gets_parts_plain_judge_gets_whole():
    seen = {}

    async def sj(prompt, timeout, system=""):
        seen["sys"], seen["user"] = system, prompt
        return "CLEAN"
    sj.accepts_system = True

    async def pj(prompt, timeout):
        seen["whole"] = prompt
        return "CLEAN"

    asyncio.run(check_response(draft="x", user_message="y", hard_rules=RULES, judge=sj))
    asyncio.run(check_response(draft="x", user_message="y", hard_rules=RULES, judge=pj))
    assert "HARD RULES" in seen["sys"] and "HARD RULES" not in seen["user"]
    assert seen["whole"] == seen["sys"] + "\n\n" + seen["user"]


def test_provider_receives_system_message(monkeypatch):
    calls = {}

    class P:
        chat_model = "m"

        async def chat(self, messages, **kw):
            calls["m"] = messages
            from syne.llm.provider import ChatResponse
            return ChatResponse(content="CLEAN", model="m", input_tokens=1, output_tokens=1)

    asyncio.run(check_response(draft="x", user_message="y", hard_rules=RULES,
                               provider=P()))
    roles = [m.role for m in calls["m"]]
    assert roles == ["system", "user"]


def test_judge_model_judges_accept_system(monkeypatch):
    cvp = AsyncMock(return_value="CLEAN")
    monkeypatch.setattr(RC, "_check_via_provider", cvp)

    async def gc(key, default=None):
        return default
    j = asyncio.run(JM.build_judge("", default_provider="DEF", get_config=gc))
    assert j.accepts_system is True
    asyncio.run(j("u", 5.0, system="S"))
    assert cvp.call_args.kwargs["system"] == "S"


def test_cache_headers():
    c = CodexProvider("tok")
    h1, h2 = c._cache_headers("abc"), c._cache_headers("abc")
    assert h1 == h2 and list(h1) == ["session-id"]
    assert c._cache_headers("abd") != h1
    assert c._cache_headers("") == {}
    assert list(XaiProvider("tok")._cache_headers("abc")) == ["x-grok-conv-id"]
