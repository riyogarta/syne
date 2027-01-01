"""v1.25.76 (Riyo, 1 Jan 2027): a reply cut off at the output limit is not
the end of the work (main loop and sub-agents); sub-agents follow the
parent chat's /models settings and never end 'completed' with an empty
report; the main agent gets a turn of its own after a sub-agent; effort
per model in /models goes to Anthropic adaptive models."""

import asyncio
from types import SimpleNamespace

import pytest

import syne.subagent as SA
from syne.conversation import (Conversation, ConversationManager, subagent_history_text,
                               subagent_failed_tools, subagent_wake_text, WAKE_CHAIN_MAX)
from syne.llm.provider import (ChatMessage, ChatResponse, cut_off, cut_off_note, attach_note,
                               EFFORT_LEVELS)


def _cut(out=32000):
    return ChatResponse(content="", model="m", output_tokens=out, stop_reason="max_tokens")


def _tool(name="file_write"):
    return ChatResponse(content="", model="m", stop_reason="tool_use",
                        tool_calls=[{"name": name, "id": "t1", "args": {}}])


def _text(t):
    return ChatResponse(content=t, model="m", stop_reason="end_turn")


# ── helpers ───────────────────────────────────────────────────────────────

def test_cut_off_and_note():
    assert cut_off(_cut()) and not cut_off(_text("x")) and not cut_off(_tool())
    t = ChatResponse(content="", model="m", stop_reason="max_tokens",
                     tool_calls=[{"name": "x", "args": {}}])
    assert not cut_off(t)                         # a whole tool call came through
    assert "32000 tokens" in cut_off_note(_cut()) and "one tool call" in cut_off_note(_cut())


def test_attach_note_rides_on_the_tool_result():
    msgs = [ChatMessage(role="user", content="go"),
            ChatMessage(role="tool", content="ok", metadata={"tool_call_id": "1"})]
    attach_note(msgs, "NOTE")
    assert len(msgs) == 2 and msgs[-1].content == "ok\n\nNOTE"
    assert msgs[-1].metadata == {"tool_call_id": "1"}
    msgs = [ChatMessage(role="user", content="go")]
    attach_note(msgs, "NOTE")
    assert msgs[-1].role == "user" and msgs[-1].content == "NOTE"


# ── effort ────────────────────────────────────────────────────────────────

class _Captured(BaseException):
    pass


def _body(effort, model="claude-opus-5-5"):
    from syne.llm.anthropic import AnthropicProvider
    p = AnthropicProvider(chat_model=model)
    seen = {}

    async def token():
        return "tok"

    async def ua():
        return None

    class _Client:
        def stream(self, *a, json=None, **k):
            seen["body"] = json
            raise _Captured()

    p._load_token = token
    p._get_user_agent = ua
    p._build_headers = lambda *a, **k: {}
    p._get_client = lambda: _Client()
    with pytest.raises(_Captured):
        asyncio.run(p.chat([ChatMessage(role="user", content="hi")], effort=effort))
    return seen["body"]


def test_effort_goes_to_adaptive_claude_only():
    assert _body("high")["output_config"] == {"effort": "high"}
    assert "output_config" not in _body(None)
    assert "output_config" not in _body("turbo")                    # not a level
    assert "output_config" not in _body("high", model="claude-sonnet-4-20250514")


def test_build_chat_kwargs_effort_needs_support():
    conv = Conversation.__new__(Conversation)
    conv.model_params = {"max_tokens": 64000, "effort": "low"}
    conv.provider = SimpleNamespace(supports_effort=True)
    assert Conversation._build_chat_kwargs(conv) == {"max_tokens": 64000, "effort": "low"}
    conv.provider = SimpleNamespace()                               # e.g. an OpenAI driver
    assert "effort" not in Conversation._build_chat_kwargs(conv)
    conv.provider = SimpleNamespace(supports_effort=True)
    conv.model_params = {"effort": "fast"}
    assert "effort" not in Conversation._build_chat_kwargs(conv)
    assert EFFORT_LEVELS == ("low", "medium", "high", "xhigh", "max")


def test_hybrid_passes_effort_only_when_set():
    from syne.llm.hybrid import HybridProvider
    got = []

    class _Chat:
        supports_effort = True

        async def chat(self, *a, **k):
            got.append(k)
            return _text("x")

    h = HybridProvider.__new__(HybridProvider)
    h._chat = _Chat()
    asyncio.run(h.chat([ChatMessage(role="user", content="x")], effort="max"))
    asyncio.run(h.chat([ChatMessage(role="user", content="x")]))
    assert got[0]["effort"] == "max" and "effort" not in got[1]
    assert h.supports_effort is True


# ── sub-agent ─────────────────────────────────────────────────────────────

class _LLM:
    name = "fake"

    def __init__(self, replies, supports_effort=True):
        self.replies = list(replies)
        self.calls = []
        self.supports_effort = supports_effort

    async def chat(self, messages, tools=None, **kw):
        self.calls.append({"messages": [m.content for m in messages], "tools": tools, "kw": kw})
        return self.replies.pop(0)


class _Conn:
    async def execute(self, *a, **k):
        return None


class _ConnCtx:
    async def __aenter__(self):
        return _Conn()

    async def __aexit__(self, *a):
        return False


@pytest.fixture
def mgr(monkeypatch):
    async def cfg(key, default=None):
        return {"subagents.max_rounds": 10, "subagents.round_delay": 0}.get(key, default)
    monkeypatch.setattr(SA, "get_config", cfg)
    monkeypatch.setattr(SA, "get_connection", lambda: _ConnCtx())
    m = SA.SubAgentManager(provider=None, system_prompt="SYS")
    return m


def _run(mgr, llm, kw=None):
    return asyncio.run(mgr._execute_task("run-0001-x", "do it", None, None, llm, kw))


def test_cut_off_reply_is_retried_not_finished(mgr):
    llm = _LLM([_cut(), _tool(), _text("Report: wrote a.ts, tests 3 passed.")])
    out = _run(mgr, llm)
    assert out.startswith("Report: wrote a.ts")
    assert "output limit (32000 tokens" in llm.calls[1]["messages"][-1]
    assert len(llm.calls) == 3


def test_cut_off_again_and_again_is_incomplete(mgr):
    llm = _LLM([_tool(), _cut(), _cut(), _cut(), _text("Finished a.ts; b.ts remains.")])
    with pytest.raises(SA.SubAgentIncomplete) as e:
        _run(mgr, llm)
    assert "terpotong" in e.value.reason and "b.ts remains" in e.value.partial_result
    assert llm.calls[-1]["tools"] is None


def test_empty_report_is_asked_for_once(mgr):
    llm = _LLM([_tool(), _text(""), _text("Report: done, tests 5 passed.")])
    assert _run(mgr, llm).startswith("Report: done")
    assert "final message was empty" in llm.calls[-1]["messages"][-1]
    llm = _LLM([_tool(), _text(""), _text("")])
    with pytest.raises(SA.SubAgentIncomplete) as e:
        _run(mgr, llm)
    assert "tidak memberi laporan" in e.value.reason


def test_parent_settings_reach_the_sub_agent(mgr):
    llm = _LLM([_text("Report.")])
    _run(mgr, llm, {"max_tokens": 64000, "effort": "high"})
    assert llm.calls[0]["kw"] == {"max_tokens": 64000, "effort": "high"}
    llm = _LLM([_text("Report.")], supports_effort=False)
    _run(mgr, llm, {"max_tokens": 64000, "effort": "high"})
    assert llm.calls[0]["kw"] == {"max_tokens": 64000}
    assert "temperature" not in llm.calls[0]["kw"]


def test_prompt_asks_to_check_before_reporting(mgr):
    llm = _LLM([_text("Report.")])
    _run(mgr, llm)
    sysmsg = llm.calls[0]["messages"][0]
    assert "check the work" in sysmsg and "one file per tool call" in sysmsg
    assert "Do NOT research" not in sysmsg


def test_notice_names_failed_tools():
    assert SA.format_subagent_notice("completed", failed=2) == "✅ Sub-agent selesai (2 tool gagal)."
    assert SA.format_subagent_notice("completed") == "✅ Sub-agent selesai."


# ── the main agent after a sub-agent ──────────────────────────────────────

REPORT = ("\n\n--- EXECUTION REPORT (auto-generated, not editable by AI) ---\n"
          "Tool call rounds: 3/100\nTotal tool calls: 5\n"
          "  file_read: 4 calls (4 ok)\n  shell: 3 calls (1 ok, 2 failed)\n--- END REPORT ---")


def test_history_keeps_the_report_whole():
    full = "header\n\n" + "x" * 20000 + REPORT
    h = subagent_history_text(full)
    assert h.endswith("--- END REPORT ---") and "2 failed" in h
    assert "characters left out" in h and len(h) < 7000
    assert subagent_history_text("short" + REPORT) == "short" + REPORT
    assert subagent_failed_tools("narrative says 9 failed" + REPORT) == 2
    assert subagent_failed_tools("no report") == 0


def test_wake_text_is_english_and_asks_to_check():
    t = subagent_wake_text("0c92ba1d-aaaa", "completed")
    assert "not a message from the user" in t and "Check the work" in t and "0c92ba1d" in t


class _WConv:
    def __init__(self, sid=5):
        self.session_id = sid
        self.saved, self.asked = [], []

    async def save_message(self, role, content, metadata=None):
        self.saved.append((role, content, metadata))

    async def chat(self, text, message_metadata=None):
        self.asked.append((text, message_metadata))
        return "Checked: 3 files written, tests pass."


def _manager(conv):
    m = ConversationManager.__new__(ConversationManager)
    m._active = {"telegram:1": conv}
    m._delivery_callbacks = []
    m._wake_tasks = set()
    sent = []

    async def cb(message, sid, as_reply=False):
        sent.append((message, sid, as_reply))
    m._delivery_callbacks.append(cb)
    return m, sent


def _complete(m, status, result="Report." + REPORT):
    async def go():
        await m._on_subagent_complete("0c92ba1d-aaaa", status, result, 5, "")
        await asyncio.gather(*list(m._wake_tasks))
    asyncio.run(go())


def test_main_agent_wakes_and_replies():
    conv = _WConv()
    m, sent = _manager(conv)
    _complete(m, "completed")
    assert conv.saved[0][0] == "system" and "--- END REPORT ---" in conv.saved[0][1]
    assert sent[0] == ("✅ Sub-agent selesai (2 tool gagal).", 5, False)
    assert conv.asked and conv.asked[0][1]["subagent_wake"] is True
    assert sent[1] == ("Checked: 3 files written, tests pass.", 5, True)


def test_no_wake_when_cancelled_or_chain_full():
    conv = _WConv()
    m, sent = _manager(conv)
    _complete(m, "cancelled")
    assert conv.asked == []
    for _ in range(WAKE_CHAIN_MAX + 2):
        _complete(m, "completed")
    assert len(conv.asked) == WAKE_CHAIN_MAX


def test_plain_callback_still_works():
    conv = _WConv()
    m, _ = _manager(conv)
    plain = []

    async def cb(message, sid):
        plain.append(message)
    m._delivery_callbacks = [cb]
    _complete(m, "completed")
    assert plain == ["✅ Sub-agent selesai (2 tool gagal).", "Checked: 3 files written, tests pass."]
