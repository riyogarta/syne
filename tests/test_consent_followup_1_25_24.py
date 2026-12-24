"""After Yes a bare report does not end the work (Riyo, 24 Dec 2026)."""
import asyncio
from pathlib import Path

from syne.conversation import (
    Conversation, consent_approved_result, consent_reply_stalled,
    CONSENT_ALL_DONE, CONSENT_FOLLOWUP_NOTE, SCRIPTED_NOTHING_LEFT,
)
from syne.llm.provider import ChatResponse

SRC = (Path(__file__).resolve().parent.parent / "syne/conversation.py").read_text()


def test_bare_report_is_stalled():
    assert consent_reply_stalled("Sudah diperbarui.")
    assert consent_reply_stalled("Done.")


def test_not_stalled():
    assert not consent_reply_stalled("")
    assert not consent_reply_stalled(SCRIPTED_NOTHING_LEFT)
    assert not consent_reply_stalled(CONSENT_ALL_DONE)
    assert not consent_reply_stalled("Lanjut ke langkah 2?")
    assert not consent_reply_stalled("x [[CONSENT_BUTTONS:hash=abc]]")
    assert not consent_reply_stalled("a" * 400)


def test_note_after_yes_says_continue():
    out = consent_approved_result("h", "done")
    assert "Just report the result." not in out
    assert "Do not report the result" in out
    assert "Continue at once" in out


def test_wired_into_turn():
    assert "self._consent_followup_pending = True" in SRC
    assert "consent_reply_stalled(response.content)" in SRC


class _Conv:
    _pending_consent_hash = ""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    async def _llm_call(self, phase, messages, **kw):
        self.seen.append(messages[-1].content)
        return self.replies.pop(0)

    async def _handle_tool_calls(self, resp, ctx, access, schemas):
        return ChatResponse(content="Langkah 1 selesai, commit v9.", model="m")


def _run(conv, first):
    return asyncio.run(Conversation._consent_followup.__wrapped__(
        conv, first, [], [], "owner", {}))


def test_followup_does_the_rest():
    first = ChatResponse(content="Sudah diperbarui.", model="m")
    conv = _Conv([ChatResponse(content="", model="m",
                               tool_calls=[{"name": "shell", "id": "1", "arguments": {}}])])
    out = _run(conv, first)
    assert out.content == "Langkah 1 selesai, commit v9."
    assert CONSENT_FOLLOWUP_NOTE in conv.seen[0]


def test_followup_all_done_keeps_first_reply():
    first = ChatResponse(content="Sudah diperbarui.", model="m")
    conv = _Conv([ChatResponse(content=CONSENT_ALL_DONE, model="m")])
    assert _run(conv, first) is first
