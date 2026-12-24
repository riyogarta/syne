"""v1.24.77: Yes on memory_update keeps the fixed line and lets Molt finish."""
from pathlib import Path

from syne.conversation import (
    consent_approved_result, merge_scripted_continuation, SCRIPTED_NOTHING_LEFT,
)

SRC = (Path(__file__).resolve().parent.parent / "syne/conversation.py").read_text()
LINE = "✅ Memory updated: X"


def test_merge_adds_rest_after_line():
    out = merge_scripted_continuation(LINE, "Rangkuman dan langkah berikutnya.")
    assert out == LINE + "\n\nRangkuman dan langkah berikutnya."


def test_merge_nothing_left_sends_line_only():
    assert merge_scripted_continuation(LINE, SCRIPTED_NOTHING_LEFT) == LINE
    assert merge_scripted_continuation(LINE, "  no_reply \n") == LINE
    assert merge_scripted_continuation(LINE, "") == LINE
    assert merge_scripted_continuation(LINE, None) == LINE


def test_merge_keeps_consent_marker_of_next_step():
    nxt = "Konfirmasi? [[CONSENT_BUTTONS:hash=abc]]"
    out = merge_scripted_continuation(LINE, nxt)
    assert out.startswith(LINE) and out.endswith(nxt)


def test_note_with_sent_reply_tells_model_to_continue():
    out = consent_approved_result("h1", "Memory id 5 updated.", sent_reply=LINE)
    assert LINE in out
    assert "Continue only with what is still left" in out
    assert SCRIPTED_NOTHING_LEFT in out
    assert "Just report the result." not in out
    assert out.endswith("Memory id 5 updated.")
    assert "[[CONSENT_BUTTONS:hash=" not in out


def test_note_without_sent_reply_unchanged():
    out = consent_approved_result("h1", "done")
    assert "Do not report the result" in out
    assert "Continue at once" in out
    assert "Continue only" not in out


def test_bypass_no_longer_ends_turn_on_scripted_line():
    assert "no LLM turn" not in SRC
    assert "merge_scripted_continuation(_scripted, llm_response)" in SRC
    assert "sent_reply=_scripted" in SRC
