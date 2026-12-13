"""v1.24.16: fixed reaction replies, no agent turn (Riyo, 13 Dec 2026)."""
from pathlib import Path

import pytest

from syne.communication.reaction_reply import (
    NEGATIVE_REPLY, POSITIVE_REPLY, reaction_reply,
)

ROOT = Path(__file__).resolve().parents[1]
PRAY = "\U0001F64F"
THINK = "\U0001F914"


def test_reply_emojis():
    assert POSITIVE_REPLY == PRAY
    assert NEGATIVE_REPLY == THINK


@pytest.mark.parametrize("emojis", [
    ["\U0001F44D"], ["\u2764\ufe0f"], ["\u2764"], ["\u2705"],
    ["\U0001F64F", "\U0001F525"], ["\u2764\ufe0f\u200d\U0001F525"],
    ["\u2764\u200d\U0001F525"], [" \U0001F44D "],
])
def test_positive(emojis):
    assert reaction_reply(emojis) == PRAY


@pytest.mark.parametrize("emojis", [
    ["\U0001F44E"], ["\U0001F615"], ["\u274C"], ["\U0001F621"],
    ["\U0001F44E", "\U0001F494"],
])
def test_negative(emojis):
    assert reaction_reply(emojis) == THINK


@pytest.mark.parametrize("emojis", [
    [], None, [""],
    ["\U0001F914"],                   # thinking face: agent decides
    ["\u2753"],                       # question mark: agent decides
    ["\U0001F44D", "\U0001F44E"],    # mixed: agent decides
])
def test_agent_handles(emojis):
    assert reaction_reply(emojis) is None


def test_conversation_no_longer_short_circuits():
    text = (ROOT / "syne/conversation.py").read_text(encoding="utf-8")
    assert "is_positive_reaction" not in text
    assert "_POSITIVE_REACTIONS" not in text


@pytest.mark.parametrize("rel", [
    "syne/communication/telegram.py",
    "syne/communication/whatsapp.py",
    "syne/communication/discord.py",
])
def test_channels_use_reaction_reply(rel):
    assert "reaction_reply(" in (ROOT / rel).read_text(encoding="utf-8")


def test_prompt_lines():
    text = (ROOT / "syne/boot.py").read_text(encoding="utf-8")
    assert "Silent acknowledgment" not in text
    assert "Ask what's wrong" not in text
    assert "Offer to clarify" in text
