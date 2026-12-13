"""v1.24.15: positive reactions end the turn in code, no LLM call (Riyo, 13 Dec 2026)."""
from pathlib import Path

import pytest

from syne.conversation import ConversationManager, is_positive_reaction

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("emojis", [
    ["\U0001F44D"],
    ["\u2764\ufe0f"],
    ["\u2764"],                       # heart without the variation selector
    ["\u2705"],
    ["\U0001F64F", "\U0001F525"],
    ["\u2764\ufe0f\u200d\U0001F525"],
    ["\u2764\u200d\U0001F525"],
    [" \U0001F44D "],
])
def test_positive(emojis):
    assert is_positive_reaction(emojis)


@pytest.mark.parametrize("emojis", [
    [],
    None,
    [""],
    ["\U0001F44E"],                   # thumbs down
    ["\U0001F914"],                   # thinking face
    ["\U0001F615"],                   # confused face
    ["\u274C"],                       # cross mark
    ["\U0001F44D", "\U0001F44E"],    # mixed: let the model decide
])
def test_not_positive(emojis):
    assert not is_positive_reaction(emojis)


async def test_positive_reaction_short_circuits_before_session():
    mgr = ConversationManager.__new__(ConversationManager)

    async def boom(*a, **kw):
        raise AssertionError("no session or LLM call for a positive reaction")

    mgr.get_or_create_session = boom
    out = await mgr._handle_message_inner(
        "telegram", "1", {"id": 1}, "[Reaction: \U0001F44D ...]",
        {"is_reaction": True, "reaction_emojis": ["\U0001F44D"]},
    )
    assert out == "NO_REPLY"


async def test_negative_reaction_reaches_the_session():
    mgr = ConversationManager.__new__(ConversationManager)
    reached = []

    async def stop(*a, **kw):
        reached.append(True)
        raise RuntimeError("stop")

    mgr.get_or_create_session = stop
    with pytest.raises(RuntimeError):
        await mgr._handle_message_inner(
            "telegram", "1", {"id": 1}, "[Reaction: \U0001F44E ...]",
            {"is_reaction": True, "reaction_emojis": ["\U0001F44E"]},
        )
    assert reached


def test_prompt_line_removed():
    text = (ROOT / "syne/boot.py").read_text(encoding="utf-8")
    assert "Silent acknowledgment" not in text
    assert "Ask what's wrong" in text
