"""Fixed replies to reactions on Syne's messages (v1.24.16, Riyo 13 Dec 2026).

A positive reaction is answered with a folded-hands reaction, a negative one
with a thinking-face reaction, on the same message. No agent turn, no LLM
call, nothing stored. Anything else (neutral, unknown, or a mix of positive
and negative) still goes to the agent as before. U+FE0F is dropped on both
sides, so a heart with or without the variation selector matches.
"""
from typing import Iterable, Optional

POSITIVE_REPLY = "\U0001F64F"   # folded hands
NEGATIVE_REPLY = "\U0001F914"   # thinking face


def _norm(emoji) -> str:
    return str(emoji or "").replace("\ufe0f", "").strip()


POSITIVE = frozenset(_norm(e) for e in (
    "\U0001F44D", "\u2764\ufe0f", "\u2705", "\U0001F44C", "\U0001F64F",
    "\U0001F525", "\U0001F44F", "\U0001F4AF", "\U0001F970", "\U0001F60D",
    "\U0001F601", "\U0001F929", "\U0001F389", "\U0001FAE1", "\U0001F91D",
    "\u2764\ufe0f\u200d\U0001F525",
))

NEGATIVE = frozenset(_norm(e) for e in (
    "\U0001F44E",  # thumbs down
    "\U0001F615",  # confused
    "\u274C",      # cross mark
    "\U0001F622",  # crying
    "\U0001F62D",  # loudly crying
    "\U0001F621",  # pouting
    "\U0001F620",  # angry
    "\U0001F494",  # broken heart
    "\U0001F92E",  # vomiting
    "\U0001F4A9",  # pile of poo
    "\U0001F595",  # middle finger
    "\U0001F928",  # raised eyebrow
    "\U0001F610",  # neutral face
    "\U0001F644",  # rolling eyes
    "\U0001F612",  # unamused
    "\U0001F61E",  # disappointed
))


def reaction_reply(emojis: Optional[Iterable]) -> Optional[str]:
    """The emoji to react back with, or None to let the agent handle it."""
    cleaned = [e for e in (_norm(x) for x in (emojis or [])) if e]
    if not cleaned:
        return None
    if all(e in POSITIVE for e in cleaned):
        return POSITIVE_REPLY
    if all(e in NEGATIVE for e in cleaned):
        return NEGATIVE_REPLY
    return None
