"""Reply pause shared by every channel (Riyo, 24 Dec 2026).

Rules, exactly as decided (memory #63355), nothing added:
  1. A message comes in (marked read by the channel), then wait PAUSE_S.
  2. After PAUSE_S the answer is drafted.
  3. A new message or an edit cancels the draft and the wait starts again.
  4. One answer for all held messages.
Approved extras: a /command runs at once (the channel does not call
collect for it); in a group only messages that call Molt reach collect.

No typing detection: WhatsApp never delivered the other side's chat state
in the 24 Dec 2026 test, so every channel waits the same way.
"""
from __future__ import annotations

import asyncio
from typing import Dict, Hashable, List, Optional, Tuple

PAUSE_S = 5.0


def is_command(text: str) -> bool:
    return (text or "").lstrip().startswith("/")


class ReplyWait:
    """Per chat: messages held for the next answer and the draft in progress."""

    def __init__(self, pause_s: float = PAUSE_S) -> None:
        self.pause_s = pause_s
        self._held: Dict[Hashable, List[Tuple[Hashable, str]]] = {}
        self._gen: Dict[Hashable, int] = {}
        self._draft: Dict[Hashable, asyncio.Task] = {}

    async def collect(self, chat: Hashable, message_id: Hashable,
                      text: str) -> Optional[List[Tuple[Hashable, str]]]:
        """Hold one message (an edit replaces its earlier version), cancel the
        draft in progress, wait pause_s.

        Returns every held (message_id, text), oldest first, to the turn that
        answers; None to a turn a newer message or edit took over.
        """
        held = self._held.setdefault(chat, [])
        held[:] = [m for m in held if m[0] != message_id]
        held.append((message_id, text))
        gen = self._gen.get(chat, 0) + 1
        self._gen[chat] = gen
        self.cancel_draft(chat)
        await asyncio.sleep(self.pause_s)
        if self._gen.get(chat) != gen:
            return None
        self._draft[chat] = asyncio.current_task()
        return list(self._held.get(chat, []))

    def cancel_draft(self, chat: Hashable) -> bool:
        task = self._draft.pop(chat, None)
        if task is None or task.done() or task is asyncio.current_task():
            return False
        task.cancel()
        return True

    def answered(self, chat: Hashable, message_ids) -> None:
        """The answer went out: drop those messages, forget the draft."""
        ids = set(message_ids)
        held = [m for m in self._held.get(chat, []) if m[0] not in ids]
        if held:
            self._held[chat] = held
        else:
            self._held.pop(chat, None)
        try:
            me = asyncio.current_task()
        except RuntimeError:  # called outside a running loop
            me = None
        if me is None or self._draft.get(chat) is me:
            self._draft.pop(chat, None)


def join_texts(held: List[Tuple[Hashable, str]]) -> str:
    """One model input for several held messages, oldest first."""
    if len(held) == 1:
        return held[0][1]
    return "\n\n".join(t for _, t in held)
