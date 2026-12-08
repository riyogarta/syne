"""Per-chat registry of the turns a channel is running or has queued.

An edited message replaces its old version: the channel cancels the turn
still working on (or queued with) the old text and processes the new one.
Used by the WhatsApp and Discord channels; Telegram keeps its own
_active_tasks with the same shape.
"""
from __future__ import annotations

import asyncio
import contextvars
from collections import OrderedDict
from typing import Dict, Hashable, Optional


# Generation of the edit this task is handling (set by EditMarks.mark in the
# edit's own task, read by EditMarks.replaced in the same task).
_EDIT_GEN: contextvars.ContextVar = contextvars.ContextVar("edit_gen", default=0)


class EditMarks:
    """Edits of a message, numbered (review v1.23.38-77, v1.23.78-87).

    A turn registers only after its pre-work (members, media download, ...).
    An edit arriving before that cancels nothing, so every edit leaves a
    numbered mark: the original (non-edit) turn of that message stops when
    it reaches registration, and so does an edit turn when a newer edit of
    the same message came in meanwhile (two quick edits used to both get a
    reply). The oldest marks are dropped past _MAX.
    """

    _MAX = 512

    def __init__(self) -> None:
        self._marks: "OrderedDict[tuple, int]" = OrderedDict()
        self._orig_seen: set = set()

    def mark(self, chat: Hashable, message_id: Hashable) -> int:
        """Record one more edit of the message; call it in the edit's task."""
        key = (chat, message_id)
        gen = self._marks.get(key, 0) + 1
        self._marks[key] = gen
        self._orig_seen.discard(key)
        self._marks.move_to_end(key)
        while len(self._marks) > self._MAX:
            old, _ = self._marks.popitem(last=False)
            self._orig_seen.discard(old)
        _EDIT_GEN.set(gen)
        return gen

    def replaced(self, chat: Hashable, message_id: Hashable, edited: bool) -> bool:
        """True for a turn whose message was edited (again) meanwhile."""
        key = (chat, message_id)
        latest = self._marks.get(key, 0)
        if not edited:
            # the original stops once; its mark stays for the edits
            if latest > 0 and key not in self._orig_seen:
                self._orig_seen.add(key)
                return True
            return False
        return latest > _EDIT_GEN.get()


def edit_marker(message_id) -> str:
    """Line put in front of an edited message's text for the model."""
    return (
        f"[Edited message: this replaces the earlier version of message "
        f"{message_id}. Answer this version.]"
    )


class TurnTracker:
    """{chat: {message_id: task}} in arrival order."""

    def __init__(self) -> None:
        self._turns: Dict[Hashable, Dict[Hashable, asyncio.Task]] = {}

    def register(self, chat: Hashable, message_id: Hashable) -> Optional[asyncio.Task]:
        """Record the current task as the turn of message_id."""
        task = asyncio.current_task()
        if task is not None:
            self._turns.setdefault(chat, {})[message_id] = task
        return task

    def cancel(self, chat: Hashable, message_id: Hashable) -> bool:
        """Cancel the turn of message_id (running or queued). Other turns of
        the chat are left alone. False if there was nothing to cancel."""
        turns = self._turns.get(chat) or {}
        task = turns.get(message_id)
        if task is None or task.done() or task is asyncio.current_task():
            return False
        task.cancel()
        turns.pop(message_id, None)
        return True

    def drop(self, chat: Hashable, message_id: Hashable, task) -> None:
        """Forget a finished turn, unless a newer turn (an edit) took its slot."""
        turns = self._turns.get(chat)
        if not turns:
            return
        if turns.get(message_id) is task:
            turns.pop(message_id, None)
        if not turns:
            self._turns.pop(chat, None)

    def tasks(self, chat: Hashable) -> list:
        return list((self._turns.get(chat) or {}).values())
