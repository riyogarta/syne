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

Review fixes (v1.25.26, Riyo, 28 Dec 2026):
  - The channel keys the pause per chat AND sender, so two people in a group
    are never joined into one turn under the last sender's access.
  - A draft that has started running tools or sending (commit) is not
    cancelled: a newer message waits for its own turn and is answered
    without the messages that draft is already answering.
  - drop() forgets the held messages (/cancel), so a cancelled request does
    not come back with the next message.
  - Each held message keeps its media (extra); media() merges them, so an
    earlier photo or file in the pause is not lost.
"""
from __future__ import annotations

import asyncio
import itertools
from contextvars import ContextVar
from typing import Any, Callable, Dict, Hashable, List, Optional, Set, Tuple, Union

PAUSE_S = 5.0

_SEQ = itertools.count(1)

# (ReplyWait, chat key, draft task) of the turn running in this task, so code
# that does not know the channel (the tool loop) can commit the draft.
_CURRENT: ContextVar[Optional[tuple]] = ContextVar("reply_wait_current", default=None)


# A bare consent answer runs at once like a /command (review 28 Dec 2026):
# joined with another held message, the "ya" was no longer the last line and
# the deterministic Yes path missed it.
CONSENT_REPLIES = ("ya", "yes")


def is_command(text: str) -> bool:
    """True for what skips the pause: a /command or a bare "ya" / "yes"."""
    t = (text or "").strip()
    return t.startswith("/") or t.lower().rstrip(".!") in CONSENT_REPLIES


def commit_current() -> None:
    """The turn running in this task starts doing things (tools, sending):
    a newer message no longer cancels it. No-op outside a held turn."""
    cur = _CURRENT.get()
    if cur is None:
        return
    wait, chat, task = cur
    wait.commit(chat, task)


class ReplyWait:
    """Per chat key: messages held for the next answer and the drafts."""

    def __init__(self, pause_s: float = PAUSE_S) -> None:
        self.pause_s = pause_s
        self._held: Dict[Hashable, List[Tuple[Hashable, str]]] = {}
        self._extra: Dict[Hashable, Dict[Hashable, dict]] = {}
        self._newest: Dict[Hashable, int] = {}
        self._draft: Dict[Hashable, asyncio.Task] = {}
        self._owned: Dict[asyncio.Task, Set[Hashable]] = {}
        self._committed: Dict[Hashable, Set[asyncio.Task]] = {}

    async def collect(self, chat: Hashable, message_id: Hashable, text: str,
                      extra: Optional[dict] = None) -> Optional[List[Tuple[Hashable, str]]]:
        """Hold one message (an edit replaces its earlier version), cancel the
        draft in progress unless it is committed, wait pause_s.

        Returns the held (message_id, text), oldest first, that no committed
        draft is answering, to the turn that answers; None to a turn a newer
        message, an edit or drop() took over.
        """
        held = self._held.setdefault(chat, [])
        held[:] = [m for m in held if m[0] != message_id]
        held.append((message_id, text))
        if extra:
            self._extra.setdefault(chat, {})[message_id] = extra
        else:
            self._extra.get(chat, {}).pop(message_id, None)
        seq = next(_SEQ)
        self._newest[chat] = seq
        self.cancel_draft(chat)
        await asyncio.sleep(self.pause_s)
        if self._newest.get(chat) != seq:
            return None
        self._newest.pop(chat, None)
        busy: Set[Hashable] = set()
        for t in list(self._committed.get(chat, ())):
            if t.done():
                self._release(chat, t)
            else:
                busy |= self._owned.get(t, set())
        mine = [m for m in self._held.get(chat, []) if m[0] not in busy]
        if not mine:
            return None
        task = asyncio.current_task()
        self._draft[chat] = task
        self._owned[task] = {m[0] for m in mine}
        _CURRENT.set((self, chat, task))
        return mine

    def media(self, chat: Hashable, held: List[Tuple[Hashable, str]]) -> dict:
        """The media of the held messages as one metadata dict: every image
        (image / images, in order), the newest document, every temp upload
        path; any other key from the newest message that has it."""
        images: list = []
        out: dict = {}
        paths: list = []
        extras = self._extra.get(chat, {})
        for mid, _t in held:
            e = extras.get(mid) or {}
            if isinstance(e.get("images"), list):
                images.extend(x for x in e["images"] if x)
            elif e.get("image"):
                images.append(e["image"])
            for p in e.get("_temp_upload_paths") or []:
                if p not in paths:
                    paths.append(p)
            for k, v in e.items():
                if k not in ("image", "images", "_temp_upload_paths") and v is not None:
                    out[k] = v
        if len(images) == 1:
            out["image"] = images[0]
        elif images:
            out["images"] = images
        if paths:
            out["_temp_upload_paths"] = paths
        return out

    def commit(self, chat: Hashable, task: Optional[asyncio.Task] = None) -> None:
        task = task or asyncio.current_task()
        if task is None or task not in self._owned:
            return
        if self._draft.get(chat) is task:
            self._draft.pop(chat, None)
        self._committed.setdefault(chat, set()).add(task)

    def cancel_draft(self, chat: Hashable) -> bool:
        task = self._draft.pop(chat, None)
        if task is None or task.done() or task is asyncio.current_task():
            return False
        task.cancel()
        return True

    def answered(self, chat: Hashable, message_ids, task: Optional[asyncio.Task] = None) -> None:
        """The answer went out (or failed): drop those messages, forget the draft."""
        ids = set(message_ids)
        held = [m for m in self._held.get(chat, []) if m[0] not in ids]
        if held:
            self._held[chat] = held
        else:
            self._held.pop(chat, None)
        ex = self._extra.get(chat)
        if ex:
            for i in ids:
                ex.pop(i, None)
            if not ex:
                self._extra.pop(chat, None)
        try:
            me = task or asyncio.current_task()
        except RuntimeError:  # called outside a running loop
            me = None
        if me is None:
            self._draft.pop(chat, None)
        else:
            self._release(chat, me)

    def finish(self, chat: Hashable, held, task: Optional[asyncio.Task]) -> None:
        """End of a held turn, from the channel's finally: answered, unless a
        newer message or an edit took it over (its messages stay held for
        the turn that answers them)."""
        if held is None:
            return
        if task is not None and task.cancelling():
            self._release(chat, task)
            return
        self.answered(chat, [m for m, _ in held], task)

    def drop(self, match: Union[Hashable, Callable[[Hashable], bool]]) -> int:
        """Forget every held message of the matching chat keys (/cancel): a
        turn still in its pause ends without answering, a draft is
        cancelled. Returns how many messages were dropped."""
        keys = set(self._held) | set(self._draft) | set(self._newest)
        if callable(match):
            keys = {k for k in keys if match(k)}
        else:
            keys = {match} & keys
        n = 0
        for k in keys:
            n += len(self._held.pop(k, []))
            self._extra.pop(k, None)
            self._newest.pop(k, None)
            self.cancel_draft(k)
        return n

    def _release(self, chat: Hashable, task: asyncio.Task) -> None:
        if self._draft.get(chat) is task:
            self._draft.pop(chat, None)
        self._owned.pop(task, None)
        c = self._committed.get(chat)
        if c is not None:
            c.discard(task)
            if not c:
                self._committed.pop(chat, None)


def join_texts(held: List[Tuple[Hashable, str]]) -> str:
    """One model input for several held messages, oldest first."""
    if len(held) == 1:
        return held[0][1]
    return "\n\n".join(t for _, t in held)
