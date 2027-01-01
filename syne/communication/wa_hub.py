"""WhatsApp hub: one neonize client per paired number (v1.24.79, Riyo 17 Dec 2026).

Every number in wa_numbers runs its own WhatsAppChannel. The hub is what
the channel registry holds under "whatsapp": it routes outbound sends to the
right number and makes sure one inbound message is answered once, even when
several Syne numbers sit in the same group.

Device selection (verified in neonize goneonize/main.go, Neonize()):
  * JID given          -> container.GetDevice(jid): that exact session
  * new_device != 0    -> container.NewDevice(): blank device, fresh QR
  * neither            -> container.GetFirstDevice(): the old single-number path
Each number is resumed by its device JID (wa_numbers.device_jid), so two
clients can never pick up the same session. GetFirstDevice is used only when
wa_numbers is still empty (fresh install), and the number it pairs becomes
the owner's primary.

Inbound: every number answers anyone who writes the trigger word, like
the owner's number; in a group the Syne number that wrote last answers
(see admit()).

Session ids: a DM on a number other than the default one (the owner's
primary) is kept under "<jid>~<own number>", so two family members talking
to the same friend never share one conversation. Outbound sends understand
that suffix and go out from that number. Group sessions keep the bare JID.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from typing import Any, Optional

from . import wa_numbers as wn
from .registry import CHANNEL_WHATSAPP, register_channel, unregister_channel
from .whatsapp import WhatsAppChannel, _default_store, _with_sslmode

logger = logging.getLogger("syne.whatsapp.hub")

_CLAIMS_MAX = 2000
PAIR_TIMEOUT_S = 180.0  # a /wapair QR or code not used in time is dropped

_HUB = None


def get_hub():
    """The running hub, also while no number is connected (registry then
    holds nothing). None when WhatsApp is disabled."""
    return _HUB


def split_session_chat(chat_id: str) -> tuple:
    """'628x@s.whatsapp.net~62811' -> ('628x@s.whatsapp.net', '62811')."""
    raw, _, suffix = str(chat_id or "").strip().partition("~")
    return raw, suffix


class WhatsAppHub:
    """Runs and routes every WhatsApp number."""

    # v1.25.14: how long a backup number waits for the sender's own number
    handoff_wait_s = 5.0

    def __init__(self, agent: Any, store: Optional[str] = None):
        global _HUB
        _HUB = self
        self.agent = agent
        self.store = _with_sslmode(store or _default_store(agent))
        self._channels: dict = {}      # own phone -> WhatsAppChannel
        self._pending: set = set()     # channels still pairing
        self._claims: OrderedDict = OrderedDict()
        # group jid -> phone of the Syne number that wrote there last
        self._last_speaker: dict = {}
        # group jid -> id() of channels that have seen a message there
        self._group_seen: dict = {}
        # v1.25.14: "<group>|<msg id>" -> backup channel / channel handling it
        self._handoffs: OrderedDict = OrderedDict()
        self._handled: OrderedDict = OrderedDict()
        self._members_lock = asyncio.Lock()
        self._owner_user_id: Optional[int] = None
        self._sweeper: Optional[asyncio.Task] = None
        self._registered = False
        self._callbacks = False
        self._bg: set = set()

    # ── Delegation ───────────────────────────────────────────

    def __getattr__(self, name: str):
        # Anything the hub does not define (client, _load_members, ...) is the
        # default channel's, so existing callers of the registry keep working.
        if name.startswith("__"):
            raise AttributeError(name)
        chans = self.__dict__.get("_channels")
        if chans is None:
            raise AttributeError(name)
        ch = self.default()
        if ch is None:
            raise AttributeError(name)
        return getattr(ch, name)

    # ── Lookup ───────────────────────────────────────────────

    def channels(self) -> list:
        return list(self._channels.values())

    def default(self) -> Optional[WhatsAppChannel]:
        chans = list(self._channels.values())
        owner = self._owner_user_id
        for ch in chans:
            n = ch.number or {}
            if owner is not None and n.get("user_id") == owner and n.get("is_primary"):
                return ch
        for ch in chans:
            if owner is not None and (ch.number or {}).get("user_id") == owner:
                return ch
        if chans:
            return chans[0]
        return next(iter(self._pending), None)

    def is_default(self, ch: Any) -> bool:
        return ch is self.default()

    def is_owner_primary(self, ch: Any) -> bool:
        """Is this the owner's primary number? Decided by the number itself,
        not by which channel happens to be default now: when the owner's
        number is down, another number must not take over the owner's
        bare-JID sessions (review of v1.24.79). Owner unknown (lookup
        failed): only a lone channel counts, as before the hub."""
        n = getattr(ch, "number", None) or {}
        owner = self._owner_user_id
        if owner is None:
            return self.is_default(ch)
        return n.get("user_id") == owner and bool(n.get("is_primary"))

    @staticmethod
    def is_online(ch: Any) -> bool:
        """Is this channel's WhatsApp session up? A number started at boot
        that never connected (or dropped) stays in _channels but can neither
        see nor answer anything (v1.25.13: Yuli's number on 23 Dec 2026 took
        her group turns and nobody answered). Objects without the flag
        count as up."""
        return ch is not None and bool(getattr(ch, "_online", True))

    def owner_primary(self) -> Optional[WhatsAppChannel]:
        for ch in self._channels.values():
            if self.is_owner_primary(ch):
                return ch
        return None

    def channel_for_phone(self, phone: str) -> Optional[WhatsAppChannel]:
        return self._channels.get(wn.normalize_phone(phone)) if phone else None

    def channel_for_number(self, number_id: int) -> Optional[WhatsAppChannel]:
        for ch in self._channels.values():
            if (ch.number or {}).get("id") == number_id:
                return ch
        return None

    def route(self, chat_id: str) -> tuple:
        """(channel, raw jid) a send to this session id goes out from.

        * "<jid>~<number>": that number;
        * a group: the Syne number that wrote there last, else one that has
          seen the group (the owner's primary first), else the owner's;
        * a DM without suffix: it is a session of the owner's primary
          number, so only that number sends it (None while it is down;
          another number would write as the owner to a chat it never had).
        """
        raw, suffix = split_session_chat(chat_id)
        if suffix:
            return self._channels.get(suffix), raw
        if raw.endswith("@g.us"):
            pn = self._last_speaker.get(raw)
            if pn and self.is_online(self._channels.get(pn)):
                return self._channels[pn], raw
            seen = self._group_seen.get(raw, ())
            prim = self.owner_primary()
            if self.is_online(prim) and id(prim) in seen:
                return prim, raw
            for c in self._channels.values():
                if id(c) in seen and self.is_online(c):
                    return c, raw
            return prim or self.default(), raw
        if self._owner_user_id is None:
            return self.default(), raw
        return self.owner_primary(), raw

    # ── Inbound arbitration ──────────────────────────────────

    def admit(self, ch: Any, chat_jid: str, msg_id: str, sender_pn: str,
              from_me: bool, is_group: bool = False, quoted_id: str = "") -> bool:
        """Should this channel handle this inbound event? (v1.24.82, Riyo 17 Dec 2026)

        Every Syne number behaves like the owner's: anyone can call Molt in
        its chats. Exactly one number answers:
          * written by a Syne number (its user, or a Molt reply): that number;
          * group, a reply to a Molt message: the number that sent it;
          * group: the Syne number that wrote there last ("Riyo, Budi, Yuli,
            Rahmat: molt ..." -> Yuli's number answers);
          * group, nobody known yet: the owner's primary when it is in the
            group, else whichever number saw the message first;
          * DM: whichever number saw it first (a DM lives on one number).
        In a group a Syne number that is down (paired, not connected) is
        skipped by every rule above, the next one picks (v1.25.13).
        """
        sender_ch = self._channels.get(sender_pn) if sender_pn else None
        if is_group:
            seen = self._group_seen.setdefault(chat_jid, set())
            seen.add(id(ch))
            if sender_ch is not None:
                self._last_speaker[chat_jid] = sender_pn
        if sender_ch is not None and (not is_group or self.is_online(sender_ch)):
            return sender_ch is ch
        key = f"{chat_jid}|{msg_id}" if msg_id else ""
        holder = self._claims.get(key) if key else None
        if holder is not None:
            # already decided for this message (by the channel that saw it
            # first): the rest stay quiet, also when the group target changed
            # in between (default seen only now, review of v1.24.82)
            return holder is ch
        winner = ch
        if is_group:
            target = self._group_target(chat_jid, quoted_id)
            if target is not None:
                winner = target
        if key:
            self._claims[key] = winner
            while len(self._claims) > _CLAIMS_MAX:
                self._claims.popitem(last=False)
        return winner is ch

    def _group_target(self, chat_jid: str, quoted_id: str = "") -> Optional[Any]:
        if quoted_id:
            for c in self._channels.values():
                if self.is_online(c) and quoted_id in (getattr(c, "_sent_ids", None) or ()):
                    return c
        pn = self._last_speaker.get(chat_jid)
        if pn and self.is_online(self._channels.get(pn)):
            return self._channels[pn]
        d = self.default()
        if self.is_online(d) and id(d) in self._group_seen.get(chat_jid, ()):
            return d
        return None

    # ── Backup for undelivered own messages (v1.25.14) ──────
    #
    # admit() gives a group message written by a Syne number to that number.
    # WhatsApp does not always deliver a message to the sender's own linked
    # device, and then nobody answered (Yuli's "halo molt" in YBA, 23 Dec
    # 2026 12:15 WIB). The first other number holding the message becomes
    # the backup and answers when the sender's number has not handled it
    # within handoff_wait_s.

    def is_own_send(self, msg_id: str) -> bool:
        """Did any Syne number send this message? (v1.25.17)"""
        if not msg_id:
            return False
        return any(msg_id in (getattr(c, "_sent_ids", None) or ())
                   for c in self._channels.values())

    def handoff(self, ch: Any, chat_jid: str, msg_id: str, sender_pn: str) -> bool:
        """Is ch the backup for this group message of another Syne number?"""
        sender_ch = self._channels.get(sender_pn) if sender_pn else None
        if not msg_id or sender_ch is None or sender_ch is ch or not self.is_online(sender_ch):
            return False
        # v1.25.17: a Molt reply sent by that number is never a message to
        # answer; backing it up made Syne answer itself in a loop
        # (Soeriodinotos Fam, 23 Dec 2026 15:14-15:18 WIB).
        if self.is_own_send(msg_id):
            return False
        key = f"{chat_jid}|{msg_id}"
        if key in self._handled:
            return False
        holder = self._handoffs.setdefault(key, ch)
        self._trim(self._handoffs)
        return holder is ch

    def mark_handled(self, ch: Any, chat_jid: str, msg_id: str) -> bool:
        """ch is handling this group message. False when another number
        already is (a backup took over): ch drops it."""
        if not msg_id:
            return True
        key = f"{chat_jid}|{msg_id}"
        holder = self._handled.setdefault(key, ch)
        self._trim(self._handled)
        return holder is ch

    def take_handoff(self, ch: Any, chat_jid: str, msg_id: str) -> bool:
        """After the wait: True when ch is still the backup and no number
        handled the message; ch then owns it."""
        key = f"{chat_jid}|{msg_id}"
        if self._handoffs.get(key) is not ch:
            return False
        del self._handoffs[key]
        return self.mark_handled(ch, chat_jid, msg_id)

    @staticmethod
    def _trim(d: OrderedDict) -> None:
        while len(d) > _CLAIMS_MAX:
            d.popitem(last=False)

    # ── Lifecycle ────────────────────────────────────────────

    async def _load_owner(self) -> Optional[dict]:
        from ..db.connection import get_connection
        async with get_connection() as conn:
            row = await conn.fetchrow(
                "SELECT id, name, display_name, platform, platform_id, access_level FROM users "
                "WHERE platform = 'telegram' AND access_level = 'owner' ORDER BY id LIMIT 1"
            )
        return dict(row) if row else None

    async def _device_for(self, n: dict) -> Optional[str]:
        """The whatsmeow_device row of this number, or None when the session is gone."""
        from ..db.connection import get_connection
        dj = n.get("device_jid") or ""
        try:
            async with get_connection() as conn:
                found = None
                if dj:
                    found = await conn.fetchval("SELECT jid FROM whatsmeow_device WHERE jid = $1", dj)
                if not found:
                    found = await conn.fetchval(
                        "SELECT jid FROM whatsmeow_device WHERE jid LIKE $1 ORDER BY jid LIMIT 1",
                        f"{n['phone']}:%",
                    )
        except Exception as e:
            logger.warning("[whatsapp] device lookup failed for %s: %s", n.get("phone"), e)
            return None
        if found and found != dj:
            await wn.set_device(n["id"], found)
        return found

    async def start(self) -> None:
        owner = None
        try:
            owner = await self._load_owner()
        except Exception as e:
            logger.warning("[whatsapp] owner lookup failed: %s", e)
        self._owner_user_id = (owner or {}).get("id")

        try:
            numbers = await wn.list_active()
        except Exception as e:
            logger.error("[whatsapp] wa_numbers unavailable: %s: %s", type(e).__name__, e)
            numbers = []

        if not numbers:
            # Fresh install: the old single-number path. Whatever it pairs (or
            # already holds) becomes the owner's primary number on connect.
            ch = WhatsAppChannel(self.agent, self.store, hub=self, pair_user=owner)
            self._pending.add(ch)
            await ch.start()
            return

        for n in numbers:
            dj = await self._device_for(n)
            if not dj:
                logger.error("[whatsapp] no whatsmeow session for %s, skipped", n["phone"])
                await wn.set_status(n["id"], "disabled")
                tmp = WhatsAppChannel(self.agent, self.store, hub=self, number=n)
                await tmp._notify_user(
                    f"⚠️ No WhatsApp session for {n['phone']} on the server, this number is "
                    "now inactive. Pair it again with /wapair."
                )
                continue
            n = {**n, "device_jid": dj}
            ch = WhatsAppChannel(self.agent, self.store, hub=self, number=n)
            self._channels[n["phone"]] = ch
            try:
                await ch.start()
            except Exception as e:
                logger.error("[whatsapp] %s failed to start: %s: %s",
                             n["phone"], type(e).__name__, e, exc_info=True)

    async def stop(self) -> None:
        unregister_channel(CHANNEL_WHATSAPP)
        self._registered = False
        if self._sweeper is not None:
            self._sweeper.cancel()
            self._sweeper = None
        convs = getattr(self.agent, "conversations", None)
        if self._callbacks and convs is not None:
            convs.remove_delivery_callback(self._deliver_subagent_result)
            convs.remove_status_callback(self._send_status_message)
            self._callbacks = False
        for ch in list(self._channels.values()) + list(self._pending):
            try:
                await ch.stop()
            except Exception as e:
                logger.debug("[whatsapp] stop failed: %s", e)

    async def refresh_numbers(self) -> None:
        """Reload is_primary / labels after /wapair changes them."""
        try:
            rows = {n["phone"]: n for n in await wn.list_active()}
        except Exception as e:
            logger.debug("[whatsapp] refresh failed: %s", e)
            return
        for pn, ch in self._channels.items():
            if pn in rows:
                ch.number = {**(ch.number or {}), **rows[pn]}

    # ── Events from channels ─────────────────────────────────

    async def on_channel_up(self, ch: Any, me: Any) -> None:
        if ch.number is None and not await self._adopt(ch, me):
            return
        if not self._registered:
            register_channel(CHANNEL_WHATSAPP, self)
            self._registered = True
        if self._sweeper is None:
            from . import wa_proxy
            self._sweeper = asyncio.create_task(wa_proxy.sweeper_loop(self))
        convs = getattr(self.agent, "conversations", None)
        if not self._callbacks and convs is not None:
            convs.add_delivery_callback(self._deliver_subagent_result)
            convs.add_status_callback(self._send_status_message)
            self._callbacks = True

    async def _adopt(self, ch: Any, me: Any) -> bool:
        """A just-paired device: record it as its owner's number."""
        pn = ch._own_pn
        user = ch.pair_user or {}
        if not pn or not user.get("id"):
            logger.error("[whatsapp] paired device without number or owner, ignored")
            return False
        jid = getattr(me, "JID", None)
        dev = int(getattr(jid, "Device", 0) or 0)
        server = str(getattr(jid, "Server", "") or "") or "s.whatsapp.net"
        device_jid = f"{pn}:{dev}@{server}" if dev else f"{pn}@{server}"

        existing = self._channels.get(pn)
        if existing is not None and existing is not ch:
            await ch._notify_user(f"⚠️ {pn} is already connected to Syne. The new device was unlinked.")
            self._spawn(self._drop(ch, logout=True))
            return False
        try:
            row = await wn.add(user["id"], pn, device_jid)
        except ValueError:
            await ch._notify_user(f"⚠️ {pn} is already registered to another user. "
                                  "The new device was unlinked.")
            self._spawn(self._drop(ch, logout=True))
            return False
        ch.number = {
            **row,
            "user_name": user.get("name"),
            "user_display_name": user.get("display_name"),
            "user_platform": user.get("platform"),
            "user_platform_id": user.get("platform_id"),
            "user_access_level": user.get("access_level"),
        }
        self._pending.discard(ch)
        self._channels[pn] = ch
        ch._qr_msg_id = None
        await ch._notify_user(
            f"✅ WhatsApp {pn} connected" + (" as your primary number." if row.get("is_primary") else ".")
        )
        return True

    async def on_channel_down(self, ch: Any, logged_out: bool = False) -> None:
        pn = ch._own_pn or (ch.number or {}).get("phone") or ""
        if self._channels.get(pn) is ch:
            del self._channels[pn]
        self._pending.discard(ch)
        if logged_out and ch.number:
            try:
                await wn.set_status(ch.number["id"], "disabled")
            except Exception as e:
                logger.debug("[whatsapp] disable %s failed: %s", pn, e)
            await ch._notify_user(
                f"⚠️ WhatsApp session {pn} ended (linked device removed or expired). "
                "Pair it again with /wapair."
            )
        if not self._channels and self._registered:
            unregister_channel(CHANNEL_WHATSAPP)
            self._registered = False

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def _drop(self, ch: Any, logout: bool = False) -> None:
        if logout and ch.client is not None:
            try:
                await ch.client.logout()
            except Exception as e:
                logger.debug("[whatsapp] logout failed: %s", e)
        try:
            await ch.stop()
        except Exception as e:
            logger.debug("[whatsapp] stop failed: %s", e)
        self._pending.discard(ch)
        for pn, c in list(self._channels.items()):
            if c is ch:
                del self._channels[pn]

    # ── Pairing (used by /wapair) ────────────────────────────

    def pending_for(self, user_id: int) -> bool:
        return any((c.pair_user or {}).get("id") == user_id for c in self._pending)

    async def start_pairing(self, user: dict, code_mode: bool = False) -> WhatsAppChannel:
        """Start a blank device for this user. The QR goes to their Telegram
        (code_mode: no QR, the caller asks for a pairing code instead)."""
        ch = WhatsAppChannel(self.agent, self.store, hub=self, new_device=True, pair_user=user)
        ch.pair_code_mode = code_mode
        self._pending.add(ch)
        await ch.start()
        self._spawn(self._pair_timeout(ch))
        return ch

    async def _pair_timeout(self, ch: Any) -> None:
        await asyncio.sleep(PAIR_TIMEOUT_S)
        if ch in self._pending:
            await self._drop(ch)
            await ch._notify_user("⌛ WhatsApp pairing cancelled: the QR was not scanned or the code "
                                  "not entered within 3 minutes. Try again with /wapair.")

    async def request_code(self, ch: Any, phone: str, wait_s: float = 20.0) -> tuple:
        """(code, '') or ('', error). The fresh socket needs a moment before
        whatsmeow accepts PairPhone, so it is retried for wait_s."""
        last, waited = "no client", 0.0
        while waited < wait_s:
            client = getattr(ch, "client", None)
            if client is not None:
                try:
                    return await client.PairPhone(phone=phone, show_push_notification=True), ""
                except Exception as e:
                    last = f"{type(e).__name__}: {e}"
            await asyncio.sleep(1.0)
            waited += 1.0
        return "", last

    async def cancel_pairing(self, ch: Any) -> None:
        if ch in self._pending:
            await self._drop(ch, logout=False)

    async def unpair(self, number: dict) -> bool:
        """Log the device out and forget the number."""
        ch = self.channel_for_number(number["id"])
        if ch is not None:
            await self._drop(ch, logout=True)
        if not self._channels and self._registered:
            unregister_channel(CHANNEL_WHATSAPP)
            self._registered = False
        return ch is not None

    # ── Outbound (registry API) ──────────────────────────────

    async def send_to_chat(self, chat_id: str, text: str) -> bool:
        ch, raw = self.route(chat_id)
        if ch is None:
            logger.warning("[whatsapp] no number to send %s from", chat_id)
            return False
        return await ch.send_to_chat(raw, text)

    async def send_plain(self, chat_id: str, text: str) -> bool:
        ch, raw = self.route(chat_id)
        if ch is None:
            return False
        return await ch.send_plain(raw, text)

    async def is_known_chat(self, chat_id: str) -> bool:
        ch, raw = self.route(chat_id)
        ch = ch or self.default()
        if ch is None:
            return False
        return await ch.is_known_chat(raw)

    async def leave_group(self, group_jid: str) -> tuple:
        ch = self.default()
        if ch is None:
            return False, "WhatsApp is not connected."
        return await ch.leave_group(group_jid)

    # ── Sub-agent callbacks (routed to the number the chat lives on) ──

    async def _send_to_session(self, session_id: int, message: str) -> None:
        convs = getattr(self.agent, "conversations", None)
        for key, conv in list(getattr(convs, "_active", {}).items()):
            if conv.session_id == session_id:
                plat, _, chat = key.partition(":")
                if plat == "whatsapp":
                    ch, raw = self.route(chat)
                    if ch is not None:
                        await ch.send_response(raw, message)
                    return

    async def _deliver_subagent_result(self, message: str, parent_session_id: int,
                                       as_reply: bool = False):
        await self._send_to_session(parent_session_id, message)

    async def _send_status_message(self, session_id: int, message: str):
        await self._send_to_session(session_id, message)
