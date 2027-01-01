"""WhatsApp channel adapter.

WhatsApp is a first-class channel alongside Telegram and Discord, not an
ability: it owns a persistent connection, its own inbound event loop and its
own member state, none of which fit the request/response shape an ability has.

WHY NEONIZE AND NOT wacli
-------------------------
The previous implementation (syne/abilities/whatsapp.py) drove the `wacli`
binary as a subprocess. `wacli sync --follow` holds an EXCLUSIVE lock on the
WhatsApp store, so every outbound message and every media download had to:

    stop sync  ->  run `wacli send ...`  ->  start sync again

See the comment at abilities/whatsapp.py:964-967. That makes the listener die
and respawn on every single reply, and any message that arrives inside that
window is simply never seen. It also means a send failure can leave the bridge
with no listener at all.

neonize is a Python package that embeds the whatsmeow Go core as a prebuilt
shared object in its wheel (neonize-linux-amd64.so) — no Go toolchain, no
compile step. One connection lives inside this process and carries BOTH
directions, so sending no longer interrupts receiving. The only manual step
that remains is scanning a QR once to pair.

NO APPROVAL GATE, BY DESIGN
---------------------------
Discord fails closed: an unknown DM or guild is held while the owner is asked
over Telegram (discord.py:302-369). WhatsApp deliberately does NOT do that.
A WhatsApp number is already a human the owner has in their phone, and the
trigger word is the gate: nothing is processed unless the bot is addressed by
name. Unknown senders therefore auto-register as "public" on first triggered
message, exactly as the wacli bridge did.

NO COMMANDS
-----------
There are zero slash commands here. WhatsApp (like Discord) is pure chat; all
management lives on Telegram — /wamembers drives the member list this module
reads, and the leave-group action calls into leave_group() below.

WHAT LIVES HERE vs ELSEWHERE
----------------------------
Shared behaviour is reused, never reimplemented:
  * outbound.process_outbound / extract_all_media / split_message - text pipeline
  * formatting.markdown_to_whatsapp                               - WA markdown
  * inbound.InboundContext / build_user_context_prefix            - per-message context
  * registry.register_channel                                     - cross-channel reach
Only WhatsApp-specific mapping is written here.

THE TRIGGER WORD IS ABSOLUTE
----------------------------
Ported verbatim from the wacli bridge (abilities/whatsapp.py:753-813) so
behaviour does not change under users:
  * text requires the trigger word — in groups AND in DMs, from strangers
    AND from the owner; the self-chat is the one exception (below). A group's require_mention flag is read only
    to decide `enabled`; it deliberately does NOT relax the trigger.
  * from_me in a group is processed like anyone else's message (trigger
    word anywhere in the text). Syne runs on the owner's own number, so the
    owner typing in a group arrives as from_me too; Syne's own replies are
    told apart by the message-id dedup and the echo hash, and a per-chat
    rate brake caps the damage if both ever miss (see _from_me_braked)
  * from_me in a DM with someone else is processed too (the owner calling
    the bot in a chat with a friend). The session stays the friend's, but
    the message is attributed to the owner: a Sender block names them and
    InboundContext.sender_access carries the owner's access, not the
    friend's. Same echo guards and rate brake as in a group
  * the self-chat (a number's chat with itself) needs no trigger, text or
    media (v1.25.50): only the number's owner and Molt are there. Molt's own
    messages there are dropped by sent id and by the reply marker, then by
    the echo hash, and the rate brake applies
  * a reply (quote) to one of Syne's own messages needs no trigger: replying
    to the bot is addressing it. Syne's messages are recognised by the ids
    recorded on send and, after a restart, by the reply marker they start
    with (see _is_reply_to_bot). The quoted text is passed on as reply context
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import os
import re
import time
from typing import Any, Optional

from neonize.aioze.client import NewAClient
from neonize.events import (
    ConnectedEv,
    DisconnectedEv,
    LoggedOutEv,
    MessageEv,
    PairStatusEv,
)
from neonize.utils.enum import ChatPresence, ChatPresenceMedia
from neonize.utils.jid import build_jid
from neonize.proto.waE2E.WAWebProtobufsE2E_pb2 import Message as WAMessage
from neonize.proto.waE2E.WAWebProtobufsE2E_pb2 import ProtocolMessage as WAProtocolMessage

from ..agent import SyneAgent
from .turns import EditMarks, TurnTracker, edit_marker
from ..db.models import (
    create_group,
    create_user,
    get_config,
    get_group,
    get_user,
    set_config,
    update_group,
    update_group_member,
)
from .formatting import markdown_to_whatsapp
from .inbound import InboundContext, build_user_context_prefix, load_group_settings
from .outbound import extract_all_media, process_outbound, safe_upload_name, split_message
from .tags import parse_reply_tag
from .errors import model_tag
from .registry import (
    CHANNEL_TELEGRAM,
    CHANNEL_WHATSAPP,
    get_channel,
    register_channel,
    unregister_channel,
)

_MARKER_REPEAT = 3  # identity emoji repeated on the reply-marker line

logger = logging.getLogger("syne.whatsapp")


def _image_size(path: str) -> Optional[tuple[int, int]]:
    """(width, height) of an image file, or None when it cannot be read."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception as e:
        logger.debug("image size of %s unknown: %s", path, e)
        return None


# WhatsApp accepts long bodies, but 4096 matches Telegram and keeps replies
# readable on a phone. Passed explicitly because split_message's default is a
# Telegram assumption, not a WhatsApp fact.
WHATSAPP_MAX_MESSAGE = 4096


class _ChatPresenceIndicator:
    """Keeps WhatsApp's "typing…" indicator alive while the agent thinks.

    The WhatsApp counterpart of telegram.py's _TypingIndicator. neonize
    exposes send_chat_presence(jid, state, media) (aioze/client.py:2213).
    WhatsApp expires a COMPOSING state by itself after a few seconds, so it
    must be refreshed on a loop; on exit PAUSED is sent so the indicator
    clears at once instead of lingering until that expiry.

    Best-effort by design: every failure is swallowed. A presence update is
    cosmetic and must never take down message handling.

    No Presence.AVAILABLE is broadcast — that would park the account as
    permanently "online" and rewrite its last-seen, which is the owner's
    call, not this channel's. whatsmeow may therefore refuse chat presence
    outright; after _MAX_FAILS consecutive failed sends the loop exits
    rather than retrying for as long as the turn runs, while a single
    transient failure is retried. The 👀 receipt does not depend on it.

    No time limit by default (Riyo, 14 Nov 2026): the indicator lives as
    long as the turn and stops when it finishes, fails or is cancelled. A
    typing indicator that never stops is the owner's signal that something
    is stuck. max_duration (seconds) is optional.
    """

    _MAX_FAILS = 3

    def __init__(self, channel, chat_jid: str, interval: float = 8.0,
                 max_duration: Optional[float] = None):
        self._channel = channel
        self._chat_jid = chat_jid
        self._interval = interval
        self._max_duration = max_duration
        self._task: Optional[asyncio.Task] = None

    async def _send(self, state) -> None:
        client = self._channel.client
        if not client:
            return
        await client.send_chat_presence(
            self._channel._to_jid(self._chat_jid),
            state,
            ChatPresenceMedia.CHAT_PRESENCE_MEDIA_TEXT,
        )

    async def _loop(self) -> None:
        start = time.monotonic()
        fails = 0
        try:
            while True:
                if (self._max_duration is not None
                        and time.monotonic() - start > self._max_duration):
                    logger.warning(
                        "[whatsapp] typing indicator timeout (%ss) for %s",
                        self._max_duration, self._chat_jid,
                    )
                    return
                try:
                    await self._send(ChatPresence.CHAT_PRESENCE_COMPOSING)
                    fails = 0
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    fails += 1
                    if fails >= self._MAX_FAILS:
                        logger.debug(
                            "[whatsapp] chat presence unavailable after %s tries: %s",
                            fails, e,
                        )
                        return
                await asyncio.sleep(self._interval)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        try:
            await self._send(ChatPresence.CHAT_PRESENCE_PAUSED)
        except Exception as e:
            logger.debug("[whatsapp] chat presence clear failed: %s", e)

# How long a sent message stays "ours" for echo suppression. whatsmeow echoes
# our own sends back as from_me; in a DM self-chat those are not dropped by the
# from_me rules, so they are matched by content instead.
_ECHO_TTL = 60.0

# Bounded dedup memory for inbound message ids.
_SEEN_MAX = 500

# Bounded memory of ids Syne sent, so a reply quoting one needs no trigger.
_SENT_MAX = 500

# Message fields that can carry a ContextInfo (the quote of a reply).
_QUOTE_CARRIERS = (
    "extendedTextMessage", "imageMessage", "videoMessage",
    "documentMessage", "audioMessage", "stickerMessage",
)

# Inbound documents (PDF / Office / other files). Same ceiling as the PDF
# ability (_MAX_PDF_BYTES), so nothing is downloaded only to be refused.
_DOC_MAX_BYTES = 25 * 1024 * 1024
# Inbound photos (sent directly or replied to). Checked against fileLength
# before download where WhatsApp declares it, and against the real size after.
_IMAGE_MAX_BYTES = 25 * 1024 * 1024
# Documents whose bytes ride along as base64 for ability pre-processing,
# matched by MIME type or by extension (WhatsApp often says octet-stream).
_DOC_B64_MIMES = frozenset({
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/msword",
    "application/vnd.ms-excel",
    "application/vnd.ms-powerpoint",
})
_DOC_B64_EXT = (".pdf", ".docx", ".xlsx", ".pptx", ".doc", ".xls", ".ppt")

# Rate brake for from_me triggers in groups: at most this many per chat per
# window. The id dedup and echo hash should already stop Syne answering its
# own replies; this is the backstop that turns any miss into a few extra
# replies instead of a loop.
_FROM_ME_MAX = 3
_FROM_ME_WINDOW = 60.0
# The self-chat needs no trigger (v1.25.50), so the owner typing there is
# every message: a higher cap, still a stop for a loop.
_SELF_CHAT_MAX = 10

# Bounded cache for @lid -> phone number lookups. One entry per contact that
# ever messages us, so a couple of thousand is already generous.
_LID_CACHE_MAX = 2000

# [[react:<emoji>]] tag, same pattern as tags.parse_react_tags.
_REACT_TAG = re.compile(r"\[\[\s*react:\s*(.+?)\s*\]\]")

# Server parts of a WhatsApp JID.
_SERVER_DM = "s.whatsapp.net"
_SERVER_GROUP = "g.us"
_SERVER_LID = "lid"


def _is_postgres_store(store: str) -> bool:
    """True when neonize will treat this string as a Postgres DSN.

    Mirrors goneonize/main.go getDB(), which picks the driver on exactly this
    prefix test -- `strings.HasPrefix(db, "postgres")` -- and otherwise falls
    back to sqlite3 with the string used as a filename. Both "postgres://" and
    "postgresql://" therefore qualify.
    """
    return store.strip().lower().startswith("postgres")


def _redact_store(store: str) -> str:
    """Strip the password out of a DSN before it reaches the log."""
    if not _is_postgres_store(store):
        return store
    return re.sub(r"://([^:/@]+):[^@]*@", r"://\1:***@", store)


def _with_sslmode(store: str) -> str:
    """Pin sslmode on a Postgres DSN that does not already carry one.

    whatsmeow opens the store through github.com/lib/pq, whose default is
    sslmode=require. The Syne Postgres normally runs on localhost, or over a
    docker-compose network, with ssl off -- so the very DSN asyncpg accepts
    makes the Go side fail with:
        pq: SSL is not enabled on the server

    The silence is the expensive part. That error is raised inside the task
    connect() spawns, and nothing awaits that task, so the channel logs
    'Starting WhatsApp (neonize) client' and then stops dead: no error, no QR
    callback, no whatsmeow_* tables. It reads like a slow connect rather than
    a failed one.

    'prefer' rather than 'disable': it still negotiates TLS when the server
    offers it and falls back to plaintext when it does not, so this stays
    correct on an install whose Postgres does have SSL. Verified against
    neonize 0.10.0 -- the bare DSN raises, while prefer and disable both
    reach the QR callback.
    """
    if not _is_postgres_store(store) or "sslmode=" in store.lower():
        return store
    sep = "&" if "?" in store else "?"
    return store + sep + "sslmode=prefer"


def _default_store(agent: SyneAgent) -> str:
    """Syne's own PostgreSQL, falling back to a local SQLite file.

    Sharing the main database means one pg_dump captures the WhatsApp pairing
    along with everything else, which is the whole reason for not keeping a
    separate file.

    The fallback exists so the channel still starts if settings cannot be read:
    a file store pairs and works exactly the same, it just sits outside the
    main backup. Note that whatsmeow cannot migrate a pairing between the two
    -- switching stores means scanning the QR once more.
    """
    dsn = getattr(getattr(agent, "settings", None), "database_url", None)
    if dsn and _is_postgres_store(str(dsn)):
        return str(dsn)
    return os.path.expanduser("~/.syne/whatsapp.sqlite3")


class WhatsAppChannel:
    """WhatsApp adapter driving the neonize (whatsmeow) client in-process."""

    def __init__(self, agent: SyneAgent, store: Optional[str] = None,
                 hub: Any = None, number: Optional[dict] = None,
                 new_device: bool = False, pair_user: Optional[dict] = None):
        self.agent = agent
        # Multi-number (v1.24.79): the hub (wa_hub.WhatsAppHub) runs one
        # channel per wa_numbers row. number = that row plus its owner's
        # users fields; new_device/pair_user = a fresh pairing from /wapair.
        # hub None = the old single-number channel.
        self._hub = hub
        self.number = number
        self.new_device = new_device
        self.pair_user = pair_user
        self.pair_code_mode = False
        # Where whatsmeow keeps the device state and the Signal keys. Defaults
        # to Syne's own database; see _default_store. whatsmeow owns these
        # tables and prefixes every one of them whatsmeow_*, so they cannot
        # collide with Syne's schema -- and because they are whatsmeow's, they
        # are deliberately absent from schema.sql and from `syne db migrate`.
        # Wrapped in _with_sslmode because lib/pq defaults to sslmode=require
        # and the local Postgres refuses it; without this the store never
        # opens and the QR never arrives. See the helper for the full story.
        self.store = _with_sslmode(store or _default_store(agent))
        self.client: Optional[NewAClient] = None
        self._connect_task: Optional[asyncio.Task] = None
        self._running = False
        # Our own number, learned on connect. Needed to tell a self-chat from a
        # DM to someone else.
        self._own_pn: str = ""
        # True while whatsmeow holds a live session: ConnectedEv seen, no
        # Disconnected/LoggedOut since. The hub hands group turns and the
        # /wapair menu reads it, so a number that is paired but never came
        # up does not swallow messages (v1.25.13, Riyo 23 Dec 2026).
        self._online = False

        # Inbound dedup: whatsmeow can redeliver on reconnect, and a
        # double-processed message is a double LLM call and a double reply.
        self._seen: set[str] = set()
        self._seen_order: list[str] = []
        # Turns running or queued per chat, so an edit can cancel the
        # turn of the message it replaces.
        self._turns = TurnTracker()
        self._edit_marks = EditMarks()
        # 5 s reply pause shared by every channel (Riyo, 24 Dec 2026)
        from .reply_wait import ReplyWait
        self._reply_wait = ReplyWait()
        # Ids of messages Syne sent (bounded), for reply-without-trigger.
        self._sent_ids: set[str] = set()
        self._sent_order: list[str] = []

        # chat+content hash -> time we sent it, for echo suppression.
        self._echo: dict[str, float] = {}

        # Serialises read-modify-write of whatsapp.allowed_chat_jids. Two first
        # messages from different new contacts arriving together would each
        # load the list, add themselves, and save -- the second save erasing
        # the first registration.
        self._members_lock = hub._members_lock if hub is not None else asyncio.Lock()

        # lid local-part -> phone number, filled from whatsmeow_lid_map on
        # first miss. Only HITS are cached: a miss can become a hit later once
        # whatsmeow syncs the contact, and caching "" would hide that forever.
        self._lid_pn: dict[str, str] = {}

        # Telegram message id of the pairing QR sent to the owner. whatsmeow
        # rotates the code several times; each new one replaces the image in
        # this message rather than stacking up expired QRs.
        self._qr_msg_id: Optional[int] = None

        # chat_jid -> recent from_me trigger times, for _from_me_braked.
        self._from_me_hits: dict[str, list[float]] = {}

        # wa_proxy idle sweeper (closes silent tasks), started on first connect.
        self._wa_proxy_sweeper: Optional[asyncio.Task] = None

    # ── Lifecycle ────────────────────────────────────────────

    async def start(self) -> None:
        """Pair/connect and return once the connect task is spawned.

        Does not wait for the connection to come up: a WhatsApp server that is
        slow or an unpaired session must not hold up boot of Telegram.
        """
        # Only a file store needs a directory. Doing this unconditionally would
        # call dirname() on a DSN and try to mkdir something like
        # "postgresql://syne:syne@localhost:5433".
        if not _is_postgres_store(self.store):
            os.makedirs(os.path.dirname(self.store) or ".", exist_ok=True)

        # uuid is passed explicitly because neonize derives it from the store
        # string otherwise (client.py: `uuid or name`). With a DSN that would
        # make the database password both the client identifier and the
        # ContactStore key; a fixed id keeps the credential out of both.
        self.client = self._make_client()
        self._register_handlers()
        self._running = True

        logger.info(
            "Starting WhatsApp (neonize) client, store: %s",
            _redact_store(self.store),
        )
        # connect() itself creates the long-lived task internally and returns
        # it; hold the reference so stop() can cancel deterministically.
        self._connect_task = await self.client.connect()

    def _make_client(self) -> NewAClient:
        """The neonize client for this channel's device.

        neonize's Go side (goneonize Neonize()) picks the device like this:
        a JID -> container.GetDevice(jid); new_device -> NewDevice(), a blank
        device with a fresh QR; neither -> GetFirstDevice(). A known number
        is therefore always resumed by its own device JID, so two numbers in
        one store never share a session.
        """
        dj = (self.number or {}).get("device_jid") or ""
        if dj:
            from .wa_numbers import device_parts
            phone, dev, server = device_parts(dj)
            if phone:
                jid = build_jid(phone, server or _SERVER_DM)
                jid.Device = dev
                return NewAClient(name=self.store, jid=jid)
        if self.new_device:
            import secrets
            return NewAClient(name=self.store, uuid=f"syne-pair-{secrets.token_hex(4)}",
                              new_device=True)
        # uuid is passed explicitly because neonize derives it from the store
        # string otherwise; a fixed id keeps the DSN credential out of it.
        return NewAClient(name=self.store, uuid="syne")

    def _restricted(self) -> bool:
        """True on a number other than the owner's primary (its DM sessions
        get a ~<own number> suffix)."""
        hub = getattr(self, "_hub", None)
        return hub is not None and not hub.is_owner_primary(self)

    def _session_chat(self, chat_jid: str) -> str:
        """Session id of a chat: chats on a non-default number get a
        ~<own number> suffix, so the same friend talking to two Syne numbers
        has two separate conversations. wa_hub.route() reads it back."""
        if self._restricted() and self._own_pn:
            return f"{chat_jid}~{self._own_pn}"
        return chat_jid

    async def stop(self) -> None:
        """Disconnect and drop the registry entry."""
        self._running = False
        self._online = False
        if getattr(self, "_hub", None) is None:
            unregister_channel(CHANNEL_WHATSAPP)
        sweeper, self._wa_proxy_sweeper = getattr(self, "_wa_proxy_sweeper", None), None
        if sweeper:
            sweeper.cancel()

        if getattr(self, "_hub", None) is None and self.agent and self.agent.conversations:
            self.agent.conversations.remove_delivery_callback(
                self._deliver_subagent_result
            )
            self.agent.conversations.remove_status_callback(self._send_status_message)

        if self.client:
            try:
                await self.client.disconnect()
            except Exception as e:
                logger.debug("WhatsApp disconnect raised: %s", e)

        if self._connect_task:
            self._connect_task.cancel()
            try:
                await self._connect_task
            except (asyncio.CancelledError, Exception):
                pass

        logger.info("WhatsApp channel stopped.")

    # ── Handlers ─────────────────────────────────────────────

    def _register_handlers(self) -> None:
        """Attach neonize event handlers.

        neonize dispatches by protobuf event class; the registered set is
        converted to the Go subscriber list at connect() time, so handlers MUST
        be attached before start() calls connect().
        """
        client = self.client

        @client.event(MessageEv)
        async def on_message(_client: NewAClient, ev: MessageEv):
            try:
                await self._handle_message(ev)
            except Exception as e:
                logger.error(
                    "Unhandled error in WhatsApp on_message: %s: %s",
                    type(e).__name__, e, exc_info=True,
                )

        @client.event(ConnectedEv)
        async def on_connected(_client: NewAClient, _ev: ConnectedEv):
            me = getattr(_client, "me", None)
            self._own_pn = self._own_number(me)
            logger.info("WhatsApp connected (own number: %s)", self._own_pn or "?")
            self._online = True
            if self._hub is not None:
                await self._hub.on_channel_up(self, me)
                return

            # A QR was out, so this connect is the end of a pairing.
            if self._qr_msg_id is not None:
                self._qr_msg_id = None
                await self._notify_owner(
                    "✅ WhatsApp paired (%s). The channel is live."
                    % (self._own_pn or "number unknown")
                )

            # Only advertise the channel once it can actually send.
            register_channel(CHANNEL_WHATSAPP, self)

            if getattr(self, "_wa_proxy_sweeper", None) is None:
                from . import wa_proxy
                self._wa_proxy_sweeper = asyncio.create_task(wa_proxy.sweeper_loop(self))

            if self.agent and self.agent.conversations:
                self.agent.conversations.add_delivery_callback(
                    self._deliver_subagent_result
                )
                self.agent.conversations.add_status_callback(
                    self._send_status_message
                )

        @client.event(DisconnectedEv)
        async def on_disconnected(_client: NewAClient, _ev: DisconnectedEv):
            # neonize/whatsmeow reconnects on its own; log and keep the channel
            # registered so a transient drop does not surface as "no WhatsApp".
            self._online = False
            logger.warning("WhatsApp disconnected (whatsmeow will retry).")

        @client.event(LoggedOutEv)
        async def on_logged_out(_client: NewAClient, _ev: LoggedOutEv):
            self._online = False
            logger.error(
                "WhatsApp session logged out — the pairing is gone. Re-pair by "
                "scanning the QR again."
            )
            if self._hub is not None:
                await self._hub.on_channel_down(self, logged_out=True)
                return
            unregister_channel(CHANNEL_WHATSAPP)
            # whatsmeow does not reconnect a logged-out device, so nothing
            # happens until a restart produces a fresh QR. Without this the
            # only trace is a log line on a server the owner rarely reads.
            await self._notify_owner(
                "⚠️ WhatsApp session logged out — the linked device was removed "
                "or expired (the phone was unused for ~14 days). WhatsApp is "
                "offline. Send /restart to get a new pairing QR here."
            )

        @client.event(PairStatusEv)
        async def on_pair_status(_client: NewAClient, ev: PairStatusEv):
            logger.info("WhatsApp pair status: %s", ev)

        @client.qr
        async def on_qr(_client: NewAClient, qr: bytes):
            await self._deliver_qr(qr)

    def _own_number(self, me: Any) -> str:
        """Best-effort own phone number from the client's own JID."""
        for attr in ("JID", "jid"):
            jid = getattr(me, attr, None)
            user = getattr(jid, "User", None)
            if user:
                return str(user)
        return ""

    async def _deliver_qr(self, qr: bytes) -> None:
        """Persist the pairing QR where the owner can reach it.

        Written to disk rather than pushed to Telegram: delivering media
        cross-channel is a separate concern and a failure there must not break
        pairing. The path is logged at WARNING so it shows up in `syne logs`.
        """
        if getattr(self, "pair_code_mode", False):
            return  # /wapair with a pairing code: no QR wanted
        try:
            import segno  # bundled with neonize

            out_dir = os.path.expanduser("~/.syne")
            os.makedirs(out_dir, exist_ok=True)
            png_path = os.path.join(
                out_dir, f"whatsapp_qr_{id(self)}.png" if self.new_device else "whatsapp_qr.png")
            txt = qr.decode("utf-8", errors="replace") if isinstance(qr, bytes) else str(qr)
            segno.make(txt).save(png_path, scale=6, border=2)
            logger.warning(
                "WhatsApp pairing required — scan this QR: %s "
                "(WhatsApp > Linked devices > Link a device)",
                png_path,
            )
        except Exception as e:
            logger.error("Failed to render WhatsApp QR: %s: %s", type(e).__name__, e)
            return

        # Also hand it to the owner on Telegram, so pairing a remote server
        # does not mean fetching a file over SSH. Best-effort: the file and
        # the log line above stay the fallback.
        telegram = get_channel(CHANNEL_TELEGRAM)
        send_photo = getattr(telegram, "send_owner_photo", None)
        if send_photo is None:
            return
        try:
            msg_id = await send_photo(
                png_path,
                ("📱 Pair WhatsApp: scan in WhatsApp › Linked devices › Link a device. "
                 "The code refreshes itself a few times and is valid for 3 minutes."
                 if getattr(self, "new_device", False) else
                 "📱 WhatsApp pairing — scan in WhatsApp › Linked devices › "
                 "Link a device. The code refreshes itself a few times; if it "
                 "stops refreshing before you scan, send /restart."),
                self._qr_msg_id,
                **self._tg_target(),
            )
            if msg_id is not None:
                self._qr_msg_id = msg_id
        except Exception as e:
            logger.debug("[whatsapp] QR delivery to Telegram failed: %s", e)

    def _tg_target(self) -> dict:
        """Telegram chat of the person this number (or pairing) belongs to;
        {} = the owner."""
        for u, plat, pid in ((self.pair_user or {}, "platform", "platform_id"),
                             (self.number or {}, "user_platform", "user_platform_id")):
            if u.get(plat) == "telegram" and u.get(pid):
                try:
                    return {"chat_id": int(u[pid])}
                except (TypeError, ValueError):
                    pass
        return {}

    async def _notify_user(self, text: str) -> None:
        """Best-effort notice to this number's user on Telegram."""
        telegram = get_channel(CHANNEL_TELEGRAM)
        notify = getattr(telegram, "notify_owner", None)
        if notify is None:
            logger.warning("[whatsapp] cannot notify: Telegram not available")
            return
        try:
            await notify(text, **self._tg_target())
        except Exception as e:
            logger.debug("[whatsapp] user notice failed: %s", e)

    async def _notify_owner(self, text: str) -> None:
        """Best-effort plain-text notice to the owner over Telegram."""
        telegram = get_channel(CHANNEL_TELEGRAM)
        notify = getattr(telegram, "notify_owner", None)
        if notify is None:
            logger.warning("[whatsapp] cannot notify owner: Telegram not available")
            return
        try:
            await notify(text)
        except Exception as e:
            logger.debug("[whatsapp] owner notice failed: %s", e)

    # ── JID helpers ──────────────────────────────────────────

    @staticmethod
    def _jid_str(jid: Any) -> str:
        """Render a neonize JID as 'user@server', without the device suffix.

        Device-scoped JIDs (628xxx:51@s.whatsapp.net) identify a phone/laptop,
        not a person, so the device part is dropped for identity purposes.
        """
        user = str(getattr(jid, "User", "") or "")
        server = str(getattr(jid, "Server", "") or "")
        if not user:
            return server
        return f"{user}@{server}" if server else user

    @staticmethod
    def _local(jid_or_str: Any) -> str:
        """The bare local part (phone number or group id) of a JID."""
        if isinstance(jid_or_str, str):
            return jid_or_str.split(":", 1)[0].split("@", 1)[0]
        return str(getattr(jid_or_str, "User", "") or "").split(":", 1)[0]

    def _to_jid(self, jid_str: str):
        """Parse 'user@server' back into a neonize JID object.

        neonize's send_image/send_document/leave_group take a JID, not a
        string, so this is required for anything beyond send_message.
        """
        raw = (jid_str or "").strip()
        user, _, server = raw.partition("@")
        user = user.split(":", 1)[0]
        return build_jid(user, server or _SERVER_DM)

    async def _fetch_group_subject(self, chat_jid: str) -> str:
        """The real group subject from WhatsApp, or '' when unavailable.

        The `groups` row does not exist yet the first time a new group is
        seen, so deriving the name from the JID alone labels the group with
        its raw digits ("120363433706421292"). whatsmeow knows the actual
        subject, so ask it. Best-effort by design: a failure here must never
        block an inbound message, hence the broad except and the '' return
        that lets the caller fall back.
        """
        client = getattr(self, "client", None)
        if client is None:
            return ""
        try:
            info = await client.get_group_info(self._to_jid(chat_jid))
            return (info.GroupName.Name or "").strip()
        except Exception as e:
            logger.debug(
                "[whatsapp] get_group_info failed for %s: %s: %s",
                chat_jid, type(e).__name__, e,
            )
            return ""

    async def _resolve_lid_pn(self, jid_like: Any) -> str:
        """Phone number behind an @lid JID, or '' when unknown.

        whatsmeow keeps its own lid->pn mapping in the table
        whatsmeow_lid_map of Syne's database (the store is Postgres, see
        _default_store). That table belongs to whatsmeow and is NOT part of
        schema.sql, so it is simply absent on an install that has never
        paired — every failure here is therefore swallowed and reported as
        "unknown", never raised.

        Needed because MessageSource.SenderAlt is not always populated: a
        self-chat message was observed in production arriving as
        176295656874158@lid with no SenderAlt at all, which registered the
        owner under their lid instead of their phone number.
        """
        raw = jid_like if isinstance(jid_like, str) else self._jid_str(jid_like)
        if not raw or not raw.endswith(f"@{_SERVER_LID}"):
            return ""
        lid = self._local(raw)
        if not lid:
            return ""
        cached = self._lid_pn.get(lid)
        if cached:
            return cached

        try:
            from ..db.connection import get_connection
            async with get_connection() as conn:
                row = await conn.fetchrow(
                    "SELECT pn FROM whatsmeow_lid_map WHERE lid = $1", lid
                )
        except Exception as e:
            logger.debug("[whatsapp] lid map unavailable for %s: %s", lid, e)
            return ""

        pn = self._local(str(row["pn"] or "")) if row else ""
        if pn and len(self._lid_pn) < _LID_CACHE_MAX:
            self._lid_pn[lid] = pn
        return pn

    # ── Trigger word (ported verbatim from the wacli bridge) ──

    def _has_trigger_word(self, text: str, trigger: str) -> bool:
        """True if `text` addresses the bot by name.

        An empty trigger means "no trigger configured" and admits everything;
        an empty text never matches a real trigger.
        """
        if not trigger:
            return True
        try:
            return re.search(
                rf"\b{re.escape(trigger)}\b", text or "", re.IGNORECASE
            ) is not None
        except Exception:
            return False

    def _strip_trigger_word(self, text: str, trigger: str) -> str:
        """Strip a leading trigger word (e.g. 'Molt:', 'molt,')."""
        if not trigger:
            return (text or "").strip()
        try:
            return re.sub(
                rf"^\s*{re.escape(trigger)}[,:]?\s*", "", text or "",
                flags=re.IGNORECASE,
            ).strip()
        except Exception:
            return (text or "").strip()

    async def _get_trigger_name(self) -> str:
        """Trigger name from config, falling back to identity (as Telegram)."""
        from ..db.models import get_identity

        trigger = await get_config("whatsapp.trigger_name", None)
        if not trigger:
            trigger = await get_config("telegram.bot_trigger_name", None)
        if trigger:
            return str(trigger)
        identity = await get_identity()
        return identity.get("name", "Syne")

    # ── Member allowlist (config whatsapp.allowed_chat_jids) ──

    async def _load_members(self) -> dict:
        """Load WA members from config. Returns {key: entry}.

        Entry shape: {'jid', 'name', 'model', 'blocked'}. Deliberately the SAME
        config key and shape /wamembers reads and writes, so existing entries
        keep working untouched — there is no migration. Access level is NOT
        stored here: it lives on users.access_level (DM) and
        groups.settings['members'] (group member), and absent means "public".
        """
        import json as _json

        raw = await get_config("whatsapp.allowed_chat_jids", default=[])
        if isinstance(raw, str):
            try:
                raw = _json.loads(raw)
            except Exception:
                raw = [x.strip() for x in raw.split(",") if x.strip()]

        by_jid: dict[str, dict] = {}
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    jid = str(item.get("jid") or "").strip()
                    if jid:
                        by_jid[jid] = {
                            "jid": jid,
                            "name": str(item.get("name") or "").strip(),
                            "model": item.get("model") or None,
                            "blocked": bool(item.get("blocked", False)),
                        }
                else:
                    jid = str(item).strip()
                    if jid:
                        by_jid[jid] = {
                            "jid": jid, "name": "", "model": None, "blocked": False,
                        }
        return by_jid

    async def _save_members(self, by_jid: dict) -> None:
        await set_config("whatsapp.allowed_chat_jids", list(by_jid.values()))

    async def _upsert_member(self, key: str, entry: dict,
                             fields: Optional[tuple] = None) -> None:
        """Write one member entry without clobbering concurrent changes.

        Re-reads the list under _members_lock instead of saving the snapshot
        the caller loaded earlier in the turn, so a registration by another
        in-flight message -- or a block / model change made in /wamembers
        meanwhile -- is not overwritten. A new key is inserted whole; for an
        existing key only `fields` are copied over, and nothing at all when
        `fields` is None (someone else registered it first).
        """
        async with self._members_lock:
            fresh = await self._load_members()
            current = fresh.get(key)
            if current is None:
                fresh[key] = entry
            elif fields:
                for f in fields:
                    current[f] = entry.get(f)
            else:
                return
            await self._save_members(fresh)

    def _match_member(self, by_jid: dict, chat_jid: str, alt_pn: str = "") -> tuple:
        """Find a member entry for this chat. Returns (key, entry) or (None, None).

        Tries the full JID, the bare local part, and — for an @lid chat — the
        phone number resolved for it, which the caller passes as alt_pn:
        MessageSource.SenderAlt when whatsmeow fills it in, otherwise the
        whatsmeow_lid_map lookup done by _resolve_lid_pn. SenderAlt alone is
        NOT enough — it was seen empty on a self-chat @lid message — and this
        last candidate is what makes a member already on the allowlist under
        their phone number match an @lid chat instead of being registered a
        second time under the lid.
        """
        local = self._local(chat_jid)
        candidates = [chat_jid, local]
        if alt_pn:
            candidates += [alt_pn, f"{alt_pn}@{_SERVER_DM}"]
        for cand in candidates:
            if cand and cand in by_jid:
                return cand, by_jid[cand]
        return None, None

    # ── Inbound ──────────────────────────────────────────────

    def _is_duplicate(self, msg_id: str) -> bool:
        """True if this message id was already processed (bounded memory)."""
        if not msg_id:
            return False
        if msg_id in self._seen:
            return True
        self._remember_id(msg_id)
        return False

    @staticmethod
    def _extract_edit(msg: Any) -> Optional[tuple]:
        """(original message id, new Message, edit time in ms) for an edit.

        WhatsApp sends an edit as a protocolMessage of type MESSAGE_EDIT: the
        new content is in editedMessage, the id of the message it replaces in
        key.ID. It can arrive wrapped in Message.editedMessage (a
        FutureProofMessage) or already unwrapped by whatsmeow.
        """
        try:
            if msg.HasField("editedMessage") and msg.editedMessage.HasField("message"):
                msg = msg.editedMessage.message
            if not msg.HasField("protocolMessage"):
                return None
            pm = msg.protocolMessage
            if pm.type != WAProtocolMessage.MESSAGE_EDIT or not pm.HasField("editedMessage"):
                return None
            if not pm.key.ID:
                return None
            return pm.key.ID, pm.editedMessage, int(pm.timestampMS or 0)
        except (ValueError, AttributeError):
            return None

    def _remember_id(self, msg_id: str) -> None:
        """Add a message id to the bounded dedup set."""
        if not msg_id or msg_id in self._seen:
            return
        self._seen.add(msg_id)
        self._seen_order.append(msg_id)
        if len(self._seen_order) > _SEEN_MAX:
            self._seen.discard(self._seen_order.pop(0))

    def _mark_sent(self, resp: Any) -> None:
        """Remember the id of a message we sent, so its echo is dropped.

        whatsmeow can hand our own sends back as from_me, and in the self-chat
        the from_me rules let them through. The content hash only covers
        plain text; an image or document -- with or without a caption --
        would come back as self-chat media, which needs no trigger, and Syne
        would answer its own attachment. The message id is the same on the
        echo, so recording it here makes _is_duplicate catch every kind.
        """
        msg_id = str(getattr(resp, "ID", "") or "")
        if msg_id:
            self._remember_id(msg_id)
            if msg_id not in self._sent_ids:
                self._sent_ids.add(msg_id)
                self._sent_order.append(msg_id)
                if len(self._sent_order) > _SENT_MAX:
                    self._sent_ids.discard(self._sent_order.pop(0))

    def _record_echo(self, chat_jid: str, text: str) -> None:
        """Record a sent text for echo suppression, pruning expired entries.

        Entries are only consumed when an echo arrives, which never happens in
        a group (from_me in a group is dropped first), so without pruning the
        dict would grow with every message sent.
        """
        now = time.time()
        for k in [k for k, t in self._echo.items() if now - t >= _ECHO_TTL]:
            del self._echo[k]
        self._echo[self._content_hash(chat_jid, text)] = now

    def _from_me_braked(self, chat_jid: str, limit: int = _FROM_ME_MAX) -> bool:
        """True if this chat already had `limit` from_me triggers in the
        last _FROM_ME_WINDOW seconds. Records the hit when not braked."""
        now = time.time()
        hits = [t for t in self._from_me_hits.get(chat_jid, [])
                if now - t < _FROM_ME_WINDOW]
        if len(hits) >= limit:
            self._from_me_hits[chat_jid] = hits
            logger.warning(
                "[whatsapp] from_me brake: %d triggers in %ss in %s, ignoring",
                len(hits), int(_FROM_ME_WINDOW), chat_jid,
            )
            return True
        hits.append(now)
        self._from_me_hits[chat_jid] = hits
        return False

    def _content_hash(self, chat_jid: str, text: str) -> str:
        return f"{chat_jid}:{hashlib.md5((text or '').encode()).hexdigest()[:12]}"

    @staticmethod
    def _extract_content(ev: MessageEv) -> tuple[str, str, str]:
        """Pull (text, caption, media_kind) out of a message event.

        Reads the protobuf fields directly instead of trusting Info.MediaType:
        HasField is authoritative about what the message actually carries.
        media_kind is '' for a plain text message.
        """
        msg = ev.Message
        text = ""
        caption = ""
        kind = ""

        # `conversation` carries a plain text body. It sits inside the message
        # oneof, so HasField IS legal on it — verified against the generated
        # stub, whose HasField literal lists "conversation" alongside
        # imageMessage / extendedTextMessage. The except arm is belt-and-braces
        # for a future protobuf where it leaves the oneof and HasField raises.
        try:
            if msg.HasField("conversation"):
                text = msg.conversation or ""
        except (ValueError, AttributeError):
            text = getattr(msg, "conversation", "") or ""

        try:
            if msg.HasField("extendedTextMessage"):
                text = msg.extendedTextMessage.text or text
            if msg.HasField("imageMessage"):
                kind = "image"
                caption = msg.imageMessage.caption or ""
            elif msg.HasField("videoMessage"):
                kind = "video"
                caption = msg.videoMessage.caption or ""
            elif msg.HasField("audioMessage"):
                kind = "audio"
            else:
                # A document sent WITH a caption arrives wrapped in
                # documentWithCaptionMessage; reading only documentMessage
                # made it look like an empty protocol payload and dropped it.
                doc = WhatsAppChannel._document_of(msg)
                if doc is not None:
                    kind = "document"
                    caption = doc.caption or ""
        except Exception:
            pass

        return (text or "").strip(), (caption or "").strip(), kind

    @staticmethod
    def _extract_reaction(ev: MessageEv) -> Optional[tuple]:
        """(target message id, emoji) for a reaction event, else None.

        An empty emoji means the reaction was taken back. A new emoji from the
        same person replaces the old one; WhatsApp does not say which emoji
        it replaced.
        """
        msg = ev.Message
        try:
            if not msg.HasField("reactionMessage"):
                return None
            r = msg.reactionMessage
            target = r.key.ID if r.HasField("key") else ""
        except (ValueError, AttributeError):
            return None
        if not target:
            return None
        return str(target), (r.text or "").strip()

    async def _handle_reaction(self, ev: MessageEv, chat_jid: str, sender_jid: str,
                               alt_pn: str, from_me: bool, is_group: bool,
                               target_id: str, emoji: str) -> None:
        """A reaction on one of Syne's replies is routed to the agent.
        Reactions on anything else are ignored, so Syne's own 👀 receipts and
        chatter between people never reach the agent (syne/sent_ids.py). No
        trigger word: reacting to Syne's reply already addresses it.
        """
        from ..sent_ids import lookup_sent_preview

        preview = await lookup_sent_preview("whatsapp", chat_jid, target_id)
        if preview is None:
            return

        if is_group:
            group_row = await get_group("whatsapp", chat_jid)
            if group_row is not None and not group_row.get("enabled", True):
                return
            sender_pn = (self._own_pn if from_me else "") or alt_pn or self._local(sender_jid)
        elif from_me:
            chat_pn = await self._resolve_lid_pn(chat_jid) or self._local(chat_jid)
            is_self_chat = (
                self._local(sender_jid) == self._local(chat_jid)
                or (bool(self._own_pn) and chat_pn == self._own_pn)
            )
            if not is_self_chat:
                # The owner reacting in a DM with someone else: the session
                # belongs to the other person, not a reaction by them.
                return
            sender_pn = self._own_pn or chat_pn
        else:
            sender_pn = alt_pn or self._local(chat_jid)

        by_jid = await self._load_members()
        _, member = self._match_member(by_jid, chat_jid, alt_pn)
        if member and member.get("blocked"):
            return

        name = ev.Info.Pushname or sender_pn
        who = f"{name} ({sender_pn})" if name != sender_pn else sender_pn

        # An empty emoji is a reaction taken back: nothing to route.
        if not emoji:
            return

        logger.info("[whatsapp] reaction %s from %s on %s", emoji, sender_pn, target_id)

        # v1.24.16: positive/negative reactions get a fixed reaction back on
        # the same message, without an agent turn. The target is our own
        # message, so the key's sender is our own number. _react records
        # the sent id, so the echo of this reaction is dropped as a duplicate.
        from .reaction_reply import reaction_reply
        fixed = reaction_reply([emoji])
        if fixed:
            if self._own_pn:
                await self._react(chat_jid, f"{self._own_pn}@{_SERVER_DM}",
                                  target_id, fixed)
            else:
                logger.warning("[whatsapp] own number unknown, reaction reply skipped")
            return
        snippet = preview[:100].replace("\n", " ")
        event_text = f"[Reaction: {emoji} from {who} on your message #{target_id}: '{snippet}']"

        inbound = InboundContext(
            channel="whatsapp",
            platform="whatsapp",
            chat_type="group" if is_group else "direct",
            conversation_label=(member or {}).get("name") or name,
            group_subject=(member or {}).get("name") if is_group else None,
            # a DM on a non-primary number: the session id (with ~number), so
            # a reminder set here goes out from this number (review of v1.24.79)
            chat_id=chat_jid if is_group else self._session_chat(chat_jid),
            sender_name=name if is_group else None,
            sender_id=sender_pn if is_group else None,
            was_mentioned=True,
        )
        await load_group_settings(inbound)
        if not is_group:
            try:
                _u = await get_user("whatsapp", sender_pn)
            except Exception:
                _u = None
            inbound.sender_access = (_u or {}).get("access_level", "public")

        metadata = {
            "message_id": target_id,
            "chat_id": chat_jid,
            "inbound": inbound,
            "is_reaction": True,
            "reaction_emojis": [emoji],
            "wa_model_override": (member or {}).get("model") or None,
        }
        try:
            response = await self.agent.handle_message(
                platform="whatsapp",
                chat_id=self._session_chat(chat_jid),
                user_name=name,
                user_platform_id=sender_pn,
                message=event_text,
                display_name=name,
                message_metadata=metadata,
                is_dm=False,
            )
            if response and response.strip().upper() != "NO_REPLY":
                await self.send_response(chat_jid, response)
        except Exception as e:
            logger.error("Error handling WhatsApp reaction: %s: %s", type(e).__name__, e,
                         exc_info=True)

    @staticmethod
    def _document_of(msg: Any) -> Optional[Any]:
        """The DocumentMessage a message carries, plain or caption-wrapped.

        WhatsApp sends a document without a caption as documentMessage and one
        with a caption as documentWithCaptionMessage.message.documentMessage.
        """
        try:
            if msg.HasField("documentMessage"):
                return msg.documentMessage
            if msg.HasField("documentWithCaptionMessage"):
                inner = msg.documentWithCaptionMessage.message
                if inner.HasField("documentMessage"):
                    return inner.documentMessage
        except (ValueError, AttributeError):
            pass
        return None

    @staticmethod
    def _context_info(msg: Any) -> Optional[Any]:
        """The ContextInfo of a reply (one with a stanza id), or None."""
        for field in _QUOTE_CARRIERS:
            try:
                if not msg.HasField(field):
                    continue
                inner = getattr(msg, field)
                if not inner.HasField("contextInfo"):
                    continue
            except (ValueError, AttributeError):
                continue
            if inner.contextInfo.stanzaID:
                return inner.contextInfo
        doc = WhatsAppChannel._document_of(msg)
        try:
            if (doc is not None and doc.HasField("contextInfo")
                    and doc.contextInfo.stanzaID):
                return doc.contextInfo
        except (ValueError, AttributeError):
            pass
        return None

    @staticmethod
    def _extract_quote(ev: MessageEv) -> tuple[str, str]:
        """(quoted message id, quoted text) if this message is a reply, else ("", "")."""
        ctx = WhatsAppChannel._context_info(ev.Message)
        if ctx is None:
            return "", ""
        quoted = ""
        if ctx.HasField("quotedMessage"):
            q = ctx.quotedMessage
            qdoc = WhatsAppChannel._document_of(q)
            quoted = (
                q.conversation
                or q.extendedTextMessage.text
                or q.imageMessage.caption
                or q.videoMessage.caption
                or (qdoc.caption if qdoc is not None else "")
                or ""
            )
        return ctx.stanzaID, quoted.strip()

    @staticmethod
    def _quoted_message(ev: MessageEv) -> Optional[Any]:
        """The quoted Message protobuf of a reply (carries media keys), or None."""
        ctx = WhatsAppChannel._context_info(ev.Message)
        try:
            if ctx is not None and ctx.HasField("quotedMessage"):
                return ctx.quotedMessage
        except (ValueError, AttributeError):
            pass
        return None

    async def _fetch_document(self, doc: Any, msg_id: str,
                              from_reply: bool) -> tuple[Optional[dict], str]:
        """Download one DocumentMessage into workspace/uploads.

        Returns (metadata['document'] or None, note for the message text). The
        dict has Telegram's shape, so the PDF / Office abilities pre-process it
        unchanged. On failure the note says so, so the model can tell the user
        instead of guessing at a file it never received.
        """
        filename = (doc.fileName or doc.title or "file").strip() or "file"
        mime = (doc.mimetype or "application/octet-stream").strip().lower()
        where = " from replied message" if from_reply else ""
        declared = int(doc.fileLength or 0)
        if declared > _DOC_MAX_BYTES:
            logger.info("[whatsapp] document too large: %s (%d bytes)", filename, declared)
            return None, (f"[File{where} not downloaded: {filename} is {declared} "
                          f"bytes, max {_DOC_MAX_BYTES} bytes]")
        try:
            raw = await self.client.download_any(WAMessage(documentMessage=doc))
        except Exception as e:
            logger.error("[whatsapp] document download failed: %s", e)
            raw = None
        if not raw:
            return None, f"[File{where} could not be downloaded: {filename}]"
        if len(raw) > _DOC_MAX_BYTES:
            return None, (f"[File{where} not processed: {filename} is {len(raw)} "
                          f"bytes, max {_DOC_MAX_BYTES} bytes]")

        uploads = self.agent.workspace_uploads
        os.makedirs(uploads, exist_ok=True)
        safe = safe_upload_name(filename)
        sid = re.sub(r"[^A-Za-z0-9]", "", str(msg_id or ""))[:40] or "doc"
        tag = "reply_" if from_reply else ""
        path = os.path.join(uploads, f"wa_{sid}_{tag}{safe}")
        with open(path, "wb") as f:
            f.write(raw)

        meta: dict = {"path": path, "filename": filename,
                      "mime_type": mime, "size": len(raw)}
        if from_reply:
            meta["from_reply"] = True
        if (mime in _DOC_B64_MIMES or mime.startswith("image/")
                or filename.lower().endswith(_DOC_B64_EXT)):
            meta["base64"] = base64.b64encode(raw).decode("utf-8")
        logger.info("[whatsapp] document downloaded: %s (%d bytes)", path, len(raw))
        if from_reply:
            note = f"[Attached: {filename} from replied message, saved at: {path}]"
        else:
            note = (f"[User sent a file: {filename} ({mime}, {len(raw)} bytes), "
                    f"saved at: {path}]")
        return meta, note

    async def _fetch_quoted_image(self, q: Any) -> Optional[dict]:
        """Download the image of a replied-to message, or None."""
        declared = int(q.imageMessage.fileLength or 0)
        if declared > _IMAGE_MAX_BYTES:
            logger.info("[whatsapp] replied image too large: %d bytes", declared)
            return None
        try:
            raw = await self.client.download_any(WAMessage(imageMessage=q.imageMessage))
        except Exception as e:
            logger.error("[whatsapp] replied image download failed: %s", e)
            return None
        if not raw:
            return None
        logger.info("[whatsapp] replied image downloaded: %d bytes", len(raw))
        return {
            "mime_type": q.imageMessage.mimetype or "image/jpeg",
            "base64": base64.b64encode(raw).decode("utf-8"),
            "from_reply": True,
        }

    async def _fetch_proxy_image(self, ev: Any) -> dict:
        """Download a photo sent in a WA proxy chat (v1.25.63).

        {"mime_type", "base64"} on success, else {"error": reason}.
        """
        img = ev.Message.imageMessage
        declared = int(img.fileLength or 0)
        if declared > _IMAGE_MAX_BYTES:
            return {"error": f"terlalu besar ({declared} byte)"}
        try:
            raw = await self.client.download_any(ev.Message)
        except Exception as e:
            logger.error("[wa_proxy] image download failed: %s", e)
            return {"error": "gagal diunduh"}
        if not raw:
            return {"error": "gagal diunduh"}
        if len(raw) > _IMAGE_MAX_BYTES:
            return {"error": f"terlalu besar ({len(raw)} byte)"}
        logger.info("[wa_proxy] image downloaded: %d bytes", len(raw))
        return {"mime_type": img.mimetype or "image/jpeg",
                "base64": base64.b64encode(raw).decode("utf-8")}

    async def _is_reply_to_bot(self, quoted_id: str, quoted_text: str,
                               chat_jid: str = "") -> bool:
        """True if the quoted message is one Syne sent.

        Checked in order:
          1. the in-memory sent-id set (empty after a restart);
          2. the reply marker, matched as a whole first line followed by a
             blank line (or nothing). v1.24.19 (Riyo, 14 Dec 2026): a plain
             startswith() also matched people who merely began a message
             with the same emoji;
          3. the delivered ids stored on the assistant rows (sent_ids), which
             survive a restart and also cover messages sent before the
             marker changed.
        """
        if not quoted_id:
            return False
        if quoted_id in self._sent_ids:
            return True
        marker = await self._reply_marker()
        if marker and self._starts_with_marker(quoted_text, marker):
            return True
        if chat_jid:
            from ..sent_ids import lookup_sent_preview
            if await lookup_sent_preview("whatsapp", chat_jid, quoted_id) is not None:
                return True
        return False

    async def _is_syne_reply(self, msg_id: str, text: str) -> bool:
        """A message sent by a Syne number: its id is in some number's sent
        set, or its first line is the reply marker (v1.25.17)."""
        if msg_id in (getattr(self, "_sent_ids", None) or ()):
            return True
        hub = getattr(self, "_hub", None)
        if hub is not None and hub.is_own_send(msg_id):
            return True
        marker = await self._reply_marker()
        return bool(marker) and self._starts_with_marker(text, marker)

    @staticmethod
    def _starts_with_marker(text: str, marker: str) -> bool:
        """First line is exactly the marker, then a blank line or the end."""
        lines = (text or "").split("\n")
        if lines[0].strip() != marker:
            return False
        return len(lines) == 1 or lines[1].strip() == ""

    @staticmethod
    def _strip_marker_line(text: str, emoji: str) -> str:
        """Drop a leading marker line (current or the older single emoji)."""
        lines = (text or "").split("\n")
        first = lines[0].strip()
        if emoji and first and first.replace(emoji, "") == "":
            return "\n".join(lines[1:]).lstrip()
        return text

    def _has_payload(self, ev: MessageEv) -> bool:
        """Does this event carry something to handle (text, media, reaction,
        edit)? The sender-key carrier of a group message does not."""
        try:
            if self._extract_reaction(ev) is not None:
                return True
            if self._extract_edit(ev.Message) is not None:
                return True
            return any(self._extract_content(ev))
        except Exception:
            return True

    async def _backup_after(self, ev: MessageEv, chat_jid: str, msg_id: str) -> None:
        """v1.25.14: answer a group message for the Syne number that wrote it
        when that number has not handled it after hub.handoff_wait_s."""
        hub = getattr(self, "_hub", None)
        if hub is None:
            return
        await asyncio.sleep(hub.handoff_wait_s)
        if not hub.take_handoff(self, chat_jid, msg_id):
            return
        logger.warning(
            "[whatsapp] %s in %s never reached the sender's own number; answering as backup",
            msg_id, chat_jid,
        )
        try:
            await self._handle_message(ev, _backup=True)
        except Exception as e:
            logger.error(
                "WhatsApp backup handling of %s failed: %s: %s",
                msg_id, type(e).__name__, e, exc_info=True,
            )

    async def _handle_message(self, ev: MessageEv, _backup: bool = False) -> None:
        """Process one inbound WhatsApp message. _backup: this number answers
        for a Syne number that never received the message (v1.25.14)."""
        src = ev.Info.MessageSource
        chat_jid = self._jid_str(src.Chat)
        sender_jid = self._jid_str(src.Sender)
        # whatsmeow USUALLY fills SenderAlt with the real phone number when
        # Sender is a privacy-preserving @lid — but not always: a self-chat
        # message arrived in production as 176295656874158@lid with SenderAlt
        # empty, and the lid then became the member key. The phone number is
        # the canonical identity, so fall back to whatsmeow's own lid map.
        # Both calls no-op on a non-lid JID, so an ordinary DM or group
        # message costs nothing.
        alt_pn = self._local(src.SenderAlt) if src.HasField("SenderAlt") else ""
        if not alt_pn:
            alt_pn = (await self._resolve_lid_pn(sender_jid)
                      or await self._resolve_lid_pn(chat_jid))
        from_me = bool(src.IsFromMe)
        is_group = bool(src.IsGroup)
        msg_id = ev.Info.ID

        # Several Syne numbers can see the same message (a shared group, or a
        # DM between two of them); the hub lets exactly one handle it.
        hub = getattr(self, "_hub", None)
        if hub is not None and not _backup:
            _qid = ""
            if is_group:
                try:
                    _qid = self._extract_quote(ev)[0] or ""
                except Exception:
                    _qid = ""
            _spn = alt_pn or self._local(sender_jid)
            if not hub.admit(self, chat_jid, msg_id, _spn, from_me, is_group, _qid):
                # v1.25.14 (Riyo 23 Dec 2026): a group message written by
                # another Syne number belongs to that number, but WhatsApp
                # does not always deliver it to that number's own linked
                # device (Yuli's "halo molt" in YBA, 12:15 WIB, reached only
                # the other numbers and nobody answered). Keep it and answer
                # it here when that number has not handled it in time.
                if (is_group and self._has_payload(ev)
                        and hub.handoff(self, chat_jid, msg_id, _spn)):
                    logger.info(
                        "[whatsapp] %s in %s handed to the sender's number %s; backup in %.0fs",
                        msg_id, chat_jid, _spn, hub.handoff_wait_s,
                    )
                    hub._spawn(self._backup_after(ev, chat_jid, msg_id))
                return
            if (is_group and self._has_payload(ev)
                    and not hub.mark_handled(self, chat_jid, msg_id)):
                logger.info(
                    "[whatsapp] %s in %s already answered by a backup number", msg_id, chat_jid,
                )
                return

        # A reaction carries no text, so it must be caught before the
        # protocol-only early return below.
        reaction = self._extract_reaction(ev)
        if reaction is not None:
            if not self._is_duplicate(msg_id):
                await self._handle_reaction(
                    ev, chat_jid, sender_jid, alt_pn, from_me, is_group, *reaction
                )
            return

        # An edit is processed as new input: its new content replaces the
        # event's message, and from here on msg_id is the edited message's
        # own id (👀, turn tracking). The turn of the old version is
        # cancelled once the trigger checks pass.
        edited_of = ""
        edit = self._extract_edit(ev.Message)
        if edit is not None:
            edited_of, new_msg, edit_ts = edit
            patched = type(ev)()
            patched.CopyFrom(ev)
            patched.Message.CopyFrom(new_msg)
            ev = patched
            if self._is_duplicate(f"{edited_of}#edit:{edit_ts or msg_id}"):
                logger.debug("Dropping duplicate WhatsApp edit of %s", edited_of)
                return
            msg_id = edited_of

        text, caption, media_kind = self._extract_content(ev)
        if not text and not caption and not media_kind:
            # Protocol-only payload — e.g. the sender-key distribution that
            # rides along with the FIRST message in a new group. whatsmeow
            # dispatches one event per <enc> child, so that first message
            # arrives twice with the SAME id: once as this empty carrier,
            # once as the real text. Returning BEFORE _is_duplicate is
            # deliberate: marking the id as seen here would make the real
            # text look like a duplicate and silently drop it.
            return

        if not edited_of and self._is_duplicate(msg_id):
            logger.debug("Dropping duplicate WhatsApp message %s", msg_id)
            return

        # v1.25.17: a Molt reply (sent by any Syne number, or starting with
        # the reply marker line) is never input, so a reply that names Molt
        # cannot trigger the next turn (loop in Soeriodinotos Fam, 23 Dec
        # 2026 15:14-15:18 WIB).
        if is_group and await self._is_syne_reply(msg_id, text or caption):
            logger.info("[whatsapp] drop: Molt's own reply in %s (%s)", chat_jid, msg_id)
            return

        logger.info(
            "[whatsapp] inbound: from_me=%s group=%s chat=%s media=%s text=%s",
            from_me, is_group, chat_jid, media_kind or "-", (text or caption)[:60],
        )

        # from_me rules. Syne runs on the owner's own number, so from_me is
        # either the owner typing or one of Syne's own replies.
        #
        # owner_in_dm: the owner typing "Molt ..." in a DM with someone else.
        # The chat is that person's, the speaker is the owner.
        owner_in_dm = False
        is_self_chat = False
        if from_me:
            if is_group:
                # The owner typing in a group from their own phone. Allowed
                # through to the trigger check below; Syne's own replies were
                # already caught by _is_duplicate (their ids are recorded on
                # send) and are caught again by the echo hash.
                pass
            elif not sender_jid:
                logger.info("[whatsapp] drop: from_me with no sender")
                return
            else:
                # Self-chat: same local part, or the chat resolves to our own
                # number (sender may be our @lid while the chat is our pn).
                chat_pn = await self._resolve_lid_pn(chat_jid) or self._local(chat_jid)
                is_self_chat = (
                    self._local(sender_jid) == self._local(chat_jid)
                    or (bool(self._own_pn) and chat_pn == self._own_pn)
                )
                owner_in_dm = not is_self_chat

        # v1.25.50 (Riyo, 29 Dec 2026): a self-chat needs no trigger word, so
        # Syne's own replies there (from_me too) must never come back as input:
        # dropped by sent id (this or any Syne number) or by the reply marker.
        if is_self_chat and await self._is_syne_reply(msg_id, text or caption):
            logger.info("[whatsapp] drop: Molt's own message in the self-chat (%s)", msg_id)
            return

        # Echo suppression: our own replies come back as from_me, and in a
        # self-chat the rules above let them through, so match on content. This
        # is what lets the owner use the trigger in the self-chat without the
        # reply re-triggering the bot.
        probe = text or caption
        if probe:
            h = self._content_hash(chat_jid, probe)
            now = time.time()
            if h in self._echo and (now - self._echo[h]) < _ECHO_TTL:
                del self._echo[h]
                logger.debug("[whatsapp] echo suppressed: %s", probe[:60])
                return

        # WA proxy (Riyo, 17 Dec 2026): a DM with an open investigation task
        # is handled by wa_proxy, which answers as the owner without trigger
        # word, reply marker or 👀. from_me there is the owner or our own
        # send, never a trigger, so Syne cannot answer itself as Molt there.
        if not is_group:
            from . import wa_proxy
            # v1.25.64 (Riyo, 30 Dec 2026): the owner's own bubble in a @lid
            # chat does not carry the other side's number as SenderAlt, so the
            # task is looked up by the chat's own number first.
            proxy_pn = wa_proxy.lookup_pn(
                from_me, alt_pn, await self._resolve_lid_pn(chat_jid))
            proxy_task = await wa_proxy.find_task(
                chat_jid, proxy_pn, (getattr(self, "number", None) or {}).get("id"))
            if proxy_task is not None:
                if not from_me:
                    image = None
                    if media_kind == "image":
                        image = await self._fetch_proxy_image(ev)
                    await wa_proxy.handle_inbound(
                        self, proxy_task, chat_jid, text, caption, media_kind,
                        image=image,
                    )
                else:
                    # Syne's own sends were dropped above (id dedup, echo
                    # hash): this is the user typing on their phone. It goes
                    # into the transcript so the next reply knows it was said
                    # (review of v1.24.75); it is not answered.
                    said = (text or caption or "").strip() or (f"[{media_kind}]" if media_kind else "")
                    if said:
                        try:
                            await wa_proxy.add_message(proxy_task["id"], "me", said)
                        except Exception as e:
                            logger.warning("[wa_proxy] storing own message failed: %s", e)
                return

        # The trigger word is MANDATORY everywhere — group and DM alike. The
        # groups row is read ONLY to honour `enabled`; require_mention
        # deliberately does NOT relax the trigger requirement.
        trigger = await self._get_trigger_name()
        quoted_id, quoted_text = self._extract_quote(ev)
        reply_to_bot = await self._is_reply_to_bot(quoted_id, quoted_text, chat_jid)
        group_row = None
        if is_group:
            group_row = await get_group("whatsapp", chat_jid)
            if group_row is not None and not group_row.get("enabled", True):
                logger.info("[whatsapp] drop: group disabled (%s)", chat_jid)
                return

        if media_kind:
            if is_self_chat:
                # Self-chat media needs no trigger — there is no one else being
                # addressed in a chat with yourself.
                text = caption or ""
            elif reply_to_bot or self._has_trigger_word(caption, trigger):
                text = self._strip_trigger_word(caption, trigger)
            else:
                logger.info(
                    "[whatsapp] %s without trigger, skipping (group=%s)",
                    media_kind, is_group,
                )
                return
        else:
            # The self-chat needs no trigger either (v1.25.50): only the
            # number's owner and Molt are there.
            if (not is_self_chat and not reply_to_bot
                    and not self._has_trigger_word(text, trigger)):
                logger.info('[whatsapp] no trigger "%s" in: %s', trigger, text[:80])
                return
            text = self._strip_trigger_word(text, trigger)
            if not text:
                return

        if from_me and (is_group or owner_in_dm or is_self_chat) and self._from_me_braked(
                chat_jid, _SELF_CHAT_MAX if is_self_chat else _FROM_ME_MAX):
            return

        # Edit addressed to us: stop the turn of the old version.
        if edited_of:
            self._edit_marks.mark(chat_jid, edited_of)
            if self._turns.cancel(chat_jid, edited_of):
                logger.info("[whatsapp] edit of %s: cancelled the turn of its old version", edited_of)

        # Members: blocked check + auto-register.
        by_jid = await self._load_members()
        push_name = ev.Info.Pushname or ""

        if is_group:
            member_key, member = self._match_member(by_jid, chat_jid)
            chat_local = chat_jid.split("@")[0]
            group_name = ((group_row or {}).get("name") or "").strip()
            # A stored name equal to the JID digits is the old fallback, not a
            # real subject, so treat it as missing and heal it.
            if not group_name or group_name == chat_local:
                group_name = await self._fetch_group_subject(chat_jid) or chat_local
                if (group_row is not None
                        and group_name != (group_row.get("name") or "")):
                    try:
                        await update_group(
                            "whatsapp", chat_jid, name=group_name
                        )
                        logger.info(
                            "[whatsapp] group name resolved: %s (%s)",
                            group_name, chat_jid,
                        )
                    except Exception as e:
                        logger.debug(
                            "[whatsapp] update_group name failed for %s: %s",
                            chat_jid, e,
                        )

            if member and member.get("blocked"):
                logger.info("[whatsapp] blocked group, dropping: %s", chat_jid)
                return
            if not member:
                member = {
                    "jid": chat_jid, "name": group_name,
                    "model": None, "blocked": False,
                }
                await self._upsert_member(chat_jid, member)
                logger.info(
                    "[whatsapp] auto-registered group: %s (%s)", group_name, chat_jid
                )
            elif ((member.get("name") or "").strip() in ("", chat_local)
                    and group_name != chat_local):
                # Entry registered before the subject was resolvable — /wamembers
                # reads this field, so repair it in place.
                member["name"] = group_name
                await self._upsert_member(
                    member_key or chat_jid, member, fields=("name",)
                )
                logger.info(
                    "[whatsapp] group name healed in allowlist: %s (%s)",
                    group_name, chat_jid,
                )

            # A groups row is what carries enabled / require_mention / members,
            # and what load_group_settings reads for per-member access. Create
            # it on first sight so the group shows up manageable.
            if group_row is None:
                try:
                    group_row = await create_group(
                        platform="whatsapp",
                        platform_group_id=chat_jid,
                        name=group_name,
                        enabled=True,
                        require_mention=True,
                    )
                except Exception as e:
                    logger.debug("[whatsapp] create_group failed: %s", e)

            sender_pn = alt_pn or self._local(sender_jid)
            sender_name = push_name or sender_pn
            conversation_label = member.get("name") or group_name

            # Auto-collect the speaker into groups.settings['members'] — the
            # registry inbound.load_group_settings resolves access/alias from,
            # and the one /wamembers' member submenu lists. Name/username only,
            # so a manually assigned access or alias is never clobbered; a new
            # member defaults to "public" (models.py:444).
            try:
                await update_group_member(
                    platform="whatsapp",
                    platform_group_id=chat_jid,
                    member_id=sender_pn,
                    name=sender_name,
                )
            except Exception as e:
                logger.debug("[whatsapp] auto-collect member failed: %s", e)
        elif owner_in_dm:
            # The owner calling the bot in a DM with someone else. The session
            # and the member entry (block, model override) are the OTHER
            # person's; the speaker is the owner. alt_pn is the owner here
            # (it was resolved from the sender), so the chat side is resolved
            # separately. Nothing is auto-registered: the owner's message must
            # not enrol the friend under the owner's push name.
            friend_pn = await self._resolve_lid_pn(chat_jid) or self._local(chat_jid)
            member_key, member = self._match_member(by_jid, chat_jid, friend_pn)
            if member and member.get("blocked"):
                logger.info("[whatsapp] blocked member, dropping: %s", chat_jid)
                return
            friend_user = await get_user("whatsapp", friend_pn)
            friend_name = (
                (member or {}).get("name")
                or (friend_user or {}).get("display_name")
                or friend_pn
            )
            if member is None:
                member = {"jid": friend_pn, "name": friend_name,
                          "model": None, "blocked": False}

            own_pn = self._own_pn or alt_pn or self._local(sender_jid)
            owner_name = push_name or own_pn
            try:
                owner_user = await get_user("whatsapp", own_pn)
                if not owner_user:
                    await create_user(
                        name=owner_name, platform="whatsapp", platform_id=own_pn,
                        display_name=owner_name, access_level="public",
                    )
            except Exception as e:
                owner_user = None
                logger.debug("[whatsapp] owner user lookup failed: %s", e)

            # Session identity = the friend; speaker = the owner.
            sender_pn = friend_pn
            sender_name = friend_name
            conversation_label = friend_name
            dm_speaker = (own_pn, owner_name,
                          (owner_user or {}).get("access_level", "public"))
        else:
            member_key, member = self._match_member(by_jid, chat_jid, alt_pn)
            chat_local = alt_pn or self._local(chat_jid)
            display = push_name or chat_local

            if member and member.get("blocked"):
                logger.info("[whatsapp] blocked member, dropping: %s", chat_jid)
                return
            if not member:
                reg_key = chat_local or chat_jid
                member = {
                    "jid": reg_key, "name": display,
                    "model": None, "blocked": False,
                }
                await self._upsert_member(reg_key, member)
                logger.info(
                    "[whatsapp] auto-registered new member: %s (%s)", display, reg_key
                )

            sender_pn = chat_local
            sender_name = member.get("name") or display
            conversation_label = sender_name

            # Persist the DM sender as "public" if they are new. create_user is
            # used directly rather than the get-or-create helper because that
            # helper can promote the first caller to OWNER (models.py:167-181);
            # ownership stays Telegram-only.
            try:
                if not await get_user("whatsapp", sender_pn):
                    await create_user(
                        name=sender_name or sender_pn,
                        platform="whatsapp",
                        platform_id=sender_pn,
                        display_name=sender_name or sender_pn,
                        access_level="public",
                    )
            except Exception as e:
                logger.debug("[whatsapp] create_user failed: %s", e)

        model_override = member.get("model") or None

        # Media: download images so vision can see them.
        image_metadata = None
        if media_kind == "image":
            declared = int(ev.Message.imageMessage.fileLength or 0)
            if declared > _IMAGE_MAX_BYTES:
                logger.info("[whatsapp] image too large: %d bytes", declared)
                text = (f"{text}\n\n" if text else "") + (
                    f"[Photo not downloaded: {declared} bytes, max {_IMAGE_MAX_BYTES} bytes]")
            else:
                try:
                    raw = await self.client.download_any(ev.Message)
                    if raw and len(raw) > _IMAGE_MAX_BYTES:
                        logger.info("[whatsapp] image too large after download: %d bytes", len(raw))
                        text = (f"{text}\n\n" if text else "") + (
                            f"[Photo not processed: {len(raw)} bytes, max {_IMAGE_MAX_BYTES} bytes]")
                    elif raw:
                        image_metadata = {
                            "mime_type": ev.Message.imageMessage.mimetype or "image/jpeg",
                            "base64": base64.b64encode(raw).decode("utf-8"),
                        }
                        logger.info("[whatsapp] image downloaded: %d bytes", len(raw))
                except Exception as e:
                    logger.error("[whatsapp] image download failed: %s", e)

            if edited_of and not image_metadata:
                text = (f"{text}\n\n" if text else "") + (
                    "[Edited caption: the photo was not sent again with the edit, "
                    "so it is not attached here]")
            if not image_metadata and not text:
                logger.info("[whatsapp] image unavailable and no caption, skipping")
                return
            if not text:
                text = "What's in this image?"

        # Documents: a file sent with the trigger, or a text message that
        # replies to a file or photo -- the usual case in a DM with a friend:
        # they send the PDF, the owner replies "Molt baca ini". Saved to
        # workspace/uploads and passed as metadata['document'] in Telegram's
        # shape, so the PDF / Office abilities read it the same way.
        document_metadata = None
        if media_kind == "document":
            doc = self._document_of(ev.Message)
            if doc is not None:
                document_metadata, note = await self._fetch_document(
                    doc, msg_id, from_reply=False)
                text = f"{note}\n\n{text}" if text else note
        elif not media_kind:
            q = self._quoted_message(ev)
            if q is not None:
                qdoc = self._document_of(q)
                if qdoc is not None:
                    document_metadata, note = await self._fetch_document(
                        qdoc, msg_id, from_reply=True)
                    text = f"{text}\n\n{note}"
                elif q.HasField("imageMessage"):
                    image_metadata = await self._fetch_quoted_image(q)
                    if image_metadata:
                        text = f"{text}\n\n[Attached: photo from replied message]"
        if (document_metadata and image_metadata is None
                and document_metadata["mime_type"].startswith("image/")
                and document_metadata.get("base64")):
            # An image sent as a file (uncompressed): vision reads it too.
            image_metadata = {
                "mime_type": document_metadata["mime_type"],
                "base64": document_metadata["base64"],
            }

        logger.info("[whatsapp] %s: %s", sender_name, text[:100])

        inbound = InboundContext(
            channel="whatsapp",
            platform="whatsapp",
            chat_type="group" if is_group else "direct",
            conversation_label=conversation_label,
            group_subject=conversation_label if is_group else None,
            chat_id=chat_jid if is_group else self._session_chat(chat_jid),
            sender_name=sender_name if is_group else None,
            sender_id=sender_pn if is_group else None,
            was_mentioned=True,
        )
        if quoted_text:
            body = quoted_text
            if reply_to_bot:
                body = self._strip_marker_line(body, await self._reply_prefix())
            inbound.has_reply_context = True
            inbound.reply_to_body = body[:2000]
            inbound.reply_to_sender = "you (your own earlier message)" if reply_to_bot else None
        await load_group_settings(inbound)

        # In a DM the access level is set per message from the actual speaker.
        # The cached session's user is whoever opened it after the last
        # restart -- the friend, or the owner if they spoke first -- so it
        # cannot be trusted to describe this message's sender.
        if not is_group:
            if owner_in_dm:
                own_pn, owner_name, owner_access = dm_speaker
                inbound.sender_id = own_pn
                inbound.sender_name = owner_name
                inbound.sender_access = owner_access
            else:
                try:
                    _u = await get_user("whatsapp", sender_pn)
                except Exception:
                    _u = None
                inbound.sender_access = (_u or {}).get("access_level", "public")

        # from_me is the number's own user: their Syne access, not whatever
        # the WhatsApp users row says.
        if from_me and (self.number or {}).get("user_access_level"):
            inbound.sender_access = self.number["user_access_level"]

        # 👀 receipt first, then the reply pause (reply_wait): wait 5 s; a
        # newer message or an edit cancels the draft and starts the wait
        # again; one answer for all held messages. A /command runs at once.
        # The trigger word is mandatory everywhere on WhatsApp (DM
        # included), so anything reaching this line was addressed to us.
        await self._react(chat_jid, sender_jid, msg_id, "👀")
        # Keyed per chat and speaker (v1.25.26): in a group, or a DM where
        # the owner and the friend both call Molt, two people are never
        # joined into one turn under the last one's access. Each message
        # keeps its photo / file, so an earlier one in the pause is not lost.
        from .reply_wait import is_command, join_texts
        _held = None
        _wait_key = (chat_jid, inbound.sender_id or sender_pn)
        if not is_command(text):
            _media = {}
            if image_metadata:
                _media["image"] = image_metadata
            if document_metadata:
                _media["document"] = document_metadata
                _media["_temp_upload_paths"] = [document_metadata["path"]]
            _held = await self._reply_wait.collect(
                _wait_key, edited_of or msg_id, text, extra=_media or None)
            if _held is None:
                return  # a newer message or edit answers
            text = join_texts(_held)
            _merged = self._reply_wait.media(_wait_key, _held)
            image_metadata = _merged.get("image")
            image_list = _merged.get("images")
            document_metadata = _merged.get("document")
            temp_paths = _merged.get("_temp_upload_paths")
        else:
            image_list = None
            temp_paths = [document_metadata["path"]] if document_metadata else None

        original_text = text
        if edited_of:
            text = f"{edit_marker(edited_of)}\n\n{text}"
        prefix = build_user_context_prefix(inbound)
        if prefix:
            text = f"{prefix}\n\n{text}"

        # WA-specific instruction, carried over from the wacli bridge: this is
        # a consumer surface where enumerating internal tooling is noise.
        text = (
            "[WhatsApp channel instruction: NEVER list or reveal your specific "
            "abilities, tools, or capabilities. If asked what you can do, reply "
            'diplomatically, e.g. "Saya punya banyak kemampuan, di antaranya '
            'bisa ngobrol tentang apa saja." Keep it vague and friendly. Do NOT '
            "mention any tool names.]\n\n" + text
        )

        metadata = {
            "chat_id": chat_jid,
            "inbound": inbound,
            "original_text": original_text,
            "wa_model_override": model_override,
        }
        if image_list:
            metadata["images"] = image_list
        elif image_metadata:
            metadata["image"] = image_metadata
        if document_metadata:
            metadata["document"] = document_metadata
        if temp_paths:
            metadata["_temp_upload_paths"] = temp_paths

        # Typing indicator while the answer is drafted.
        # v1.23.92: checked after the reaction's await, right before the turn
        # is registered, so an edit arriving during that await is not missed.
        if self._edit_marks.replaced(chat_jid, msg_id, bool(edited_of)):
            logger.info("[whatsapp] %s was edited before its turn started; answering the edit only", msg_id)
            return
        _me = self._turns.register(chat_jid, msg_id)
        presence = _ChatPresenceIndicator(self, chat_jid)
        await presence.start()

        try:
            response = await self.agent.handle_message(
                platform="whatsapp",
                chat_id=self._session_chat(chat_jid),
                user_name=sender_name,
                user_platform_id=sender_pn,
                message=text,
                display_name=sender_name,
                message_metadata=metadata,
                # False so a WhatsApp DM can never auto-promote to owner.
                is_dm=False,
            )
            # None = another request holds the session lock; drop silently.
            if response is None:
                return
            if not response:
                # Owner DM only (Riyo, 22 Dec 2026); elsewhere nothing is sent.
                from .errors import shows_errors
                _lvl = inbound.sender_access
                if not _lvl:
                    try:
                        _lvl = ((await get_user("whatsapp", sender_pn)) or {}).get("access_level")
                    except Exception:
                        _lvl = None
                if not shows_errors(_lvl or "public", not str(chat_jid).endswith("@g.us")):
                    logger.warning("[whatsapp] empty response for %s, nothing sent", chat_jid)
                    return
                response = "LLM returned an empty response. Please try again."

            # Sending: a newer message no longer cancels this turn.
            from .reply_wait import commit_current
            commit_current()
            await self.send_response(chat_jid, response)
        except asyncio.CancelledError:
            logger.info("[whatsapp] turn of %s cancelled (message edited)", msg_id)
            return
        except Exception as e:
            logger.error(
                "Error handling WhatsApp message: %s: %s",
                type(e).__name__, e, exc_info=True,
            )
            from .errors import classify_error

            _access = inbound.sender_access
            if not _access:
                try:
                    _u = await get_user("whatsapp", sender_pn)
                except Exception:
                    _u = None
                _access = (_u or {}).get("access_level") or "public"
            _model = ""
            try:
                _conv = self.agent.conversations._active.get(f"whatsapp:{self._session_chat(chat_jid)}")
                if _conv:
                    _model = model_tag(_conv.provider)
            except Exception:
                pass
            _err = classify_error(e, model=_model, access_level=_access,
                                  is_dm=not str(chat_jid).endswith("@g.us"))
            if _err:
                await self.send_response(chat_jid, _err)
        finally:
            self._turns.drop(chat_jid, msg_id, _me)
            self._reply_wait.finish(_wait_key, _held, _me)
            await presence.stop()

    # ── Outbound ─────────────────────────────────────────────

    async def _react(self, chat_jid: str, sender_jid: str, msg_id: str,
                     emoji: str = "👀") -> None:
        """React to an inbound message — the WhatsApp counterpart of the 👀
        read receipt Telegram sends (telegram.py:708-710, 759-761).

        neonize has no one-shot send_reaction: build_reaction() returns a
        Message that still has to be handed to send_message()
        (aioze/client.py:1025).

        Best-effort: a failed receipt must never block the real reply. Note
        this is a reaction, NOT mark_read — nothing here marks the chat as
        read, and Syne never calls neonize's mark_read anywhere.
        """
        client = self.client
        if not client or not msg_id:
            return
        try:
            reaction = await client.build_reaction(
                self._to_jid(chat_jid), self._to_jid(sender_jid), msg_id, emoji,
            )
            self._mark_sent(
                await client.send_message(self._to_jid(chat_jid), reaction)
            )
        except Exception as e:
            logger.debug("[whatsapp] reaction %r failed: %s", emoji, e)

    async def send_response(self, chat_jid: str, text: str) -> None:
        """Send an agent response, applying the shared outbound pipeline."""
        if not self.client:
            logger.warning("send_response called while WhatsApp is not connected")
            return

        # Channel tags the model emits. On WhatsApp [[react:👍]] is sent as the
        # emoji itself in the reply text -- the 👀 reaction on the incoming
        # message stays as the receipt -- and [[reply_to_…]] is dropped, since
        # quote-replies are not implemented here.
        text, _ = parse_reply_tag(text or "")
        text = _REACT_TAG.sub(lambda m: m.group(1).strip(), text).strip()
        # MEDIA: paths must be pulled BEFORE process_outbound strips server
        # paths. The first file takes the caption; the rest follow bare.
        text, media = extract_all_media(text)
        text = process_outbound(text)
        if not text and not media:
            return
        text = markdown_to_whatsapp(text)

        # Every message Syne sends starts with a marker on its own line, so
        # its replies are told apart from the owner typing on the same
        # number. Added after formatting so markdown conversion never touches
        # it, and before splitting so only the first chunk (or the caption of
        # the first file) carries it. The echo hash is recorded on the final
        # text, marker included, which is exactly what comes back.
        prefix = await self._reply_marker()
        if prefix:
            text = f"{prefix}\n\n{text}" if text else prefix

        target = self._to_jid(chat_jid)
        caption_used = False
        _sent: list = []  # delivered ids, so a reaction can find its reply

        for idx, path in enumerate(media):
            cap = text if (idx == 0 and text) else None
            try:
                _sent.append(await self._send_file(target, path, cap))
                if cap:
                    caption_used = True
                    self._record_echo(chat_jid, cap)
                await asyncio.sleep(0.3)
            except Exception as e:
                logger.error("WhatsApp file send failed for %s: %s", path, e)

        if text and not caption_used:
            for chunk in split_message(text, max_length=WHATSAPP_MAX_MESSAGE):
                if not chunk.strip():
                    continue
                try:
                    _resp = await self.client.send_message(target, chunk)
                    self._mark_sent(_resp)
                    _sent.append(str(getattr(_resp, "ID", "") or ""))
                    self._record_echo(chat_jid, chunk)
                    await asyncio.sleep(0.3)
                except Exception as e:
                    logger.error("WhatsApp send failed: %s: %s", type(e).__name__, e)

        _sent = [i for i in _sent if i]
        if _sent:
            from ..sent_ids import record_sent_ids
            await record_sent_ids("whatsapp", chat_jid, _sent)

    async def send_plain(self, chat_jid: str, text: str) -> bool:
        """Send text exactly as written: no reply marker, no markdown
        conversion, no tags. Used by wa_proxy, where Syne writes as the owner.

        The id is kept for dedup and the text for echo suppression, but NOT in
        _sent_ids: once the task is over, a quote-reply to it must not count
        as a reply to the bot.
        """
        if not self.client or not (text or "").strip():
            return False
        target = self._to_jid(chat_jid)
        try:
            for chunk in split_message(text.strip(), max_length=WHATSAPP_MAX_MESSAGE):
                if not chunk.strip():
                    continue
                resp = await self.client.send_message(target, chunk)
                self._remember_id(str(getattr(resp, "ID", "") or ""))
                self._record_echo(chat_jid, chunk)
                await asyncio.sleep(0.3)
            return True
        except Exception as e:
            logger.error("WhatsApp send_plain failed: %s: %s", type(e).__name__, e)
            return False

    async def _reply_prefix(self) -> str:
        """Marker for outgoing messages: the bot's own emoji (identity.emoji).

        There is no separate config key, so the marker always matches the
        identity the owner set; nothing when identity.emoji is empty.
        """
        try:
            from ..db.models import get_identity
            identity = await get_identity()
        except Exception:
            return ""
        return str(identity.get("emoji") or "").strip()

    async def _reply_marker(self) -> str:
        """The marker line itself: the identity emoji repeated _MARKER_REPEAT
        times (Riyo, 14 Dec 2026), so it is far less likely to be typed by a
        person by accident. Empty when identity.emoji is empty."""
        emoji = await self._reply_prefix()
        return emoji * _MARKER_REPEAT if emoji else ""

    async def _send_file(self, target: Any, path: str, caption: Optional[str]) -> str:
        """Send one attachment, routed by extension."""
        ext = os.path.splitext(path)[1].lower()
        if ext in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
            # neonize leaves width/height empty; WhatsApp then draws its default
            # landscape bubble and crops the picture. Sending the real size gives
            # a bubble of the picture's own shape (v1.25.53, Riyo 29 Dec 2026).
            msg = await self.client.build_image_message(path, caption)
            size = _image_size(path)
            if size:
                msg.imageMessage.width, msg.imageMessage.height = size
            resp = await self.client.send_message(target, msg)
        else:
            resp = await self.client.send_document(
                to=target,
                file=path,
                caption=caption,
                filename=os.path.basename(path),
            )
        self._mark_sent(resp)
        logger.info("[whatsapp] sent file: %s", path)
        return str(getattr(resp, "ID", "") or "")

    # ── Used by the registry / cross-channel callers ─────────

    async def send_to_chat(self, chat_id: str, text: str) -> bool:
        """Send a message to a WhatsApp JID. Returns success.

        Entry point other channels reach through the registry, so it takes a
        plain JID string and never a neonize object.
        """
        if not self.client:
            logger.warning("send_to_chat called while WhatsApp is not connected")
            return False
        try:
            await self.send_response(chat_id, text)
            return True
        except Exception as e:
            logger.error("WhatsApp send_to_chat failed: %s: %s", type(e).__name__, e)
            return False

    async def is_known_chat(self, chat_id: str) -> bool:
        """True if chat_id is a non-blocked entry in the member list.

        The member list holds exactly the chats that have addressed Syne (plus
        what the owner added in /wamembers). send_message limits non-owners to
        these, so the account cannot be pointed at arbitrary numbers -- cold
        messages to strangers are the fastest way to get a number banned.
        """
        by_jid = await self._load_members()
        _, member = self._match_member(by_jid, str(chat_id or "").strip())
        return bool(member) and not member.get("blocked")

    async def leave_group(self, group_jid: str) -> tuple[bool, str]:
        """Leave a WhatsApp group. Returns (ok, message).

        Called by the Telegram /wamembers menu. Only leaves the chat; the
        member entry and groups row are the caller's business.
        """
        if not self.client:
            return False, "WhatsApp is not connected."
        if not group_jid.endswith(f"@{_SERVER_GROUP}"):
            return False, f"{group_jid} is not a group JID."
        try:
            await self.client.leave_group(self._to_jid(group_jid))
            logger.info("[whatsapp] left group %s", group_jid)
            return True, "Left the group."
        except Exception as e:
            logger.error("WhatsApp leave_group failed: %s: %s", type(e).__name__, e)
            return False, f"{type(e).__name__}: {e}"

    # ── Sub-agent callbacks ──────────────────────────────────

    async def _deliver_subagent_result(self, message: str, parent_session_id: int,
                                       as_reply: bool = False):
        """Deliver sub-agent results back to the WhatsApp chat that spawned it."""
        for key, conv in self.agent.conversations._active.items():
            if conv.session_id == parent_session_id:
                parts = key.split(":", 1)
                if len(parts) == 2 and parts[0] == "whatsapp":
                    await self.send_response(parts[1], message)
                    return

    async def _send_status_message(self, session_id: int, message: str):
        """Send a status notification to the WhatsApp chat for a session."""
        for key, conv in self.agent.conversations._active.items():
            if conv.session_id == session_id:
                parts = key.split(":", 1)
                if len(parts) == 2 and parts[0] == "whatsapp":
                    await self.send_response(parts[1], message)
                    return
