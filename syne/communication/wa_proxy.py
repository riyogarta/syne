"""WA proxy: Molt chats on WhatsApp as the investigator to find something out.

Riyo, 17 Dec 2026. An owner or family member gives a number and a goal on
Telegram (tool wa_proxy). Since v1.24.81 the chat runs from the
investigator's own WhatsApp number (wa_numbers; their primary unless they
name another), AS the investigator, and every report goes to the
investigator's Telegram. For that number pair only, WhatsApp DMs are
answered without the trigger word and without the reply marker, by a
separate prompt. The ordinary chat session with that person is not used,
so nothing from it leaks into the persona and back.

Personal information (name, location, address, age, birth date, ...) is
never answered from a stored profile: the model escalates with advice and a
suggested answer, and the investigator decides.

A task is 'active' (answering), 'paused' (escalated: incoming messages are
kept but not answered) or ended ('done' / 'stopped').
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
from typing import Any, Optional

from ..db.connection import get_connection
from ..llm.provider import ChatMessage

logger = logging.getLogger("syne.wa_proxy")

OPEN_STATUSES = ("active", "paused")
IDLE_DAYS = 7          # no reply from the other side for this long: close
# Reply pause shared by every channel (communication/reply_wait.py, Riyo
# 24 Dec 2026): several bubbles get one answer.
from .reply_wait import PAUSE_S as DEBOUNCE_S
# Riyo, 20 Dec 2026: an instant answer gives the bot away. Before an answer
# to the other side goes out, wait like a person reading and typing.
REPLY_DELAY_MIN_S = 1.0
REPLY_DELAY_MAX_S = 15.0
REPLY_DELAY_PER_CHAR_S = 0.15
REPLY_DELAY_CAP_S = 120.0
SWEEP_EVERY_S = 3600.0
# v1.25.63 (Riyo, 30 Dec 2026): a photo from the other side is read by the
# image_analysis ability (/vision) and its content goes into the transcript.
IMAGE_TIMEOUT_S = 90.0
IMAGE_NOTE_MAX = 2000

_locks: dict[int, asyncio.Lock] = {}
_ticks: dict[int, int] = {}
_bg: set = set()
# task id -> the turn drafting an answer; a new bubble cancels it until
# the answer starts going out
_drafts: dict[int, asyncio.Task] = {}
# task id -> the turn whose answer is going out. Keyed to that turn (review
# 28 Dec 2026): a set entry stayed forever when a newer draft took _drafts
# before the sending turn's finally, and no later draft could be cancelled.
_sending: dict[int, asyncio.Task] = {}
# Phones with an open task, so an ordinary DM costs no query. None = reload.
_open_phones: Optional[set] = None

_TAG_RE = re.compile(r"^[ \t]*(REPLY|WAIT|ESCALATE|DONE)[ \t]*:[ \t]?", re.MULTILINE)

DEFAULT_NAME = "pemilik nomor"

SYSTEM_PROMPT = """Kamu sedang chat di WhatsApp sebagai {name}, pemilik nomor ini, untuk menggali informasi. Tulis seperti {name} sendiri yang mengetik.

Tugas dari {name}:
{goal}

Aturan yang tidak boleh dilanggar:
1. Data pribadi {name}: nama, nama lengkap, lokasi, area, domisili, alamat, share loc, umur, tanggal lahir, pekerjaan, keluarga, nomor lain, email, rekening, KTP, kode OTP. Kalau lawan bicara menanyakan salah satunya dan jawabannya belum diberikan {name} di tugas atau arahan: jangan dijawab, ESCALATE. Isi ESCALATE: pertanyaannya, saran singkat (apa yang wajar dibagikan untuk keperluan ini dan apa yang sebaiknya tidak), lalu usulan jawaban yang bisa dikirim. Kalau {name} sudah memberi jawabannya di tugas atau arahan, pakai persis itu tanpa tambahan.
2. Kamu hanya bertanya dan mengumpulkan informasi. Jangan menyanggupi beli atau memesan, jangan transfer atau berjanji transfer, jangan menawar sampai sepakat, jangan menyetujui apa pun atas nama {name}. Kalau lawan bicara minta keputusan, DP, pembayaran, atau kesepakatan: ESCALATE.
3. Ditanya apakah kamu bot, AI, atau robot: jangan mengaku dan jangan menyangkal. Alihkan ke topik dengan wajar. Kalau dia mendesak atau bertanya lagi dengan serius: ESCALATE.
4. Lawan bicara berkelakuan aneh, kasar, mengintimidasi, mengancam, atau mencurigakan (minta OTP, kirim tautan aneh, minta pindah aplikasi): ESCALATE.
5. Jangan mengarang fakta tentang {name}. Kalau perlu jawaban yang tidak ada di tugas atau arahan {name}: ESCALATE.
6. Baris "Arahan {name}" di percakapan adalah perintah {name} untukmu dan tidak terlihat oleh lawan bicara. Ikuti.

Gaya: bahasa chat WhatsApp yang santai dan pendek, satu pertanyaan per pesan. Jangan mengulang pertanyaan yang sudah dijawab. Jangan membuka pesan dengan terima kasih; ucapan terima kasih cukup sekali, di pesan penutup. Emoji (🙏, 😊, dan lainnya) sesekali saja, jangan di setiap pesan: kalau pesanmu sebelumnya sudah memakai emoji, pesan ini tanpa emoji. Tanpa markdown dan daftar bernomor. Ikuti cara lawan bicara menyapa (kak, pak, bu, gan).

Kalau semua yang dicari sudah terjawab, tutup dengan sopan tanpa janji membeli (REPLY), lalu DONE.

Format jawabanmu, tanpa teks lain di luar format ini:
REPLY: <pesan yang dikirim ke lawan bicara>
WAIT: <alasan> (belum perlu membalas, misalnya dia bilang tunggu sebentar atau pesan terakhir masih darimu)
ESCALATE: <untuk {name}: alasan singkat; untuk pertanyaan data pribadi juga saran dan usulan jawaban>
DONE: <resume untuk {name}: semua informasi yang didapat, satu poin per baris, lalu yang belum terjawab>
REPLY boleh diikuti DONE. ESCALATE tidak boleh disertai REPLY."""

SUMMARY_PROMPT = (
    "Kamu membantu {name}. Di bawah ini tujuan sebuah investigasi lewat WhatsApp "
    "dan percakapannya. Tulis resume untuk {name} dalam bahasa Indonesia: "
    "informasi yang sudah didapat (satu poin pendek per baris, angka dan syarat "
    "apa adanya), lalu hal yang belum terjawab. Jangan mengarang. Tanpa pembuka."
)

_SELECT = (
    "SELECT t.*, COALESCE(u.display_name, u.name) AS investigator_name, "
    "u.platform AS investigator_platform, u.platform_id AS investigator_platform_id, "
    "n.phone AS number_phone "
    "FROM wa_proxy_tasks t "
    "LEFT JOIN users u ON u.id = t.investigator_user_id "
    "LEFT JOIN wa_numbers n ON n.id = t.number_id "
)


# ── Pure helpers ─────────────────────────────────────────────

def normalize_phone(raw: str) -> str:
    """Digits only, Indonesian local form (08..., 8...) turned into 62..."""
    digits = re.sub(r"\D", "", raw or "")
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    elif digits.startswith("8"):
        digits = "62" + digits
    return digits


def jid_for(phone: str) -> str:
    return f"{phone}@s.whatsapp.net"


def name_of(task: Optional[dict]) -> str:
    return ((task or {}).get("investigator_name") or "").strip() or DEFAULT_NAME


def reply_delay(text: str) -> float:
    """Seconds to wait before sending a reply: reading time plus typing time."""
    wait = random.uniform(REPLY_DELAY_MIN_S, REPLY_DELAY_MAX_S)
    wait += REPLY_DELAY_PER_CHAR_S * len(text or "")
    return min(REPLY_DELAY_CAP_S, wait)


def cancel_draft(task_id: int) -> bool:
    """A new bubble came in: drop the answer being drafted (or still in its
    writing pause). An answer already going out is left alone."""
    t = _drafts.get(task_id)
    if t is None or t.done() or _sending.get(task_id) is t or t is asyncio.current_task():
        return False
    t.cancel()
    _drafts.pop(task_id, None)
    return True


async def _writing_pause(sender: Any, chat_jid: str, text: str) -> None:
    """Wait like a person typing the answer, with "typing..." showing."""
    indicator = None
    if sender is not None and getattr(sender, "client", None) is not None:
        try:
            from .whatsapp import _ChatPresenceIndicator
            indicator = _ChatPresenceIndicator(sender, chat_jid)
            await indicator.start()
        except Exception as e:
            logger.debug("[wa_proxy] typing indicator failed: %s", e)
            indicator = None
    try:
        await asyncio.sleep(reply_delay(text))
    finally:
        if indicator is not None:
            await indicator.stop()


def parse_decision(text: str) -> dict:
    """Tagged model output -> {tag: body}. Only tags present appear.

    Untagged output gives {} (the caller escalates instead of sending
    something it cannot read). ESCALATE wins over REPLY.
    """
    text = text or ""
    matches = list(_TAG_RE.finditer(text))
    out: dict = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        key = m.group(1).lower()
        out[key] = f"{out[key]}\n{body}".strip() if out.get(key) else body
    if "escalate" in out:
        out.pop("reply", None)
    return out


def format_transcript(hist: list, name: str = DEFAULT_NAME) -> str:
    labels = {
        "them": "Lawan bicara",
        "me": f"Kamu ({name})",
        "owner": f"Arahan {name} untukmu (tidak terlihat lawan bicara)",
    }
    lines = [f"{labels.get(m['role'], m['role'])}: {m['content']}" for m in hist]
    return "\n".join(lines) or "(belum ada pesan)"


def build_prompt(task: dict, hist: list) -> tuple:
    name = name_of(task)
    system = SYSTEM_PROMPT.format(goal=(task.get("goal") or "").strip(), name=name)
    prior = (task.get("prior_chat") or "").strip() or "(tidak ada)"
    user = (
        f"Percakapan sebelum tugas ini dimulai (disalin {name}, bisa dari screenshot):\n"
        f"{prior}\n\n"
        "Percakapan sejak tugas dimulai:\n"
        f"{format_transcript(hist, name)}\n\n"
        "Kalau belum ada pesan sama sekali, tulis pesan pembuka yang wajar sesuai tugas. "
        "Tulis langkah berikutnya, hanya dengan format yang ditentukan."
    )
    return system, user


def task_label(task: dict) -> str:
    via = f" via +{task['number_phone']}" if task.get("number_phone") else ""
    return f"WA proxy #{task.get('id')} ({task.get('phone')}{via})"


# ── Storage ──────────────────────────────────────────────────

def _invalidate() -> None:
    global _open_phones
    _open_phones = None


async def _refresh_open() -> set:
    global _open_phones
    async with get_connection() as conn:
        rows = await conn.fetch(
            "SELECT phone FROM wa_proxy_tasks WHERE status IN ('active', 'paused')"
        )
    _open_phones = {r["phone"] for r in rows}
    return _open_phones


async def get_task(task_id: int) -> Optional[dict]:
    async with get_connection() as conn:
        row = await conn.fetchrow(_SELECT + "WHERE t.id = $1", task_id)
    return dict(row) if row else None


async def open_task_for(phone: str, number_id: Optional[int] = None,
                        investigator_id: Optional[int] = None) -> Optional[dict]:
    conds = ["t.phone = $1", "t.status IN ('active', 'paused')"]
    args: list = [phone]
    if number_id is not None:
        args.append(number_id)
        conds.append(f"t.number_id = ${len(args)}")
    if investigator_id is not None:
        args.append(investigator_id)
        conds.append(f"t.investigator_user_id = ${len(args)}")
    async with get_connection() as conn:
        row = await conn.fetchrow(
            _SELECT + "WHERE " + " AND ".join(conds) + " ORDER BY t.id DESC LIMIT 1", *args
        )
    return dict(row) if row else None


def lookup_pn(from_me: bool, alt_pn: str, chat_pn: str) -> str:
    """Number of the other side of a DM, for find_task (v1.25.64).

    chat_pn (the chat's own @lid resolved to a number) wins. Without it the
    sender's SenderAlt is used, but only for the other side's bubbles: on the
    owner's own bubble the sender is the owner, not the person investigated."""
    if chat_pn:
        return chat_pn
    return "" if from_me else (alt_pn or "")


async def find_task(chat_jid: str, alt_pn: str = "",
                    number_id: Optional[int] = None) -> Optional[dict]:
    """Open task for the number behind this DM on this Syne number, or None.
    Never raises."""
    try:
        phones = _open_phones if _open_phones is not None else await _refresh_open()
        if not phones:
            return None
        local = (chat_jid or "").split("@", 1)[0].split(":", 1)[0]
        for cand in (alt_pn, local):
            if cand and cand in phones:
                return await open_task_for(cand, number_id)
    except Exception as e:
        logger.warning("[wa_proxy] task lookup failed: %s: %s", type(e).__name__, e)
    return None


async def list_open(investigator_id: Optional[int] = None) -> list:
    sql = _SELECT + "WHERE t.status IN ('active', 'paused')"
    args: list = []
    if investigator_id is not None:
        sql += " AND t.investigator_user_id = $1"
        args.append(investigator_id)
    async with get_connection() as conn:
        rows = await conn.fetch(sql + " ORDER BY t.id", *args)
    return [dict(r) for r in rows]


async def create_task(phone: str, goal: str, prior_chat: str = "",
                      investigator_user_id: Optional[int] = None,
                      number_id: Optional[int] = None) -> dict:
    async with get_connection() as conn:
        row = await conn.fetchrow(
            "INSERT INTO wa_proxy_tasks (phone, chat_jid, goal, prior_chat, "
            "investigator_user_id, number_id) VALUES ($1, $2, $3, $4, $5, $6) RETURNING *",
            phone, jid_for(phone), goal, prior_chat or None, investigator_user_id, number_id,
        )
    _invalidate()
    return dict(row)


async def add_message(task_id: int, role: str, content: str) -> None:
    async with get_connection() as conn:
        await conn.execute(
            "INSERT INTO wa_proxy_messages (task_id, role, content) VALUES ($1, $2, $3)",
            task_id, role, content,
        )
        if role == "them":
            await conn.execute(
                "UPDATE wa_proxy_tasks SET last_inbound_at = NOW() WHERE id = $1", task_id
            )


async def history(task_id: int) -> list:
    async with get_connection() as conn:
        rows = await conn.fetch(
            "SELECT role, content, created_at FROM wa_proxy_messages "
            "WHERE task_id = $1 ORDER BY id",
            task_id,
        )
    return [dict(r) for r in rows]


async def set_status(task_id: int, status: str, summary: Optional[str] = None) -> None:
    ended = status in ("done", "stopped")
    async with get_connection() as conn:
        await conn.execute(
            "UPDATE wa_proxy_tasks SET status = $2, summary = COALESCE($3::text, summary), "
            "ended_at = CASE WHEN $4::boolean THEN NOW() ELSE ended_at END WHERE id = $1",
            task_id, status, summary, ended,
        )
    _invalidate()


# ── Model / delivery ─────────────────────────────────────────

async def _ask(channel: Any, system: str, user: str) -> str:
    provider = getattr(getattr(channel, "agent", None), "provider", None)
    if provider is None:
        raise RuntimeError("no LLM provider")
    resp = await provider.chat(
        messages=[
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=user),
        ],
        temperature=0.5,
    )
    return (resp.content or "").strip()


def _sender(channel: Any, task: dict) -> Any:
    """The WhatsApp channel of the task's own number. With the multi-number
    hub that is the investigator's number; None when it is not connected.
    A plain single channel (old setup, tests) sends itself."""
    hub = channel if hasattr(channel, "channel_for_number") else getattr(channel, "_hub", None)
    nid = task.get("number_id")
    if hub is not None and nid:
        return hub.channel_for_number(nid)
    if hub is not None:
        # number_id gone (the number was unpaired: ON DELETE SET NULL). A
        # family member's task must not go on from the owner's number; the
        # caller pauses it and tells them (review of v1.24.81).
        inv = task.get("investigator_user_id")
        if inv is not None and inv != getattr(hub, "_owner_user_id", None):
            return None
    return channel


async def _notify(channel: Any, text: str, task: Optional[dict] = None) -> None:
    """To the investigator's Telegram; the owner when unknown."""
    t = task or {}
    if t.get("investigator_platform") == "telegram" and t.get("investigator_platform_id"):
        from .registry import CHANNEL_TELEGRAM, get_channel
        fn = getattr(get_channel(CHANNEL_TELEGRAM), "notify_owner", None)
        if fn is not None:
            try:
                await fn(text, chat_id=int(t["investigator_platform_id"]))
                return
            except Exception as e:
                logger.warning("[wa_proxy] notice to investigator failed: %s", e)
    fn = getattr(channel, "_notify_owner", None)
    if fn is not None:
        await fn(text)


async def summarize(channel: Any, task_id: int) -> str:
    task = await get_task(task_id) or {}
    name = name_of(task)
    hist = await history(task_id)
    user = (
        f"Tujuan:\n{task.get('goal') or ''}\n\n"
        f"Percakapan sebelum tugas:\n{task.get('prior_chat') or '(tidak ada)'}\n\n"
        f"Percakapan selama tugas:\n{format_transcript(hist, name)}"
    )
    try:
        return await _ask(channel, SUMMARY_PROMPT.format(name=name), user) or "(resume kosong)"
    except Exception as e:
        logger.warning("[wa_proxy] summary failed: %s: %s", type(e).__name__, e)
        return f"(resume gagal dibuat: {type(e).__name__})\n\n{format_transcript(hist, name)}"


async def run_turn(channel: Any, task_id: int, humanize: bool = False) -> dict:
    """Let the model take the next step on an active task.

    humanize=True (answers to the other side) waits reply_delay() with
    "typing..." showing before sending; a turn the owner starts
    (start/resume) sends at once.

    Returns {"outcome": sent|wait|idle|escalated|done|send_failed|error|inactive|
    superseded, "detail": ...}.
    """
    lock = _locks.setdefault(task_id, asyncio.Lock())
    async with lock:
        task = await get_task(task_id)
        if not task or task["status"] != "active":
            return {"outcome": "inactive"}
        label = task_label(task)
        hist = await history(task_id)
        system, user = build_prompt(task, hist)
        try:
            raw = await _ask(channel, system, user)
        except Exception as e:
            logger.error("[wa_proxy] model call failed: %s: %s", type(e).__name__, e)
            await set_status(task_id, "paused")
            await _notify(channel, f"⚠️ {label}: model gagal dipanggil ({type(e).__name__}). "
                                   "Tugas dijeda sampai kamu minta lanjut.", task)
            return {"outcome": "error", "detail": f"{type(e).__name__}: {e}"}

        d = parse_decision(raw)
        if not d:
            d = {"escalate": "jawaban model tidak sesuai format, tidak ada yang dikirim"}
        if "escalate" in d:
            reason = d["escalate"] or "(tanpa alasan)"
            await set_status(task_id, "paused")
            await _notify(channel, f"⚠️ {label} berhenti dan butuh arahanmu:\n{reason}\n\n"
                                   "Aku tidak membalas di chat itu sampai kamu memberi arahan "
                                   "(lanjutkan dengan arahan, atau stop).", task)
            return {"outcome": "escalated", "detail": reason}

        result: dict = {"outcome": "wait" if "wait" in d else "idle", "detail": d.get("wait", "")}
        reply = d.get("reply", "")
        if reply and humanize:
            await _writing_pause(_sender(channel, task), task["chat_jid"], reply)
            # Stopped or paused meanwhile: send nothing.
            fresh = await get_task(task_id)
            if not fresh or fresh["status"] != "active":
                return {"outcome": "inactive"}
            # A new message came in meanwhile: this reply is stale, the
            # turn queued behind this lock answers with the full chat.
            if len(await history(task_id)) != len(hist):
                return {"outcome": "superseded", "detail": reply}
        if reply:
            _sending[task_id] = asyncio.current_task()
            sender = _sender(channel, task)
            if sender is None or not await sender.send_plain(task["chat_jid"], reply):
                await set_status(task_id, "paused")
                why = "nomor pengirim belum tersambung" if sender is None else "pesan gagal terkirim"
                await _notify(channel, f"⚠️ {label}: {why}, tugas dijeda.\n\n{reply}", task)
                return {"outcome": "send_failed", "detail": reply}
            await add_message(task_id, "me", reply)
            result = {"outcome": "sent", "detail": reply}
        if "done" in d:
            summary = d["done"] or await summarize(channel, task_id)
            await set_status(task_id, "done", summary)
            await _notify(channel, f"✅ {label} selesai.\n\n{summary}", task)
            result = {"outcome": "done", "detail": summary, "reply": reply}
        return result


# ── Inbound / background ─────────────────────────────────────

async def describe_image(channel: Any, image: Optional[dict], caption: str = "") -> str:
    """What a photo from the other side shows, read by image_analysis, or why
    it could not be read. Never raises: the chat goes on either way."""
    if not image:
        return "gagal dibaca: tidak terunduh"
    if image.get("error"):
        return f"gagal dibaca: {image['error']}"
    agent = getattr(channel, "agent", None)
    abilities = getattr(agent, "abilities", None) if agent is not None else None
    reg = abilities.get("image_analysis") if abilities is not None else None
    if reg is None or not getattr(reg, "enabled", True):
        return "gagal dibaca: image analysis tidak aktif"
    try:
        desc = await asyncio.wait_for(
            reg.instance.pre_process(
                "image",
                {"base64": image.get("base64", ""),
                 "mime_type": image.get("mime_type") or "image/jpeg"},
                caption or "",
                config=reg.config,
            ),
            timeout=IMAGE_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        logger.warning("[wa_proxy] image analysis timed out")
        return "gagal dibaca: vision terlalu lama"
    except Exception as e:
        logger.warning("[wa_proxy] image analysis failed: %s: %s", type(e).__name__, e)
        return f"gagal dibaca: {type(e).__name__}"
    desc = " ".join((desc or "").split())
    if not desc:
        return "gagal dibaca: hasil kosong"
    if len(desc) > IMAGE_NOTE_MAX:
        desc = desc[:IMAGE_NOTE_MAX] + "…"
    return f"isi gambar: {desc}"


async def handle_inbound(channel: Any, task: dict, chat_jid: str, text: str,
                         caption: str, media_kind: str,
                         image: Optional[dict] = None) -> None:
    """Store a message from the other side and answer it after a short pause.

    A paused task keeps the message (so the resume sees it) but does not
    answer. Never sends a 👀 receipt: the other side must see nothing
    unusual. ``image`` is the downloaded photo ({mime_type, base64}) or
    {error}; its content is read and stored with the bubble (v1.25.63).
    """
    body = (text or "").strip()
    if media_kind:
        tag = media_kind
        if media_kind == "image" and image is not None:
            tag = f"image, {await describe_image(channel, image, caption)}"
        body = f"[mengirim {tag}]" + (f" {caption}" if caption else "")
    if not body:
        return
    tid = task["id"]
    await add_message(tid, "them", body)
    cancel_draft(tid)  # the answer being drafted missed this bubble
    logger.info("[wa_proxy] #%s inbound from %s (%s): %s", tid, chat_jid, task["status"], body[:60])
    if task["status"] != "active":
        return
    tick = _ticks.get(tid, 0) + 1
    _ticks[tid] = tick
    t = asyncio.create_task(_debounced(channel, tid, tick))
    _bg.add(t)
    t.add_done_callback(_bg.discard)


async def _debounced(channel: Any, tid: int, tick: int) -> None:
    me = asyncio.current_task()
    try:
        await asyncio.sleep(DEBOUNCE_S)
        if _ticks.get(tid) != tick:
            return  # a newer bubble arrived; that one answers
        _drafts[tid] = me
        await run_turn(channel, tid, humanize=True)
    except asyncio.CancelledError:
        logger.info("[wa_proxy] #%s draft dropped: a new bubble came in", tid)
        return
    except Exception as e:
        logger.error("[wa_proxy] turn #%s failed: %s: %s", tid, type(e).__name__, e)
    finally:
        if _drafts.get(tid) is me:
            _drafts.pop(tid, None)
        if _sending.get(tid) is me:
            _sending.pop(tid, None)


async def sweep_idle(channel: Any) -> int:
    """Close active tasks whose other side has been silent for IDLE_DAYS."""
    async with get_connection() as conn:
        rows = await conn.fetch(
            _SELECT + "WHERE t.status = 'active' "
            "AND t.last_inbound_at < NOW() - make_interval(days => $1)",
            IDLE_DAYS,
        )
    for r in rows:
        task = dict(r)
        summary = await summarize(channel, task["id"])
        await set_status(task["id"], "done", summary)
        await _notify(channel, f"⏱️ {task_label(task)} ditutup: tidak ada "
                               f"balasan selama {IDLE_DAYS} hari.\n\n{summary}", task)
    return len(rows)


async def sweeper_loop(channel: Any) -> None:
    while True:
        try:
            await sweep_idle(channel)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("[wa_proxy] idle sweep failed: %s: %s", type(e).__name__, e)
        await asyncio.sleep(SWEEP_EVERY_S)
