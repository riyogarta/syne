"""WA proxy: Molt chats on WhatsApp as the owner to find something out.

Riyo, 17 Dec 2026. The owner gives a number and a goal on Telegram (tool
wa_proxy). For that number only, WhatsApp DMs are answered without the
trigger word and without the reply marker, by a separate prompt that writes
as Riyo under fixed limits. The ordinary chat session with that person is
not used, so nothing from it leaks into the persona and back.

A task is 'active' (answering), 'paused' (escalated to the owner: incoming
messages are kept but not answered) or ended ('done' / 'stopped').
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional

from ..db.connection import get_connection
from ..llm.provider import ChatMessage

logger = logging.getLogger("syne.wa_proxy")

OPEN_STATUSES = ("active", "paused")
IDLE_DAYS = 7          # no reply from the other side for this long: close
DEBOUNCE_S = 6.0       # people send several bubbles; answer them together
SWEEP_EVERY_S = 3600.0

_locks: dict[int, asyncio.Lock] = {}
_ticks: dict[int, int] = {}
_bg: set = set()
# Phones with an open task, so an ordinary DM costs no query. None = reload.
_open_phones: Optional[set] = None

_TAG_RE = re.compile(r"^[ \t]*(REPLY|WAIT|ESCALATE|DONE)[ \t]*:[ \t]?", re.MULTILINE)

SYSTEM_PROMPT = """Kamu sedang chat di WhatsApp sebagai Riyo, pemilik nomor ini, untuk menggali informasi. Tulis seperti Riyo sendiri yang mengetik.

Tugas dari Riyo:
{goal}

Aturan yang tidak boleh dilanggar:
1. Namamu Riyo. Kalau ditanya nama, jawab Riyo.
2. Ditanya lokasi, area, atau domisili: jawab hanya "area Park Serpong, Curug". Kalau diminta alamat lengkap (jalan, nomor rumah, share loc): ESCALATE.
3. Jangan memberi data pribadi lain: nomor lain, email, pekerjaan, keluarga, rekening, KTP, kode OTP. Kalau diminta: ESCALATE.
4. Kamu hanya bertanya dan mengumpulkan informasi. Jangan menyanggupi beli atau memesan, jangan transfer atau berjanji transfer, jangan menawar sampai sepakat, jangan menyetujui apa pun atas nama Riyo. Kalau lawan bicara minta keputusan, DP, pembayaran, atau kesepakatan: ESCALATE.
5. Ditanya apakah kamu bot, AI, atau robot: jangan mengaku dan jangan menyangkal. Alihkan ke topik dengan wajar. Kalau dia mendesak atau bertanya lagi dengan serius: ESCALATE.
6. Lawan bicara berkelakuan aneh, kasar, mengintimidasi, mengancam, atau mencurigakan (minta OTP, kirim tautan aneh, minta pindah aplikasi): ESCALATE.
7. Jangan mengarang fakta tentang Riyo. Kalau perlu jawaban yang tidak ada di tugas atau arahan Riyo: ESCALATE.
8. Baris "Arahan Riyo" di percakapan adalah perintah Riyo untukmu dan tidak terlihat oleh lawan bicara. Ikuti.

Gaya: bahasa chat WhatsApp yang sopan dan santai, pendek, satu atau dua pertanyaan per pesan. Tanpa markdown, tanpa daftar bernomor, emoji secukupnya. Ikuti cara lawan bicara menyapa (kak, pak, bu, gan).

Kalau semua yang dicari sudah terjawab, tutup dengan sopan tanpa janji membeli (REPLY), lalu DONE.

Format jawabanmu, tanpa teks lain di luar format ini:
REPLY: <pesan yang dikirim ke lawan bicara>
WAIT: <alasan> (belum perlu membalas, misalnya dia bilang tunggu sebentar atau pesan terakhir masih darimu)
ESCALATE: <alasan singkat untuk Riyo>
DONE: <resume untuk Riyo: semua informasi yang didapat, satu poin per baris, lalu yang belum terjawab>
REPLY boleh diikuti DONE. ESCALATE tidak boleh disertai REPLY."""

SUMMARY_PROMPT = (
    "Kamu membantu Riyo. Di bawah ini tujuan sebuah investigasi lewat WhatsApp "
    "dan percakapannya. Tulis resume untuk Riyo dalam bahasa Indonesia: "
    "informasi yang sudah didapat (satu poin pendek per baris, angka dan syarat "
    "apa adanya), lalu hal yang belum terjawab. Jangan mengarang. Tanpa pembuka."
)

_ROLE_LABEL = {
    "them": "Lawan bicara",
    "me": "Kamu (Riyo)",
    "owner": "Arahan Riyo untukmu (tidak terlihat lawan bicara)",
}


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


def format_transcript(hist: list) -> str:
    lines = [f"{_ROLE_LABEL.get(m['role'], m['role'])}: {m['content']}" for m in hist]
    return "\n".join(lines) or "(belum ada pesan)"


def build_prompt(task: dict, hist: list) -> tuple:
    system = SYSTEM_PROMPT.format(goal=(task.get("goal") or "").strip())
    prior = (task.get("prior_chat") or "").strip() or "(tidak ada)"
    user = (
        "Percakapan sebelum tugas ini dimulai (disalin Riyo, bisa dari screenshot):\n"
        f"{prior}\n\n"
        "Percakapan sejak tugas dimulai:\n"
        f"{format_transcript(hist)}\n\n"
        "Kalau belum ada pesan sama sekali, tulis pesan pembuka yang wajar sesuai tugas. "
        "Tulis langkah berikutnya, hanya dengan format yang ditentukan."
    )
    return system, user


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
        row = await conn.fetchrow("SELECT * FROM wa_proxy_tasks WHERE id = $1", task_id)
    return dict(row) if row else None


async def open_task_for(phone: str) -> Optional[dict]:
    async with get_connection() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM wa_proxy_tasks WHERE phone = $1 "
            "AND status IN ('active', 'paused') ORDER BY id DESC LIMIT 1",
            phone,
        )
    return dict(row) if row else None


async def find_task(chat_jid: str, alt_pn: str = "") -> Optional[dict]:
    """Open task for the number behind this DM, or None. Never raises."""
    try:
        phones = _open_phones if _open_phones is not None else await _refresh_open()
        if not phones:
            return None
        local = (chat_jid or "").split("@", 1)[0].split(":", 1)[0]
        for cand in (alt_pn, local):
            if cand and cand in phones:
                return await open_task_for(cand)
    except Exception as e:
        logger.warning("[wa_proxy] task lookup failed: %s: %s", type(e).__name__, e)
    return None


async def list_open() -> list:
    async with get_connection() as conn:
        rows = await conn.fetch(
            "SELECT * FROM wa_proxy_tasks WHERE status IN ('active', 'paused') ORDER BY id"
        )
    return [dict(r) for r in rows]


async def create_task(phone: str, goal: str, prior_chat: str = "") -> dict:
    async with get_connection() as conn:
        row = await conn.fetchrow(
            "INSERT INTO wa_proxy_tasks (phone, chat_jid, goal, prior_chat) "
            "VALUES ($1, $2, $3, $4) RETURNING *",
            phone, jid_for(phone), goal, prior_chat or None,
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


# ── Model ────────────────────────────────────────────────────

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


async def _notify(channel: Any, text: str) -> None:
    fn = getattr(channel, "_notify_owner", None)
    if fn is not None:
        await fn(text)


async def summarize(channel: Any, task_id: int) -> str:
    task = await get_task(task_id) or {}
    hist = await history(task_id)
    user = (
        f"Tujuan:\n{task.get('goal') or ''}\n\n"
        f"Percakapan sebelum tugas:\n{task.get('prior_chat') or '(tidak ada)'}\n\n"
        f"Percakapan selama tugas:\n{format_transcript(hist)}"
    )
    try:
        return await _ask(channel, SUMMARY_PROMPT, user) or "(resume kosong)"
    except Exception as e:
        logger.warning("[wa_proxy] summary failed: %s: %s", type(e).__name__, e)
        return f"(resume gagal dibuat: {type(e).__name__})\n\n{format_transcript(hist)}"


async def run_turn(channel: Any, task_id: int) -> dict:
    """Let the model take the next step on an active task.

    Returns {"outcome": sent|wait|idle|escalated|done|send_failed|error|inactive,
    "detail": ...}.
    """
    lock = _locks.setdefault(task_id, asyncio.Lock())
    async with lock:
        task = await get_task(task_id)
        if not task or task["status"] != "active":
            return {"outcome": "inactive"}
        label = f"WA proxy #{task_id} ({task['phone']})"
        system, user = build_prompt(task, await history(task_id))
        try:
            raw = await _ask(channel, system, user)
        except Exception as e:
            logger.error("[wa_proxy] model call failed: %s: %s", type(e).__name__, e)
            await set_status(task_id, "paused")
            await _notify(channel, f"⚠️ {label}: model gagal dipanggil ({type(e).__name__}). "
                                   "Tugas dijeda sampai kamu minta lanjut.")
            return {"outcome": "error", "detail": f"{type(e).__name__}: {e}"}

        d = parse_decision(raw)
        if not d:
            d = {"escalate": "jawaban model tidak sesuai format, tidak ada yang dikirim"}
        if "escalate" in d:
            reason = d["escalate"] or "(tanpa alasan)"
            await set_status(task_id, "paused")
            await _notify(channel, f"⚠️ {label} berhenti dan butuh arahanmu:\n{reason}\n\n"
                                   "Aku tidak membalas di chat itu sampai kamu memberi arahan "
                                   "(lanjutkan dengan arahan, atau stop).")
            return {"outcome": "escalated", "detail": reason}

        result: dict = {"outcome": "wait" if "wait" in d else "idle", "detail": d.get("wait", "")}
        reply = d.get("reply", "")
        if reply:
            if not await channel.send_plain(task["chat_jid"], reply):
                await set_status(task_id, "paused")
                await _notify(channel, f"⚠️ {label}: pesan gagal terkirim, tugas dijeda.\n\n{reply}")
                return {"outcome": "send_failed", "detail": reply}
            await add_message(task_id, "me", reply)
            result = {"outcome": "sent", "detail": reply}
        if "done" in d:
            summary = d["done"] or await summarize(channel, task_id)
            await set_status(task_id, "done", summary)
            await _notify(channel, f"✅ {label} selesai.\n\n{summary}")
            result = {"outcome": "done", "detail": summary, "reply": reply}
        return result


# ── Inbound / background ─────────────────────────────────────

async def handle_inbound(channel: Any, task: dict, chat_jid: str, text: str,
                         caption: str, media_kind: str) -> None:
    """Store a message from the other side and answer it after a short pause.

    A paused task keeps the message (so the owner's resume sees it) but does
    not answer. Never sends a 👀 receipt: the other side must see nothing
    unusual.
    """
    body = (text or "").strip()
    if media_kind:
        body = f"[mengirim {media_kind}]" + (f" {caption}" if caption else "")
    if not body:
        return
    tid = task["id"]
    await add_message(tid, "them", body)
    logger.info("[wa_proxy] #%s inbound from %s (%s): %s", tid, chat_jid, task["status"], body[:60])
    if task["status"] != "active":
        return
    tick = _ticks.get(tid, 0) + 1
    _ticks[tid] = tick
    t = asyncio.create_task(_debounced(channel, tid, tick))
    _bg.add(t)
    t.add_done_callback(_bg.discard)


async def _debounced(channel: Any, tid: int, tick: int) -> None:
    try:
        await asyncio.sleep(DEBOUNCE_S)
        if _ticks.get(tid) != tick:
            return  # a newer bubble arrived; that one answers
        await run_turn(channel, tid)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.error("[wa_proxy] turn #%s failed: %s: %s", tid, type(e).__name__, e)


async def sweep_idle(channel: Any) -> int:
    """Close active tasks whose other side has been silent for IDLE_DAYS."""
    async with get_connection() as conn:
        rows = await conn.fetch(
            "SELECT id, phone FROM wa_proxy_tasks WHERE status = 'active' "
            "AND last_inbound_at < NOW() - make_interval(days => $1)",
            IDLE_DAYS,
        )
    for r in rows:
        summary = await summarize(channel, r["id"])
        await set_status(r["id"], "done", summary)
        await _notify(channel, f"⏱️ WA proxy #{r['id']} ({r['phone']}) ditutup: tidak ada "
                               f"balasan selama {IDLE_DAYS} hari.\n\n{summary}")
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
