"""wa_proxy tool: the owner's handle on WhatsApp investigation tasks.

Riyo, 17 Dec 2026. The chatting itself lives in communication/wa_proxy.py;
this tool starts, resumes, stops and lists tasks from the owner's chat.
"""

from __future__ import annotations

import logging

from ..communication import wa_proxy as wp
from ..communication.registry import CHANNEL_WHATSAPP, get_channel
from ..security import TOOL_PERMISSIONS

logger = logging.getLogger("syne.tools.wa_proxy")


def _describe(res: dict) -> str:
    out = res.get("outcome")
    detail = res.get("detail") or ""
    if out == "sent":
        return f"Pesan terkirim:\n{detail}"
    if out == "wait":
        return f"Belum ada yang dikirim, menunggu lawan bicara ({detail})."
    if out == "idle":
        return "Belum ada yang dikirim, menunggu lawan bicara."
    if out == "escalated":
        return f"Dijeda, butuh arahan owner: {detail}"
    if out == "done":
        sent = res.get("reply")
        head = f"Pesan penutup terkirim:\n{sent}\n\n" if sent else ""
        return f"{head}Tugas selesai. Resume:\n{detail}"
    if out == "send_failed":
        return f"Pesan gagal terkirim, tugas dijeda:\n{detail}"
    if out == "error":
        return f"Model gagal dipanggil, tugas dijeda: {detail}"
    return "Tugas tidak aktif, tidak ada yang dijalankan."


async def _resolve(phone: str, task_id) -> dict | None:
    try:
        tid = int(task_id or 0)
    except (TypeError, ValueError):
        tid = 0
    if tid:
        return await wp.get_task(tid)
    if phone:
        return await wp.open_task_for(wp.normalize_phone(phone))
    return None


async def wa_proxy_handler(
    action: str,
    phone: str = "",
    goal: str = "",
    prior_chat: str = "",
    note: str = "",
    task_id: int = 0,
    **_kw,
) -> str:
    action = (action or "").strip().lower()

    if action == "list" or (action == "status" and not phone and not task_id):
        tasks = await wp.list_open()
        if not tasks:
            return "Tidak ada tugas WA proxy yang terbuka."
        return "\n".join(
            f"#{t['id']} {t['phone']} [{t['status']}] mulai {t['created_at']:%Y-%m-%d %H:%M}: "
            f"{(t['goal'] or '')[:80]}"
            for t in tasks
        )

    if action == "status":
        task = await _resolve(phone, task_id)
        if not task:
            return "Error: tugas tidak ditemukan."
        hist = await wp.history(task["id"])
        tail = wp.format_transcript(hist[-30:])
        summary = f"\n\nResume:\n{task['summary']}" if task.get("summary") else ""
        return (f"#{task['id']} {task['phone']} [{task['status']}]\nTujuan: {task['goal']}\n\n"
                f"Percakapan:\n{tail}{summary}")

    channel = get_channel(CHANNEL_WHATSAPP)

    if action == "start":
        p = wp.normalize_phone(phone)
        if len(p) < 9:
            return "Error: nomor WhatsApp tidak valid."
        if not (goal or "").strip():
            return "Error: goal (tujuan investigasi) wajib diisi."
        if channel is None or not hasattr(channel, "send_plain"):
            return "Error: WhatsApp tidak terhubung."
        existing = await wp.open_task_for(p)
        if existing:
            return (f"Error: nomor {p} sudah punya tugas terbuka #{existing['id']} "
                    f"[{existing['status']}]. Pakai resume atau stop.")
        task = await wp.create_task(p, goal.strip(), (prior_chat or "").strip())
        res = await wp.run_turn(channel, task["id"])
        return f"Tugas WA proxy #{task['id']} untuk {p} dimulai.\n{_describe(res)}"

    if action == "resume":
        task = await _resolve(phone, task_id)
        if not task or task["status"] not in wp.OPEN_STATUSES:
            return "Error: tidak ada tugas terbuka untuk dilanjutkan."
        if channel is None or not hasattr(channel, "send_plain"):
            return "Error: WhatsApp tidak terhubung."
        if (prior_chat or "").strip():
            await wp.add_message(task["id"], "owner",
                                 "Salinan chat terbaru dari Riyo:\n" + prior_chat.strip())
        if (note or "").strip():
            await wp.add_message(task["id"], "owner", note.strip())
        await wp.set_status(task["id"], "active")
        res = await wp.run_turn(channel, task["id"])
        return f"Tugas #{task['id']} dilanjutkan.\n{_describe(res)}"

    if action == "stop":
        task = await _resolve(phone, task_id)
        if not task or task["status"] not in wp.OPEN_STATUSES:
            return "Error: tidak ada tugas terbuka untuk dihentikan."
        if channel is not None:
            summary = await wp.summarize(channel, task["id"])
        else:
            summary = "(WhatsApp tidak terhubung, resume tidak dibuat)"
        await wp.set_status(task["id"], "stopped", summary)
        return (f"Tugas #{task['id']} ({task['phone']}) dihentikan, chat itu kembali ke owner.\n\n"
                f"Resume:\n{summary}")

    return "Error: action harus start, resume, stop, status, atau list."


WA_PROXY_TOOL = {
    "name": "wa_proxy",
    "description": (
        "Owner only. WhatsApp investigation proxy: Molt chats on the owner's WhatsApp AS the "
        "owner (Riyo) with one number to find something out, without trigger word or reply "
        "marker, under fixed limits (name Riyo, location only 'area Park Serpong, Curug', no "
        "deals/payments, never admits being a bot), and reports to Telegram when done, when it "
        "needs a decision (escalation pauses the task) or after 7 days without reply. "
        "start = new task (phone, goal; when continuing a chat that already began, put the "
        "earlier conversation in prior_chat, one line per bubble labelled 'Riyo:' or "
        "'Lawan bicara:', transcribed from the pasted text or screenshot). "
        "resume = continue a paused/active task (note = the owner's direction to follow; "
        "prior_chat = newer chat the owner copied). stop = owner takes over, returns a summary. "
        "status = one task's transcript (phone or task_id) or all open tasks; list = open tasks."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["start", "resume", "stop", "status", "list"]},
            "phone": {"type": "string", "description": "WhatsApp number, e.g. 08980500114 or 628980500114"},
            "goal": {"type": "string", "description": "start: what to find out, in the owner's words plus any facts Molt may share"},
            "prior_chat": {"type": "string", "description": "Earlier conversation, labelled per speaker"},
            "note": {"type": "string", "description": "resume: the owner's direction"},
            "task_id": {"type": "integer", "description": "Task id instead of phone"},
        },
        "required": ["action"],
    },
    "handler": wa_proxy_handler,
    "permission": TOOL_PERMISSIONS.get("wa_proxy", 0o600),
}
