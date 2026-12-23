"""wa_proxy tool: WhatsApp investigation tasks for the owner and family.

Riyo, 17 Dec 2026. The chatting itself lives in communication/wa_proxy.py;
this tool starts, resumes, stops and lists tasks. Since v1.24.81 a task runs
from the caller's own WhatsApp number (their primary unless from_number
names another) and reports to the caller's Telegram. Family see and steer
only their own tasks; the owner sees all.
"""

from __future__ import annotations

import logging

from ..communication import wa_numbers as wn
from ..communication import wa_proxy as wp
from ..security import TOOL_PERMISSIONS

logger = logging.getLogger("syne.tools.wa_proxy")

ALLOWED_LEVELS = ("owner", "family")


def caller_error(caller: dict, access_level: str, chat_type: str = "") -> str:
    """'' when this caller may run investigations here, else the error."""
    if (access_level or "public") not in ALLOWED_LEVELS:
        return "Error: wa_proxy hanya untuk owner dan keluarga."
    if chat_type == "group":
        return "Error: wa_proxy hanya bisa dipakai di chat pribadi."
    if not (caller or {}).get("id") or (caller or {}).get("platform") != "telegram":
        return ("Error: jalankan investigasi dari DM Telegram, karena laporan dan "
                "eskalasinya dikirim ke Telegram-mu.")
    return ""


def _hub():
    try:
        from ..communication.wa_hub import get_hub
    except ImportError:  # neonize missing
        return None
    return get_hub()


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
        return f"Dijeda, butuh arahanmu: {detail}"
    if out == "done":
        sent = res.get("reply")
        head = f"Pesan penutup terkirim:\n{sent}\n\n" if sent else ""
        return f"{head}Tugas selesai. Resume:\n{detail}"
    if out == "send_failed":
        return f"Pesan gagal terkirim, tugas dijeda:\n{detail}"
    if out == "error":
        return f"Model gagal dipanggil, tugas dijeda: {detail}"
    return "Tugas tidak aktif, tidak ada yang dijalankan."


async def _resolve(phone: str, task_id, scope) -> dict | None:
    try:
        tid = int(task_id or 0)
    except (TypeError, ValueError):
        tid = 0
    if tid:
        task = await wp.get_task(tid)
        if task and scope is not None and task.get("investigator_user_id") != scope:
            return None
        return task
    if phone:
        return await wp.open_task_for(wp.normalize_phone(phone), None, scope)
    return None


async def wa_proxy_handler(
    action: str,
    phone: str = "",
    goal: str = "",
    prior_chat: str = "",
    note: str = "",
    task_id: int = 0,
    from_number: str = "",
    _caller: dict | None = None,
    _access_level: str = "public",
    _chat_type: str = "",
    **_kw,
) -> str:
    caller = dict(_caller or {})
    err = caller_error(caller, _access_level, _chat_type)
    if err:
        return err
    scope = None if _access_level == "owner" else caller["id"]
    name = caller.get("display_name") or caller.get("name") or wp.DEFAULT_NAME
    action = (action or "").strip().lower()

    if action == "list" or (action == "status" and not phone and not task_id):
        tasks = await wp.list_open(scope)
        if not tasks:
            return "Tidak ada tugas WA proxy yang terbuka."
        return "\n".join(
            f"#{t['id']} {t['phone']} via +{t.get('number_phone') or '?'} "
            f"({t.get('investigator_name') or '?'}) [{t['status']}] "
            f"mulai {t['created_at']:%Y-%m-%d %H:%M}: {(t['goal'] or '')[:80]}"
            for t in tasks
        )

    if action == "status":
        task = await _resolve(phone, task_id, scope)
        if not task:
            return "Error: tugas tidak ditemukan."
        hist = await wp.history(task["id"])
        tail = wp.format_transcript(hist[-30:], wp.name_of(task))
        summary = f"\n\nResume:\n{task['summary']}" if task.get("summary") else ""
        return (f"{wp.task_label(task)} [{task['status']}]\nTujuan: {task['goal']}\n\n"
                f"Percakapan:\n{tail}{summary}")

    hub = _hub()

    if action == "start":
        p = wp.normalize_phone(phone)
        if len(p) < 9:
            return "Error: nomor WhatsApp tidak valid."
        if not (goal or "").strip():
            return "Error: goal (tujuan investigasi) wajib diisi."
        if hub is None:
            return "Error: WhatsApp tidak aktif di server ini."
        numbers = [n for n in await wn.list_for_user(caller["id"]) if n.get("status") == "active"]
        if not numbers:
            return ("Error: kamu belum punya nomor WhatsApp yang terpasang di Syne. "
                    "Pasang dulu lewat /wapair.")
        num = wn.choose_number(numbers, from_number)
        if num is None:
            return f"Error: {from_number} bukan nomor WhatsApp-mu di Syne (lihat /wapair)."
        if num["phone"] == p:
            return "Error: tidak bisa menginvestigasi nomormu sendiri."
        _ch = hub.channel_for_number(num["id"])
        if _ch is None or not getattr(_ch, "_online", True):
            return f"Error: nomor +{num['phone']} belum tersambung. Cek /wapair."
        existing = await wp.open_task_for(p, num["id"])
        if existing:
            return (f"Error: {p} sudah punya tugas terbuka #{existing['id']} "
                    f"[{existing['status']}] dari nomor ini. Pakai resume atau stop.")
        task = await wp.create_task(p, goal.strip(), (prior_chat or "").strip(),
                                    caller["id"], num["id"])
        res = await wp.run_turn(hub, task["id"])
        return f"Tugas WA proxy #{task['id']} untuk {p} dimulai dari +{num['phone']}.\n{_describe(res)}"

    if action == "resume":
        task = await _resolve(phone, task_id, scope)
        if not task or task["status"] not in wp.OPEN_STATUSES:
            return "Error: tidak ada tugas terbuka untuk dilanjutkan."
        if hub is None:
            return "Error: WhatsApp tidak aktif di server ini."
        if (prior_chat or "").strip():
            await wp.add_message(task["id"], "owner",
                                 f"Salinan chat terbaru dari {name}:\n" + prior_chat.strip())
        if (note or "").strip():
            await wp.add_message(task["id"], "owner", note.strip())
        await wp.set_status(task["id"], "active")
        res = await wp.run_turn(hub, task["id"])
        return f"Tugas #{task['id']} dilanjutkan.\n{_describe(res)}"

    if action == "stop":
        task = await _resolve(phone, task_id, scope)
        if not task or task["status"] not in wp.OPEN_STATUSES:
            return "Error: tidak ada tugas terbuka untuk dihentikan."
        if hub is not None:
            summary = await wp.summarize(hub, task["id"])
        else:
            summary = "(WhatsApp tidak aktif, resume tidak dibuat)"
        await wp.set_status(task["id"], "stopped", summary)
        return (f"Tugas #{task['id']} ({task['phone']}) dihentikan, chat itu kembali ke kamu.\n\n"
                f"Resume:\n{summary}")

    return "Error: action harus start, resume, stop, status, atau list."


WA_PROXY_TOOL = {
    "name": "wa_proxy",
    "description": (
        "Owner and family. WhatsApp investigation proxy: {agent} chats from the caller's OWN "
        "WhatsApp number (paired with /wapair; their primary unless from_number names another) "
        "AS the caller, with one number to find something out, without trigger word or reply "
        "marker. Limits: no deals/payments, never admits being a bot; personal questions (name, "
        "location, address, age, birth date, ...) are not answered but escalated to the caller "
        "with advice and a suggested answer. Reports go to the caller's Telegram: when done, "
        "when it needs a decision (escalation pauses the task) or after 7 days without reply. "
        "start = new task (phone, goal; when continuing a chat that already began, put the "
        "earlier conversation in prior_chat, one line per bubble labelled with the caller's "
        "name or 'Lawan bicara:', transcribed from the pasted text or screenshot). "
        "resume = continue a paused/active task (note = the caller's direction, e.g. the answer "
        "to give; prior_chat = newer chat the caller copied). stop = caller takes over, returns "
        "a summary. status = one task's transcript (phone or task_id) or all open tasks; "
        "list = open tasks."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["start", "resume", "stop", "status", "list"]},
            "phone": {"type": "string", "description": "WhatsApp number to investigate, e.g. 08980500114 or 628980500114"},
            "goal": {"type": "string", "description": "start: what to find out, in the caller's words plus any facts {agent} may share"},
            "prior_chat": {"type": "string", "description": "Earlier conversation, labelled per speaker"},
            "note": {"type": "string", "description": "resume: the caller's direction"},
            "task_id": {"type": "integer", "description": "Task id instead of phone"},
            "from_number": {"type": "string", "description": "start: which of the caller's own numbers to chat from (phone or label); omit for the primary"},
        },
        "required": ["action"],
    },
    "handler": wa_proxy_handler,
    "permission": TOOL_PERMISSIONS.get("wa_proxy", 0o660),
}


def wa_proxy_tool(agent_name: str = "") -> dict:
    """WA_PROXY_TOOL with the agent's own name (identity.name) filled in,
    so the description never carries another install's agent name."""
    import copy
    name = (agent_name or "").strip() or "the assistant"
    params = copy.deepcopy(WA_PROXY_TOOL["parameters"])
    goal = params["properties"]["goal"]
    goal["description"] = goal["description"].replace("{agent}", name)
    return {**WA_PROXY_TOOL,
            "description": WA_PROXY_TOOL["description"].replace("{agent}", name),
            "parameters": params}
