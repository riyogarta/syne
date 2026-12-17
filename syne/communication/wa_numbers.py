"""WhatsApp numbers per user (v1.24.78, Riyo 17 Dec 2026).

Each paired WhatsApp number belongs to one Syne user: the users row of that
person's Telegram account. A user may own several numbers; exactly one of
them is primary (partial unique index idx_wa_numbers_one_primary).

The whatsmeow session itself stays in whatsmeow_device. device_jid points at
that row (e.g. 628111681624:54@s.whatsapp.net) so the channel can resume that
exact device with container.GetDevice(jid) instead of whatsmeow's
GetFirstDevice, which would hand every client the same session.
"""

from __future__ import annotations

import re
from typing import Optional

from ..db.connection import get_connection

_COLS = "id, user_id, phone, device_jid, label, is_primary, status, created_at, updated_at"


# ── Pure helpers ─────────────────────────────────────────────

def normalize_phone(raw: str) -> str:
    """Digits only, Indonesian local form (08..., 8...) turned into 62..."""
    digits = re.sub(r"\D", "", str(raw or ""))
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    elif digits.startswith("8"):
        digits = "62" + digits
    return digits


def device_parts(device_jid: str) -> tuple:
    """'628111681624:54@s.whatsapp.net' -> ('628111681624', 54, 's.whatsapp.net').

    Empty or unparseable input gives ('', 0, '').
    """
    raw = (device_jid or "").strip()
    if not raw or "@" not in raw:
        return "", 0, ""
    user, _, server = raw.partition("@")
    phone, _, dev = user.partition(":")
    try:
        device = int(dev) if dev else 0
    except ValueError:
        return "", 0, ""
    if not phone.isdigit():
        return "", 0, ""
    return phone, device, server


def choose_number(numbers: list, hint: str = "") -> Optional[dict]:
    """The number to act from.

    With a hint (phone, id or label) only a number that matches it is
    returned, None otherwise: a named number that is not the user's must
    never fall back to another one. Without a hint: the primary, else the
    oldest.
    """
    if not numbers:
        return None
    h = str(hint or "").strip()
    if h:
        hp = normalize_phone(h)
        for n in numbers:
            if hp and n.get("phone") == hp:
                return n
            if str(n.get("id")) == h:
                return n
            if (n.get("label") or "").strip().lower() == h.lower():
                return n
        return None
    for n in numbers:
        if n.get("is_primary"):
            return n
    return numbers[0]


# ── Storage ──────────────────────────────────────────────────

async def list_for_user(user_id: int) -> list:
    async with get_connection() as conn:
        rows = await conn.fetch(
            f"SELECT {_COLS} FROM wa_numbers WHERE user_id = $1 "
            "ORDER BY is_primary DESC, id",
            user_id,
        )
    return [dict(r) for r in rows]


async def list_active() -> list:
    """Every active number with its owner's identity, oldest first."""
    async with get_connection() as conn:
        rows = await conn.fetch(
            "SELECT n.id, n.user_id, n.phone, n.device_jid, n.label, n.is_primary, "
            "n.status, u.name AS user_name, u.display_name AS user_display_name, "
            "u.platform AS user_platform, u.platform_id AS user_platform_id, "
            "u.access_level AS user_access_level "
            "FROM wa_numbers n JOIN users u ON u.id = n.user_id "
            "WHERE n.status = 'active' ORDER BY n.id"
        )
    return [dict(r) for r in rows]


async def get(number_id: int) -> Optional[dict]:
    async with get_connection() as conn:
        row = await conn.fetchrow(f"SELECT {_COLS} FROM wa_numbers WHERE id = $1", number_id)
    return dict(row) if row else None


async def get_by_phone(phone: str) -> Optional[dict]:
    async with get_connection() as conn:
        row = await conn.fetchrow(
            f"SELECT {_COLS} FROM wa_numbers WHERE phone = $1", normalize_phone(phone)
        )
    return dict(row) if row else None


async def get_primary(user_id: int) -> Optional[dict]:
    return choose_number(await list_for_user(user_id))


async def owner_of(phone: str) -> Optional[dict]:
    """The users row that owns this number, or None."""
    async with get_connection() as conn:
        row = await conn.fetchrow(
            "SELECT u.id, u.name, u.display_name, u.platform, u.platform_id, u.access_level "
            "FROM wa_numbers n JOIN users u ON u.id = n.user_id WHERE n.phone = $1",
            normalize_phone(phone),
        )
    return dict(row) if row else None


async def add(user_id: int, phone: str, device_jid: Optional[str] = None,
              label: Optional[str] = None) -> dict:
    """Register (or re-activate) a number for a user.

    The first number of a user becomes primary. Raises ValueError when the
    number already belongs to someone else.
    """
    p = normalize_phone(phone)
    if len(p) < 9:
        raise ValueError(f"invalid phone {phone!r}")
    async with get_connection() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                f"SELECT {_COLS} FROM wa_numbers WHERE phone = $1 FOR UPDATE", p
            )
            if row is not None:
                if row["user_id"] != user_id:
                    raise ValueError(f"number {p} belongs to another user")
                row = await conn.fetchrow(
                    "UPDATE wa_numbers SET device_jid = COALESCE($2, device_jid), "
                    "label = COALESCE($3, label), status = 'active', updated_at = NOW() "
                    f"WHERE id = $1 RETURNING {_COLS}",
                    row["id"], device_jid, label,
                )
                return dict(row)
            has_primary = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM wa_numbers WHERE user_id = $1 AND is_primary)",
                user_id,
            )
            row = await conn.fetchrow(
                "INSERT INTO wa_numbers (user_id, phone, device_jid, label, is_primary) "
                f"VALUES ($1, $2, $3, $4, $5) RETURNING {_COLS}",
                user_id, p, device_jid, label, not has_primary,
            )
    return dict(row)


async def set_device(number_id: int, device_jid: str) -> None:
    async with get_connection() as conn:
        await conn.execute(
            "UPDATE wa_numbers SET device_jid = $2, updated_at = NOW() WHERE id = $1",
            number_id, device_jid,
        )


async def set_primary(user_id: int, number_id: int) -> bool:
    """Make one of the user's numbers primary. False if it is not theirs."""
    async with get_connection() as conn:
        async with conn.transaction():
            ok = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM wa_numbers WHERE id = $1 AND user_id = $2)",
                number_id, user_id,
            )
            if not ok:
                return False
            await conn.execute(
                "UPDATE wa_numbers SET is_primary = false, updated_at = NOW() "
                "WHERE user_id = $1 AND is_primary AND id <> $2",
                user_id, number_id,
            )
            await conn.execute(
                "UPDATE wa_numbers SET is_primary = true, updated_at = NOW() WHERE id = $1",
                number_id,
            )
    return True


async def remove(user_id: int, number_id: int) -> Optional[dict]:
    """Delete one of the user's numbers; the oldest remaining becomes primary
    when the primary was removed. Returns the deleted row or None."""
    async with get_connection() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                f"DELETE FROM wa_numbers WHERE id = $1 AND user_id = $2 RETURNING {_COLS}",
                number_id, user_id,
            )
            if row is None:
                return None
            if row["is_primary"]:
                await conn.execute(
                    "UPDATE wa_numbers SET is_primary = true, updated_at = NOW() WHERE id = ("
                    "SELECT id FROM wa_numbers WHERE user_id = $1 ORDER BY id LIMIT 1)",
                    user_id,
                )
    return dict(row)


async def set_status(number_id: int, status: str) -> None:
    """'active' or 'disabled' (session gone; /wapair re-activates it)."""
    async with get_connection() as conn:
        await conn.execute(
            "UPDATE wa_numbers SET status = $2, updated_at = NOW() WHERE id = $1",
            number_id, status,
        )


# ── /wapair (v1.24.80) ───────────────────────────────────────

WAPAIR_LEVELS = ("owner", "family")


def wapair_check(access_level: str, chat_type: str) -> str:
    """'' when this user may use /wapair here, else the message to show."""
    if (access_level or "public") not in WAPAIR_LEVELS:
        return "⚠️ /wapair is for the owner and family only."
    if chat_type != "private":
        return "⚠️ Use /wapair in a private chat (DM) with the bot."
    return ""


_PHONE_RE = re.compile(r"\+?[\d\s\-().]{9,24}")


def looks_like_phone(text: str) -> bool:
    """True when a whole message is a phone number (v1.24.83): digits with
    the usual separators, 10 to 15 digits after normalize_phone."""
    t = (text or "").strip()
    if not _PHONE_RE.fullmatch(t):
        return False
    return 10 <= len(normalize_phone(t)) <= 15


def wapair_menu(numbers: list, live=frozenset()) -> tuple:
    """(text, rows of (label, callback_data)) for the /wapair menu."""
    if numbers:
        lines = ["Your WhatsApp numbers on Syne:"]
        for n in numbers:
            tag = " ⭐ primary" if n.get("is_primary") else ""
            if n.get("status") != "active":
                st = "inactive, pair again"
            elif n["id"] in live:
                st = "connected"
            else:
                st = "not connected"
            lines.append(f"• +{n['phone']}{tag} ({st})")
    else:
        lines = ["None of your WhatsApp numbers is paired with Syne yet."]
    lines += ["", "Pair a number: QR (scan it from another screen) or code "
              "(8 letters, works on a single phone)."]
    rows = [[("➕ Pair (QR)", "wapair:qr"), ("🔢 Pair (code)", "wapair:code")]]
    for n in numbers:
        row = []
        if not n.get("is_primary"):
            row.append((f"⭐ Set primary {n['phone']}", f"wapair:primary:{n['id']}"))
        row.append((f"🗑 Unpair {n['phone']}", f"wapair:del:{n['id']}"))
        rows.append(row)
    return "\n".join(lines), rows
