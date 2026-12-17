"""WA proxy per investigator (v1.24.81, Riyo 17 Dec 2026)."""

import asyncio
from types import SimpleNamespace

from syne.communication import wa_proxy as wp
from syne.tools import wa_proxy as tool

AGHA = {"id": 12, "name": "Gamitra", "display_name": "Agha", "platform": "telegram",
        "platform_id": "41005565"}


def test_caller_checks():
    assert tool.caller_error(AGHA, "family") == ""
    assert tool.caller_error(AGHA, "owner") == ""
    assert tool.caller_error(AGHA, "public")
    assert tool.caller_error(AGHA, "family", "group")
    assert tool.caller_error({"id": 5, "platform": "whatsapp"}, "family")
    assert tool.caller_error({}, "owner")


def test_model_cannot_pose_as_another_caller():
    # _caller comes from the registry; with no caller at all nothing runs.
    out = asyncio.run(tool.wa_proxy_handler(action="list", _access_level="owner"))
    assert out.startswith("Error")


def test_start_needs_a_paired_number(monkeypatch):
    async def none(uid):
        return []
    monkeypatch.setattr(tool.wn, "list_for_user", none)
    monkeypatch.setattr(tool, "_hub", lambda: SimpleNamespace(channel_for_number=lambda i: None))
    out = asyncio.run(tool.wa_proxy_handler(action="start", phone="08980500114", goal="x",
                                            _caller=AGHA, _access_level="family"))
    assert "/wapair" in out and out.startswith("Error")


def test_start_rejects_a_number_that_is_not_yours(monkeypatch):
    async def nums(uid):
        return [{"id": 2, "phone": "628118991524", "is_primary": True, "status": "active"}]
    monkeypatch.setattr(tool.wn, "list_for_user", nums)
    monkeypatch.setattr(tool, "_hub", lambda: SimpleNamespace(channel_for_number=lambda i: object()))
    out = asyncio.run(tool.wa_proxy_handler(action="start", phone="0898000111", goal="x",
                                            from_number="08111681624",
                                            _caller=AGHA, _access_level="family"))
    assert "bukan nomor WhatsApp-mu" in out


def test_family_sees_only_own_tasks(monkeypatch):
    seen = {}

    async def list_open(scope=None):
        seen["scope"] = scope
        return []
    monkeypatch.setattr(tool.wp, "list_open", list_open)
    asyncio.run(tool.wa_proxy_handler(action="list", _caller=AGHA, _access_level="family"))
    assert seen["scope"] == 12
    asyncio.run(tool.wa_proxy_handler(action="list", _caller=AGHA, _access_level="owner"))
    assert seen["scope"] is None


def test_sender_is_the_task_number():
    agha_ch = object()
    hub = SimpleNamespace(channel_for_number=lambda nid: agha_ch if nid == 2 else None)
    assert wp._sender(hub, {"number_id": 2}) is agha_ch
    assert wp._sender(hub, {"number_id": 9}) is None
    chan = SimpleNamespace(_hub=hub)
    assert wp._sender(chan, {"number_id": 2}) is agha_ch
    plain = SimpleNamespace()
    assert wp._sender(plain, {"number_id": 2}) is plain


def test_notice_goes_to_investigator(monkeypatch):
    sent = []

    class TG:
        async def notify_owner(self, text, chat_id=None):
            sent.append((chat_id, text))
    from syne.communication import registry
    monkeypatch.setattr(registry, "get_channel", lambda name: TG())
    task = {"investigator_platform": "telegram", "investigator_platform_id": "41005565"}
    asyncio.run(wp._notify(SimpleNamespace(), "halo", task))
    assert sent == [(41005565, "halo")]


def test_label_shows_sending_number():
    assert wp.task_label({"id": 3, "phone": "62898", "number_phone": "62811"}) == "WA proxy #3 (62898 via +62811)"


def test_migration_80():
    from pathlib import Path
    from syne.db.migrations import CURRENT_SCHEMA_VERSION
    assert CURRENT_SCHEMA_VERSION >= 80
    sql = Path(__file__).resolve().parents[1].joinpath("syne/db/schema.sql").read_text()
    assert "investigator_user_id" in sql and "idx_wa_proxy_one_open_number" in sql
    assert "CREATE UNIQUE INDEX IF NOT EXISTS idx_wa_proxy_one_open ON" not in sql
