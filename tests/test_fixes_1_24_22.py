"""v1.24.22: scheduler platform, reaction reply only on own messages, node id length."""
import asyncio
import inspect
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def test_schema_has_scheduler_platform():
    assert "ALTER TABLE scheduled_tasks ADD COLUMN IF NOT EXISTS platform" in (
        ROOT / "syne/db/schema.sql").read_text()


def test_whatsapp_dm_reminder_targets_that_dm(monkeypatch):
    from syne.tools import scheduler as S
    seen = {}

    async def fake_create(**kw):
        seen.update(kw)
        return {"success": True, "task": {"id": 1, "name": "x", "next_run": None}}
    monkeypatch.setattr(S, "create_task", fake_create, raising=False)
    import syne.scheduler as core
    monkeypatch.setattr(core, "create_task", fake_create)
    S.set_current_user(628123, "whatsapp")
    S.set_current_chat("628123@s.whatsapp.net", "direct")
    src = inspect.getsource(S)
    assert '_current_platform.get() != "telegram"' in src
    assert "platform=_current_platform.get()" in src
    assert S._current_platform.get() == "whatsapp"
    S.set_current_user(1)
    assert S._current_platform.get() == "telegram"


def test_scheduler_callback_platform():
    from syne import main
    sig = inspect.signature(main._scheduler_callback)
    assert sig.parameters["platform"].default == "telegram"
    src = inspect.getsource(main._scheduler_callback)
    assert 'platform="{deliver_platform}"' in src
    from syne.communication.telegram import TelegramChannel
    s2 = inspect.getsource(TelegramChannel.process_scheduled_message)
    assert "get_user(platform, str(chat_id))" in s2
    assert "echo_response and tg" in s2


def test_reaction_reply_only_on_own_message(monkeypatch):
    from syne.communication.telegram import TelegramChannel
    import syne.sent_ids as sid
    ch = TelegramChannel.__new__(TelegramChannel)

    async def none(*a):
        return None

    async def some(*a):
        return "hi"
    monkeypatch.setattr(sid, "lookup_sent_preview", none)
    assert asyncio.run(ch._is_own_message(-100, 5)) is False
    monkeypatch.setattr(sid, "lookup_sent_preview", some)
    assert asyncio.run(ch._is_own_message(-100, 5)) is True
    src = inspect.getsource(TelegramChannel._handle_reaction_update)
    assert "fixed and await self._is_own_message(chat.id, message_id)" in src


def test_node_id_short_enough_for_buttons():
    src = (ROOT / "syne/gateway/server.py").read_text()
    assert '[:24] or "node"' in src
    longest = "nodes:revoke_confirm:" + "x" * 24 + "-" + "a" * 8
    assert len(longest.encode()) <= 64
    for p in ("syne/cli/cmd_node.py", "syne/cli/cmd_init.py"):
        assert "Access: public" in (ROOT / p).read_text()


def test_whatsapp_task_runs_as_whatsapp_user(monkeypatch):
    import syne.db.models as models
    import syne.main as main
    calls = []

    class Ch:
        async def process_scheduled_message(self, chat_id, payload, task_id=None, *,
                                            echo_response=True, platform="telegram"):
            calls.append((chat_id, payload, platform))
    monkeypatch.setattr(main, "_telegram_channel", Ch())

    async def cfg(key, default=None):
        return False
    monkeypatch.setattr(models, "get_config", cfg)
    asyncio.run(main._scheduler_callback(
        7, "Ingatkan", 628123, "628123@s.whatsapp.net", "direct", "whatsapp"))
    chat_id, payload, platform = calls[0]
    assert chat_id == 628123 and platform == "whatsapp"
    assert 'send_message(chat_id="628123@s.whatsapp.net", platform="whatsapp", message=' in payload
