"""v1.24.17: a task with no target chat still reaches its creator's DM."""
import asyncio

import syne.db.models as models
import syne.main as main


class _FakeChannel:
    def __init__(self):
        self.calls = []

    async def process_scheduled_message(self, chat_id, payload, task_id=None, *, echo_response=True, platform="telegram"):
        self.calls.append((chat_id, payload, task_id, echo_response))


def _run(monkeypatch, **kw):
    ch = _FakeChannel()
    monkeypatch.setattr(main, "_telegram_channel", ch)

    async def _cfg(key, default=None):
        return False

    monkeypatch.setattr(models, "get_config", _cfg)
    asyncio.run(main._scheduler_callback(522, "Ingatkan Riyo: submit tugas", 3478983, **kw))
    assert len(ch.calls) == 1
    return ch.calls[0]


def test_no_target_goes_to_creator_dm(monkeypatch):
    chat_id, payload, task_id, echo = _run(monkeypatch)
    assert chat_id == 3478983
    assert task_id == 522
    assert 'send_message(chat_id="3478983"' in payload
    assert "(direct)" in payload
    assert payload.endswith("Ingatkan Riyo: submit tugas")


def test_group_target_unchanged(monkeypatch):
    _, payload, _, _ = _run(monkeypatch, target_chat_id="-1001185869359", target_chat_type="group")
    assert 'send_message(chat_id="-1001185869359"' in payload
    assert "(group)" in payload
