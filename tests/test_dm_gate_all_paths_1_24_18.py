"""v1.24.18: the DM approval gate covers every Telegram DM path."""
import inspect
from unittest.mock import AsyncMock

import pytest

from syne.communication import telegram as T


class _User:
    id = 777
    first_name = "Tamu"
    username = None


def _tg(row):
    ch = T.TelegramChannel.__new__(T.TelegramChannel)
    ch._ensure_user = AsyncMock(return_value=row)
    ch._handle_pending_user = AsyncMock()
    ch._clear_pending_flag = AsyncMock()
    return ch


@pytest.mark.parametrize("existing,row,policy,admitted,held", [
    # brand-new stranger, approval policy: held, owner notified
    (None, {"access_level": "public", "preferences": {}}, "approval", False, True),
    # brand-new stranger, open policy: admitted
    (None, {"access_level": "public", "preferences": {}}, "open", True, False),
    # still pending from an earlier message: held again
    ({"id": 1}, {"access_level": "public", "preferences": {"pending_approval": True}}, "approval", False, True),
    # approved public user: admitted, no prompt
    ({"id": 1}, {"access_level": "public", "preferences": {}}, "approval", True, False),
    # family: admitted
    ({"id": 1}, {"access_level": "family", "preferences": {}}, "approval", True, False),
    # blocked: dropped silently
    ({"id": 1}, {"access_level": "blocked", "preferences": {}}, "approval", False, False),
    # first-ever user auto-promoted to owner: admitted
    (None, {"access_level": "owner", "preferences": {}}, "approval", True, False),
])
async def test_dm_admission(monkeypatch, existing, row, policy, admitted, held):
    monkeypatch.setattr(T, "get_user", AsyncMock(return_value=existing))
    monkeypatch.setattr(T, "get_config", AsyncMock(return_value=policy))
    ch = _tg(row)
    result = await ch._dm_admission(object(), _User())
    assert (result is not None) is admitted
    assert ch._handle_pending_user.await_count == (1 if held else 0)


async def test_open_policy_clears_stale_pending(monkeypatch):
    monkeypatch.setattr(T, "get_user", AsyncMock(return_value={"id": 1}))
    monkeypatch.setattr(T, "get_config", AsyncMock(return_value="open"))
    ch = _tg({"access_level": "public", "preferences": {"pending_approval": True}})
    assert await ch._dm_admission(object(), _User()) is not None
    ch._clear_pending_flag.assert_awaited_once()


@pytest.mark.parametrize("handler", [
    "_handle_message",
    "_handle_photo",
    "_process_album",
    "_handle_voice",
    "_handle_document",
    "_handle_location",
])
def test_every_dm_path_uses_the_gate(handler):
    src = inspect.getsource(getattr(T.TelegramChannel, handler))
    assert "self._dm_admission(update, user)" in src
    assert "_ensure_user(user, is_dm=True)" not in src
