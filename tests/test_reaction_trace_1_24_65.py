"""v1.24.65: every Telegram reaction update is logged on arrival."""
import asyncio
import inspect
import logging
from types import SimpleNamespace

from syne.communication import telegram as T


def test_trace_registered_before_restore_gate():
    src = inspect.getsource(T.TelegramChannel._register_handlers)
    trace = src.index("TypeHandler(Update, self._trace_reaction_update), group=-2")
    assert trace < src.index("TypeHandler(Update, self._restore_gate), group=-1")


def test_trace_never_stops_the_update():
    src = inspect.getsource(T.TelegramChannel._trace_reaction_update)
    assert "ApplicationHandlerStop" not in src


def _run(update, caplog):
    with caplog.at_level(logging.INFO):
        asyncio.run(T.TelegramChannel._trace_reaction_update(None, update, None))
    return [r.getMessage() for r in caplog.records if "Reaction update in" in r.getMessage()]


def test_trace_logs_group_reaction(caplog):
    r = SimpleNamespace(chat=SimpleNamespace(id=-100, type="supergroup"),
                        user=SimpleNamespace(id=7), actor_chat=None, message_id=5)
    lines = _run(SimpleNamespace(message_reaction=r), caplog)
    assert lines == ["Reaction update in: chat=-100 type=supergroup user=7 actor_chat=None msg=5"]


def test_trace_logs_anonymous_admin(caplog):
    r = SimpleNamespace(chat=SimpleNamespace(id=-100, type="supergroup"),
                        user=None, actor_chat=SimpleNamespace(id=-100), message_id=5)
    lines = _run(SimpleNamespace(message_reaction=r), caplog)
    assert lines == ["Reaction update in: chat=-100 type=supergroup user=None actor_chat=-100 msg=5"]


def test_trace_ignores_other_updates(caplog):
    assert _run(SimpleNamespace(message_reaction=None), caplog) == []
