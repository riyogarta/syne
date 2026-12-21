"""check_response defaults to the provider driver, never a stale Ollama model (1.24.95)."""
import inspect
from unittest.mock import AsyncMock

from syne import rule_checker as RC

RULES = [{"code": "X", "name": "x", "description": "x"}]


def test_defaults():
    sig = inspect.signature(RC.check_response)
    assert sig.parameters["evaluator_driver"].default == "provider"
    assert sig.parameters["evaluator_model"].default == ""


async def test_no_args_never_calls_ollama(monkeypatch):
    oll = AsyncMock(return_value="CLEAN")
    monkeypatch.setattr(RC, "_check_via_ollama", oll)
    r = await RC.check_response(draft="halo", user_message="hi", hard_rules=RULES)
    assert r.state == RC.VerdictState.ERROR
    assert "no provider" in r.reason
    oll.assert_not_called()


async def test_ollama_without_model_is_error(monkeypatch):
    oll = AsyncMock(return_value="CLEAN")
    monkeypatch.setattr(RC, "_check_via_ollama", oll)
    r = await RC.check_response(draft="halo", user_message="hi", hard_rules=RULES,
                                evaluator_driver="ollama")
    assert r.state == RC.VerdictState.ERROR
    oll.assert_not_called()
