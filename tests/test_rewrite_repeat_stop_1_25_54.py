"""v1.25.54 (Riyo, 29 Dec 2026): the rewrite loop stops when a rewrite fails
again on a rule, memory or citation that failed the round before. Two replies
had used all 10 rewrites on one rule broken by an action already taken."""

import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "_rewrite_budget_helpers",
    pathlib.Path(__file__).with_name("test_rewrite_budget_1_23_56.py"),
)
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)
BAD, BAD2, CLEAN, CONFLICT, OK = _h.BAD, _h.BAD2, _h.CLEAN, _h.CONFLICT, _h.OK
_conv, _run = _h._conv, _h._run


async def test_same_rule_twice_stops(monkeypatch):
    fake, st = _conv([BAD] * 20, [OK])
    out = await _run(monkeypatch, fake)
    assert st["used"] == 1 and st["outcome"] == "repeated"
    assert out.content.startswith("⚠️ [Rewrite stopped, same violation repeated")
    assert "NO_EMDASH" in out.content.split("\n")[0]
    assert out.content.endswith("draf 1")
    assert fake._rule_check_once.await_count == 2


async def test_different_rules_continue(monkeypatch):
    fake, st = _conv([BAD, BAD2, CLEAN], [OK] * 5)
    out = await _run(monkeypatch, fake)
    assert st["used"] == 2 and st["outcome"] == "clean"
    assert out.content == "draf 2"


async def test_same_rule_not_consecutive_continues(monkeypatch):
    fake, st = _conv([BAD, BAD2, BAD, CLEAN], [OK] * 5)
    await _run(monkeypatch, fake)
    assert st["used"] == 3 and st["outcome"] == "clean"


async def test_same_memory_twice_stops(monkeypatch):
    fake, st = _conv([CLEAN] * 5, [CONFLICT] * 5)
    out = await _run(monkeypatch, fake)
    assert st["used"] == 1 and st["outcome"] == "repeated"
    assert "memories [7]" in out.content.split("\n")[0]


async def test_budget_one_still_exhausted(monkeypatch):
    fake, st = _conv([BAD] * 5, [OK])
    await _run(monkeypatch, fake, budget=1)
    assert st["outcome"] == "exhausted"
