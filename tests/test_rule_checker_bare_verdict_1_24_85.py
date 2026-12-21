"""v1.24.85: verdict line without the VIOLATED word (Riyo 19 Dec 2026)."""

import asyncio

from syne import rule_checker as RC
from syne.rule_checker import VerdictState, _parse_verdict_line

KNOWN = {"VERIFY_FACT_BEFORE_WRITE", "DATE_VERIFY"}
RAW = ("VERIFY_FACT_BEFORE_WRITE|Two cited sources (officialgamerules.org, "
       "boardgamegeek.com) did not come from this turn's search")


def test_bare_known_code_is_violated():
    r = _parse_verdict_line(RAW, KNOWN)
    assert r.state == VerdictState.VIOLATED
    assert r.violated == ["VERIFY_FACT_BEFORE_WRITE"]
    assert r.reason.startswith("Two cited sources")


def test_bare_multiple_codes():
    r = _parse_verdict_line("DATE_VERIFY, VERIFY_FACT_BEFORE_WRITE|two issues", KNOWN)
    assert r.state == VerdictState.VIOLATED
    assert r.violated == ["DATE_VERIFY", "VERIFY_FACT_BEFORE_WRITE"]


def test_bare_unknown_code_stays_error():
    assert _parse_verdict_line("FOO_BAR|reason", KNOWN).state == VerdictState.ERROR


def test_bare_without_known_codes_stays_error():
    assert _parse_verdict_line(RAW).state == VerdictState.ERROR


def test_lowercase_prose_with_pipe_stays_error():
    assert _parse_verdict_line("looks ok | maybe", KNOWN).state == VerdictState.ERROR


def test_clean_and_full_shape_unchanged():
    assert _parse_verdict_line("CLEAN", KNOWN).state == VerdictState.CLEAN
    r = _parse_verdict_line("VIOLATED|DATE_VERIFY|x", KNOWN)
    assert r.state == VerdictState.VIOLATED and r.violated == ["DATE_VERIFY"]


def test_check_response_bare_line(monkeypatch):
    async def fake(prompt, provider, timeout=None, system=""):
        return RAW + "\n"
    monkeypatch.setattr(RC, "_check_via_provider", fake)
    rules = [{"code": "VERIFY_FACT_BEFORE_WRITE", "name": "n", "description": "d"},
             {"code": "DATE_VERIFY", "name": "n", "description": "d"}]
    r = asyncio.run(RC.check_response(
        draft="draf", user_message="pesan", hard_rules=rules,
        evaluator_driver="provider", provider=object()))
    assert r.state == VerdictState.VIOLATED
    assert r.violated == ["VERIFY_FACT_BEFORE_WRITE"]
