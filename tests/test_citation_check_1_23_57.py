"""v1.23.57 (Riyo, 30 Nov 2026): deterministic citation check, first step
of the verification loop, sharing security.rewrite_budget."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import syne.db.models as DBM
import syne.memory.kg_refs as R
from syne import citation_check as CC
from syne.conversation import Conversation
from syne.llm.provider import ChatResponse
from syne.rule_checker import CheckResult, VerdictState
from tests import quran_fixture as QF

IDX = R.target_index_from({2: "Al-Baqarah", 112: "Al-Ikhlas"}, {2: 286, 112: 4},
                          QF.quran_target())
ALL = {f"QS 2:{a}" for a in range(1, 287)} | {f"QS 112:{a}" for a in range(1, 5)}


async def _have(_t, names):
    return {n for n in names if n in ALL}


async def _chk(text, complete=None, existing=_have):
    return await CC.check_citations(text, [IDX], {"ayah"} if complete is None else complete,
                                    existing)


async def test_valid_reference_passes():
    r = await _chk("Ayat kursi ada di QS 2:255.")
    assert r.checked == 1 and r.passed == 1 and r.ok


async def test_out_of_range_fails():
    r = await _chk("Lihat QS 2:300.")
    assert r.failed == [("QS 2:300", "ayah_out_of_range")]


async def test_unknown_surah_fails():
    r = await _chk("Lihat QS 200:1.")
    assert r.failed and r.failed[0][1] == "unknown_surah"


async def test_backticks_ignored():
    r = await _chk("`QS 2:300` itu tidak ada.")
    assert r.checked == 0 and r.ok


async def test_missing_node_fails():
    async def none(_t, _n):
        return set()
    r = await _chk("QS 2:255", existing=none)
    assert r.failed == [("QS 2:255", "item_not_in_kg")]


async def test_partial_target_only_unknown():
    r = await _chk("Lihat QS 2:300.", complete=set())
    assert r.ok and r.unknown == [("QS 2:300", "ayah_out_of_range")]


async def test_no_reference():
    r = await _chk("Halo, apa kabar?")
    assert r.checked == 0 and r.ok


def test_complete_types_default_and_override():
    q = QF.quran_target()
    assert CC.complete_types({"alquran": q}) == {"ayah"}
    assert CC.complete_types({"alquran": {**q, "complete": False}}) == set()
    assert CC.complete_types({"pojk": {"node_type": "pasal", "complete": True}}) == {"pasal"}


def test_mark_unverified_once():
    s = CC.mark_unverified("QS 2:300 dan lagi QS 2:300", ["QS 2:300"])
    assert s == "QS 2:300 [unverified] dan lagi QS 2:300 [unverified]"
    assert CC.mark_unverified(s, ["QS 2:300"]) == s


def test_mark_unverified_not_prefix_of_longer_ref():
    s = CC.mark_unverified("Lihat QS 2:300, juga QS 2:30.", ["QS 2:30"])
    assert s == "Lihat QS 2:300, juga QS 2:30 [unverified]."


def test_mark_unverified_not_start_of_range():
    s = CC.mark_unverified("Lihat QS 2:30-35, juga QS 2:30.", ["QS 2:30"])
    assert s == "Lihat QS 2:30-35, juga QS 2:30 [unverified]."


def test_nudge_names_reason():
    n = CC.build_nudge(CC.CitationResult(failed=[("QS 2:300", "ayah_out_of_range")]))
    assert "QS 2:300" in n and "does not exist" in n and "backtick" not in n


# ── loop wiring ─────────────────────────────────────────────────────────

BAD = CC.CitationResult(checked=1, failed=[("QS 2:300", "ayah_out_of_range")])
GOOD = CC.CitationResult(checked=1, passed=1)
CLEAN = CheckResult(VerdictState.CLEAN)


def _conv(cit, rewrite_text="lihat QS 2:300"):
    rec = {}
    fake = SimpleNamespace(
        _pending_consent_hash="",
        _citation_setup=AsyncMock(return_value={"c": 1}),
        _citation_once=AsyncMock(side_effect=cit),
        _rule_checker_setup=AsyncMock(return_value={"x": 1}),
        _memory_guard_setup=AsyncMock(return_value=None),
        _rule_check_once=AsyncMock(return_value=CLEAN),
        _memory_guard_once=AsyncMock(),
        _llm_call=AsyncMock(return_value=ChatResponse(content=rewrite_text, model="m")),
        _handle_tool_calls=AsyncMock(),
        _ts_note_rewrites=lambda st: rec.update(st),
    )
    fake._unchecked_failures = (
        lambda *a, **k: Conversation._unchecked_failures(fake, *a, **k))
    return fake, rec


async def _run(monkeypatch, fake, budget=10):
    async def gc(key, default=None):
        return budget if key == "security.rewrite_budget" else default
    monkeypatch.setattr(DBM, "get_config", gc)
    return await Conversation._verify_and_rewrite(
        fake, response=ChatResponse(content="lihat QS 2:300", model="m"), context=[],
        tool_schemas=None, access_level="owner", chat_kwargs={},
        user_message="pesan", tools_ran=False,
    )


async def test_citation_failure_rewrites_before_rule_check(monkeypatch):
    fake, st = _conv([BAD, GOOD], rewrite_text="lihat QS 2:255")
    out = await _run(monkeypatch, fake)
    assert out.content == "lihat QS 2:255"
    assert st["triggers"] == ["citation"] and st["outcome"] == "clean"
    assert fake._rule_check_once.await_count == 1
    assert fake._llm_call.call_args.args[0] == "citation_retry"
    assert st["citation"]["passed"] == 1


async def test_budget_spent_marks_citation(monkeypatch):
    fake, st = _conv([BAD, BAD])
    out = await _run(monkeypatch, fake, budget=1)
    assert st["outcome"] == "exhausted"
    assert "QS 2:300 [unverified]" in out.content
    assert out.content.startswith("⚠️ [Rewrite budget exhausted (1)")
    # review v1.23.38-77: the last draft is still rule-checked once (no
    # rewrite) so the tag names every violation, not only the citation
    assert fake._rule_check_once.await_count == 1


async def test_citation_crash_fails_open(monkeypatch):
    fake, st = _conv(RuntimeError("db down"))
    out = await _run(monkeypatch, fake)
    assert out.content == "lihat QS 2:300" and st["outcome"] == "clean"
    assert fake._rule_check_once.await_count == 1


# ── /citation switch (v1.23.60) ─────────────────────────────────────────

def _getter(value=None, exc=False):
    async def get(key, default=None):
        assert key == "citation.enabled"
        if exc:
            raise RuntimeError("db down")
        return default if value is None else value
    return get


def test_is_enabled_default_on():
    import asyncio
    assert asyncio.run(CC.is_enabled(_getter())) is True


def test_is_enabled_off_values():
    import asyncio
    for v in (False, "false", "off", "0", "no"):
        assert asyncio.run(CC.is_enabled(_getter(v))) is False, v


def test_is_enabled_unreadable_stays_on():
    import asyncio
    assert asyncio.run(CC.is_enabled(_getter(exc=True))) is True
