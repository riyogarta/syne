"""v1.23.56 (Riyo, 30 Nov 2026): the rule checker and the memory guard share one
rewrite budget per reply (security.rewrite_budget, default 10). Every rewrite
goes back to the rule checker, then the guard; turn_stats records usage."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import syne.db.models as DBM
import syne.memory_guard as G
from syne.conversation import Conversation
from syne.llm.provider import ChatResponse
from syne.rule_checker import (
    REWRITE_BUDGET_DEFAULT, CheckResult, VerdictState,
)

CLEAN = CheckResult(VerdictState.CLEAN)
BAD = CheckResult(VerdictState.VIOLATED, ["NO_EMDASH"], "em dash")
BAD2 = CheckResult(VerdictState.VIOLATED, ["NO_PREAMBLE"], "preamble")
ERR = CheckResult(VerdictState.ERROR, reason="down")
CONFLICT = G.GuardResult(conflict=True, memory_ids=[7], reason="r",
                         memories=[{"id": 7, "category": "decision",
                                    "created_at": None, "updated_at": None,
                                    "content": "keputusan"}])
OK = G.GuardResult(conflict=False)


def _conv(rc, mg, rc_on=True, mg_on=True, rewrites=None):
    n = {"i": 0}

    async def llm(phase, **kw):
        n["i"] += 1
        text = (rewrites or {}).get(n["i"], f"draf {n['i']}")
        return ChatResponse(content=text, model="m")

    recorded = {}
    fake = SimpleNamespace(
        _pending_consent_hash="",
        _citation_setup=AsyncMock(return_value=None),
        _rule_checker_setup=AsyncMock(return_value={"x": 1} if rc_on else None),
        _memory_guard_setup=AsyncMock(return_value={"y": 1} if mg_on else None),
        _rule_check_once=AsyncMock(side_effect=rc),
        _memory_guard_once=AsyncMock(side_effect=mg),
        _llm_call=AsyncMock(side_effect=llm),
        _handle_tool_calls=AsyncMock(),
        _ts_note_rewrites=lambda st: recorded.update(st),
    )
    fake._unchecked_failures = (
        lambda *a, **k: Conversation._unchecked_failures(fake, *a, **k))
    return fake, recorded


async def _run(monkeypatch, fake, budget=None):
    async def gc(key, default=None):
        if key == "security.rewrite_budget" and budget is not None:
            return budget
        return default
    monkeypatch.setattr(DBM, "get_config", gc)
    return await Conversation._verify_and_rewrite(
        fake, response=ChatResponse(content="draf 0", model="m"), context=[],
        tool_schemas=None, access_level="owner", chat_kwargs={},
        user_message="pesan", tools_ran=False,
    )


def test_default_is_10():
    assert REWRITE_BUDGET_DEFAULT == 10


async def test_clean_first_round_no_rewrite(monkeypatch):
    fake, st = _conv([CLEAN], [OK])
    out = await _run(monkeypatch, fake)
    assert out.content == "draf 0"
    assert st == {"budget": 10, "used": 0, "triggers": [], "outcome": "clean"}
    fake._llm_call.assert_not_called()


async def test_guard_rewrite_goes_back_to_rule_checker(monkeypatch):
    fake, st = _conv([CLEAN, CLEAN], [CONFLICT, OK])
    out = await _run(monkeypatch, fake)
    assert out.content == "draf 1"
    assert fake._rule_check_once.await_count == 2
    assert fake._rule_check_once.call_args_list[1].args[1] == "draf 1"
    assert st["used"] == 1 and st["triggers"] == ["memory_guard"]


async def test_guard_runs_alongside_rule_check(monkeypatch):
    # v1.25.08: the guard judges every round together with the rule checker.
    fake, st = _conv([BAD, CLEAN], [OK, OK])
    await _run(monkeypatch, fake)
    assert fake._memory_guard_once.await_count == 2
    assert st["triggers"] == ["rule_check"] and st["outcome"] == "clean"


async def test_shared_budget_mixed_triggers(monkeypatch):
    fake, st = _conv([BAD, CLEAN, BAD, CLEAN], [OK, CONFLICT, OK, OK])
    await _run(monkeypatch, fake)
    assert st["triggers"] == ["rule_check", "memory_guard", "rule_check"]
    assert st["used"] == 3 and st["outcome"] == "clean"


async def test_budget_exhausted_sends_last_draft_with_tag(monkeypatch):
    fake, st = _conv([BAD, BAD2] * 10, [OK])
    out = await _run(monkeypatch, fake, budget=3)
    assert st == {"budget": 3, "used": 3, "triggers": ["rule_check"] * 3,
                  "outcome": "exhausted"}
    assert out.content.startswith("⚠️ [Rewrite budget exhausted (3)")
    assert out.content.endswith("draf 3")
    assert fake._rule_check_once.await_count == 4


async def test_budget_is_clamped(monkeypatch):
    fake, st = _conv([BAD, BAD2] * 15, [OK])
    await _run(monkeypatch, fake, budget=99)
    assert st["budget"] == 20 and st["used"] == 20


async def test_budget_zero_checks_only(monkeypatch):
    fake, st = _conv([BAD], [OK])
    out = await _run(monkeypatch, fake, budget=0)
    fake._llm_call.assert_not_called()
    assert st["outcome"] == "exhausted" and "Rewrite budget exhausted" in out.content


async def test_checker_error_tags_and_guard_still_runs(monkeypatch):
    fake, st = _conv([ERR], [CONFLICT, OK])
    out = await _run(monkeypatch, fake)
    assert out.content.startswith("⚠️ [Rule checker unavailable")
    assert out.content.endswith("draf 1")
    assert fake._rule_check_once.await_count == 1
    assert st["outcome"] == "checker_error" and st["triggers"] == ["memory_guard"]


async def test_empty_rewrite_keeps_previous_draft(monkeypatch):
    fake, st = _conv([BAD], [OK], rewrites={1: "  "})
    out = await _run(monkeypatch, fake)
    assert out.content.endswith("draf 0")
    assert st["outcome"] == "rewrite_empty"


async def test_both_off_skips(monkeypatch):
    fake, st = _conv([], [], rc_on=False, mg_on=False)
    out = await _run(monkeypatch, fake)
    assert out.content == "draf 0" and st["outcome"] == "skipped"


async def test_guard_only_when_checker_off(monkeypatch):
    fake, st = _conv([], [CONFLICT, OK], rc_on=False)
    out = await _run(monkeypatch, fake)
    fake._rule_check_once.assert_not_called()
    assert out.content == "draf 1" and st["triggers"] == ["memory_guard"]


def test_turn_stats_carry_rewrites():
    import inspect
    src = inspect.getsource(Conversation._ts_finish)
    assert '"rewrites": ts.get("rewrites")' in src


def test_old_loops_removed():
    assert not hasattr(Conversation, "_rule_check_and_maybe_regenerate")
    assert not hasattr(Conversation, "_memory_guard_and_maybe_rewrite")


async def test_migration_70():
    from syne.db import migrations as M
    assert (70, M._m70_shared_rewrite_budget, "transactional") in M.MIGRATIONS
    conn = MagicMock()
    conn.execute = AsyncMock()
    await M._m70_shared_rewrite_budget(conn)
    calls = conn.execute.call_args_list
    assert "ON CONFLICT (key) DO NOTHING" in calls[0].args[0]
    assert calls[0].args[1] == "security.rewrite_budget" and calls[0].args[2] == "10"
    assert "security.rule_checker_max_retries" in calls[1].args[0]
    assert "memory.guard_max_retries" in calls[1].args[0]


def test_schema_sql():
    sql = (Path(G.__file__).parent / "db" / "schema.sql").read_text()
    assert sql.count("('security.rewrite_budget', '10',") == 2
    assert "max_retries" not in sql


# Review v1.23.38-77

async def test_exhausted_at_rule_check_still_guards_last_draft(monkeypatch):
    fake, st = _conv([BAD] * 5, [CONFLICT, CONFLICT])
    out = await _run(monkeypatch, fake, budget=1)
    assert st["outcome"] == "exhausted"
    assert fake._memory_guard_once.await_count == 2  # not run again at the end
    assert "memories [7]" in out.content.split("\n")[0]


async def test_empty_rewrite_names_what_failed(monkeypatch):
    fake, st = _conv([BAD], [OK], rewrites={1: "  "})
    out = await _run(monkeypatch, fake)
    assert "may violate:" in out.content.split("\n")[0]


async def test_earlier_nudges_travel_with_later_rewrites(monkeypatch):
    fake, st = _conv([BAD, CLEAN, CLEAN], [OK, CONFLICT, OK])
    await _run(monkeypatch, fake)
    second = fake._llm_call.call_args_list[1].kwargs["messages"][-1].content
    assert "earlier corrections" in second


async def test_time_limit_stops_the_loop(monkeypatch):
    import syne.conversation as C
    monkeypatch.setattr(C, "REWRITE_LOOP_MAX_S", -1)
    fake, st = _conv([BAD] * 5, [OK])
    out = await _run(monkeypatch, fake)
    fake._llm_call.assert_not_called()
    assert "time limit" in out.content.split("\n")[0]


# v1.25.02 (Riyo, 22 Dec 2026): a reply was rejected 5 times, NO_PHANTOM_ACTION
# coming back after it was fixed, because corrections of the same step were
# dropped and the rewrite explained itself.

async def test_same_step_corrections_travel_too(monkeypatch):
    first = CheckResult(VerdictState.VIOLATED, ["NO_PHANTOM_ACTION"], "says sent, not sent")
    second = CheckResult(VerdictState.VIOLATED, ["BREVITY"], "too long")
    fake, st = _conv([first, second, CLEAN], [OK] * 3)
    await _run(monkeypatch, fake)
    note2 = fake._llm_call.call_args_list[1].kwargs["messages"][-1].content
    assert "BREVITY" in note2
    assert "earlier corrections" in note2 and "NO_PHANTOM_ACTION" in note2


async def test_same_correction_not_repeated(monkeypatch):
    # Same rule twice in a row stops the loop since v1.25.54, so another rule
    # sits in between; the third note must carry the em dash note only once.
    fake, st = _conv([BAD, BAD2, BAD, CLEAN], [OK] * 5)
    await _run(monkeypatch, fake)
    note3 = fake._llm_call.call_args_list[2].kwargs["messages"][-1].content
    assert note3.count("em dash") == 1
    assert "earlier corrections" in note3 and "preamble" in note3


async def test_every_note_says_change_only_what_is_needed(monkeypatch):
    from syne.conversation import REWRITE_NOTE
    fake, st = _conv([BAD, CLEAN, CLEAN], [OK, CONFLICT, OK])
    await _run(monkeypatch, fake)
    for call in fake._llm_call.call_args_list:
        note = call.kwargs["messages"][-1].content
        assert note.endswith(REWRITE_NOTE)
    assert "never sees it" in REWRITE_NOTE and "do not make the reply longer" in REWRITE_NOTE


# v1.25.05: rejected drafts kept in turn_stats when security.keep_rejected_drafts.

async def _run_keep(monkeypatch, fake, keep):
    async def gc(key, default=None):
        if key == "security.keep_rejected_drafts":
            return keep
        return default
    monkeypatch.setattr(DBM, "get_config", gc)
    return await Conversation._verify_and_rewrite(
        fake, response=ChatResponse(content="draf 0", model="m"), context=[],
        tool_schemas=None, access_level="owner", chat_kwargs={},
        user_message="pesan", tools_ran=False,
    )


async def test_rejected_drafts_not_kept_by_default(monkeypatch):
    fake, st = _conv([BAD, CLEAN], [OK, OK])
    await _run(monkeypatch, fake)
    assert "rejected" not in st


async def test_rejected_drafts_kept_when_on(monkeypatch):
    fake, st = _conv([BAD, CLEAN, CLEAN], [OK, CONFLICT, OK])
    await _run_keep(monkeypatch, fake, True)
    rej = st["rejected"]
    assert [r["phase"] for r in rej] == ["rule_check", "memory_guard"]
    assert rej[0]["round"] == 1 and rej[0]["draft"] == "draf 0"
    assert "NO_EMDASH" in rej[0]["what"] and "em dash" in rej[0]["note"]
    assert rej[1]["draft"] == "draf 1" and "memories [7]" in rej[1]["what"]


async def test_clean_reply_keeps_nothing(monkeypatch):
    fake, st = _conv([CLEAN], [OK])
    await _run_keep(monkeypatch, fake, "true")
    assert "rejected" not in st


def test_schema_seeds_switch_off():
    src = (Path(__file__).resolve().parent.parent / "syne/db/schema.sql").read_text()
    assert src.count("('security.keep_rejected_drafts', 'false'") == 2


def test_keep_rejected_switch_values():
    import asyncio
    from syne.rule_checker import keep_rejected_enabled

    def g(v=None, exc=False):
        async def get(key, default=None):
            assert key == "security.keep_rejected_drafts"
            if exc:
                raise RuntimeError("db down")
            return default if v is None else v
        return get
    assert asyncio.run(keep_rejected_enabled(g())) is False
    assert asyncio.run(keep_rejected_enabled(g(exc=True))) is False
    for v in (True, "true", "on", "1"):
        assert asyncio.run(keep_rejected_enabled(g(v))) is True, v
    for v in (False, "false", "off", "0"):
        assert asyncio.run(keep_rejected_enabled(g(v))) is False, v


def test_telegram_drafts_command_wired():
    src = (Path(__file__).resolve().parent.parent / "syne/communication/telegram.py").read_text()
    assert 'CommandHandler("drafts", self._cmd_drafts)' in src
    assert '_on_off_row(on, "drafts:set")' in src
    assert 'data.startswith("drafts:")' in src
    i = src.index("async def _handle_callback")
    j = src.index('data.startswith("drafts:")', i)
    assert src.index('if access_level != "owner"', i) < j  # owner gate first


def test_every_on_off_switch_uses_the_consent_style():
    # v1.25.06: /citation, /drafts, /consent and
    # /createability all show ON and OFF side by side, the current one ticked.
    import syne.communication.telegram as TG
    row = TG._on_off_row(True, "x:toggle")
    assert [b.text for b in row] == ["✅ ON", "OFF"]
    assert [b.callback_data for b in row] == ["x:toggle:on", "x:toggle:off"]
    assert [b.text for b in TG._on_off_row(False, "x")] == ["ON", "✅ OFF"]
    src = (Path(__file__).resolve().parent.parent / "syne/communication/telegram.py").read_text()
    assert "tap to turn" not in src
    for p in ("cit:toggle", "drafts:set",
              "consent_toggle", "createability_toggle"):
        assert f'_on_off_row(' in src and f'"{p}")' in src, p



# v1.25.08 (Riyo, 22 Dec 2026): the memory guard runs alongside the rule
# checker, about 4 s per round with gpt-5.6-terra.

async def test_both_fail_one_rewrite_carries_both(monkeypatch):
    fake, st = _conv([BAD, CLEAN], [CONFLICT, OK])
    out = await _run(monkeypatch, fake)
    assert st["used"] == 1 and st["triggers"] == ["rule_check"]
    note = fake._llm_call.call_args_list[0].kwargs["messages"][-1].content
    assert "NO_EMDASH" in note and "keputusan" in note
    assert out.content == "draf 1"


async def test_guard_and_rule_check_overlap(monkeypatch):
    import asyncio, time

    async def rc(*a, **k):
        await asyncio.sleep(0.3)
        return CLEAN

    async def mg(*a, **k):
        await asyncio.sleep(0.3)
        return OK
    fake, st = _conv(None, None)
    fake._rule_check_once = AsyncMock(side_effect=rc)
    fake._memory_guard_once = AsyncMock(side_effect=mg)
    t = time.monotonic()
    await _run(monkeypatch, fake)
    assert time.monotonic() - t < 0.5


async def test_guard_crash_alongside_failed_rule_check_is_ignored(monkeypatch):
    fake, st = _conv([BAD, CLEAN], [RuntimeError("x"), OK])
    out = await _run(monkeypatch, fake)
    assert out.content == "draf 1" and st["used"] == 1
