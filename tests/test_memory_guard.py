"""Memory guard (Riyo, 15 Nov 2026): a final draft is checked against stored
decisions / preferences / lessons before it is sent (syne/memory_guard.py)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from syne import memory_guard as G
import syne.rule_checker as RC


CANDS = [
    {"id": 57566, "category": "decision", "created_at": None, "updated_at": None,
     "similarity": 0.60,
     "content": "session.history_limit = 100 adalah keputusan final Riyo. Jangan diungkit lagi."},
    {"id": 57442, "category": "decision", "created_at": None, "updated_at": None,
     "similarity": 0.82,
     "content": "history_expand default 10 sebelum + 10 sesudah pesan acuan."},
]
CFG = {"enabled": True, "model": "", "categories": ["decision"], "limit": 5,
       "min_similarity": 0.5, "timeout": 30.0}
DRAFT = ("Batas context window di config sekarang session.history_limit = 100, "
         "padahal dulu 1000. Mau kutelusuri?")


def _embed():
    return AsyncMock(return_value=SimpleNamespace(vector=[0.1, 0.2]))


def _judge(reply="CLEAN", exc=None):
    return AsyncMock(return_value=reply, side_effect=exc)


async def _check(**kw):
    args = dict(draft=DRAFT, user_message="History search digabung context window?",
                embed=_embed(), judge=_judge(), exclude_ids=[1, 2],
                access_level="owner", cfg=CFG)
    args.update(kw)
    return await G.check_draft(**args)


# ── verdict parser ──────────────────────────────────────────────────────

def test_parse_clean_after_think_block():
    r = G.parse_verdict("<think>hmm</think>\nCLEAN", [1])
    assert r is not None and r.conflict is False


def test_parse_conflict():
    r = G.parse_verdict("CONFLICT|57566|re-opens a final decision", [57566, 57442])
    assert r.conflict and r.memory_ids == [57566] and "final" in r.reason


def test_parse_conflict_with_unknown_id_is_clean():
    assert G.parse_verdict("CONFLICT|999|x", [57566]).conflict is False


def test_parse_garbage_is_undecided():
    assert G.parse_verdict("I think it is fine", [1]) is None


def test_prompt_carries_memories_user_message_and_draft():
    p = G.build_prompt(DRAFT, "pesan owner", CANDS)
    assert "#57566 [decision]" in p and "history_limit = 100" in p
    assert "pesan owner" in p and "Mau kutelusuri?" in p


# ── check_draft ─────────────────────────────────────────────────────────

async def test_short_draft_is_not_checked():
    emb = _embed()
    r = await _check(draft="Iya.", embed=emb)
    assert r.conflict is False
    emb.assert_not_called()


async def test_no_candidates_means_no_judge_call(monkeypatch):
    monkeypatch.setattr(G, "find_candidates", AsyncMock(return_value=[]))
    judge = _judge()
    r = await _check(judge=judge)
    assert r.conflict is False
    judge.assert_not_called()


async def test_conflict_returns_only_named_memories(monkeypatch):
    fc = AsyncMock(return_value=CANDS)
    monkeypatch.setattr(G, "find_candidates", fc)
    judge = _judge("CONFLICT|57566|re-opens a final decision")
    r = await _check(judge=judge)
    assert r.conflict and [m["id"] for m in r.memories] == [57566]
    prompt, timeout = judge.call_args.args
    assert "#57566" in prompt and timeout == 30.0
    assert fc.call_args.kwargs["exclude_ids"] == [1, 2]
    nudge = G.build_nudge(r)
    assert "#57566" in nudge and "#57442" not in nudge


async def test_judge_error_fails_open(monkeypatch):
    monkeypatch.setattr(G, "find_candidates", AsyncMock(return_value=CANDS))
    assert await _check(judge=_judge(exc=TimeoutError())) is None


async def test_embed_error_fails_open():
    assert await _check(embed=AsyncMock(side_effect=RuntimeError("down"))) is None


async def test_load_config_parses_strings_and_clamps():
    vals = {"memory.guard_enabled": "false",
            "memory.guard_model": "  ollama-qwen  ",
            "memory.guard_categories": '["decision"]',
            "memory.guard_limit": "99",
            "memory.guard_timeout": "1"}

    async def gc(key, default=None):
        return vals.get(key, default)

    c = await G.load_config(gc)
    assert c["enabled"] is False and c["categories"] == ["decision"]
    assert c["model"] == "ollama-qwen"
    assert c["limit"] == 20 and c["timeout"] == 5.0 and c["min_similarity"] == 0.5
    assert "max_retries" not in c


# ── judge selection (memory.guard_model) ────────────────────────────────

MODELS = [
    {"key": "ollama-qwen", "driver": "ollama", "model_id": "qwen3:4b",
     "base_url": "http://10.0.0.5:11434"},
    {"key": "flash", "driver": "google_cca", "model_id": "gemini-3.8-flash"},
]


def _gc(models=MODELS):
    async def gc(key, default=None):
        return models if key == "provider.models" else default
    return gc


async def test_judge_default_uses_default_provider(monkeypatch):
    cvp = AsyncMock(return_value="CLEAN")
    monkeypatch.setattr(RC, "_check_via_provider", cvp)
    j = await G.build_judge("", default_provider="DEF", get_config=_gc())
    assert await j("p", 12.0) == "CLEAN"
    assert cvp.call_args.args == ("p", "DEF") and cvp.call_args.kwargs["timeout"] == 12.0


async def test_judge_ollama_entry_calls_ollama_directly(monkeypatch):
    cvo = AsyncMock(return_value="CLEAN")
    monkeypatch.setattr(RC, "_check_via_ollama", cvo)
    j = await G.build_judge("ollama-qwen", default_provider="DEF", get_config=_gc())
    assert j.label == "ollama:qwen3:4b"
    await j("p", 9.0)
    kw = cvo.call_args.kwargs
    assert kw["model"] == "qwen3:4b" and kw["base_url"] == "http://10.0.0.5:11434"


async def test_judge_other_entry_builds_provider(monkeypatch):
    import syne.llm.drivers as D
    built = AsyncMock(return_value="PROV")
    monkeypatch.setattr(D, "create_provider", built)
    cvp = AsyncMock(return_value="CLEAN")
    monkeypatch.setattr(RC, "_check_via_provider", cvp)
    j = await G.build_judge("flash", default_provider="DEF", get_config=_gc())
    await j("p", 5.0)
    assert built.call_args.args[0]["key"] == "flash"
    assert cvp.call_args.args[1] == "PROV"


async def test_judge_missing_key_skips_without_substitute():
    assert await G.build_judge("gone", default_provider="DEF", get_config=_gc()) is None


async def test_judge_unbuildable_entry_skips(monkeypatch):
    import syne.llm.drivers as D
    monkeypatch.setattr(D, "create_provider", AsyncMock(side_effect=RuntimeError("no key")))
    assert await G.build_judge("flash", default_provider="DEF", get_config=_gc()) is None


async def test_migration_48_seeds_max_retries():
    from syne.db import migrations as M
    assert (48, M._m48_memory_guard_max_retries, "transactional") in M.MIGRATIONS
    assert M.CURRENT_SCHEMA_VERSION >= 48
    conn = MagicMock()
    conn.execute = AsyncMock()
    await M._m48_memory_guard_max_retries(conn)
    calls = conn.execute.call_args_list
    assert "ON CONFLICT (key) DO NOTHING" in calls[0].args[0]
    assert calls[0].args[1] == "memory.guard_max_retries" and calls[0].args[2] == "2"
    assert "memory.guard_enabled" in calls[1].args[0]


# ── config seeding ──────────────────────────────────────────────────────

async def test_migration_46_seeds_defaults_idempotently():
    from syne.db import migrations as M
    assert (46, M._m46_memory_guard_config, "transactional") in M.MIGRATIONS
    conn = MagicMock()
    conn.execute = AsyncMock()
    await M._m46_memory_guard_config(conn)
    calls = conn.execute.call_args_list
    assert [c.args[1] for c in calls] == list(G.DEFAULTS)
    assert all("ON CONFLICT (key) DO NOTHING" in c.args[0] for c in calls)


def test_schema_sql_seeds_every_key():
    sql = (Path(G.__file__).parent / "db" / "schema.sql").read_text()
    for key in G.DEFAULTS:
        assert f"('{key}'," in sql


# ── /guard command wiring ───────────────────────────────────────────────

def test_guard_command_registered():
    src = (Path(G.__file__).parent / "communication" / "telegram.py").read_text()
    assert 'CommandHandler("guard", self._cmd_guard)' in src
    assert 'BotCommand("guard",' in src
    assert 'data.startswith("guard:")' in src
    assert 'set_config("memory.guard_model"' in src
    assert 'set_config("memory.guard_enabled"' in src


# ── v1.25.03: the guard sees the turn's evidence (Riyo, 22 Dec 2026) ──────
# A lesson "verify the time before writing it" was judged broken by every
# draft that named a time: the guard saw neither the Current Time block nor
# the tool calls. Five rewrites for one reply, all against that memory.

LESSON = [{"id": 54537, "category": "lesson", "created_at": None, "updated_at": None,
           "similarity": 0.7, "content": "Selalu verifikasi waktu sebelum menulisnya."}]


def test_prompt_without_evidence_has_no_evidence_block():
    p = G.build_prompt(DRAFT, "pesan", CANDS)
    assert "TIME CONTEXT (authoritative" not in p and "TOOL CALLS THIS TURN" not in p
    assert "{evidence}" not in p


def test_prompt_carries_time_and_tool_calls():
    p = G.build_prompt("Terkirim 13:49 WIB.", "kapan?", LESSON,
                       time_context="Current Time: 2026-12-22 13:50 WIB",
                       tool_trace="1. db_query ok times: 13:49")
    assert "TIME CONTEXT" in p and "2026-12-22 13:50 WIB" in p
    assert "TOOL CALLS THIS TURN" in p and "db_query ok times: 13:49" in p
    assert "respected when the evidence above shows the check was done" in p


async def test_check_draft_passes_evidence_to_judge(monkeypatch):
    monkeypatch.setattr(G, "find_candidates", AsyncMock(return_value=LESSON))
    judge = _judge("CLEAN")
    r = await _check(draft="Pesan itu terkirim pukul 13:49 WIB tadi siang.", judge=judge,
                     time_context="Current Time: 2026-12-22 13:50 WIB",
                     tool_trace="1. db_query ok times: 13:49")
    assert r.conflict is False
    prompt = judge.call_args.args[0]
    assert "2026-12-22 13:50 WIB" in prompt and "db_query ok times: 13:49" in prompt


def test_conversation_gives_guard_the_evidence():
    src = (Path(__file__).resolve().parent.parent / "syne/conversation.py").read_text()
    i = src.index("async def _memory_guard_once")
    body = src[i:i + 2500]
    assert 'time_context=getattr(self, "_last_time_context", "")' in body
    assert "tool_trace=trace_text" in body


def test_guard_explains_evidence_like_the_rule_checker():
    # v1.25.04: the guard's shorter copy left out history_search hit times
    # and tool times a few minutes after the block.
    from syne.rule_checker import TIME_EVIDENCE_NOTE, TRACE_EVIDENCE_NOTE, _build_prompt_parts
    p = G.build_prompt("x", "y", LESSON, time_context="Current Time: 13:50 WIB",
                       tool_trace="1. history_search ok")
    assert TIME_EVIDENCE_NOTE in p and TRACE_EVIDENCE_NOTE in p
    assert "created_at times" in p and "(UTC)" in p
    assert "may be minutes after it" in p
    _, user = _build_prompt_parts("x", "y", [], time_context="t", tool_trace="1. a ok")
    assert TIME_EVIDENCE_NOTE in user and TRACE_EVIDENCE_NOTE in user


# ── v1.25.08: facts are guarded too (Riyo, 22 Dec 2026) ─────────────────

def test_fact_is_a_default_guard_category():
    assert G.DEFAULTS["memory.guard_categories"][0] == ["decision", "preference", "lesson", "fact"]
    src = (Path(__file__).resolve().parent.parent / "syne/db/schema.sql").read_text()
    assert "('memory.guard_categories', '[\"decision\", \"preference\", \"lesson\", \"fact\"]'" in src


def test_prompt_lets_a_newer_value_win():
    p = G.build_prompt("x", "y", CANDS)
    assert "lessons and facts stored earlier" in p
    assert "tool calls this turn show the newer value" in p


async def test_migration_82_only_updates_the_old_default():
    import json
    from syne.db import migrations as M
    assert (82, M._m82_guard_checks_facts, "transactional") in M.MIGRATIONS
    conn = MagicMock()
    conn.execute = AsyncMock()
    await M._m82_guard_checks_facts(conn)
    sql, new, old = conn.execute.call_args.args
    assert "AND value = $2::jsonb" in sql
    assert json.loads(new)[-1] == "fact" and json.loads(old) == ["decision", "preference", "lesson"]
