"""v1.23.80: no corpus in core (Riyo, 7 Dec 2026).

Corpus rules (link targets, append-only categories, protected entity types,
complete collections) are the owner's config in the database. Without that
config core recognises no reference and protects no category.
"""
import asyncio
import pathlib
import re
from unittest.mock import AsyncMock, patch

from syne import citation_check as CC
from syne.db import migrations as M
from syne.memory import kg_build as B
from syne.memory import kg_extract as K
from syne.memory import kg_refs as R
from syne.memory.engine import MemoryEngine
from tests import quran_fixture as QF

ROOT = pathlib.Path(__file__).resolve().parents[1]
# v1.23.81: corpus terms are gone from core names, reason codes and regex groups too.
CORPUS_TERMS = re.compile(r"surah|\bayahs?\b|\bayat\b|\bQS\b|_ayah|ayah_", re.I)
# Corpus names. Generic API words stay allowed, e.g. the regex group name
# 'surah' that an owner's title/head patterns may use.
CORPUS_WORDS = re.compile(r"alquran|qur'?an|ibnukatsir|asbab|bukhari|riyadhus|"
                          r"fiqih|aqidah|\bsirah|kaidah|hadits|hadith|tafsir", re.I)


def test_schema_seeds_no_corpus():
    sql = (ROOT / "syne/db/schema.sql").read_text()
    assert "('kg.ref_sources', '{}'" in sql
    assert "('memory.append_only_categories', '[]'" in sql
    assert "('kg.protected_entity_types', '[]'" in sql
    assert "('kg.link_predicate_order', '[]'" in sql
    seeds = [ln for ln in sql.splitlines() if ln.lstrip().startswith("('")]
    assert not [ln for ln in seeds if CORPUS_WORDS.search(ln)]


def test_code_defaults_hold_no_corpus():
    assert B.DEFAULT_REF_SOURCES == {}
    assert B.default_config()["kg.ref_sources"][0] == {}
    assert K.REFERENCE_TYPES == ["chunk"]
    for name in ("quran_target", "DEFAULT_QS_PATTERN", "DEFAULT_SURAH_ALIASES",
                 "DEFAULT_TITLE_PATTERNS", "build_surah_index"):
        assert not hasattr(R, name), name
    assert not hasattr(MemoryEngine, "APPEND_ONLY_CATEGORIES")


def test_core_sources_name_no_corpus():
    for rel in ("syne/memory/kg_refs.py", "syne/memory/kg_build.py",
                "syne/memory/engine.py", "syne/citation_check.py",
                "syne/db/kg_prune_ddl.py", "syne/db/memory_guard_ddl.py",
                "syne/memory/graph.py", "syne/memory/kg_recall.py",
                "syne/memory/kg_extract.py", "syne/memory/routing.py",
                "syne/config_guide.py", "syne/db/schema.sql"):
        code = (ROOT / rel).read_text()
        hits = [ln for ln in code.splitlines()
                if (CORPUS_WORDS.search(ln) or CORPUS_TERMS.search(ln))
                and "v1.23.80" not in ln]
        assert not hits, (rel, hits[:3])


def test_kind_alone_is_not_a_target():
    assert R.target_configs({"alquran": {"kind": "quran"}}) == {}
    assert R.target_node_types({"alquran": {"kind": "quran"}}) == []


def test_empty_index_matches_nothing():
    i = R.RefIndex()
    assert R.parse_mentions("QS 2:255", i) == ([], [])
    assert R.parse_ref("QS 2:255", i) is None


def test_complete_only_when_set():
    assert CC.complete_types({"a": {"node_type": "ayah"}}) == set()
    assert CC.complete_types({"a": {"node_type": "ayah", "complete": True}}) == {"ayah"}


def test_owner_target_still_links():
    rows = [{"id": 1, "category": "alquran",
             "content": "Al-Quran - Al-Baqarah (x) - y\nSurat ke-2, Madaniyah, Ayat 1-286\n\n..."},
            {"id": 2, "category": "bukhari", "content": "H\n\nlihat QS 2:255"}]
    plan = B.plan_links(rows, QF.REF_SOURCES)
    assert ("qs 2:255", "ayah") in plan.entities
    assert B.plan_links(rows, {"alquran": {"kind": "quran"}, "bukhari": {"mentions": True}}).relations == {}


def test_bad_target_rejected():
    rows = [{"id": 1, "category": "x", "content": "T\n\nbody"}]
    plan = B.plan_links(rows, {"x": {"target": {"node_type": "n"}}})
    assert plan.rejects[("x", "bad_target")] == 1


def test_append_only_from_config():
    eng = MemoryEngine.__new__(MemoryEngine)

    async def go(val):
        with patch("syne.db.models.get_config", AsyncMock(return_value=val)):
            return await eng._append_only_categories()
    assert asyncio.run(go(None)) == set()
    assert asyncio.run(go(["Fiqih", " x ", 3])) == {"fiqih", "x"}
    assert eng._is_append_only("FIQIH", {"fiqih"}) and not eng._is_append_only("notes", {"fiqih"})


def test_reference_types_from_config(monkeypatch):
    monkeypatch.setitem(K._TARGET_CACHE, "types", ["ayah"])
    monkeypatch.setitem(K._TARGET_CACHE, "protected", ["kaidah_entry", "ayah"])
    assert K.reference_types() == ["chunk", "ayah", "kaidah_entry"]


def test_migration_73_seeds_empty_and_keeps_owner_values():
    assert (73, M._m73_corpus_config_in_db, "transactional") in M.MIGRATIONS
    assert M.CURRENT_SCHEMA_VERSION >= 73
    conn = AsyncMock()
    asyncio.run(M._m73_corpus_config_in_db(conn))
    sqls = [c.args for c in conn.execute.call_args_list]
    seeds = [a for a in sqls if a[0].startswith("INSERT")]
    assert {a[1] for a in seeds} == {"memory.append_only_categories", "kg.protected_entity_types",
                                     "kg.link_predicate_order"}
    assert all("'[]'::jsonb" in a[0] and "ON CONFLICT (key) DO NOTHING" in a[0] for a in seeds)
    assert not any("SET value" in a[0] for a in sqls)


def test_predicate_order_from_config():
    from syne.memory.graph import _predicate_order_sql as O
    assert O("p", []) == "CASE p WHEN 'contains' THEN 0 WHEN 'cites' THEN 1 ELSE 2 END"
    # the order an owner sets to keep contains, asbab_of, cites, the rest
    assert O("p", ["asbab_of", "bad'); x", "cites"]) == (
        "CASE p WHEN 'contains' THEN 0 WHEN 'asbab_of' THEN 1 WHEN 'cites' THEN 2 ELSE 3 END")


def test_surah_group_is_not_a_unit():
    """v1.23.81: only the group 'unit' names the unit in head/title patterns."""
    idx = QF.surah_index_from({2: "Al-Baqarah"}, {2: 286})
    assert R.parse_title("T 2:5", r"^T (?P<surah>\d+):(?P<a1>\d+)$", idx) == (None, "pattern_no_unit_group")
    assert R.parse_title("T 2:5", r"^T (?P<unit>\d+):(?P<a1>\d+)$", idx) == (R.Ref(2, 5, 5), "ok")
    assert R.parse_head("T 2:5", r"^T (?P<surah>\d+):(?P<a1>\d+)") is None


def test_citation_setup_reads_target_rules(monkeypatch):
    """v1.23.82: _target_rules() returns 3 values since v1.23.80; the
    citation setup unpacked 2 and crashed every turn (check skipped)."""
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    import syne.db.connection as DC
    from syne.conversation import Conversation

    src = {"alquran": {"target": QF.quran_target()}}

    async def gc(key, default=None):
        return {"kg.ref_sources": src, "kg.max_mention_range": 40}.get(key, default)

    async def idx(conn):
        return [QF.index()]

    @asynccontextmanager
    async def conn():
        yield object()
    monkeypatch.setattr(K, "get_config", gc)
    monkeypatch.setattr(K, "target_indexes", idx)
    monkeypatch.setattr(DC, "get_connection", conn)
    out = asyncio.run(Conversation._citation_setup(SimpleNamespace()))
    assert out["complete"] == {"ayah"} and out["max_range"] == 40


def test_config_guide_corpus_example_works():
    """v1.23.83: the Corpus section's example is real config: it links and
    its complete target fails a missing article."""
    import json
    from syne.config_guide import CONFIG_GUIDE as G
    sec = G[G.index("## Corpus"):G.index("## Session")]
    for key in ("kg.ref_sources", "memory.append_only_categories",
                "kg.protected_entity_types", "kg.link_predicate_order", "syne memory kg-build"):
        assert key in sec
    src = json.loads(re.search(r"```json\n(.*?)\n```", sec, re.S).group(1))
    rows = [
        {"id": 1, "category": "uu", "content": "UU 27/2022 - Pelindungan Data Pribadi\nPasal 1-20\n\n."},
        {"id": 2, "category": "uu", "content": "UU 27/2022 - Pelindungan Data Pribadi\nPasal 21-76\n\n."},
        {"id": 3, "category": "uu_komentar", "content": "Komentar UU 27 Pasal 20\n\nlihat UU PDP Pasal 21"},
        {"id": 4, "category": "artikel_hukum", "content": "A\n\nUU No. 27/2022 Pasal 5-7"},
    ]
    rel = {(s[0], p, o[0]) for (s, p, o) in B.plan_links(rows, src).relations if p != "contains"}
    assert ("komentar uu 27 pasal 20 [#3]", "explains", "uu 27 pasal 20") in rel
    assert ("komentar uu 27 pasal 20 [#3]", "cites", "uu 27 pasal 21") in rel
    assert ("a [#4]", "cites", "uu 27 pasal 7") in rel
    targets = R.target_configs(src)
    idx = R.target_index_from({27: "Pelindungan Data Pribadi"}, {27: 76}, targets["uu"])

    async def have(_t, names):
        return set(names)
    r = asyncio.run(CC.check_citations("UU 27 Pasal 80 dan UU PDP Pasal 3", [idx],
                                       CC.complete_types(targets), have, 50))
    assert r.checked == 2 and r.failed == [("UU 27 Pasal 80", "item_out_of_range")]


def test_config_guide_names_every_reject_code():
    from syne.config_guide import CONFIG_GUIDE as G
    sec = G[G.index("## Corpus"):G.index("## Session")]
    codes = set()
    for rel in ("syne/memory/kg_refs.py", "syne/memory/kg_build.py"):
        code = (ROOT / rel).read_text()
        codes |= set(re.findall(r'return None, "([a-z_]+)"', code))
        codes |= set(re.findall(r'plan\.reject\([^)]*"([a-z_]+)"\)', code))
    codes.discard("ok")
    assert codes and not [c for c in codes if f"`{c}`" not in sec], codes
    for key in ("kg.part_pattern", "kg.max_mention_range", "kg.chunk_link_limit"):
        assert f"- `{key}`" in sec
    assert sec.index("memory.append_only_categories` FIRST") < sec.index("2. Store the source text")


def test_config_guide_tells_owner_how_to_unblock_kg_build():
    from syne.config_guide import CONFIG_GUIDE as G
    sec = G[G.index("## Corpus"):G.index("## Session")]
    assert "/allowlist add syne memory kg-build" in sec and "dry_run=true" in sec
