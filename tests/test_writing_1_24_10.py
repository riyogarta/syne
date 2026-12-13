"""v1.24.10: writing ability (Riyo, 11 Dec 2026)."""
from pathlib import Path
from types import SimpleNamespace

from syne.abilities import writing as W
from syne.abilities.registry import AbilityRegistry
from syne.abilities.validator import validate_ability_instance
from syne.security import check_tool_access, needs_consent

ROOT = Path(__file__).resolve().parents[1]


def test_instance_valid():
    ok, err = validate_ability_instance(W.WritingAbility(), "writing")
    assert ok, err


def test_permission_640_family_uses_owner_manages():
    reg = AbilityRegistry()
    ab = W.WritingAbility()
    reg.register(ability=ab, source="bundled", module_path="syne.abilities.writing",
                 enabled=True, permission=ab.permission)
    perm = 0o640
    assert check_tool_access("writing", "family", perm, args={"action": "write"})[0]
    assert check_tool_access("writing", "family", perm, args={"action": "guide_list"})[0]
    for a in ("guide_save", "guide_delete", "guide_set_default"):
        assert not check_tool_access("writing", "family", perm, args={"action": a})[0]
        assert check_tool_access("writing", "owner", perm, args={"action": a})[0]
    assert not check_tool_access("writing", "public", perm, args={"action": "write"})[0]
    assert not needs_consent("owner", perm, "writing", {"action": "guide_save"})


def test_is_truncated():
    for s in ("max_tokens", "MAX_TOKENS", "length", "MAX_OUTPUT_TOKENS"):
        assert W.is_truncated(s)
    for s in ("end_turn", "stop", "STOP", None, ""):
        assert not W.is_truncated(s)


def test_parse_outline():
    text = "Kerangka:\n1. Awal: tokoh\n2) Konflik: masalah\n- bukan\n10. Akhir: selesai"
    assert W.parse_outline(text) == ["Awal: tokoh", "Konflik: masalah", "Akhir: selesai"]


def test_saved_paths_and_name():
    msg = "[User sent a file: a.md (text/markdown, 9 bytes), saved at: /w/uploads/a.md]\n\nini"
    assert W.saved_paths(msg) == ["/w/uploads/a.md"]
    assert W.normalize_name("  News   2 ") == "news 2"


def test_resolve_upload(tmp_path):
    up = tmp_path / "uploads"
    up.mkdir()
    (up / "g.md").write_text("x")
    (up / "s.py").write_text("x")
    (tmp_path / "out.md").write_text("x")
    assert W.resolve_upload(str(up / "g.md"), str(up)) == str((up / "g.md").resolve())
    assert W.resolve_upload("g.md", str(up))
    assert W.resolve_upload("uploads/g.md", str(up))
    assert W.resolve_upload(str(up / "s.py"), str(up)) is None
    assert W.resolve_upload(str(tmp_path / "out.md"), str(up)) is None
    assert W.resolve_upload(str(up / ".." / "out.md"), str(up)) is None
    assert W.resolve_upload("", str(up)) is None


class _Provider:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kw):
        self.calls.append(messages)
        content, stop = self.replies.pop(0)
        return SimpleNamespace(content=content, stop_reason=stop)


async def test_generate_continues_after_output_limit():
    p = _Provider([("Bagian satu ", "max_tokens"), ("bagian dua.", "end_turn")])
    text, complete = await W.generate(p, "m", "guide", "task", 100, 5)
    assert text == "Bagian satu bagian dua." and complete
    second = p.calls[1]
    assert [m.role for m in second] == ["system", "user", "assistant", "user"]
    assert second[2].content == "Bagian satu "


async def test_generate_reports_cut_end():
    p = _Provider([("a", "length"), ("b", "length")])
    text, complete = await W.generate(p, "m", "g", "t", 100, 2)
    assert text == "ab" and not complete


async def test_write_long_sections():
    ab = W.WritingAbility()
    p = _Provider([("1. Awal: a\n2. Akhir: b", "end_turn"),
                   ("Isi awal.", "end_turn"), ("Isi akhir.", "end_turn")])
    text, complete, n = await ab._write_long(p, "m", "g", "t", 100, 3, 10, None)
    assert n == 2 and complete and text == "Isi awal.\n\nIsi akhir."
    assert "Isi awal." in p.calls[2][1].content  # tail of section 1 carried into section 2


async def test_guide_show_owner_only():
    res = await W.WritingAbility().execute(
        {"action": "guide_show", "guide": "news"}, {"access_level": "family"})
    assert not res["success"] and "owner" in res["error"]


async def test_write_needs_model():
    res = await W.WritingAbility().execute({"action": "write"}, {"config": {}})
    assert not res["success"] and "/writing" in res["error"]


def test_wiring():
    from syne.abilities.loader import get_bundled_ability_classes
    from syne.db.migrations import MIGRATIONS
    assert "writing" in {c.name for c in get_bundled_ability_classes()}
    assert 75 in {target for target, _, _ in MIGRATIONS}
    schema = (ROOT / "syne/db/schema.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS writing_guides" in schema
    assert "WRITING_GUIDE_PRIVATE" in schema
    tg = (ROOT / "syne/communication/telegram.py").read_text()
    assert 'CommandHandler("writing", self._cmd_writing)' in tg
    assert 'data.startswith("writing:")' in tg
