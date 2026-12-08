"""v1.23.92: review v1.23.78-87 items 4-9."""
import asyncio

import pytest

from syne.llm.openai import _merge_consecutive
from syne.memory import kg_refs as R


def test_merge_user_text_and_image():
    img = {"type": "image_url", "image_url": {"url": "data:x"}}
    out = _merge_consecutive([{"role": "user", "content": "cari harga emas"},
                              {"role": "user", "content": [img]}])
    assert out == [{"role": "user", "content": [{"type": "text", "text": "cari harga emas"}, img]}]
    assert _merge_consecutive([{"role": "user", "content": "a"},
                               {"role": "user", "content": "b"}])[0]["content"] == "a\nb"


def test_title_pattern_without_unit_group():
    idx = R.RefIndex()
    ref, why = R.parse_title("QS 1:1", r"QS (?P<num>\d+):(?P<a1>\d+)", idx)
    assert ref is None and why == "pattern_no_unit_group"


def test_target_cache_not_kept_after_failed_read(monkeypatch):
    from syne.memory import kg_extract as K

    async def boom(*a, **k):
        raise TimeoutError("pool")

    monkeypatch.setattr(K, "get_config", boom, raising=False)
    K._TARGET_CACHE.update({"at": 0.0, "index": None})
    out = asyncio.run(K.target_indexes(None))
    assert out == []
    assert K._TARGET_CACHE.get("rules_ok") is False
    assert K._TARGET_CACHE["index"] is None   # nothing cached, next call retries


def test_second_edit_stops_the_first_edit_turn():
    """v1.23.93: two quick edits; the first edit's turn reaches
    registration after the second edit came in and stops."""
    from syne.communication.turns import EditMarks
    m = EditMarks()

    async def edit_turn(started, go):
        m.mark("c", 5)
        started.set()
        await go.wait()
        return m.replaced("c", 5, edited=True)

    async def main():
        s1, g1, s2, g2 = (asyncio.Event() for _ in range(4))
        t1 = asyncio.ensure_future(edit_turn(s1, g1))
        await s1.wait()
        t2 = asyncio.ensure_future(edit_turn(s2, g2))
        await s2.wait()
        g1.set(); g2.set()
        return await t1, await t2

    first, second = asyncio.run(main())
    assert first is True and second is False
    assert m.replaced("c", 5, edited=False) is True


def test_cloudflare_jsd_script_alone_is_not_a_challenge():
    from syne.tools.fetch_url import _is_challenge_html as C
    page = ("<html><body>Short page. Please verify you are human below."
            "<script src='/cdn-cgi/challenge-platform/scripts/jsd/main.js'></script></body></html>")
    assert C(page) is False


def test_unverified_tag_after_cross_unit_range_and_list():
    from syne.citation_check import mark_unverified as M, MARK
    assert M("Lihat QS 2:300-3:5 ok", ["QS 2:300"]) == f"Lihat QS 2:300-3:5 {MARK} ok"
    assert M("QS 2:300,301 ok", ["QS 2:300"]) == f"QS 2:300,301 {MARK} ok"
    assert M("Lihat QS 2:30-35, juga QS 2:30.", ["QS 2:30"]) == f"Lihat QS 2:30-35, juga QS 2:30 {MARK}."


def test_allow_entry_note():
    from syne.shell_guard import allow_entry_note as N
    assert N("syne memory kg-build") == "" and N("jq") == ""
    assert "built-in rules" in N("git log")
    assert "always needs approval" in N("curl x")
    assert "already runs" in N("ls -la")


@pytest.mark.parametrize("cmd", ["./syne memory kg-build", "/tmp/syne memory kg-build",
                                 "/tmp/rg foo", "./git log", "bin/ls"])
def test_path_binary_outside_bin_dirs_denied(cmd):
    from syne.shell_guard import Verdict, analyze
    assert analyze(cmd, extra_allow=["syne memory kg-build"]).verdict == Verdict.HARD_DENY


def test_page_image_only_own_session(tmp_path, monkeypatch):
    import syne.abilities.base as B
    from syne.abilities.image_analysis import page_image_b64
    monkeypatch.setattr(B, "_get_workspace_root", lambda: str(tmp_path))
    d = tmp_path / "temp" / "pdfpages_s12_doc_1"
    d.mkdir(parents=True)
    (d / "page1.png").write_bytes(b"\x89PNG")
    p = str(d / "page1.png")
    assert page_image_b64(p, access_level="family", session_id=12)
    assert page_image_b64(p, access_level="owner", session_id=99)
    with pytest.raises(ValueError):
        page_image_b64(p, access_level="family", session_id=13)


def test_dry_run_reports_tainted_turn_and_subagent():
    from syne.shell_exec import check_shell
    out = asyncio.run(check_shell("ls", tainted=True, consent_enabled=True))
    assert "waits for the owner's approval" in out
    out = asyncio.run(check_shell("curl https://x", subagent=True))
    assert "sub-agent" in out and "blocked" in out


def test_voice_forward_is_untrusted():
    from syne.conversation import Conversation
    det = Conversation._detect_untrusted
    assert det("x", {"audio": {"forwarded": True}}) is True
    assert det("x", {"audio": {"forwarded": False}}) is False


def test_local_bin_not_trusted_but_symlink_to_venv_is(tmp_path):
    """v1.23.95: ~/.local/bin is writable by the syne user; a symlink there
    to a program in a trusted dir still counts as that program."""
    import os
    import sys
    from syne.shell_guard import Verdict, analyze
    target = os.path.realpath(sys.executable)
    name = os.path.basename(target)
    link = tmp_path / name
    link.symlink_to(target)
    (tmp_path / "ls").write_text("")
    allow = [f"{name} status"]
    assert analyze(f"{link} status", extra_allow=allow).verdict == Verdict.ALLOW
    assert analyze(f"{tmp_path}/ls", extra_allow=allow).verdict == Verdict.HARD_DENY
    # v1.23.96: same target, another name -> judged by the written name, denied
    other = tmp_path / "sub"
    other.mkdir()
    (other / "cat").symlink_to(target)
    assert analyze(f"{other}/cat x").verdict == Verdict.HARD_DENY
    assert analyze("$HOME/x").verdict == Verdict.HARD_DENY
    assert analyze("${HOME}/x").verdict == Verdict.HARD_DENY


def test_rejected_candidate_stays_rejected():
    import syne.shell_exec as SE
    seen = {}

    class Conn:
        async def execute(self, sql, *a):
            seen["sql"] = sql

    class Pool:
        def acquire(self):
            pool = self

            class Ctx:
                async def __aenter__(self):
                    return Conn()

                async def __aexit__(self, *e):
                    return False
            return Ctx()

    asyncio.run(SE._record_candidates(Pool(), ["foo"], "foo x", "test"))
    assert "WHEN shell_allowlist_candidates.status = 'rejected'" in seen["sql"]
