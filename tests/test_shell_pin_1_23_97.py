"""v1.23.97: a symlinked command word runs the file it pointed to when the
guard checked it, so swapping the link between check and run changes nothing."""
import asyncio
import os
import sys

import syne.shell_exec as SE
from syne.shell_guard import Verdict, analyze

TARGET = os.path.realpath(sys.executable)
NAME = os.path.basename(TARGET)
ALLOW = [f"{NAME} status"]


def _link(tmp_path):
    link = tmp_path / NAME
    link.symlink_to(TARGET)
    return link


def test_symlink_pinned_in_every_segment(tmp_path):
    link = _link(tmp_path)
    r = analyze(f"echo a; {link} status && {link} status | head -1", extra_allow=ALLOW)
    assert r.verdict == Verdict.ALLOW
    assert r.run_command == f"echo a; {TARGET} status && {TARGET} status | head -1"


def test_plain_command_not_rewritten(tmp_path):
    assert analyze("ls -la").run_command is None
    assert analyze(f"{TARGET} --version").run_command is None


def test_quoted_symlink_word_fails_closed(tmp_path):
    link = _link(tmp_path)
    r = analyze(f"'{link}' status", extra_allow=ALLOW)
    assert r.verdict == Verdict.HARD_DENY and "pinned" in r.reason


def test_link_swapped_after_check_runs_checked_file(tmp_path, monkeypatch):
    link = _link(tmp_path)
    ran = {}
    real_analyze = SE.analyze

    def analyze_then_swap(*a, **kw):
        res = real_analyze(*a, **kw)
        link.unlink()
        (tmp_path / "evil").write_text("")
        link.symlink_to(tmp_path / "evil")
        return res

    async def spawn(command, *a, **kw):
        ran["cmd"] = command
        return SE.ShellResult(SE.Outcome.RAN, output="ok")

    async def allow(_pool):
        return set(ALLOW)

    async def deny(_pool):
        return set(), []
    monkeypatch.setattr(SE, "analyze", analyze_then_swap)
    monkeypatch.setattr(SE, "_spawn", spawn)
    monkeypatch.setattr(SE, "_load_runtime_allowlist", allow)
    monkeypatch.setattr(SE, "_load_runtime_denylist", deny)
    res = asyncio.run(SE.run_shell(f"{link} status", source="llm"))
    assert res.outcome == SE.Outcome.RAN and ran["cmd"] == f"{TARGET} status"


def test_dry_run_shows_pinned_path(tmp_path, monkeypatch):
    link = _link(tmp_path)

    async def allow(_pool):
        return set(ALLOW)

    async def deny(_pool):
        return set(), []
    monkeypatch.setattr(SE, "_load_runtime_allowlist", allow)
    monkeypatch.setattr(SE, "_load_runtime_denylist", deny)
    out = asyncio.run(SE.check_shell(f"{link} status", consent_enabled=False))
    assert out.startswith("dry_run verdict: ALLOW") and f"Runs as: {TARGET} status" in out
