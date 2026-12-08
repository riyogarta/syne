"""v1.23.86: a runtime allowlist entry may carry leading arguments
('syne memory kg-build'): only commands starting with those exact tokens run,
every other use of that binary stays hard-denied."""
import os
import sys

import pytest

from syne.shell_guard import Verdict, analyze, normalize_allow_entry, parse_allow_entry

ENTRY = ["syne memory kg-build"]


@pytest.mark.parametrize("cmd", [
    "syne memory kg-build",
    "syne memory kg-build --dry-run",
    "syne memory kg-build uu --dry-run",
    # v1.23.93: a path form only in a trusted bin dir (Syne's own venv here)
    os.path.join(os.path.dirname(sys.executable), "syne") + " memory kg-build",
    "syne memory kg-build | tail -5",
])
def test_prefix_allows(cmd):
    assert analyze(cmd, extra_allow=ENTRY).verdict == Verdict.ALLOW


@pytest.mark.parametrize("cmd", [
    "syne restart", "syne stop", "syne update", "syne uninstall", "syne db reset",
    "syne memory delete 5", "syne memory", "syne", "syne memory kg-buildx",
    "syne --x memory kg-build", "syne memory kg-build; syne restart",
    "syne memory kg-build && syne restart",
])
def test_other_subcommands_denied(cmd):
    a = analyze(cmd, extra_allow=ENTRY)
    assert a.verdict == Verdict.HARD_DENY
    assert "allowlisted only as 'syne memory kg-build'" in a.reason
    # v1.23.93: the attempt is recorded so the owner sees it in /allowlist
    assert a.candidates == ["syne"]


def test_danger_still_escalates():
    assert analyze("syne memory kg-build > /etc/x", extra_allow=ENTRY).verdict == Verdict.CONSENT


def test_binary_entry_still_opens_everything():
    assert analyze("syne restart", extra_allow=["syne"]).verdict == Verdict.ALLOW
    assert analyze("syne restart", extra_allow=["syne", "syne memory kg-build"]).verdict == Verdict.ALLOW


def test_prefix_does_not_reopen_interpreters_or_consent_tier():
    assert analyze("python3 -c 1", extra_allow=["python3 -c"]).verdict != Verdict.ALLOW
    assert analyze("git push", extra_allow=["git push"]).verdict != Verdict.ALLOW


def test_without_entry_unknown_binary():
    a = analyze("syne memory kg-build")
    assert a.verdict == Verdict.HARD_DENY and a.candidates == ["syne"]


@pytest.mark.parametrize("raw,out", [
    ("syne", "syne"), ("  syne   memory  kg-build ", "syne memory kg-build"),
    ("/usr/bin/rg", "rg"), ("syne; rm -rf /", None), ("syne $(id)", None),
    ("syne 'a b'", None), ("syne memory *", None), ("", None), ("a | b", None),
])
def test_normalize_entry(raw, out):
    assert normalize_allow_entry(raw) == out


def test_invalid_entries_are_ignored_by_analyze():
    assert analyze("syne restart", extra_allow=["syne;x"]).verdict == Verdict.HARD_DENY
    assert parse_allow_entry("syne memory kg-build") == ("syne", ("memory", "kg-build"))
