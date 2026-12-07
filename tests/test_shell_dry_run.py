"""Shell tool: policy text generated from shell_guard tables + dry_run check."""
import asyncio

from syne import shell_guard
from syne.shell_guard import describe_policy
from syne.shell_exec import check_shell


def _run(coro):
    return asyncio.run(coro)


def test_policy_lists_every_table_entry():
    text = describe_policy()
    for group in (shell_guard.DEFAULT_ALLOWLIST, shell_guard._DEFAULT_CONSENT,
                  shell_guard._INTERPRETERS, shell_guard._VERSION_HELP_FLAGS,
                  shell_guard._PIP_READONLY_SUB, shell_guard._GIT_READONLY_SUB):
        for item in group:
            assert item in text, item
    for reason, _ in shell_guard._DANGER_SIGNALS + shell_guard._HARAM_PATTERNS:
        assert reason in text, reason


def test_policy_follows_code_changes(monkeypatch):
    monkeypatch.setattr(shell_guard, "_INTERPRETERS",
                        frozenset({"python", "python3", "zzinterp"}))
    assert "zzinterp" in describe_policy()


def test_dry_run_allow():
    assert _run(check_shell("ls -la")).startswith("dry_run verdict: ALLOW")


def test_dry_run_python_needs_consent():
    out = _run(check_shell("python3 -c 'print(1)'"))
    assert out.startswith("dry_run verdict: CONSENT (runs after the owner approves)")


def test_dry_run_python_version_allowed():
    assert _run(check_shell("python3 --version")).startswith("dry_run verdict: ALLOW")


def test_dry_run_consent_gate_off():
    out = _run(check_shell("python3 -c 'print(1)'", consent_enabled=False))
    assert "consent_enabled is off" in out


def test_dry_run_unknown_binary_hard_deny():
    out = _run(check_shell("zzunknownbin --x"))
    assert out.startswith("dry_run verdict: HARD_DENY")
    assert "zzunknownbin" in out


def test_dry_run_haram_hard_deny():
    assert _run(check_shell("rm -rf /")).startswith("dry_run verdict: HARD_DENY")


def test_dry_run_empty():
    assert _run(check_shell("   ")).startswith("dry_run verdict: HARD_DENY")
