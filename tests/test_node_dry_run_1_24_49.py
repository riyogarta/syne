"""v1.24.49: shell(dry_run=true) in a node session is classified for the
node, not refused by the server's access rule (a public node was told
'shell is not available for public users' and believed it)."""
import asyncio
import inspect

import syne.conversation as conv_mod
from syne.conversation import Conversation
from syne.tools import registry as reg


def test_node_session_dry_run_goes_to_node_check():
    src = inspect.getsource(Conversation)
    i = src.index("if _shell_dry:")
    block = src[i:i + 700]
    assert "if target_node_id or self._get_node_connection():" in block
    assert "return await self._dry_run_shell_for_node(t_args)" in block
    # before any server-side execution with the access check
    assert i < src.index("if self.tools.get(t_name):", i)


def test_dry_run_helper_returns_verdict_without_access_check(monkeypatch):
    seen = {}

    async def fake_check(command, db_pool=None, consent_enabled=True, tainted=False, subagent=False):
        seen.update(command=command, consent=consent_enabled, tainted=tainted)
        return "dry_run verdict: ALLOW (runs without approval). Reason: ok"

    async def fake_config(key, default=None):
        return "false" if key == "security.consent_enabled" else default

    import syne.shell_exec as se
    import syne.db.models as models
    monkeypatch.setattr(se, "check_shell", fake_check)
    monkeypatch.setattr(models, "get_config", fake_config)
    c = Conversation.__new__(Conversation)
    c._turn_untrusted = True
    r = asyncio.run(c._dry_run_shell_for_node({"command": "cargo --version", "dry_run": True}))
    assert r.ok and "ALLOW" in r.content and "(on the node)" in r.content
    assert "not available" not in r.content
    assert seen == {"command": "cargo --version", "consent": False, "tainted": True}


def test_registry_dry_run_skips_consent_for_shell_name():
    # the tool is called "shell" since the rename; the check only named "exec"
    src = inspect.getsource(reg.ToolRegistry.execute)
    assert 'if name in ("shell", "exec") and str((arguments or {}).get("dry_run", ""))' in src
