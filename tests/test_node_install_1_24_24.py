"""v1.24.24: node install — mode asked in install.sh, one pairing flow."""
import os
from pathlib import Path

from click.testing import CliRunner

ROOT = Path(__file__).resolve().parent.parent


def _run(monkeypatch, env_mode, answers=""):
    import syne.cli.cmd_init as I
    import syne.cli.cmd_node as N
    calls = []
    monkeypatch.setattr(I, "_create_symlink", lambda: calls.append("symlink"))

    async def pair():
        calls.append("pair")
    monkeypatch.setattr(N, "_node_init_async", pair)
    if env_mode:
        monkeypatch.setenv("_SYNE_INSTALL_MODE", env_mode)
    else:
        monkeypatch.delenv("_SYNE_INSTALL_MODE", raising=False)
    monkeypatch.delenv("_SYNE_DOCKER_GROUP_ADDED", raising=False)
    from syne.cli import cli
    r = CliRunner().invoke(cli, ["init"], input=answers)
    return r, calls


def test_preset_node_skips_question_and_uses_shared_flow(monkeypatch):
    r, calls = _run(monkeypatch, "node")
    assert "chosen in the installer" in r.output
    assert "Select mode [1]" not in r.output
    assert calls == ["symlink", "pair"]


def test_manual_init_still_asks(monkeypatch):
    r, calls = _run(monkeypatch, "", "2\n")
    assert "Select mode [1]" in r.output
    assert calls == ["symlink", "pair"]


def test_pairing_text_and_service_restart():
    src = (ROOT / "syne/cli/cmd_node.py").read_text()
    assert "Telegram /nodes → Generate token" in src
    assert "needs ws:// (not wss://)" in src
    assert '["systemctl", "--user", "restart", "syne-node"]' in (ROOT / "syne/cli/helpers.py").read_text()


def test_install_sh_node_mode():
    sh = (ROOT / "install.sh").read_text()
    assert 'export _SYNE_INSTALL_MODE="$INSTALL_MODE"' in sh
    assert 'read -r -p "Select [1]: " _ans </dev/tty' in sh
    # sudo pre-cache and ability deps are server-only
    assert 'if [ "$INSTALL_MODE" = "server" ]; then\n    echo "Installing ability dependencies' in sh
    # v1.24.26: always asked, no silent node update path
    assert 'NODE_UPDATE' not in sh and 'node.json' not in sh


def test_gateway_host_setting():
    import inspect
    from syne import main
    assert "('gateway.host', '\"0.0.0.0\"'" in (ROOT / "syne/db/schema.sql").read_text()
    src = inspect.getsource(main.run)
    assert 'get_config("gateway.host", "0.0.0.0")' in src
    assert "Gateway(agent, host=gw_host" in src
    assert "wss://syne.example.com        Cloudflare Tunnel" in (ROOT / "syne/cli/cmd_node.py").read_text()
