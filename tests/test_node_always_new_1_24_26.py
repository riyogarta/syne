"""v1.24.26: node install is always a new pairing; syne node unpair; syne update restarts syne-node."""
import json
from pathlib import Path

from click.testing import CliRunner

ROOT = Path(__file__).resolve().parent.parent


def test_existing_pairing_kept_when_new_one_fails(monkeypatch, tmp_path):
    import syne.node.client as C
    cfg = tmp_path / "node.json"
    cfg.write_text(json.dumps({"node_id": "gcp-1", "token": "t", "gateway": "wss://old:8443",
                               "display_name": "gcp"}))
    monkeypatch.setattr(C, "NODE_CONFIG_PATH", str(cfg))

    async def fail(url, tok, display_name=""):
        raise ConnectionError("Invalid or expired pairing token")
    monkeypatch.setattr(C, "pair_with_server", fail)
    from syne.cli import cli
    r = CliRunner().invoke(cli, ["node", "init"], input="wss://new.example.com\nbadtoken\n")
    assert "paired as 'gcp' with wss://old:8443" in r.output
    assert "replaced when the new one succeeds" in r.output
    assert "Re-pair with a different server?" not in r.output
    assert "Pairing failed" in r.output
    assert json.loads(cfg.read_text())["gateway"] == "wss://old:8443"


def test_unpair(monkeypatch, tmp_path):
    import syne.node.client as C
    import subprocess
    cfg = tmp_path / "node.json"
    cfg.write_text(json.dumps({"node_id": "gcp-1", "token": "t", "gateway": "wss://old", "display_name": "gcp"}))
    monkeypatch.setattr(C, "NODE_CONFIG_PATH", str(cfg))
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    from syne.cli import cli
    r = CliRunner().invoke(cli, ["node", "unpair"], input="n\n")
    assert cfg.exists() and not ran
    r = CliRunner().invoke(cli, ["node", "unpair", "--yes"])
    assert not cfg.exists()
    assert ["systemctl", "--user", "disable", "syne-node"] in ran
    assert "revoke 'gcp-1'" in r.output


def test_update_restarts_node_service():
    src = (ROOT / "syne/cli/cmd_update.py").read_text()
    assert '["systemctl", "--user", "restart", "syne-node"]' in src


def test_three_choices_installer_and_wizard(monkeypatch):
    import syne.cli.cmd_init as I
    from syne.cli import helpers as H
    sh = (ROOT / "install.sh").read_text()
    assert '2)    INSTALL_MODE="server";  _SYNE_INSTALL_MODE="restore"' in sh
    assert '3)    INSTALL_MODE="node"' in sh
    called = []
    monkeypatch.setattr(I, "_init_restore", lambda *a: called.append("restore"))
    monkeypatch.setattr(I, "_ensure_system_deps", lambda: None)
    monkeypatch.setattr(I, "_ensure_docker", lambda: "")
    monkeypatch.setattr(I, "_fits", lambda *a: True)
    monkeypatch.setenv("_SYNE_INSTALL_MODE", "restore")
    monkeypatch.delenv("_SYNE_DOCKER_GROUP_ADDED", raising=False)
    from syne.cli import cli
    r = CliRunner().invoke(cli, ["init"])
    assert called == ["restore"], r.output
    assert "Install type" not in r.output
    # the docker-group re-run keeps the choice
    assert "_SYNE_INSTALL_MODE=restore" in H._docker_rerun_cmd()


def test_pairing_hints_follow_the_address():
    from syne.cli.cmd_node import _pairing_hints as H
    tunnel = " ".join(H("wss://syne.surelden.com", OSError("timed out")))
    assert "Cloudflare Tunnel" in tunnel and "ws://" not in tunnel and "8765 must be open" not in tunnel
    proxied = " ".join(H("wss://syne.example.com:8443", OSError("x")))
    assert "port 8443" in proxied and "Origin Certificate" in proxied
    plain = " ".join(H("ws://10.0.0.5:8765", ConnectionRefusedError("refused")))
    assert "port 8765" in plain and "127.0.0.1" in plain
    token = H("wss://syne.surelden.com", ConnectionError("Pairing failed: Invalid or expired pairing token"))
    assert len(token) == 1 and "new token" in token[0]


def test_timeout_hint_and_longer_open_timeout():
    from syne.cli.cmd_node import _pairing_hints as H
    h = H("wss://syne.surelden.com", TimeoutError("timed out during opening handshake"))
    assert "timed out" in h[0] and "try again" in h[0]
    assert "open_timeout=15" not in (ROOT / "syne/node/client.py").read_text()


def test_installer_updates_existing_clone():
    sh = (ROOT / "install.sh").read_text()
    assert 'git -C "$SYNE_DIR" pull --ff-only -q' in sh
